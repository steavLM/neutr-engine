// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Continuous-batching + LRU prefix-caching + fail-closed NeuTR serving engine in pure Zig.
const std = @import("std");
const cabi = @import("cabi.zig");
const tok_mod = @import("tokenizer.zig");
const qwen_orbital_live = @import("qwen_orbital_live.zig");
const ir_cut = @import("ir_boundary_cut.zig");
const tool_gram = @import("tool_grammar.zig");
const vision = @import("vision.zig");
const nvme_pck = @import("nvme_prefix_cache.zig");
const grace_soc = @import("grace_soc.zig");
const grace_corpus = @import("grace_corpus_sam.zig");
const batch_affinity = @import("batch_affinity.zig");
const disagg = @import("disagg_handoff.zig");
const hyperdrive = @import("hyperdrive.zig");
const tool_shield = @import("tool_id_shield.zig");
const agent_pb = @import("agent_park_branch.zig");
const http_common = @import("server_http_common.zig");
const shadow_mod = @import("shadow_suffix.zig");
const engine_vtable = @import("engine_vtable.zig");
const grammar_req = @import("grammar_request.zig");
const grammar_rx = @import("grammar_regex.zig");
const grammar_worker = @import("grammar_mailbox_worker.zig");

pub const MASK_BIT_ASYNC_GRAMMAR: i32 = 1 << 6;
const CODEC_GRAMMAR_STATE_MAGIC: u64 = 0x4E54_4347_5354_0001;
const ASYNC_GRAMMAR_REQ_MAGIC: u64 = 0x4E54_4147_5251_0001;

const SharedToolSchema = struct {
    allocator: std.mem.Allocator,
    ref_count: std.atomic.Value(u32),
    spec: tool_gram.ToolSchemaSet,

    fn acquire(self: *SharedToolSchema) void {
        _ = self.ref_count.fetchAdd(1, .monotonic);
    }

    fn release(self: *SharedToolSchema) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.allocator;
            self.spec.deinit();
            alloc.destroy(self);
        }
    }
};

/// Custom `AnyGrammarEvaluator` adapter wrapping Qwen's `ToolSchemaSet` / `FsmState`
/// so XML tool-calling grammar can run over the async MappedHost mailbox at full `W > 1`.
pub const ToolGrammarAsyncAdapter = struct {
    shared: *SharedToolSchema,
    vocab_idx: *const tool_gram.VocabGrammarIndex,
    fsm: tool_gram.FsmState,
    finished: bool = false,
    deadlocked: bool = false,

    pub fn initEvaluator(
        allocator: std.mem.Allocator,
        spec: tool_gram.ToolSchemaSet,
        vocab_idx: *const tool_gram.VocabGrammarIndex,
    ) !grammar_worker.AnyGrammarEvaluator {
        var owned_spec = spec;
        var spec_transferred = false;
        errdefer if (!spec_transferred) owned_spec.deinit();

        const shared = try allocator.create(SharedToolSchema);
        errdefer allocator.destroy(shared);
        shared.* = .{
            .allocator = allocator,
            .ref_count = std.atomic.Value(u32).init(1),
            .spec = owned_spec,
        };
        spec_transferred = true;
        errdefer shared.release();

        const adapter = try allocator.create(ToolGrammarAsyncAdapter);
        const init_kind: tool_gram.FsmKind = if (shared.spec.auto_subset) .free_or_tool_call else .expect_tool_call_open;
        adapter.* = .{
            .shared = shared,
            .vocab_idx = vocab_idx,
            .fsm = .{ .kind = init_kind, .leading_nl_rem = 0 },
        };
        return .{ .custom = .{
            .ctx = @ptrCast(adapter),
            .vtable = &VTABLE,
        } };
    }

    pub fn setLeadingNlRem(ev: *grammar_worker.AnyGrammarEvaluator, leading_nl_rem: u8) void {
        if (ev.* != .custom or ev.custom.vtable != &VTABLE) return;
        const self: *ToolGrammarAsyncAdapter = @ptrCast(@alignCast(ev.custom.ctx));
        if (!self.shared.spec.auto_subset) {
            self.fsm.leading_nl_rem = leading_nl_rem;
        }
    }

    fn cloneFn(raw: *anyopaque, allocator: std.mem.Allocator) anyerror!*anyopaque {
        const src: *ToolGrammarAsyncAdapter = @ptrCast(@alignCast(raw));
        const copy = try allocator.create(ToolGrammarAsyncAdapter);
        src.shared.acquire();
        copy.* = src.*;
        return @ptrCast(copy);
    }

    fn advanceTokenFn(
        raw: *anyopaque,
        _: *const grammar_rx.TokenVocabView,
        tok_id: i32,
    ) anyerror!grammar_worker.StepOutcome {
        const self: *ToolGrammarAsyncAdapter = @ptrCast(@alignCast(raw));
        if (self.finished) return .finished;
        if (self.deadlocked) return .invalid;
        switch (tool_gram.stepToken(&self.shared.spec, self.vocab_idx, self.fsm, tok_id)) {
            .next => |ns| {
                self.fsm = ns;
                return .advanced;
            },
            .finished => {
                self.finished = true;
                return .finished;
            },
            .invalid => {
                self.deadlocked = true;
                return .invalid;
            },
        }
    }

    fn fillMaskFn(
        raw: *anyopaque,
        _: *const grammar_rx.TokenVocabView,
        out_words: []u32,
    ) anyerror!usize {
        const self: *ToolGrammarAsyncAdapter = @ptrCast(@alignCast(raw));
        if (self.deadlocked or self.finished) {
            @memset(out_words, 0);
            return 0;
        }
        return tool_gram.fillStateBitmask(&self.shared.spec, self.vocab_idx, self.fsm, out_words);
    }

    fn stateKeyFn(raw: *const anyopaque) u64 {
        const self: *const ToolGrammarAsyncAdapter = @ptrCast(@alignCast(raw));
        var h = std.hash.Wyhash.init(0x517C_C1B7_2722_0A95);
        const schema_ptr: usize = @intFromPtr(self.shared);
        h.update(std.mem.asBytes(&schema_ptr));
        const flags: u8 = (@as(u8, @intFromBool(self.finished)) << 1) | @as(u8, @intFromBool(self.deadlocked));
        h.update(&.{flags});
        const f = &self.fsm;
        const scalar_bytes = [_]u8{
            @intFromEnum(f.kind),
            f.leading_nl_rem,
            f.lit_pos,
            f.val_sub,
            f.str_close_match,
            f.forbid_param,
            f.forbid_func,
            f.forbid_tc,
            f.forbid_tco,
            f.json.depth,
            @intFromEnum(f.json.expect),
            @intFromBool(f.json.str_is_key),
            f.json.str_forbid_param,
            f.json.str_forbid_func,
            f.json.str_forbid_tc,
            f.json.str_forbid_tco,
        };
        h.update(&scalar_bytes);
        const idxs = [_]u16{ f.cur_tool_idx, f.cur_param_idx, f.match_len };
        h.update(std.mem.sliceAsBytes(&idxs));
        h.update(std.mem.sliceAsBytes(&f.cand_mask.words));
        h.update(std.mem.sliceAsBytes(&f.emitted_params.words));
        const d: usize = @min(@as(usize, f.json.depth), f.json.stack.len);
        if (d > 0) h.update(f.json.stack[0..d]);
        const k = h.final();
        return if (k == 0) 1 else k;
    }

    fn isAllOnesFn(_: *const anyopaque, _: *const grammar_rx.TokenVocabView) bool {
        return false;
    }

    fn deinitFn(raw: *anyopaque, allocator: std.mem.Allocator) void {
        const self: *ToolGrammarAsyncAdapter = @ptrCast(@alignCast(raw));
        self.shared.release();
        allocator.destroy(self);
    }

    pub const VTABLE = grammar_worker.CustomVTable{
        .clone_fn = cloneFn,
        .advance_token_fn = advanceTokenFn,
        .fill_mask_fn = fillMaskFn,
        .is_all_ones_fn = isAllOnesFn,
        .deinit_fn = deinitFn,
        .state_key_fn = stateKeyFn,
    };
};

pub fn isAnyEvalFinished(ev: *grammar_worker.AnyGrammarEvaluator) bool {
    return switch (ev.*) {
        .regex => |*r| r.cloneCursor().finished,
        .cfg => |*c| c.cloneCursor().finished,
        .custom => |cu| if (cu.vtable == &ToolGrammarAsyncAdapter.VTABLE)
            @as(*const ToolGrammarAsyncAdapter, @ptrCast(@alignCast(cu.ctx))).finished
        else
            false,
    };
}

pub fn applyAnyEvalHostLogitsMask(
    ev: *grammar_worker.AnyGrammarEvaluator,
    vocab: *const grammar_rx.TokenVocabView,
    logits: []f32,
    scratch_words: []u32,
) bool {
    if (logits.len == 0 or vocab.vocab_size == 0 or vocab.bitmap_words == 0 or scratch_words.len < vocab.bitmap_words) {
        return false;
    }
    const words = scratch_words[0..vocab.bitmap_words];
    const fast_all_ones = switch (ev.*) {
        .regex => |*r| r.isAllOnesForCursor(r.cloneCursor(), vocab),
        .cfg => |*c| c.isAllOnesForCursor(c.cloneCursor(), vocab),
        .custom => |cu| cu.vtable.is_all_ones_fn(cu.ctx, vocab),
    };
    if (fast_all_ones) return true;
    @memset(words, 0);
    const allowed = switch (ev.*) {
        .regex => |*r| r.fillMaskForCursor(r.cloneCursor(), vocab, words) catch return false,
        .cfg => |*c| c.fillMaskForCursor(c.cloneCursor(), vocab, words) catch return false,
        .custom => |cu| cu.vtable.fill_mask_fn(cu.ctx, vocab, words) catch return false,
    };
    if (allowed == 0) return false;
    grammar_rx.clearPaddingBits(vocab.vocab_size, words);
    if (grammar_rx.isAllOnesMask(vocab.vocab_size, words)) return true;
    var any_in_logits = false;
    for (0..logits.len) |vi| {
        if (!grammar_rx.getMaskBit(words, vi)) {
            logits[vi] = -1.0e30;
        } else {
            any_in_logits = true;
        }
    }
    return any_in_logits;
}

/// Negative error code returned by Qwen C-ABI spec/devloop entrypoints when the
/// async grammar mailbox fails closed (timeout, abort, malformed lane, or deadlock).
pub const STRATA_ERR_ASYNC_GRAMMAR_FAIL_CLOSED: i32 = -13;

pub const BatchSlotDispatchFlags = struct {
    want_spec: bool = true,
    needs_sampling: bool = false,
    needs_host_guard_logits: bool = false,
    repetition_penalty_non_unit: bool = false,
    legacy_grammar_active: bool = false,
    async_grammar_armed: bool = false,
    host_grammar_active: bool = false,
};

pub const BatchDispatchMode = enum {
    batched_spec,
    batched_gpu_ar,
    batched_host_ar,
    split_async_and_host,
    fail_closed_async_unavailable,
};

pub const BatchDispatchPlan = struct {
    mode: BatchDispatchMode,
    gpu_len: usize = 0,
    host_len: usize = 0,
    gpu_indices: [MAX_SLOTS]usize = [_]usize{0} ** MAX_SLOTS,
    host_indices: [MAX_SLOTS]usize = [_]usize{0} ** MAX_SLOTS,
};

/// Partitions a continuous batch so `async_grammar_armed` slots NEVER dispatch into
/// `strata_slot_step_batch` (which has no `gm_rt` hooks) and never share a single
/// `strata_slot_spec_step_batch_ex` call with legacy GPU grammar bitmap slots (which
/// disables `use_async_gram` in C++).
pub fn planBatchDispatch(
    slots: []const BatchSlotDispatchFlags,
    has_v14_ex: bool,
    has_grammar_bitmaps: bool,
    max_dk_cfg: i32,
    has_spec_backend: bool,
) BatchDispatchPlan {
    var need_logits = false;
    var need_host_guard_logits = false;
    var all_want_spec = true;
    var all_gpu_sampleable = true;
    var any_legacy_grammar_active = false;
    var any_async_grammar_active = false;
    var any_host_grammar_active = false;

    for (slots) |s| {
        if (s.needs_sampling) need_logits = true;
        if (s.needs_host_guard_logits) need_host_guard_logits = true;
        if (!s.want_spec) all_want_spec = false;
        if (s.repetition_penalty_non_unit) all_gpu_sampleable = false;
        if (s.legacy_grammar_active) any_legacy_grammar_active = true;
        if (s.async_grammar_armed) any_async_grammar_active = true;
        if (s.host_grammar_active) any_host_grammar_active = true;
    }

    const gpu_grammar_ok = ((!any_legacy_grammar_active) or has_grammar_bitmaps) and
        !any_host_grammar_active and
        !(any_async_grammar_active and any_legacy_grammar_active);

    const use_batched_mtp = (gpu_grammar_ok and
        all_gpu_sampleable and
        max_dk_cfg > 0 and
        has_spec_backend and
        all_want_spec and
        (has_v14_ex or (!need_logits and !any_async_grammar_active)));

    const use_batched_gpu_ar = (gpu_grammar_ok and
        !use_batched_mtp and
        has_v14_ex and
        all_gpu_sampleable and
        (need_logits or need_host_guard_logits or any_async_grammar_active));

    var plan = BatchDispatchPlan{ .mode = .batched_host_ar };
    if (use_batched_mtp) {
        plan.mode = .batched_spec;
        for (0..slots.len) |i| plan.gpu_indices[i] = i;
        plan.gpu_len = slots.len;
        return plan;
    }
    if (use_batched_gpu_ar) {
        plan.mode = .batched_gpu_ar;
        for (0..slots.len) |i| plan.gpu_indices[i] = i;
        plan.gpu_len = slots.len;
        return plan;
    }
    if (!any_async_grammar_active) {
        plan.mode = .batched_host_ar;
        for (0..slots.len) |i| plan.host_indices[i] = i;
        plan.host_len = slots.len;
        return plan;
    }
    if (!has_v14_ex) {
        plan.mode = .fail_closed_async_unavailable;
        return plan;
    }
    for (slots, 0..) |s, i| {
        const incompatible_with_async_gpu = !s.async_grammar_armed and
            (s.repetition_penalty_non_unit or s.host_grammar_active or s.legacy_grammar_active);
        if (incompatible_with_async_gpu) {
            plan.host_indices[plan.host_len] = i;
            plan.host_len += 1;
        } else {
            plan.gpu_indices[plan.gpu_len] = i;
            plan.gpu_len += 1;
        }
    }
    plan.mode = if (plan.host_len == 0) .batched_gpu_ar else .split_async_and_host;
    return plan;
}

pub const AsyncGrammarSlotFlags = struct {
    extra_flags: i32 = 0,
    row_base: i32 = -1,
    allow_full_k: bool = true,
};

pub fn computeAsyncGrammarFlags(
    in_thinking: bool,
    async_grammar_wanted: bool,
    async_grammar_armed: bool,
) AsyncGrammarSlotFlags {
    if (in_thinking) {
        return .{
            .extra_flags = if (async_grammar_wanted) 16 else 0,
            .row_base = -1,
            .allow_full_k = true,
        };
    }
    if (async_grammar_armed) {
        return .{
            .extra_flags = MASK_BIT_ASYNC_GRAMMAR,
            .row_base = -1,
            .allow_full_k = true,
        };
    }
    return .{};
}

pub fn isDevloopEligibleForGrammar(any_legacy_grammar_active: bool, _: bool) bool {
    return !any_legacy_grammar_active;
}

fn envI32Clamped(name: [:0]const u8, fallback: i32, lo: i32, hi: i32) i32 {
    return @max(lo, @min(hi, http_common.envI32(name, fallback)));
}

pub const MAX_SLOTS: usize = 64;
pub const BATCH_SPEC_DEVLOOP_MAX_B: usize = 32;
pub const DF2_MAX_BATCH_M: usize = 128; // Matches C++ kDf2MaxBatchM: B*(K+1) <= 128
pub const DF2_MAX_DRAFT_M: usize = 112; // Matches C++ kDf2MaxDraftM: B*K <= 112
pub const MAX_SLOT_PREFILL_BATCH_TOKENS: usize = 8192;
pub const TAIL_ABSORB_THRESHOLD: usize = 64;

pub fn computePrefillChunkLen(rem_tokens: usize, prefill_chunk: usize, has_active_decoders: bool) usize {
    if (prefill_chunk == 0 or !has_active_decoders or rem_tokens <= prefill_chunk) return rem_tokens;
    return prefill_chunk;
}

pub fn computeSlotPrefillBudget(prefill_chunk: usize, has_active_decoders: bool) usize {
    if (!has_active_decoders or prefill_chunk == 0) return MAX_SLOT_PREFILL_BATCH_TOKENS;
    return @min(prefill_chunk, MAX_SLOT_PREFILL_BATCH_TOKENS);
}

pub fn computeSlotPrefillTake(rem_tokens: usize, budget_rem: usize, flat_pos: usize) usize {
    const cap_rem = if (flat_pos < MAX_SLOT_PREFILL_BATCH_TOKENS) MAX_SLOT_PREFILL_BATCH_TOKENS - flat_pos else 0;
    const eff_budget = @min(budget_rem, cap_rem);
    if (rem_tokens == 0 or eff_budget == 0) return 0;
    var take = @min(rem_tokens, eff_budget);
    if (rem_tokens > take and (rem_tokens - take) < TAIL_ABSORB_THRESHOLD and flat_pos + rem_tokens <= MAX_SLOT_PREFILL_BATCH_TOKENS) {
        take = rem_tokens;
    }
    return take;
}

/// Safe floor for adaptive prefill chunk shrinking: keeps short/medium prompts
/// (and typical C=4 concurrent batches) unsplit so requests never straddle the
/// M=64 Blackwell NVFP4/FP16 kernel regime cliff, while still allowing long
/// contexts (> 1024 tokens) to interleave smoothly behind active decoders.
pub const MIN_ADAPTIVE_PREFILL_CHUNK: usize = 1024;

/// GCPU Upgrade #5: Hardware-adaptive prefill chunk refinement using live GPU
/// measurements once `cost_planner.total_prefill_updates >= 4`. Strictly respects
/// the user-configured `cfg_prefill_chunk` cap, enforces `MIN_ADAPTIVE_PREFILL_CHUNK`
/// so short/medium prompts are never collapsed to tiny 64-token chunks, and never
/// stalls prefill progress.
pub fn computeAdaptivePrefillChunk(
    cost_planner: *const batch_affinity.CostPlannedScheduler,
    cfg_prefill_chunk: usize,
    active_decoders: usize,
) usize {
    if (cfg_prefill_chunk == 0 or active_decoders == 0) return cfg_prefill_chunk;
    if (cost_planner.total_prefill_updates < 4) return cfg_prefill_chunk;
    const min_floor = @min(MIN_ADAPTIVE_PREFILL_CHUNK, cfg_prefill_chunk);
    const dec_us = cost_planner.predictDecodeUs(active_decoders);
    const target_step_us = @max(@as(f64, 50_000.0), dec_us * 2.5);
    const headroom_us = @max(dec_us * 0.5, target_step_us - dec_us);
    const opt = cost_planner.optimalPrefillChunk(headroom_us);
    if (opt == 0) return min_floor;
    return @max(min_floor, @min(opt, cfg_prefill_chunk));
}

pub const Mode = enum {
    neutr,
    reference,

    pub fn asStr(self: Mode) []const u8 {
        return switch (self) {
            .neutr => "neutr",
            .reference => "reference",
        };
    }
};

pub const THINK_OPEN_TOK: i32 = 248068;
pub const THINK_CLOSE_TOK: i32 = 248069;

pub const SpecMode = enum(u8) {
    exact = 0, // Lossless greedy (accept_top_k=1) & lossless Leviathan/Chen sampled (accept_soft=0)
    fast = 1, // Relaxed greedy (accept_top_k=3, accept_margin=2.0) & relaxed sampled (accept_soft=0.35)

    pub fn asStr(self: SpecMode) []const u8 {
        return switch (self) {
            .exact => "exact",
            .fast => "fast",
        };
    }

    pub fn parse(s: []const u8) ?SpecMode {
        if (std.ascii.eqlIgnoreCase(s, "exact") or std.ascii.eqlIgnoreCase(s, "lossless")) return .exact;
        if (std.ascii.eqlIgnoreCase(s, "fast") or std.ascii.eqlIgnoreCase(s, "relaxed")) return .fast;
        return null;
    }
};

pub const VisionMode = enum(u8) {
    dynamic = 0,
    resident = 1,
    off = 2,

    pub fn asStr(self: VisionMode) []const u8 {
        return switch (self) {
            .dynamic => "dynamic",
            .resident => "resident",
            .off => "off",
        };
    }

    pub fn parse(s: []const u8) ?VisionMode {
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(trimmed, "dynamic") or
            std.ascii.eqlIgnoreCase(trimmed, "ondemand") or
            std.ascii.eqlIgnoreCase(trimmed, "on_demand")) return .dynamic;
        if (std.ascii.eqlIgnoreCase(trimmed, "resident") or
            std.ascii.eqlIgnoreCase(trimmed, "static") or
            std.ascii.eqlIgnoreCase(trimmed, "pinned")) return .resident;
        if (std.ascii.eqlIgnoreCase(trimmed, "off") or
            std.ascii.eqlIgnoreCase(trimmed, "none") or
            std.ascii.eqlIgnoreCase(trimmed, "disabled") or
            std.ascii.eqlIgnoreCase(trimmed, "false")) return .off;
        return null;
    }

    pub fn fromCMode(c_mode: i32) VisionMode {
        return switch (c_mode) {
            1 => .resident,
            2 => .dynamic,
            else => .off,
        };
    }
};

pub const PhotonServerMode = enum(u8) {
    auto = 0,
    on_demand = 1,
    always = 2,

    pub fn asStr(self: PhotonServerMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .on_demand => "on_demand",
            .always => "always",
        };
    }

    pub fn parse(s: []const u8) ?PhotonServerMode {
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(trimmed, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(trimmed, "on_demand") or
            std.ascii.eqlIgnoreCase(trimmed, "ondemand") or
            std.ascii.eqlIgnoreCase(trimmed, "opt_in")) return .on_demand;
        if (std.ascii.eqlIgnoreCase(trimmed, "always")) return .always;
        return null;
    }
};

pub const PhotonReqMode = enum(u8) {
    inherit = 0,
    off = 1,
    fast = 2,
    auto = 3,
    c4 = 4,

    pub fn asStr(self: PhotonReqMode) []const u8 {
        return switch (self) {
            .inherit => "inherit",
            .off => "off",
            .fast => "fast",
            .auto => "auto",
            .c4 => "c4",
        };
    }
};

pub const PhotonExecPlan = struct {
    enabled: bool = false,
    adaptive_r_override: f32 = -1.0, // <0 inherit server, 0 off, >0 explicit threshold
    force_c4: bool = false,
};

pub const PHOTON_AUTO_DEFAULT_ADAPTIVE_R: f32 = 1.525;

pub fn parsePhotonReqModeValue(v: std.json.Value) error{InvalidPhotonMode}!PhotonReqMode {
    switch (v) {
        .null => return .inherit,
        .bool => |b| return if (b) .auto else .off,
        .string => |s| {
            const t = std.mem.trim(u8, s, " \t\r\n");
            if (t.len == 0 or std.ascii.eqlIgnoreCase(t, "inherit") or std.ascii.eqlIgnoreCase(t, "default")) return .inherit;
            if (std.ascii.eqlIgnoreCase(t, "off") or
                std.ascii.eqlIgnoreCase(t, "false") or
                std.ascii.eqlIgnoreCase(t, "exact") or
                std.ascii.eqlIgnoreCase(t, "none")) return .off;
            if (std.ascii.eqlIgnoreCase(t, "auto") or
                std.ascii.eqlIgnoreCase(t, "true") or
                std.ascii.eqlIgnoreCase(t, "on")) return .auto;
            if (std.ascii.eqlIgnoreCase(t, "fast") or
                std.ascii.eqlIgnoreCase(t, "c8")) return .fast;
            if (std.ascii.eqlIgnoreCase(t, "c4")) return .c4;
            return error.InvalidPhotonMode;
        },
        else => return error.InvalidPhotonMode,
    }
}

pub fn parsePhotonFromJsonObj(obj: std.json.ObjectMap) error{InvalidPhotonMode}!PhotonReqMode {
    var pv: ?std.json.Value = obj.get("photon");
    if (pv == null or pv.? == .null) {
        if (obj.get("extra_body")) |eb| {
            if (eb == .object) {
                pv = eb.object.get("photon");
            }
        }
    }
    if (pv) |val| return parsePhotonReqModeValue(val);
    return .inherit;
}

pub fn resolvePhotonPlan(
    photon_loaded: bool,
    server_mode: PhotonServerMode,
    server_adaptive_r: f32,
    req_mode: PhotonReqMode,
) PhotonExecPlan {
    if (!photon_loaded) return .{};
    const auto_r: f32 = if (server_adaptive_r > 0.0) server_adaptive_r else PHOTON_AUTO_DEFAULT_ADAPTIVE_R;
    return switch (req_mode) {
        .off => .{ .enabled = false, .adaptive_r_override = 0.0, .force_c4 = false },
        .fast => .{ .enabled = true, .adaptive_r_override = 0.0, .force_c4 = false },
        .auto => .{ .enabled = true, .adaptive_r_override = auto_r, .force_c4 = false },
        .c4 => .{ .enabled = true, .adaptive_r_override = -1.0, .force_c4 = true },
        .inherit => switch (server_mode) {
            .on_demand => .{ .enabled = false, .adaptive_r_override = -1.0, .force_c4 = false },
            .always => .{ .enabled = true, .adaptive_r_override = -1.0, .force_c4 = false },
            .auto => .{ .enabled = true, .adaptive_r_override = auto_r, .force_c4 = false },
        },
    };
}

pub const MoeMode = enum(u8) {
    nvfp4 = 0,
    q3_32 = 1,
    q3_32_pruned = 2,
    w3_qad = 3,

    pub fn asStr(self: MoeMode) []const u8 {
        return switch (self) {
            .nvfp4 => "nvfp4",
            .q3_32 => "q3_32",
            .q3_32_pruned => "q3_32_pruned",
            .w3_qad => "w3_qad",
        };
    }

    pub fn parse(s: []const u8) ?MoeMode {
        if (std.ascii.eqlIgnoreCase(s, "nvfp4") or
            std.ascii.eqlIgnoreCase(s, "quality") or
            std.ascii.eqlIgnoreCase(s, "full") or
            std.ascii.eqlIgnoreCase(s, "default")) return .nvfp4;
        if (std.ascii.eqlIgnoreCase(s, "fast") or
            std.ascii.eqlIgnoreCase(s, "q3") or
            std.ascii.eqlIgnoreCase(s, "q3_32")) return .q3_32;
        if (std.ascii.eqlIgnoreCase(s, "fast_pruned") or
            std.ascii.eqlIgnoreCase(s, "q3_pruned") or
            std.ascii.eqlIgnoreCase(s, "q3_32_pruned")) return .q3_32_pruned;
        if (std.ascii.eqlIgnoreCase(s, "w3") or
            std.ascii.eqlIgnoreCase(s, "w3_qad")) return .w3_qad;
        return null;
    }

    pub fn cMode(self: MoeMode) i32 {
        return switch (self) {
            .nvfp4, .w3_qad => 0,
            .q3_32, .q3_32_pruned => 1,
        };
    }

    /// Returns true for 3-bit / lossy MoE expert modes (`q3_32`, `q3_32_pruned`, `w3_qad`)
    /// that must never be switched into on the strict `:8085` lossless profile.
    pub fn isLossy(self: MoeMode) bool {
        return self == .q3_32 or self == .q3_32_pruned or self == .w3_qad;
    }
};

/// Returns whether runtime 3-bit MoE hotswap is permitted by the active tier and port.
/// Strictly forbidden on `--hyperdrive lossless` or port `8085`; allowed only on `:8086` lossy tiers.
pub fn isMoeHotswapAllowedForProfile(tier: hyperdrive.Tier, port: u16) bool {
    return tier.isLossy() and port != 8085;
}

/// Fail-closed `:8085` lossless firewall for Qwen MoE mode switches (admin `/v1/admin/moe_mode`,
/// per-request model-alias routing, and scheduler hotswap execution).
pub fn validateMoeModeSwitchPolicy(
    tier: hyperdrive.Tier,
    port: u16,
    target: MoeMode,
) error{LossyMoeModeInLosslessTier}!void {
    if (target.isLossy() and !isMoeHotswapAllowedForProfile(tier, port)) {
        return error.LossyMoeModeInLosslessTier;
    }
}

pub const MoeHotswapResult = struct {
    prev_mode: MoeMode,
    moe_mode: MoeMode,
    default_moe_mode: MoeMode,
    reloaded_weights: bool,
    swap_ms: f64,
    hotswap_count: u64,
};

const HotswapTask = struct {
    target: MoeMode,
    update_default: bool,
    force: bool = false,
    done: bool = false,
    rc: i32 = 0,
    elapsed_ms: f64 = 0.0,
    cooldown_rem_ms: f64 = 0.0,
    prev_mode: MoeMode = .nvfp4,
    reloaded: bool = false,
    cond: std.Thread.Condition = .{},
};

pub const SleepWakeOp = enum {
    sleep,
    wake_up,
};

pub const SleepWakeResult = struct {
    sleeping: bool,
    sleep_level: i32,
    elapsed_ms: f64,
    sleep_count: u64,
    already_in_state: bool = false,
};

const SleepWakeTask = struct {
    op: SleepWakeOp,
    level: i32 = 1,
    done: bool = false,
    rc: i32 = 0,
    elapsed_ms: f64 = 0.0,
    already_in_state: bool = false,
    cond: std.Thread.Condition = .{},
};

pub fn effectiveTargetMode(
    desired: ?MoeMode,
    default_mode: MoeMode,
    current_mode: MoeMode,
    allow_request_hotswap: bool,
) MoeMode {
    if (!allow_request_hotswap) return desired orelse current_mode;
    return desired orelse default_mode;
}

pub const AutoSwapDecision = union(enum) {
    none,
    drain_for_swap: MoeMode,
    swap_now: MoeMode,
    wait_cooldown_ns: u64,
};

pub fn computeCooldownRemainingNs(now_ns: i128, last_swap_done_ns: i128, cooldown_ns: i128) i128 {
    if (cooldown_ns <= 0 or last_swap_done_ns <= 0) return 0;
    if (now_ns <= last_swap_done_ns) return cooldown_ns;
    const elapsed = now_ns - last_swap_done_ns;
    return if (elapsed < cooldown_ns) (cooldown_ns - elapsed) else 0;
}

pub fn decideAutoHotswap(
    waiting_targets: []const MoeMode,
    current_mode: MoeMode,
    has_in_flight: bool,
    now_ns: i128,
    last_swap_done_ns: i128,
    cooldown_ns: i128,
    other_wait_since_ns: *i128,
    starve_ns: i128,
    allow_request_hotswap: bool,
) AutoSwapDecision {
    var has_same = false;
    var first_other: ?MoeMode = null;
    for (waiting_targets) |m| {
        if (m == current_mode) {
            has_same = true;
        } else if (first_other == null) {
            first_other = m;
        }
    }
    if (!allow_request_hotswap or first_other == null) {
        other_wait_since_ns.* = 0;
        return .none;
    }
    if (other_wait_since_ns.* == 0) {
        other_wait_since_ns.* = now_ns;
    }
    const rem_cd = computeCooldownRemainingNs(now_ns, last_swap_done_ns, cooldown_ns);
    const in_cooldown = rem_cd > 0;
    const waited_ns = if (now_ns >= other_wait_since_ns.*) (now_ns - other_wait_since_ns.*) else 0;
    const starved = (starve_ns > 0 and waited_ns >= starve_ns);

    if (has_same) {
        if (in_cooldown or !starved) return .none;
        return if (has_in_flight) .{ .drain_for_swap = first_other.? } else .{ .swap_now = first_other.? };
    }
    if (in_cooldown) {
        if (has_in_flight) return .none;
        return .{ .wait_cooldown_ns = @intCast(rem_cd) };
    }
    return if (has_in_flight) .{ .drain_for_swap = first_other.? } else .{ .swap_now = first_other.? };
}

// -----------------------------------------------------------------------------
// Wave-22 Interactive Priority Scheduler Helpers
// -----------------------------------------------------------------------------

inline fn clampNsToI64(ns: i128) i64 {
    if (ns <= 0) return 0;
    if (ns > std.math.maxInt(i64)) return std.math.maxInt(i64);
    return @intCast(ns);
}

pub fn resolveEffectiveMaxSlots(requested: usize, pool_cap: i32) usize {
    const req_clamped = @max(@as(usize, 1), @min(MAX_SLOTS, requested));
    if (pool_cap >= 1) {
        return @min(req_clamped, @as(usize, @intCast(pool_cap)));
    }
    return req_clamped;
}

pub fn clampReserveInteractiveSlots(max_slots: usize, requested: usize) usize {
    if (max_slots <= 1) return 0;
    return @min(requested, max_slots - 1);
}

pub fn resolveInteractiveIdleWindowMs(cfg_ms: u64, env_val: ?[]const u8) u64 {
    if (env_val) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0) {
            if (std.fmt.parseInt(u64, trimmed, 10)) |parsed| {
                return parsed;
            } else |_| {}
        }
    }
    return cfg_ms;
}

pub const SchedulerPriorityStats = struct {
    interactive_active: u64 = 0,
    background_active: u64 = 0,
    interactive_waiting: u64 = 0,
    background_waiting: u64 = 0,
    reserve_interactive_slots: usize = 0,
    interactive_idle_window_ms: u64 = 15_000,
    interactive_preemptions: u64 = 0,
};

pub const AdmissionPolicyInput = struct {
    max_slots: usize,
    reserve_interactive_slots: usize,
    interactive_idle_window_ms: u64,
    interactive_active: usize,
    background_active: usize,
    interactive_waiting: usize,
    interactive_compat_waiting: usize,
    background_waiting: usize,
    has_active_constraint: bool,
    now_ns: i128,
    last_interactive_ns: i128,
};

pub const AdmissionPolicyDecision = struct {
    allow_interactive: bool = true,
    allow_background: bool = true,
    in_interactive_window: bool = false,
    max_interactive_admit: usize = 0,
    max_background_admit: usize = 0,
    drain_for_loop: bool = false,
    interactive_preemption: bool = false,
};

/// Pure Wave-22 admission policy enforcing:
///   1. Strict Interactive Priority: if ANY non-cancelled interactive request is waiting,
///      block all background admission; if no waiting interactive request matches the active
///      `loop_passes` batch constraint, trigger `drain_for_loop` + preemption!
///   2. Idle-Aware Slot Reservation for Background: when no interactive request is waiting,
///      inside the active interactive window (`interactive_active > 0` or within
///      `interactive_idle_window_ms` of `last_interactive_ns`), cap active+prefilling background
///      slots at `max_slots - reserve_interactive_slots`; when idle (e.g. overnight batch), allow
///      background to use 100% of `max_slots`.
pub fn computeAdmissionPolicy(in: AdmissionPolicyInput) AdmissionPolicyDecision {
    const total_active = in.interactive_active + in.background_active;
    const free_total: usize = if (total_active < in.max_slots) in.max_slots - total_active else 0;
    const eff_reserve = clampReserveInteractiveSlots(in.max_slots, in.reserve_interactive_slots);

    const window_ns: i128 = @as(i128, @intCast(in.interactive_idle_window_ms)) * std.time.ns_per_ms;
    const in_window: bool = (in.interactive_active > 0) or
        (in.interactive_waiting > 0) or
        (in.last_interactive_ns > 0 and window_ns > 0 and
            (in.now_ns < in.last_interactive_ns or (in.now_ns - in.last_interactive_ns) < window_ns));

    if (in.interactive_waiting > 0) {
        const need_preempt = in.has_active_constraint and (in.interactive_compat_waiting == 0);
        return .{
            .allow_interactive = true,
            .allow_background = false,
            .in_interactive_window = true,
            .max_interactive_admit = if (need_preempt) 0 else free_total,
            .max_background_admit = 0,
            .drain_for_loop = need_preempt,
            .interactive_preemption = need_preempt,
        };
    }

    const bg_cap: usize = if (in_window) (in.max_slots - eff_reserve) else in.max_slots;
    const bg_headroom: usize = if (in.background_active < bg_cap) bg_cap - in.background_active else 0;
    const max_bg_admit = @min(free_total, bg_headroom);

    return .{
        .allow_interactive = true,
        .allow_background = (max_bg_admit > 0),
        .in_interactive_window = in_window,
        .max_interactive_admit = free_total,
        .max_background_admit = max_bg_admit,
        .drain_for_loop = false,
        .interactive_preemption = false,
    };
}

pub const SamplingParams = struct {
    max_tokens: usize = 2048,
    temperature: f64 = 0.0,
    thinking_temperature: ?f64 = null,
    thinking_cool_after: u32 = 0, // 0 = disabled; >0 anneals thinking_temperature -> thinking_cool_floor after N think tokens
    thinking_cool_floor: ?f64 = null, // null = output temperature
    think_converge: ?bool = null, // null = default ON (STRATA_THINK_CONVERGE=0 disables); false = per-request opt-out
    top_p: f64 = 1.0,
    top_k: i32 = 0,
    min_p: f64 = 0.0,
    repetition_penalty: f64 = 1.0,
    seed: ?u64 = null,
    stops: []const []const u8 = &.{},
    ignore_eos: bool = false,
    desired_moe_mode: ?MoeMode = null,
    is_chat: bool = false,
    started_in_think: bool = false,
    thinking_disabled: bool = false,
    think_guard_enabled: bool = true,
    accept_top_k: ?i32 = null,
    accept_margin: ?f32 = null,
    accept_soft: ?f32 = null,
    return_token_ids: bool = false,
    loop_passes: u8 = 0, // 0 = engine default
    loop_cd_omega: ?f32 = null, // null = engine default
    ponder_on_fork: bool = false, // opt-in per-request adaptive Ponder-on-Fork (T>=2)
    ponder_tau: f32 = 1.40,
    ponder_omega: f32 = 0.0,
    disable_spec: bool = false,
    photon_req_mode: PhotonReqMode = .inherit,
    tool_choice: tool_gram.ToolChoice = .none,
    tools_json: ?[]const std.json.Value = null,
    allowed_tools: ?[]const []const u8 = null,
    parallel_tool_calls: bool = true,
    image_urls: []const []const u8 = &.{},
    media_items: []const vision.MediaItem = &.{},
    force_prefix_save: bool = false, // Tier 5C disagg-pd (X-Strata-Export-State: 1) / Wave 12 (#6a: X-Strata-Cache-Prefix: 1 or agent_id) forces RAM prefix checkpoint even on short turns
    prefill_only: bool = false, // Agentic Zero-Decode Streaming Prefill (POST /v1/prefill or max_tokens == 0)
    ephemeral_prefix: bool = false, // Evict ahead of non-ephemeral entries; skip NVMe offload
    prefix_tag_hash: u64 = 0, // Optional 64-bit hash of prefix_id for DELETE /v1/prefill eviction
    domain_sig_override: ?u64 = null, // Lane H6: optional 64-bit cluster affinity override from AgentFeedBoard
    team_hash: u64 = 0, // Wave 12 (#6b): optional 64-bit team hash from X-Strata-Agent-Team or AgentFeedBoard
    session_id: ?[]const u8 = null, // GCPU Upgrade #2: optional agent session ID for pinned park/resume
    park: bool = false, // GCPU Upgrade #2: automatically park prefix snapshot in AgentParkRegistry on finish
    park_ttl_ms: u64 = 0, // GCPU Upgrade #2: optional park TTL override in ms (0 = registry default)
    branch_group_id: ?[]const u8 = null, // GCPU Upgrade #3: optional K-way branch group ID
    branch_idx: usize = 0, // GCPU Upgrade #3: branch index within branch_group_id
    priority: u8 = 1, // Wave-22: 1 = interactive, 0 = background
    orbital_forced_blocks: []const u32 = &.{}, // Qwen Tier 2 (:8086 only) explicit QSA 4-tok block IDs (overrides live-tail)
    orbital_live_tail: ?qwen_orbital_live.LiveTailRequest = null, // Qwen Tier 2 (:8086 only) live-tail + recalled ORB1 recall
    orbital_query_pos: i32 = -1,
    orbital_max_l1_blk_hint: u32 = 0,
    exact_prefix_opts: http_common.ExactPrefixReqOpts = .{},
    grammar_spec: grammar_req.ParsedGrammarSpec = .none,
};

pub const SubmitParams = SamplingParams;
pub const GenParams = SamplingParams;

pub const DoneStats = struct {
    full_text: []u8,
    finish_reason: []const u8,
    prompt_tokens: usize,
    prefix_cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize = 0,
    prefill_ms: f64,
    decode_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    unsafe_excess_total: f64,
    spec_used: bool,
    batch_used: bool,
    devloop_used: bool = false,
    photon_used: bool = false,
    loop_passes: u8 = 1,
    loop_cd_omega: f32 = 0.0,
    ponder_on_fork: bool = false,
    moe_mode: MoeMode = .nvfp4,
    hotswap_ms: f64 = 0.0,
    queue_wait_ms: f64 = 0.0,
    started_in_think: bool = false,
    think_open_byte_pos: ?usize = null,
    think_close_byte_pos: ?usize = null,
    token_ids: ?[]i32 = null,

    pub fn deinit(self: *DoneStats, allocator: std.mem.Allocator) void {
        allocator.free(self.full_text);
        if (self.token_ids) |tids| allocator.free(tids);
    }
};

pub const StreamEvent = union(enum) {
    admitted: void,
    delta: []u8,
    think_open: void,
    think_close: void,
    tool_call_open: void,
    tool_call_close: void,
    prefix_miss: http_common.PrefixMissInfo,
    done: DoneStats,
    err: []u8,

    pub fn deinit(self: *StreamEvent, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .admitted, .think_open, .think_close, .tool_call_open, .tool_call_close, .prefix_miss => {},
            .delta => |s| allocator.free(s),
            .done => |*d| d.deinit(allocator),
            .err => |s| allocator.free(s),
        }
    }
};

pub const EventQueue = struct {
    allocator: std.mem.Allocator,
    mutex: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},
    items: std.ArrayList(StreamEvent),
    head: usize = 0,

    pub fn init(allocator: std.mem.Allocator) EventQueue {
        return .{
            .allocator = allocator,
            .items = std.ArrayList(StreamEvent).init(allocator),
        };
    }

    pub fn deinit(self: *EventQueue) void {
        while (self.head < self.items.items.len) {
            var ev = self.items.items[self.head];
            ev.deinit(self.allocator);
            self.head += 1;
        }
        self.items.deinit();
    }

    pub fn push(self: *EventQueue, ev: StreamEvent) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        self.items.append(ev) catch {
            var tmp = ev;
            tmp.deinit(self.allocator);
            return;
        };
        self.cond.signal();
    }

    pub fn pop(self: *EventQueue) StreamEvent {
        self.mutex.lock();
        defer self.mutex.unlock();
        while (self.head >= self.items.items.len) {
            self.cond.wait(&self.mutex);
        }
        const ev = self.items.items[self.head];
        self.head += 1;
        if (self.head >= self.items.items.len) {
            self.items.clearRetainingCapacity();
            self.head = 0;
        }
        return ev;
    }

    pub fn popTimeout(self: *EventQueue, timeout_ns: u64) ?StreamEvent {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.head >= self.items.items.len) {
            self.cond.timedWait(&self.mutex, timeout_ns) catch {};
        }
        if (self.head >= self.items.items.len) return null;
        const ev = self.items.items[self.head];
        self.head += 1;
        if (self.head >= self.items.items.len) {
            self.items.clearRetainingCapacity();
            self.head = 0;
        }
        return ev;
    }
};

// -----------------------------------------------------------------------------
// Token sampling (exact match to sample_next_token in strata_openai_server.py)
// -----------------------------------------------------------------------------

pub fn sampleNextToken(
    allocator: std.mem.Allocator,
    logits: []const f32,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    min_p: f64,
    repetition_penalty: f64,
    seen_tokens: *const std.AutoHashMap(i32, void),
    prng: *std.Random.DefaultPrng,
) !i32 {
    if (logits.len == 0) return error.EmptyLogits;

    // Fail-closed NaN / Inf check + argmax
    var argmax_idx: usize = 0;
    var argmax_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > argmax_val) {
            argmax_val = v;
            argmax_idx = i;
        }
    }
    if (temperature <= 0.0 or top_k == 1) {
        return @intCast(argmax_idx);
    }

    const n = logits.len;
    const scores = try allocator.alloc(f64, n);
    defer allocator.free(scores);

    const inv_temp = 1.0 / temperature;
    var max_s: f64 = -std.math.inf(f64);
    for (logits, 0..) |lv, i| {
        var s: f64 = @floatCast(lv);
        if (repetition_penalty != 1.0 and seen_tokens.contains(@intCast(i))) {
            s = if (s > 0.0) (s / repetition_penalty) else (s * repetition_penalty);
        }
        s *= inv_temp;
        scores[i] = s;
        if (s > max_s) max_s = s;
    }

    const Cand = struct { idx: u32, val: f64 };
    var cands = std.ArrayList(Cand).init(allocator);
    defer cands.deinit();

    // Filter out negligible tail (exp(-40) ~ 4e-18) so sorting is fast even for 248K vocab!
    const cutoff_s = max_s - 40.0;
    for (scores, 0..) |s, i| {
        if (s >= cutoff_s) {
            try cands.append(.{ .idx = @intCast(i), .val = s });
        }
    }
    if (cands.items.len == 0) return @intCast(argmax_idx);

    std.mem.sort(Cand, cands.items, {}, struct {
        fn gt(_: void, a: Cand, b: Cand) bool {
            return a.val > b.val;
        }
    }.gt);

    if (top_k > 0 and @as(usize, @intCast(top_k)) < cands.items.len) {
        cands.items.len = @intCast(top_k);
    }

    var psum: f64 = 0.0;
    for (cands.items) |*c| {
        c.val = @exp(c.val - max_s);
        psum += c.val;
    }
    if (!std.math.isFinite(psum) or psum <= 0.0) return @intCast(argmax_idx);

    for (cands.items) |*c| c.val /= psum;

    if (min_p > 0.0) {
        const thresh = cands.items[0].val * min_p;
        var keep: usize = 1;
        while (keep < cands.items.len and cands.items[keep].val >= thresh) : (keep += 1) {}
        cands.items.len = keep;
    }

    if (top_p > 0.0 and top_p < 1.0) {
        var cdf: f64 = 0.0;
        var keep: usize = 0;
        for (cands.items) |c| {
            cdf += c.val;
            keep += 1;
            if (cdf >= top_p) break;
        }
        cands.items.len = @max(@as(usize, 1), keep);
    }

    var psum2: f64 = 0.0;
    for (cands.items) |c| psum2 += c.val;
    if (psum2 <= 0.0) return @intCast(cands.items[0].idx);

    const u = prng.random().float(f64) * psum2;
    var acc: f64 = 0.0;
    for (cands.items) |c| {
        acc += c.val;
        if (u <= acc) return @intCast(c.idx);
    }
    return @intCast(cands.items[cands.items.len - 1].idx);
}

// -----------------------------------------------------------------------------
// Stop sequence trimming
// -----------------------------------------------------------------------------

pub fn trimStopSequences(text: []const u8, stops: []const []const u8) struct { slice: []const u8, hit: bool } {
    var earliest: ?usize = null;
    for (stops) |s| {
        if (s.len == 0) continue;
        if (std.mem.indexOf(u8, text, s)) |pos| {
            if (earliest == null or pos < earliest.?) earliest = pos;
        }
    }
    if (earliest) |e| return .{ .slice = text[0..e], .hit = true };
    return .{ .slice = text, .hit = false };
}

/// Returns the longest prefix of `text` that cannot be part of an incomplete stop sequence
/// in `stops`, preventing multi-token stop sequences (e.g. `"\n"` + `"```"` or split `"</tool_call>"`)
/// from leaking partial prefix bytes mid-burst before the stop token completes.
pub fn trimStopPrefixHoldback(text: []const u8, stops: []const []const u8) []const u8 {
    var hold: usize = 0;
    for (stops) |s| {
        if (s.len <= 1) continue;
        const max_p = @min(text.len, s.len - 1);
        var k: usize = max_p;
        while (k > hold) : (k -= 1) {
            if (std.mem.eql(u8, text[text.len - k ..], s[0..k])) {
                hold = k;
                break;
            }
        }
    }
    return text[0 .. text.len - hold];
}

fn stopSliceMatchesTag(stops: []const []const u8, tag: []const u8) bool {
    for (stops) |s| {
        if (s.len > 0 and std.mem.eql(u8, s, tag)) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// LRU Host-RAM Prefix Snapshot Cache
// -----------------------------------------------------------------------------

pub const PrefixCacheStats = struct {
    entries: usize,
    capacity: usize,
    est_bytes: usize = 0,
    max_bytes: usize = 0,
    hits: u64,
    misses: u64,
    saved_tokens: u64,
};

pub const VmmKvStats = struct {
    enabled: bool = false,
    mapped_bytes: i64 = 0,
    cap_bytes: i64 = 0,
    warm_cap_bytes: i64 = 0,
    free_cache_bytes: i64 = 0,
    peak_bytes: i64 = 0,
};

pub fn computeYarnTier(need_ctx: usize, orig_max_pos: usize, max_yarn_factor: f32, dynamic_enabled: bool) u16 {
    const max_yf: f64 = @max(1.0, @as(f64, max_yarn_factor));
    if (!dynamic_enabled) {
        return @intFromFloat(@round(max_yf));
    }
    const omp: usize = @max(@as(usize, 1), orig_max_pos);
    if (need_ctx <= omp) return 1;
    var tier: f64 = 1.0;
    const need_f: f64 = @floatFromInt(need_ctx);
    const omp_f: f64 = @floatFromInt(omp);
    while (tier < max_yf and need_f > omp_f * tier) {
        tier *= 2.0;
    }
    return @intFromFloat(@round(@min(tier, max_yf)));
}

pub fn quantizeLoopCdKey(loop_passes: u8, omega: f32) u16 {
    if (loop_passes < 2 or !std.math.isFinite(omega) or omega <= 0.0) return 0;
    const clamped = @min(omega, 1.0);
    return @intFromFloat(@round(clamped * 1000.0));
}

const PrefixEntry = struct {
    tokens: []i32,
    last_tok: i32 = 0,
    mid_tok: i32 = 0,
    snap_id: i32,
    est_bytes: usize = 0,
    is_sys_boundary: bool = false,
    yarn_tier: u16 = 1,
    loop_passes: u8 = 1,
    loop_cd_key: u16 = 0,
    vision_hash: [32]u8 = [_]u8{0} ** 32,
    has_last_hidden: bool = false,
    cached_argmax_tok: i32 = -1,
    ephemeral: bool = false,
    tag_hash: u64 = 0,
};

pub const PutPrefixOpts = struct {
    has_last_hidden: bool = false,
    cached_argmax_tok: i32 = -1,
    ephemeral: bool = false,
    tag_hash: u64 = 0,
};

pub const PrefixCache = struct {
    allocator: std.mem.Allocator,
    lib: *const cabi.StrataLib,
    eng_handle: *anyopaque,
    max_entries: usize,
    max_bytes: usize,
    bytes_per_token: usize,
    fixed_snap_bytes: usize,
    total_bytes: usize = 0,
    min_prefix_tokens: usize,
    entries: std.ArrayList(PrefixEntry), // LRU order: 0 = oldest, last = MRU
    seen_hashes: [256]u64 = [_]u64{0} ** 256,
    seen_pos: usize = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    saved_tokens: u64 = 0,
    park_registry: ?*agent_pb.AgentParkRegistry = null,
    branch_mgr: ?*agent_pb.BranchGroupManager = null,

    pub fn attachGcpuCoordinators(
        self: *PrefixCache,
        park_reg: ?*agent_pb.AgentParkRegistry,
        branch_mgr: ?*agent_pb.BranchGroupManager,
    ) void {
        self.park_registry = park_reg;
        self.branch_mgr = branch_mgr;
    }

    fn isSnapPinned(self: *const PrefixCache, snap_id: i32) bool {
        if (snap_id < 0) return false;
        const idx: usize = @intCast(snap_id);
        if (self.park_registry) |pr| {
            if (pr.isPinned(idx)) return true;
        }
        if (self.branch_mgr) |bm| {
            if (bm.isSharedPrefixActive(idx)) return true;
        }
        return false;
    }

    fn notifySnapEvicted(self: *PrefixCache, snap_id: i32) void {
        if (snap_id < 0) return;
        const idx: usize = @intCast(snap_id);
        if (self.park_registry) |pr| {
            _ = pr.releaseByPrefixIdx(idx);
        }
    }

    fn findEntryBySnapId(self: *const PrefixCache, snap_id: i32) ?PrefixEntry {
        if (snap_id <= 0) return null;
        for (self.entries.items) |e| {
            if (e.snap_id == snap_id) return e;
        }
        return null;
    }

    pub fn findEntryByTagHash(
        self: *const PrefixCache,
        tag_hash: u64,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
    ) ?PrefixEntry {
        if (tag_hash == 0 or self.max_entries == 0 or self.entries.items.len == 0) return null;
        var best: ?PrefixEntry = null;
        for (self.entries.items) |e| {
            if (e.tag_hash != tag_hash) continue;
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, e.tokens.len) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (best == null or e.tokens.len > best.?.tokens.len) {
                best = e;
            }
        }
        return best;
    }

    fn estimateBytes(self: *const PrefixCache, n_toks: usize) usize {
        return self.fixed_snap_bytes + n_toks * self.bytes_per_token;
    }

    fn hashPrefix(tokens: []const i32) u64 {
        const n = @min(tokens.len, 64);
        var h = std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.sliceAsBytes(tokens[0..n]));
        if (h == 0) h = 1;
        return h;
    }

    fn noteAndCheckRepeat(self: *PrefixCache, tokens: []const i32) bool {
        if (tokens.len < self.min_prefix_tokens) return false;
        const h = hashPrefix(tokens);
        for (self.seen_hashes) |sh| {
            if (sh == h) return true;
        }
        self.seen_hashes[self.seen_pos] = h;
        self.seen_pos = (self.seen_pos + 1) & 255;
        return false;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        lib: *const cabi.StrataLib,
        eng_handle: *anyopaque,
        max_entries: usize,
        min_prefix_tokens: usize,
        max_bytes: usize,
        bytes_per_token: usize,
        fixed_snap_bytes: usize,
    ) PrefixCache {
        return .{
            .allocator = allocator,
            .lib = lib,
            .eng_handle = eng_handle,
            .max_entries = max_entries,
            .max_bytes = max_bytes,
            .bytes_per_token = bytes_per_token,
            .fixed_snap_bytes = fixed_snap_bytes,
            .min_prefix_tokens = @max(@as(usize, 1), min_prefix_tokens),
            .entries = std.ArrayList(PrefixEntry).init(allocator),
        };
    }

    fn clear(self: *PrefixCache) void {
        for (self.entries.items) |e| {
            self.notifySnapEvicted(e.snap_id);
            self.lib.strata_prefix_free(self.eng_handle, e.snap_id);
            self.allocator.free(e.tokens);
        }
        self.entries.clearRetainingCapacity();
        self.total_bytes = 0;
    }

    fn clearLoopedEntries(self: *PrefixCache) usize {
        var w: usize = 0;
        var freed: usize = 0;
        for (self.entries.items) |e| {
            if (e.loop_passes >= 2) {
                self.notifySnapEvicted(e.snap_id);
                self.lib.strata_prefix_free(self.eng_handle, e.snap_id);
                self.allocator.free(e.tokens);
                self.total_bytes -|= e.est_bytes;
                freed += 1;
            } else {
                self.entries.items[w] = e;
                w += 1;
            }
        }
        self.entries.items.len = w;
        return freed;
    }

    pub fn deinit(self: *PrefixCache) void {
        self.clear();
        self.entries.deinit();
    }

    const PrefixHit = struct {
        snap_id: i32,
        prefix_len: usize,
        is_exact: bool = false,
        has_last_hidden: bool = false,
        cached_argmax_tok: i32 = -1,
    };

    fn findLongestStrictPrefix(self: *PrefixCache, tokens: []const i32, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16) ?PrefixHit {
        return self.findLongestStrictPrefixVis(tokens, yarn_tier, loop_passes, loop_cd_key, &.{});
    }

    fn findLongestStrictPrefixVis(self: *PrefixCache, tokens: []const i32, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16, vis_spans: []const vision.ImageSpanHash) ?PrefixHit {
        return self.findLongestPrefixVis(tokens, yarn_tier, loop_passes, loop_cd_key, vis_spans, false, false, false, false);
    }

    fn findLongestPrefixVis(
        self: *PrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        allow_exact: bool,
        for_prefill_only: bool,
        can_resume_hidden: bool,
        can_tier_a: bool,
    ) ?PrefixHit {
        const min_len: usize = if (allow_exact) 1 else 2;
        if (self.max_entries == 0 or tokens.len < min_len or self.entries.items.len == 0) {
            self.misses += 1;
            return null;
        }
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.entries.items, 0..) |e, idx| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (klen == 0 or klen > tokens.len or klen <= best_len) continue;
            if (klen == tokens.len) {
                if (!allow_exact) continue;
                if (!for_prefill_only) {
                    const ok_exact = e.has_last_hidden and (can_resume_hidden or (can_tier_a and e.cached_argmax_tok >= 0));
                    if (!ok_exact) continue;
                }
            }
            if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (std.mem.eql(i32, tokens[0..klen], e.tokens)) {
                best_idx = idx;
                best_len = klen;
            }
        }
        if (best_idx) |idx| {
            const entry = self.entries.orderedRemove(idx);
            self.entries.append(entry) catch unreachable;
            self.hits += 1;
            self.saved_tokens += best_len;
            return .{
                .snap_id = entry.snap_id,
                .prefix_len = best_len,
                .is_exact = (best_len == tokens.len),
                .has_last_hidden = entry.has_last_hidden,
                .cached_argmax_tok = entry.cached_argmax_tok,
            };
        }
        self.misses += 1;
        return null;
    }

    /// Read-only longest-prefix lookup (no LRU mutation, no hit/miss counter mutation).
    fn peekLongestPrefixVis(
        self: *const PrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        allow_exact: bool,
        for_prefill_only: bool,
        can_resume_hidden: bool,
        can_tier_a: bool,
    ) ?PrefixHit {
        const min_len: usize = if (allow_exact) 1 else 2;
        if (self.max_entries == 0 or tokens.len < min_len or self.entries.items.len == 0) return null;
        var best_entry: ?PrefixEntry = null;
        var best_len: usize = 0;
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (klen == 0 or klen > tokens.len or klen <= best_len) continue;
            if (klen == tokens.len) {
                if (!allow_exact) continue;
                if (!for_prefill_only) {
                    const ok_exact = e.has_last_hidden and (can_resume_hidden or (can_tier_a and e.cached_argmax_tok >= 0));
                    if (!ok_exact) continue;
                }
            }
            if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (std.mem.eql(i32, tokens[0..klen], e.tokens)) {
                best_entry = e;
                best_len = klen;
            }
        }
        if (best_entry) |entry| {
            return .{
                .snap_id = entry.snap_id,
                .prefix_len = best_len,
                .is_exact = (best_len == tokens.len),
                .has_last_hidden = entry.has_last_hidden,
                .cached_argmax_tok = entry.cached_argmax_tok,
            };
        }
        return null;
    }

    fn hasExactEntryWithoutResumeVis(
        self: *const PrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        can_resume_hidden: bool,
        can_tier_a: bool,
    ) bool {
        if (self.max_entries == 0 or tokens.len == 0 or self.entries.items.len == 0) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse return false;
        const last_tok = tokens[tokens.len - 1];
        const mid_tok = tokens[tokens.len >> 1];
        var saw_exact = false;
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            if (e.tokens.len != tokens.len or e.last_tok != last_tok or e.mid_tok != mid_tok) continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (!std.mem.eql(i32, tokens, e.tokens)) continue;
            saw_exact = true;
            const ok_exact = e.has_last_hidden and (can_resume_hidden or (can_tier_a and e.cached_argmax_tok >= 0));
            if (ok_exact) return false;
        }
        return saw_exact;
    }

    fn hasExactResumePrefixVis(
        self: *const PrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        can_resume_hidden: bool,
        can_tier_a: bool,
    ) bool {
        if (self.max_entries == 0 or tokens.len == 0 or self.entries.items.len == 0) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse return false;
        const last_tok = tokens[tokens.len - 1];
        const mid_tok = tokens[tokens.len >> 1];
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            if (e.tokens.len != tokens.len or e.last_tok != last_tok or e.mid_tok != mid_tok) continue;
            if (!e.has_last_hidden) continue;
            if (!can_resume_hidden and !(can_tier_a and e.cached_argmax_tok >= 0)) continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (std.mem.eql(i32, tokens, e.tokens)) return true;
        }
        return false;
    }

    fn hasStrictPrefix(self: *const PrefixCache, tokens: []const i32, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16) bool {
        return self.hasStrictPrefixVis(tokens, yarn_tier, loop_passes, loop_cd_key, &.{});
    }

    fn hasStrictPrefixVis(self: *const PrefixCache, tokens: []const i32, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16, vis_spans: []const vision.ImageSpanHash) bool {
        if (self.max_entries == 0 or tokens.len < 2 or self.entries.items.len == 0) return false;
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (klen == 0 or klen >= tokens.len) continue;
            if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (std.mem.eql(i32, tokens[0..klen], e.tokens)) return true;
        }
        return false;
    }

    fn hasKey(self: *const PrefixCache, tokens: []const i32, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16) bool {
        return self.hasKeyVis(tokens, yarn_tier, loop_passes, loop_cd_key, &.{});
    }

    fn hasKeyVis(self: *const PrefixCache, tokens: []const i32, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16, vis_spans: []const vision.ImageSpanHash) bool {
        if (tokens.len == 0) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse return false;
        const last_tok = tokens[tokens.len - 1];
        const mid_tok = tokens[tokens.len >> 1];
        for (self.entries.items) |e| {
            if (e.yarn_tier == yarn_tier and e.loop_passes == loop_passes and
                e.loop_cd_key == loop_cd_key and
                e.tokens.len == tokens.len and
                e.last_tok == last_tok and e.mid_tok == mid_tok and
                std.mem.eql(u8, &e.vision_hash, &vh) and
                std.mem.eql(i32, e.tokens, tokens)) return true;
        }
        return false;
    }

    fn evictBySnapId(self: *PrefixCache, snap_id: i32) bool {
        if (snap_id <= 0) return false;
        for (self.entries.items, 0..) |e, i| {
            if (e.snap_id == snap_id and !e.is_sys_boundary and !self.isSnapPinned(e.snap_id)) {
                self.notifySnapEvicted(e.snap_id);
                self.lib.strata_prefix_free(self.eng_handle, e.snap_id);
                self.allocator.free(e.tokens);
                self.total_bytes -|= e.est_bytes;
                _ = self.entries.orderedRemove(i);
                return true;
            }
        }
        return false;
    }

    pub fn evictEntries(
        self: *PrefixCache,
        tokens_opt: ?[]const i32,
        tag_hash: u64,
        evict_children: bool,
    ) engine_vtable.PrefixEvictResult {
        var res = engine_vtable.PrefixEvictResult{};
        if (tokens_opt == null and tag_hash == 0) return res;
        var w: usize = 0;
        for (self.entries.items) |e| {
            var matched = false;
            if (tag_hash != 0 and e.tag_hash == tag_hash) {
                matched = true;
            }
            if (!matched) {
                if (tokens_opt) |toks| {
                    if (toks.len > 0) {
                        if (evict_children) {
                            if (e.tokens.len >= toks.len and std.mem.eql(i32, e.tokens[0..toks.len], toks)) {
                                matched = true;
                            }
                        } else {
                            if (e.tokens.len == toks.len and std.mem.eql(i32, e.tokens, toks)) {
                                matched = true;
                            }
                        }
                    }
                }
            }
            const active_branch_pinned: bool = if (e.snap_id >= 0)
                (if (self.branch_mgr) |bm| bm.isSharedPrefixActive(@intCast(e.snap_id)) else false)
            else
                false;
            if (matched and !active_branch_pinned) {
                self.notifySnapEvicted(e.snap_id);
                self.lib.strata_prefix_free(self.eng_handle, e.snap_id);
                self.allocator.free(e.tokens);
                self.total_bytes -|= e.est_bytes;
                res.evicted += 1;
                res.freed_bytes += e.est_bytes;
            } else {
                self.entries.items[w] = e;
                w += 1;
            }
        }
        self.entries.items.len = w;
        return res;
    }

    pub fn put(self: *PrefixCache, tokens: []const i32, snap_id: i32, is_sys_boundary: bool, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16) bool {
        return self.putVis(tokens, snap_id, is_sys_boundary, yarn_tier, loop_passes, loop_cd_key, &.{});
    }

    fn putVis(self: *PrefixCache, tokens: []const i32, snap_id: i32, is_sys_boundary: bool, yarn_tier: u16, loop_passes: u8, loop_cd_key: u16, vis_spans: []const vision.ImageSpanHash) bool {
        return self.putVisEx(tokens, snap_id, is_sys_boundary, yarn_tier, loop_passes, loop_cd_key, vis_spans, .{});
    }

    pub fn putVisEx(
        self: *PrefixCache,
        tokens: []const i32,
        snap_id: i32,
        is_sys_boundary: bool,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        opts: PutPrefixOpts,
    ) bool {
        if (snap_id <= 0) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse {
            self.lib.strata_prefix_free(self.eng_handle, snap_id);
            return false;
        };
        const est_b = self.estimateBytes(tokens.len);
        if (self.max_entries == 0 or (self.max_bytes > 0 and est_b > self.max_bytes)) {
            self.lib.strata_prefix_free(self.eng_handle, snap_id);
            return false;
        }
        var keep_sys = is_sys_boundary;
        // Remove existing duplicate key in the same YaRN tier, loop pass count, LoopCD omega & vision hash if present
        for (self.entries.items, 0..) |e, i| {
            if (e.yarn_tier == yarn_tier and e.loop_passes == loop_passes and
                e.loop_cd_key == loop_cd_key and
                std.mem.eql(u8, &e.vision_hash, &vh) and
                std.mem.eql(i32, e.tokens, tokens))
            {
                keep_sys = keep_sys or e.is_sys_boundary;
                self.notifySnapEvicted(e.snap_id);
                self.lib.strata_prefix_free(self.eng_handle, e.snap_id);
                self.allocator.free(e.tokens);
                self.total_bytes -|= e.est_bytes;
                _ = self.entries.orderedRemove(i);
                break;
            }
        }
        // Grandparent branch pruning: when extending a conversation branch in the same YaRN tier, loop_passes, LoopCD omega, keep the single
        // longest non-sys strict prefix (immediate parent, needed by parallel forked calls)
        // and immediately free any strictly shorter superseded non-sys ancestors (T_{k-2}, ...).
        if (!keep_sys) {
            var longest_parent_len: usize = 0;
            for (self.entries.items) |e| {
                if (e.is_sys_boundary or e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
                const klen = e.tokens.len;
                if (klen < tokens.len and klen > longest_parent_len) {
                    const pvh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
                    if (std.mem.eql(u8, &e.vision_hash, &pvh) and std.mem.eql(i32, tokens[0..klen], e.tokens)) {
                        longest_parent_len = klen;
                    }
                }
            }
            if (longest_parent_len > 0) {
                var w: usize = 0;
                for (self.entries.items) |e| {
                    const vis_match = if (e.tokens.len < tokens.len)
                        (if (vision.computeVisionPrefixHash(vis_spans, e.tokens.len)) |gvh| std.mem.eql(u8, &e.vision_hash, &gvh) else false)
                    else
                        false;
                    const is_grandparent = (!e.is_sys_boundary) and
                        (!self.isSnapPinned(e.snap_id)) and
                        (e.yarn_tier == yarn_tier) and
                        (e.loop_passes == loop_passes) and
                        (e.loop_cd_key == loop_cd_key) and
                        vis_match and
                        (e.tokens.len < longest_parent_len) and
                        (e.tokens.len < tokens.len) and
                        std.mem.eql(i32, tokens[0..e.tokens.len], e.tokens);
                    if (is_grandparent) {
                        self.notifySnapEvicted(e.snap_id);
                        self.lib.strata_prefix_free(self.eng_handle, e.snap_id);
                        self.allocator.free(e.tokens);
                        self.total_bytes -|= e.est_bytes;
                    } else {
                        self.entries.items[w] = e;
                        w += 1;
                    }
                }
                self.entries.items.len = w;
            }
        }
        const duped = self.allocator.dupe(i32, tokens) catch {
            self.lib.strata_prefix_free(self.eng_handle, snap_id);
            return false;
        };
        const last_tok: i32 = if (duped.len > 0) duped[duped.len - 1] else 0;
        const mid_tok: i32 = if (duped.len > 0) duped[duped.len >> 1] else 0;
        self.entries.append(.{
            .tokens = duped,
            .last_tok = last_tok,
            .mid_tok = mid_tok,
            .snap_id = snap_id,
            .est_bytes = est_b,
            .is_sys_boundary = keep_sys,
            .yarn_tier = yarn_tier,
            .loop_passes = loop_passes,
            .loop_cd_key = loop_cd_key,
            .vision_hash = vh,
            .has_last_hidden = opts.has_last_hidden,
            .cached_argmax_tok = opts.cached_argmax_tok,
            .ephemeral = opts.ephemeral,
            .tag_hash = opts.tag_hash,
        }) catch {
            self.allocator.free(duped);
            self.lib.strata_prefix_free(self.eng_handle, snap_id);
            return false;
        };
        self.total_bytes += est_b;
        // Pin up to min(max_entries / 2, 4) system-prompt boundaries AND skip entries
        // pinned by AgentParkRegistry or active BranchGroupManager groups; enforce BOTH
        // max_entries AND max_bytes! Prefer evicting `ephemeral == true` entries first!
        const pin_limit = @min(self.max_entries / 2, @as(usize, 4));
        while (self.entries.items.len > self.max_entries or
            (self.max_bytes > 0 and self.total_bytes > self.max_bytes and self.entries.items.len > 1))
        {
            var sys_cnt: usize = 0;
            for (self.entries.items) |e| {
                if (e.is_sys_boundary) sys_cnt += 1;
            }
            // Never evict the entry we just inserted (last element)
            const last_idx = self.entries.items.len - 1;
            var victim_opt: ?usize = null;

            // Pass 0: Prefer oldest ephemeral (non-sys, unpinned) entry before any non-ephemeral entry
            for (self.entries.items[0..last_idx], 0..) |e, i| {
                if (e.ephemeral and !e.is_sys_boundary and !self.isSnapPinned(e.snap_id)) {
                    victim_opt = i;
                    break;
                }
            }
            // Pass 1: Prefer oldest non-sys (when sys_cnt <= pin_limit) and non-pinned entry
            if (victim_opt == null) {
                for (self.entries.items[0..last_idx], 0..) |e, i| {
                    if (sys_cnt <= pin_limit and e.is_sys_boundary) continue;
                    if (self.isSnapPinned(e.snap_id)) continue;
                    victim_opt = i;
                    break;
                }
            }
            // Pass 2: If all non-sys entries are pinned, evict oldest unpinned entry before touching pinned ones
            if (victim_opt == null) {
                for (self.entries.items[0..last_idx], 0..) |e, i| {
                    if (!self.isSnapPinned(e.snap_id)) {
                        victim_opt = i;
                        break;
                    }
                }
            }
            // Pass 3: All victim candidates are pinned -> preempt oldest parked session to free a slot!
            if (victim_opt == null) {
                if (self.park_registry) |pr| {
                    while (pr.preemptOldestPinned()) |preempted| {
                        if (preempted.slot_now_unpinned) {
                            for (self.entries.items[0..last_idx], 0..) |e, i| {
                                if (e.snap_id >= 0 and @as(usize, @intCast(e.snap_id)) == preempted.prefix_cache_idx and
                                    !self.isSnapPinned(e.snap_id))
                                {
                                    victim_opt = i;
                                    break;
                                }
                            }
                            if (victim_opt != null) break;
                        }
                    }
                }
            }
            const victim_idx = victim_opt orelse 0;
            const old = self.entries.orderedRemove(victim_idx);
            self.notifySnapEvicted(old.snap_id);
            self.lib.strata_prefix_free(self.eng_handle, old.snap_id);
            self.allocator.free(old.tokens);
            self.total_bytes -|= old.est_bytes;
        }
        return true;
    }

    fn stats(self: *const PrefixCache) PrefixCacheStats {
        return .{
            .entries = self.entries.items.len,
            .capacity = self.max_entries,
            .est_bytes = self.total_bytes,
            .max_bytes = self.max_bytes,
            .hits = self.hits,
            .misses = self.misses,
            .saved_tokens = self.saved_tokens,
        };
    }
};

// -----------------------------------------------------------------------------
// Request State (Ref-counted between HTTP worker thread & Scheduler thread)
// -----------------------------------------------------------------------------

pub const PendingThinkClose = enum {
    none,
    saw_close,
    saw_close_nl1,
};

pub const GenRequest = struct {
    allocator: std.mem.Allocator,
    ref_count: std.atomic.Value(u32),
    prompt_tokens: []i32,
    domain_sig: u64 = 0,
    team_hash: u64 = 0,
    n_gen: usize,
    need_ctx: i32 = 0,
    yarn_tier: u16 = 1,
    loop_passes: u8 = 1,
    loop_cd_omega: f32 = 0.0,
    loop_cd_key: u16 = 0,
    priority: u8 = 1, // Wave-22: 1 = interactive, 0 = background
    ponder_on_fork: bool = false,
    ponder_tau: f32 = 1.40,
    ponder_omega: f32 = 0.0,
    ponder_used: bool = false,
    temperature: f64,
    thinking_temperature: ?f64 = null,
    thinking_cool_after: u32 = 0,
    thinking_cool_floor: ?f64 = null,
    think_converge: bool = false,
    think_converged: bool = false,
    top_p: f64,
    top_k: i32,
    min_p: f64,
    repetition_penalty: f64,
    stops: [][]u8,
    ignore_eos: bool = false,
    desired_moe_mode: ?MoeMode = null,
    is_chat: bool = false,
    started_in_think: bool = false,
    thinking_disabled: bool = false,
    in_thinking: bool = false,
    think_guard_enabled: bool = true,
    return_token_ids: bool = false,
    eos_guard_saves: u32 = 0,
    pending_think_close: PendingThinkClose = .none,
    accept_top_k: ?i32 = null,
    accept_margin: ?f32 = null,
    accept_soft: ?f32 = null,
    want_spec: bool,
    needs_sampling: bool,
    prng: std.Random.DefaultPrng,
    event_q: EventQueue,
    cancelled: std.atomic.Value(bool),

    // Scheduler-exclusive runtime state
    slot_id: i32 = -1,
    cur_tok: i32 = 0,
    pos: i32 = 0,
    prefill_pos: usize = 0,
    prefill_t0_ns: i128 = 0,
    prefilling: bool = false,
    gen_ids: std.ArrayList(i32),
    seen_tokens: std.AutoHashMap(i32, void),
    pending_raw: std.ArrayList(u8),
    decoded_text: std.ArrayList(u8),
    emitted_text: std.ArrayList(u8),
    queued_emitted_len: usize = 0,
    coalesce_deltas: bool = false,
    devloop_bursts: u32 = 0,
    finish_reason: []const u8 = "length",
    done: bool = false,
    prefill_ms: f64 = 0.0,
    prefix_cached_tokens: usize = 0,
    prefix_seen_repeat: bool = false,
    use_qsa_prefill: bool = false,
    photon_req_mode: PhotonReqMode = .inherit,
    photon_used: bool = false,
    orbital_forced_blocks: ?[]u32 = null,
    orbital_query_pos: i32 = -1,
    orbital_max_l1_blk_hint: u32 = 0,
    orbital_published_slot: i32 = -1,
    save_sys_boundary: usize = 0,
    save_full_boundary: usize = 0,
    saved_prefix_snap_id: i32 = 0,
    force_prefix_save: bool = false,
    prefill_only: bool = false,
    ephemeral_prefix: bool = false,
    prefix_tag_hash: u64 = 0,
    exact_prefix_opts: http_common.ExactPrefixReqOpts = .{},
    exact_prefix_hit: bool = false,
    exact_has_last_hidden: bool = false,
    exact_cached_argmax: i32 = -1,
    decode_t0_ns: i128 = 0,
    spec_used: bool = false,
    batch_used: bool = false,
    devloop_used: bool = false,
    submitted_ns: i128 = 0,
    queue_wait_ms: f64 = 0.0,
    hotswap_ms: f64 = 0.0,
    served_moe_mode: MoeMode = .nvfp4,
    think_open_byte_pos: ?usize = null,
    think_close_byte_pos: ?usize = null,
    think_tokens: usize = 0,
    rep_loop_count: u32 = 0,
    content_start_idx: usize = 0,
    content_tokens: usize = 0,
    content_rep_loop_count: u32 = 0,
    in_tool_call: bool = false,
    spec_ema_alpha: f32 = 0.75,
    spec_ema_acc: f32 = 3.0,
    spec_ema_trials: f32 = 4.0,
    spec_round: u64 = 0,
    spec_seed: u64 = 0,
    ban_in_think_tok: i32 = -1,
    ban_tool_call_always: bool = false,
    tool_grammar: ?tool_gram.ToolGrammarState = null,
    async_grammar_magic: u64 = ASYNC_GRAMMAR_REQ_MAGIC,
    pending_async_eval: ?grammar_worker.AnyGrammarEvaluator = null,
    async_grammar_host_eval: ?grammar_worker.AnyGrammarEvaluator = null,
    async_grammar_wanted: bool = false,
    async_grammar_armed: bool = false,
    async_grammar_gen: u64 = 0,
    async_grammar_slot: i32 = -1,
    async_grammar_is_tool: bool = false,
    // Lazy Shadow Suffix + wide cursor cache (100% dormant unless shadow cues fire)
    shadow_prompt_utf8: ?[]u8 = null,
    shadow_prompt_decoded: bool = false,
    shadow_json_toks: ?[]i32 = null,
    shadow_json_built: bool = false,
    shadow_diff_plus_toks: ?[]i32 = null,
    shadow_diff_minus_toks: ?[]i32 = null,
    shadow_diff_built: bool = false,
    shadow_strip_toks: ?[]i32 = null,
    shadow_strip_built: bool = false,
    shadow_line_strip_checked: bool = false,
    shadow_cues: u32 = shadow_mod.ShadowCueFlags.NONE,
    shadow_cursor_end: usize = 0,
    shadow_cursor_gen_len: usize = 0,
    shadow_cursor_active: bool = false,
    session_id: ?[]u8 = null,
    park_on_finish: bool = false,
    park_ttl_ms: u64 = 0,
    branch_group_id: ?[]u8 = null,
    branch_idx: usize = 0,
    branch_attached: bool = false,
    matched_prefix_snap_id: i32 = 0,

    // Multimodal Vision per-request state (preprocessed on HTTP thread, ViT-encoded on scheduler thread)
    vis_images: []vision.ProcessedImage = &.{},
    vis_spans: []vision.ImageSpanHash = &.{},
    vis_tok_idx: []i32 = &.{},
    mrope_pos3: []i32 = &.{},
    rope_delta: i32 = 0,

    pub fn hasVision(self: *const GenRequest) bool {
        return self.vis_spans.len > 0;
    }

    pub fn release(self: *GenRequest) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.allocator;
            if (self.tool_grammar) |*tg| tg.deinit();
            if (self.pending_async_eval) |*ev| ev.deinit(alloc);
            if (self.async_grammar_host_eval) |*ev| ev.deinit(alloc);
            if (self.shadow_prompt_utf8) |s| alloc.free(s);
            if (self.shadow_json_toks) |s| alloc.free(s);
            if (self.shadow_diff_plus_toks) |s| alloc.free(s);
            if (self.shadow_diff_minus_toks) |s| alloc.free(s);
            if (self.shadow_strip_toks) |s| alloc.free(s);
            if (self.session_id) |sid| alloc.free(sid);
            if (self.branch_group_id) |gid| alloc.free(gid);
            if (self.orbital_forced_blocks) |ob| alloc.free(ob);
            for (self.vis_images) |*vi| vi.deinit(alloc);
            if (self.vis_images.len > 0) alloc.free(self.vis_images);
            if (self.vis_spans.len > 0) alloc.free(self.vis_spans);
            if (self.vis_tok_idx.len > 0) alloc.free(self.vis_tok_idx);
            if (self.mrope_pos3.len > 0) alloc.free(self.mrope_pos3);
            alloc.free(self.prompt_tokens);
            for (self.stops) |s| alloc.free(s);
            alloc.free(self.stops);
            self.gen_ids.deinit();
            self.seen_tokens.deinit();
            self.pending_raw.deinit();
            self.decoded_text.deinit();
            self.emitted_text.deinit();
            self.event_q.deinit();
            alloc.destroy(self);
        }
    }
};

// -----------------------------------------------------------------------------
// Serving Engine
// -----------------------------------------------------------------------------

pub const GraceCorpusHealthStats = struct {
    enabled: bool = false,
    is_mmap: bool = false,
    tokens: usize = 0,
    files: usize = 0,
    mem_mib: f64 = 0.0,
    lookups: u64 = 0,
    hits: u64 = 0,
    tokens_proposed: u64 = 0,
};

pub const GcpuOsHealthStats = struct {
    tool_shield_active: bool = false,
    tool_shield_spoofs_blocked: u64 = 0,
    park: agent_pb.ParkStats = .{},
    branches: agent_pb.BranchStats = .{},
    cost_planner: batch_affinity.CostPlannerStats = (batch_affinity.CostPlannedScheduler.init(.{})).snapshotStats(),
};

// -----------------------------------------------------------------------------
// Wave-24 FERN Measure-Balanced Dual-Bank KV (-ln 2) + Adaptive Halting Helpers
// -----------------------------------------------------------------------------

pub const FERN_DUAL_BANK_DEFAULT_W: i32 = 256;
pub const FERN_DUAL_BANK_MIN_W: i32 = 32;
pub const FERN_DUAL_BANK_MAX_W: i32 = 2048;

pub const FernDualBankConfig = struct {
    enabled: bool = false,
    window_w: i32 = FERN_DUAL_BANK_DEFAULT_W,
    halt_eps: f32 = 0.0,
};

pub const FernDualBankHealthStats = struct {
    enabled: bool = false,
    window_w: i32 = FERN_DUAL_BANK_DEFAULT_W,
    halt_eps: f32 = 0.0,
    kv_bytes_saved: i64 = 0,
    tokens_halted: i64 = 0,
    passes_saved: i64 = 0,
};

pub const FernCliError = error{
    MissingFlagValue,
    InvalidFernWindowW,
    InvalidFernHaltEps,
};

pub fn parseFernDualBankWindowW(raw: []const u8) FernCliError!i32 {
    const w = std.fmt.parseInt(i32, raw, 10) catch return error.InvalidFernWindowW;
    if (w < FERN_DUAL_BANK_MIN_W or w > FERN_DUAL_BANK_MAX_W) return error.InvalidFernWindowW;
    return w;
}

pub fn parseFernHaltEps(raw: []const u8) FernCliError!f32 {
    const eps = std.fmt.parseFloat(f32, raw) catch return error.InvalidFernHaltEps;
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidFernHaltEps;
    return eps;
}

pub fn parseFernDualBankCliArgs(args: []const []const u8) FernCliError!FernDualBankConfig {
    var out: FernDualBankConfig = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--loop-dual-bank-kv")) {
            out.enabled = true;
        } else if (std.mem.eql(u8, a, "--loop-dual-bank-w")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            out.window_w = try parseFernDualBankWindowW(args[i]);
        } else if (std.mem.eql(u8, a, "--loop-fern-halt-eps")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            out.halt_eps = try parseFernHaltEps(args[i]);
        }
    }
    return out;
}

pub const FernConfigureOutcome = enum {
    skipped_disabled,
    configured,
    unsupported_symbol,
    failed,
};

pub fn configureFernDualBankOnHandle(
    lib: *const cabi.StrataLib,
    eng_handle: *anyopaque,
    cfg: FernDualBankConfig,
) FernConfigureOutcome {
    if (!cfg.enabled) return .skipped_disabled;
    const cfg_fn = lib.strata_configure_fern_dual_bank orelse return .unsupported_symbol;
    const rc = cfg_fn(eng_handle, 1, cfg.window_w, cfg.halt_eps);
    return if (rc == 0) .configured else .failed;
}

pub fn queryFernDualBankStatsOnHandle(
    lib: *const cabi.StrataLib,
    eng_handle: *anyopaque,
    cfg: FernDualBankConfig,
) FernDualBankHealthStats {
    var out: FernDualBankHealthStats = .{
        .enabled = false,
        .window_w = cfg.window_w,
        .halt_eps = cfg.halt_eps,
        .kv_bytes_saved = 0,
        .tokens_halted = 0,
        .passes_saved = 0,
    };
    const st_fn = lib.strata_get_fern_dual_bank_stats orelse return out;
    var kv_saved: i64 = 0;
    var tok_halted: i64 = 0;
    var pass_saved: i64 = 0;
    const rc = st_fn(eng_handle, &kv_saved, &tok_halted, &pass_saved);
    if (rc >= 0) {
        out.enabled = (rc != 0);
        out.kv_bytes_saved = kv_saved;
        out.tokens_halted = tok_halted;
        out.passes_saved = pass_saved;
    }
    return out;
}

pub const HealthSnapshot = struct {
    status_ok: bool,
    mode: Mode,
    moe_mode: MoeMode,
    default_moe_mode: MoeMode,
    hotswap_supported: bool,
    allow_request_hotswap: bool,
    hotswap_cooldown_ms: u64,
    cooldown_remaining_ms: f64,
    hotswap_count: u64,
    last_hotswap_ms: f64,
    max_context: i32,
    orig_max_pos: usize = 262144,
    max_yarn_factor: f32 = 1.0,
    dynamic_yarn: bool = false,
    loop_pack_loaded: bool = false,
    default_loop_passes: u8 = 1,
    max_loop_passes: u8 = 1,
    default_loop_cd_omega: f32 = 0.0,
    loop_core_start: i32 = 0,
    loop_core_end: i32 = 0,
    loop_halt_eps_enabled: bool = false,
    loop_halt_eps_by_pass: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    photon_loaded: bool = false,
    photon_mode: PhotonServerMode = .always,
    photon_compress_factor: i32 = 0,
    photon_threshold: i32 = 0,
    photon_lazy_spans: i32 = 0,
    photon_front_anchor: i32 = 0,
    photon_tail_exact: i32 = 0,
    photon_adaptive_r_thresh: f32 = 0.0,
    photon_decode_lazy: bool = false,
    photon_vram_bytes: i64 = 0,
    photon_c4_loaded: bool = false,
    photon_adaptive_r_c4: f32 = 0.0,
    photon_c4_weight_bytes: i64 = 0,
    vision_loaded: bool = false,
    vision_mode: VisionMode = .off,
    vision_vram_bytes: i64 = 0,
    video_max_tokens: usize = vision.DEFAULT_VIDEO_MAX_TOKENS,
    max_slots: usize,
    active_slots: usize,
    prefill_chunk: usize,
    prefix_cache: PrefixCacheStats,
    prefix_cache_disk: nvme_pck.DiskCacheStats = .{},
    grace_soc: grace_soc.GraceSocStats = .{},
    grace_corpus: GraceCorpusHealthStats = .{},
    batch_affinity_enabled: bool = true,
    affinity_reorders: u64 = 0,
    affinity_starvation_overrides: u64 = 0,
    vmm_kv: VmmKvStats,
    has_mtp: bool,
    draft_k: i32,
    batch_draft_k: i32,
    adaptive_batch_draft_k: bool = false,
    mtp_draft_vocab: i32,
    tree_spec: i32,
    suffix_lookup: bool,
    device_loop: bool,
    unsafe_excess_total: f64,
    runtime_stats: cabi.RuntimeStats,
    hyperdrive: hyperdrive.HyperdriveHealthStats = .{},
    scheduler: SchedulerPriorityStats = .{},
    gcpu_os: GcpuOsHealthStats = .{},
    fern_dual_bank: FernDualBankHealthStats = .{},
    orbital_stats: cabi.StrataQwenOrbitalStats = .{},
    sleeping: bool = false,
    sleep_level: i32 = 0,
    sleep_on_idle_sec: u64 = 0,
    sleep_count: u64 = 0,
    last_sleep_ms: f64 = 0.0,
    last_wake_ms: f64 = 0.0,
    kv_codec: ?cabi.StrataKvCodecStats = null,
    async_grammar: ?cabi.StrataAsyncGrammarStats = null,
};

pub const EngineConfig = struct {
    served_models: []const []const u8,
    mode: Mode = .neutr,
    draft_k: i32 = 4,
    batch_draft_k: i32 = 3,
    adaptive_batch_draft_k: bool = false,
    spec_min_p: f32 = 0.0,
    spec_greedy_max_temp: f64 = 0.0,
    default_thinking_temperature: ?f64 = null,
    default_max_tokens: usize = 16384,
    default_enable_thinking: bool = false,
    default_reasoning_effort: []const u8 = "xhigh",
    max_slots: usize = 8,
    prefill_chunk: usize = 512,
    prefix_cache_slots: usize = 8,
    prefix_cache_max_mb: usize = 0, // 0 = auto 12288 MiB when max_context > 131200, else count-only
    prefix_cache_dir: []const u8 = "", // Tier 5B NVMe persistent prefix checkpoints (opt-in via --prefix-cache-dir)
    prefix_cache_disk_gb: f64 = 24.0,
    prefix_cache_disk_min_tokens: usize = 4096,
    model_fingerprint_salt: []const u8 = "",
    kv_dtype_str: []const u8 = "fp16",
    ple_io_ram: bool = false,
    ple_shard_path: []const u8 = "",
    grace_suffix_enabled: bool = true,
    grace_ple_prefetch_enabled: bool = true,
    grace_corpus_dir: []const u8 = "",
    grace_corpus_max_mb: usize = grace_corpus.CORPUS_DEFAULT_MAX_MB,
    grace_corpus_mmap: []const u8 = "",
    batch_affinity_enabled: bool = true,
    team_affinity_bonus: f32 = batch_affinity.DEFAULT_TEAM_BONUS_WEIGHT,
    min_prefix_tokens: usize = 16,
    qsa_enabled: bool = false,
    nvfp4_vmm_cap_mib: i64 = 0, // 0 = preserve startup VMM cap (or 24576 fallback)
    nvfp4_vmm_warm_mib: i64 = -1, // <0 = preserve startup VMM warm cap (or 16384 fallback)
    nvfp4_prefix_max_mb: usize = 0, // 0 = preserve startup prefix_cache_max_mb (or 6144 fallback)
    fast_vmm_cap_mib: i64 = 40960,
    fast_vmm_warm_mib: i64 = 28672,
    fast_prefix_max_mb: usize = 12288,
    fast_prune_thresh: f32 = 0.90,
    fast_prune_min_k: i32 = 5,
    allow_request_hotswap: bool = false,
    hotswap_cooldown_ms: u64 = 30_000,
    hotswap_starve_ms: u64 = 30_000,
    spec_mode: SpecMode = .exact,
    adaptive_depth: bool = true,
    think_guard_enabled: bool = true,
    has_dflash2: bool = false,
    has_vision: bool = false,
    vision_mode: VisionMode = .dynamic,
    vision_max_pixels: usize = 4194304,
    video_max_tokens: usize = vision.DEFAULT_VIDEO_MAX_TOKENS,
    vision_allow_file_uri: bool = false,
    default_loop_cd_omega: f32 = 0.0,
    fern_dual_bank: FernDualBankConfig = .{},
    photon_mode: PhotonServerMode = .always,
    hyperdrive_cfg: hyperdrive.PresetConfig = hyperdrive.forTier(.lossless),
    /// Server bind port (defaults to 8085 fail-safe lossless port; 3-bit MoE hotswap requires :8086 + lossy tier).
    server_port: u16 = 8085,
    model_dir: []const u8 = "",
    reserve_interactive_slots: usize = 1,
    interactive_idle_window_ms: u64 = 15_000,
    orbital_c2c_armed: bool = false,
    orbital_tier_commit_hash: u64 = 0,
    sleep_on_idle_sec: u64 = 0,
    sleep_level: i32 = 1,
    lossless_kv_compression: http_common.KvCodecMode = .off,
    kv_codec_sms: ?i32 = null,
    kv_codec_green_ctx: bool = false,
    kv_codec_green_ctx_set: bool = false,
    async_grammar: http_common.AsyncGrammarMode = .auto,
};

pub const PrefixDiskPruneStats = struct {
    tmp_removed: usize = 0,
    orphans_removed: usize = 0,
    quota_evicted: usize = 0,
    bytes_freed: u64 = 0,
    remaining_files: usize = 0,
    remaining_bytes: u64 = 0,
};

/// P0-Ops: Scan `dir_path` for `*.tmp` and `*.ntrpck` prefix-cache files:
///   1. Always deletes crash-leftover `*.tmp` files.
///   2. When `prune_all_untracked == true` and `tracked_names != null`, deletes any `*.ntrpck`
///      file absent from `tracked_names` (orphaned prior-restart/prior-model or corrupt files
///      not indexed by `NvmePrefixCache.scanDirectoryLocked`).
///   3. When `max_bytes > 0` and total surviving `*.ntrpck` bytes exceed `max_bytes`, evicts
///      untracked files before tracked files, oldest `mtime` first, until total bytes <= `max_bytes`.
pub fn prunePrefixCacheDiskFiles(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    max_bytes: u64,
    tracked_names: ?*const std.StringHashMap(void),
    prune_all_untracked: bool,
) PrefixDiskPruneStats {
    var st = PrefixDiskPruneStats{};
    if (dir_path.len == 0) return st;

    var dir = std.fs.cwd().openDir(dir_path, .{ .iterate = true }) catch return st;
    defer dir.close();

    const DiskFileRec = struct {
        name: []u8,
        size: u64,
        mtime: i128,
        tracked: bool,
    };
    var survivors = std.ArrayList(DiskFileRec).init(allocator);
    defer {
        for (survivors.items) |rec| allocator.free(rec.name);
        survivors.deinit();
    }

    var total_bytes: u64 = 0;
    var it = dir.iterate();
    while (it.next() catch null) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.endsWith(u8, entry.name, ".tmp")) {
            const fsz: u64 = if (dir.statFile(entry.name)) |fst| fst.size else |_| 0;
            dir.deleteFile(entry.name) catch continue;
            st.tmp_removed += 1;
            st.bytes_freed += fsz;
            continue;
        }
        if (!std.mem.endsWith(u8, entry.name, nvme_pck.FILE_EXT)) continue;

        const fst = dir.statFile(entry.name) catch continue;
        const is_tracked: bool = if (tracked_names) |tm| tm.contains(entry.name) else true;
        if (prune_all_untracked and !is_tracked) {
            dir.deleteFile(entry.name) catch continue;
            st.orphans_removed += 1;
            st.bytes_freed += fst.size;
            continue;
        }
        const name_dup = allocator.dupe(u8, entry.name) catch continue;
        survivors.append(.{
            .name = name_dup,
            .size = fst.size,
            .mtime = fst.mtime,
            .tracked = is_tracked,
        }) catch {
            allocator.free(name_dup);
            continue;
        };
        total_bytes += fst.size;
    }

    if (max_bytes > 0 and total_bytes > max_bytes and survivors.items.len > 0) {
        std.mem.sort(DiskFileRec, survivors.items, {}, struct {
            fn lessThan(_: void, a: DiskFileRec, b: DiskFileRec) bool {
                if (a.tracked != b.tracked) return !a.tracked;
                if (a.mtime != b.mtime) return a.mtime < b.mtime;
                return std.mem.lessThan(u8, a.name, b.name);
            }
        }.lessThan);

        var kept_count: usize = survivors.items.len;
        for (survivors.items) |rec| {
            if (total_bytes <= max_bytes) break;
            dir.deleteFile(rec.name) catch continue;
            total_bytes -|= rec.size;
            st.bytes_freed += rec.size;
            if (!rec.tracked) {
                st.orphans_removed += 1;
            } else {
                st.quota_evicted += 1;
            }
            kept_count -|= 1;
        }
        st.remaining_files = kept_count;
    } else {
        st.remaining_files = survivors.items.len;
    }
    st.remaining_bytes = total_bytes;
    return st;
}

fn pruneNvmePrefixCacheDir(
    allocator: std.mem.Allocator,
    dpc: *nvme_pck.NvmePrefixCache,
    prune_all_untracked: bool,
) PrefixDiskPruneStats {
    dpc.mu.lock();
    defer dpc.mu.unlock();

    var tracked = std.StringHashMap(void).init(allocator);
    defer tracked.deinit();
    for (dpc.entries.items) |e| {
        tracked.put(e.file_name, {}) catch {};
    }

    const st = prunePrefixCacheDiskFiles(allocator, dpc.dir_path, dpc.max_bytes, &tracked, prune_all_untracked);

    if (st.quota_evicted > 0) {
        var dir_opt = std.fs.cwd().openDir(dpc.dir_path, .{}) catch null;
        defer if (dir_opt) |*d| d.close();
        if (dir_opt) |d| {
            var keep: usize = 0;
            var new_total: u64 = 0;
            for (dpc.entries.items) |e| {
                if (d.statFile(e.file_name)) |_| {
                    dpc.entries.items[keep] = e;
                    new_total += e.file_bytes;
                    keep += 1;
                } else |_| {
                    dpc.allocator.free(e.file_name);
                    dpc.allocator.free(e.tokens);
                }
            }
            dpc.entries.items.len = keep;
            dpc.total_disk_bytes = new_total;
        }
    }
    return st;
}

pub fn pruneNvmePrefixCacheOnStartup(
    allocator: std.mem.Allocator,
    dpc: *nvme_pck.NvmePrefixCache,
) PrefixDiskPruneStats {
    const st = pruneNvmePrefixCacheDir(allocator, dpc, true);
    if (st.tmp_removed > 0 or st.orphans_removed > 0 or st.quota_evicted > 0) {
        std.log.info(
            "[NVME-PREFIX-CACHE] Startup prune dir={s}: removed {d} orphaned + {d} quota-evicted + {d} tmp files (freed {d:.1} MiB, remaining={d} files / {d:.1} MiB, limit={d:.1} GiB)",
            .{
                dpc.dir_path,
                st.orphans_removed,
                st.quota_evicted,
                st.tmp_removed,
                @as(f64, @floatFromInt(st.bytes_freed)) / (1024.0 * 1024.0),
                st.remaining_files,
                @as(f64, @floatFromInt(st.remaining_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(dpc.max_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
    }
    return st;
}

pub const NeuTRServingEngine = struct {
    allocator: std.mem.Allocator,
    lib: *const cabi.StrataLib,
    eng_handle: *anyopaque,
    model_cfg: cabi.Qwen38Config,
    tokenizer: *const tok_mod.Tokenizer,
    cfg: EngineConfig,
    created_ts: i64,
    max_slots: usize,
    orig_max_pos: usize = 262144,
    max_yarn_factor: f32 = 1.0,
    dynamic_yarn_enabled: bool = false,
    loop_pack_loaded: bool = false,
    default_loop_passes: u8 = 1,
    max_loop_passes: u8 = 1,
    default_loop_cd_omega: f32 = 0.0,
    loop_core_start: i32 = 0,
    loop_core_end: i32 = 0,
    loop_halt_eps_enabled: bool = false,
    loop_halt_eps_by_pass: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    photon_loaded: bool = false,
    photon_mode: PhotonServerMode = .always,
    photon_compress_factor: i32 = 0,
    photon_threshold: usize = 0,
    photon_lazy_spans: i32 = 0,
    photon_front_anchor: i32 = 0,
    photon_tail_exact: i32 = 0,
    photon_adaptive_r_thresh: f32 = 0.0,
    photon_decode_lazy: bool = false,
    photon_vram_bytes: i64 = 0,
    photon_c4_loaded: bool = false,
    photon_adaptive_r_c4: f32 = 0.0,
    photon_c4_weight_bytes: i64 = 0,
    think_max_rds: i32 = DEVLOOP_DEFAULT_MAX_RDS,
    think_dk_dl: i32 = 15,
    out_max_rds_override: ?i32 = null,
    out_dk_dl: i32 = 15,
    burst_sse_coalesce: bool = false,

    prefix_cache: PrefixCache,
    disk_prefix_cache: ?*nvme_pck.NvmePrefixCache = null,
    disk_kv_dtype: nvme_pck.KvDtype = .fp16,
    grace_suffix: grace_soc.GraceSlotSuffixPool,
    grace_ple: *grace_soc.GracePlePrefetcher,
    grace_corpus_idx: ?*grace_corpus.GraceCorpusIndex = null,
    grace_corpus_lookups: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    grace_corpus_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    grace_corpus_tokens_proposed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    batch_affinity_enabled: bool = true,
    team_affinity_bonus: f32 = batch_affinity.DEFAULT_TEAM_BONUS_WEIGHT,
    affinity_reorders: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    affinity_starvation_overrides: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    // Lane W1 / GCPU-2 & GCPU-3: Token-ID Shield, Cost-Planned Scheduler, Agent Park & K-Way Branching
    tool_ids: tool_shield.ToolTokenIds = .{},
    spoof_attempts_blocked: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cost_planner: batch_affinity.CostPlannedScheduler = batch_affinity.CostPlannedScheduler.init(.{}),
    park_registry: agent_pb.AgentParkRegistry,
    branch_mgr: agent_pb.BranchGroupManager,
    session_last_snap: std.StringHashMap(i32), // guarded by gpu_access_mu (bounded <= 256)

    cond_mu: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},
    gpu_access_mu: std.Thread.Mutex = .{}, // Serializes live GPU/PrefixCache access between schedulerLoop & Tier 5C disagg handoff
    waiting: std.ArrayList(*GenRequest),
    waiting_flag: std.atomic.Value(bool),
    // P1-2: Breaks SpecDevLoop ONLY when an interactive request or admin barrier/stop is pending
    // (never stays stuck true while background batch requests sit deferred by `defer_for_priority`!).
    interactive_waiting_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    // Lock-free admin/shutdown barrier flag (pending_hotswap or stop_flag only — never queued requests).
    // On max_slots == 1, queued interactive requests cannot be admitted until r0 finishes anyway.
    admin_barrier_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    stop_flag: std.atomic.Value(bool),

    // Zero-restart NVFP4 <-> Q3_32 MoE hotswap state
    hotswap_api_mu: std.Thread.Mutex = .{},
    pending_hotswap: ?*HotswapTask = null,
    current_moe_mode: MoeMode = .nvfp4,
    default_moe_mode: MoeMode = .nvfp4,
    hotswap_supported: bool = false,
    last_hotswap_done_ns: i128 = 0,
    other_mode_wait_since_ns: i128 = 0,
    nvfp4_vmm_cap_mib: i64 = 24576,
    nvfp4_vmm_warm_mib: i64 = 16384,
    nvfp4_prefix_max_bytes: usize = 6144 * 1024 * 1024,
    fast_prefix_max_bytes: usize = 12288 * 1024 * 1024,

    // Zero-Recapture VMM GPU Sleep & Wake state
    sleep_api_mu: std.Thread.Mutex = .{},
    pending_sleep_wake: ?*SleepWakeTask = null,
    is_sleeping: bool = false,
    current_sleep_level: i32 = 0,
    digit0_tok_id: i32 = -1,

    // Wave-22 Interactive Priority Scheduler + Idle-Aware Slot Reservation
    reserve_interactive_slots: usize = 0,
    interactive_idle_window_ms: u64 = 15_000,
    last_interactive_ns: std.atomic.Value(i64) = std.atomic.Value(i64).init(0),
    interactive_active: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    background_active: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    interactive_waiting: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    background_waiting: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    interactive_preemptions: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    // Cached health telemetry guarded by status_mu so /health never blocks decode!
    status_mu: std.Thread.Mutex = .{},
    active_count: usize = 0,
    latched_unsafe_excess: f64 = 0.0,
    cached_stats: cabi.RuntimeStats = .{},
    cached_pc_stats: PrefixCacheStats = .{ .entries = 0, .capacity = 0, .est_bytes = 0, .max_bytes = 0, .hits = 0, .misses = 0, .saved_tokens = 0 },
    cached_disk_pc_stats: nvme_pck.DiskCacheStats = .{},
    cached_grace_stats: grace_soc.GraceSocStats = .{},
    cached_vmm_stats: VmmKvStats = .{},
    cached_fern_dual_bank: FernDualBankHealthStats = .{},
    cached_moe_mode: MoeMode = .nvfp4,
    cached_default_moe_mode: MoeMode = .nvfp4,
    cached_hotswap_count: u64 = 0,
    cached_last_hotswap_ms: f64 = 0.0,
    cached_last_hotswap_done_ns: i128 = 0,
    cached_cost_planner_stats: batch_affinity.CostPlannerStats = (batch_affinity.CostPlannedScheduler.init(.{})).snapshotStats(),
    cached_orbital_stats: cabi.StrataQwenOrbitalStats = .{},
    cached_hd_cstats: hyperdrive.HyperdriveCStats = .{},
    hd_stats_poll_enabled: bool = false,
    hd_stats_valid: bool = false,
    cached_sleeping: bool = false,
    cached_sleep_level: i32 = 0,
    cached_sleep_count: u64 = 0,
    cached_last_sleep_ms: f64 = 0.0,
    cached_last_wake_ms: f64 = 0.0,
    codec_grammar_magic: u64 = CODEC_GRAMMAR_STATE_MAGIC,
    kv_codec_stats_poll_enabled: bool = false,
    async_grammar_cabi_enabled: bool = false,
    async_grammar_stats_poll_enabled: bool = false,
    async_grammar_eos_ids: [16]u32 = [_]u32{0} ** 16,
    async_grammar_eos_len: usize = 0,
    token_vocab_view: ?grammar_rx.TokenVocabView = null,
    async_grammar_mu: std.Thread.Mutex = .{},
    async_grammar_worker: ?*grammar_worker.AsyncGrammarWorker = null,
    grammar_cache: ?grammar_worker.CompiledGrammarCache = null,
    async_grammar_next_gen: u64 = 1,
    cached_kv_codec_stats: cabi.StrataKvCodecStats = .{},
    kv_codec_stats_valid: bool = false,
    cached_async_grammar_stats: cabi.StrataAsyncGrammarStats = .{},
    async_grammar_stats_valid: bool = false,

    free_slots: std.ArrayList(i32),
    batch_slot_owned: [MAX_SLOTS]bool = [_]bool{false} ** MAX_SLOTS,
    vocab_grammar_idx: tool_gram.VocabGrammarIndex,
    host_grammar_scratch: []u32,
    grammar_draft_host_buf: []u32 = &.{},
    grammar_draft_cb_registered: bool = false,
    grammar_spec_enabled: bool = true,
    grammar_draft_slots: [MAX_SLOTS]?*GenRequest = [_]?*GenRequest{null} ** MAX_SLOTS,
    devloop: ?*anyopaque = null,
    orbital_c2c_armed: bool = false,
    orbital_tier_commit_hash: u64 = 0,
    devloop_cap: usize = 0,
    sched_thread: ?std.Thread = null,

    pub fn init(
        allocator: std.mem.Allocator,
        lib: *const cabi.StrataLib,
        eng_handle: *anyopaque,
        model_cfg: cabi.Qwen38Config,
        tokenizer: *const tok_mod.Tokenizer,
        cfg: EngineConfig,
    ) !*NeuTRServingEngine {
        const self = try allocator.create(NeuTRServingEngine);
        errdefer allocator.destroy(self);

        // Wave-24: Configure strictly opt-in FERN Dual-Bank KV BEFORE slot pool init so extra-pass
        // full-attention KV is never allocated when --loop-dual-bank-kv is enabled!
        switch (configureFernDualBankOnHandle(lib, eng_handle, cfg.fern_dual_bank)) {
            .skipped_disabled => {},
            .configured => {},
            .unsupported_symbol => {
                std.log.warn("[ZIG-STRATA] --loop-dual-bank-kv requested, but loaded strata library lacks strata_configure_fern_dual_bank; continuing with default KV", .{});
            },
            .failed => {
                std.log.warn("[ZIG-STRATA] strata_configure_fern_dual_bank failed (window_w={d}, halt_eps={d:.6}); continuing with fallback KV", .{
                    cfg.fern_dual_bank.window_w,
                    cfg.fern_dual_bank.halt_eps,
                });
            },
        }

        const requested_max_slots = @max(@as(usize, 1), @min(MAX_SLOTS, cfg.max_slots));
        var max_slots: usize = requested_max_slots;
        if (max_slots > 1 or lib.strata_slot_spec_step_batch_ex != null) {
            const actual = lib.strata_slot_pool_init(eng_handle, @intCast(max_slots));
            max_slots = resolveEffectiveMaxSlots(requested_max_slots, actual);
        }

        const eff_reserve_interactive = clampReserveInteractiveSlots(max_slots, cfg.reserve_interactive_slots);
        const eff_idle_window_ms = resolveInteractiveIdleWindowMs(cfg.interactive_idle_window_ms, std.posix.getenv("STRATA_INTERACTIVE_IDLE_MS"));

        if (model_cfg.use_cuda != 0 and model_cfg.use_cuda_graph != 0) {
            if (lib.strata_warmup_batch_graphs) |warmup_fn| {
                const warm_k = effectiveWarmupK(cfg);
                const tw0 = std.time.nanoTimestamp();
                var n_cap = warmup_fn(eng_handle, @intCast(max_slots), warm_k);
                if (cfg.adaptive_batch_draft_k and model_cfg.has_mtp != 0 and max_slots >= 7) {
                    const k_med = computeAdaptiveBatchDraftK(8, cfg.draft_k);
                    if (k_med > 0 and k_med != warm_k) {
                        n_cap += warmup_fn(eng_handle, @intCast(max_slots), k_med);
                    }
                }
                const tw_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - tw0)) / 1_000_000.0;
                std.log.info("[ZIG-STRATA] Pre-warmed {d} CUDA graphs (slots={d}, draft_k={d}, adaptive_batch_k={}) in {d:.0} ms", .{
                    n_cap,
                    max_slots,
                    warm_k,
                    cfg.adaptive_batch_draft_k,
                    tw_ms,
                });
            }
        }

        var free_slots = std.ArrayList(i32).init(allocator);
        errdefer free_slots.deinit();
        for (0..max_slots) |s| try free_slots.append(@intCast(s));

        // Release any warmup KV pages so VMM starts cleanly at 0.0 MiB physical idle!
        lib.strata_reset(eng_handle);
        if (lib.strata_slot_release) |rel_fn| {
            for (0..max_slots) |s| rel_fn(eng_handle, @intCast(s));
        }

        var st: cabi.RuntimeStats = .{};
        lib.strata_get_stats(eng_handle, &st);
        var vmm_st: VmmKvStats = .{};
        if (lib.strata_get_vmm_stats) |vmm_fn| {
            vmm_st.enabled = (vmm_fn(eng_handle, &vmm_st.mapped_bytes, &vmm_st.cap_bytes, &vmm_st.free_cache_bytes, &vmm_st.peak_bytes) != 0);
        }
        if (vmm_st.enabled) {
            if (lib.strata_get_vmm_warm_cap) |wc_fn| {
                vmm_st.warm_cap_bytes = wc_fn(eng_handle);
            }
        }

        // Query initial MoE quantization mode and hotswap capability from C++ engine
        var init_moe_mode: MoeMode = if (model_cfg.lm_head.qtype == 51) .w3_qad else .nvfp4;
        var hotswap_ok = false;
        const hotswap_profile_allowed = isMoeHotswapAllowedForProfile(cfg.hyperdrive_cfg.tier, cfg.server_port);
        if (init_moe_mode != .w3_qad) {
            if (lib.strata_get_moe_info) |mi_fn| {
                var c_mode: i32 = 0;
                var m_thresh: f32 = 0.0;
                var m_min_k: i32 = 0;
                var m_max_k: i32 = 0;
                var exp_vram: i64 = 0;
                const sup = mi_fn(eng_handle, &c_mode, &m_thresh, &m_min_k, &m_max_k, &exp_vram);
                hotswap_ok = (sup != 0) and (lib.strata_hotswap_moe != null) and hotswap_profile_allowed;
                if (c_mode == 1) {
                    init_moe_mode = if (m_thresh > 0.0) .q3_32_pruned else .q3_32;
                } else {
                    init_moe_mode = .nvfp4;
                }
            }
        }
        if (!hotswap_profile_allowed and (init_moe_mode == .q3_32 or init_moe_mode == .q3_32_pruned)) {
            std.log.err(
                "FAIL-CLOSED LOSSLESS VIOLATION: Qwen 3-bit MoE mode '{s}' is forbidden on :8085 / --hyperdrive {s} (port={d}); use --hyperdrive superluminal on :8086",
                .{ init_moe_mode.asStr(), cfg.hyperdrive_cfg.tier.asStr(), cfg.server_port },
            );
            return error.LossyMoeModeInLosslessTier;
        }
        var eff_cfg = cfg;
        if (!hotswap_profile_allowed) {
            eff_cfg.allow_request_hotswap = false;
        }
        const nvfp4_vmm_cap_mib: i64 = if (cfg.nvfp4_vmm_cap_mib > 0)
            cfg.nvfp4_vmm_cap_mib
        else if (init_moe_mode == .nvfp4 and vmm_st.cap_bytes > 0)
            @divTrunc(vmm_st.cap_bytes, 1024 * 1024)
        else
            24576;
        const nvfp4_vmm_warm_mib: i64 = if (cfg.nvfp4_vmm_warm_mib >= 0)
            cfg.nvfp4_vmm_warm_mib
        else if (init_moe_mode == .nvfp4 and vmm_st.warm_cap_bytes > 0)
            @divTrunc(vmm_st.warm_cap_bytes, 1024 * 1024)
        else
            16384;

        // Compute exact per-token snapshot byte footprint + safe host-RAM budget for >131K contexts
        const n_full_u: usize = @intCast(@max(@as(i32, 0), model_cfg.n_full));
        const n_lin_u: usize = @intCast(@max(@as(i32, 0), model_cfg.n_linear));
        const hkv_u: usize = @intCast(@max(@as(i32, 1), model_cfg.n_kv_heads));
        const hd_u: usize = @intCast(@max(@as(i32, 1), model_cfg.head_dim));
        const mtp_l: usize = if (model_cfg.has_mtp != 0) 1 else 0;
        var scale_info: cabi.StrataScaleInfo = .{};
        if (lib.strata_get_scale_info) |si_fn| si_fn(eng_handle, &scale_info);
        const kv_per_head_b: usize = if (scale_info.kv_is_fp16 == 3)
            (hd_u + (hd_u / 8) + 8) // NVFP4 KV: K+V packed (hd/2 each) + E4M3 blk scales (hd/16 each) + FP32 s2 (4B each)
        else if (scale_info.kv_is_fp16 == 1)
            (hd_u * 4) // FP16 KV: K+V (2*hd each)
        else
            (hd_u * 2 + 8); // FP8 KV: K+V (hd each) + FP32 scale (4B each)
        const bpt: usize = (n_full_u + mtp_l) * hkv_u * kv_per_head_b + (if (cfg.qsa_enabled) n_full_u * 64 else 0);
        const fixed_b: usize = n_lin_u *
            @as(usize, @intCast(@max(@as(i32, 1), model_cfg.gdn_value_heads))) *
            @as(usize, @intCast(@max(@as(i32, 1), model_cfg.gdn_key_dim))) *
            @as(usize, @intCast(@max(@as(i32, 1), model_cfg.gdn_value_dim))) * 2 + (8 * 1024 * 1024);
        const pc_max_mb: usize = if (cfg.prefix_cache_max_mb > 0)
            cfg.prefix_cache_max_mb
        else if (model_cfg.max_context > 131200)
            12288 // 12 GiB default cap at 262K..1M so huge prefix snapshots never OOM host RAM!
        else
            0;
        const pc_max_bytes: usize = pc_max_mb * 1024 * 1024;
        const nvfp4_pc_bytes: usize = (if (cfg.nvfp4_prefix_max_mb > 0)
            cfg.nvfp4_prefix_max_mb
        else if (init_moe_mode == .nvfp4 and pc_max_mb > 0)
            pc_max_mb
        else
            6144) * 1024 * 1024;
        const fast_pc_bytes: usize = (if (cfg.fast_prefix_max_mb > 0)
            cfg.fast_prefix_max_mb
        else
            12288) * 1024 * 1024;

        var dl_handle: ?*anyopaque = null;
        var dl_cap: usize = 0;
        if (model_cfg.use_cuda != 0) {
            if (lib.strata_devloop_create) |dl_create| {
                const cap_i32: i32 = @intCast(@min(@as(usize, 4096), @as(usize, @intCast(@max(@as(i32, 1), model_cfg.max_context)))));
                var err_buf: [256]u8 = [_]u8{0} ** 256;
                dl_handle = dl_create(eng_handle, cap_i32, &err_buf, @intCast(err_buf.len));
                if (dl_handle != null) {
                    dl_cap = @intCast(cap_i32);
                    std.log.info("[ZIG-STRATA] On-device CUDA Conditional Graph loop ACTIVE (cap={d}, 1 graph/request)", .{dl_cap});
                } else {
                    const err_len = std.mem.indexOfScalar(u8, &err_buf, 0) orelse err_buf.len;
                    std.log.info("[ZIG-STRATA] On-device CUDA loop disabled: {s}", .{err_buf[0..err_len]});
                }
            }
        }

        var yarn_omp_f: f32 = 262144.0;
        var yarn_max_f: f32 = 1.0;
        var yarn_dyn_i: i32 = 0;
        if (lib.strata_get_yarn_info) |yi_fn| {
            _ = yi_fn(eng_handle, &yarn_omp_f, &yarn_max_f, &yarn_dyn_i);
        }
        const orig_max_pos_u: usize = @intFromFloat(@max(1.0, yarn_omp_f));
        const dynamic_yarn_ok = (yarn_dyn_i != 0);
        if (dynamic_yarn_ok) {
            std.log.info("[ZIG-STRATA] Dynamic YaRN ACTIVE (orig_max_pos={d}, max_yarn={d:.2}x; <=1x native, power-of-2 per-slot escalation)", .{
                orig_max_pos_u,
                yarn_max_f,
            });
        }

        var lp_loaded_i: i32 = 0;
        var lp_def_i: i32 = 1;
        var lp_max_i: i32 = 1;
        var lp_cs_i: i32 = 0;
        var lp_ce_i: i32 = 0;
        if (lib.strata_get_loop_info) |li_fn| {
            _ = li_fn(eng_handle, &lp_loaded_i, &lp_def_i, &lp_max_i, &lp_cs_i, &lp_ce_i);
        }
        const loop_loaded_ok = (lp_loaded_i != 0);
        const loop_max_u: u8 = @intCast(@max(@as(i32, 1), @min(@as(i32, 8), lp_max_i)));
        const loop_def_u: u8 = @intCast(@max(@as(i32, 1), @min(@as(i32, loop_max_u), lp_def_i)));
        const loop_def_cd_omega: f32 = if (loop_loaded_ok and std.math.isFinite(cfg.default_loop_cd_omega))
            @max(@as(f32, 0.0), @min(@as(f32, 1.0), cfg.default_loop_cd_omega))
        else
            0.0;
        var init_halt_eps_enabled: bool = false;
        var init_halt_eps_by_pass: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        if (loop_loaded_ok) {
            // Mirror strata_weitzman_halt_eps.h resolve_weitzman_halt_eps_env() so GET /v1/admin/loop_halt_eps
            // and /health reflect the true GPU startup schedule before the first POST override.
            const default_wz: [8]f32 = .{ 0.0, 0.0, 0.0, 0.1416, 0.3848, 0.4553, 0.3420, 0.0 };
            const ev_en = std.posix.getenv("NEUTR_WEITZMAN_HALT_EPS");
            const ev_vec = std.posix.getenv("NEUTR_WEITZMAN_HALT_EPS_VEC");
            const ev_scalar = std.posix.getenv("STRATA_LOOP_HALT_EPS");
            const en_disabled = blk_wz: {
                if (ev_en) |s| {
                    const tr = std.mem.trim(u8, s, " \t\r\n");
                    if (std.ascii.eqlIgnoreCase(tr, "0") or std.ascii.eqlIgnoreCase(tr, "false") or
                        std.ascii.eqlIgnoreCase(tr, "off") or std.ascii.eqlIgnoreCase(tr, "no"))
                    {
                        break :blk_wz true;
                    }
                }
                break :blk_wz false;
            };
            if (!en_disabled) {
                if (ev_vec) |vs| {
                    if (vs.len > 0) {
                        var parsed: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
                        var n_p: usize = 0;
                        var it = std.mem.tokenizeAny(u8, vs, " ,;\t\r\n");
                        while (it.next()) |tok| {
                            if (n_p >= 8) break;
                            const fv = std.fmt.parseFloat(f32, tok) catch break;
                            parsed[n_p] = if (std.math.isFinite(fv) and fv > 0.0) fv else 0.0;
                            n_p += 1;
                        }
                        if (n_p == 6) {
                            for (0..6) |i| init_halt_eps_by_pass[i + 1] = parsed[i];
                            init_halt_eps_enabled = true;
                        } else if (n_p > 0) {
                            for (1..n_p) |i| init_halt_eps_by_pass[i] = parsed[i];
                            init_halt_eps_enabled = true;
                        }
                    }
                }
                const en_unset = (ev_en == null or ev_en.?.len == 0);
                const scalar_explicit = (ev_scalar != null and ev_scalar.?.len > 0);
                if (!init_halt_eps_enabled and !(en_unset and scalar_explicit)) {
                    init_halt_eps_by_pass = default_wz;
                    init_halt_eps_enabled = true;
                }
            }
            std.log.info("[ZIG-STRATA] Looped-Core Sidecar ACTIVE (core=[{d}..{d}), default_T={d}, max_T={d}, default_cd_omega={d:.3})", .{
                lp_cs_i,
                lp_ce_i,
                loop_def_u,
                loop_max_u,
                loop_def_cd_omega,
            });
        }
        const init_fern_stats = queryFernDualBankStatsOnHandle(lib, eng_handle, cfg.fern_dual_bank);
        if (init_fern_stats.enabled) {
            std.log.info("[ZIG-STRATA] FERN Dual-Bank KV ACTIVE (window_w={d}, halt_eps={d:.6}, kv_bytes_saved={d} [{d:.1} MiB])", .{
                init_fern_stats.window_w,
                init_fern_stats.halt_eps,
                init_fern_stats.kv_bytes_saved,
                @as(f64, @floatFromInt(init_fern_stats.kv_bytes_saved)) / (1024.0 * 1024.0),
            });
        }

        var ph_loaded_i: i32 = 0;
        var ph_cf_i: i32 = 0;
        var ph_th_i: i32 = 0;
        var ph_ls_i: i32 = 0;
        var ph_vram_i: i64 = 0;
        if (lib.strata_get_photon_info) |pi_fn| {
            _ = pi_fn(eng_handle, &ph_loaded_i, &ph_cf_i, &ph_th_i, &ph_ls_i, &ph_vram_i);
        }
        const photon_loaded_ok = (ph_loaded_i != 0);
        const photon_thresh_u: usize = if (photon_loaded_ok) @intCast(@max(@as(i32, 2048), ph_th_i)) else 0;
        var ph_front_i: i32 = 0;
        var ph_tail_i: i32 = 0;
        var ph_ar_f: f32 = 0.0;
        var ph_dl_i: i32 = 0;
        var ph_c4_loaded_i: i32 = 0;
        var ph_ar_c4_f: f32 = 0.0;
        var ph_c4_wbytes_i: i64 = 0;
        if (photon_loaded_ok) {
            if (lib.strata_get_photon_info_ex) |pix_fn| {
                _ = pix_fn(eng_handle, &ph_front_i, &ph_tail_i, &ph_ar_f, &ph_dl_i);
            }
            if (lib.strata_get_photon_c4_info) |pc4_fn| {
                _ = pc4_fn(eng_handle, &ph_c4_loaded_i, &ph_ar_c4_f, &ph_c4_wbytes_i);
            }
            std.log.info("[ZIG-STRATA] Post-L2 PHOTON v5 Opt-In Prefill ACTIVE (mode={s}, C={d}, c4={s}@{d:.3}, threshold={d}, lazy_spans={d}, front={d}, tail={d}, adapt_r={d:.3}, decode_lazy={s}, vram={d:.1} MiB)", .{
                cfg.photon_mode.asStr(),
                ph_cf_i,
                if (ph_c4_loaded_i != 0) "on" else "off",
                ph_ar_c4_f,
                photon_thresh_u,
                ph_ls_i,
                ph_front_i,
                ph_tail_i,
                ph_ar_f,
                if (ph_dl_i != 0) "on" else "off",
                @as(f64, @floatFromInt(ph_vram_i)) / (1024.0 * 1024.0),
            });
        }

        const model_vocab_u: usize = @intCast(@max(@as(i32, 0), model_cfg.vocab));
        var vocab_grammar_idx = try tool_gram.VocabGrammarIndex.init(allocator, tokenizer, model_vocab_u);
        errdefer vocab_grammar_idx.deinit();
        const host_grammar_scratch = try allocator.alloc(u32, vocab_grammar_idx.bitmap_words);
        errdefer allocator.free(host_grammar_scratch);
        const grammar_spec_enabled = http_common.envBool("STRATA_GRAMMAR_SPEC", true);
        var grammar_draft_host_buf: []u32 = &.{};
        errdefer if (grammar_draft_host_buf.len > 0) allocator.free(grammar_draft_host_buf);
        if (grammar_spec_enabled and lib.strata_slot_set_grammar_draft_cb != null and vocab_grammar_idx.bitmap_words > 0) {
            grammar_draft_host_buf = try allocator.alloc(
                u32,
                max_slots * (tool_gram.MAX_GRAM_K + 1) * vocab_grammar_idx.bitmap_words,
            );
        }

        // Tier 5B: Opt-in NVMe Persistent Prefix-Cache Checkpoints (`NTRPCK01`)
        const disk_kv_dtype = nvme_pck.KvDtype.fromScaleInfo(scale_info.kv_is_fp16, cfg.kv_dtype_str);
        var disk_pc: ?*nvme_pck.NvmePrefixCache = null;
        if (cfg.prefix_cache_dir.len > 0) {
            const init_salt = cfg.model_fingerprint_salt;
            const model_id = nvme_pck.ModelIdentity.fromConfig(
                model_cfg,
                disk_kv_dtype,
                cfg.qsa_enabled,
                cfg.has_dflash2,
                @intFromEnum(init_moe_mode),
                init_salt,
            );
            disk_pc = nvme_pck.NvmePrefixCache.init(allocator, .{
                .dir_path = cfg.prefix_cache_dir,
                .max_disk_gb = cfg.prefix_cache_disk_gb,
                .min_tokens = cfg.prefix_cache_disk_min_tokens,
                .spawn_writer_thread = true,
            }, model_id) catch |err| blk_dpc: {
                std.log.warn("[NVME-PREFIX-CACHE] Failed to initialize dir '{s}': {s}; continuing RAM-only", .{
                    cfg.prefix_cache_dir,
                    @errorName(err),
                });
                break :blk_dpc null;
            };
            if (disk_pc) |dpc| {
                // P0-Ops: Prune orphaned/stale `.ntrpck` files from prior restarts/models and enforce max_gb!
                _ = pruneNvmePrefixCacheOnStartup(allocator, dpc);
                const dst = dpc.stats();
                const cabi_ready = (lib.strata_slot_prefix_state_bytes != null and
                    lib.strata_slot_export_prefix_state != null and
                    lib.strata_slot_import_prefix_state != null);
                std.log.info(
                    "[NVME-PREFIX-CACHE] ACTIVE dir={s} entries={d} disk={d:.1} MiB / {d:.1} GiB min_tokens={d} cabi_ckpt={s}",
                    .{ dst.dir, dst.entries, dst.disk_mb, dst.max_gb, dpc.min_tokens, if (cabi_ready) "ready" else "pending_glue" },
                );
            }
        }
        errdefer if (disk_pc) |dpc| dpc.deinit();

        // Tier 2A: Grace 20-Core X925 L2+L3-Resident 262K-Token Suffix Pool (<=16 MiB)
        const env_no_grace_suf = blk_egs: {
            if (std.posix.getenv("STRATA_NO_GRACE_SUFFIX")) |ev| {
                if (ev.len > 0 and ev[0] != '0') break :blk_egs true;
            }
            break :blk_egs false;
        };
        const grace_suf_on = cfg.grace_suffix_enabled and (model_cfg.suffix_lookup != 0) and !env_no_grace_suf;
        var grace_suffix = try grace_soc.GraceSlotSuffixPool.init(
            allocator,
            max_slots,
            grace_suf_on,
            grace_soc.DEFAULT_MAX_ACTIVE_INDICES,
        );
        errdefer grace_suffix.deinit();

        // Tier 2B: Grace 20-Core X925 Async PLE Row Prefetcher (`--ple-io ram`)
        const env_no_grace_ple = blk_egp: {
            if (std.posix.getenv("STRATA_NO_GRACE_PLE_PREFETCH")) |ev| {
                if (ev.len > 0 and ev[0] != '0') break :blk_egp true;
            }
            break :blk_egp false;
        };
        const want_grace_ple = cfg.ple_io_ram and cfg.grace_ple_prefetch_enabled and !env_no_grace_ple and model_cfg.ple_layer_id >= 0;
        var ple_ext_ptr: ?[*]const u8 = null;
        var ple_nb_ov: ?usize = null;
        var ple_rb_ov: ?usize = null;
        if (want_grace_ple) {
            if (lib.strata_get_ple_host_ptr) |ple_ptr_fn| {
                var nb_c: i64 = 0;
                var rb_c: i32 = 0;
                ple_ext_ptr = ple_ptr_fn(eng_handle, &nb_c, &rb_c);
                if (ple_ext_ptr != null and nb_c > 0 and rb_c > 0) {
                    ple_nb_ov = @intCast(nb_c);
                    ple_rb_ov = @intCast(rb_c);
                }
            }
        }
        const ple_params = grace_soc.PleParams.fromConfig(model_cfg, ple_nb_ov, ple_rb_ov);
        const grace_ple = try grace_soc.GracePlePrefetcher.init(
            allocator,
            ple_params,
            ple_ext_ptr,
            if (want_grace_ple) cfg.ple_shard_path else "",
            model_cfg.ple_table.file_offset,
            want_grace_ple,
        );
        errdefer grace_ple.deinit();
        if (grace_suf_on or grace_ple.active) {
            std.log.info("[GRACE-SOC] Tier 2 Accelerators: suffix_262k={s} (hint_cabi={s}) | ple_ram_prefetch={s} (src={s})", .{
                if (grace_suf_on) "on" else "off",
                if (lib.strata_slot_set_cpu_suffix_hints != null) "ready" else "noop",
                if (grace_ple.active) "on" else "off",
                if (ple_ext_ptr != null) "cabi_ptr" else if (grace_ple.active) "mmap_shared" else "off",
            });
        }

        // Galaxy G2.4: Grace 20-Core Read-Only External Corpus Retrieval Drafter (opt-in, 0.0 KL, 0 cross-tenant leakage)
        const env_no_grace_corpus = blk_egc: {
            if (std.posix.getenv("STRATA_NO_GRACE_CORPUS")) |ev| {
                if (ev.len > 0 and ev[0] != '0') break :blk_egc true;
            }
            break :blk_egc false;
        };
        var grace_corpus_idx: ?*grace_corpus.GraceCorpusIndex = null;
        if (!env_no_grace_corpus and (cfg.grace_corpus_mmap.len > 0 or cfg.grace_corpus_dir.len > 0)) {
            const CorpusTokCtx = struct {
                tokenizer: *const tok_mod.Tokenizer,
                allocator: std.mem.Allocator,
            };
            const corpusTokenizeCb = struct {
                fn call(ctx: ?*anyopaque, utf8_bytes: []const u8, out_tokens: *std.ArrayList(i32)) anyerror!void {
                    const tc: *const CorpusTokCtx = @ptrCast(@alignCast(ctx orelse return error.MissingTokenizer));
                    const ids = try tc.tokenizer.encode(tc.allocator, utf8_bytes);
                    defer tc.allocator.free(ids);
                    try out_tokens.appendSlice(ids);
                }
            }.call;

            var tok_ctx = CorpusTokCtx{ .tokenizer = tokenizer, .allocator = allocator };
            const corpus_cfg: grace_corpus.CorpusConfig = .{
                .max_mb = @max(@as(usize, 1), cfg.grace_corpus_max_mb),
                .min_match_len = grace_corpus.CORPUS_DEFAULT_MIN_MATCH,
                .tokenize_fn = corpusTokenizeCb,
                .tokenize_ctx = @ptrCast(&tok_ctx),
            };
            const t_gc0 = std.time.nanoTimestamp();
            var loaded_src: []const u8 = "";
            if (cfg.grace_corpus_mmap.len > 0) {
                if (grace_corpus.GraceCorpusIndex.initFromMmapBinary(allocator, cfg.grace_corpus_mmap, corpus_cfg)) |idx| {
                    if (idx.isReady()) {
                        grace_corpus_idx = idx;
                        loaded_src = cfg.grace_corpus_mmap;
                    } else {
                        idx.deinit();
                    }
                } else |err| {
                    std.log.warn("[GRACE-CORPUS] Failed to mmap snapshot '{s}' ({s})", .{ cfg.grace_corpus_mmap, @errorName(err) });
                }
            }
            if (grace_corpus_idx == null and cfg.grace_corpus_dir.len > 0) {
                if (grace_corpus.GraceCorpusIndex.initFromDir(allocator, cfg.grace_corpus_dir, corpus_cfg)) |idx| {
                    if (idx.isReady()) {
                        grace_corpus_idx = idx;
                        loaded_src = cfg.grace_corpus_dir;
                    } else {
                        idx.deinit();
                        std.log.warn("[GRACE-CORPUS] No indexable corpus tokens found in '{s}' (disabled)", .{cfg.grace_corpus_dir});
                    }
                } else |err| {
                    std.log.warn("[GRACE-CORPUS] Failed to index corpus dir '{s}' ({s})", .{ cfg.grace_corpus_dir, @errorName(err) });
                }
            }
            if (grace_corpus_idx) |gci| {
                const gc_st = gci.stats();
                const gc_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_gc0)) / 1_000_000.0;
                std.log.info("[GRACE-CORPUS] G2.4 Read-Only Corpus Drafter ready: src={s} | mmap={} | files={d} | tokens={d} | mem={d:.2} MiB | build={d:.1} ms", .{
                    loaded_src,
                    gc_st.is_mmap,
                    gc_st.num_files,
                    gc_st.num_tokens,
                    @as(f64, @floatFromInt(gc_st.memory_bytes)) / (1024.0 * 1024.0),
                    gc_ms,
                });
            }
        }
        errdefer if (grace_corpus_idx) |gci| gci.deinit();

        // Galaxy G3.2: Starvation-Free Expert/Domain-Affinity Micro-Batch Admission Scheduler (kill-switch: STRATA_NO_BATCH_AFFINITY=1)
        const env_no_batch_affinity = blk_eba: {
            if (std.posix.getenv("STRATA_NO_BATCH_AFFINITY")) |ev| {
                if (ev.len > 0 and ev[0] != '0') break :blk_eba true;
            }
            break :blk_eba false;
        };
        const batch_affinity_on = cfg.batch_affinity_enabled and !env_no_batch_affinity;
        const team_affinity_bonus: f32 = blk_tab: {
            if (std.posix.getenv("STRATA_TEAM_AFFINITY_BONUS")) |ev| {
                const tr = std.mem.trim(u8, ev, " \t\r\n");
                if (tr.len > 0) {
                    if (std.fmt.parseFloat(f32, tr)) |v| {
                        if (std.math.isFinite(v)) break :blk_tab std.math.clamp(v, 0.0, 2.0);
                    } else |_| {}
                }
            }
            break :blk_tab if (std.math.isFinite(cfg.team_affinity_bonus))
                std.math.clamp(cfg.team_affinity_bonus, 0.0, 2.0)
            else
                batch_affinity.DEFAULT_TEAM_BONUS_WEIGHT;
        };

        const init_disk_stats = if (disk_pc) |dpc| dpc.stats() else nvme_pck.DiskCacheStats{};
        const init_grace_stats = grace_soc.collectStats(&grace_suffix, grace_ple);
        const tool_ids = tool_shield.ToolTokenIds.fromTokenizer(tokenizer);
        const cp_max = if (cfg.prefill_chunk > 0) cfg.prefill_chunk else MAX_SLOT_PREFILL_BATCH_TOKENS;
        const cp_min = @min(@as(usize, batch_affinity.PREFILL_BUCKETS[0]), @max(@as(usize, 1), cp_max));
        const init_cost_planner = batch_affinity.CostPlannedScheduler.init(.{
            .min_prefill_chunk = cp_min,
            .max_prefill_chunk = cp_max,
        });
        const park_max_slots: usize = if (cfg.prefix_cache_slots > 1) cfg.prefix_cache_slots / 2 else cfg.prefix_cache_slots;
        const park_max_sessions: usize = @max(@as(usize, 32), cfg.prefix_cache_slots * 2);
        const think_max_rds = envI32Clamped("STRATA_THINK_MAX_RDS", DEVLOOP_DEFAULT_MAX_RDS, 1, 32);
        const think_dk_dl = envI32Clamped("STRATA_THINK_DK_DL", 15, 3, 15);
        const out_max_rds_override: ?i32 = if (http_common.envStr("STRATA_OUT_MAX_RDS") != null)
            envI32Clamped("STRATA_OUT_MAX_RDS", DEVLOOP_DEFAULT_MAX_RDS, 1, 32)
        else
            null;
        const out_dk_dl = envI32Clamped("STRATA_OUT_DK_DL", 15, 3, 15);
        const burst_sse_coalesce = http_common.envBool("STRATA_BURST_SSE_COALESCE", false);
        if (cfg.lossless_kv_compression != .off) {
            if (lib.strata_set_kv_codec_mode) |set_codec_fn| {
                const sms_arg: i32 = cfg.kv_codec_sms orelse 0;
                const rc_codec = set_codec_fn(eng_handle, @intFromEnum(cfg.lossless_kv_compression), sms_arg);
                if (rc_codec < 0) {
                    std.log.warn("[neutr] strata_set_kv_codec_mode(mode={s}, sms={d}) failed (rc={d}); continuing uncompressed", .{
                        cfg.lossless_kv_compression.asStr(),
                        sms_arg,
                        rc_codec,
                    });
                } else {
                    var codec_st: cabi.StrataKvCodecStats = .{};
                    var have_codec_st = false;
                    if (lib.strata_get_kv_codec_stats) |st_fn| {
                        have_codec_st = (st_fn(eng_handle, &codec_st) >= 0);
                    }
                    std.log.info("[neutr] Lossless KV codec ACTIVE (mode={s}, green_ctx={s}, codec_sms={d})", .{
                        cfg.lossless_kv_compression.asStr(),
                        if (have_codec_st and codec_st.green_ctx_active != 0) "on" else "off",
                        if (have_codec_st) codec_st.codec_sms else sms_arg,
                    });
                }
            } else {
                std.log.warn("[neutr] --lossless-kv-compression={s} requested, but loaded strata library lacks strata_set_kv_codec_mode", .{
                    cfg.lossless_kv_compression.asStr(),
                });
            }
        }

        const kv_codec_poll_ok = (lib.strata_get_kv_codec_stats != null);
        var init_kv_codec_stats: cabi.StrataKvCodecStats = .{};
        var init_kv_codec_valid = false;
        if (lib.strata_get_kv_codec_stats) |codec_st_fn| {
            if (codec_st_fn(eng_handle, &init_kv_codec_stats) >= 0) {
                init_kv_codec_valid = true;
            }
        }
        const async_gram_cabi_ok = (lib.strata_get_grammar_mailbox_ptr != null and lib.strata_slot_set_async_grammar != null);
        const async_gram_poll_ok = (lib.strata_get_grammar_mailbox_stats != null);
        var init_async_gram_stats: cabi.StrataAsyncGrammarStats = .{};
        var init_async_gram_valid = false;
        if (lib.strata_get_grammar_mailbox_stats) |ag_st_fn| {
            if (ag_st_fn(eng_handle, &init_async_gram_stats) >= 0) {
                init_async_gram_valid = true;
            }
        }
        var init_eos_ids: [16]u32 = [_]u32{0} ** 16;
        var init_eos_len: usize = 0;
        for (tokenizer.eos_token_ids.items) |eid| {
            if (eid >= 0 and init_eos_len < init_eos_ids.len) {
                init_eos_ids[init_eos_len] = @intCast(eid);
                init_eos_len += 1;
            }
        }

        const init_orb_armed = cfg.orbital_c2c_armed and cfg.orbital_tier_commit_hash != 0;
        var init_orb_stats: cabi.StrataQwenOrbitalStats = .{};
        if (init_orb_armed) {
            if (lib.strata_qwen_orbital_get_stats) |orb_st_fn| {
                _ = orb_st_fn(eng_handle, &init_orb_stats);
            }
        }
        const init_hd_poll_ok = (lib.strata_get_hyperdrive_stats != null);
        var init_hd_cstats: hyperdrive.HyperdriveCStats = .{};
        var init_hd_valid = false;
        if (lib.strata_get_hyperdrive_stats) |fn_hd| {
            if (fn_hd(eng_handle, &init_hd_cstats) >= 0) {
                init_hd_valid = true;
            }
        }

        self.* = .{
            .allocator = allocator,
            .lib = lib,
            .eng_handle = eng_handle,
            .model_cfg = model_cfg,
            .tokenizer = tokenizer,
            .cfg = eff_cfg,
            .created_ts = std.time.timestamp(),
            .max_slots = max_slots,
            .orig_max_pos = orig_max_pos_u,
            .max_yarn_factor = yarn_max_f,
            .dynamic_yarn_enabled = dynamic_yarn_ok,
            .loop_pack_loaded = loop_loaded_ok,
            .default_loop_passes = loop_def_u,
            .max_loop_passes = loop_max_u,
            .default_loop_cd_omega = loop_def_cd_omega,
            .loop_core_start = lp_cs_i,
            .loop_core_end = lp_ce_i,
            .loop_halt_eps_enabled = init_halt_eps_enabled,
            .loop_halt_eps_by_pass = init_halt_eps_by_pass,
            .photon_loaded = photon_loaded_ok,
            .photon_mode = cfg.photon_mode,
            .photon_compress_factor = ph_cf_i,
            .photon_threshold = photon_thresh_u,
            .photon_lazy_spans = ph_ls_i,
            .photon_front_anchor = ph_front_i,
            .photon_tail_exact = ph_tail_i,
            .photon_adaptive_r_thresh = ph_ar_f,
            .photon_decode_lazy = (photon_loaded_ok and ph_dl_i != 0),
            .photon_vram_bytes = ph_vram_i,
            .photon_c4_loaded = (photon_loaded_ok and ph_c4_loaded_i != 0),
            .photon_adaptive_r_c4 = ph_ar_c4_f,
            .photon_c4_weight_bytes = ph_c4_wbytes_i,
            .think_max_rds = think_max_rds,
            .think_dk_dl = think_dk_dl,
            .out_max_rds_override = out_max_rds_override,
            .out_dk_dl = out_dk_dl,
            .burst_sse_coalesce = burst_sse_coalesce,
            .prefix_cache = PrefixCache.init(allocator, lib, eng_handle, cfg.prefix_cache_slots, cfg.min_prefix_tokens, pc_max_bytes, bpt, fixed_b),
            .disk_prefix_cache = disk_pc,
            .disk_kv_dtype = disk_kv_dtype,
            .grace_suffix = grace_suffix,
            .grace_ple = grace_ple,
            .grace_corpus_idx = grace_corpus_idx,
            .batch_affinity_enabled = batch_affinity_on,
            .team_affinity_bonus = team_affinity_bonus,
            .tool_ids = tool_ids,
            .cost_planner = init_cost_planner,
            .park_registry = agent_pb.AgentParkRegistry.init(allocator, .{
                .max_pinned_sessions = park_max_sessions,
                .max_pinned_slots = park_max_slots,
            }),
            .branch_mgr = agent_pb.BranchGroupManager.init(allocator),
            .session_last_snap = std.StringHashMap(i32).init(allocator),
            .waiting = std.ArrayList(*GenRequest).init(allocator),
            .waiting_flag = std.atomic.Value(bool).init(false),
            .interactive_waiting_flag = std.atomic.Value(bool).init(false),
            .admin_barrier_flag = std.atomic.Value(bool).init(false),
            .stop_flag = std.atomic.Value(bool).init(false),
            .current_moe_mode = init_moe_mode,
            .default_moe_mode = init_moe_mode,
            .hotswap_supported = hotswap_ok,
            .nvfp4_vmm_cap_mib = nvfp4_vmm_cap_mib,
            .nvfp4_vmm_warm_mib = nvfp4_vmm_warm_mib,
            .nvfp4_prefix_max_bytes = nvfp4_pc_bytes,
            .fast_prefix_max_bytes = fast_pc_bytes,
            .digit0_tok_id = detectContiguousDigit0(tokenizer),
            .reserve_interactive_slots = eff_reserve_interactive,
            .interactive_idle_window_ms = eff_idle_window_ms,
            .cached_stats = st,
            .cached_pc_stats = .{ .entries = 0, .capacity = cfg.prefix_cache_slots, .est_bytes = 0, .max_bytes = pc_max_bytes, .hits = 0, .misses = 0, .saved_tokens = 0 },
            .cached_disk_pc_stats = init_disk_stats,
            .cached_grace_stats = init_grace_stats,
            .cached_vmm_stats = vmm_st,
            .cached_fern_dual_bank = init_fern_stats,
            .cached_moe_mode = init_moe_mode,
            .cached_default_moe_mode = init_moe_mode,
            .cached_cost_planner_stats = init_cost_planner.snapshotStats(),
            .cached_orbital_stats = init_orb_stats,
            .cached_hd_cstats = init_hd_cstats,
            .hd_stats_poll_enabled = init_hd_poll_ok,
            .hd_stats_valid = init_hd_valid,
            .kv_codec_stats_poll_enabled = kv_codec_poll_ok,
            .async_grammar_cabi_enabled = async_gram_cabi_ok,
            .async_grammar_stats_poll_enabled = async_gram_poll_ok,
            .async_grammar_eos_ids = init_eos_ids,
            .async_grammar_eos_len = init_eos_len,
            .grammar_cache = grammar_worker.CompiledGrammarCache.init(allocator, 64),
            .cached_kv_codec_stats = init_kv_codec_stats,
            .kv_codec_stats_valid = init_kv_codec_valid,
            .cached_async_grammar_stats = init_async_gram_stats,
            .async_grammar_stats_valid = init_async_gram_valid,
            .free_slots = free_slots,
            .vocab_grammar_idx = vocab_grammar_idx,
            .host_grammar_scratch = host_grammar_scratch,
            .grammar_draft_host_buf = grammar_draft_host_buf,
            .grammar_spec_enabled = grammar_spec_enabled,
            .devloop = dl_handle,
            .orbital_c2c_armed = init_orb_armed,
            .orbital_tier_commit_hash = if (init_orb_armed) cfg.orbital_tier_commit_hash else 0,
            .devloop_cap = dl_cap,
        };
        if (self.grammar_spec_enabled) {
            if (self.lib.strata_slot_set_grammar_draft_cb) |set_cb_fn| {
                if (self.grammar_draft_host_buf.len > 0 and set_cb_fn(self.eng_handle, grammarDraftCallback, self) == 0) {
                    self.grammar_draft_cb_registered = true;
                }
            }
        }
        errdefer if (self.grammar_draft_cb_registered) {
            if (self.lib.strata_slot_set_grammar_draft_cb) |set_cb_fn| {
                _ = set_cb_fn(self.eng_handle, null, null);
            }
        };
        self.token_vocab_view = self.buildBorrowedTokenVocabView();
        try self.token_vocab_view.?.initPrecomputedMasks(allocator);
        errdefer if (self.token_vocab_view) |*tv| {
            tv.deinit(allocator);
            self.token_vocab_view = null;
        };
        errdefer if (self.grammar_cache) |*gc| {
            gc.deinit();
            self.grammar_cache = null;
        };
        self.prefix_cache.attachGcpuCoordinators(&self.park_registry, &self.branch_mgr);

        self.preseedSharedSam();
        self.sched_thread = try std.Thread.spawn(.{}, schedulerLoop, .{self});
        return self;
    }

    /// Wave-C Idea #5: Pre-seed engine-level Cross-Turn Shared SAM at boot (0 B GPU VRAM, <5 ms CPU, 100% lossless!)
    /// Seeds built-in idiomatic Python/JSON/K8s/LaTeX/Zig patterns + optional STRATA_SAM_SEED_FILE (up to 512 KB).
    fn preseedSharedSam(self: *NeuTRServingEngine) void {
        const seed_fn = self.lib.strata_seed_shared_sam orelse return;
        if (self.model_cfg.suffix_lookup == 0) return;
        if (std.posix.getenv("STRATA_SHARED_SAM_PRESEED")) |ev| {
            if (ev.len > 0 and ev[0] == '0') return;
        }
        const builtin_corpus =
            \\```python
            \\from __future__ import annotations
            \\from collections import defaultdict, deque, OrderedDict
            \\from dataclasses import dataclass
            \\from typing import Any, Dict, List, Optional, Tuple
            \\import heapq
            \\import math
            \\
            \\def __init__(self, capacity: int) -> None:
            \\    self.capacity = capacity
            \\    self.cache: OrderedDict[int, int] = OrderedDict()
            \\
            \\def get(self, key: int) -> int:
            \\    if key not in self.cache:
            \\        return -1
            \\    self.cache.move_to_end(key)
            \\    return self.cache[key]
            \\
            \\def put(self, key: int, value: int) -> None:
            \\    if key in self.cache:
            \\        self.cache.move_to_end(key)
            \\    self.cache[key] = value
            \\    if len(self.cache) > self.capacity:
            \\        self.cache.popitem(last=False)
            \\
            \\def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
            \\    if not intervals:
            \\        return []
            \\    intervals.sort(key=lambda x: x[0])
            \\    merged = [intervals[0][:]]
            \\    for start, end in intervals[1:]:
            \\        if start <= merged[-1][1]:
            \\            merged[-1][1] = max(merged[-1][1], end)
            \\        else:
            \\            merged.append([start, end])
            \\    return merged
            \\
            \\class AVLNode:
            \\    def __init__(self, key: Any, value: Any = None) -> None:
            \\        self.key = key
            \\        self.value = value
            \\        self.left: Optional[AVLNode] = None
            \\        self.right: Optional[AVLNode] = None
            \\        self.height: int = 1
            \\```
            \\```json
            \\[
            \\  {
            \\    "id": 1,
            \\    "namespace": "default",
            \\    "pod_name": "api-server-0",
            \\    "status": "Running",
            \\    "severity": "info",
            \\    "cpu_millicores": 250,
            \\    "mem_mib": 512
            \\  },
            \\  {
            \\    "id": 2,
            \\    "namespace": "kube-system",
            \\    "pod_name": "coredns-0",
            \\    "status": "Pending",
            \\    "severity": "warning",
            \\    "cpu_millicores": 100,
            \\    "mem_mib": 128
            \\  }
            \\]
            \\```
            \\Therefore, the final answer is \boxed{}. Let's double-check our calculation step by step.
            \\By the Chinese Remainder Theorem, taking modulo arithmetic, substituting back into the equation,
            \\we obtain the exact integer solution. Notice that all cases are mutually exclusive and exhaustive.
            \\In summary, CUDA Graphs eliminate host launch overhead by capturing the full sequence of kernels
            \\into an executable graph, reducing CPU-GPU synchronization latency during autoregressive decoding.
            \\
        ;
        var total_seeded: i32 = 0;
        if (self.tokenizer.encode(self.allocator, builtin_corpus)) |toks| {
            defer self.allocator.free(toks);
            if (toks.len > 0) {
                total_seeded += seed_fn(self.eng_handle, toks.ptr, @intCast(toks.len));
            }
        } else |_| {}
        if (std.posix.getenv("STRATA_SAM_SEED_FILE")) |path| {
            if (path.len > 0) {
                if (std.fs.cwd().readFileAlloc(self.allocator, path, 512 * 1024)) |buf| {
                    defer self.allocator.free(buf);
                    if (self.tokenizer.encode(self.allocator, buf)) |ftoks| {
                        defer self.allocator.free(ftoks);
                        if (ftoks.len > 0) {
                            total_seeded += seed_fn(self.eng_handle, ftoks.ptr, @intCast(ftoks.len));
                        }
                    } else |_| {}
                } else |_| {}
            }
        }
        if (total_seeded > 0) {
            std.log.info("[ZIG-STRATA] Pre-seeded Cross-Turn Shared SAM with {d} domain tokens (0 B GPU VRAM)", .{total_seeded});
        }
    }

    pub fn deinit(self: *NeuTRServingEngine) void {
        self.stop_flag.store(true, .release);
        self.waiting_flag.store(true, .release);
        self.interactive_waiting_flag.store(true, .release);
        self.admin_barrier_flag.store(true, .release);
        {
            self.cond_mu.lock();
            if (self.pending_hotswap) |ht| {
                ht.rc = -3;
                ht.done = true;
                ht.cond.broadcast();
                self.pending_hotswap = null;
            }
            if (self.pending_sleep_wake) |sw| {
                sw.rc = -3;
                sw.done = true;
                sw.cond.broadcast();
                self.pending_sleep_wake = null;
            }
            self.cond.broadcast();
            self.cond_mu.unlock();
        }
        if (self.sched_thread) |th| {
            th.join();
            self.sched_thread = null;
        }
        // Strict LIFO teardown: stop/join async grammar worker BEFORE freeing
        // VocabGrammarIndex or destroying the C++ engine / MappedHost mailbox.
        if (self.async_grammar_worker) |worker| {
            worker.stop();
            worker.deinit();
            self.allocator.destroy(worker);
            self.async_grammar_worker = null;
        }
        for (self.waiting.items) |req| req.release();
        self.waiting.deinit();
        if (self.grammar_cache) |*gc| {
            gc.deinit();
            self.grammar_cache = null;
        }
        if (self.token_vocab_view) |*tv| {
            tv.deinit(self.allocator);
            self.token_vocab_view = null;
        }
        if (self.devloop) |dl| {
            if (self.lib.strata_devloop_destroy) |dl_destroy| dl_destroy(dl);
            self.devloop = null;
        }
        if (self.disk_prefix_cache) |dpc| {
            dpc.deinit();
            self.disk_prefix_cache = null;
        }
        if (self.grace_corpus_idx) |gci| {
            gci.deinit();
            self.grace_corpus_idx = null;
        }
        self.grace_ple.deinit();
        self.grace_suffix.deinit();
        {
            var sit = self.session_last_snap.keyIterator();
            while (sit.next()) |kp| self.allocator.free(kp.*);
            self.session_last_snap.deinit();
        }
        self.prefix_cache.deinit();
        self.park_registry.deinit();
        self.branch_mgr.deinit();
        self.free_slots.deinit();
        if (self.grammar_draft_cb_registered) {
            if (self.lib.strata_slot_set_grammar_draft_cb) |set_cb_fn| {
                _ = set_cb_fn(self.eng_handle, null, null);
            }
            self.grammar_draft_cb_registered = false;
        }
        if (self.grammar_draft_host_buf.len > 0) {
            self.allocator.free(self.grammar_draft_host_buf);
            self.grammar_draft_host_buf = &.{};
        }
        self.vocab_grammar_idx.deinit();
        self.allocator.free(self.host_grammar_scratch);
        self.allocator.destroy(self);
    }

    fn grammarDraftCallback(
        ctx: ?*anyopaque,
        B_i32: i32,
        opt_slot_ids_ptr: ?[*]const i32,
        opt_drafts_ptr: ?[*]const i32,
        opt_in_out_slot_k_ptr: ?[*]i32,
        opt_in_gram_active_ptr: ?[*]const i32,
        opt_out_row_base_ptr: ?[*]i32,
        words_per_row: i32,
        opt_out_host_bitmaps: ?*?[*]const u32,
    ) callconv(.c) i32 {
        const out_host_bitmaps = opt_out_host_bitmaps orelse return -1;
        out_host_bitmaps.* = null;
        const self: *NeuTRServingEngine = @ptrCast(@alignCast(ctx orelse return -1));
        if (B_i32 <= 0) return 0;
        const B: usize = @intCast(B_i32);
        if (B > MAX_SLOTS) return -1;
        const slot_ids_ptr = opt_slot_ids_ptr orelse return -1;
        const drafts_ptr = opt_drafts_ptr orelse return -1;
        const in_out_slot_k_ptr = opt_in_out_slot_k_ptr orelse return -1;
        const in_gram_active_ptr = opt_in_gram_active_ptr orelse return -1;
        const out_row_base_ptr = opt_out_row_base_ptr orelse return -1;
        const expected_words = self.vocab_grammar_idx.bitmap_words;
        if (words_per_row <= 0 or @as(usize, @intCast(words_per_row)) != expected_words) return -1;
        if (self.grammar_draft_host_buf.len < expected_words) return -1;

        var opt_grammars: [MAX_SLOTS]?*const tool_gram.ToolGrammarState = [_]?*const tool_gram.ToolGrammarState{null} ** MAX_SLOTS;
        for (0..B) |b| {
            if (in_gram_active_ptr[b] == 0) continue;
            const sid = slot_ids_ptr[b];
            if (sid < 0 or @as(usize, @intCast(sid)) >= MAX_SLOTS) return -1;
            const req = self.grammar_draft_slots[@intCast(sid)] orelse return -1;
            if (req.tool_grammar) |*g| {
                if (g.isActive()) opt_grammars[b] = g;
            }
        }

        const n_rows = tool_gram.validateAndFillDraftBitmasks(
            &self.vocab_grammar_idx,
            B,
            opt_grammars[0..B],
            drafts_ptr[0 .. B * tool_gram.DRAFT_STRIDE],
            in_out_slot_k_ptr[0..B],
            in_gram_active_ptr[0..B],
            out_row_base_ptr[0..B],
            self.grammar_draft_host_buf,
        ) catch return -1;
        if (n_rows > 0) {
            out_host_bitmaps.* = self.grammar_draft_host_buf.ptr;
        }
        return @intCast(n_rows);
    }

    pub fn currentMoeMode(self: *NeuTRServingEngine) MoeMode {
        self.status_mu.lock();
        defer self.status_mu.unlock();
        return self.cached_moe_mode;
    }

    pub fn defaultMoeMode(self: *NeuTRServingEngine) MoeMode {
        self.status_mu.lock();
        defer self.status_mu.unlock();
        return self.cached_default_moe_mode;
    }

    pub fn healthSnapshot(self: *NeuTRServingEngine) HealthSnapshot {
        // Query live vision state lock-free via C ABI so /health reflects 0.0 MiB at idle in dynamic mode
        var vis_loaded: bool = self.cfg.has_vision;
        var vis_vram_bytes: i64 = 0;
        var vis_mode: VisionMode = if (self.cfg.has_vision) self.cfg.vision_mode else .off;
        if (self.lib.strata_get_vision_info) |fn_vi| {
            var l_i: i32 = 0;
            var v_b: i64 = 0;
            _ = fn_vi(self.eng_handle, &l_i, null, null, null, &v_b);
            vis_loaded = (l_i != 0);
            vis_vram_bytes = v_b;
        }
        if (self.lib.strata_get_vision_mode) |fn_vm| {
            vis_mode = VisionMode.fromCMode(fn_vm(self.eng_handle));
        } else if (!vis_loaded) {
            vis_mode = .off;
        }

        const disk_stats = if (self.disk_prefix_cache) |dpc| dpc.stats() else nvme_pck.DiskCacheStats{};
        const corpus_health: GraceCorpusHealthStats = if (self.grace_corpus_idx) |gci| blk_gc: {
            const cst = gci.stats();
            break :blk_gc .{
                .enabled = cst.ready,
                .is_mmap = cst.is_mmap,
                .tokens = cst.num_tokens,
                .files = cst.num_files,
                .mem_mib = @as(f64, @floatFromInt(cst.memory_bytes)) / (1024.0 * 1024.0),
                .lookups = self.grace_corpus_lookups.load(.monotonic),
                .hits = self.grace_corpus_hits.load(.monotonic),
                .tokens_proposed = self.grace_corpus_tokens_proposed.load(.monotonic),
            };
        } else .{};

        const park_stats = self.park_registry.stats();
        const branch_stats = self.branch_mgr.stats();

        self.status_mu.lock();
        defer self.status_mu.unlock();
        var grace_stats = self.cached_grace_stats;
        grace_stats.ple_prefetch_enabled = self.grace_ple.active;
        grace_stats.ple_prefetch_jobs = self.grace_ple.jobs_completed.load(.monotonic);
        grace_stats.ple_prefetch_tokens = self.grace_ple.tokens_prefetched.load(.monotonic);
        grace_stats.ple_prefetch_rows = self.grace_ple.rows_prefetched.load(.monotonic);
        grace_stats.ple_prefetch_bytes = self.grace_ple.bytes_touched.load(.monotonic);
        const ok = (self.cfg.mode != .neutr) or (self.latched_unsafe_excess == 0.0);
        const hd_stats = if (self.codec_grammar_magic == CODEC_GRAMMAR_STATE_MAGIC and self.hd_stats_valid)
            hyperdrive.HyperdriveHealthStats.fromCStats(self.cfg.hyperdrive_cfg, self.cached_hd_cstats)
        else
            hyperdrive.HyperdriveHealthStats.fromPreset(self.cfg.hyperdrive_cfg);
        const cd_ns: i128 = @as(i128, @intCast(self.cfg.hotswap_cooldown_ms)) * std.time.ns_per_ms;
        const rem_cd_ns = computeCooldownRemainingNs(std.time.nanoTimestamp(), self.cached_last_hotswap_done_ns, cd_ns);
        return .{
            .status_ok = ok,
            .mode = self.cfg.mode,
            .moe_mode = self.cached_moe_mode,
            .default_moe_mode = self.cached_default_moe_mode,
            .hotswap_supported = self.hotswap_supported,
            .allow_request_hotswap = self.cfg.allow_request_hotswap,
            .hotswap_cooldown_ms = self.cfg.hotswap_cooldown_ms,
            .cooldown_remaining_ms = @as(f64, @floatFromInt(rem_cd_ns)) / 1_000_000.0,
            .hotswap_count = self.cached_hotswap_count,
            .last_hotswap_ms = self.cached_last_hotswap_ms,
            .max_context = self.model_cfg.max_context,
            .orig_max_pos = self.orig_max_pos,
            .max_yarn_factor = self.max_yarn_factor,
            .dynamic_yarn = self.dynamic_yarn_enabled,
            .loop_pack_loaded = self.loop_pack_loaded,
            .default_loop_passes = self.default_loop_passes,
            .max_loop_passes = self.max_loop_passes,
            .default_loop_cd_omega = self.default_loop_cd_omega,
            .loop_core_start = self.loop_core_start,
            .loop_core_end = self.loop_core_end,
            .loop_halt_eps_enabled = self.loop_halt_eps_enabled,
            .loop_halt_eps_by_pass = self.loop_halt_eps_by_pass,
            .photon_loaded = self.photon_loaded,
            .photon_mode = self.photon_mode,
            .photon_compress_factor = self.photon_compress_factor,
            .photon_threshold = @intCast(self.photon_threshold),
            .photon_lazy_spans = self.photon_lazy_spans,
            .photon_front_anchor = self.photon_front_anchor,
            .photon_tail_exact = self.photon_tail_exact,
            .photon_adaptive_r_thresh = self.photon_adaptive_r_thresh,
            .photon_decode_lazy = self.photon_decode_lazy,
            .photon_vram_bytes = self.photon_vram_bytes,
            .photon_c4_loaded = self.photon_c4_loaded,
            .photon_adaptive_r_c4 = self.photon_adaptive_r_c4,
            .photon_c4_weight_bytes = self.photon_c4_weight_bytes,
            .vision_loaded = vis_loaded,
            .vision_mode = vis_mode,
            .vision_vram_bytes = vis_vram_bytes,
            .video_max_tokens = self.cfg.video_max_tokens,
            .max_slots = self.max_slots,
            .active_slots = self.active_count,
            .prefill_chunk = self.cfg.prefill_chunk,
            .prefix_cache = self.cached_pc_stats,
            .prefix_cache_disk = disk_stats,
            .grace_soc = grace_stats,
            .grace_corpus = corpus_health,
            .batch_affinity_enabled = self.batch_affinity_enabled,
            .affinity_reorders = self.affinity_reorders.load(.monotonic),
            .affinity_starvation_overrides = self.affinity_starvation_overrides.load(.monotonic),
            .vmm_kv = self.cached_vmm_stats,
            .has_mtp = self.model_cfg.has_mtp != 0,
            .draft_k = self.cfg.draft_k,
            .batch_draft_k = self.cfg.batch_draft_k,
            .adaptive_batch_draft_k = self.cfg.adaptive_batch_draft_k,
            .mtp_draft_vocab = self.model_cfg.mtp_draft_vocab,
            .tree_spec = self.model_cfg.tree_spec,
            .suffix_lookup = self.model_cfg.suffix_lookup != 0,
            .device_loop = self.devloop != null,
            .unsafe_excess_total = self.latched_unsafe_excess,
            .runtime_stats = self.cached_stats,
            .hyperdrive = hd_stats,
            .scheduler = .{
                .interactive_active = self.interactive_active.load(.acquire),
                .background_active = self.background_active.load(.acquire),
                .interactive_waiting = self.interactive_waiting.load(.acquire),
                .background_waiting = self.background_waiting.load(.acquire),
                .reserve_interactive_slots = self.reserve_interactive_slots,
                .interactive_idle_window_ms = self.interactive_idle_window_ms,
                .interactive_preemptions = self.interactive_preemptions.load(.monotonic),
            },
            .gcpu_os = .{
                .tool_shield_active = self.tool_ids.hasToolCallTokens(),
                .tool_shield_spoofs_blocked = self.spoof_attempts_blocked.load(.monotonic),
                .park = park_stats,
                .branches = branch_stats,
                .cost_planner = self.cached_cost_planner_stats,
            },
            .fern_dual_bank = self.cached_fern_dual_bank,
            .orbital_stats = self.cached_orbital_stats,
            .sleeping = self.cached_sleeping,
            .sleep_level = self.cached_sleep_level,
            .sleep_on_idle_sec = self.cfg.sleep_on_idle_sec,
            .sleep_count = self.cached_sleep_count,
            .last_sleep_ms = self.cached_last_sleep_ms,
            .last_wake_ms = self.cached_last_wake_ms,
            .kv_codec = if (self.codec_grammar_magic == CODEC_GRAMMAR_STATE_MAGIC and self.kv_codec_stats_valid) self.cached_kv_codec_stats else null,
            .async_grammar = if (self.codec_grammar_magic == CODEC_GRAMMAR_STATE_MAGIC and self.async_grammar_stats_valid) self.cached_async_grammar_stats else null,
        };
    }

    fn buildBorrowedTokenVocabView(self: *const NeuTRServingEngine) grammar_rx.TokenVocabView {
        return grammar_rx.TokenVocabView.fromBorrowedCsr(
            self.vocab_grammar_idx.vocab_size,
            self.async_grammar_eos_ids[0..self.async_grammar_eos_len],
            self.vocab_grammar_idx.bytes_arena,
            self.vocab_grammar_idx.tok_off,
            self.vocab_grammar_idx.tok_len,
            self.vocab_grammar_idx.tok_is_text,
            self.vocab_grammar_idx.fb_offsets,
            self.vocab_grammar_idx.fb_tok_ids,
        );
    }

    fn ensureTokenVocabView(self: *NeuTRServingEngine) *const grammar_rx.TokenVocabView {
        if (self.token_vocab_view == null) {
            self.async_grammar_eos_len = 0;
            for (self.tokenizer.eos_token_ids.items) |eid| {
                if (eid >= 0 and self.async_grammar_eos_len < self.async_grammar_eos_ids.len) {
                    self.async_grammar_eos_ids[self.async_grammar_eos_len] = @intCast(eid);
                    self.async_grammar_eos_len += 1;
                }
            }
            self.token_vocab_view = self.buildBorrowedTokenVocabView();
            self.token_vocab_view.?.initPrecomputedMasks(self.allocator) catch {};
        }
        return &self.token_vocab_view.?;
    }

    fn ensureGrammarCache(self: *NeuTRServingEngine) *grammar_worker.CompiledGrammarCache {
        self.async_grammar_mu.lock();
        defer self.async_grammar_mu.unlock();
        if (self.grammar_cache == null) {
            self.grammar_cache = grammar_worker.CompiledGrammarCache.init(self.allocator, 64);
        }
        return &self.grammar_cache.?;
    }

    fn grammarVocabFingerprint(self: *const NeuTRServingEngine) u64 {
        var h = std.hash.Wyhash.init(0x9E37_79B9_7F4A_7C15);
        const vs: u64 = @intCast(self.vocab_grammar_idx.vocab_size);
        const ba: u64 = @intCast(self.vocab_grammar_idx.bytes_arena.len);
        const to: u64 = @intCast(self.vocab_grammar_idx.tok_off.len);
        h.update(std.mem.asBytes(&vs));
        h.update(std.mem.asBytes(&ba));
        h.update(std.mem.asBytes(&to));
        h.update(std.mem.sliceAsBytes(self.tokenizer.eos_token_ids.items));
        const sample_len = @min(self.vocab_grammar_idx.bytes_arena.len, 256);
        if (sample_len > 0) h.update(self.vocab_grammar_idx.bytes_arena[0..sample_len]);
        return h.final();
    }

    fn ensureAsyncGrammarWorker(self: *NeuTRServingEngine) ?*grammar_worker.AsyncGrammarWorker {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC) return null;
        if (self.cfg.async_grammar == .off or !self.async_grammar_cabi_enabled) return null;
        self.async_grammar_mu.lock();
        defer self.async_grammar_mu.unlock();
        if (self.async_grammar_worker) |w| return w;

        const ptr_fn = self.lib.strata_get_grammar_mailbox_ptr orelse return null;
        var arena_bytes: u64 = 0;
        const raw_ptr = ptr_fn(self.eng_handle, &arena_bytes) orelse return null;
        if (arena_bytes == 0) return null;

        const vocab = self.ensureTokenVocabView();
        const worker = self.allocator.create(grammar_worker.AsyncGrammarWorker) catch return null;
        worker.* = grammar_worker.AsyncGrammarWorker.init(
            self.allocator,
            @ptrCast(raw_ptr),
            @intCast(arena_bytes),
            vocab,
        ) catch {
            self.allocator.destroy(worker);
            return null;
        };
        worker.start() catch {
            worker.deinit();
            self.allocator.destroy(worker);
            return null;
        };
        self.async_grammar_worker = worker;
        std.log.info("[neutr] Async grammar mailbox worker ACTIVE (arena={d} bytes, mode={s})", .{
            arena_bytes,
            self.cfg.async_grammar.asStr(),
        });
        return worker;
    }

    fn armAsyncGrammarForSlot(self: *NeuTRServingEngine, req: *GenRequest) void {
        if (req.in_thinking) return;
        const pending_ev = req.pending_async_eval orelse return;
        if (req.slot_id >= 0 and
            req.repetition_penalty == 1.0 and
            self.cfg.async_grammar != .off and
            self.async_grammar_cabi_enabled)
        {
            if (self.ensureAsyncGrammarWorker()) |worker| {
                if (self.lib.strata_slot_set_async_grammar) |set_fn| {
                    if (self.lib.strata_slot_clear_async_grammar_carryover) |clr_fn| {
                        _ = clr_fn(self.eng_handle, req.slot_id);
                    }
                    const gen = self.async_grammar_next_gen;
                    self.async_grammar_next_gen +%= 1;
                    if (self.async_grammar_next_gen == 0) self.async_grammar_next_gen = 1;
                    if (set_fn(self.eng_handle, req.slot_id, gen, 1) >= 0) {
                        if (worker.registerSlot(@intCast(req.slot_id), gen, pending_ev)) |_| {
                            req.pending_async_eval = null;
                            req.async_grammar_armed = true;
                            req.async_grammar_gen = gen;
                            req.async_grammar_slot = req.slot_id;
                            return;
                        } else |_| {
                            _ = set_fn(self.eng_handle, req.slot_id, 0, 0);
                        }
                    }
                }
            }
        }
        // Fallback when async mailbox is unavailable or repetition_penalty != 1.0 forces host decode.
        req.async_grammar_host_eval = pending_ev;
        req.pending_async_eval = null;
    }

    fn disarmAsyncGrammarForSlot(self: *NeuTRServingEngine, req: *GenRequest) void {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC) return;
        if (req.async_grammar_magic != ASYNC_GRAMMAR_REQ_MAGIC or !req.async_grammar_armed) return;
        const sid = if (req.async_grammar_slot >= 0) req.async_grammar_slot else req.slot_id;
        if (sid >= 0) {
            if (self.async_grammar_worker) |worker| {
                worker.unregisterSlot(@intCast(sid), req.async_grammar_gen) catch {};
            }
            if (self.async_grammar_cabi_enabled) {
                if (self.lib.strata_slot_clear_async_grammar_carryover) |clr_fn| {
                    _ = clr_fn(self.eng_handle, sid);
                }
                if (self.lib.strata_slot_set_async_grammar) |set_fn| {
                    _ = set_fn(self.eng_handle, sid, 0, 0);
                }
            }
        }
        req.async_grammar_armed = false;
        req.async_grammar_gen = 0;
        req.async_grammar_slot = -1;
    }

    fn clearAllAsyncGrammarCarryover(self: *NeuTRServingEngine) void {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC) return;
        if (!self.async_grammar_cabi_enabled) return;
        if (self.lib.strata_slot_clear_async_grammar_carryover) |clr_fn| {
            for (0..self.max_slots) |s| _ = clr_fn(self.eng_handle, @intCast(s));
        }
    }

    fn asyncGrammarReqEpoch(self: *const NeuTRServingEngine) u64 {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC) return 0;
        if (self.async_grammar_worker) |worker| {
            return worker.readStatsPod().req_epoch;
        }
        return 0;
    }

    fn confirmAsyncGrammarCommitted(
        self: *NeuTRServingEngine,
        req: *const GenRequest,
        commit_seq: u64,
        emitted: []const i32,
    ) void {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC) return;
        if (req.async_grammar_magic != ASYNC_GRAMMAR_REQ_MAGIC) return;
        if (!req.async_grammar_armed or req.slot_id < 0 or commit_seq == 0 or emitted.len == 0) return;
        if (self.async_grammar_worker) |worker| {
            worker.confirmCommitted(@intCast(req.slot_id), req.async_grammar_gen, commit_seq, emitted) catch {};
        }
    }

    fn pollCodecAndGrammarTelemetry(self: *NeuTRServingEngine) void {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC) return;
        var codec_st: cabi.StrataKvCodecStats = .{};
        var codec_ok = false;
        if (self.kv_codec_stats_poll_enabled) {
            if (self.lib.strata_get_kv_codec_stats) |st_fn| {
                if (st_fn(self.eng_handle, &codec_st) >= 0) codec_ok = true;
            }
        }
        var ag_st: cabi.StrataAsyncGrammarStats = .{};
        var ag_ok = false;
        if (self.async_grammar_stats_poll_enabled) {
            if (self.lib.strata_get_grammar_mailbox_stats) |st_fn| {
                if (st_fn(self.eng_handle, &ag_st) >= 0) ag_ok = true;
            }
        }
        if (self.async_grammar_worker) |worker| {
            const wp = worker.readStatsPod();
            if (!ag_ok and wp.initialized != 0) {
                ag_st = .{
                    .initialized = wp.initialized,
                    .active_slots = wp.active_slots,
                    .last_fail_closed = wp.last_fail_closed,
                    .max_compact_rows = wp.max_compact_rows,
                    .req_epoch = wp.req_epoch,
                    .resp_epoch = wp.resp_epoch,
                    .gpu_wait_hits = wp.gpu_wait_hits,
                    .gpu_wait_stalls = wp.gpu_wait_stalls,
                    .gpu_timeouts = wp.gpu_timeouts,
                    .gpu_wait_ns_total = wp.gpu_wait_ns_total,
                };
                ag_ok = true;
            } else if (ag_ok and wp.active_slots > ag_st.active_slots) {
                ag_st.active_slots = wp.active_slots;
            }
        }
        if (codec_ok or ag_ok) {
            self.status_mu.lock();
            if (codec_ok) {
                self.cached_kv_codec_stats = codec_st;
                self.kv_codec_stats_valid = true;
            }
            if (ag_ok) {
                self.cached_async_grammar_stats = ag_st;
                self.async_grammar_stats_valid = true;
            }
            self.status_mu.unlock();
        }
    }

    /// Refreshes cached Hyperdrive C-ABI stats on the owning GPU scheduler thread ONLY.
    /// HTTP `/health` worker threads read `cached_hd_cstats` under `status_mu` and NEVER
    /// invoke `strata_get_hyperdrive_stats` directly from worker threads.
    fn refreshHyperdriveTelemetryOnGpuThread(self: *NeuTRServingEngine) void {
        if (self.codec_grammar_magic != CODEC_GRAMMAR_STATE_MAGIC or !self.hd_stats_poll_enabled) return;
        if (self.lib.strata_get_hyperdrive_stats) |fn_hd| {
            var c_hd: hyperdrive.HyperdriveCStats = .{};
            if (fn_hd(self.eng_handle, &c_hd) >= 0) {
                self.status_mu.lock();
                self.cached_hd_cstats = c_hd;
                self.hd_stats_valid = true;
                self.status_mu.unlock();
            }
        }
    }

    pub fn recordSpoofAttemptsBlocked(self: *NeuTRServingEngine, count: usize) void {
        if (count > 0) {
            _ = self.spoof_attempts_blocked.fetchAdd(@intCast(count), .monotonic);
        }
    }

    pub const ParkSessionOutcome = union(enum) {
        parked: agent_pb.ParkResult,
        not_found: void,
    };

    /// Thread-safe session park RPC (`POST /v1/sessions/park`): pins either the explicit
    /// `prefix_cache_idx` or the most recent cached prefix snapshot associated with `session_id`.
    pub fn parkSession(
        self: *NeuTRServingEngine,
        session_id: []const u8,
        explicit_prefix_idx: ?usize,
        ttl_ms: u64,
    ) agent_pb.ParkError!ParkSessionOutcome {
        if (session_id.len == 0) return agent_pb.ParkError.EmptySessionId;
        self.gpu_access_mu.lock();
        defer self.gpu_access_mu.unlock();

        const target_snap: i32 = if (explicit_prefix_idx) |idx| blk_ex: {
            if (idx == 0 or idx > std.math.maxInt(i32)) return .not_found;
            break :blk_ex @intCast(idx);
        } else (self.session_last_snap.get(session_id) orelse return .not_found);

        const entry = self.prefix_cache.findEntryBySnapId(target_snap) orelse return .not_found;
        const pr = try self.park_registry.parkTokens(session_id, @intCast(entry.snap_id), entry.tokens, ttl_ms);
        return .{ .parked = pr };
    }

    /// Thread-safe session release RPC (`POST /v1/sessions/release`): unpins a parked `session_id`.
    pub fn releaseParkedSession(self: *NeuTRServingEngine, session_id: []const u8) bool {
        const released = self.park_registry.release(session_id);
        self.gpu_access_mu.lock();
        if (self.session_last_snap.fetchRemove(session_id)) |kv| {
            self.allocator.free(kv.key);
        }
        self.gpu_access_mu.unlock();
        return released;
    }

    fn noteSessionSnap(self: *NeuTRServingEngine, req: *const GenRequest, snap_id: i32) void {
        if (snap_id <= 0) return;
        const sid = req.session_id orelse return;
        if (self.session_last_snap.getPtr(sid)) |vp| {
            vp.* = snap_id;
            return;
        }
        if (self.session_last_snap.count() >= 256) {
            var it = self.session_last_snap.keyIterator();
            while (it.next()) |kp| self.allocator.free(kp.*);
            self.session_last_snap.clearRetainingCapacity();
        }
        const key_copy = self.allocator.dupe(u8, sid) catch return;
        self.session_last_snap.put(key_copy, snap_id) catch {
            self.allocator.free(key_copy);
        };
    }

    inline fn isRequestCancelled(self: *const NeuTRServingEngine, req: *const GenRequest) bool {
        return req.cancelled.load(.acquire) or self.branch_mgr.isSlotCancelled(req.slot_id);
    }

    pub fn configureOrbitalC2c(self: *NeuTRServingEngine, is_lossy_tier: bool, armed: bool, tier_commit_hash: u64) void {
        if (!is_lossy_tier or !armed or tier_commit_hash == 0) {
            self.orbital_c2c_armed = false;
            self.orbital_tier_commit_hash = 0;
            return;
        }
        self.orbital_c2c_armed = true;
        self.orbital_tier_commit_hash = tier_commit_hash;
    }

    fn isBatchSlotOwned(self: *const NeuTRServingEngine, slot_id: i32) bool {
        if (slot_id < 0 or @as(usize, @intCast(slot_id)) >= MAX_SLOTS) return false;
        return self.batch_slot_owned[@intCast(slot_id)];
    }

    fn publishOrbitalForSingleSeqIfSafe(self: *NeuTRServingEngine, req: *GenRequest) void {
        if (!self.orbital_c2c_armed or self.orbital_tier_commit_hash == 0) return;
        if (self.isBatchSlotOwned(0) and req.slot_id != 0) return;
        self.publishOrbitalForSlot(req, 0);
    }

    pub fn publishOrbitalForSlot(self: *NeuTRServingEngine, req: *GenRequest, slot_id: i32) void {
        if (!self.orbital_c2c_armed or self.orbital_tier_commit_hash == 0 or slot_id < 0) return;
        if (req.orbital_published_slot == slot_id) return;
        req.orbital_published_slot = slot_id;
        if (req.orbital_forced_blocks) |blks| {
            if (blks.len > 0) {
                if (self.lib.strata_qwen_orbital_set_forced_blocks) |set_fn| {
                    const n = @min(blks.len, cabi.STRATA_QWEN_ORBITAL_MAX_FORCED);
                    _ = set_fn(
                        self.eng_handle,
                        slot_id,
                        self.orbital_tier_commit_hash,
                        blks.ptr,
                        @intCast(n),
                        req.orbital_query_pos,
                        req.orbital_max_l1_blk_hint,
                        1,
                    );
                    return;
                }
            }
        }
        if (self.lib.strata_qwen_orbital_clear_slot) |clr_fn| {
            _ = clr_fn(self.eng_handle, slot_id);
        }
    }

    fn attachBranchIfRequested(self: *NeuTRServingEngine, req: *GenRequest) void {
        self.publishOrbitalForSlot(req, req.slot_id);
        if (req.branch_attached or req.slot_id < 0) return;
        const gid = req.branch_group_id orelse return;
        self.branch_mgr.attachSlotWithOptions(gid, req.branch_idx, req.slot_id, .{
            .external_cancel = &req.cancelled,
            .est_remaining_steps = @intCast(req.n_gen),
        }) catch |err| {
            std.log.warn("[GCPU-BRANCH] attachSlot failed for group='{s}' branch={d} slot={d}: {s}", .{
                gid,
                req.branch_idx,
                req.slot_id,
                @errorName(err),
            });
            return;
        };
        req.branch_attached = true;
    }

    fn recordCostDecode(self: *NeuTRServingEngine, batch_size: usize, latency_us: f64) void {
        self.cost_planner.recordDecodeStep(batch_size, latency_us);
        if (self.cost_planner.total_decode_updates <= 8 or (self.cost_planner.total_decode_updates & 7) == 0) {
            self.status_mu.lock();
            self.cached_cost_planner_stats = self.cost_planner.snapshotStats();
            self.status_mu.unlock();
        }
    }

    fn recordCostPrefill(self: *NeuTRServingEngine, chunk_tokens: usize, latency_us: f64, loop_passes: u8) void {
        // Normalize multi-pass looped-transformer prefill latency back to T=1 equivalent
        // so looped T=2..8 sessions never inflate the base prefill cost surface.
        const norm_us = if (loop_passes > 1)
            latency_us / @as(f64, @floatFromInt(loop_passes))
        else
            latency_us;
        self.cost_planner.recordPrefillStep(chunk_tokens, norm_us);
        self.status_mu.lock();
        self.cached_cost_planner_stats = self.cost_planner.snapshotStats();
        self.status_mu.unlock();
    }

    fn updatePriorityWaitingCountersLocked(self: *NeuTRServingEngine) void {
        var iw: u64 = 0;
        var bw: u64 = 0;
        for (self.waiting.items) |wr| {
            if (wr.cancelled.load(.acquire)) continue;
            if (wr.priority != 0) iw += 1 else bw += 1;
        }
        self.interactive_waiting.store(iw, .release);
        self.background_waiting.store(bw, .release);
        const admin_barrier = self.hasPendingAdminBarrierLocked() or self.stop_flag.load(.acquire);
        self.admin_barrier_flag.store(admin_barrier, .release);
        // P1-2: Only arm `interactive_waiting_flag` when an interactive request OR an admin
        // barrier / shutdown is pending — never when only background batch requests sit deferred!
        const want_break = (iw > 0) or admin_barrier;
        self.interactive_waiting_flag.store(want_break, .release);
    }

    fn compactCancelledWaitingLocked(
        self: *NeuTRServingEngine,
        disabled_out: ?[]*GenRequest,
    ) struct { cancelled: usize, n_disabled: usize } {
        var keep: usize = 0;
        var cancelled_cnt: usize = 0;
        var n_disabled: usize = 0;
        for (self.waiting.items) |wr| {
            if (wr.cancelled.load(.acquire)) {
                wr.release();
                cancelled_cnt += 1;
            } else if (disabled_out != null and self.hotswap_supported and !self.cfg.allow_request_hotswap and
                wr.desired_moe_mode != null and wr.desired_moe_mode.? != self.current_moe_mode and
                n_disabled < disabled_out.?.len)
            {
                disabled_out.?[n_disabled] = wr;
                n_disabled += 1;
                cancelled_cnt += 1;
            } else {
                self.waiting.items[keep] = wr;
                keep += 1;
            }
        }
        self.waiting.items.len = keep;
        self.updatePriorityWaitingCountersLocked();
        if (cancelled_cnt > 0 and self.waiting.items.len > 0) {
            // P1-2: Re-arm waiting_flag on cancellation during `drain_for_loop` so other waiting
            // requests are immediately re-evaluated instead of starving until active drains!
            self.waiting_flag.store(true, .release);
            self.cond.broadcast();
        } else if (self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked()) {
            self.waiting_flag.store(false, .release);
        }
        return .{ .cancelled = cancelled_cnt, .n_disabled = n_disabled };
    }

    fn updatePriorityActiveCounters(
        self: *NeuTRServingEngine,
        active_slice: []const *GenRequest,
        prefilling_slice: []const *GenRequest,
    ) void {
        var ia: u64 = 0;
        var ba: u64 = 0;
        for (active_slice) |ar| {
            if (ar.priority != 0) ia += 1 else ba += 1;
        }
        for (prefilling_slice) |pr| {
            if (pr.priority != 0) ia += 1 else ba += 1;
        }
        self.interactive_active.store(ia, .release);
        self.background_active.store(ba, .release);
        if (ia > 0) {
            self.last_interactive_ns.store(clampNsToI64(std.time.nanoTimestamp()), .release);
        }
        self.setActiveCount(active_slice.len + prefilling_slice.len);
    }

    inline fn hasPendingAdminBarrierLocked(self: *const NeuTRServingEngine) bool {
        return self.pending_hotswap != null or self.pending_sleep_wake != null;
    }

    inline fn updateAdminBarrierFlagLocked(self: *NeuTRServingEngine) void {
        self.admin_barrier_flag.store(self.hasPendingAdminBarrierLocked() or self.stop_flag.load(.acquire), .release);
    }

    pub fn requestSleep(self: *NeuTRServingEngine, level_in: i32) !SleepWakeResult {
        if (level_in != 1 and level_in != 2) return error.InvalidSleepLevel;
        if (self.lib.strata_sleep == null or self.lib.strata_wake_up == null) {
            return error.SleepUnsupported;
        }
        self.sleep_api_mu.lock();
        defer self.sleep_api_mu.unlock();

        var task = SleepWakeTask{
            .op = .sleep,
            .level = level_in,
        };
        {
            self.cond_mu.lock();
            defer self.cond_mu.unlock();
            if (self.stop_flag.load(.acquire)) return error.ServerShuttingDown;
            self.pending_sleep_wake = &task;
            self.waiting_flag.store(true, .release);
            self.interactive_waiting_flag.store(true, .release);
            self.admin_barrier_flag.store(true, .release);
            self.cond.broadcast();
            while (!task.done and !self.stop_flag.load(.acquire)) {
                task.cond.wait(&self.cond_mu);
            }
            if (self.pending_sleep_wake == &task) self.pending_sleep_wake = null;
            self.updateAdminBarrierFlagLocked();
        }
        if (task.rc < 0) return error.SleepFailed;
        const h = self.healthSnapshot();
        return .{
            .sleeping = h.sleeping,
            .sleep_level = h.sleep_level,
            .elapsed_ms = task.elapsed_ms,
            .sleep_count = h.sleep_count,
            .already_in_state = task.already_in_state,
        };
    }

    pub fn requestWakeUp(self: *NeuTRServingEngine) !SleepWakeResult {
        if (self.lib.strata_wake_up == null) {
            return error.SleepUnsupported;
        }
        self.sleep_api_mu.lock();
        defer self.sleep_api_mu.unlock();

        var task = SleepWakeTask{
            .op = .wake_up,
            .level = 0,
        };
        {
            self.cond_mu.lock();
            defer self.cond_mu.unlock();
            if (self.stop_flag.load(.acquire)) return error.ServerShuttingDown;
            self.pending_sleep_wake = &task;
            self.waiting_flag.store(true, .release);
            self.interactive_waiting_flag.store(true, .release);
            self.admin_barrier_flag.store(true, .release);
            self.cond.broadcast();
            while (!task.done and !self.stop_flag.load(.acquire)) {
                task.cond.wait(&self.cond_mu);
            }
            if (self.pending_sleep_wake == &task) self.pending_sleep_wake = null;
            self.updateAdminBarrierFlagLocked();
        }
        if (task.rc < 0) return error.WakeUpFailed;
        const h = self.healthSnapshot();
        return .{
            .sleeping = h.sleeping,
            .sleep_level = h.sleep_level,
            .elapsed_ms = task.elapsed_ms,
            .sleep_count = h.sleep_count,
            .already_in_state = task.already_in_state,
        };
    }

    pub fn sleep(self: *NeuTRServingEngine, level: i32) engine_vtable.EngineError!void {
        _ = self.requestSleep(level) catch |err| return switch (err) {
            error.InvalidSleepLevel => error.InvalidParams,
            error.SleepUnsupported => error.Unsupported,
            else => error.BackendFailure,
        };
    }

    pub fn wakeUp(self: *NeuTRServingEngine) engine_vtable.EngineError!void {
        _ = self.requestWakeUp() catch |err| return switch (err) {
            error.SleepUnsupported => error.Unsupported,
            else => error.BackendFailure,
        };
    }

    pub const LoopHaltEpsState = struct {
        enabled: bool = false,
        eps_by_pass: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
        loop_pack_loaded: bool = false,
    };

    pub fn getLoopHaltEpsState(self: *NeuTRServingEngine) LoopHaltEpsState {
        self.status_mu.lock();
        defer self.status_mu.unlock();
        return .{
            .enabled = self.loop_halt_eps_enabled,
            .eps_by_pass = self.loop_halt_eps_by_pass,
            .loop_pack_loaded = self.loop_pack_loaded,
        };
    }

    pub fn setLoopHaltEpsByPass(
        self: *NeuTRServingEngine,
        enabled: bool,
        eps_by_pass: [8]f32,
    ) error{ InvalidLoopHaltEps, LoopPackNotLoaded, LoopHaltEpsUnsupported, BackendFailure }!LoopHaltEpsState {
        if (!std.math.isFinite(eps_by_pass[0]) or eps_by_pass[0] != 0.0) {
            return error.InvalidLoopHaltEps;
        }
        for (eps_by_pass) |v| {
            if (!std.math.isFinite(v) or v < 0.0) return error.InvalidLoopHaltEps;
        }
        if (!self.loop_pack_loaded) return error.LoopPackNotLoaded;
        const set_fn = self.lib.strata_set_loop_halt_eps_by_pass orelse return error.LoopHaltEpsUnsupported;

        self.gpu_access_mu.lock();
        const rc = set_fn(self.eng_handle, if (enabled) 1 else 0, &eps_by_pass);
        self.gpu_access_mu.unlock();
        if (rc != 0) return error.BackendFailure;

        self.status_mu.lock();
        self.loop_halt_eps_enabled = enabled;
        self.loop_halt_eps_by_pass = eps_by_pass;
        const st = LoopHaltEpsState{
            .enabled = self.loop_halt_eps_enabled,
            .eps_by_pass = self.loop_halt_eps_by_pass,
            .loop_pack_loaded = self.loop_pack_loaded,
        };
        self.status_mu.unlock();
        return st;
    }

    pub fn evictPrefixEntries(
        self: *NeuTRServingEngine,
        tokens_opt: ?[]const i32,
        tag_hash: u64,
        evict_children: bool,
    ) engine_vtable.PrefixEvictResult {
        self.gpu_access_mu.lock();
        defer self.gpu_access_mu.unlock();
        const res = self.prefix_cache.evictEntries(tokens_opt, tag_hash, evict_children);
        self.status_mu.lock();
        self.cached_pc_stats = self.prefix_cache.stats();
        self.status_mu.unlock();
        return res;
    }

    const SleepWakeExecResult = struct {
        rc: i32,
        elapsed_ms: f64,
        already_in_state: bool,
    };

    fn executeSleepOnSched(self: *NeuTRServingEngine, level_in: i32) SleepWakeExecResult {
        const level: i32 = if (level_in == 2) 2 else 1;
        const sleep_fn = self.lib.strata_sleep orelse return .{ .rc = -1, .elapsed_ms = 0.0, .already_in_state = false };
        if (self.is_sleeping and self.current_sleep_level == level) {
            return .{ .rc = 0, .elapsed_ms = 0.0, .already_in_state = true };
        }
        const t0 = std.time.nanoTimestamp();
        if (self.is_sleeping and self.current_sleep_level != level) {
            if (self.lib.strata_wake_up) |wake_fn| {
                const wrc = wake_fn(self.eng_handle);
                if (wrc < 0) return .{ .rc = wrc, .elapsed_ms = 0.0, .already_in_state = false };
                self.is_sleeping = false;
                self.current_sleep_level = 0;
            }
        }
        // Release idle single/slot KV mappings before VMM unmap
        self.clearAllAsyncGrammarCarryover();
        self.lib.strata_reset(self.eng_handle);
        if (self.lib.strata_slot_release) |rel_fn| {
            for (0..self.max_slots) |s| rel_fn(self.eng_handle, @intCast(s));
        }
        const rc = sleep_fn(self.eng_handle, level);
        const dt_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1_000_000.0;
        if (rc >= 0) {
            self.is_sleeping = true;
            self.current_sleep_level = level;
            self.status_mu.lock();
            self.cached_sleeping = true;
            self.cached_sleep_level = level;
            self.cached_sleep_count += 1;
            self.cached_last_sleep_ms = dt_ms;
            self.status_mu.unlock();
            self.refreshVmmTelemetry();
            std.log.info("[ZIG-STRATA] GPU entered sleep (level={d}) in {d:.1} ms", .{ level, dt_ms });
        } else {
            std.log.err("[ZIG-STRATA] strata_sleep(level={d}) failed (rc={d}, {d:.1} ms)", .{ level, rc, dt_ms });
        }
        return .{ .rc = rc, .elapsed_ms = dt_ms, .already_in_state = false };
    }

    fn executeWakeUpOnSched(self: *NeuTRServingEngine) SleepWakeExecResult {
        const wake_fn = self.lib.strata_wake_up orelse return .{ .rc = -1, .elapsed_ms = 0.0, .already_in_state = false };
        const c_sleeping: bool = if (self.lib.strata_is_sleeping) |is_fn| (is_fn(self.eng_handle) != 0) else self.is_sleeping;
        if (!self.is_sleeping and !c_sleeping) {
            return .{ .rc = 0, .elapsed_ms = 0.0, .already_in_state = true };
        }
        const t0 = std.time.nanoTimestamp();
        const rc = wake_fn(self.eng_handle);
        const dt_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1_000_000.0;
        if (rc >= 0) {
            self.is_sleeping = false;
            self.current_sleep_level = 0;
            self.status_mu.lock();
            self.cached_sleeping = false;
            self.cached_sleep_level = 0;
            self.cached_last_wake_ms = dt_ms;
            self.status_mu.unlock();
            self.refreshVmmTelemetry();
            std.log.info("[ZIG-STRATA] GPU woke from sleep in {d:.1} ms (zero CUDA graph recapture)", .{dt_ms});
        } else {
            std.log.err("[ZIG-STRATA] strata_wake_up failed (rc={d}, {d:.1} ms)", .{ rc, dt_ms });
        }
        return .{ .rc = rc, .elapsed_ms = dt_ms, .already_in_state = false };
    }

    pub fn requestHotswap(self: *NeuTRServingEngine, target: MoeMode, update_default: bool, force: bool) !MoeHotswapResult {
        try validateMoeModeSwitchPolicy(self.cfg.hyperdrive_cfg.tier, self.cfg.server_port, target);
        if (!self.hotswap_supported or self.lib.strata_hotswap_moe == null) {
            return error.HotswapUnsupported;
        }
        self.hotswap_api_mu.lock();
        defer self.hotswap_api_mu.unlock();

        var task = HotswapTask{
            .target = target,
            .update_default = update_default,
            .force = force,
        };
        {
            self.cond_mu.lock();
            defer self.cond_mu.unlock();
            if (self.stop_flag.load(.acquire)) return error.ServerShuttingDown;
            self.pending_hotswap = &task;
            self.waiting_flag.store(true, .release);
            self.interactive_waiting_flag.store(true, .release);
            self.admin_barrier_flag.store(true, .release);
            self.cond.broadcast();
            while (!task.done and !self.stop_flag.load(.acquire)) {
                task.cond.wait(&self.cond_mu);
            }
            if (self.pending_hotswap == &task) self.pending_hotswap = null;
            self.updateAdminBarrierFlagLocked();
        }
        if (task.rc == -4) return error.HotswapCooldownActive;
        if (task.rc < 0) return error.HotswapFailed;
        const h = self.healthSnapshot();
        return .{
            .prev_mode = task.prev_mode,
            .moe_mode = h.moe_mode,
            .default_moe_mode = h.default_moe_mode,
            .reloaded_weights = task.reloaded,
            .swap_ms = task.elapsed_ms,
            .hotswap_count = h.hotswap_count,
        };
    }

    fn executeHotswapOnSched(self: *NeuTRServingEngine, target: MoeMode, update_default: bool) struct {
        rc: i32,
        elapsed_ms: f64,
        prev_mode: MoeMode,
        reloaded: bool,
    } {
        const prev = self.current_moe_mode;
        validateMoeModeSwitchPolicy(self.cfg.hyperdrive_cfg.tier, self.cfg.server_port, target) catch {
            return .{ .rc = -5, .elapsed_ms = 0.0, .prev_mode = prev, .reloaded = false };
        };
        const hs_fn = self.lib.strata_hotswap_moe orelse {
            return .{ .rc = -1, .elapsed_ms = 0.0, .prev_mode = prev, .reloaded = false };
        };
        if (!self.hotswap_supported) {
            return .{ .rc = -1, .elapsed_ms = 0.0, .prev_mode = prev, .reloaded = false };
        }

        const t0 = std.time.nanoTimestamp();
        if (target == prev) {
            if (update_default) {
                self.cond_mu.lock();
                self.default_moe_mode = target;
                self.cond_mu.unlock();
                self.status_mu.lock();
                self.cached_default_moe_mode = target;
                self.status_mu.unlock();
            }
            return .{ .rc = 1, .elapsed_ms = 0.0, .prev_mode = prev, .reloaded = false };
        }

        const need_weight_reload = (target.cMode() != prev.cMode());
        if (need_weight_reload) {
            // Clear prefix snapshots & suffix cache so KV distributions never mix across NVFP4 <-> Q3_32
            self.prefix_cache.clear();
            self.prefix_cache.max_bytes = if (target == .nvfp4) self.nvfp4_prefix_max_bytes else self.fast_prefix_max_bytes;
            self.grace_suffix.resetAll();
            if (self.disk_prefix_cache) |dpc| {
                const ov_salt = self.cfg.model_fingerprint_salt;
                const new_id = nvme_pck.ModelIdentity.fromConfig(
                    self.model_cfg,
                    self.disk_kv_dtype,
                    self.cfg.qsa_enabled,
                    self.cfg.has_dflash2,
                    @intFromEnum(target),
                    ov_salt,
                );
                dpc.updateIdentity(new_id) catch {};
                _ = pruneNvmePrefixCacheDir(self.allocator, dpc, false);
            }
            if (self.lib.strata_clear_suffix_cache) |sc_fn| sc_fn(self.eng_handle);
            self.clearAllAsyncGrammarCarryover();
            self.lib.strata_reset(self.eng_handle);
            if (self.lib.strata_slot_release) |rel_fn| {
                for (0..self.max_slots) |s| rel_fn(self.eng_handle, @intCast(s));
            }
        }

        const mass_thresh: f32 = switch (target) {
            .nvfp4, .q3_32, .w3_qad => 0.0,
            .q3_32_pruned => self.cfg.fast_prune_thresh,
        };
        const min_k: i32 = self.cfg.fast_prune_min_k;
        const vmm_cap_mib: i64 = if (target == .nvfp4) self.nvfp4_vmm_cap_mib else self.cfg.fast_vmm_cap_mib;
        const vmm_warm_mib: i64 = if (target == .nvfp4) self.nvfp4_vmm_warm_mib else self.cfg.fast_vmm_warm_mib;

        const rc = hs_fn(
            self.eng_handle,
            target.cMode(),
            mass_thresh,
            min_k,
            0,
            vmm_cap_mib,
            vmm_warm_mib,
        );
        const reloaded = (rc == 0);

        if (rc >= 0) {
            // Re-warm all CUDA graphs + active MoE kernels immediately after hotswap so first token has 0 capture skew!
            if (self.model_cfg.use_cuda != 0 and self.model_cfg.use_cuda_graph != 0) {
                if (self.lib.strata_warmup_batch_graphs) |warmup_fn| {
                    const warm_k = effectiveWarmupK(self.cfg);
                    _ = warmup_fn(self.eng_handle, @intCast(self.max_slots), warm_k);
                    if (self.cfg.adaptive_batch_draft_k and self.model_cfg.has_mtp != 0 and self.max_slots >= 7) {
                        const k_med = computeAdaptiveBatchDraftK(8, self.cfg.draft_k);
                        if (k_med > 0 and k_med != warm_k) {
                            _ = warmup_fn(self.eng_handle, @intCast(self.max_slots), k_med);
                        }
                    }
                }
                self.lib.strata_reset(self.eng_handle);
                if (self.lib.strata_slot_release) |rel_fn| {
                    for (0..self.max_slots) |s| rel_fn(self.eng_handle, @intCast(s));
                }
            }
            // Re-init optional device loop if active and weights moved
            if (reloaded and self.devloop != null) {
                if (self.lib.strata_devloop_destroy) |dl_d| dl_d(self.devloop.?);
                self.devloop = null;
                if (self.lib.strata_devloop_create) |dl_c| {
                    var err_buf: [256]u8 = [_]u8{0} ** 256;
                    self.devloop = dl_c(self.eng_handle, @intCast(self.devloop_cap), &err_buf, @intCast(err_buf.len));
                }
            }
            const done_ns = std.time.nanoTimestamp();
            const dt_ms = @as(f64, @floatFromInt(done_ns - t0)) / 1_000_000.0;
            self.current_moe_mode = target;
            self.last_hotswap_done_ns = done_ns;
            self.other_mode_wait_since_ns = 0;
            if (update_default) {
                self.cond_mu.lock();
                self.default_moe_mode = target;
                self.cond_mu.unlock();
            }
            self.status_mu.lock();
            self.cached_moe_mode = target;
            if (update_default) self.cached_default_moe_mode = target;
            self.cached_hotswap_count += 1;
            self.cached_last_hotswap_ms = dt_ms;
            self.cached_last_hotswap_done_ns = done_ns;
            self.status_mu.unlock();
            self.refreshVmmTelemetry();
            std.log.info("[ZIG-STRATA] MoE hotswap {s} -> {s} ({s}) in {d:.1} ms (vmm_cap={d} MiB, vmm_warm={d} MiB)", .{
                prev.asStr(),
                target.asStr(),
                if (reloaded) "O_DIRECT weight reload" else "param-only",
                dt_ms,
                vmm_cap_mib,
                vmm_warm_mib,
            });
            return .{ .rc = rc, .elapsed_ms = dt_ms, .prev_mode = prev, .reloaded = reloaded };
        } else {
            const dt_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1_000_000.0;
            self.refreshVmmTelemetry();
            std.log.err("[ZIG-STRATA] MoE hotswap {s} -> {s} FAILED (rc={d}, {d:.1} ms)", .{
                prev.asStr(),
                target.asStr(),
                rc,
                dt_ms,
            });
            return .{ .rc = rc, .elapsed_ms = dt_ms, .prev_mode = prev, .reloaded = reloaded };
        }
    }

    pub fn submit(self: *NeuTRServingEngine, prompt_text: []const u8, params: SamplingParams) !*GenRequest {
        const prompt_tokens = try self.tokenizer.encode(self.allocator, prompt_text);
        return self.submitOwnedTokens(prompt_tokens, prompt_text, params);
    }

    pub fn submitTokens(self: *NeuTRServingEngine, tokens_in: []const i32, params: SamplingParams) !*GenRequest {
        if (tokens_in.len == 0) return error.EmptyPrompt;
        const vocab_n = self.model_cfg.vocab;
        for (tokens_in) |t| {
            if (t < 0 or (vocab_n > 0 and t >= vocab_n)) return error.InvalidTokenId;
        }
        const prompt_tokens = try self.allocator.dupe(i32, tokens_in);
        return self.submitOwnedTokens(prompt_tokens, null, params);
    }

    fn submitOwnedTokens(self: *NeuTRServingEngine, prompt_tokens_in: []i32, prompt_text_opt: ?[]const u8, params: SamplingParams) !*GenRequest {
        var prompt_tokens = prompt_tokens_in;
        var owned_prompt_tokens = true;
        errdefer if (owned_prompt_tokens) self.allocator.free(prompt_tokens);
        if (prompt_tokens.len == 0) return error.EmptyPrompt;

        var vis_images: []vision.ProcessedImage = &.{};
        errdefer {
            for (vis_images) |*vi| vi.deinit(self.allocator);
            if (vis_images.len > 0) self.allocator.free(vis_images);
        }
        var vis_spans: []vision.ImageSpanHash = &.{};
        errdefer if (vis_spans.len > 0) self.allocator.free(vis_spans);
        var vis_tok_idx: []i32 = &.{};
        errdefer if (vis_tok_idx.len > 0) self.allocator.free(vis_tok_idx);
        var mrope_pos3: []i32 = &.{};
        errdefer if (mrope_pos3.len > 0) self.allocator.free(mrope_pos3);
        var rope_delta: i32 = 0;

        const has_media_items = params.media_items.len > 0;
        const n_media = if (has_media_items) params.media_items.len else params.image_urls.len;
        if (n_media > 0) {
            if (!self.cfg.has_vision or self.lib.strata_vision_encode_image == null or self.lib.strata_prefill_vision == null) {
                return error.VisionNotLoaded;
            }
            const vcfg: vision.PreprocessConfig = .{
                .max_pixels = self.cfg.vision_max_pixels,
            };
            var imgs = try self.allocator.alloc(vision.ProcessedImage, n_media);
            var imgs_filled: usize = 0;
            errdefer {
                for (0..imgs_filled) |k| imgs[k].deinit(self.allocator);
                self.allocator.free(imgs);
            }
            const grids = try self.allocator.alloc(vision.GridTHW, n_media);
            defer self.allocator.free(grids);
            const hashes = try self.allocator.alloc([32]u8, n_media);
            defer self.allocator.free(hashes);
            const is_video = try self.allocator.alloc(bool, n_media);
            defer self.allocator.free(is_video);

            if (has_media_items) {
                for (params.media_items, 0..) |mitem, k| {
                    imgs[k] = try vision.preprocessMediaItem(
                        self.allocator,
                        mitem,
                        vcfg,
                        self.cfg.video_max_tokens,
                        self.cfg.vision_allow_file_uri,
                    );
                    grids[k] = imgs[k].grid;
                    hashes[k] = imgs[k].sha256;
                    is_video[k] = imgs[k].is_video;
                    imgs_filled += 1;
                }
            } else {
                for (params.image_urls, 0..) |u, k| {
                    imgs[k] = try vision.preprocessImageUrl(self.allocator, u, vcfg, self.cfg.vision_allow_file_uri);
                    grids[k] = imgs[k].grid;
                    hashes[k] = imgs[k].sha256;
                    is_video[k] = false;
                    imgs_filled += 1;
                }
            }
            var expanded = try vision.expandVisionPadTokens(self.allocator, prompt_tokens, grids, hashes, is_video, 2);
            errdefer expanded.deinit(self.allocator);
            var mrope = try vision.computeMRopePositions(self.allocator, expanded.tokens, grids, 2, 0, 0);
            errdefer mrope.deinit(self.allocator);

            // Commit vision state (no further fallible ops inside this block)
            self.allocator.free(prompt_tokens);
            prompt_tokens = expanded.tokens;
            vis_images = imgs;
            imgs_filled = 0; // transferred
            vis_spans = expanded.spans;
            vis_tok_idx = expanded.vis_tok_idx;
            mrope_pos3 = mrope.pos3;
            rope_delta = mrope.rope_delta;
        }

        const max_ctx: usize = @intCast(self.model_cfg.max_context);
        if (prompt_tokens.len + 2 >= max_ctx) return error.PromptTooLong;
        if (params.exact_prefix_opts.require_exact_prefix_tokens) |k_req| {
            if (k_req > prompt_tokens.len) return error.ExactPrefixTokensExceedPrompt;
        }

        const n_gen: usize = if (params.prefill_only)
            0
        else
            @max(@as(usize, 1), @min(params.max_tokens, max_ctx - prompt_tokens.len - 1));
        var need_ctx_u: usize = @min(max_ctx, prompt_tokens.len + @max(@as(usize, 1), n_gen));
        var yarn_tier = computeYarnTier(need_ctx_u, self.orig_max_pos, self.max_yarn_factor, self.dynamic_yarn_enabled);
        if (vis_spans.len > 0) {
            // Pin vision requests to YaRN tier 1 so YaRN never resizes mid-vision
            need_ctx_u = @min(need_ctx_u, self.orig_max_pos);
            yarn_tier = 1;
        }
        const req_loop_passes: u8 = if (params.loop_passes == 0)
            self.default_loop_passes
        else blk: {
            if (params.loop_passes > self.max_loop_passes) return error.UnsupportedLoopPasses;
            break :blk params.loop_passes;
        };
        const raw_cd_omega: f32 = if (params.loop_cd_omega) |w| blk: {
            if (!std.math.isFinite(w) or w < 0.0 or w > 1.0) return error.InvalidLoopCdOmega;
            break :blk w;
        } else self.default_loop_cd_omega;
        const req_loop_cd_omega: f32 = if (req_loop_passes >= 2 and self.loop_pack_loaded) raw_cd_omega else 0.0;
        const req_loop_cd_key: u16 = quantizeLoopCdKey(req_loop_passes, req_loop_cd_omega);
        const req_priority: u8 = if (params.priority == 0) 0 else 1;
        var stops = try self.allocator.alloc([]u8, params.stops.len);
        var stops_filled: usize = 0;
        errdefer {
            for (0..stops_filled) |i| self.allocator.free(stops[i]);
            self.allocator.free(stops);
        }
        for (params.stops) |s| {
            stops[stops_filled] = try self.allocator.dupe(u8, s);
            stops_filled += 1;
        }

        const eff_think_temp: ?f64 = params.thinking_temperature orelse
            (if (params.temperature > 0.0 and params.top_k != 1) self.cfg.default_thinking_temperature else null);
        const max_req_temp: f64 = if (eff_think_temp) |tt| @max(params.temperature, tt) else params.temperature;
        const has_v14_spec_ex = (self.lib.strata_slot_spec_step_batch_ex != null);
        const greedy_like = (max_req_temp <= self.cfg.spec_greedy_max_temp or params.top_k == 1) and params.repetition_penalty == 1.0;
        const sampled_spec_ok = has_v14_spec_ex and (self.model_cfg.has_mtp != 0 or self.cfg.has_dflash2) and (params.repetition_penalty == 1.0);
        const want_spec = !params.prefill_only and !params.disable_spec and self.cfg.draft_k > 0 and (self.model_cfg.has_mtp != 0 or self.model_cfg.suffix_lookup != 0 or self.cfg.has_dflash2) and (greedy_like or sampled_spec_ok);
        const needs_sampling = !params.prefill_only and (!(max_req_temp <= 0.0 or params.top_k == 1) or params.repetition_penalty != 1.0);

        const seed_val: u64 = params.seed orelse @as(u64, @truncate(@as(u128, @bitCast(std.time.nanoTimestamp()))));
        var seen = std.AutoHashMap(i32, void).init(self.allocator);
        errdefer seen.deinit();
        if (needs_sampling and params.repetition_penalty != 1.0) {
            for (prompt_tokens) |t| try seen.put(t, {});
        }

        const has_tools = !params.prefill_only and (params.tools_json != null and params.tools_json.?.len > 0);
        const is_empty_allowed = (params.allowed_tools != null and params.allowed_tools.?.len == 0);
        const has_nonempty_allowed = (params.allowed_tools != null and params.allowed_tools.?.len > 0);
        const ban_tool_call_always = has_tools and (params.tool_choice == .none or is_empty_allowed);
        const ban_in_think_tok: i32 = if (ban_tool_call_always or params.tool_choice.wantsBanInThink(has_tools))
            self.vocab_grammar_idx.tok_tool_call_open
        else
            -1;
        var opt_grammar: ?tool_gram.ToolGrammarState = null;
        errdefer if (opt_grammar) |*tg| tg.deinit();
        var opt_async_eval: ?grammar_worker.AnyGrammarEvaluator = null;
        errdefer if (opt_async_eval) |*ev| ev.deinit(self.allocator);
        var async_grammar_is_tool = false;
        const want_tool_grammar = has_tools and !ban_tool_call_always and
            (params.tool_choice.requiresGrammar() or (params.tool_choice == .auto and has_nonempty_allowed));
        const want_req_grammar = !params.prefill_only and params.grammar_spec.isConstrained();
        if (want_tool_grammar and want_req_grammar) {
            return error.ConflictingGrammarConstraints;
        }
        if (want_req_grammar) {
            if (self.cfg.async_grammar == .off) {
                return error.AsyncGrammarDisabled;
            }
            opt_async_eval = try self.ensureGrammarCache().createEvaluator(
                self.allocator,
                params.grammar_spec,
                self.grammarVocabFingerprint(),
            );
        } else if (want_tool_grammar) {
            const schema_set = try tool_gram.ToolSchemaSet.fromJsonTools(
                self.allocator,
                params.tools_json.?,
                params.tool_choice,
                params.parallel_tool_calls,
                params.allowed_tools,
            );
            if (self.cfg.async_grammar == .on) {
                opt_async_eval = try ToolGrammarAsyncAdapter.initEvaluator(
                    self.allocator,
                    schema_set,
                    &self.vocab_grammar_idx,
                );
                async_grammar_is_tool = true;
            } else {
                // Activate immediately on token 0 when thinking is disabled;
                // when thinking is enabled, keep inactive until `commitThinkClose`!
                opt_grammar = tool_gram.ToolGrammarState.init(schema_set, !params.started_in_think);
            }
        }

        const domain_sig = params.domain_sig_override orelse batch_affinity.fingerprintCombined(prompt_tokens, prompt_text_opt orelse "");

        var owned_session_id: ?[]u8 = null;
        errdefer if (owned_session_id) |sid| self.allocator.free(sid);
        if (params.session_id) |raw_sid| {
            const trimmed_sid = std.mem.trim(u8, raw_sid, " \t\r\n");
            if (trimmed_sid.len > 0) {
                owned_session_id = try self.allocator.dupe(u8, trimmed_sid);
            }
        }
        var owned_branch_group_id: ?[]u8 = null;
        errdefer if (owned_branch_group_id) |gid| self.allocator.free(gid);
        if (params.branch_group_id) |raw_gid| {
            const trimmed_gid = std.mem.trim(u8, raw_gid, " \t\r\n");
            if (trimmed_gid.len > 0) {
                owned_branch_group_id = try self.allocator.dupe(u8, trimmed_gid);
            }
        }
        const park_on_finish = params.park and (owned_session_id != null);

        var owned_orb_blks: ?[]u32 = null;
        errdefer if (owned_orb_blks) |ob| self.allocator.free(ob);
        var orb_max_blk_hint: u32 = params.orbital_max_l1_blk_hint;
        if (self.orbital_c2c_armed and params.orbital_forced_blocks.len > 0) {
            const n_ob = @min(params.orbital_forced_blocks.len, cabi.STRATA_QWEN_ORBITAL_MAX_FORCED);
            owned_orb_blks = try self.allocator.dupe(u32, params.orbital_forced_blocks[0..n_ob]);
        } else if (self.orbital_c2c_armed and n_media == 0 and prompt_text_opt != null) {
            if (params.orbital_live_tail) |lt_in| {
                // HTTP thread: exact offsets from the engine's own `prompt_tokens` (zero re-tokenize).
                // Strictly :8086-only (`self.orbital_c2c_armed`): wire STRATA_ORB1_IR_CUT* env defaults when unset.
                var lt = lt_in;
                if (lt.ir_cut_cfg == null) {
                    const env_ir = ir_cut.configFromEnv(true);
                    if (env_ir.enabled) lt.ir_cut_cfg = env_ir;
                }
                if (qwen_orbital_live.computeQwenForcedBlocks(self.allocator, self.tokenizer, prompt_text_opt.?, prompt_tokens, lt)) |fr| {
                    orb_max_blk_hint = fr.n_blks_lim;
                    if (fr.blocks.len > 0) owned_orb_blks = fr.blocks else self.allocator.free(fr.blocks);
                } else |_| {}
            }
        }

        const req = try self.allocator.create(GenRequest);
        errdefer self.allocator.destroy(req);

        {
            const submit_now_ns = std.time.nanoTimestamp();
            self.cond_mu.lock();
            defer self.cond_mu.unlock();
            try self.waiting.ensureUnusedCapacity(1);
            owned_prompt_tokens = false;
            req.* = .{
                .allocator = self.allocator,
                .ref_count = std.atomic.Value(u32).init(2), // 1 for HTTP handler, 1 for scheduler
                .prompt_tokens = prompt_tokens,
                .domain_sig = domain_sig,
                .team_hash = params.team_hash,
                .n_gen = n_gen,
                .need_ctx = @intCast(need_ctx_u),
                .yarn_tier = yarn_tier,
                .loop_passes = req_loop_passes,
                .loop_cd_omega = req_loop_cd_omega,
                .loop_cd_key = req_loop_cd_key,
                .priority = req_priority,
                .ponder_on_fork = params.ponder_on_fork and req_loop_passes >= 2 and self.loop_pack_loaded,
                .ponder_tau = if (std.math.isFinite(params.ponder_tau)) @max(@as(f32, 0.0), @min(@as(f32, 10.0), params.ponder_tau)) else 1.40,
                .ponder_omega = if (std.math.isFinite(params.ponder_omega)) @max(@as(f32, 0.0), @min(@as(f32, 1.0), params.ponder_omega)) else 0.0,
                .temperature = params.temperature,
                .thinking_temperature = eff_think_temp,
                .thinking_cool_after = if (params.thinking_cool_after > 0) params.thinking_cool_after else blk_ca: {
                    if (std.posix.getenv("STRATA_THINK_COOL_AFTER")) |ev| {
                        break :blk_ca std.fmt.parseInt(u32, ev, 10) catch 0;
                    }
                    break :blk_ca 0;
                },
                .thinking_cool_floor = params.thinking_cool_floor,
                .think_converge = params.think_converge orelse blk_tc: {
                    if (std.posix.getenv("STRATA_THINK_CONVERGE")) |ev| {
                        break :blk_tc !(ev.len > 0 and ev[0] == '0');
                    }
                    break :blk_tc true;
                },
                .top_p = params.top_p,
                .top_k = params.top_k,
                .min_p = params.min_p,
                .repetition_penalty = params.repetition_penalty,
                .stops = stops,
                .ignore_eos = params.ignore_eos,
                .desired_moe_mode = params.desired_moe_mode,
                .is_chat = params.is_chat,
                .started_in_think = params.started_in_think,
                .thinking_disabled = params.thinking_disabled,
                .in_thinking = params.started_in_think,
                .think_guard_enabled = params.think_guard_enabled and self.cfg.think_guard_enabled,
                .return_token_ids = params.return_token_ids,
                .accept_top_k = params.accept_top_k,
                .accept_margin = params.accept_margin,
                .accept_soft = params.accept_soft,
                .photon_req_mode = params.photon_req_mode,
                .orbital_forced_blocks = owned_orb_blks,
                .orbital_query_pos = params.orbital_query_pos,
                .orbital_max_l1_blk_hint = orb_max_blk_hint,
                .force_prefix_save = params.force_prefix_save or park_on_finish or params.prefill_only,
                .prefill_only = params.prefill_only,
                .ephemeral_prefix = params.ephemeral_prefix,
                .prefix_tag_hash = params.prefix_tag_hash,
                .exact_prefix_opts = .{
                    .require_exact_prefix = params.exact_prefix_opts.require_exact_prefix,
                    .parent_prefix_id = null,
                    .parent_prefix_hash = params.exact_prefix_opts.parent_prefix_hash,
                    .require_exact_prefix_tokens = params.exact_prefix_opts.require_exact_prefix_tokens,
                },
                .want_spec = want_spec,
                .needs_sampling = needs_sampling,
                .prng = std.Random.DefaultPrng.init(seed_val),
                .event_q = EventQueue.init(self.allocator),
                .cancelled = std.atomic.Value(bool).init(false),
                .gen_ids = std.ArrayList(i32).init(self.allocator),
                .seen_tokens = seen,
                .pending_raw = std.ArrayList(u8).init(self.allocator),
                .decoded_text = std.ArrayList(u8).init(self.allocator),
                .emitted_text = std.ArrayList(u8).init(self.allocator),
                .use_qsa_prefill = self.cfg.qsa_enabled and prompt_tokens.len > 1024,
                .submitted_ns = submit_now_ns,
                .served_moe_mode = self.currentMoeMode(),
                .spec_seed = seed_val,
                .ban_in_think_tok = ban_in_think_tok,
                .ban_tool_call_always = ban_tool_call_always,
                .tool_grammar = opt_grammar,
                .pending_async_eval = opt_async_eval,
                .async_grammar_wanted = (opt_async_eval != null),
                .async_grammar_is_tool = async_grammar_is_tool,
                .session_id = owned_session_id,
                .park_on_finish = park_on_finish,
                .park_ttl_ms = params.park_ttl_ms,
                .branch_group_id = owned_branch_group_id,
                .branch_idx = params.branch_idx,
                .vis_images = vis_images,
                .vis_spans = vis_spans,
                .vis_tok_idx = vis_tok_idx,
                .mrope_pos3 = mrope_pos3,
                .rope_delta = rope_delta,
            };
            self.waiting.appendAssumeCapacity(req);
            if (req_priority != 0) {
                self.last_interactive_ns.store(clampNsToI64(submit_now_ns), .release);
            }
            self.updatePriorityWaitingCountersLocked();
            self.waiting_flag.store(true, .release);
            self.cond.broadcast();
        }
        return req;
    }

    fn auditTelemetry(self: *NeuTRServingEngine) !f64 {
        var ex: [cabi.CH_COUNT]f32 = undefined;
        var tl: [cabi.CH_COUNT]f32 = undefined;
        self.lib.strata_get_telemetry(self.eng_handle, &ex, &tl);
        var st: cabi.RuntimeStats = .{};
        self.lib.strata_get_stats(self.eng_handle, &st);
        var vmm_st: VmmKvStats = .{};
        if (self.lib.strata_get_vmm_stats) |vmm_fn| {
            vmm_st.enabled = (vmm_fn(self.eng_handle, &vmm_st.mapped_bytes, &vmm_st.cap_bytes, &vmm_st.free_cache_bytes, &vmm_st.peak_bytes) != 0);
        }
        if (vmm_st.enabled) {
            if (self.lib.strata_get_vmm_warm_cap) |wc_fn| {
                vmm_st.warm_cap_bytes = wc_fn(self.eng_handle);
            }
        }
        const fern_st = queryFernDualBankStatsOnHandle(self.lib, self.eng_handle, self.cfg.fern_dual_bank);
        var orb_st: cabi.StrataQwenOrbitalStats = .{};
        const poll_orb = self.orbital_c2c_armed and self.cfg.orbital_c2c_armed;
        if (poll_orb) {
            if (self.lib.strata_qwen_orbital_get_stats) |orb_st_fn| {
                _ = orb_st_fn(self.eng_handle, &orb_st);
            }
        }
        var sum: f64 = 0.0;
        for (ex) |v| sum += @floatCast(v);

        self.status_mu.lock();
        if (sum > self.latched_unsafe_excess) self.latched_unsafe_excess = sum;
        const tot = self.latched_unsafe_excess;
        self.cached_stats = st;
        self.cached_pc_stats = self.prefix_cache.stats();
        self.cached_grace_stats = grace_soc.collectStats(&self.grace_suffix, self.grace_ple);
        self.cached_vmm_stats = vmm_st;
        self.cached_fern_dual_bank = fern_st;
        if (poll_orb) {
            self.cached_orbital_stats = orb_st;
        }
        self.cached_cost_planner_stats = self.cost_planner.snapshotStats();
        self.status_mu.unlock();
        self.pollCodecAndGrammarTelemetry();
        self.refreshHyperdriveTelemetryOnGpuThread();

        if (tot != 0.0 and self.cfg.mode == .neutr) {
            std.log.err("[ZIG-STRATA] NeuTR domain telemetry violation! sum={d} latched={d} active={d}", .{
                sum,
                tot,
                self.active_count,
            });
            for (ex, 0..) |v, ci| {
                if (v != 0.0 or std.math.isNan(v)) {
                    std.log.err("  ch[{d}] {s}: excess={d} tail={d}", .{
                        ci,
                        cabi.TELEMETRY_CHANNELS[ci],
                        v,
                        tl[ci],
                    });
                }
            }
            return error.NeutrDomainTelemetryViolation;
        }
        return tot;
    }

    fn refreshVmmTelemetry(self: *NeuTRServingEngine) void {
        var st: cabi.RuntimeStats = .{};
        self.lib.strata_get_stats(self.eng_handle, &st);
        var vmm_st: VmmKvStats = .{};
        if (self.lib.strata_get_vmm_stats) |vmm_fn| {
            vmm_st.enabled = (vmm_fn(self.eng_handle, &vmm_st.mapped_bytes, &vmm_st.cap_bytes, &vmm_st.free_cache_bytes, &vmm_st.peak_bytes) != 0);
        }
        if (vmm_st.enabled) {
            if (self.lib.strata_get_vmm_warm_cap) |wc_fn| {
                vmm_st.warm_cap_bytes = wc_fn(self.eng_handle);
            }
        }
        const fern_st = queryFernDualBankStatsOnHandle(self.lib, self.eng_handle, self.cfg.fern_dual_bank);
        var orb_st: cabi.StrataQwenOrbitalStats = .{};
        const poll_orb = self.orbital_c2c_armed and self.cfg.orbital_c2c_armed;
        if (poll_orb) {
            if (self.lib.strata_qwen_orbital_get_stats) |orb_st_fn| {
                _ = orb_st_fn(self.eng_handle, &orb_st);
            }
        }
        self.status_mu.lock();
        self.cached_stats = st;
        self.cached_vmm_stats = vmm_st;
        self.cached_fern_dual_bank = fern_st;
        if (poll_orb) {
            self.cached_orbital_stats = orb_st;
        }
        self.cached_pc_stats = self.prefix_cache.stats();
        self.cached_grace_stats = grace_soc.collectStats(&self.grace_suffix, self.grace_ple);
        self.cached_cost_planner_stats = self.cost_planner.snapshotStats();
        self.status_mu.unlock();
        self.pollCodecAndGrammarTelemetry();
        self.refreshHyperdriveTelemetryOnGpuThread();
    }

    pub fn releaseSlot(self: *NeuTRServingEngine, req: *GenRequest) void {
        if (req.slot_id >= 0) {
            const released_sid = req.slot_id;
            self.disarmAsyncGrammarForSlot(req);
            self.branch_mgr.detachSlot(released_sid);
            req.branch_attached = false;
            self.grace_suffix.resetSlot(released_sid);
            if (self.lib.strata_slot_set_cpu_suffix_hints) |hint_fn| {
                if (self.lib.strata_slot_set_cpu_suffix_hints_ex) |hint_ex_fn| {
                    _ = hint_ex_fn(self.eng_handle, released_sid, null, 0, 0, 0, 0, 16);
                } else {
                    _ = hint_fn(self.eng_handle, released_sid, null, 0);
                }
            }
            if (self.orbital_c2c_armed) {
                if (self.lib.strata_qwen_orbital_clear_slot) |orb_clr| {
                    _ = orb_clr(self.eng_handle, released_sid);
                }
            }
            req.orbital_published_slot = -1;
            if (@as(usize, @intCast(released_sid)) < MAX_SLOTS) {
                self.batch_slot_owned[@intCast(released_sid)] = false;
            }
            if (self.lib.strata_slot_release) |rel_fn| {
                rel_fn(self.eng_handle, released_sid);
            }
            self.free_slots.append(released_sid) catch {};
            req.slot_id = -1;
            self.refreshVmmTelemetry();
        }
    }

    fn allocNextFreeSlot(self: *NeuTRServingEngine) i32 {
        const sid = self.free_slots.orderedRemove(0);
        if (sid >= 0 and @as(usize, @intCast(sid)) < MAX_SLOTS) {
            self.batch_slot_owned[@intCast(sid)] = true;
        }
        return sid;
    }

    fn allocLowestFreeSlot(self: *NeuTRServingEngine) i32 {
        var best_idx: usize = 0;
        var best_sid: i32 = self.free_slots.items[0];
        for (self.free_slots.items, 0..) |sid, idx| {
            if (sid < best_sid) {
                best_sid = sid;
                best_idx = idx;
            }
        }
        const sid = self.free_slots.orderedRemove(best_idx);
        if (sid >= 0 and @as(usize, @intCast(sid)) < MAX_SLOTS) {
            self.batch_slot_owned[@intCast(sid)] = true;
        }
        return sid;
    }

    fn resolveRequestPhotonPlan(self: *const NeuTRServingEngine, req: *const GenRequest) PhotonExecPlan {
        return resolvePhotonPlan(
            self.photon_loaded,
            self.photon_mode,
            self.photon_adaptive_r_thresh,
            req.photon_req_mode,
        );
    }

    fn callSlotPrefillPhoton(
        self: *NeuTRServingEngine,
        slot_id: i32,
        toks: [*]const i32,
        n_toks: i32,
        start_pos: i32,
        plan: PhotonExecPlan,
        out_first_tok: ?*i32,
        out_logits: ?[*]f32,
    ) i32 {
        if (self.lib.strata_slot_prefill_photon_ex) |ph_ex| {
            return ph_ex(
                self.eng_handle,
                slot_id,
                toks,
                n_toks,
                start_pos,
                plan.adaptive_r_override,
                if (plan.force_c4) 1 else 0,
                out_first_tok,
                out_logits,
            );
        }
        if (self.lib.strata_slot_prefill_photon) |ph_fn| {
            return ph_fn(self.eng_handle, slot_id, toks, n_toks, start_pos, out_first_tok, out_logits);
        }
        return 0;
    }

    fn tickPhotonLazy(self: *NeuTRServingEngine, req: *GenRequest) void {
        if (!self.photon_loaded or !self.photon_decode_lazy or !req.photon_used or req.slot_id < 0) return;
        if (self.lib.strata_slot_photon_lazy_tick) |tick_fn| {
            _ = tick_fn(self.eng_handle, req.slot_id);
        }
    }

    fn releaseSingleSeq(self: *NeuTRServingEngine) void {
        self.grace_suffix.resetSlot(-1);
        if (self.lib.strata_slot_set_cpu_suffix_hints) |hint_fn| {
            if (self.lib.strata_slot_set_cpu_suffix_hints_ex) |hint_ex_fn| {
                _ = hint_ex_fn(self.eng_handle, -1, null, 0, 0, 0, 0, 16);
            } else {
                _ = hint_fn(self.eng_handle, -1, null, 0);
            }
        }
        if (self.orbital_c2c_armed and !self.isBatchSlotOwned(0)) {
            if (self.lib.strata_qwen_orbital_clear_slot) |orb_clr| {
                _ = orb_clr(self.eng_handle, 0);
            }
        }
        if (self.cached_vmm_stats.enabled) {
            self.lib.strata_reset(self.eng_handle);
            self.refreshVmmTelemetry();
        }
    }

    /// Tier 5B + Exact-Hit Zero-Layer Resume: Try RAM prefix cache first (allowing exact
    /// `klen == toks.len` hits when `req.prefill_only` OR `e.has_last_hidden` with Tier A/B
    /// resume); if NVMe disk cache holds a strictly longer verified checkpoint, restore it
    /// bit-exact via `strata_slot_import_prefix_state`.
    fn tryRestorePrefixFromRamOrDisk(
        self: *NeuTRServingEngine,
        req: *GenRequest,
        toks: []const i32,
        vis_spans: []const vision.ImageSpanHash,
    ) usize {
        req.exact_prefix_hit = false;
        req.exact_has_last_hidden = false;
        req.exact_cached_argmax = -1;
        if (req.session_id) |sid| {
            _ = self.park_registry.resumeSession(sid, toks);
        }
        const can_tier_b = (self.lib.strata_resume_lm_head != null);
        const can_tier_a = !needsHostGuardLogits(req);
        const allow_exact = req.prefill_only or can_tier_b or can_tier_a;
        const ram_hit = self.prefix_cache.findLongestPrefixVis(
            toks,
            req.yarn_tier,
            req.loop_passes,
            req.loop_cd_key,
            vis_spans,
            allow_exact,
            req.prefill_only,
            can_tier_b,
            can_tier_a,
        );
        const ram_len: usize = if (ram_hit) |h| h.prefix_len else 0;

        if (ram_len < toks.len) {
            if (self.disk_prefix_cache) |dpc| {
                if (self.lib.strata_slot_import_prefix_state) |imp_fn| {
                    if (dpc.findAndLoadLongestPrefixVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, vis_spans, false, ram_len)) |disk_hit_const| {
                        var disk_hit = disk_hit_const;
                        defer disk_hit.deinit(self.allocator);
                        const rc = imp_fn(self.eng_handle, -1, disk_hit.payload.ptr, @intCast(disk_hit.payload.len));
                        if (rc == @as(i32, @intCast(disk_hit.n_tokens))) {
                            req.prefix_cached_tokens = disk_hit.n_tokens;
                            req.prefix_seen_repeat = true;
                            std.log.info("[NVME-PREFIX-CACHE] Restored {d}/{d} prefix tokens in {d:.1} ms ({d:.1} MiB)", .{
                                disk_hit.n_tokens,
                                toks.len,
                                disk_hit.restore_ms,
                                @as(f64, @floatFromInt(disk_hit.payload.len)) / (1024.0 * 1024.0),
                            });
                            return disk_hit.n_tokens;
                        }
                        std.log.warn("[NVME-PREFIX-CACHE] strata_slot_import_prefix_state rejected checkpoint (rc={d}); falling back", .{rc});
                    }
                }
            }
        }

        if (ram_hit) |hit| {
            _ = self.lib.strata_prefix_restore(self.eng_handle, hit.snap_id);
            req.prefix_cached_tokens = hit.prefix_len;
            req.prefix_seen_repeat = true;
            req.matched_prefix_snap_id = hit.snap_id;
            req.exact_prefix_hit = hit.is_exact;
            req.exact_has_last_hidden = hit.has_last_hidden;
            req.exact_cached_argmax = hit.cached_argmax_tok;
            self.noteSessionSnap(req, hit.snap_id);
            return hit.prefix_len;
        }
        self.lib.strata_reset(self.eng_handle);
        req.prefix_cached_tokens = 0;
        req.prefix_seen_repeat = self.prefix_cache.noteAndCheckRepeat(toks);
        return 0;
    }

    /// Tier 5B: Non-blocking export + async Grace CPU background NVMe checkpoint save.
    fn maybeEnqueueDiskPrefixSave(self: *NeuTRServingEngine, req: *const GenRequest, slot_id: i32, pos: usize) void {
        if (req.ephemeral_prefix) return;
        const dpc = self.disk_prefix_cache orelse return;
        const bytes_fn = self.lib.strata_slot_prefix_state_bytes orelse return;
        const export_fn = self.lib.strata_slot_export_prefix_state orelse return;
        if (req.cancelled.load(.acquire) or pos < dpc.min_tokens or pos > req.prompt_tokens.len) return;
        const prefix_toks = req.prompt_tokens[0..pos];
        if (dpc.hasKeyVis(prefix_toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) return;

        const need_b = bytes_fn(self.eng_handle, slot_id, @intCast(pos));
        if (need_b <= 0) return;
        const need_u: usize = @intCast(need_b);
        if (!dpc.canEnqueueAsync(pos, need_u)) return;

        var buf = self.allocator.alignedAlloc(u8, nvme_pck.PAGE_ALIGN, need_u) catch return;
        const written = export_fn(self.eng_handle, slot_id, @intCast(pos), buf.ptr, need_b);
        if (written <= 0 or written > need_b) {
            self.allocator.free(buf);
            return;
        }
        const written_u: usize = @intCast(written);
        if (written_u < need_u) {
            if (self.allocator.realloc(buf, written_u)) |shrunk| {
                buf = shrunk;
            } else |_| {
                const shrunk_copy = self.allocator.alignedAlloc(u8, nvme_pck.PAGE_ALIGN, written_u) catch {
                    self.allocator.free(buf);
                    return;
                };
                @memcpy(shrunk_copy, buf[0..written_u]);
                self.allocator.free(buf);
                buf = shrunk_copy;
            }
        }
        if (!dpc.enqueueAsyncSaveOwnedVis(prefix_toks, buf, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) {
            self.allocator.free(buf);
        }
    }

    /// Tier 2B: Issue non-blocking Grace X925 `ple.bin` row prefetch for the next upcoming prefill chunk.
    fn prefetchPleNextChunk(self: *NeuTRServingEngine, toks: []const i32, cur_start: usize, cur_len: usize) void {
        if (!self.grace_ple.active) return;
        const next_start = cur_start + cur_len;
        if (next_start >= toks.len) return;
        const look_len = @min(toks.len - next_start, @max(@as(usize, 256), self.cfg.prefill_chunk));
        const prev_lo = if (next_start >= 8) next_start - 8 else 0;
        self.grace_ple.submitPrefillChunk(toks[prev_lo..next_start], toks[next_start .. next_start + look_len]);
    }

    /// Pure helper for Tier 2A + Galaxy G2.4: query per-slot 262K Grace suffix index first; on miss,
    /// fall back to the read-only shared external corpus index (`GraceCorpusIndex`) using the slot's
    /// recent token tail (100% lossless 0.0 KL, zero cross-tenant leakage).
    pub fn proposeGraceSlotOrCorpus(
        grace_suffix: *grace_soc.GraceSlotSuffixPool,
        corpus_idx: ?*const grace_corpus.GraceCorpusIndex,
        slot_id: i32,
        out_hints: *[grace_soc.SUFFIX_MAX_DRAFT_TOKENS]i32,
        out_tail_ctx: *[grace_corpus.CORPUS_MAX_MATCH_EXT]i32,
        out_tail_n: *usize,
        corpus_lookups: ?*std.atomic.Value(u64),
        corpus_hits: ?*std.atomic.Value(u64),
        corpus_tokens_proposed: ?*std.atomic.Value(u64),
    ) usize {
        out_tail_n.* = 0;
        const prop = grace_suffix.proposeForSlot(slot_id, out_hints);
        if (prop.len > 0) return prop.len;

        const cidx = corpus_idx orelse return 0;
        if (!cidx.isReady()) return 0;

        const tn = grace_suffix.copySlotTail(slot_id, out_tail_ctx);
        out_tail_n.* = tn;
        if (tn < grace_corpus.CORPUS_MIN_MATCH_FLOOR) return 0;

        if (corpus_lookups) |al| _ = al.fetchAdd(1, .monotonic);
        const cprop = cidx.proposeFromTail(out_tail_ctx[0..tn], out_hints);
        if (cprop.len > 0) {
            if (corpus_hits) |ah| _ = ah.fetchAdd(1, .monotonic);
            if (corpus_tokens_proposed) |at| _ = at.fetchAdd(cprop.len, .monotonic);
        }
        return cprop.len;
    }

    pub const WIDE_SUFFIX_MAX_HINTS: usize = 63;

    pub fn detectContiguousDigit0(tokenizer: *const tok_mod.Tokenizer) i32 {
        const d0_u = tokenizer.piece_to_id.get("0") orelse return -1;
        var digit_buf: [1]u8 = undefined;
        for (1..10) |d| {
            digit_buf[0] = @intCast('0' + d);
            const du = tokenizer.piece_to_id.get(&digit_buf) orelse return -1;
            if (du != d0_u + @as(u32, @intCast(d))) return -1;
        }
        return @intCast(d0_u);
    }

    /// Generalized full-history exact-suffix matcher supporting wide continuations up to `out_hints.len` (<=63).
    pub fn proposeFullHistorySuffixInto(
        prompt_tokens: []const i32,
        gen_ids: []const i32,
        expected_anchor: i32,
        min_match_len: usize,
        min_cont: usize,
        out_hints: []i32,
        out_match_end: ?*usize,
    ) grace_soc.SuffixProposal {
        const eff_min_ml: usize = @max(@as(usize, 4), min_match_len);
        const eff_min_cont: usize = @max(@as(usize, 1), min_cont);
        const cap_hints: usize = @min(out_hints.len, WIDE_SUFFIX_MAX_HINTS);
        if (cap_hints < eff_min_cont) return .{};
        const p_len = prompt_tokens.len;
        const g_len = gen_ids.len;
        const total = p_len + g_len;
        if (total < eff_min_ml + eff_min_cont) return .{};

        const tokAt = struct {
            inline fn get(pt: []const i32, gi: []const i32, idx: usize) i32 {
                return if (idx < pt.len) pt[idx] else gi[idx - pt.len];
            }
        }.get;

        const q_end: usize = total - 1;
        const q_last = tokAt(prompt_tokens, gen_ids, q_end);
        if (expected_anchor >= 0 and q_last != expected_anchor) return .{};
        const q_prev1 = tokAt(prompt_tokens, gen_ids, q_end - 1);
        const max_q: usize = @min(@as(usize, 16), total);
        const max_e: usize = q_end - eff_min_cont;
        const min_e: usize = eff_min_ml - 1;
        if (min_e > max_e) return .{};

        var best_ml: usize = 0;
        var best_nv: usize = 0;
        var best_e: usize = 0;

        const Range = struct { lo: usize, hi: usize };
        var ranges: [2]Range = undefined;
        var n_ranges: usize = 0;
        if (total <= 65536) {
            ranges[0] = .{ .lo = min_e, .hi = max_e };
            n_ranges = 1;
        } else {
            const head_hi = @min(@as(usize, 16384), max_e);
            if (min_e <= head_hi) {
                ranges[n_ranges] = .{ .lo = min_e, .hi = head_hi };
                n_ranges += 1;
            }
            const tail_lo = @max(head_hi + 1, total - 49152);
            if (tail_lo <= max_e) {
                ranges[n_ranges] = .{ .lo = tail_lo, .hi = max_e };
                n_ranges += 1;
            }
        }

        for (ranges[0..n_ranges]) |rg| {
            var e: usize = rg.lo;
            while (e <= rg.hi) : (e += 1) {
                if (tokAt(prompt_tokens, gen_ids, e) != q_last) continue;
                if (tokAt(prompt_tokens, gen_ids, e - 1) != q_prev1) continue;
                var ml: usize = 2;
                const ml_lim = @min(max_q, e + 1);
                while (ml < ml_lim and
                    tokAt(prompt_tokens, gen_ids, e - ml) == tokAt(prompt_tokens, gen_ids, q_end - ml))
                {
                    ml += 1;
                }
                if (ml >= eff_min_ml) {
                    const avail = q_end - e;
                    const nv = @min(cap_hints, avail);
                    if (nv >= eff_min_cont) {
                        if (ml > best_ml or
                            (ml == best_ml and nv > best_nv) or
                            (ml == best_ml and nv == best_nv and e > best_e))
                        {
                            best_ml = ml;
                            best_nv = nv;
                            best_e = e;
                        }
                    }
                }
            }
        }

        if (best_ml < eff_min_ml or best_nv < eff_min_cont) return .{};
        for (0..best_nv) |j| {
            out_hints[j] = tokAt(prompt_tokens, gen_ids, best_e + 1 + j);
        }
        if (out_match_end) |me| me.* = best_e;
        return .{
            .len = best_nv,
            .match_len = best_ml,
            .match_distance = q_end - best_e,
        };
    }

    pub fn proposeFullHistorySuffix(
        prompt_tokens: []const i32,
        gen_ids: []const i32,
        expected_anchor: i32,
        min_match_len: usize,
        min_cont: usize,
        out_hints: *[grace_soc.SUFFIX_MAX_DRAFT_TOKENS]i32,
    ) grace_soc.SuffixProposal {
        return proposeFullHistorySuffixInto(prompt_tokens, gen_ids, expected_anchor, min_match_len, min_cont, out_hints, null);
    }

    /// Exact suffix lookup of the recent `prompt_tokens + gen_ids` tail inside a shadow-transformed token stream.
    fn proposeAgainstShadowTokens(
        shadow_toks: []const i32,
        prompt_tokens: []const i32,
        gen_ids: []const i32,
        expected_anchor: i32,
        min_match_len: usize,
        min_cont: usize,
        out_hints: []i32,
    ) grace_soc.SuffixProposal {
        const eff_min_ml: usize = @max(@as(usize, 4), min_match_len);
        const eff_min_cont: usize = @max(@as(usize, 1), min_cont);
        const cap_hints: usize = @min(out_hints.len, WIDE_SUFFIX_MAX_HINTS);
        const total = prompt_tokens.len + gen_ids.len;
        if (shadow_toks.len < eff_min_ml + eff_min_cont or total < eff_min_ml or cap_hints < eff_min_cont) return .{};

        const tokAt = struct {
            inline fn get(pt: []const i32, gi: []const i32, idx: usize) i32 {
                return if (idx < pt.len) pt[idx] else gi[idx - pt.len];
            }
        }.get;

        const q_end: usize = total - 1;
        const q_last = tokAt(prompt_tokens, gen_ids, q_end);
        if (expected_anchor >= 0 and q_last != expected_anchor) return .{};
        const q_prev1 = tokAt(prompt_tokens, gen_ids, q_end - 1);
        const max_q: usize = @min(@as(usize, 16), total);
        const max_e: usize = shadow_toks.len - 1 - eff_min_cont;
        const min_e: usize = eff_min_ml - 1;
        if (min_e > max_e) return .{};

        var best_ml: usize = 0;
        var best_nv: usize = 0;
        var best_e: usize = 0;
        const scan_end: usize = @min(max_e, @as(usize, 65535));
        var e: usize = min_e;
        while (e <= scan_end) : (e += 1) {
            if (shadow_toks[e] != q_last) continue;
            if (shadow_toks[e - 1] != q_prev1) continue;
            var ml: usize = 2;
            const ml_lim = @min(max_q, e + 1);
            while (ml < ml_lim and shadow_toks[e - ml] == tokAt(prompt_tokens, gen_ids, q_end - ml)) {
                ml += 1;
            }
            if (ml >= eff_min_ml) {
                const avail = (shadow_toks.len - 1) - e;
                const nv = @min(cap_hints, avail);
                if (nv >= eff_min_cont) {
                    if (ml > best_ml or
                        (ml == best_ml and nv > best_nv) or
                        (ml == best_ml and nv == best_nv and e > best_e))
                    {
                        best_ml = ml;
                        best_nv = nv;
                        best_e = e;
                    }
                }
            }
        }
        if (best_ml < eff_min_ml or best_nv < eff_min_cont) return .{};
        @memcpy(out_hints[0..best_nv], shadow_toks[best_e + 1 .. best_e + 1 + best_nv]);
        return .{
            .len = best_nv,
            .match_len = best_ml,
            .match_distance = shadow_toks.len - best_e,
        };
    }

    /// Zero-allocation streaming detector for numbered-line tool outputs in prompts
    /// (5+ consecutive monotonic lines with matching delimiter ':', '|', '\t', or "->"
    /// and a non-numeric line body, mirroring `shadow_suffix.shadowStripLineNumbers`).
    const NumberedLineCueScanner = struct {
        const Phase = enum(u8) { lead_ws, digits, after_dash, after_delim_sp, body, reject_line };
        phase: Phase = .lead_ws,
        cur_num: i64 = 0,
        digit_cnt: u8 = 0,
        cur_delim: u8 = 0,
        body_non_num: bool = false,
        run_len: u32 = 0,
        prev_num: i64 = 0,
        prev_delim: u8 = 0,

        fn finishLine(self: *NumberedLineCueScanner) bool {
            const valid_line = (self.phase == .after_delim_sp or self.phase == .body) and
                self.cur_delim != 0 and self.body_non_num;
            if (valid_line) {
                if (self.run_len > 0 and self.cur_delim == self.prev_delim and self.cur_num == self.prev_num + 1) {
                    self.run_len += 1;
                } else {
                    self.run_len = 1;
                }
                self.prev_num = self.cur_num;
                self.prev_delim = self.cur_delim;
                if (self.run_len >= 5) return true;
            } else {
                self.run_len = 0;
                self.prev_delim = 0;
            }
            self.phase = .lead_ws;
            self.cur_num = 0;
            self.digit_cnt = 0;
            self.cur_delim = 0;
            self.body_non_num = false;
            return false;
        }

        fn feed(self: *NumberedLineCueScanner, bytes: []const u8) bool {
            for (bytes) |ch| {
                if (ch == '\n') {
                    if (self.finishLine()) return true;
                    continue;
                }
                switch (self.phase) {
                    .lead_ws => {
                        if (ch == ' ' or ch == '\t') continue;
                        if (ch >= '0' and ch <= '9') {
                            self.cur_num = @as(i64, ch - '0');
                            self.digit_cnt = 1;
                            self.phase = .digits;
                        } else {
                            self.phase = .reject_line;
                        }
                    },
                    .digits => {
                        if (ch >= '0' and ch <= '9') {
                            if (self.digit_cnt >= 9) {
                                self.phase = .reject_line;
                            } else {
                                self.cur_num = self.cur_num * 10 + @as(i64, ch - '0');
                                self.digit_cnt += 1;
                            }
                        } else if (ch == ':') {
                            self.cur_delim = 1;
                            self.phase = .after_delim_sp;
                        } else if (ch == '|') {
                            self.cur_delim = 2;
                            self.phase = .after_delim_sp;
                        } else if (ch == '\t') {
                            self.cur_delim = 3;
                            self.phase = .after_delim_sp;
                        } else if (ch == '-') {
                            self.phase = .after_dash;
                        } else {
                            self.phase = .reject_line;
                        }
                    },
                    .after_dash => {
                        if (ch == '>') {
                            self.cur_delim = 4;
                            self.phase = .after_delim_sp;
                        } else {
                            self.phase = .reject_line;
                        }
                    },
                    .after_delim_sp => {
                        self.phase = .body;
                        if (ch != ' ' and ch != '\r') {
                            if (!((ch >= '0' and ch <= '9') or ch == ':' or ch == '.')) {
                                self.body_non_num = true;
                            }
                        }
                    },
                    .body => {
                        if (!self.body_non_num and ch != '\r' and ch != ' ') {
                            if (!((ch >= '0' and ch <= '9') or ch == ':' or ch == '.')) {
                                self.body_non_num = true;
                            }
                        }
                    },
                    .reject_line => {},
                }
            }
            return false;
        }
    };

    pub fn promptHasNumberedLineCue(tokenizer: *const tok_mod.Tokenizer, prompt_tokens: []const i32) bool {
        if (prompt_tokens.len < 5) return false;
        const n_scan = @min(prompt_tokens.len, @as(usize, 32768));
        const slice = prompt_tokens[prompt_tokens.len - n_scan ..];
        var scanner = NumberedLineCueScanner{};
        for (slice) |tok| {
            if (tokenizer.tokenRawBytesSlice(tok, true)) |piece| {
                if (piece.len > 0 and scanner.feed(piece)) return true;
            } else if (tok >= 0 and @as(usize, @intCast(tok)) < tokenizer.id_to_piece.len) {
                const uid: usize = @intCast(tok);
                if (!tokenizer.id_is_special[uid]) {
                    const piece = tokenizer.id_to_piece[uid];
                    if (piece.len > 0 and scanner.feed(piece)) return true;
                }
            }
        }
        return scanner.finishLine();
    }

    fn ensureShadowPromptUtf8(self: *NeuTRServingEngine, req: *GenRequest) ?[]const u8 {
        if (req.shadow_prompt_decoded) return req.shadow_prompt_utf8;
        req.shadow_prompt_decoded = true;
        if (req.prompt_tokens.len == 0) return null;
        // Bound prompt decode window to 32768 tokens so shadow build stays fast on mega-prompts
        const n_dec = @min(req.prompt_tokens.len, @as(usize, 32768));
        const slice = req.prompt_tokens[req.prompt_tokens.len - n_dec ..];
        req.shadow_prompt_utf8 = self.tokenizer.decode(self.allocator, slice, true) catch null;
        return req.shadow_prompt_utf8;
    }

    fn isToolXmlSuffixContext(self: *const NeuTRServingEngine, req: *const GenRequest) bool {
        if (req.in_tool_call) return true;
        const p_len = req.prompt_tokens.len;
        const g_len = req.gen_ids.items.len;
        const total = p_len + g_len;
        if (total == 0) return false;
        const tco = self.tool_ids.tool_call_open orelse tool_gram.DEFAULT_TOK_TOOL_CALL_OPEN;
        const tcc = self.tool_ids.tool_call_close orelse tool_gram.DEFAULT_TOK_TOOL_CALL_CLOSE;
        const win = @min(@as(usize, 8), total);
        const start = total - win;
        var raw_buf: [256]u8 = undefined;
        var raw_len: usize = 0;
        var idx: usize = start;
        while (idx < total) : (idx += 1) {
            const tok = if (idx < p_len) req.prompt_tokens[idx] else req.gen_ids.items[idx - p_len];
            if (tok == tco or tok == tcc or
                tok == tool_gram.DEFAULT_TOK_TOOL_CALL_OPEN or
                tok == tool_gram.DEFAULT_TOK_TOOL_CALL_CLOSE)
            {
                return true;
            }
            if (self.tokenizer.tokenRawBytesSlice(tok, false)) |piece| {
                const take = @min(piece.len, raw_buf.len - raw_len);
                if (take > 0) {
                    @memcpy(raw_buf[raw_len .. raw_len + take], piece[0..take]);
                    raw_len += take;
                }
            } else if (tok >= 0 and @as(usize, @intCast(tok)) < self.tokenizer.id_to_piece.len) {
                const piece = self.tokenizer.id_to_piece[@intCast(tok)];
                const take = @min(piece.len, raw_buf.len - raw_len);
                if (take > 0) {
                    @memcpy(raw_buf[raw_len .. raw_len + take], piece[0..take]);
                    raw_len += take;
                }
            }
        }
        const tail_txt = raw_buf[0..raw_len];
        return (std.mem.indexOf(u8, tail_txt, "<function=") != null or
            std.mem.indexOf(u8, tail_txt, "<parameter=") != null or
            std.mem.indexOf(u8, tail_txt, "</parameter>") != null or
            std.mem.indexOf(u8, tail_txt, "</function>") != null or
            std.mem.indexOf(u8, tail_txt, "<tool_call>") != null or
            std.mem.indexOf(u8, tail_txt, "</tool_call>") != null);
    }

    /// Tier 2A+2B + Galaxy G2.4 + Shadow Suffix + Polynomial Numeric Drafter + WideVerifyPolicy:
    /// Lossless (0.000000 KL) suffix proposal for BOTH greedy (T=0) and sampled (T>0, exact
    /// Exponential-Race verify on CUDA). Lazily activates JSON/Diff/Line-Strip shadow views
    /// ONLY when `shadow_mod.detectShadowCues` fires (100% dormant on plain prose!), runs
    /// polynomial numeric progression drafting over contiguous single-digit tokens, selects
    /// adaptive verify width (16/32/64) via `WideVerifyPolicy`, and publishes up to 63 tokens
    /// via `strata_slot_set_cpu_suffix_hints_ex` (falling back to 15-token legacy API if null).
    fn publishGraceSuffixHints(self: *NeuTRServingEngine, slot_id: i32, opt_req: ?*GenRequest) void {
        if (!self.grace_suffix.enabled and opt_req == null) return;
        var best_hints: [WIDE_SUFFIX_MAX_HINTS]i32 = undefined;
        var best_len: usize = 0;
        var best_ml: usize = 0;
        var best_from_cursor: bool = false;
        var best_source_kind: i32 = 0; // 0=none, 1=raw_sam, 2=json_shadow, 3=diff_shadow, 4=line_strip_shadow, 5=numeric_prog

        var grace_hints: [grace_soc.SUFFIX_MAX_DRAFT_TOKENS]i32 = undefined;
        var tail_ctx: [grace_corpus.CORPUS_MAX_MATCH_EXT]i32 = undefined;
        var tail_n: usize = 0;
        if (self.grace_suffix.enabled) {
            const gl = proposeGraceSlotOrCorpus(
                &self.grace_suffix,
                if (self.grace_corpus_idx) |p| p else null,
                slot_id,
                &grace_hints,
                &tail_ctx,
                &tail_n,
                &self.grace_corpus_lookups,
                &self.grace_corpus_hits,
                &self.grace_corpus_tokens_proposed,
            );
            if (gl > 0) {
                @memcpy(best_hints[0..gl], grace_hints[0..gl]);
                best_len = gl;
                best_ml = 6;
                best_source_kind = 1;
            }
        }

        if (opt_req) |req| {
            const p_len = req.prompt_tokens.len;
            const g_len = req.gen_ids.items.len;
            const total = p_len + g_len;

            // 1. O(1) Raw Cursor Continuation + Wide Raw Full-History Suffix Scan (up to 63 tokens, T=0 and T>0!)
            var cursor_hit = false;
            if (req.shadow_cursor_active and g_len > req.shadow_cursor_gen_len and total >= 6) {
                const delta_g = g_len - req.shadow_cursor_gen_len;
                const new_end = req.shadow_cursor_end + delta_g;
                if (new_end + 1 < total) {
                    var ok_cur = true;
                    for (0..delta_g) |k| {
                        const hist_idx = req.shadow_cursor_end + 1 + k;
                        const hist_tok = if (hist_idx < p_len) req.prompt_tokens[hist_idx] else req.gen_ids.items[hist_idx - p_len];
                        if (hist_tok != req.gen_ids.items[req.shadow_cursor_gen_len + k]) {
                            ok_cur = false;
                            break;
                        }
                    }
                    if (ok_cur) {
                        req.shadow_cursor_end = new_end;
                        req.shadow_cursor_gen_len = g_len;
                        const avail = (total - 1) - new_end;
                        const nv = @min(WIDE_SUFFIX_MAX_HINTS, avail);
                        if (nv >= 4 and nv >= best_len) {
                            for (0..nv) |j| {
                                const ci = new_end + 1 + j;
                                best_hints[j] = if (ci < p_len) req.prompt_tokens[ci] else req.gen_ids.items[ci - p_len];
                            }
                            best_len = nv;
                            best_ml = @max(best_ml, @min(@as(usize, 16), delta_g + 5));
                            best_from_cursor = true;
                            best_source_kind = 1;
                            cursor_hit = true;
                        }
                    } else {
                        req.shadow_cursor_active = false;
                    }
                } else {
                    req.shadow_cursor_active = false;
                }
            }

            if (!cursor_hit and best_len < WIDE_SUFFIX_MAX_HINTS) {
                var fb_hints: [WIDE_SUFFIX_MAX_HINTS]i32 = undefined;
                var fb_match_end: usize = 0;
                const min_ml: usize = if (self.isToolXmlSuffixContext(req)) 4 else 5;
                const fb = proposeFullHistorySuffixInto(
                    req.prompt_tokens,
                    req.gen_ids.items,
                    req.cur_tok,
                    min_ml,
                    4,
                    &fb_hints,
                    &fb_match_end,
                );
                if (fb.len >= 4 and (fb.len > best_len or (fb.len == best_len and fb.match_len > best_ml))) {
                    @memcpy(best_hints[0..fb.len], fb_hints[0..fb.len]);
                    best_len = fb.len;
                    best_ml = fb.match_len;
                    best_from_cursor = false;
                    best_source_kind = 1;
                    req.shadow_cursor_end = fb_match_end;
                    req.shadow_cursor_gen_len = g_len;
                    req.shadow_cursor_active = true;
                }
            }

            // 2. Lazy Shadow Suffix Views — 100% dormant on plain prose (only built if cues fire)
            const dt = req.decoded_text.items;
            const reply_tail = if (dt.len > 256) dt[dt.len - 256 ..] else dt;
            req.shadow_cues |= shadow_mod.detectShadowCues(reply_tail);
            if (!req.shadow_line_strip_checked) {
                req.shadow_line_strip_checked = true;
                if (promptHasNumberedLineCue(self.tokenizer, req.prompt_tokens)) {
                    req.shadow_cues |= shadow_mod.ShadowCueFlags.LINE_STRIP;
                }
            }
            if (req.shadow_cues != shadow_mod.ShadowCueFlags.NONE and best_len < WIDE_SUFFIX_MAX_HINTS) {
                if (self.ensureShadowPromptUtf8(req)) |prompt_utf8| {
                    var sh_hints: [WIDE_SUFFIX_MAX_HINTS]i32 = undefined;
                    if ((req.shadow_cues & shadow_mod.ShadowCueFlags.JSON) != 0) {
                        if (!req.shadow_json_built) {
                            req.shadow_json_built = true;
                            if (shadow_mod.shadowJsonEscape(self.allocator, prompt_utf8)) |esc| {
                                defer self.allocator.free(esc);
                                req.shadow_json_toks = self.tokenizer.encode(self.allocator, esc) catch null;
                            } else |_| {}
                        }
                        if (req.shadow_json_toks) |stoks| {
                            const sp = proposeAgainstShadowTokens(stoks, req.prompt_tokens, req.gen_ids.items, req.cur_tok, 4, 4, &sh_hints);
                            if (sp.len >= 4 and (sp.len > best_len or (sp.len == best_len and sp.match_len > best_ml))) {
                                @memcpy(best_hints[0..sp.len], sh_hints[0..sp.len]);
                                best_len = sp.len;
                                best_ml = sp.match_len;
                                best_from_cursor = false;
                                best_source_kind = 2;
                            }
                        }
                    }
                    if ((req.shadow_cues & shadow_mod.ShadowCueFlags.DIFF) != 0) {
                        if (!req.shadow_diff_built) {
                            req.shadow_diff_built = true;
                            if (shadow_mod.shadowUnifiedDiff(self.allocator, prompt_utf8, '+')) |dp| {
                                defer self.allocator.free(dp);
                                req.shadow_diff_plus_toks = self.tokenizer.encode(self.allocator, dp) catch null;
                            } else |_| {}
                            if (shadow_mod.shadowUnifiedDiff(self.allocator, prompt_utf8, '-')) |dm| {
                                defer self.allocator.free(dm);
                                req.shadow_diff_minus_toks = self.tokenizer.encode(self.allocator, dm) catch null;
                            } else |_| {}
                        }
                        inline for (.{ req.shadow_diff_plus_toks, req.shadow_diff_minus_toks }) |opt_dtoks| {
                            if (opt_dtoks) |stoks| {
                                const sp = proposeAgainstShadowTokens(stoks, req.prompt_tokens, req.gen_ids.items, req.cur_tok, 4, 4, &sh_hints);
                                if (sp.len >= 4 and (sp.len > best_len or (sp.len == best_len and sp.match_len > best_ml))) {
                                    @memcpy(best_hints[0..sp.len], sh_hints[0..sp.len]);
                                    best_len = sp.len;
                                    best_ml = sp.match_len;
                                    best_from_cursor = false;
                                    best_source_kind = 3;
                                }
                            }
                        }
                    }
                    if ((req.shadow_cues & shadow_mod.ShadowCueFlags.LINE_STRIP) != 0) {
                        if (!req.shadow_strip_built) {
                            req.shadow_strip_built = true;
                            if (shadow_mod.shadowStripLineNumbers(self.allocator, prompt_utf8)) |opt_stripped| {
                                if (opt_stripped) |stripped| {
                                    defer self.allocator.free(stripped);
                                    req.shadow_strip_toks = self.tokenizer.encode(self.allocator, stripped) catch null;
                                }
                            } else |_| {}
                        }
                        if (req.shadow_strip_toks) |stoks| {
                            const sp = proposeAgainstShadowTokens(stoks, req.prompt_tokens, req.gen_ids.items, req.cur_tok, 4, 4, &sh_hints);
                            if (sp.len >= 4 and (sp.len > best_len or (sp.len == best_len and sp.match_len > best_ml))) {
                                @memcpy(best_hints[0..sp.len], sh_hints[0..sp.len]);
                                best_len = sp.len;
                                best_ml = sp.match_len;
                                best_from_cursor = false;
                                best_source_kind = 4;
                            }
                        }
                    }
                }
            }

            // 3. Polynomial Numeric Progression Drafter over contiguous single-digit tokens ('0'..'9')
            if (self.digit0_tok_id >= 0 and total >= 9 and best_len < WIDE_SUFFIX_MAX_HINTS) {
                var hist_buf: [512]i32 = undefined;
                const hn = @min(total, hist_buf.len);
                const h_start = total - hn;
                for (0..hn) |k| {
                    const idx = h_start + k;
                    hist_buf[k] = if (idx < p_len) req.prompt_tokens[idx] else req.gen_ids.items[idx - p_len];
                }
                var num_hints: [WIDE_SUFFIX_MAX_HINTS]i32 = undefined;
                const num_len = shadow_mod.numericProgressionDraft(hist_buf[0..hn], self.digit0_tok_id, &num_hints);
                if (num_len >= 4 and num_len > best_len) {
                    @memcpy(best_hints[0..num_len], num_hints[0..num_len]);
                    best_len = num_len;
                    best_ml = @max(best_ml, @as(usize, 6));
                    best_from_cursor = true;
                    best_source_kind = 5;
                }
            }
        }

        const policy = shadow_mod.WideVerifyPolicy{};
        const rec_tier: i32 = if (best_len > 0)
            @intFromEnum(policy.selectTier(@intCast(best_len), @intCast(best_ml), best_from_cursor))
        else
            @intFromEnum(shadow_mod.WideVerifyTier.wide_16);

        if (self.lib.strata_slot_set_cpu_suffix_hints) |hint_fn| {
            if (self.lib.strata_slot_set_cpu_suffix_hints_ex) |hint_ex_fn| {
                _ = hint_ex_fn(
                    self.eng_handle,
                    slot_id,
                    if (best_len > 0) @as([*]const i32, &best_hints) else null,
                    @intCast(best_len),
                    @intCast(best_ml),
                    if (best_from_cursor) 1 else 0,
                    best_source_kind,
                    rec_tier,
                );
            } else {
                const leg_len = @min(best_len, grace_soc.SUFFIX_MAX_DRAFT_TOKENS);
                _ = hint_fn(
                    self.eng_handle,
                    slot_id,
                    if (leg_len > 0) @as([*]const i32, &best_hints) else null,
                    @intCast(leg_len),
                );
            }
        }
        if (best_len > 0 and self.grace_ple.active) {
            if (tail_n == 0 and self.grace_suffix.enabled) {
                tail_n = self.grace_suffix.copySlotTail(slot_id, &tail_ctx);
            }
            if (tail_n > 0) {
                const ple_len = @min(best_len, grace_soc.SUFFIX_MAX_DRAFT_TOKENS);
                self.grace_ple.submitDecodeCandidates(tail_ctx[0..tail_n], best_hints[0..ple_len], true);
            }
        }
    }

    pub const ThinkGuardOut = struct {
        flags: i32 = 0,
        bias: f32 = 0.0,
    };

    /// Pure-function V14 adaptive draft depth selector: maximizes expected accepted tokens
    /// per unit wall time E[tok(K)] / (1 + c*K) with batch cap D_max(B) = {1:8, 2..3:7, >=4:6}.
    pub fn chooseAdaptiveDraftKFromAlpha(batch_size: usize, alpha_bar: f32, max_k: i32, adaptive: bool) i32 {
        const cap_b: i32 = if (batch_size <= 1) 8 else if (batch_size <= 3) 7 else 6;
        const d_max: i32 = @max(@as(i32, 1), @min(max_k, cap_b));
        if (!adaptive or d_max <= 1) return d_max;
        const a: f32 = @max(0.05, @min(0.995, alpha_bar));
        // Wave V14.6: Calibrated to GB10 verify+draft cost (including B>=2 M>16 2-MMA-tile step & expert union growth!)
        const b_f: f32 = @floatFromInt(@max(@as(usize, 1), batch_size));
        var best_k: i32 = 1;
        var best_score: f32 = -1.0;
        var a_pow: f32 = a;
        var k: i32 = 1;
        while (k <= d_max) : (k += 1) {
            a_pow *= a; // a^(k+1)
            const exp_toks: f32 = if (a >= 0.999) @as(f32, @floatFromInt(k + 1)) else (1.0 - a_pow) / (1.0 - a);
            const kf: f32 = @floatFromInt(k);
            const cost: f32 = if (batch_size <= 1)
                1.0 + 0.032 * (kf - 1.0)
            else blk: {
                const m_ver: f32 = b_f * (kf + 1.0);
                const mma2_pen: f32 = if (m_ver > 16.0) 0.14 else 0.0;
                const exp_grow: f32 = @min(0.42, 0.022 * (m_ver - b_f));
                break :blk 1.0 + exp_grow + mma2_pen + 0.032 * kf;
            };
            const score: f32 = exp_toks / cost;
            if (score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Parallel block-diffusion DFlash2 cost-calibrated upper-bound K selector (B=1..32, T=1..3):
    /// Unlike sequential MTP, DFlash2 drafts all K tokens in 1 parallel block pass (~0.008*K slope);
    /// StairCut (`p_min`) then prunes per-slot low-confidence tails inside `k_df2_selector_walk_batch_bf16`.
    pub fn chooseAdaptiveDraftKForDFlash2(batch_size: usize, alpha_bar: f32, loop_passes: u8, max_k: i32, adaptive: bool) i32 {
        const cap_b: i32 = if (batch_size <= 1)
            15
        else if (batch_size <= 3)
            7
        else if (batch_size <= 6)
            6
        else if (batch_size <= 10)
            5
        else if (batch_size <= 12)
            4
        else
            3;
        const max_cap: i32 = if (batch_size <= 1) 15 else 7;
        const d_max: i32 = @max(@as(i32, 1), @min(@min(max_k, max_cap), cap_b));
        if (!adaptive or d_max <= 1) return d_max;
        const a: f32 = @max(0.05, @min(0.995, alpha_bar));
        const b_f: f32 = @floatFromInt(@max(@as(usize, 1), batch_size));
        const t_mult: f32 = @floatFromInt(@max(@as(u8, 1), loop_passes));
        var best_k: i32 = 1;
        var best_score: f32 = -1.0;
        var a_pow: f32 = a;
        var k: i32 = 1;
        while (k <= d_max) : (k += 1) {
            a_pow *= a;
            const exp_toks: f32 = if (a >= 0.999) @as(f32, @floatFromInt(k + 1)) else (1.0 - a_pow) / (1.0 - a);
            const kf: f32 = @floatFromInt(k);
            const cost: f32 = if (batch_size <= 1)
                // Phase 1-4 calibrated GB10 verify slope (NT=6 single-pass + fused greedy lm_head + overlapped DFlash2 preproj: ~+4.5%/draft tok)
                1.0 + 0.045 * (kf - 1.0) * (0.80 + 0.20 * t_mult)
            else blk: {
                const m_ver: f32 = b_f * (kf + 1.0);
                // Phase 1 NT=6 keeps single-pass weight reads up to M<=48 (gy=1); 2-pass cliff is now M>48!
                const mma_pen: f32 = (if (m_ver > 16.0) @as(f32, 0.08) else @as(f32, 0.0)) +
                    (if (m_ver > 48.0) @as(f32, 0.14) else @as(f32, 0.0));
                const exp_grow: f32 = @min(0.45, 0.018 * (m_ver - b_f)) * (0.65 + 0.35 * t_mult);
                break :blk 1.0 + exp_grow + mma_pen + 0.008 * kf;
            };
            const score: f32 = exp_toks / cost;
            if (score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Wave 12 (#3): Deterministic batch-size-adaptive draft depth K_eff(B), clamped by `max_k`
    /// and C++ `BatchSpecDevLoop` hardware limits `B*(K+1) <= 128` (`DF2_MAX_BATCH_M`) and
    /// `B*K <= 112` (`DF2_MAX_DRAFT_M`).
    /// Because K is a pure function of `B`, each active batch size hits a single cleanly-keyed
    /// `(B, K)` `BatchSpecDevLoop` CUDA graph with ZERO graph thrashing:
    ///   - `B <= 6`     : `K = min(7, max_k)`  (`6*8 = 48 <= 128`, `6*7 = 42 <= 112`)
    ///   - `B in 7..12` : `K = min(5, max_k)`  (`12*6 = 72 <= 128`, `12*5 = 60 <= 112`)
    ///   - `B in 13..32`: `K = min(3, max_k)`  (`32*4 = 128 <= 128`, `32*3 = 96 <= 112`)
    pub fn computeAdaptiveBatchDraftK(batch_size: usize, max_k: i32) i32 {
        if (max_k <= 0) return 0;
        const b = @max(@as(usize, 1), batch_size);
        const tier_k: i32 = if (b <= 6)
            7
        else if (b <= 12)
            5
        else
            3;
        const hw_m_cap: i32 = if (DF2_MAX_BATCH_M >= b)
            @intCast((DF2_MAX_BATCH_M / b) -| 1)
        else
            0;
        const hw_d_cap: i32 = @intCast(DF2_MAX_DRAFT_M / b);
        const hw_cap: i32 = @min(hw_m_cap, hw_d_cap);
        if (hw_cap <= 0) return 0;
        return @min(@min(tier_k, max_k), hw_cap);
    }

    /// Compute startup/post-hotswap CUDA graph warmup K matching configured draft depths.
    pub fn effectiveWarmupK(cfg: EngineConfig) i32 {
        var wk = @max(cfg.draft_k, cfg.batch_draft_k);
        if (cfg.adaptive_batch_draft_k) {
            wk = @max(wk, computeAdaptiveBatchDraftK(2, cfg.draft_k));
        }
        return wk;
    }

    /// Wave 2D: Marginal-Gain Water-Filling Ragged K_b allocator for heterogeneous B>=2 batches.
    /// Maximizes sum_b E[tok_b(K_b)] / cost(sum_b(K_b + 1), max_b K_b) under DFlash2 & single-pass
    /// MMA M<=48 budgets. Only activates on genuinely heterogeneous batches so homogeneous greedy
    /// batches keep uniform K (and 4-round GPU-looped BatchSpecDevLoop).
    pub fn chooseWaterFillRaggedK(
        alphas: []const f32,
        fixed_caps: []const i32,
        rem_budgets: []const usize,
        uniform_k: i32,
        max_k_cfg: i32,
        loop_passes: u8,
        has_dflash2: bool,
        any_sampled: bool,
        out_slot_k: []i32,
    ) ?i32 {
        const B = alphas.len;
        if (B < 2 or B > MAX_SLOTS or out_slot_k.len < B) return null;
        const b_i32: i32 = @intCast(B);
        const df2_cap: i32 = if (has_dflash2)
            @min(@as(i32, 7), @min(@divTrunc(@as(i32, 56), b_i32), @divTrunc(@as(i32, 64), b_i32) - 1))
        else
            @min(max_k_cfg, @as(i32, 8));
        const d_max: i32 = @max(@as(i32, 1), @min(max_k_cfg, df2_cap));
        if (d_max <= 1) return null;

        var min_a: f32 = 1.0;
        var max_a: f32 = 0.0;
        var n_free: usize = 0;
        for (0..B) |i| {
            if (fixed_caps[i] == 0) {
                const a = @max(@as(f32, 0.05), @min(@as(f32, 0.995), alphas[i]));
                if (a < min_a) min_a = a;
                if (a > max_a) max_a = a;
                n_free += 1;
            }
        }
        if (n_free < 2) return null;
        if (!any_sampled) return null;
        if ((max_a - min_a) < 0.15) return null;

        const b_f: f32 = @floatFromInt(B);
        const t_mult: f32 = @floatFromInt(@max(@as(u8, 1), loop_passes));
        const evalCost = struct {
            fn f(m_ver_i: i32, max_kb_i: i32, bf: f32, tm: f32) f32 {
                const m_ver: f32 = @floatFromInt(m_ver_i);
                const max_kf: f32 = @floatFromInt(max_kb_i);
                const mma_pen: f32 = (if (m_ver > 16.0) @as(f32, 0.08) else @as(f32, 0.0)) +
                    (if (m_ver > 48.0) @as(f32, 0.14) else @as(f32, 0.0));
                const exp_grow: f32 = @min(@as(f32, 0.45), 0.018 * @max(@as(f32, 0.0), m_ver - bf)) * (0.65 + 0.35 * tm);
                return 1.0 + exp_grow + mma_pen + 0.008 * max_kf;
            }
        }.f;

        // Baseline uniform score at uniform_k
        var uni_m: i32 = 0;
        var uni_exp: f32 = 0.0;
        var uni_max_k: i32 = 1;
        var slot_cap: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
        var cur_k: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
        var next_gain: [MAX_SLOTS]f32 = [_]f32{0.0} ** MAX_SLOTS;
        var cur_m: i32 = 0;
        var cur_exp: f32 = 0.0;
        var cur_max_k: i32 = 0;

        for (0..B) |i| {
            const a = @max(@as(f32, 0.05), @min(@as(f32, 0.995), alphas[i]));
            const rem_cap: i32 = @intCast(@min(rem_budgets[i], @as(usize, @intCast(d_max))));
            const uk: i32 = if (fixed_caps[i] < 0)
                0
            else if (fixed_caps[i] > 0)
                @min(fixed_caps[i], @min(uniform_k, d_max))
            else
                @min(uniform_k, d_max);
            uni_m += uk + 1;
            if (uk > uni_max_k) uni_max_k = uk;
            var ap: f32 = 1.0;
            var j: i32 = 0;
            while (j <= uk) : (j += 1) {
                uni_exp += ap;
                ap *= a;
            }

            if (fixed_caps[i] < 0) {
                slot_cap[i] = 0;
                cur_k[i] = 0;
                cur_m += 1;
                cur_exp += 1.0;
            } else if (fixed_caps[i] > 0) {
                const fk = @min(fixed_caps[i], @max(@as(i32, 1), rem_cap));
                slot_cap[i] = fk;
                cur_k[i] = fk;
                cur_m += fk + 1;
                if (fk > cur_max_k) cur_max_k = fk;
                var ap2: f32 = 1.0;
                var j2: i32 = 0;
                while (j2 <= fk) : (j2 += 1) {
                    cur_exp += ap2;
                    ap2 *= a;
                }
            } else {
                const cap_i = @max(@as(i32, 1), rem_cap);
                slot_cap[i] = cap_i;
                cur_k[i] = 1;
                cur_m += 2;
                if (1 > cur_max_k) cur_max_k = 1;
                cur_exp += 1.0 + a;
                next_gain[i] = a * a; // marginal gain for moving K=1 -> K=2
            }
        }
        const uniform_score: f32 = uni_exp / evalCost(uni_m, uni_max_k, b_f, t_mult);

        var best_score: f32 = cur_exp / evalCost(cur_m, @max(@as(i32, 1), cur_max_k), b_f, t_mult);
        var best_k: [MAX_SLOTS]i32 = cur_k;
        var best_max_k: i32 = @max(@as(i32, 1), cur_max_k);

        // Greedy marginal-gain water-filling up to M=64 (cost function naturally penalizes crossing M=48)
        while (cur_m < 64) {
            var pick: ?usize = null;
            var best_g: f32 = -1.0;
            for (0..B) |i| {
                if (fixed_caps[i] == 0 and cur_k[i] < slot_cap[i]) {
                    if (next_gain[i] > best_g) {
                        best_g = next_gain[i];
                        pick = i;
                    }
                }
            }
            const bi = pick orelse break;
            const a = @max(@as(f32, 0.05), @min(@as(f32, 0.995), alphas[bi]));
            cur_k[bi] += 1;
            cur_m += 1;
            cur_exp += next_gain[bi];
            next_gain[bi] *= a;
            if (cur_k[bi] > cur_max_k) cur_max_k = cur_k[bi];
            const sc: f32 = cur_exp / evalCost(cur_m, cur_max_k, b_f, t_mult);
            if (sc > best_score) {
                best_score = sc;
                best_k = cur_k;
                best_max_k = cur_max_k;
            }
        }

        // Verify genuinely ragged across free slots AND exceeds engagement hysteresis threshold
        var min_fk: i32 = d_max;
        var max_fk: i32 = 0;
        for (0..B) |i| {
            if (fixed_caps[i] == 0) {
                if (best_k[i] < min_fk) min_fk = best_k[i];
                if (best_k[i] > max_fk) max_fk = best_k[i];
            }
        }
        const req_mult: f32 = if (any_sampled) 1.015 else 1.06;
        if (min_fk >= max_fk or best_score <= uniform_score * req_mult) return null;

        for (0..B) |i| out_slot_k[i] = best_k[i];
        return best_max_k;
    }

    pub const DEVLOOP_MAX_BURST_TOKS: i32 = 256;
    pub const DEVLOOP_DEFAULT_MAX_RDS: i32 = 8;
    pub const DEVLOOP_STOP_MAX_RDS: i32 = 8;

    /// Computes effective `max_rounds` for a B=1 `SpecDevLoop` burst:
    /// - When `solo_no_ramp` is true (`max_slots == 1`, where no concurrent request can preempt),
    ///   skips the `2 -> 8` ramp and launches at full `eff_target` immediately on burst 0 so
    ///   short tool calls (60-150 tokens) avoid needless host-sync devloop exits.
    /// - Otherwise ramps `0 -> 2`, `1 -> 8`, `>=2 -> eff_target` (default 8, honoring explicit env
    ///   overrides) for snappy multi-slot admission.
    /// - When `has_stops` is true, caps burst length to `DEVLOOP_STOP_MAX_RDS` (8) so requests with
    ///   client `stop` sequences stay inside `SpecDevLoop` with minimal worst-case overshoot.
    /// - Strictly clamped by `DEVLOOP_MAX_BURST_TOKS / (dk_dl + 1)` so `max_rds * (dk_dl + 1) <= 256`
    ///   never overflows `h_gen_ids`.
    /// - Always returns 1 during lazy Photon decode warmup.
    pub fn computeDevloopMaxRoundsEx(
        target_max_rds: i32,
        dk_dl: i32,
        devloop_bursts: u32,
        photon_lazy_warmup: bool,
        solo_no_ramp: bool,
        has_stops: bool,
    ) i32 {
        if (photon_lazy_warmup) return 1;
        const clamped_dk: i32 = @max(@as(i32, 1), dk_dl);
        const burst_cap: i32 = @max(@as(i32, 1), @divFloor(DEVLOOP_MAX_BURST_TOKS, clamped_dk + 1));
        const eff_target: i32 = if (has_stops) @min(target_max_rds, DEVLOOP_STOP_MAX_RDS) else target_max_rds;
        const ramp_cap: i32 = if (solo_no_ramp)
            eff_target
        else switch (devloop_bursts) {
            0 => 2,
            1 => 8,
            else => eff_target,
        };
        return @max(@as(i32, 1), @min(burst_cap, @min(eff_target, ramp_cap)));
    }

    /// Backwards-compatible wrapper for multi-slot non-stop ramp (`solo_no_ramp = false`, `has_stops = false`).
    pub fn computeDevloopMaxRounds(
        target_max_rds: i32,
        dk_dl: i32,
        devloop_bursts: u32,
        photon_lazy_warmup: bool,
    ) i32 {
        return computeDevloopMaxRoundsEx(target_max_rds, dk_dl, devloop_bursts, photon_lazy_warmup, false, false);
    }

    /// Clamps multi-round `SpecDevLoop` bursts to `1` whenever ThinkGuard has an active
    /// `think_close_bias > 0` or repetition loop count `>= 4`, so `think_close_bias` never
    /// stays frozen across an entire multi-round burst past a column-0 boundary.
    pub fn clampDevloopMaxRoundsForThinkGuard(
        max_rds: i32,
        think_close_bias: f32,
        rep_loop_count: u32,
    ) i32 {
        if (think_close_bias > 0.0 or rep_loop_count >= 4) return 1;
        return @max(@as(i32, 1), max_rds);
    }

    /// True when per-slot draft depth should be capped to `slot_max_k = 1` for safety:
    /// active repetition loop, converged thinking, >= 75% of a >= 2048 budget inside `<think>`,
    /// or within `dk + 1` tokens of a >= 2048 budget cap.
    pub fn shouldCapSlotMaxKForLoopGuard(
        think_guard_enabled: bool,
        in_thinking: bool,
        think_converged: bool,
        rep_loop_count: u32,
        think_tokens: usize,
        n_gen: usize,
        gen_len: usize,
        dk: i32,
        ignore_eos: bool,
        content_rep_loop_count: u32,
    ) bool {
        if (!think_guard_enabled) return false;
        if (in_thinking) {
            if (think_converged) return true;
            if (rep_loop_count >= 4 and think_tokens >= 64) return true;
            if (n_gen >= 2048 and gen_len * 100 >= n_gen * 75) return true;
            const rem: usize = if (n_gen > gen_len) n_gen - gen_len else 0;
            const near_cap: usize = @as(usize, @intCast(@max(@as(i32, 1), dk))) + 1;
            if (n_gen >= 2048 and rem <= near_cap) return true;
            return false;
        }
        return (!ignore_eos and content_rep_loop_count >= 16);
    }

    fn chooseAdaptiveDraftK(self: *const NeuTRServingEngine, active_items: []const *GenRequest, max_k: i32) i32 {
        if (active_items.len == 0) return @max(@as(i32, 1), @min(max_k, 8));
        var alpha_bar: f32 = 0.05;
        var max_loop_t: u8 = 1;
        for (active_items) |r| {
            alpha_bar = @max(alpha_bar, r.spec_ema_alpha);
            if (r.loop_passes > max_loop_t) max_loop_t = r.loop_passes;
        }
        var k = if (self.cfg.has_dflash2 and active_items.len <= BATCH_SPEC_DEVLOOP_MAX_B)
            chooseAdaptiveDraftKForDFlash2(active_items.len, alpha_bar, max_loop_t, max_k, self.cfg.adaptive_depth)
        else
            chooseAdaptiveDraftKFromAlpha(active_items.len, alpha_bar, max_k, self.cfg.adaptive_depth);
        if (active_items.len == 1) {
            const r = active_items[0];
            const rem = if (r.n_gen > r.gen_ids.items.len) r.n_gen - r.gen_ids.items.len else 1;
            if (rem < @as(usize, @intCast(k))) {
                k = @max(@as(i32, 1), @as(i32, @intCast(rem)));
            }
            // When a genuine repetition loop, pending </think> lookahead, converged think, or
            // >= 75% budget threshold is active, step cleanly at dk=1 so ThinkGuard can close cleanly.
            if ((r.think_guard_enabled and r.in_thinking and r.pending_think_close != .none) or
                shouldCapSlotMaxKForLoopGuard(
                    r.think_guard_enabled,
                    r.in_thinking,
                    r.think_converged,
                    r.rep_loop_count,
                    r.think_tokens,
                    r.n_gen,
                    r.gen_ids.items.len,
                    k,
                    r.ignore_eos,
                    r.content_rep_loop_count,
                ))
            {
                k = 1;
            }
        }
        return k;
    }

    pub fn hasRepLoop16Tail(ids: []const i32) bool {
        const n = ids.len;
        if (n < 32) return false;
        const tail = ids[n - 16 .. n];
        // 2048-token lookback catches long multi-paragraph thinking loops (187-1000+ tok cycles).
        const win_start = if (n > 2048) n - 2048 else 0;
        const t0 = tail[0];
        var i: usize = win_start;
        while (i + 16 <= n - 16) : (i += 1) {
            if (ids[i] == t0 and std.mem.eql(i32, ids[i .. i + 16], tail)) {
                return true;
            }
        }
        return false;
    }

    fn updateRepLoop16(req: *GenRequest) void {
        if (req.gen_ids.items.len < 32) return;
        if (hasRepLoop16Tail(req.gen_ids.items)) {
            req.rep_loop_count +|= 1;
        } else if (req.rep_loop_count >= 2) {
            req.rep_loop_count -= 2;
        } else {
            req.rep_loop_count = 0;
        }
    }

    pub fn isInsideToolCall(req: *const GenRequest) bool {
        if (req.tool_grammar) |*g| {
            if (g.isActive() and
                g.fsm.kind != .expect_tool_call_open and
                g.fsm.kind != .after_tool_call and
                g.fsm.kind != .free_or_tool_call)
            {
                return true;
            }
        }
        return req.in_tool_call;
    }

    /// True only when the tail of `ids` is inside a contiguous periodic loop
    /// of period `p` in `1..1024`:
    /// - Short periods (`p <= 32`) require 32 consecutive matching tokens so
    ///   degenerate loops (`TheTheThe...`, `LetLetLet...`, `!!!!`, 1..8-token
    ///   cycles) abort immediately while normal Markdown table separators and
    ///   repeated short syntax do not false-trip.
    /// - Longer periods (`p > 32`) require a full contiguous period match (`p`
    ///   consecutive tokens), so parallel Markdown tables, bullet sections, or
    ///   JS/Canvas blocks (`ctx.roundRect`) separated by distinct prose or args
    ///   never accumulate false-positive hits across the lookback window.
    pub fn hasContentRepLoopTail(ids: []const i32) bool {
        const n = ids.len;
        if (n < 33) return false;
        const max_p: usize = @min(n / 2, 1024);
        var p: usize = 1;
        while (p <= max_p) : (p += 1) {
            const req_m = @max(@as(usize, 32), p);
            if (p + req_m > n) break;
            if (ids[n - 1] != ids[n - 1 - p]) continue;
            var k: usize = 1;
            var matched = true;
            while (k < req_m) : (k += 1) {
                if (ids[n - 1 - k] != ids[n - 1 - k - p]) {
                    matched = false;
                    break;
                }
            }
            if (matched) return true;
        }
        return false;
    }

    pub fn updateContentRepLoop16(req: *GenRequest) void {
        if (!req.think_guard_enabled or req.ignore_eos) return;
        if (req.gen_ids.items.len <= req.content_start_idx) return;
        const cids = req.gen_ids.items[req.content_start_idx..];
        if (cids.len < 33) return;
        if (hasContentRepLoopTail(cids)) {
            req.content_rep_loop_count +|= 1;
        } else if (req.content_rep_loop_count >= 2) {
            req.content_rep_loop_count -= 2;
        } else {
            req.content_rep_loop_count = 0;
        }
    }

    pub fn shouldHaltContentRepLoop(req: *const GenRequest) bool {
        if (req.in_thinking) return false;
        if (!req.think_guard_enabled or req.ignore_eos) return false;
        if (req.content_tokens < 96) return false;
        const thresh: u32 = if (isInsideToolCall(req)) 128 else 32;
        return req.content_rep_loop_count >= thresh;
    }

    pub const BlockState = enum {
        normal,
        in_fence,
        in_triple_dq,
        in_triple_sq,
    };

    pub const TextContextState = struct {
        block: BlockState = .normal,
        fence_len: usize = 0,
        has_nl: bool = false,
        col_bytes: usize = 0,
        non_ws_on_line: bool = false,
        line_bt: usize = 0,
        line_dquote: usize = 0,
        line_squote: usize = 0,
        line_curly_dq: usize = 0,
        line_curly_sq: usize = 0,
        prev_line_unbalanced: bool = false,
        last_non_ws_char: u8 = 0,
    };

    fn isAsciiAlnum(c: u8) bool {
        return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9');
    }

    fn isSingleQuoteOpener(slice: []const u8, i: usize) bool {
        if (i == 0) return true;
        const prev = slice[i - 1];
        if (!isAsciiAlnum(prev)) return true;
        // Recognize Python string prefixes: r', f', b', u', R', F', B', U' (and 2-char rb', br', rf', fr')
        const lp = if (prev >= 'A' and prev <= 'Z') prev + 32 else prev;
        if (lp == 'r' or lp == 'f' or lp == 'b' or lp == 'u') {
            if (i == 1) return true;
            const prev2 = slice[i - 2];
            if (!isAsciiAlnum(prev2)) return true;
            const lp2 = if (prev2 >= 'A' and prev2 <= 'Z') prev2 + 32 else prev2;
            if ((lp2 == 'r' or lp2 == 'f' or lp2 == 'b') and lp2 != lp) {
                if (i == 2 or !isAsciiAlnum(slice[i - 3])) return true;
            }
        }
        return false;
    }

    fn isTripleQuoteAssignmentOpener(slice: []const u8, i: usize) bool {
        var j = i;
        var pref: usize = 0;
        while (j > 0 and pref < 2) {
            const c = slice[j - 1];
            const lc = if (c >= 'A' and c <= 'Z') c + 32 else c;
            if (lc == 'r' or lc == 'f' or lc == 'b' or lc == 'u') {
                if (j >= 2 and isAsciiAlnum(slice[j - 2])) {
                    const c2 = slice[j - 2];
                    const lc2 = if (c2 >= 'A' and c2 <= 'Z') c2 + 32 else c2;
                    if (!(lc2 == 'r' or lc2 == 'f' or lc2 == 'b') or lc2 == lc) break;
                }
                j -= 1;
                pref += 1;
            } else break;
        }
        while (j > 0 and (slice[j - 1] == ' ' or slice[j - 1] == '\t')) : (j -= 1) {}
        if (j == 0) return false;
        const prev = slice[j - 1];
        return prev == '=' or prev == '(' or prev == '[' or prev == ',' or prev == ':';
    }

    pub fn scanTextContext(slice: []const u8) TextContextState {
        var st = TextContextState{};
        var i: usize = 0;
        while (i < slice.len) {
            const ch = slice[i];
            if (ch == '\n') {
                if (st.non_ws_on_line) {
                    st.prev_line_unbalanced = ((st.line_bt & 1) != 0 or
                        (st.line_dquote & 1) != 0 or
                        (st.line_squote & 1) != 0 or
                        st.line_curly_dq != 0 or
                        st.line_curly_sq != 0);
                }
                st.has_nl = true;
                st.col_bytes = 0;
                st.non_ws_on_line = false;
                st.line_bt = 0;
                st.line_dquote = 0;
                st.line_squote = 0;
                st.line_curly_dq = 0;
                st.line_curly_sq = 0;
                i += 1;
                continue;
            }
            if (ch == '\r') {
                i += 1;
                continue;
            }
            switch (st.block) {
                .in_fence => {
                    // CommonMark rule: a fence opened with N backticks (N>=3) ONLY closes on a line-start run of >=N backticks
                    // followed only by optional spaces/tabs/newline/EOF (so ``` inside a ````python outer fence does NOT close it!).
                    if (!st.non_ws_on_line and ch == '`') {
                        var run: usize = 0;
                        while (i + run < slice.len and slice[i + run] == '`') : (run += 1) {}
                        if (run >= st.fence_len) {
                            var j = i + run;
                            while (j < slice.len and (slice[j] == ' ' or slice[j] == '\t' or slice[j] == '\r')) : (j += 1) {}
                            if (j == slice.len or slice[j] == '\n') {
                                st.block = .normal;
                                st.fence_len = 0;
                                st.non_ws_on_line = true;
                                st.col_bytes += (j - i);
                                i = j;
                                continue;
                            }
                        }
                    }
                    if (ch != ' ' and ch != '\t') st.non_ws_on_line = true;
                    st.col_bytes += 1;
                    i += 1;
                },
                .in_triple_dq => {
                    if (ch == '\\' and i + 1 < slice.len) {
                        st.non_ws_on_line = true;
                        st.col_bytes += 2;
                        i += 2;
                    } else if (ch == '"' and i + 2 < slice.len and slice[i + 1] == '"' and slice[i + 2] == '"') {
                        // If preceded by `=` or `(` (e.g. `llm_output = """`), it is a fresh opener, not a closer!
                        if (!isTripleQuoteAssignmentOpener(slice, i)) {
                            st.block = .normal;
                        }
                        st.non_ws_on_line = true;
                        st.col_bytes += 3;
                        i += 3;
                    } else {
                        if (ch != ' ' and ch != '\t') st.non_ws_on_line = true;
                        st.col_bytes += 1;
                        i += 1;
                    }
                },
                .in_triple_sq => {
                    if (ch == '\\' and i + 1 < slice.len) {
                        st.non_ws_on_line = true;
                        st.col_bytes += 2;
                        i += 2;
                    } else if (ch == '\'' and i + 2 < slice.len and slice[i + 1] == '\'' and slice[i + 2] == '\'') {
                        if (!isTripleQuoteAssignmentOpener(slice, i)) {
                            st.block = .normal;
                        }
                        st.non_ws_on_line = true;
                        st.col_bytes += 3;
                        i += 3;
                    } else {
                        if (ch != ' ' and ch != '\t') st.non_ws_on_line = true;
                        st.col_bytes += 1;
                        i += 1;
                    }
                },
                .normal => {
                    if (ch == '\\' and i + 1 < slice.len and (st.line_bt & 1) == 0) {
                        st.non_ws_on_line = true;
                        st.col_bytes += 2;
                        i += 2;
                    } else if (!st.non_ws_on_line and (st.line_bt & 1) == 0 and (st.line_dquote & 1) == 0 and (st.line_squote & 1) == 0 and
                        ch == '`' and i + 2 < slice.len and slice[i + 1] == '`' and slice[i + 2] == '`')
                    {
                        // Real Markdown fenced code block ONLY opens at start of line; record exact backtick run length (>=3)!
                        var run: usize = 3;
                        while (i + run < slice.len and slice[i + run] == '`') : (run += 1) {}
                        st.block = .in_fence;
                        st.fence_len = run;
                        st.non_ws_on_line = true;
                        st.col_bytes += run;
                        i += run;
                    } else if ((st.line_bt & 1) == 0 and (st.line_dquote & 1) == 0 and (st.line_squote & 1) == 0 and
                        ch == '"' and i + 2 < slice.len and slice[i + 1] == '"' and slice[i + 2] == '"')
                    {
                        // Ignore inline prose mentions surrounded by spaces on both sides (e.g. `use """ for multiline`)
                        const space_before = (i > 0 and (slice[i - 1] == ' ' or slice[i - 1] == '\t'));
                        const space_after = (i + 3 < slice.len and (slice[i + 3] == ' ' or slice[i + 3] == '\t'));
                        if (!(space_before and space_after and !isTripleQuoteAssignmentOpener(slice, i))) {
                            st.block = .in_triple_dq;
                        }
                        st.non_ws_on_line = true;
                        st.col_bytes += 3;
                        i += 3;
                    } else if ((st.line_bt & 1) == 0 and (st.line_dquote & 1) == 0 and (st.line_squote & 1) == 0 and
                        ch == '\'' and i + 2 < slice.len and slice[i + 1] == '\'' and slice[i + 2] == '\'')
                    {
                        const space_before = (i > 0 and (slice[i - 1] == ' ' or slice[i - 1] == '\t'));
                        const space_after = (i + 3 < slice.len and (slice[i + 3] == ' ' or slice[i + 3] == '\t'));
                        if (!(space_before and space_after and !isTripleQuoteAssignmentOpener(slice, i))) {
                            st.block = .in_triple_sq;
                        }
                        st.non_ws_on_line = true;
                        st.col_bytes += 3;
                        i += 3;
                    } else if (ch == '`' and (st.line_dquote & 1) == 0 and (st.line_squote & 1) == 0) {
                        // Consume consecutive backticks as a single inline code delimiter run (`` or `)
                        var run: usize = 1;
                        while (i + run < slice.len and slice[i + run] == '`') : (run += 1) {}
                        // Only treat 1 or 2 backticks as inline backtick delimiters; ignore bare prose ``` mid-line
                        if (run <= 2) st.line_bt += 1;
                        st.non_ws_on_line = true;
                        st.col_bytes += run;
                        i += run;
                    } else if (ch == '"' and (st.line_bt & 1) == 0 and (st.line_squote & 1) == 0) {
                        st.line_dquote += 1;
                        st.non_ws_on_line = true;
                        st.col_bytes += 1;
                        i += 1;
                    } else if (ch == '\'' and (st.line_bt & 1) == 0 and (st.line_dquote & 1) == 0) {
                        if ((st.line_squote & 1) != 0 or isSingleQuoteOpener(slice, i)) {
                            st.line_squote += 1;
                        }
                        st.non_ws_on_line = true;
                        st.col_bytes += 1;
                        i += 1;
                    } else if (ch == 0xE2 and i + 2 < slice.len and slice[i + 1] == 0x80 and (st.line_bt & 1) == 0) {
                        // UTF-8 typographic quotes: U+201C “ (0x9C), U+201D ” (0x9D), U+2018 ‘ (0x98), U+2019 ’ (0x99)
                        const b2 = slice[i + 2];
                        if (b2 == 0x9C) {
                            st.line_curly_dq += 1;
                        } else if (b2 == 0x9D and st.line_curly_dq > 0) {
                            st.line_curly_dq -= 1;
                        } else if (b2 == 0x98) {
                            st.line_curly_sq += 1;
                        } else if (b2 == 0x99 and st.line_curly_sq > 0) {
                            st.line_curly_sq -= 1;
                        }
                        st.non_ws_on_line = true;
                        st.col_bytes += 3;
                        i += 3;
                    } else {
                        if (ch != ' ' and ch != '\t') st.non_ws_on_line = true;
                        st.col_bytes += 1;
                        i += 1;
                    }
                },
            }
        }
        var k = slice.len;
        while (k > 0) : (k -= 1) {
            const c = slice[k - 1];
            if (c != ' ' and c != '\t' and c != '\r' and c != '\n') {
                st.last_non_ws_char = c;
                break;
            }
        }
        return st;
    }

    fn isIncompleteThoughtEndChar(c: u8) bool {
        return c == ':' or c == ',' or c == '(' or c == '[' or c == '{' or c == '=' or c == '\\';
    }

    pub fn isThinkCloseContextSafe(slice: []const u8) bool {
        const st = scanTextContext(slice);
        if (st.block != .normal) return false;
        if ((st.line_bt & 1) != 0 or (st.line_dquote & 1) != 0 or (st.line_squote & 1) != 0 or
            st.line_curly_dq != 0 or st.line_curly_sq != 0) return false;
        // Official Qwen3.8 chat_template uses `\n</think>\n\n` at exact column 0 (zero leading spaces/tabs).
        // Rejecting indented lines (`    </think>`) prevents closing inside Python docstrings / indented examples!
        if (!st.has_nl or st.col_bytes != 0) return false;
        if (st.prev_line_unbalanced) return false;
        // Reject lines ending in `:`, `,`, `(`, `[`, `{`, `=` (e.g. `parsing:\n` or `def answer():\n`),
        // which introduce a continuation / indented block rather than completing a thought.
        if (isIncompleteThoughtEndChar(st.last_non_ws_char)) return false;
        return true;
    }

    pub fn isEosContextSafe(content_slice: []const u8) bool {
        const st = scanTextContext(content_slice);
        if (st.block != .normal) return false;
        if ((st.line_bt & 1) != 0 or (st.line_dquote & 1) != 0 or (st.line_squote & 1) != 0 or
            st.line_curly_dq != 0 or st.line_curly_sq != 0) return false;
        return true;
    }

    fn isAllAsciiWs(slice: []const u8) bool {
        for (slice) |c| {
            if (c != ' ' and c != '\t' and c != '\r' and c != '\n') return false;
        }
        return true;
    }

    fn contentTextSlice(req: *const GenRequest) []const u8 {
        const text = req.decoded_text.items;
        if (req.in_thinking) return "";
        if (req.think_close_byte_pos) |pos| {
            const p = @min(pos, text.len);
            return text[p..];
        }
        return text;
    }

    pub fn shouldBlockPrematureEos(req: *const GenRequest) bool {
        // When XML tool grammar is active inside a tool call, its vocab bitmask is the authoritative
        // EOS gate (masks EOS inside <tool_call>...</tool_call>, allows EOS strictly after </tool_call>).
        // In `free_or_tool_call` (auto_subset), free prose retains the standard premature-EOS guard.
        if (req.tool_grammar) |*tg| {
            if (tg.isActive() and tg.fsm.kind != .free_or_tool_call) return false;
        }
        if (!req.in_thinking and (req.async_grammar_armed or req.pending_async_eval != null or req.async_grammar_host_eval != null)) {
            return false;
        }
        if (!req.think_guard_enabled or req.ignore_eos) return false;
        if (req.in_thinking) return req.n_gen >= 32 and (req.gen_ids.items.len + 4 < req.n_gen);
        if (!req.is_chat) return false;
        if (req.gen_ids.items.len + 1 >= req.n_gen) return false;
        if (req.eos_guard_saves >= 8) return false;
        const cslice = contentTextSlice(req);
        // Never allow 0-visible-character empty assistant responses (e.g. immediately after </think> or token 0)
        if (isAllAsciiWs(cslice)) return true;
        // Never allow <|im_end|> mid-quote, mid-backtick, or inside an open code fence / triple-quoted string
        return !isEosContextSafe(cslice);
    }

    fn isTightThinkCloseBoundaryChar(c: u8) bool {
        if (c >= 0x80) return true; // UTF-8 non-ASCII punctuation/symbols (e.g. U+2713, U+3002)
        if (c >= '0' and c <= '9') return true;
        return switch (c) {
            '.', '!', '?', '}', ')', ']', '$', '*', '"', '\'' => true,
            else => false,
        };
    }

    /// Qwen4 native tight `</think>` check (`encoding_qwen4.py`: `<think>reasoning.strip()</think>content`):
    /// permits closing right after a completed sentence/math/numeric boundary outside open code fences,
    /// triple-quoted strings, quotes/backticks, or indented code lines (`    </think>`).
    pub fn isTightThinkCloseSafe(slice: []const u8) bool {
        const st = scanTextContext(slice);
        if (st.block != .normal) return false;
        if (st.has_nl and !st.non_ws_on_line and st.col_bytes > 0) return false; // reject indented lines
        if ((st.line_bt & 1) != 0 or (st.line_dquote & 1) != 0 or (st.line_squote & 1) != 0 or
            st.line_curly_dq != 0 or st.line_curly_sq != 0) return false;
        if (st.prev_line_unbalanced or isIncompleteThoughtEndChar(st.last_non_ws_char)) return false;
        return isTightThinkCloseBoundaryChar(st.last_non_ws_char);
    }

    pub fn shouldAllowThinkClose(req: *const GenRequest) bool {
        if (!req.think_guard_enabled or req.n_gen < 32) return true;
        if (req.think_tokens < 2) return false;
        // Undeniable 16-gram repetition loop (>=24 consecutive hits): allow emergency close even mid-line
        // so a runaway `<think>` loop can never burn the full 32K max_tokens budget!
        if (req.rep_loop_count >= 24 and req.think_tokens >= 64) return true;
        const text = req.decoded_text.items;
        const start = @min(req.think_open_byte_pos orelse 0, text.len);
        const slice = text[start..];
        const st = scanTextContext(slice);
        const at_col0_nl = (st.has_nl and st.col_bytes == 0);
        // Tool-grammar requests (`tool_choice="required"` or named function) may emit a single-paragraph
        // thought ending with `...sentence.</think>` without a preceding newline; allow closing cleanly
        // outside open quotes/backticks/code-fences so XML tool grammar activates immediately!
        const tool_gram_close_ok = ((req.tool_grammar != null or req.async_grammar_wanted) and st.block == .normal);
        // Native Qwen4 tight close (`...answer is 204.</think>content`) outside open fences/quotes/indents!
        const tight_qwen4_close_ok = (!at_col0_nl and isTightThinkCloseSafe(slice));
        if (!at_col0_nl and !tool_gram_close_ok and !tight_qwen4_close_ok) return false;
        if ((st.line_bt & 1) != 0 or (st.line_dquote & 1) != 0 or (st.line_squote & 1) != 0 or
            st.line_curly_dq != 0 or st.line_curly_sq != 0) return false;
        if (!st.prev_line_unbalanced and !isIncompleteThoughtEndChar(st.last_non_ws_char)) return true;
        // Last-resort escape only on undeniable loop (>=24) or >=92% budget at column-0 newline
        if (req.rep_loop_count >= 24 and req.think_tokens >= 64) return true;
        if (at_col0_nl and req.n_gen >= 2048 and req.gen_ids.items.len * 100 >= req.n_gen * 92) return true;
        return false;
    }

    /// Wave-C Idea #1: Zero-allocation convergence detector inside `<think>`.
    /// Returns true once the reasoning chain has confirmed an identical `\boxed{...}` answer twice
    /// (after >=1024 think tokens), or stated a confirmation phrase after emitting `\boxed{...}` / `Answer:`
    /// (after >=2048 think tokens) — breaking 32K overthinking loops cleanly without truncating hard proofs!
    fn hasConvergedInThink(think_text: []const u8, think_tokens: usize) bool {
        if (think_tokens < 1024 or think_text.len < 64) return false;
        const tail = if (think_text.len > 16384) think_text[think_text.len - 16384 ..] else think_text;
        const needle = "\\boxed{";
        var last_ans: ?[]const u8 = null;
        var prev_ans: ?[]const u8 = null;
        var pos: usize = 0;
        var n_boxed: usize = 0;
        while (std.mem.indexOfPos(u8, tail, pos, needle)) |idx| {
            const start = idx + needle.len;
            var depth: usize = 1;
            var j = start;
            while (j < tail.len and depth > 0 and (j - start) <= 48) : (j += 1) {
                if (tail[j] == '{') depth += 1 else if (tail[j] == '}') depth -= 1;
            }
            if (depth == 0 and j > start) {
                const raw = std.mem.trim(u8, tail[start .. j - 1], " \t\r\n");
                if (raw.len > 0 and raw.len <= 32) {
                    prev_ans = last_ans;
                    last_ans = raw;
                    n_boxed += 1;
                }
            }
            pos = start;
        }
        // Confirmed identical \boxed{X} twice -> converged!
        if (last_ans != null and prev_ans != null and std.mem.eql(u8, last_ans.?, prev_ans.?)) {
            return true;
        }
        // Or after >=2048 think tokens, already has a \boxed{} / Answer: AND explicit confirmation phrase in last 1024 bytes!
        if (think_tokens >= 2048 and (n_boxed >= 1 or std.mem.indexOf(u8, tail, "Answer:") != null)) {
            const end_tail = if (tail.len > 1024) tail[tail.len - 1024 ..] else tail;
            const cues = [_][]const u8{
                "Everything checks out",
                "Everything is verified",
                "Everything is consistent",
                "So the final answer is",
                "Thus, the final answer is",
                "Therefore, the final answer is",
                "We are confident",
                "I am confident",
                "I can be confident",
                "I have no doubts",
                "The final answer is",
                "This confirms our answer",
                "Double-check complete",
            };
            for (cues) |cue| {
                if (std.mem.indexOf(u8, end_tail, cue) != null) return true;
            }
        }
        return false;
    }

    fn computeThinkGuardInternal(req: *const GenRequest, is_spec_round: bool) ThinkGuardOut {
        if (!req.think_guard_enabled) return .{};
        var flags: i32 = 0;
        var bias: f32 = 0.0;

        // Bit 3: in chat completions / active thinking, ALWAYS mask illegal turn-opener <|im_start|> (248045)
        // and unassigned vocab padding rows (>=248077), which Qwen3.8 otherwise spikes when quoting tags!
        if (req.is_chat or req.in_thinking) {
            flags |= 8;
        }

        if (req.in_thinking) {
            if (req.n_gen < 32) return .{ .flags = flags, .bias = 0.0 };
            // Bit 0: prevent empty <think></think> collapse ONLY (first 2 thinking tokens).
            if (req.think_tokens < 2) {
                flags |= 1;
            }
            // Bit 1: on single-token host paths, mask premature EOS inside active thinking directly;
            // on multi-token speculative rounds, leave EOS unmasked on GPU so a round that closes
            // `</think>\n\n` and emits a short 1-token answer stops cleanly at `<|im_end|>`, while
            // premature EOS emitted while still thinking is substituted bit-exactly via strata_slot_spec_last_noeos!
            if (!is_spec_round and !req.ignore_eos and req.gen_ids.items.len + 4 < req.n_gen) {
                flags |= 2;
            }
            if (req.pending_think_close != .none) {
                return .{ .flags = flags, .bias = 0.0 };
            }
            // Bit 2: gentle close-think nudge on genuine 16-gram repetition loop OR late budget (>=62% / >=75% of >=2048).
            // Guardrails:
            //   1. ONLY at valid column-0 boundaries (`shouldAllowThinkClose(req)`) outside open code fences/triple-quotes (`st.block == .normal`),
            //      so we NEVER force-close mid-line or mid-code-block.
            //   2. NEVER immediately after a `</think>` token, AND cap bias <= 6.5 so `\n\n` (logit ~20) always beats a
            //      second `</think>` (logit ~5+6.5=11.5) inside `dk>=1` speculative rounds (zero `</think></think>` loops!).
            const prev_was_close = (req.gen_ids.items.len > 0 and req.gen_ids.items[req.gen_ids.items.len - 1] == THINK_CLOSE_TOK);
            if (!prev_was_close and shouldAllowThinkClose(req)) {
                const text = req.decoded_text.items;
                const start = @min(req.think_open_byte_pos orelse 0, text.len);
                const st = scanTextContext(text[start..]);
                const at_col0_nl = (st.has_nl and st.col_bytes == 0);
                if (req.rep_loop_count >= 24 and req.think_tokens >= 64) {
                    flags &= ~@as(i32, 1);
                    flags |= 4;
                    bias = 100.0;
                } else if (at_col0_nl and req.rep_loop_count >= 12 and req.think_tokens >= 64 and st.block == .normal) {
                    flags &= ~@as(i32, 1);
                    flags |= 4;
                    bias = 20.0;
                } else if (at_col0_nl and req.rep_loop_count >= 4 and req.think_tokens >= 64 and st.block == .normal) {
                    flags &= ~@as(i32, 1);
                    flags |= 4;
                    bias = 6.5;
                } else if (at_col0_nl and req.think_converge and st.block == .normal and (req.think_converged or hasConvergedInThink(text[start..], req.think_tokens))) {
                    flags &= ~@as(i32, 1);
                    flags |= 4;
                    bias = if (req.think_tokens >= 6144) @as(f32, 12.5) else @as(f32, 9.5);
                } else if (at_col0_nl and req.n_gen >= 2048 and req.gen_ids.items.len * 100 >= req.n_gen * 75 and st.block == .normal) {
                    flags &= ~@as(i32, 1);
                    flags |= 4;
                    bias = if (req.think_converge and req.gen_ids.items.len * 100 >= req.n_gen * 85) @as(f32, 12.5) else @as(f32, 6.5);
                } else if (at_col0_nl and req.n_gen >= 2048 and req.gen_ids.items.len * 100 >= req.n_gen * 62 and st.block == .normal) {
                    flags |= 4;
                    bias = 4.0;
                }
            }
            return .{ .flags = flags, .bias = bias };
        }

        // Content mode:
        // - On single-token host paths (prefill / non-spec), mask EOS directly via bit 1 when unsafe.
        // - On multi-token speculative rounds, leave EOS unmasked on GPU so legitimate EOS right after
        //   closing ``` or `</think>` stops immediately, while premature EOS inside open quotes/fences
        //   is caught at exact token granularity via strata_slot_spec_last_noeos!
        if (!is_spec_round and shouldBlockPrematureEos(req)) {
            flags |= 2;
        }
        return .{ .flags = flags, .bias = bias };
    }

    pub fn computeThinkGuard(req: *const GenRequest) ThinkGuardOut {
        return computeThinkGuardInternal(req, false);
    }

    pub fn computeSpecThinkGuard(req: *const GenRequest) ThinkGuardOut {
        return computeThinkGuardInternal(req, true);
    }

    fn reqRequiresUnifiedSlotSpec(req: *const GenRequest) bool {
        return req.ban_in_think_tok >= 0 or req.ban_tool_call_always or req.tool_grammar != null or req.async_grammar_wanted;
    }

    fn applyHostThinkGuard(self: *NeuTRServingEngine, req: *GenRequest, logits: []f32) bool {
        const tg = computeThinkGuard(req);
        const v_len = logits.len;
        // 1. Soft close bias BEFORE hard masks (matches strata_token_select.cuh precedence!)
        if ((tg.flags & tool_gram.MASK_BIT_CLOSE_BIAS) != 0 and @as(usize, @intCast(THINK_CLOSE_TOK)) < v_len) {
            logits[@intCast(THINK_CLOSE_TOK)] += tg.bias;
        }
        // 2. Hard ThinkGuard / EOS / control masks
        if ((tg.flags & tool_gram.MASK_BIT_THINK_CLOSE) != 0 and @as(usize, @intCast(THINK_CLOSE_TOK)) < v_len) {
            logits[@intCast(THINK_CLOSE_TOK)] = -1.0e30;
        }
        if ((tg.flags & tool_gram.MASK_BIT_EOS) != 0) {
            if (248044 < v_len) logits[248044] = -1.0e30;
            if (248046 < v_len) logits[248046] = -1.0e30;
        }
        if ((tg.flags & tool_gram.MASK_BIT_CONTROL_TOKS) != 0) {
            if (248045 < v_len) logits[248045] = -1.0e30;
            if (248077 < v_len) {
                for (248077..v_len) |vi| logits[vi] = -1.0e30;
            }
        }
        // 3. Lane G + Grammar-Only Tool Subsetting: stateless ban_in_think / ban_tool_call_always + XML tool grammar bitmask
        const gram_active = if (req.tool_grammar) |*g| g.isActive() else false;
        const td = tool_gram.computeSlotToolMaskDecisionV2(
            req.in_thinking,
            req.pending_think_close != .none,
            req.ban_in_think_tok,
            req.ban_tool_call_always,
            req.tool_grammar != null,
            gram_active,
            false,
        );
        if ((td.extra_flags & tool_gram.MASK_BIT_BAN_IN_THINK) != 0 and
            td.ban_tok_id >= 0 and @as(usize, @intCast(td.ban_tok_id)) < v_len)
        {
            logits[@intCast(td.ban_tok_id)] = -1.0e30;
        }
        if (td.needs_grammar_bitmap) {
            if (req.tool_grammar) |*g| {
                g.applyHostLogitsMask(&self.vocab_grammar_idx, logits, self.host_grammar_scratch);
            }
        }
        if (!req.in_thinking) {
            if (req.pending_async_eval) |*ev| {
                const vocab = self.ensureTokenVocabView();
                if (!applyAnyEvalHostLogitsMask(ev, vocab, logits, self.host_grammar_scratch)) {
                    return false;
                }
            } else if (req.async_grammar_host_eval) |*ev| {
                const vocab = self.ensureTokenVocabView();
                if (!applyAnyEvalHostLogitsMask(ev, vocab, logits, self.host_grammar_scratch)) {
                    return false;
                }
            }
        }
        return true;
    }

    fn needsHostGuardLogits(req: *const GenRequest) bool {
        if (req.needs_sampling or (computeThinkGuard(req).flags != 0)) return true;
        if (req.ban_tool_call_always and req.ban_in_think_tok >= 0) return true;
        if (req.in_thinking and req.ban_in_think_tok >= 0) return true;
        if (req.tool_grammar) |*g| {
            if (g.isActive()) return true;
        }
        if (!req.in_thinking and (req.pending_async_eval != null or req.async_grammar_host_eval != null)) return true;
        return false;
    }

    /// True ONLY when a solo pure-greedy request has ZERO sampling, ThinkGuard, chat/EOS guard,
    /// vision M-RoPE, or tool-grammar/ban_in_think masks active.
    /// When `strata_slot_spec_step_batch_ex` is available, routes all <=16K solo requests through
    /// unified slot-0 DFlash2; keeps legacy solo stream ONLY for unconstrained pure-greedy >16K
    /// long-context completions (avoids >16K single->slot KV migration).
    fn canUseUnconstrainedSoloDf2(self: *const NeuTRServingEngine, req: *const GenRequest) bool {
        if (!self.cfg.has_dflash2 or !req.want_spec or req.needs_sampling) return false;
        if (req.is_chat or req.in_thinking or req.hasVision() or reqRequiresUnifiedSlotSpec(req)) return false;
        if (computeThinkGuard(req).flags != 0 or computeSpecThinkGuard(req).flags != 0) return false;
        if (shouldBlockPrematureEos(req)) return false;
        if (req.think_guard_enabled and !req.ignore_eos and req.content_rep_loop_count >= 16) return false;
        return (self.lib.strata_slot_spec_step_batch_ex == null) or (req.prompt_tokens.len > 16384);
    }

    inline fn effectiveTemperature(req: *const GenRequest) f64 {
        if (req.in_thinking and req.pending_think_close == .none) {
            if (req.thinking_temperature) |tt| {
                if (req.thinking_cool_after > 0 and req.think_tokens > req.thinking_cool_after) {
                    const floor_t: f64 = req.thinking_cool_floor orelse req.temperature;
                    if (tt > floor_t) {
                        const over: f64 = @floatFromInt(req.think_tokens - req.thinking_cool_after);
                        const span: f64 = @floatFromInt(@max(@as(u32, 512), req.thinking_cool_after));
                        const frac: f64 = @min(1.0, over / span);
                        return tt - frac * (tt - floor_t);
                    }
                }
                return tt;
            }
        }
        return req.temperature;
    }

    fn selectTokenFromLogits(self: *NeuTRServingEngine, req: *GenRequest, logits: []f32) !i32 {
        if (!self.applyHostThinkGuard(req, logits)) {
            if (!req.ignore_eos and self.tokenizer.eos_token_ids.items.len > 0) {
                const tg_flags = computeThinkGuard(req).flags;
                const ev_finished = blk_fin: {
                    if (req.pending_async_eval) |*ev| {
                        break :blk_fin isAnyEvalFinished(ev);
                    } else if (req.async_grammar_host_eval) |*ev| {
                        break :blk_fin isAnyEvalFinished(ev);
                    }
                    break :blk_fin false;
                };
                if (ev_finished and (tg_flags & tool_gram.MASK_BIT_EOS) == 0) {
                    return self.tokenizer.eos_token_ids.items[0];
                }
            }
            return error.GrammarMaskFailedClosed;
        }
        const eff_t = effectiveTemperature(req);
        if (req.needs_sampling and (!(eff_t <= 0.0 or req.top_k == 1) or req.repetition_penalty != 1.0)) {
            return sampleNextToken(
                self.allocator,
                logits,
                eff_t,
                req.top_p,
                req.top_k,
                req.min_p,
                req.repetition_penalty,
                &req.seen_tokens,
                &req.prng,
            );
        }
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (logits, 0..) |lv, vi| {
            if (std.math.isNan(lv)) return error.InvalidLogitsNan;
            if (lv > best_v) {
                best_v = lv;
                best_i = vi;
            }
        }
        return @intCast(best_i);
    }

    fn isEos(self: *const NeuTRServingEngine, tok: i32) bool {
        return std.mem.indexOfScalar(i32, self.tokenizer.eos_token_ids.items, tok) != null;
    }

    inline fn beginBurstDeltaCoalesce(self: *const NeuTRServingEngine, req: *GenRequest) void {
        req.coalesce_deltas = self.burst_sse_coalesce;
    }

    fn flushCoalescedDelta(self: *NeuTRServingEngine, req: *GenRequest) void {
        if (req.emitted_text.items.len > req.queued_emitted_len) {
            const pending = req.emitted_text.items[req.queued_emitted_len..];
            req.queued_emitted_len = req.emitted_text.items.len;
            if (self.allocator.dupe(u8, pending)) |dcopy| {
                req.event_q.push(.{ .delta = dcopy });
            } else |_| {}
        }
    }

    fn endBurstDeltaCoalesce(self: *NeuTRServingEngine, req: *GenRequest) void {
        req.coalesce_deltas = false;
        self.flushCoalescedDelta(req);
    }

    fn flushEmittedDelta(self: *NeuTRServingEngine, req: *GenRequest, holdback_stops: bool) bool {
        if (req.stops.len == 0) {
            if (req.decoded_text.items.len > req.emitted_text.items.len) {
                const delta = req.decoded_text.items[req.emitted_text.items.len..];
                req.emitted_text.appendSlice(delta) catch {};
                if (!req.coalesce_deltas) self.flushCoalescedDelta(req);
            }
            return false;
        } else {
            const tr = trimStopSequences(req.decoded_text.items, req.stops);
            const safe_slice = if (tr.hit or !holdback_stops) tr.slice else trimStopPrefixHoldback(tr.slice, req.stops);
            if (safe_slice.len > req.emitted_text.items.len) {
                const delta = safe_slice[req.emitted_text.items.len..];
                if (delta.len > 0) {
                    req.emitted_text.appendSlice(delta) catch {};
                }
            }
            if (!req.coalesce_deltas or tr.hit) self.flushCoalescedDelta(req);
            return tr.hit;
        }
    }

    fn commitThinkClose(self: *NeuTRServingEngine, req: *GenRequest, from_lookahead: bool) void {
        tok_mod.Tokenizer.drainRawBytesToUtf8(&req.pending_raw, &req.decoded_text, true) catch {};
        _ = self.flushEmittedDelta(req, false);
        self.flushCoalescedDelta(req);
        req.in_thinking = false;
        req.pending_think_close = .none;
        req.think_close_byte_pos = req.emitted_text.items.len;
        req.rep_loop_count = 0;
        req.think_converged = false;
        req.content_start_idx = req.gen_ids.items.len;
        req.content_tokens = 0;
        req.content_rep_loop_count = 0;
        req.in_tool_call = false;
        // Lane G: activate XML tool grammar strictly on commitThinkClose!
        // When lookahead consumed `\n\n`, expect `<tool_call>` immediately (leading_nl_rem = 0);
        // otherwise (e.g. ThinkGuard disabled / n_gen < 32), allow up to 2 optional `\n` before `<tool_call>`.
        if (req.tool_grammar) |*g| {
            g.activate(if (from_lookahead) 0 else 2);
        }
        if (req.pending_async_eval) |*ev| {
            if (req.async_grammar_is_tool) {
                ToolGrammarAsyncAdapter.setLeadingNlRem(ev, if (from_lookahead) 0 else 2);
            }
            self.armAsyncGrammarForSlot(req);
        }
        req.event_q.push(.think_close);
    }

    pub const ThinkCloseSepKind = enum {
        double_nl,
        exact_single_nl,
        leading_nl_plus,
        other,
    };

    pub fn classifyThinkCloseSepBytes(bytes: []const u8) ThinkCloseSepKind {
        if (bytes.len == 0) return .other;
        if (bytes.len >= 2 and bytes[0] == '\n' and bytes[1] == '\n') return .double_nl;
        if (bytes.len >= 4 and bytes[0] == '\r' and bytes[1] == '\n' and bytes[2] == '\r' and bytes[3] == '\n') return .double_nl;
        if ((bytes.len == 1 and bytes[0] == '\n') or (bytes.len == 2 and bytes[0] == '\r' and bytes[1] == '\n')) return .exact_single_nl;
        if (bytes[0] == '\n' or (bytes.len >= 2 and bytes[0] == '\r' and bytes[1] == '\n')) return .leading_nl_plus;
        return .other;
    }

    /// True when the token right after a valid column-0 `</think>` (or `</think>\n`) looks like a
    /// literal tag quotation / continuation inside reasoning (`</think> not`, `</think>"`, `</think>\n```python`,
    /// `</think>\n<think>`), rather than a genuine Qwen4 assistant answer start (`</think>**...**`, `</think>Here...`,
    /// `</think># ...`, `</think>\nHere...`).
    pub fn isThinkCloseLiteralFollow(bytes: []const u8, after_single_nl: bool) bool {
        if (bytes.len == 0) return true;
        if (std.mem.startsWith(u8, bytes, "```") or
            std.mem.startsWith(u8, bytes, "<think") or
            std.mem.startsWith(u8, bytes, "</think"))
        {
            return true;
        }
        // Typographic closing quotes ” (E2 80 9D) and ’ (E2 80 99)
        if (bytes.len >= 3 and bytes[0] == 0xE2 and bytes[1] == 0x80 and (bytes[2] == 0x9D or bytes[2] == 0x99)) {
            return true;
        }
        const b0 = bytes[0];
        switch (b0) {
            '"', '\'', '`', ')', ']', '}', ',', ';', ':' => return true,
            else => {},
        }
        if (!after_single_nl) {
            if (b0 == '\\') {
                // Qwen4 BPE splits `\boxed`, `\text`, `\frac`, `\begin`, etc. as bare `\` (tok 59) + word,
                // whereas literal string escapes (`\n`, `\"`, `\t`, `\r`, `\\`, `\'`, `\s`) are 2+ byte merged tokens!
                if (bytes.len == 1 or
                    std.mem.startsWith(u8, bytes, "\\boxed") or
                    std.mem.startsWith(u8, bytes, "\\[") or
                    std.mem.startsWith(u8, bytes, "\\(") or
                    std.mem.startsWith(u8, bytes, "\\text") or
                    std.mem.startsWith(u8, bytes, "\\frac") or
                    std.mem.startsWith(u8, bytes, "\\begin"))
                {
                    return false;
                }
                return true;
            }
            if (b0 == ' ' or b0 == '\t' or b0 == '.' or b0 == '?' or b0 == '!' or b0 == '>' or b0 == '/') {
                return true;
            }
            if (b0 >= 'a' and b0 <= 'z') return true;
        }
        return false;
    }

    fn acceptToken(self: *NeuTRServingEngine, req: *GenRequest, tok: i32) bool {
        if (!req.ignore_eos and self.isEos(tok)) {
            if (req.in_thinking and req.pending_think_close != .none) {
                self.commitThinkClose(req, true);
            }
            self.flushCoalescedDelta(req);
            if (req.tool_grammar) |*g| {
                if (g.isActive()) _ = g.advanceToken(&self.vocab_grammar_idx, tok);
            }
            req.finish_reason = "stop";
            req.done = true;
            return true;
        }
        // Tier 2A: Record accepted token into Grace 262K-token cache-resident suffix index
        self.grace_suffix.pushToken(req.slot_id, tok);
        // Resolve 1-token lookahead for candidate `</think>` close: commits immediately on `\n\n`, `<tool_call>`,
        // or genuine Qwen4 answer openers (`</think>**...**`, `</think>Here...`, `</think>\nHere...`), while
        // keeping literal tag quotations (`</think> not`, `</think>"`, `</think>\n```python`, `</think>\n<think>`)
        // verbatim in reasoning_content!
        const think_open_tok = self.tool_ids.think_open orelse THINK_OPEN_TOK;
        const think_close_tok = self.tool_ids.think_close orelse THINK_CLOSE_TOK;
        const tco_id: i32 = self.tool_ids.tool_call_open orelse self.vocab_grammar_idx.tok_tool_call_open;
        var just_committed_think_close = false;
        if (req.in_thinking and req.pending_think_close != .none) {
            var sep_buf = std.ArrayList(u8).init(self.allocator);
            defer sep_buf.deinit();
            self.tokenizer.appendTokenRawBytes(tok, true, &sep_buf) catch {};
            const sep = classifyThinkCloseSepBytes(sep_buf.items);
            const is_tco = req.is_chat and tco_id >= 0 and tok == tco_id;
            const is_think_tag = (tok == think_open_tok or tok == think_close_tok);
            if (req.pending_think_close == .saw_close) {
                if (sep == .double_nl) {
                    self.commitThinkClose(req, true);
                    just_committed_think_close = true;
                    // Fall through to emit tok (`\n\n`) into content (stripped by StreamChatParser & parseAssistantOutputByToken)
                } else if (sep == .exact_single_nl) {
                    req.gen_ids.append(tok) catch {
                        req.done = true;
                        return true;
                    };
                    req.pending_think_close = .saw_close_nl1;
                    if (req.gen_ids.items.len >= req.n_gen) {
                        req.finish_reason = "length";
                        req.done = true;
                        return true;
                    }
                    return false;
                } else if (is_tco) {
                    self.commitThinkClose(req, false);
                } else if (!is_think_tag and !isThinkCloseLiteralFollow(sep_buf.items, false)) {
                    self.commitThinkClose(req, false);
                } else {
                    req.pending_think_close = .none;
                    req.think_tokens += 1;
                    req.decoded_text.appendSlice("</think>") catch {
                        req.done = true;
                        return true;
                    };
                    if (self.flushEmittedDelta(req, true)) {
                        req.finish_reason = "stop";
                        req.done = true;
                        return true;
                    }
                }
            } else if (req.pending_think_close == .saw_close_nl1) {
                if (sep == .double_nl or sep == .exact_single_nl or sep == .leading_nl_plus) {
                    self.commitThinkClose(req, true);
                    just_committed_think_close = true;
                } else if (is_tco) {
                    self.commitThinkClose(req, false);
                } else if (!is_think_tag and !isThinkCloseLiteralFollow(sep_buf.items, true)) {
                    self.commitThinkClose(req, false);
                } else {
                    req.pending_think_close = .none;
                    req.think_tokens += 2;
                    req.decoded_text.appendSlice("</think>\n") catch {
                        req.done = true;
                        return true;
                    };
                    if (self.flushEmittedDelta(req, true)) {
                        req.finish_reason = "stop";
                        req.done = true;
                        return true;
                    }
                }
            }
        }

        // V15 Issue #10 structural token-ID handling: ONLY exact think-close token at a valid column-0 close boundary
        // followed by `\n\n` (official Qwen3.8 `\n</think>\n\n`) closes thinking; literal quoted/fenced/mid-line/
        // single-newline `</think>` tokens stay verbatim as literal "</think>" in reasoning_content!
        if (tok == think_close_tok and req.in_thinking) {
            tok_mod.Tokenizer.drainRawBytesToUtf8(&req.pending_raw, &req.decoded_text, true) catch {};
            if (!shouldAllowThinkClose(req)) {
                req.gen_ids.append(tok) catch {
                    req.done = true;
                    return true;
                };
                req.think_tokens += 1;
                updateRepLoop16(req);
                req.decoded_text.appendSlice("</think>") catch {
                    req.done = true;
                    return true;
                };
                if (self.flushEmittedDelta(req, true)) {
                    req.finish_reason = "stop";
                    req.done = true;
                    return true;
                }
                if (req.gen_ids.items.len >= req.n_gen) {
                    req.finish_reason = "length";
                    req.done = true;
                    return true;
                }
                return false;
            }
            // Hold candidate close for 1 token to verify Qwen3.8's `\n\n` separator (except tiny n_gen < 32
            // or active tool-grammar / async-grammar requests, which MUST commit immediately so grammar constrains the
            // very next token instead of letting prose like `</think>I'll...` revert back into thinking!).
            if (req.think_guard_enabled and req.n_gen >= 32 and req.tool_grammar == null and !req.async_grammar_wanted and !(req.rep_loop_count >= 12 and req.think_tokens >= 64)) {
                req.gen_ids.append(tok) catch {
                    req.done = true;
                    return true;
                };
                req.pending_think_close = .saw_close;
                if (req.gen_ids.items.len >= req.n_gen) {
                    req.finish_reason = "length";
                    req.done = true;
                    return true;
                }
                return false;
            }
            req.gen_ids.append(tok) catch {
                req.done = true;
                return true;
            };
            self.commitThinkClose(req, false);
            if (req.gen_ids.items.len >= req.n_gen) {
                req.finish_reason = "length";
                req.done = true;
                return true;
            }
            return false;
        }
        if (tok == think_open_tok and !req.in_thinking and !req.started_in_think and !req.thinking_disabled and req.emitted_text.items.len == 0 and req.think_open_byte_pos == null) {
            self.flushCoalescedDelta(req);
            req.gen_ids.append(tok) catch {
                req.done = true;
                return true;
            };
            req.in_thinking = true;
            req.think_open_byte_pos = 0;
            req.think_tokens = 0;
            req.event_q.push(.think_open);
            if (req.gen_ids.items.len >= req.n_gen) {
                req.finish_reason = "length";
                req.done = true;
                return true;
            }
            return false;
        }

        // GCPU Upgrade #4 (Token-ID-Native Tool-Call Shield): genuine special `tool_call_open` /
        // `tool_call_close` token IDs outside `<think>` emit dedicated control events instead of
        // text `<tool_call>` tags, making SSE streaming immune to subword tool-call spoofing!
        if (req.is_chat and !req.in_thinking and self.tool_ids.hasToolCallTokens()) {
            const is_tc_open = (tok == self.tool_ids.tool_call_open.?);
            const is_tc_close = (tok == self.tool_ids.tool_call_close.?);
            if (is_tc_open or is_tc_close) {
                tok_mod.Tokenizer.drainRawBytesToUtf8(&req.pending_raw, &req.decoded_text, true) catch {};
                const pre_stop_hit = self.flushEmittedDelta(req, false);
                self.flushCoalescedDelta(req);
                const tag_stop_hit = req.stops.len > 0 and
                    stopSliceMatchesTag(req.stops, if (is_tc_open) "<tool_call>" else "</tool_call>");
                req.gen_ids.append(tok) catch {
                    req.done = true;
                    return true;
                };
                if (!just_committed_think_close) {
                    if (req.tool_grammar) |*g| {
                        if (g.isActive()) _ = g.advanceToken(&self.vocab_grammar_idx, tok);
                    }
                    if (req.pending_async_eval) |*ev| {
                        const vocab = self.ensureTokenVocabView();
                        _ = ev.advanceCommitted(vocab, tok) catch {};
                    } else if (req.async_grammar_host_eval) |*ev| {
                        const vocab = self.ensureTokenVocabView();
                        _ = ev.advanceCommitted(vocab, tok) catch {};
                    }
                }
                if (is_tc_open) {
                    if (!pre_stop_hit and !tag_stop_hit) {
                        req.in_tool_call = true;
                        req.event_q.push(.tool_call_open);
                    }
                } else {
                    const was_in_tc = req.in_tool_call;
                    req.in_tool_call = false;
                    if (!pre_stop_hit and was_in_tc) req.event_q.push(.tool_call_close);
                }
                req.content_tokens += 1;
                updateContentRepLoop16(req);
                if (pre_stop_hit or tag_stop_hit) {
                    req.finish_reason = "stop";
                    req.done = true;
                    return true;
                }
                if (req.gen_ids.items.len >= req.n_gen) {
                    req.finish_reason = "length";
                    req.done = true;
                    return true;
                }
                return false;
            }
        }

        req.gen_ids.append(tok) catch {
            self.flushCoalescedDelta(req);
            req.done = true;
            return true;
        };
        var non_shielded_tc_open = false;
        var non_shielded_tc_close = false;
        if (req.in_thinking) {
            req.think_tokens += 1;
            updateRepLoop16(req);
        } else {
            if (!just_committed_think_close) {
                if (req.tool_grammar) |*g| {
                    if (g.isActive()) _ = g.advanceToken(&self.vocab_grammar_idx, tok);
                }
                if (req.pending_async_eval) |*ev| {
                    const vocab = self.ensureTokenVocabView();
                    _ = ev.advanceCommitted(vocab, tok) catch {};
                } else if (req.async_grammar_host_eval) |*ev| {
                    const vocab = self.ensureTokenVocabView();
                    _ = ev.advanceCommitted(vocab, tok) catch {};
                }
            }
            if (req.is_chat) {
                if (self.vocab_grammar_idx.tok_tool_call_open >= 0 and tok == self.vocab_grammar_idx.tok_tool_call_open) {
                    req.in_tool_call = true;
                    non_shielded_tc_open = true;
                } else if (self.vocab_grammar_idx.tok_tool_call_close >= 0 and tok == self.vocab_grammar_idx.tok_tool_call_close) {
                    req.in_tool_call = false;
                    non_shielded_tc_close = true;
                }
            }
            req.content_tokens += 1;
            updateContentRepLoop16(req);
        }
        if (non_shielded_tc_open) self.flushCoalescedDelta(req);
        // O(1) incremental ByteLevel UTF-8 detokenization (no O(N^2) full-sequence re-decode!)
        // Preserve `<tool_call>` / `</tool_call>` structural tags for chat requests even when tokenizer.json marks them special=true.
        const keep_special_tool_tag = req.is_chat and
            ((self.vocab_grammar_idx.tok_tool_call_open >= 0 and tok == self.vocab_grammar_idx.tok_tool_call_open) or
            (self.vocab_grammar_idx.tok_tool_call_close >= 0 and tok == self.vocab_grammar_idx.tok_tool_call_close));
        self.tokenizer.appendTokenRawBytes(tok, !keep_special_tool_tag, &req.pending_raw) catch {
            self.flushCoalescedDelta(req);
            req.done = true;
            return true;
        };
        tok_mod.Tokenizer.drainRawBytesToUtf8(&req.pending_raw, &req.decoded_text, false) catch {
            self.flushCoalescedDelta(req);
            req.done = true;
            return true;
        };
        if (req.in_thinking and req.think_converge and !req.think_converged and req.think_tokens >= 1024 and (req.think_tokens & 15) == 0) {
            const dtext = req.decoded_text.items;
            const tstart = @min(req.think_open_byte_pos orelse 0, dtext.len);
            if (hasConvergedInThink(dtext[tstart..], req.think_tokens)) {
                req.think_converged = true;
            }
        }

        var stop_hit = false;
        if (req.stops.len == 0) {
            if (req.decoded_text.items.len > req.emitted_text.items.len) {
                const delta = req.decoded_text.items[req.emitted_text.items.len..];
                req.emitted_text.appendSlice(delta) catch {};
                if (!req.coalesce_deltas) self.flushCoalescedDelta(req);
            }
        } else {
            const tr = trimStopSequences(req.decoded_text.items, req.stops);
            stop_hit = tr.hit;
            const safe_slice = if (tr.hit) tr.slice else trimStopPrefixHoldback(tr.slice, req.stops);
            if (safe_slice.len > req.emitted_text.items.len) {
                const delta = safe_slice[req.emitted_text.items.len..];
                if (delta.len > 0) {
                    req.emitted_text.appendSlice(delta) catch {};
                    if (!req.coalesce_deltas) self.flushCoalescedDelta(req);
                }
            }
        }
        if (non_shielded_tc_close) self.flushCoalescedDelta(req);
        if (stop_hit) {
            self.flushCoalescedDelta(req);
            req.finish_reason = "stop";
            req.done = true;
            return true;
        }
        if (shouldHaltContentRepLoop(req)) {
            tok_mod.Tokenizer.drainRawBytesToUtf8(&req.pending_raw, &req.decoded_text, true) catch {};
            _ = self.flushEmittedDelta(req, false);
            self.flushCoalescedDelta(req);
            std.debug.print(
                "[STRATA-REP-GUARD] content repetition loop detected at content_tokens={d} total_gen={d}; halting cleanly\n",
                .{ req.content_tokens, req.gen_ids.items.len },
            );
            req.finish_reason = "stop";
            req.done = true;
            return true;
        }
        if (req.gen_ids.items.len >= req.n_gen) {
            self.flushCoalescedDelta(req);
            req.finish_reason = "length";
            req.done = true;
            return true;
        }
        return false;
    }

    fn finishRequest(self: *NeuTRServingEngine, req: *GenRequest, unsafe_total: f64) void {
        const branch_cancelled = self.branch_mgr.isSlotCancelled(req.slot_id);
        if (req.cancelled.load(.acquire) and !branch_cancelled) return;
        if (branch_cancelled) req.finish_reason = "cancelled";
        tok_mod.Tokenizer.drainRawBytesToUtf8(&req.pending_raw, &req.decoded_text, true) catch {};
        if (req.in_thinking and req.pending_think_close != .none) {
            if (req.pending_think_close == .saw_close) {
                req.decoded_text.appendSlice("</think>") catch {};
            } else if (req.pending_think_close == .saw_close_nl1) {
                req.decoded_text.appendSlice("</think>\n") catch {};
            }
            req.pending_think_close = .none;
        }
        if (req.stops.len == 0) {
            if (req.decoded_text.items.len > req.emitted_text.items.len) {
                const rem = req.decoded_text.items[req.emitted_text.items.len..];
                req.emitted_text.appendSlice(rem) catch {};
            }
        } else {
            const tr = trimStopSequences(req.decoded_text.items, req.stops);
            if (tr.slice.len > req.emitted_text.items.len) {
                const rem = tr.slice[req.emitted_text.items.len..];
                req.emitted_text.appendSlice(rem) catch {};
            }
        }
        req.coalesce_deltas = false;
        self.flushCoalescedDelta(req);
        const now_ns = std.time.nanoTimestamp();
        const dec_ms: f64 = if (req.decode_t0_ns > 0)
            @as(f64, @floatFromInt(now_ns - req.decode_t0_ns)) / 1_000_000.0
        else
            0.0;
        const n_comp = req.gen_ids.items.len;
        // Self-evict throwaway short-stop forks on long prompts (e.g. Claude Code's periodic
        // +157-token progress-summary calls with 6-20 output tokens) so they never occupy
        // host RAM or evict active agent conversations.
        // Wave 12 (#6a): NEVER self-evict when `req.force_prefix_save` is set (X-Strata-Cache-Prefix: 1 or agent_id)!
        if (shouldSelfEvictShortTurnPrefix(
            req.saved_prefix_snap_id,
            req.force_prefix_save,
            req.prompt_tokens.len,
            req.prefix_cached_tokens,
            n_comp,
            req.finish_reason,
        )) {
            if (self.prefix_cache.evictBySnapId(req.saved_prefix_snap_id)) {
                self.status_mu.lock();
                self.cached_pc_stats = self.prefix_cache.stats();
                self.status_mu.unlock();
            }
            req.saved_prefix_snap_id = 0;
        }
        // GCPU Upgrade #2: Automatically park matching prefix snapshot in AgentParkRegistry when `park: true`
        if (!branch_cancelled and req.park_on_finish) {
            if (req.session_id) |sid| {
                const target_snap: i32 = if (req.saved_prefix_snap_id > 0)
                    req.saved_prefix_snap_id
                else
                    req.matched_prefix_snap_id;
                if (target_snap > 0) {
                    if (self.prefix_cache.findEntryBySnapId(target_snap)) |entry| {
                        _ = self.park_registry.parkTokens(sid, @intCast(entry.snap_id), entry.tokens, req.park_ttl_ms) catch {};
                    }
                }
            }
        }
        const eff_pf_u: usize = if (req.prompt_tokens.len > req.prefix_cached_tokens)
            req.prompt_tokens.len - req.prefix_cached_tokens
        else
            0;
        const eff_pf: f64 = @floatFromInt(eff_pf_u);
        const dec_toks: f64 = @floatFromInt(if (n_comp > 1) n_comp - 1 else n_comp);
        const full_copy = self.allocator.dupe(u8, req.emitted_text.items) catch return;
        const tids_copy: ?[]i32 = if (req.return_token_ids or req.is_chat)
            (self.allocator.dupe(i32, req.gen_ids.items) catch null)
        else
            null;
        req.event_q.push(.{ .done = .{
            .full_text = full_copy,
            .finish_reason = req.finish_reason,
            .prompt_tokens = req.prompt_tokens.len,
            .prefix_cached_tokens = req.prefix_cached_tokens,
            .completion_tokens = n_comp,
            .reasoning_tokens = @min(req.think_tokens, n_comp),
            .prefill_ms = req.prefill_ms,
            .decode_ms = dec_ms,
            .prefill_tok_s = if (eff_pf_u > 0) eff_pf * 1000.0 / @max(req.prefill_ms, 1e-3) else 0.0,
            .decode_tok_s = if (n_comp > 0) dec_toks * 1000.0 / @max(dec_ms, 1e-3) else 0.0,
            .unsafe_excess_total = unsafe_total,
            .spec_used = req.spec_used,
            .batch_used = req.batch_used,
            .devloop_used = req.devloop_used,
            .photon_used = req.photon_used,
            .loop_passes = req.loop_passes,
            .loop_cd_omega = req.loop_cd_omega,
            .ponder_on_fork = req.ponder_used,
            .moe_mode = req.served_moe_mode,
            .hotswap_ms = req.hotswap_ms,
            .queue_wait_ms = req.queue_wait_ms,
            .started_in_think = req.started_in_think,
            .think_open_byte_pos = req.think_open_byte_pos,
            .think_close_byte_pos = req.think_close_byte_pos,
            .token_ids = tids_copy,
        } });
    }

    fn pushError(self: *NeuTRServingEngine, req: *GenRequest, err: anyerror) void {
        if (req.cancelled.load(.acquire)) return;
        const msg = std.fmt.allocPrint(self.allocator, "{s}", .{@errorName(err)}) catch return;
        req.event_q.push(.{ .err = msg });
    }

    fn findSystemPromptBoundary(self: *const NeuTRServingEngine, toks: []const i32) ?usize {
        const im_end = self.tokenizer.im_end_token_id orelse return null;
        if (toks.len < 64) return null;
        for (toks, 0..) |tid, idx| {
            if (tid == im_end) {
                var sys_end = idx + 1;
                if (sys_end + 16 < toks.len) {
                    const one = self.tokenizer.decode(self.allocator, toks[sys_end .. sys_end + 1], false) catch null;
                    if (one) |s| {
                        defer self.allocator.free(s);
                        if (std.mem.eql(u8, s, "\n")) sys_end += 1;
                    }
                }
                if (sys_end >= 32 and sys_end + 16 <= toks.len) return sys_end;
                return null;
            }
        }
        return null;
    }

    /// Returns the token index immediately BEFORE Qwen3.8/Qwen4's trailing chat generation-prompt
    /// `<think>...` opener (`<think>\n` = [248068, 198], or `<think>\n\n</think>\n\n` = [248068, 271, 248069, 271]).
    /// Checkpointing the full-conversation prefix cache here (right after `<|im_start|>assistant\n`)
    /// prevents the 1-token BPE newline-merge mismatch (`198` `\n` vs `271` `\n\n`) when Turn 2 renders
    /// Turn 1 with empty reasoning (`<think>\n\n</think>\n\n`), giving ~99.9% cache hits on multi-turn
    /// thinking conversations!
    pub fn findChatGenPromptPrefixEnd(toks: []const i32) ?usize {
        // Common case (Qwen3.8 enable_thinking=true): ends with `<think>` (248068) + `\n` (198)
        if (toks.len >= 34 and toks[toks.len - 2] == THINK_OPEN_TOK and toks[toks.len - 1] == 198) {
            return toks.len - 2;
        }
        // Native Qwen4 thinking-off: ends with tight `<think>` (248068) + `</think>` (248069)
        if (toks.len >= 34 and toks[toks.len - 2] == THINK_OPEN_TOK and toks[toks.len - 1] == THINK_CLOSE_TOK) {
            return toks.len - 2;
        }
        // Native Qwen4 thinking-on: ends with tight `<think>` (248068)
        if (toks.len >= 33 and toks[toks.len - 1] == THINK_OPEN_TOK) {
            return toks.len - 1;
        }
        // Thinking disabled: ends with `<think>` (248068) + `\n\n` (271) + `</think>` (248069) + `\n\n` (271)
        if (toks.len >= 36 and
            toks[toks.len - 4] == THINK_OPEN_TOK and
            toks[toks.len - 3] == 271 and
            toks[toks.len - 2] == THINK_CLOSE_TOK and
            toks[toks.len - 1] == 271)
        {
            return toks.len - 4;
        }
        // Fallback single-newline tokenization of `<think>\n\n</think>\n\n`
        if (toks.len >= 38 and
            toks[toks.len - 6] == THINK_OPEN_TOK and
            toks[toks.len - 5] == 198 and
            toks[toks.len - 4] == 198 and
            toks[toks.len - 3] == THINK_CLOSE_TOK and
            toks[toks.len - 2] == 198 and
            toks[toks.len - 1] == 198)
        {
            return toks.len - 6;
        }
        return null;
    }

    /// Wave 12 (#6a): Pure guard deciding whether a short-turn prompt (`n_gen <= 24`, `prompt_len >= 2048`)
    /// should skip prefix checkpointing. Returns `false` whenever `force_prefix_save` is true
    /// (`X-Strata-Cache-Prefix: 1`, `X-Strata-Export-State: 1`, or `agent_id` sessions).
    pub fn shouldSkipThrowawayPrefixSave(force_prefix_save: bool, prompt_len: usize, max_gen: usize) bool {
        return !force_prefix_save and prompt_len >= 2048 and max_gen <= 24;
    }

    /// Wave 12 (#6a): Pure guard deciding whether `finishRequest` should self-evict a newly saved
    /// short-turn prefix snapshot. Strictly returns `false` when `force_prefix_save` is true so
    /// multi-agent short tool calls (`8-24` tokens) preserve ~90%+ KV prefix cache hits, AND
    /// strictly returns `false` for cold roots or large new prefills (`delta > 1024` tokens) so a
    /// concise ack reply (e.g. `"Acknowledged."` at 4 tokens) never throws away a 25s root prefill!
    pub fn shouldSelfEvictShortTurnPrefix(
        saved_snap_id: i32,
        force_prefix_save: bool,
        prompt_len: usize,
        prefix_cached_tokens: usize,
        n_comp: usize,
        finish_reason: []const u8,
    ) bool {
        const is_small_fork = prefix_cached_tokens >= 2048 and
            prompt_len > prefix_cached_tokens and
            (prompt_len - prefix_cached_tokens) <= 1024;
        return saved_snap_id > 0 and
            !force_prefix_save and
            prompt_len >= 2048 and
            is_small_fork and
            n_comp <= 24 and
            std.mem.eql(u8, finish_reason, "stop");
    }

    /// Pure eligibility gate for `computeFullPrefixSaveBoundary` (mirrors `force_prefix_save` semantics).
    pub fn shouldComputeFullPrefixSaveBoundary(
        force_prefix_save: bool,
        n_gen: usize,
        prompt_len: usize,
        prefix_seen_repeat: bool,
        has_vision: bool,
        prefix_cached_tokens: usize,
        target: usize,
        start_pos: usize,
    ) bool {
        if (n_gen <= 1) return false;
        if (shouldSkipThrowawayPrefixSave(force_prefix_save, prompt_len, n_gen)) return false;
        if (!force_prefix_save and !prefix_seen_repeat and !has_vision and prompt_len < 2048) return false;
        if (target <= start_pos or target >= prompt_len) return false;
        if (!force_prefix_save and prefix_cached_tokens >= 2048 and target > prefix_cached_tokens and (target - prefix_cached_tokens) < 256) return false;
        return true;
    }

    fn computeFullPrefixSaveBoundary(self: *NeuTRServingEngine, req: *const GenRequest, start_pos: usize) usize {
        if (req.prefill_only or req.cancelled.load(.acquire)) return 0;
        const toks = req.prompt_tokens;
        const target = findChatGenPromptPrefixEnd(toks) orelse return 0;
        if (!shouldComputeFullPrefixSaveBoundary(
            req.force_prefix_save,
            req.n_gen,
            toks.len,
            req.prefix_seen_repeat,
            req.hasVision(),
            req.prefix_cached_tokens,
            target,
            start_pos,
        )) return 0;
        const max_ctx: usize = @intCast(self.model_cfg.max_context);
        if (self.prefix_cache.max_entries < 1 or target < self.prefix_cache.min_prefix_tokens or target + 2 >= max_ctx) return 0;
        if (self.prefix_cache.hasKeyVis(toks[0..target], req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) return 0;
        return target;
    }

    fn buildSinglePrefixOpts(self: *const NeuTRServingEngine, req: *const GenRequest) PutPrefixOpts {
        const cached_am: i32 = if (self.lib.strata_get_cached_argmax) |am_fn|
            am_fn(self.eng_handle)
        else
            -1;
        const has_lh: bool = (self.lib.strata_resume_lm_head != null) or (cached_am >= 0);
        return .{
            .has_last_hidden = has_lh,
            .cached_argmax_tok = cached_am,
            .ephemeral = req.ephemeral_prefix,
            .tag_hash = req.prefix_tag_hash,
        };
    }

    fn savePrefixAtBoundary(self: *NeuTRServingEngine, req: *GenRequest, pos: usize) void {
        if (req.cancelled.load(.acquire)) return;
        const toks = req.prompt_tokens;
        if (pos == 0 or pos > toks.len) return;
        self.maybeEnqueueDiskPrefixSave(req, -1, pos);
        if (self.prefix_cache.hasKeyVis(toks[0..pos], req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) return;
        const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(pos));
        const popts = self.buildSinglePrefixOpts(req);
        if (self.prefix_cache.putVisEx(toks[0..pos], snap, false, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans, popts)) {
            req.saved_prefix_snap_id = snap;
            self.noteSessionSnap(req, snap);
        }
    }

    fn resumeExactHitFirstToken(self: *NeuTRServingEngine, req: *GenRequest, logits_buf: ?[]f32) ?i32 {
        // Tier A: unconstrained greedy + cached argmax -> 0 transformer layers + 0 LM-head!
        if (!needsHostGuardLogits(req) and req.exact_cached_argmax >= 0) {
            return req.exact_cached_argmax;
        }
        // Tier B: 0 transformer layers + 1-row LM-head from cached d_single_last_res_hc!
        if (self.lib.strata_resume_lm_head) |res_fn| {
            const lptr: ?[*]f32 = if (logits_buf) |lb| lb.ptr else null;
            const tok = res_fn(self.eng_handle, lptr);
            if (tok >= 0) return tok;
        }
        return null;
    }

    fn finishPrefillOnly(self: *NeuTRServingEngine, req: *GenRequest, did_prefill: bool) void {
        const unsafe_tot = self.auditTelemetry() catch |err| {
            self.pushError(req, err);
            return;
        };
        if (did_prefill and !req.cancelled.load(.acquire)) {
            self.maybeSaveFullPrefix(req);
        }
        req.prefilling = false;
        req.decode_t0_ns = 0;
        req.finish_reason = "prefill_only";
        req.done = true;
        self.finishRequest(req, unsafe_tot);
        if (req.slot_id >= 0) {
            self.releaseSingleSeq();
        }
    }

    fn noteAdmitted(self: *const NeuTRServingEngine, req: *GenRequest, now_ns: i128) void {
        req.served_moe_mode = self.current_moe_mode;
        if (req.submitted_ns > 0 and now_ns >= req.submitted_ns) {
            req.queue_wait_ms = @as(f64, @floatFromInt(now_ns - req.submitted_ns)) / 1_000_000.0;
        }
        if (!req.cancelled.load(.acquire)) {
            req.event_q.push(.admitted);
        }
    }

    fn prefillVisionRange(
        self: *NeuTRServingEngine,
        req: *GenRequest,
        start_pos: usize,
        end_pos: usize,
        logits_buf: ?[]f32,
    ) !i32 {
        const fn_enc = self.lib.strata_vision_encode_image orelse return error.VisionNotLoaded;
        const fn_pfv = self.lib.strata_prefill_vision orelse return error.VisionNotLoaded;
        const H: usize = @intCast(self.model_cfg.hidden);
        const delta = req.prompt_tokens[start_pos..end_pos];

        // Encode ONLY images overlapping [start_pos, end_pos) — Turn 2 prefix cache hits skip Turn 1 ViT!
        var enc_embeds = std.ArrayList(f32).init(self.allocator);
        defer enc_embeds.deinit();
        var enc_idx = std.ArrayList(i32).init(self.allocator);
        defer enc_idx.deinit();

        for (req.vis_spans, 0..) |sp, img_i| {
            if (sp.end_tok <= start_pos or sp.start_tok >= end_pos) continue;
            if (img_i >= req.vis_images.len) return error.VisionEncodeFailed;
            const img = req.vis_images[img_i];
            const tmp_out = try self.allocator.alloc(f32, img.n_merged * H);
            defer self.allocator.free(tmp_out);
            const grid_t_u: usize = @intCast(img.grid.t);
            const patches_per_t: usize = @as(usize, @intCast(img.grid.h)) * @as(usize, @intCast(img.grid.w));
            if (patches_per_t == 0 or patches_per_t > 65536) return error.VisionEncodeFailed;
            if (grid_t_u * patches_per_t <= 65536) {
                const nm = fn_enc(self.eng_handle, img.patches.ptr, img.grid.t, img.grid.h, img.grid.w, tmp_out.ptr);
                if (nm != @as(i32, @intCast(img.n_merged))) return error.VisionEncodeFailed;
            } else {
                // ViT attention is strictly per temporal slice (seg_len = grid_h * grid_w);
                // chunk along `grid_t` when total patches exceed ViT's 65536-patch scratch cap.
                const max_t_chunk: usize = @max(@as(usize, 1), @divFloor(@as(usize, 65536), patches_per_t));
                const merged_per_t: usize = @divExact(img.n_merged, grid_t_u);
                var t_off: usize = 0;
                while (t_off < grid_t_u) {
                    const t_chunk = @min(max_t_chunk, grid_t_u - t_off);
                    const patch_off = t_off * patches_per_t * img.patch_dim;
                    const out_off = t_off * merged_per_t * H;
                    const nm = fn_enc(
                        self.eng_handle,
                        img.patches[patch_off..].ptr,
                        @intCast(t_chunk),
                        img.grid.h,
                        img.grid.w,
                        tmp_out[out_off..].ptr,
                    );
                    if (nm != @as(i32, @intCast(t_chunk * merged_per_t))) return error.VisionEncodeFailed;
                    t_off += t_chunk;
                }
            }
            for (0..img.n_merged) |k| {
                const global_tok = sp.start_tok + k;
                if (global_tok >= start_pos and global_tok < end_pos) {
                    try enc_idx.append(@intCast(global_tok - start_pos));
                    try enc_embeds.appendSlice(tmp_out[k * H .. (k + 1) * H]);
                }
            }
        }

        const want_logits: i32 = if (logits_buf != null) 1 else 0;
        const lptr: ?[*]f32 = if (logits_buf) |lb| lb.ptr else null;
        const mp_ptr: ?[*]const i32 = if (req.mrope_pos3.len >= end_pos * 3) req.mrope_pos3[start_pos * 3 ..].ptr else null;
        const ve_ptr: ?[*]const f32 = if (enc_idx.items.len > 0) enc_embeds.items.ptr else null;
        const vi_ptr: ?[*]const i32 = if (enc_idx.items.len > 0) enc_idx.items.ptr else null;

        const first_tok = fn_pfv(
            self.eng_handle,
            delta.ptr,
            @intCast(delta.len),
            @intCast(start_pos),
            mp_ptr,
            req.rope_delta,
            ve_ptr,
            vi_ptr,
            @intCast(enc_idx.items.len),
            want_logits,
            lptr,
        );
        if (first_tok < 0) return error.VisionPrefillFailed;
        // Free CPU patch buffers once prefill finishes to reclaim host RAM promptly
        if (end_pos == req.prompt_tokens.len and req.vis_images.len > 0) {
            for (req.vis_images) |*vi| vi.deinit(self.allocator);
            self.allocator.free(req.vis_images);
            req.vis_images = &.{};
        }
        return first_tok;
    }

    fn emitPrefixMiss(self: *NeuTRServingEngine, req: *GenRequest, info: http_common.PrefixMissInfo) void {
        _ = self;
        req.done = true;
        if (!req.cancelled.load(.acquire)) {
            req.event_q.push(.{ .prefix_miss = info });
        }
    }

    fn peekDiskStrictPrefixLen(
        self: *const NeuTRServingEngine,
        toks: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
    ) usize {
        const dpc = self.disk_prefix_cache orelse return 0;
        if (self.lib.strata_slot_import_prefix_state == null or toks.len < 2) return 0;
        dpc.mu.lock();
        defer dpc.mu.unlock();
        var best_len: usize = 0;
        for (dpc.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (klen >= toks.len or klen <= best_len) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (std.mem.eql(i32, toks[0..klen], e.tokens)) {
                best_len = klen;
            }
        }
        return best_len;
    }

    fn checkExactPrefixPreAdmit(self: *const NeuTRServingEngine, req: *const GenRequest) ?http_common.PrefixMissInfo {
        if (!req.exact_prefix_opts.isEnforced()) return null;
        const toks = req.prompt_tokens;
        const can_tier_b = (self.lib.strata_resume_lm_head != null);
        const can_tier_a = !needsHostGuardLogits(req);
        const allow_exact = req.prefill_only or can_tier_b or can_tier_a;

        const ram_hit = self.prefix_cache.peekLongestPrefixVis(
            toks,
            req.yarn_tier,
            req.loop_passes,
            req.loop_cd_key,
            req.vis_spans,
            allow_exact,
            req.prefill_only,
            can_tier_b,
            can_tier_a,
        );
        const ram_len: usize = if (ram_hit) |h| h.prefix_len else 0;
        const disk_len: usize = if (ram_len < toks.len)
            self.peekDiskStrictPrefixLen(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)
        else
            0;
        const best_len: usize = @max(ram_len, disk_len);

        if (req.exact_prefix_opts.parent_prefix_hash != 0) {
            const parent = self.prefix_cache.findEntryByTagHash(
                req.exact_prefix_opts.parent_prefix_hash,
                req.yarn_tier,
                req.loop_passes,
                req.loop_cd_key,
                req.vis_spans,
            ) orelse {
                return .{
                    .matched_tokens = best_len,
                    .required_tokens = req.exact_prefix_opts.require_exact_prefix_tokens orelse 0,
                    .prompt_tokens = toks.len,
                    .parent_not_found = true,
                };
            };
            const req_k: usize = if (req.exact_prefix_opts.require_exact_prefix_tokens) |k|
                @max(parent.tokens.len, k)
            else
                parent.tokens.len;
            const prefix_matches = toks.len >= parent.tokens.len and
                std.mem.eql(i32, toks[0..parent.tokens.len], parent.tokens);
            if (!prefix_matches or best_len < req_k) {
                const exact_no_res = prefix_matches and req_k == toks.len and
                    self.prefix_cache.hasExactEntryWithoutResumeVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans, can_tier_b, can_tier_a);
                return .{
                    .matched_tokens = if (exact_no_res) toks.len else best_len,
                    .required_tokens = req_k,
                    .prompt_tokens = toks.len,
                    .exact_resume_unavailable = exact_no_res,
                };
            }
            return null;
        }

        if (req.exact_prefix_opts.require_exact_prefix_tokens) |k_req| {
            if (best_len < k_req) {
                const exact_no_res = (k_req == toks.len) and
                    self.prefix_cache.hasExactEntryWithoutResumeVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans, can_tier_b, can_tier_a);
                return .{
                    .matched_tokens = if (exact_no_res) toks.len else best_len,
                    .required_tokens = k_req,
                    .prompt_tokens = toks.len,
                    .exact_resume_unavailable = exact_no_res,
                };
            }
            return null;
        }

        if (ram_hit) |h| {
            if (h.is_exact and h.prefix_len == toks.len) return null;
        }
        const exact_no_res = self.prefix_cache.hasExactEntryWithoutResumeVis(
            toks,
            req.yarn_tier,
            req.loop_passes,
            req.loop_cd_key,
            req.vis_spans,
            can_tier_b,
            can_tier_a,
        );
        return .{
            .matched_tokens = if (exact_no_res) toks.len else best_len,
            .required_tokens = toks.len,
            .prompt_tokens = toks.len,
            .exact_resume_unavailable = exact_no_res,
        };
    }

    fn verifyRestoredExactPrefix(
        self: *const NeuTRServingEngine,
        req: *const GenRequest,
        restored_len: usize,
    ) ?http_common.PrefixMissInfo {
        if (!req.exact_prefix_opts.isEnforced()) return null;
        const toks = req.prompt_tokens;
        if (req.exact_prefix_opts.parent_prefix_hash != 0) {
            const parent = self.prefix_cache.findEntryByTagHash(
                req.exact_prefix_opts.parent_prefix_hash,
                req.yarn_tier,
                req.loop_passes,
                req.loop_cd_key,
                req.vis_spans,
            ) orelse {
                return .{
                    .matched_tokens = restored_len,
                    .required_tokens = req.exact_prefix_opts.require_exact_prefix_tokens orelse 0,
                    .prompt_tokens = toks.len,
                    .parent_not_found = true,
                };
            };
            const req_k: usize = if (req.exact_prefix_opts.require_exact_prefix_tokens) |k|
                @max(parent.tokens.len, k)
            else
                parent.tokens.len;
            if (toks.len < parent.tokens.len or
                !std.mem.eql(i32, toks[0..parent.tokens.len], parent.tokens) or
                restored_len < req_k)
            {
                return .{
                    .matched_tokens = restored_len,
                    .required_tokens = req_k,
                    .prompt_tokens = toks.len,
                };
            }
            return null;
        }
        if (req.exact_prefix_opts.require_exact_prefix_tokens) |k_req| {
            if (restored_len < k_req) {
                return .{
                    .matched_tokens = restored_len,
                    .required_tokens = k_req,
                    .prompt_tokens = toks.len,
                };
            }
            return null;
        }
        if (restored_len != toks.len or !req.exact_prefix_hit) {
            return .{
                .matched_tokens = restored_len,
                .required_tokens = toks.len,
                .prompt_tokens = toks.len,
            };
        }
        return null;
    }

    fn prefillWithPrefixCache(self: *NeuTRServingEngine, req: *GenRequest, logits_buf: ?[]f32) !i32 {
        const toks = req.prompt_tokens;
        const t0 = std.time.nanoTimestamp();
        const enforced = req.exact_prefix_opts.isEnforced();
        if (enforced) {
            if (self.checkExactPrefixPreAdmit(req)) |miss| {
                self.emitPrefixMiss(req, miss);
                return error.PrefixCacheMiss;
            }
        } else {
            self.noteAdmitted(req, t0);
        }
        var start_pos: usize = self.tryRestorePrefixFromRamOrDisk(req, toks, req.vis_spans);
        if (enforced) {
            if (self.verifyRestoredExactPrefix(req, start_pos)) |miss| {
                self.lib.strata_reset(self.eng_handle);
                req.prefix_cached_tokens = 0;
                req.exact_prefix_hit = false;
                self.emitPrefixMiss(req, miss);
                return error.PrefixCacheMiss;
            }
        }
        if (self.lib.strata_set_single_loop_passes) |slp_fn| {
            _ = slp_fn(self.eng_handle, @intCast(req.loop_passes));
        }
        if (self.lib.strata_set_single_loop_cd_omega) |scd_fn| {
            _ = scd_fn(self.eng_handle, req.loop_cd_omega);
        }
        if (self.lib.strata_set_single_yarn) |sy_fn| {
            _ = sy_fn(self.eng_handle, req.need_ctx);
        }
        self.publishOrbitalForSingleSeqIfSafe(req);

        // Exact-hit Zero-Layer Resume (`start_pos == toks.len`):
        if (start_pos == toks.len) {
            if (req.prefill_only) {
                if (enforced) self.noteAdmitted(req, t0);
                const t1_hit = std.time.nanoTimestamp();
                req.prefill_ms = @as(f64, @floatFromInt(t1_hit - t0)) / 1_000_000.0;
                return 0;
            }
            if (self.resumeExactHitFirstToken(req, logits_buf)) |res_tok| {
                if (enforced) self.noteAdmitted(req, t0);
                _ = try self.auditTelemetry();
                const t1_res = std.time.nanoTimestamp();
                req.prefill_ms = @as(f64, @floatFromInt(t1_res - t0)) / 1_000_000.0;
                return res_tok;
            }
            if (enforced) {
                self.lib.strata_reset(self.eng_handle);
                req.prefix_cached_tokens = 0;
                req.exact_prefix_hit = false;
                self.emitPrefixMiss(req, .{
                    .matched_tokens = toks.len,
                    .required_tokens = req.exact_prefix_opts.require_exact_prefix_tokens orelse toks.len,
                    .prompt_tokens = toks.len,
                    .exact_resume_unavailable = true,
                });
                return error.PrefixCacheMiss;
            }
            // Fallback if resume failed unexpectedly: reset single-seq and run normal prefill
            self.lib.strata_reset(self.eng_handle);
            req.prefix_cached_tokens = 0;
            req.exact_prefix_hit = false;
            start_pos = 0;
        }
        if (enforced) self.noteAdmitted(req, t0);

        if (start_pos == 0 and self.prefix_cache.max_entries >= 2) {
            if (self.findSystemPromptBoundary(toks)) |sys_end| {
                const sys_has_img = blk: {
                    for (req.vis_spans) |sp| {
                        if (sp.start_tok < sys_end) break :blk true;
                    }
                    break :blk false;
                };
                if (!sys_has_img and !self.prefix_cache.hasKeyVis(toks[0..sys_end], req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) {
                    _ = self.lib.strata_prefill(self.eng_handle, toks.ptr, @intCast(sys_end), 0, null);
                    _ = try self.auditTelemetry();
                    const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(sys_end));
                    _ = self.prefix_cache.putVis(toks[0..sys_end], snap, true, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans);
                    start_pos = sys_end;
                }
            }
        }

        const save_full = self.computeFullPrefixSaveBoundary(req, start_pos);
        if (save_full > start_pos and save_full < toks.len) {
            if (req.hasVision()) {
                _ = try self.prefillVisionRange(req, start_pos, save_full, null);
            } else {
                const pre_delta = toks[start_pos..save_full];
                _ = self.lib.strata_prefill(
                    self.eng_handle,
                    pre_delta.ptr,
                    @intCast(pre_delta.len),
                    @intCast(start_pos),
                    null,
                );
            }
            _ = try self.auditTelemetry();
            self.savePrefixAtBoundary(req, save_full);
            start_pos = save_full;
        }

        const eff_logits_buf: ?[]f32 = if (req.prefill_only) null else logits_buf;
        const first_tok = if (req.hasVision())
            try self.prefillVisionRange(req, start_pos, toks.len, eff_logits_buf)
        else blk: {
            const delta = toks[start_pos..];
            const lptr: ?[*]f32 = if (eff_logits_buf) |lb| lb.ptr else null;
            break :blk self.lib.strata_prefill(
                self.eng_handle,
                delta.ptr,
                @intCast(delta.len),
                @intCast(start_pos),
                lptr,
            );
        };
        _ = try self.auditTelemetry();

        const t1 = std.time.nanoTimestamp();
        req.prefill_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        const prefilled_toks = if (toks.len > req.prefix_cached_tokens) toks.len - req.prefix_cached_tokens else 0;
        if (prefilled_toks > 0) {
            self.recordCostPrefill(prefilled_toks, req.prefill_ms * 1_000.0, req.loop_passes);
        }
        return first_tok;
    }

    fn maybeSaveFullPrefix(self: *NeuTRServingEngine, req: *GenRequest) void {
        // Save full prefix snapshot when either:
        //  (a) the 64-token prefix was seen before (multi-turn / repeated system prompt), OR
        //  (b) prompt is >= 2048 tokens (long multi-turn agent conversation; avoids losing turn-1 65K+ prefill!), OR
        //  (c) multimodal vision prompt (avoids re-running FP32 ViT on Turn-2 follow-up!)
        // Skip 1-token TTFT probes (n_gen <= 1), cancelled requests, requests already checkpointed at
        // the clean pre-`<think>` boundary (saved_prefix_snap_id > 0 or already hit that boundary), and
        // tiny (<256 token) increments over an already-cached >=2048-token prefix.
        if ((!req.force_prefix_save and req.n_gen <= 1) or req.cancelled.load(.acquire) or req.saved_prefix_snap_id > 0) return;
        const toks = req.prompt_tokens;
        if (!req.force_prefix_save) {
            if (findChatGenPromptPrefixEnd(toks)) |clean_end| {
                if (req.prefix_cached_tokens >= clean_end) return;
            }
            if (!req.prefix_seen_repeat and !req.hasVision() and toks.len < 2048) return;
            if (req.prefix_cached_tokens >= 2048 and toks.len > req.prefix_cached_tokens and (toks.len - req.prefix_cached_tokens) < 256) return;
        }
        const max_ctx: usize = @intCast(self.model_cfg.max_context);
        if (toks.len + 2 < max_ctx) {
            self.maybeEnqueueDiskPrefixSave(req, -1, toks.len);
        }
        const min_need: usize = if (req.prefill_only) 1 else self.prefix_cache.min_prefix_tokens;
        if (self.prefix_cache.max_entries >= 1 and
            toks.len >= min_need and
            toks.len + 2 < max_ctx and
            !self.prefix_cache.hasKeyVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans))
        {
            const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(toks.len));
            const popts = self.buildSinglePrefixOpts(req);
            if (self.prefix_cache.putVisEx(toks, snap, false, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans, popts)) {
                req.saved_prefix_snap_id = snap;
                self.noteSessionSnap(req, snap);
            }
        }
    }

    fn maybeSaveSlotPrefix(self: *NeuTRServingEngine, req: *GenRequest) void {
        if ((!req.force_prefix_save and req.n_gen <= 1) or req.cancelled.load(.acquire) or req.slot_id < 0) return;
        const toks = req.prompt_tokens;
        const max_ctx: usize = @intCast(self.model_cfg.max_context);
        if (toks.len + 2 < max_ctx) {
            self.maybeEnqueueDiskPrefixSave(req, req.slot_id, toks.len);
        }
        const save_fn = self.lib.strata_slot_prefix_save orelse return;
        if (!req.force_prefix_save) {
            if (!req.prefix_seen_repeat and !req.hasVision() and toks.len < 2048) return;
            if (req.prefix_cached_tokens >= 2048 and toks.len > req.prefix_cached_tokens and (toks.len - req.prefix_cached_tokens) < 256) return;
        }
        if (self.prefix_cache.max_bytes > 0 and self.prefix_cache.estimateBytes(toks.len) > self.prefix_cache.max_bytes) return;
        if (self.prefix_cache.max_entries >= 1 and
            toks.len >= self.prefix_cache.min_prefix_tokens and
            toks.len + 2 < max_ctx and
            !self.prefix_cache.hasKeyVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans))
        {
            const snap = save_fn(self.eng_handle, req.slot_id, @intCast(toks.len));
            if (self.prefix_cache.putVisEx(toks, snap, false, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans, .{
                .ephemeral = req.ephemeral_prefix,
                .tag_hash = req.prefix_tag_hash,
            })) {
                req.saved_prefix_snap_id = snap;
                self.noteSessionSnap(req, snap);
            }
        }
    }

    const AdmitResult = enum {
        decoding,
        prefilling,
        finished,
    };

    fn finalizeAdmittedPrefill(
        self: *NeuTRServingEngine,
        req: *GenRequest,
        first_tok_in: i32,
        use_slot_pool: bool,
        scratch_logits: []f32,
    ) bool {
        var first_tok = first_tok_in;
        if (needsHostGuardLogits(req)) {
            first_tok = self.selectTokenFromLogits(req, scratch_logits) catch |err| {
                self.pushError(req, err);
                return false;
            };
        }
        const unsafe_tot = self.auditTelemetry() catch |err| {
            self.pushError(req, err);
            return false;
        };
        req.cur_tok = first_tok;
        req.pos = @intCast(req.prompt_tokens.len);
        req.prefilling = false;
        if (req.needs_sampling and req.repetition_penalty != 1.0) {
            req.seen_tokens.put(first_tok, {}) catch {};
        }
        // Save prefix snapshot & migrate single->slot BEFORE emitting token #1 so the client's
        // decode clock (first_chunk_ts -> last_chunk_ts) measures pure decode latency (no 100K KV
        // copy or prefix-save bubble inside decode!), and skip saving throwaway short probes
        // (n_gen <= 24 on >= 4K prompts) that finishRequest would immediately self-evict anyway.
        const skip_throwaway_save = shouldSkipThrowawayPrefixSave(req.force_prefix_save, req.prompt_tokens.len, req.n_gen);
        if (!req.cancelled.load(.acquire) and !skip_throwaway_save) {
            self.maybeSaveFullPrefix(req);
        }
        const will_finish_on_first =
            (!req.ignore_eos and self.isEos(first_tok)) or (req.n_gen <= 1) or req.cancelled.load(.acquire);
        if (!will_finish_on_first) {
            if (use_slot_pool) {
                if (req.slot_id < 0) {
                    req.slot_id = self.allocNextFreeSlot();
                }
                _ = self.lib.strata_single_to_slot(self.eng_handle, req.slot_id, req.pos);
                self.releaseSingleSeq();
                req.orbital_published_slot = -1;
                self.attachBranchIfRequested(req);
                req.batch_used = true;
            } else {
                req.slot_id = -1;
                req.orbital_published_slot = -1;
                self.publishOrbitalForSlot(req, 0);
                req.spec_used = req.want_spec;
            }
            self.grace_suffix.seedSlot(req.slot_id, req.prompt_tokens);
        }
        req.decode_t0_ns = std.time.nanoTimestamp();
        const finished = self.acceptToken(req, first_tok);
        if (finished or req.cancelled.load(.acquire)) {
            self.finishRequest(req, unsafe_tot);
            return false;
        }
        if (!req.in_thinking and req.pending_async_eval != null) {
            self.armAsyncGrammarForSlot(req);
        }
        return true;
    }

    fn finalizeAdmittedSlotPrefill(
        self: *NeuTRServingEngine,
        req: *GenRequest,
        first_tok_in: i32,
        logits_row: ?[]f32,
        unsafe_tot: f64,
    ) bool {
        var first_tok = first_tok_in;
        if (needsHostGuardLogits(req)) {
            const lb = logits_row orelse {
                self.pushError(req, error.InvalidLogitsBuffer);
                return false;
            };
            first_tok = self.selectTokenFromLogits(req, lb) catch |err| {
                self.pushError(req, err);
                return false;
            };
        }
        req.cur_tok = first_tok;
        req.pos = @intCast(req.prompt_tokens.len);
        req.prefilling = false;
        req.batch_used = true;
        if (req.needs_sampling and req.repetition_penalty != 1.0) {
            req.seen_tokens.put(first_tok, {}) catch {};
        }
        const skip_throwaway_slot_save = shouldSkipThrowawayPrefixSave(req.force_prefix_save, req.prompt_tokens.len, req.n_gen);
        if (!req.cancelled.load(.acquire) and !skip_throwaway_slot_save) {
            self.maybeSaveSlotPrefix(req);
        }
        self.grace_suffix.seedSlot(req.slot_id, req.prompt_tokens);
        req.decode_t0_ns = std.time.nanoTimestamp();
        const finished = self.acceptToken(req, first_tok);
        if (finished or req.cancelled.load(.acquire)) {
            self.finishRequest(req, unsafe_tot);
            return false;
        }
        if (!req.in_thinking and req.pending_async_eval != null) {
            self.armAsyncGrammarForSlot(req);
        }
        return true;
    }

    fn isEligibleForBatchPrefill(self: *const NeuTRServingEngine, req: *const GenRequest) bool {
        const toks = req.prompt_tokens;
        if (toks.len == 0) return false;
        if (req.exact_prefix_opts.isEnforced()) return false;
        if (req.prefill_only) return false;
        if (req.hasVision()) return false;
        if (self.prefix_cache.hasStrictPrefixVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) return false;
        if (self.prefix_cache.hasExactResumePrefixVis(
            toks,
            req.yarn_tier,
            req.loop_passes,
            req.loop_cd_key,
            req.vis_spans,
            self.lib.strata_resume_lm_head != null,
            !needsHostGuardLogits(req),
        )) return false;
        {
            if (self.disk_prefix_cache) |dpc| {
                if (self.lib.strata_slot_import_prefix_state != null and
                    dpc.hasStrictPrefixVis(toks, req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans))
                {
                    return false;
                }
            }
        }
        // For short/medium prompts, preserve single-seq system-prompt boundary pinning;
        // for mega-context (> 8192 toks), always prefill in-place on a slot (1.0x peak VMM VRAM, 0 single<->slot copies!).
        if (toks.len <= MAX_SLOT_PREFILL_BATCH_TOKENS and self.prefix_cache.max_entries >= 2) {
            if (self.findSystemPromptBoundary(toks)) |sys_end| {
                if (!self.prefix_cache.hasKeyVis(toks[0..sys_end], req.yarn_tier, req.loop_passes, req.loop_cd_key, req.vis_spans)) return false;
            }
        }
        return true;
    }

    fn removePrefillingPtr(prefilling: *std.ArrayList(*GenRequest), target: *GenRequest) void {
        for (prefilling.items, 0..) |p, idx| {
            if (p == target) {
                _ = prefilling.orderedRemove(idx);
                return;
            }
        }
    }

    pub fn admitRequest(self: *NeuTRServingEngine, req: *GenRequest, use_slot_pool: bool, scratch_logits: []f32) bool {
        const lslice: ?[]f32 = if (!req.prefill_only and needsHostGuardLogits(req)) scratch_logits else null;
        const first_tok = self.prefillWithPrefixCache(req, lslice) catch |err| {
            if (err != error.PrefixCacheMiss) self.pushError(req, err);
            return false;
        };
        if (req.prefill_only) {
            const did_prefill = (req.prefix_cached_tokens < req.prompt_tokens.len);
            self.finishPrefillOnly(req, did_prefill);
            return false;
        }
        return self.finalizeAdmittedPrefill(req, first_tok, use_slot_pool, scratch_logits);
    }

    fn admitChunkedStart(
        self: *NeuTRServingEngine,
        req: *GenRequest,
        has_active_decoders: bool,
        active_decoders: usize,
        scratch_logits: []f32,
    ) AdmitResult {
        if (req.hasVision()) {
            const lslice: ?[]f32 = if (!req.prefill_only and needsHostGuardLogits(req)) scratch_logits else null;
            const first_tok = self.prefillWithPrefixCache(req, lslice) catch |err| {
                if (err != error.PrefixCacheMiss) self.pushError(req, err);
                return .finished;
            };
            if (req.prefill_only) {
                const did_prefill = (req.prefix_cached_tokens < req.prompt_tokens.len);
                self.finishPrefillOnly(req, did_prefill);
                return .finished;
            }
            const keep_solo_df2 = (!has_active_decoders and req.branch_group_id == null and !self.waiting_flag.load(.acquire) and self.canUseUnconstrainedSoloDf2(req));
            const use_slot_pool = ((self.max_slots > 1) or (self.lib.strata_slot_spec_step_batch_ex != null)) and !keep_solo_df2;
            return if (self.finalizeAdmittedPrefill(req, first_tok, use_slot_pool, scratch_logits)) .decoding else .finished;
        }
        const toks = req.prompt_tokens;
        req.prefill_t0_ns = std.time.nanoTimestamp();
        const enforced = req.exact_prefix_opts.isEnforced();
        if (enforced) {
            if (self.checkExactPrefixPreAdmit(req)) |miss| {
                self.emitPrefixMiss(req, miss);
                return .finished;
            }
        } else {
            self.noteAdmitted(req, req.prefill_t0_ns);
        }
        var start_pos: usize = self.tryRestorePrefixFromRamOrDisk(req, toks, req.vis_spans);
        if (enforced) {
            if (self.verifyRestoredExactPrefix(req, start_pos)) |miss| {
                self.lib.strata_reset(self.eng_handle);
                req.prefix_cached_tokens = 0;
                req.exact_prefix_hit = false;
                self.emitPrefixMiss(req, miss);
                return .finished;
            }
        }
        if (self.lib.strata_set_single_loop_passes) |slp_fn| {
            _ = slp_fn(self.eng_handle, @intCast(req.loop_passes));
        }
        if (self.lib.strata_set_single_loop_cd_omega) |scd_fn| {
            _ = scd_fn(self.eng_handle, req.loop_cd_omega);
        }
        if (self.lib.strata_set_single_yarn) |sy_fn| {
            _ = sy_fn(self.eng_handle, req.need_ctx);
        }

        // Exact-hit Zero-Layer Resume (`start_pos == toks.len`):
        if (start_pos == toks.len) {
            if (req.prefill_only) {
                if (enforced) self.noteAdmitted(req, req.prefill_t0_ns);
                const t1_hit = std.time.nanoTimestamp();
                req.prefill_ms = @as(f64, @floatFromInt(t1_hit - req.prefill_t0_ns)) / 1_000_000.0;
                self.finishPrefillOnly(req, false);
                return .finished;
            }
            const lslice_res: ?[]f32 = if (needsHostGuardLogits(req)) scratch_logits else null;
            if (self.resumeExactHitFirstToken(req, lslice_res)) |res_tok| {
                if (enforced) self.noteAdmitted(req, req.prefill_t0_ns);
                const t1_res = std.time.nanoTimestamp();
                req.prefill_ms = @as(f64, @floatFromInt(t1_res - req.prefill_t0_ns)) / 1_000_000.0;
                const keep_solo_df2 = (!has_active_decoders and req.branch_group_id == null and !self.waiting_flag.load(.acquire) and self.canUseUnconstrainedSoloDf2(req));
                const use_slot_pool = ((self.max_slots > 1) or (self.lib.strata_slot_spec_step_batch_ex != null)) and !keep_solo_df2;
                return if (self.finalizeAdmittedPrefill(req, res_tok, use_slot_pool, scratch_logits)) .decoding else .finished;
            }
            if (enforced) {
                self.lib.strata_reset(self.eng_handle);
                req.prefix_cached_tokens = 0;
                req.exact_prefix_hit = false;
                self.emitPrefixMiss(req, .{
                    .matched_tokens = toks.len,
                    .required_tokens = req.exact_prefix_opts.require_exact_prefix_tokens orelse toks.len,
                    .prompt_tokens = toks.len,
                    .exact_resume_unavailable = true,
                });
                return .finished;
            }
            self.lib.strata_reset(self.eng_handle);
            req.prefix_cached_tokens = 0;
            req.exact_prefix_hit = false;
            start_pos = 0;
        }
        if (enforced) self.noteAdmitted(req, req.prefill_t0_ns);

        req.save_sys_boundary = 0;
        if (start_pos == 0 and self.prefix_cache.max_entries >= 2) {
            if (self.findSystemPromptBoundary(toks)) |sys_end| {
                if (!self.prefix_cache.hasKey(toks[0..sys_end], req.yarn_tier, req.loop_passes, req.loop_cd_key)) {
                    req.save_sys_boundary = sys_end;
                }
            }
        }

        req.save_full_boundary = self.computeFullPrefixSaveBoundary(req, start_pos);

        const rem = toks.len - start_pos;
        // Opt-In Post-L2 PHOTON v5 Fast-Path (prefix-cache hit + long uncached suffix >= photon_threshold):
        const ph_plan_hit = self.resolveRequestPhotonPlan(req);
        if (!req.prefill_only and ph_plan_hit.enabled and req.loop_passes == 1 and !req.hasVision() and rem >= self.photon_threshold and self.free_slots.items.len > 0 and
            (self.lib.strata_slot_prefill_photon_ex != null or self.lib.strata_slot_prefill_photon != null))
        {
            const sid = self.allocLowestFreeSlot();
            if (start_pos > 0) {
                _ = self.lib.strata_single_to_slot(self.eng_handle, sid, @intCast(start_pos));
            }
            req.slot_id = sid;
            req.orbital_published_slot = -1;
            self.attachBranchIfRequested(req);
            req.batch_used = true;
            req.photon_used = true;
            if (self.lib.strata_set_slot_loop_passes) |sslp_fn| {
                _ = sslp_fn(self.eng_handle, sid, 1);
            }
            if (self.lib.strata_set_slot_yarn) |ssy_fn| {
                _ = ssy_fn(self.eng_handle, sid, req.need_ctx);
            }
            const want_l = needsHostGuardLogits(req);
            const lptr: ?[*]f32 = if (want_l) scratch_logits.ptr else null;
            var ph_first: i32 = 0;
            const rc_ph = self.callSlotPrefillPhoton(sid, toks[start_pos..].ptr, @intCast(rem), @intCast(start_pos), ph_plan_hit, &ph_first, lptr);
            const t1_ph = std.time.nanoTimestamp();
            const unsafe_ph = self.auditTelemetry() catch |err| {
                self.pushError(req, err);
                self.releaseSlot(req);
                return .finished;
            };
            if (rc_ph <= 0) {
                self.pushError(req, error.BatchPrefillFailed);
                self.releaseSlot(req);
                return .finished;
            }
            req.prefill_pos = toks.len;
            req.prefill_ms = @as(f64, @floatFromInt(t1_ph - req.prefill_t0_ns)) / 1_000_000.0;
            self.recordCostPrefill(rem, req.prefill_ms * 1_000.0, req.loop_passes);
            const lrow: ?[]f32 = if (want_l) scratch_logits else null;
            if (self.finalizeAdmittedSlotPrefill(req, ph_first, lrow, unsafe_ph)) {
                return .decoding;
            }
            self.releaseSlot(req);
            return .finished;
        }
        // V14.8 Solo Multi-Chunk Fast Path: when no other decoders are active or waiting, run the full
        // prompt inside a single interruptible C++ strata_prefill_interruptible() call!
        // This keeps 100% ple_prefetch_thr double-buffer overlap (ple_cpu = 0.0ms on chunks 1..N-1) and
        // eliminates ALL per-chunk strata_single_to_slot/slot_to_single copies, while still preempting
        // cleanly between chunks the instant waiting_flag flips true when a second user arrives!
        if (!has_active_decoders and !self.waiting_flag.load(.acquire) and self.lib.strata_prefill_interruptible != null and rem > self.cfg.prefill_chunk and self.cfg.prefill_chunk > 0) {
            self.publishOrbitalForSingleSeqIfSafe(req);
            const fn_pi = self.lib.strata_prefill_interruptible.?;
            if (req.save_sys_boundary > start_pos and req.save_sys_boundary < toks.len) {
                const sys_end = req.save_sys_boundary;
                _ = self.lib.strata_prefill(self.eng_handle, toks.ptr, @intCast(sys_end), 0, null);
                _ = self.auditTelemetry() catch |err| {
                    self.pushError(req, err);
                    return .finished;
                };
                const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(sys_end));
                _ = self.prefix_cache.put(toks[0..sys_end], snap, true, req.yarn_tier, req.loop_passes, req.loop_cd_key);
                start_pos = sys_end;
                req.save_sys_boundary = 0;
            }
            const preempt_ptr: ?*const u8 = if (self.max_slots > 1) @ptrCast(&self.waiting_flag.raw) else null;
            if (req.save_full_boundary > start_pos and req.save_full_boundary < toks.len) {
                const save_full = req.save_full_boundary;
                const pre_delta = toks[start_pos..save_full];
                var pre_done: i32 = 0;
                _ = fn_pi(
                    self.eng_handle,
                    pre_delta.ptr,
                    @intCast(pre_delta.len),
                    @intCast(start_pos),
                    null,
                    preempt_ptr,
                    &pre_done,
                );
                _ = self.auditTelemetry() catch |err| {
                    self.pushError(req, err);
                    return .finished;
                };
                const pre_done_u: usize = @intCast(@max(@as(i32, 0), pre_done));
                if (pre_done_u < pre_delta.len) {
                    const new_pos = start_pos + pre_done_u;
                    const sid = self.allocNextFreeSlot();
                    _ = self.lib.strata_single_to_slot(self.eng_handle, sid, @intCast(new_pos));
                    req.slot_id = sid;
                    req.orbital_published_slot = -1;
                    self.attachBranchIfRequested(req);
                    req.prefill_pos = new_pos;
                    req.prefilling = true;
                    req.batch_used = true;
                    return .prefilling;
                }
                self.savePrefixAtBoundary(req, save_full);
                start_pos = save_full;
                req.save_full_boundary = 0;
            }
            const delta = toks[start_pos..];
            const lptr: ?[*]f32 = if (!req.prefill_only and needsHostGuardLogits(req)) scratch_logits.ptr else null;
            var done_toks: i32 = 0;
            const first_tok = if (delta.len <= 8) blk_tail: {
                done_toks = @intCast(delta.len);
                break :blk_tail self.lib.strata_prefill(
                    self.eng_handle,
                    delta.ptr,
                    @intCast(delta.len),
                    @intCast(start_pos),
                    lptr,
                );
            } else fn_pi(
                self.eng_handle,
                delta.ptr,
                @intCast(delta.len),
                @intCast(start_pos),
                lptr,
                preempt_ptr,
                &done_toks,
            );
            _ = self.auditTelemetry() catch |err| {
                self.pushError(req, err);
                return .finished;
            };
            const done_u: usize = @intCast(@max(@as(i32, 0), done_toks));
            if (done_u >= delta.len) {
                const t1 = std.time.nanoTimestamp();
                req.prefill_ms = @as(f64, @floatFromInt(t1 - req.prefill_t0_ns)) / 1_000_000.0;
                self.recordCostPrefill(rem, req.prefill_ms * 1_000.0, req.loop_passes);
                if (req.prefill_only) {
                    self.finishPrefillOnly(req, true);
                    return .finished;
                }
                const keep_solo_df2 = (!has_active_decoders and req.branch_group_id == null and !self.waiting_flag.load(.acquire) and self.canUseUnconstrainedSoloDf2(req));
                const use_slot_pool = ((self.max_slots > 1) or (self.lib.strata_slot_spec_step_batch_ex != null)) and !keep_solo_df2;
                return if (self.finalizeAdmittedPrefill(req, first_tok, use_slot_pool, scratch_logits)) .decoding else .finished;
            }
            // Preempted mid-prefill because another user arrived: park cleanly in a batch slot!
            const new_pos = start_pos + done_u;
            const sid = self.allocNextFreeSlot();
            _ = self.lib.strata_single_to_slot(self.eng_handle, sid, @intCast(new_pos));
            req.slot_id = sid;
            req.orbital_published_slot = -1;
            self.attachBranchIfRequested(req);
            req.prefill_pos = new_pos;
            req.prefilling = true;
            req.batch_used = true;
            return .prefilling;
        }

        self.publishOrbitalForSingleSeqIfSafe(req);
        const eff_chunk = computeAdaptivePrefillChunk(&self.cost_planner, self.cfg.prefill_chunk, active_decoders);
        const should_chunk = has_active_decoders or (self.max_slots > 1 and eff_chunk > 0 and rem > eff_chunk);
        var chunk_len = computePrefillChunkLen(rem, eff_chunk, should_chunk);
        if (req.save_sys_boundary > start_pos and start_pos + chunk_len > req.save_sys_boundary) {
            chunk_len = req.save_sys_boundary - start_pos;
        }
        if (chunk_len >= rem) {
            // Fast path: finishes in a single turn; save system prompt boundary + full prefix snapshot if eligible
            if (req.save_sys_boundary > start_pos and req.save_sys_boundary < toks.len) {
                const sys_end = req.save_sys_boundary;
                _ = self.lib.strata_prefill(self.eng_handle, toks.ptr, @intCast(sys_end), 0, null);
                _ = self.auditTelemetry() catch |err| {
                    self.pushError(req, err);
                    return .finished;
                };
                const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(sys_end));
                _ = self.prefix_cache.put(toks[0..sys_end], snap, true, req.yarn_tier, req.loop_passes, req.loop_cd_key);
                start_pos = sys_end;
                req.save_sys_boundary = 0;
            }
            if (req.save_full_boundary > start_pos and req.save_full_boundary < toks.len) {
                const save_full = req.save_full_boundary;
                const pre_delta = toks[start_pos..save_full];
                _ = self.lib.strata_prefill(
                    self.eng_handle,
                    pre_delta.ptr,
                    @intCast(pre_delta.len),
                    @intCast(start_pos),
                    null,
                );
                _ = self.auditTelemetry() catch |err| {
                    self.pushError(req, err);
                    return .finished;
                };
                self.savePrefixAtBoundary(req, save_full);
                start_pos = save_full;
                req.save_full_boundary = 0;
            }
            const delta = toks[start_pos..];
            const lptr: ?[*]f32 = if (!req.prefill_only and needsHostGuardLogits(req)) scratch_logits.ptr else null;
            const first_tok = self.lib.strata_prefill(
                self.eng_handle,
                delta.ptr,
                @intCast(delta.len),
                @intCast(start_pos),
                lptr,
            );
            _ = self.auditTelemetry() catch |err| {
                self.pushError(req, err);
                return .finished;
            };
            const t1 = std.time.nanoTimestamp();
            req.prefill_ms = @as(f64, @floatFromInt(t1 - req.prefill_t0_ns)) / 1_000_000.0;
            self.recordCostPrefill(rem, req.prefill_ms * 1_000.0, req.loop_passes);
            if (req.prefill_only) {
                self.finishPrefillOnly(req, true);
                return .finished;
            }
            const keep_solo_df2 = (!has_active_decoders and req.branch_group_id == null and !self.waiting_flag.load(.acquire) and self.canUseUnconstrainedSoloDf2(req));
            const use_slot_pool = ((self.max_slots > 1) or (self.lib.strata_slot_spec_step_batch_ex != null)) and !keep_solo_df2;
            return if (self.finalizeAdmittedPrefill(req, first_tok, use_slot_pool, scratch_logits)) .decoding else .finished;
        }

        // Chunked prefill interleaving: process only `chunk_len` tokens, park in slot, yield to active SSE decoders!
        self.prefetchPleNextChunk(toks, start_pos, chunk_len);
        const delta = toks[start_pos .. start_pos + chunk_len];
        const t0_ch = std.time.nanoTimestamp();
        _ = self.lib.strata_prefill(
            self.eng_handle,
            delta.ptr,
            @intCast(delta.len),
            @intCast(start_pos),
            null,
        );
        const t1_ch = std.time.nanoTimestamp();
        self.recordCostPrefill(delta.len, @as(f64, @floatFromInt(t1_ch - t0_ch)) / 1_000.0, req.loop_passes);
        _ = self.auditTelemetry() catch |err| {
            self.pushError(req, err);
            return .finished;
        };
        const new_pos = start_pos + chunk_len;
        if (req.save_sys_boundary > 0 and new_pos == req.save_sys_boundary and !req.cancelled.load(.acquire)) {
            if (!self.prefix_cache.hasKey(toks[0..new_pos], req.yarn_tier, req.loop_passes, req.loop_cd_key)) {
                const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(new_pos));
                _ = self.prefix_cache.put(toks[0..new_pos], snap, true, req.yarn_tier, req.loop_passes, req.loop_cd_key);
            }
            req.save_sys_boundary = 0;
        }
        const sid = self.allocNextFreeSlot();
        _ = self.lib.strata_single_to_slot(self.eng_handle, sid, @intCast(new_pos));
        req.slot_id = sid;
        req.orbital_published_slot = -1;
        self.attachBranchIfRequested(req);
        req.prefill_pos = new_pos;
        req.prefilling = true;
        req.batch_used = true;
        return .prefilling;
    }

    fn advanceChunkedPrefill(
        self: *NeuTRServingEngine,
        req: *GenRequest,
        has_active_decoders: bool,
        active_decoders: usize,
        scratch_logits: []f32,
    ) AdmitResult {
        if (self.isRequestCancelled(req)) return .finished;
        const toks = req.prompt_tokens;
        _ = self.lib.strata_slot_to_single(self.eng_handle, req.slot_id, @intCast(req.prefill_pos));
        if (self.lib.strata_set_single_loop_passes) |slp_fn| {
            _ = slp_fn(self.eng_handle, @intCast(req.loop_passes));
        }
        if (self.lib.strata_set_single_loop_cd_omega) |scd_fn| {
            _ = scd_fn(self.eng_handle, req.loop_cd_omega);
        }
        self.publishOrbitalForSingleSeqIfSafe(req);
        const rem = toks.len - req.prefill_pos;
        const eff_chunk = computeAdaptivePrefillChunk(&self.cost_planner, self.cfg.prefill_chunk, active_decoders);
        const should_chunk = has_active_decoders or (self.max_slots > 1 and eff_chunk > 0 and rem > eff_chunk);
        var chunk_len = computePrefillChunkLen(rem, eff_chunk, should_chunk);
        if (req.save_sys_boundary > req.prefill_pos and req.prefill_pos + chunk_len > req.save_sys_boundary) {
            chunk_len = req.save_sys_boundary - req.prefill_pos;
        }
        const is_last = (chunk_len >= rem);
        if (is_last and req.save_full_boundary > req.prefill_pos and req.save_full_boundary < toks.len) {
            const save_full = req.save_full_boundary;
            const pre_delta = toks[req.prefill_pos..save_full];
            _ = self.lib.strata_prefill(
                self.eng_handle,
                pre_delta.ptr,
                @intCast(pre_delta.len),
                @intCast(req.prefill_pos),
                null,
            );
            _ = self.auditTelemetry() catch |err| {
                self.pushError(req, err);
                return .finished;
            };
            self.savePrefixAtBoundary(req, save_full);
            req.prefill_pos = save_full;
            req.save_full_boundary = 0;
            chunk_len = toks.len - save_full;
        }
        self.prefetchPleNextChunk(toks, req.prefill_pos, chunk_len);
        const delta = toks[req.prefill_pos .. req.prefill_pos + chunk_len];
        const lptr: ?[*]f32 = if (is_last and !req.prefill_only and needsHostGuardLogits(req)) scratch_logits.ptr else null;
        const t0_adv = std.time.nanoTimestamp();
        const first_tok = self.lib.strata_prefill(
            self.eng_handle,
            delta.ptr,
            @intCast(delta.len),
            @intCast(req.prefill_pos),
            lptr,
        );
        const t1_adv = std.time.nanoTimestamp();
        self.recordCostPrefill(delta.len, @as(f64, @floatFromInt(t1_adv - t0_adv)) / 1_000.0, req.loop_passes);
        _ = self.auditTelemetry() catch |err| {
            self.pushError(req, err);
            return .finished;
        };
        req.prefill_pos += chunk_len;
        if (!is_last) {
            if (req.save_sys_boundary > 0 and req.prefill_pos == req.save_sys_boundary and !req.cancelled.load(.acquire)) {
                if (!self.prefix_cache.hasKey(toks[0..req.prefill_pos], req.yarn_tier, req.loop_passes, req.loop_cd_key)) {
                    const snap = self.lib.strata_prefix_save(self.eng_handle, @intCast(req.prefill_pos));
                    _ = self.prefix_cache.put(toks[0..req.prefill_pos], snap, true, req.yarn_tier, req.loop_passes, req.loop_cd_key);
                }
                req.save_sys_boundary = 0;
            }
            _ = self.lib.strata_single_to_slot(self.eng_handle, req.slot_id, @intCast(req.prefill_pos));
            return .prefilling;
        }
        const t1 = std.time.nanoTimestamp();
        req.prefill_ms = @as(f64, @floatFromInt(t1 - req.prefill_t0_ns)) / 1_000_000.0;
        if (req.prefill_only) {
            self.finishPrefillOnly(req, true);
            return .finished;
        }
        const use_pool = (self.max_slots > 1) or (self.lib.strata_slot_spec_step_batch_ex != null and reqRequiresUnifiedSlotSpec(req));
        return if (self.finalizeAdmittedPrefill(req, first_tok, use_pool, scratch_logits)) .decoding else .finished;
    }

    const SpecCbCtx = struct {
        engine: *NeuTRServingEngine,
        req: *GenRequest,
    };

    fn specStreamCallback(toks_ptr: [*]const i32, count: i32, user_data: ?*anyopaque) callconv(.c) i32 {
        const ctx: *SpecCbCtx = @ptrCast(@alignCast(user_data.?));
        const n: usize = @intCast(@max(@as(i32, 0), count));
        ctx.engine.beginBurstDeltaCoalesce(ctx.req);
        defer ctx.engine.endBurstDeltaCoalesce(ctx.req);
        for (0..n) |i| {
            if (ctx.engine.acceptToken(ctx.req, toks_ptr[i])) return 1;
            if (ctx.req.cancelled.load(.acquire)) return 1;
        }
        // Preempt cleanly between verified spec rounds when another user arrives!
        if (ctx.engine.max_slots > 1 and ctx.engine.waiting_flag.load(.acquire)) return 1;
        return 0;
    }

    fn setActiveCount(self: *NeuTRServingEngine, n: usize) void {
        self.status_mu.lock();
        self.active_count = n;
        self.status_mu.unlock();
    }

    fn schedulerLoop(self: *NeuTRServingEngine) void {
        const vocab_n: usize = @intCast(self.model_cfg.vocab);
        const scratch_logits = self.allocator.alloc(f32, vocab_n) catch return;
        defer self.allocator.free(scratch_logits);

        const batch_logits = self.allocator.alloc(f32, self.max_slots * vocab_n) catch return;
        defer self.allocator.free(batch_logits);

        const gram_words = self.vocab_grammar_idx.bitmap_words;
        const gram_host_need = self.max_slots * gram_words;
        var grammar_bitmap_host_owned: []u32 = &.{};
        defer if (grammar_bitmap_host_owned.len > 0) self.allocator.free(grammar_bitmap_host_owned);
        const grammar_bitmap_host: []u32 = if (self.grammar_draft_host_buf.len >= gram_host_need)
            self.grammar_draft_host_buf[0..gram_host_need]
        else blk_gb: {
            grammar_bitmap_host_owned = self.allocator.alloc(u32, gram_host_need) catch return;
            break :blk_gb grammar_bitmap_host_owned;
        };

        var spec_out_buf = std.ArrayList(i32).init(self.allocator);
        defer spec_out_buf.deinit();

        var active = std.ArrayList(*GenRequest).init(self.allocator);
        defer {
            for (active.items) |r| r.release();
            active.deinit();
        }
        var prefilling = std.ArrayList(*GenRequest).init(self.allocator);
        defer {
            for (prefilling.items) |r| r.release();
            prefilling.deinit();
        }

        var batch_telem_steps: u32 = 0;
        var preemption_counted_for_drain: bool = false;
        var idle_since_ns: i128 = 0;

        while (!self.stop_flag.load(.acquire)) {
            // 1. Reclaim cancelled active & prefilling requests
            var reclaimed_any_cancelled = false;
            if (active.items.len > 0 or prefilling.items.len > 0) {
                self.gpu_access_mu.lock();
                defer self.gpu_access_mu.unlock();
                if (active.items.len > 0) {
                    var w: usize = 0;
                    for (active.items) |req| {
                        if (self.isRequestCancelled(req)) {
                            if (self.branch_mgr.isSlotCancelled(req.slot_id)) {
                                self.finishRequest(req, 0.0);
                            }
                            if (req.slot_id >= 0) {
                                self.releaseSlot(req);
                            } else {
                                self.releaseSingleSeq();
                            }
                            req.release();
                            reclaimed_any_cancelled = true;
                        } else {
                            active.items[w] = req;
                            w += 1;
                        }
                    }
                    active.items.len = w;
                }
                if (prefilling.items.len > 0) {
                    var wp: usize = 0;
                    for (prefilling.items) |req| {
                        if (self.isRequestCancelled(req)) {
                            if (self.branch_mgr.isSlotCancelled(req.slot_id)) {
                                self.finishRequest(req, 0.0);
                            }
                            if (req.slot_id >= 0) {
                                self.releaseSlot(req);
                            } else {
                                self.releaseSingleSeq();
                            }
                            req.release();
                            reclaimed_any_cancelled = true;
                        } else {
                            prefilling.items[wp] = req;
                            wp += 1;
                        }
                    }
                    prefilling.items.len = wp;
                }
            }
            if (reclaimed_any_cancelled) {
                // P1-2: Re-arm waiting_flag if an active/prefilling slot was cancelled while waiting
                // requests remain queued (e.g. previously suppressed during `drain_for_loop`).
                self.cond_mu.lock();
                if (self.waiting.items.len > 0 or self.hasPendingAdminBarrierLocked()) {
                    self.waiting_flag.store(true, .release);
                    self.updatePriorityWaitingCountersLocked();
                    self.cond.broadcast();
                }
                self.cond_mu.unlock();
            }
            self.updatePriorityActiveCounters(active.items, prefilling.items);

            // 2. Wait while completely idle (with optional --sleep-on-idle auto-sleep)
            {
                var trigger_idle_sleep = false;
                self.cond_mu.lock();
                while (active.items.len == 0 and prefilling.items.len == 0 and self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked() and !self.stop_flag.load(.acquire)) {
                    self.waiting_flag.store(false, .release);
                    self.interactive_waiting_flag.store(false, .release);
                    self.admin_barrier_flag.store(false, .release);
                    if (self.cfg.sleep_on_idle_sec > 0 and !self.is_sleeping and self.lib.strata_sleep != null) {
                        const now_idle_ns = std.time.nanoTimestamp();
                        if (idle_since_ns == 0) idle_since_ns = now_idle_ns;
                        const idle_limit_ns: i128 = @as(i128, @intCast(self.cfg.sleep_on_idle_sec)) * std.time.ns_per_s;
                        if (now_idle_ns - idle_since_ns >= idle_limit_ns) {
                            trigger_idle_sleep = true;
                            break;
                        }
                    } else {
                        idle_since_ns = 0;
                    }
                    self.cond.timedWait(&self.cond_mu, 500 * std.time.ns_per_ms) catch {};
                }
                const stop_now = self.stop_flag.load(.acquire);
                if (self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked()) {
                    self.waiting_flag.store(false, .release);
                    self.interactive_waiting_flag.store(stop_now, .release);
                    self.admin_barrier_flag.store(stop_now, .release);
                }
                self.cond_mu.unlock();
                if (stop_now) break;
                if (trigger_idle_sleep) {
                    self.gpu_access_mu.lock();
                    _ = self.executeSleepOnSched(self.cfg.sleep_level);
                    self.gpu_access_mu.unlock();
                    idle_since_ns = 0;
                    continue;
                }
                idle_since_ns = 0;
            }

            // 2.2 Explicit Zero-Recapture VMM Sleep/Wake Admin Barrier (`POST /v1/sleep`, `POST /v1/wake_up`)
            var drain_for_sleep = false;
            {
                var sw_task: ?*SleepWakeTask = null;
                self.cond_mu.lock();
                const has_in_flight_sw = (active.items.len > 0 or prefilling.items.len > 0);
                if (self.pending_sleep_wake) |sw| {
                    if (sw.op == .wake_up or !has_in_flight_sw) {
                        sw_task = sw;
                        self.pending_sleep_wake = null;
                        self.updateAdminBarrierFlagLocked();
                    } else {
                        drain_for_sleep = true;
                    }
                }
                self.cond_mu.unlock();

                if (sw_task) |sw| {
                    self.gpu_access_mu.lock();
                    const res = switch (sw.op) {
                        .sleep => self.executeSleepOnSched(sw.level),
                        .wake_up => self.executeWakeUpOnSched(),
                    };
                    self.gpu_access_mu.unlock();
                    self.cond_mu.lock();
                    sw.rc = res.rc;
                    sw.elapsed_ms = res.elapsed_ms;
                    sw.already_in_state = res.already_in_state;
                    sw.done = true;
                    sw.cond.broadcast();
                    self.cond_mu.unlock();
                    continue;
                }
            }

            // 2.3 Auto-Wake-on-Request BEFORE MoE hotswap, admission, prefill, or ViT vision encoding!
            if (self.is_sleeping) {
                var need_auto_wake = false;
                self.cond_mu.lock();
                _ = self.compactCancelledWaitingLocked(null);
                need_auto_wake = (self.waiting.items.len > 0 or self.pending_hotswap != null);
                self.cond_mu.unlock();

                if (need_auto_wake) {
                    self.gpu_access_mu.lock();
                    const wres = self.executeWakeUpOnSched();
                    self.gpu_access_mu.unlock();
                    if (wres.rc < 0) {
                        var failed_wake: [64]*GenRequest = undefined;
                        var n_fw: usize = 0;
                        self.cond_mu.lock();
                        while (self.waiting.items.len > 0 and n_fw < failed_wake.len) {
                            failed_wake[n_fw] = self.waiting.orderedRemove(0);
                            n_fw += 1;
                        }
                        self.updatePriorityWaitingCountersLocked();
                        self.cond_mu.unlock();
                        for (0..n_fw) |fi| {
                            self.pushError(failed_wake[fi], error.WakeUpFailed);
                            failed_wake[fi].release();
                        }
                        continue;
                    }
                }
            }

            // 2.5 Zero-Restart MoE Hotswap Gate (mode-coalescing + cooldown + anti-starvation + swap accounting)
            var drain_for_swap = drain_for_sleep;
            {
                var admin_task: ?*HotswapTask = null;
                var auto_target: ?MoeMode = null;
                var wait_cd_ns: u64 = 0;
                var disabled_reqs: [64]*GenRequest = undefined;
                var n_disabled: usize = 0;

                self.cond_mu.lock();
                // Compact cancelled requests across the entire waiting queue and re-arm wakeup if others remain
                {
                    const cr = self.compactCancelledWaitingLocked(&disabled_reqs);
                    n_disabled = cr.n_disabled;
                }

                const now_ns = std.time.nanoTimestamp();
                const cd_ns: i128 = @as(i128, @intCast(self.cfg.hotswap_cooldown_ms)) * std.time.ns_per_ms;
                const starve_ns: i128 = @as(i128, @intCast(self.cfg.hotswap_starve_ms)) * std.time.ns_per_ms;
                const has_in_flight = (active.items.len > 0 or prefilling.items.len > 0);

                if (self.pending_hotswap) |ht| {
                    const rem_cd = if (!ht.force and ht.target != self.current_moe_mode)
                        computeCooldownRemainingNs(now_ns, self.last_hotswap_done_ns, cd_ns)
                    else
                        0;
                    if (rem_cd > 0) {
                        ht.rc = -4;
                        ht.cooldown_rem_ms = @as(f64, @floatFromInt(rem_cd)) / 1_000_000.0;
                        ht.prev_mode = self.current_moe_mode;
                        ht.done = true;
                        ht.cond.broadcast();
                        self.pending_hotswap = null;
                        self.updateAdminBarrierFlagLocked();
                    } else if (!has_in_flight) {
                        admin_task = ht;
                        self.pending_hotswap = null;
                        self.updateAdminBarrierFlagLocked();
                    } else {
                        drain_for_swap = true;
                    }
                } else if (self.hotswap_supported and self.waiting.items.len > 0) {
                    var w_modes: [256]MoeMode = undefined;
                    const n_wm = @min(self.waiting.items.len, w_modes.len);
                    var has_same_mode = false;
                    for (0..n_wm) |wi| {
                        const tm = effectiveTargetMode(
                            self.waiting.items[wi].desired_moe_mode,
                            self.default_moe_mode,
                            self.current_moe_mode,
                            self.cfg.allow_request_hotswap,
                        );
                        w_modes[wi] = tm;
                        if (tm == self.current_moe_mode) has_same_mode = true;
                    }
                    switch (decideAutoHotswap(
                        w_modes[0..n_wm],
                        self.current_moe_mode,
                        has_in_flight,
                        now_ns,
                        self.last_hotswap_done_ns,
                        cd_ns,
                        &self.other_mode_wait_since_ns,
                        starve_ns,
                        self.cfg.allow_request_hotswap,
                    )) {
                        .none => {
                            if (has_in_flight and !has_same_mode and !self.hasPendingAdminBarrierLocked()) {
                                // Only opposite-mode requests waiting during cooldown: do not round-preempt active decoders!
                                self.waiting_flag.store(false, .release);
                                self.interactive_waiting_flag.store(false, .release);
                                self.updateAdminBarrierFlagLocked();
                            }
                        },
                        .drain_for_swap => {
                            drain_for_swap = true;
                        },
                        .swap_now => |want| {
                            auto_target = want;
                        },
                        .wait_cooldown_ns => |rem_ns| {
                            wait_cd_ns = rem_ns;
                        },
                    }
                } else if (self.waiting.items.len == 0) {
                    self.other_mode_wait_since_ns = 0;
                }
                if (self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked()) {
                    const stop_now = self.stop_flag.load(.acquire);
                    self.waiting_flag.store(false, .release);
                    self.interactive_waiting_flag.store(stop_now, .release);
                    self.admin_barrier_flag.store(stop_now, .release);
                }
                if (wait_cd_ns > 0 and admin_task == null and auto_target == null and !has_in_flight and !self.stop_flag.load(.acquire)) {
                    self.cond.timedWait(&self.cond_mu, @min(wait_cd_ns, 50 * std.time.ns_per_ms)) catch {};
                    self.cond_mu.unlock();
                    for (0..n_disabled) |di| {
                        self.pushError(disabled_reqs[di], error.HotswapDisabled);
                        disabled_reqs[di].release();
                    }
                    continue;
                }
                self.cond_mu.unlock();

                for (0..n_disabled) |di| {
                    self.pushError(disabled_reqs[di], error.HotswapDisabled);
                    disabled_reqs[di].release();
                }

                if (admin_task) |ht| {
                    self.gpu_access_mu.lock();
                    const res = self.executeHotswapOnSched(ht.target, ht.update_default);
                    self.gpu_access_mu.unlock();
                    self.cond_mu.lock();
                    if (res.rc >= 0 and res.elapsed_ms > 0.0) {
                        for (self.waiting.items) |wr| {
                            wr.hotswap_ms += res.elapsed_ms;
                        }
                    }
                    ht.rc = res.rc;
                    ht.elapsed_ms = res.elapsed_ms;
                    ht.prev_mode = res.prev_mode;
                    ht.reloaded = res.reloaded;
                    ht.done = true;
                    ht.cond.broadcast();
                    self.cond_mu.unlock();
                    continue;
                }
                if (auto_target) |want| {
                    self.gpu_access_mu.lock();
                    const res = self.executeHotswapOnSched(want, false);
                    self.gpu_access_mu.unlock();
                    if (res.rc >= 0) {
                        if (res.elapsed_ms > 0.0) {
                            self.cond_mu.lock();
                            for (self.waiting.items) |wr| {
                                const tm = effectiveTargetMode(
                                    wr.desired_moe_mode,
                                    self.default_moe_mode,
                                    want,
                                    self.cfg.allow_request_hotswap,
                                );
                                if (tm == want) wr.hotswap_ms += res.elapsed_ms;
                            }
                            self.cond_mu.unlock();
                        }
                    } else {
                        var failed_reqs: [64]*GenRequest = undefined;
                        var n_failed: usize = 0;
                        self.cond_mu.lock();
                        var keep: usize = 0;
                        for (self.waiting.items) |wr| {
                            const hw = effectiveTargetMode(
                                wr.desired_moe_mode,
                                self.default_moe_mode,
                                self.current_moe_mode,
                                self.cfg.allow_request_hotswap,
                            );
                            if (hw == want and n_failed < failed_reqs.len) {
                                failed_reqs[n_failed] = wr;
                                n_failed += 1;
                            } else {
                                self.waiting.items[keep] = wr;
                                keep += 1;
                            }
                        }
                        self.waiting.items.len = keep;
                        self.updatePriorityWaitingCountersLocked();
                        if (self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked()) {
                            self.waiting_flag.store(false, .release);
                        }
                        self.cond_mu.unlock();
                        for (0..n_failed) |fi| {
                            self.pushError(failed_reqs[fi], error.HotswapFailed);
                            failed_reqs[fi].release();
                        }
                    }
                    continue;
                }
            }

            // 3. Unified in-place chunked prefill + admission (interleaved with active SSE decoders!)
            {
                self.gpu_access_mu.lock();
                defer self.gpu_access_mu.unlock();
            var drain_for_loop = false;
            var defer_for_priority = false;
            while (!self.stop_flag.load(.acquire) and (prefilling.items.len > 0 or active.items.len + prefilling.items.len < self.max_slots)) {
                if (active.items.len == 0 and prefilling.items.len == 0) {
                    preemption_counted_for_drain = false;
                }
                const active_loop_T: ?u8 = if (active.items.len > 0)
                    active.items[0].loop_passes
                else if (prefilling.items.len > 0)
                    prefilling.items[0].loop_passes
                else
                    null;
                var ia_now: usize = 0;
                var ba_now: usize = 0;
                for (active.items) |ar| {
                    if (ar.priority != 0) ia_now += 1 else ba_now += 1;
                }
                for (prefilling.items) |pr| {
                    if (pr.priority != 0) ia_now += 1 else ba_now += 1;
                }
                if (ia_now > 0) {
                    self.last_interactive_ns.store(clampNsToI64(std.time.nanoTimestamp()), .release);
                }
                // V12.8 Fast-path: Unified in-place chunked `strata_slot_prefill_batch` across
                // in-flight `prefilling` slots + eligible cold `waiting` requests (0 single_to_slot / slot_to_single copies!)
                if (self.lib.strata_slot_prefill_batch) |bp_fn| {
                    if (self.max_slots > 1) {
                        // Reclaim any cancelled in-flight prefill requests before packing
                        if (prefilling.items.len > 0) {
                            var wp: usize = 0;
                            var reclaimed_pf = false;
                            for (prefilling.items) |pr| {
                                if (self.isRequestCancelled(pr)) {
                                    if (self.branch_mgr.isSlotCancelled(pr.slot_id)) {
                                        self.finishRequest(pr, 0.0);
                                    }
                                    self.releaseSlot(pr);
                                    pr.release();
                                    reclaimed_pf = true;
                                } else {
                                    prefilling.items[wp] = pr;
                                    wp += 1;
                                }
                            }
                            prefilling.items.len = wp;
                            if (reclaimed_pf) {
                                self.cond_mu.lock();
                                if (self.waiting.items.len > 0 or self.hasPendingAdminBarrierLocked()) {
                                    self.waiting_flag.store(true, .release);
                                    self.updatePriorityWaitingCountersLocked();
                                    self.cond.broadcast();
                                }
                                self.cond_mu.unlock();
                            }
                        }

                        const eff_slot_chunk = computeAdaptivePrefillChunk(&self.cost_planner, self.cfg.prefill_chunk, active.items.len);
                        const slot_budget = computeSlotPrefillBudget(eff_slot_chunk, active.items.len > 0);
                        var packed_reqs: [MAX_SLOTS]*GenRequest = undefined;
                        var packed_takes: [MAX_SLOTS]usize = undefined;
                        var packed_is_final: [MAX_SLOTS]bool = undefined;
                        var packed_from_prefilling: [MAX_SLOTS]bool = undefined;
                        var n_packed: usize = 0;
                        var flat_pos: usize = 0;

                        // Phase 1: Pack in-flight `prefilling.items` that already hold a valid `slot_id >= 0` (Wave 2C: includes QSA slots in-place!)
                        for (prefilling.items) |pr| {
                            if (n_packed >= MAX_SLOTS) break;
                            if (pr.slot_id < 0 or pr.prefill_pos >= pr.prompt_tokens.len) continue;
                            const b_rem: usize = if (flat_pos < slot_budget) slot_budget - flat_pos else 0;
                            if (b_rem == 0) break;
                            const rem = pr.prompt_tokens.len - pr.prefill_pos;
                            const take = computeSlotPrefillTake(rem, b_rem, flat_pos);
                            if (take == 0) break;
                            packed_reqs[n_packed] = pr;
                            packed_takes[n_packed] = take;
                            packed_is_final[n_packed] = (pr.prefill_pos + take == pr.prompt_tokens.len);
                            packed_from_prefilling[n_packed] = true;
                            flat_pos += take;
                            n_packed += 1;
                        }

                        // Phase 2: Pack eligible cold requests from `self.waiting` into remaining budget & free slots
                        const solo_needs_slot: usize = if (active.items.len == 1 and active.items[0].slot_id == -1) 1 else 0;
                        const avail_slots: usize = if (self.free_slots.items.len > solo_needs_slot) self.free_slots.items.len - solo_needs_slot else 0;
                        const slot_cap_rem: usize = if (active.items.len + prefilling.items.len < self.max_slots) self.max_slots - (active.items.len + prefilling.items.len) else 0;
                        const max_new: usize = @min(avail_slots, @min(slot_cap_rem, MAX_SLOTS - n_packed));
                        const init_b_rem: usize = if (flat_pos < slot_budget) slot_budget - flat_pos else 0;
                        const can_pack_waiting = (!drain_for_swap) and (max_new > 0) and
                            (init_b_rem >= TAIL_ABSORB_THRESHOLD or (flat_pos == 0 and init_b_rem > 0)) and
                            (active.items.len == 0 or self.waiting_flag.load(.acquire));

                        if (can_pack_waiting) {
                            self.cond_mu.lock();
                            // Purge cancelled entries once so waiting indices & priority counts stay exact
                            _ = self.compactCancelledWaitingLocked(null);
                            const stop_for_swap = self.hasPendingAdminBarrierLocked();
                            var batch_loop_T: ?u8 = if (n_packed > 0) packed_reqs[0].loop_passes else active_loop_T;
                            const now_pol_ns = std.time.nanoTimestamp();
                            var iw_cnt: usize = 0;
                            var iw_compat_cnt: usize = 0;
                            var bw_cnt: usize = 0;
                            for (self.waiting.items) |wr| {
                                const moe_ok = (!self.hotswap_supported) or
                                    (effectiveTargetMode(wr.desired_moe_mode, self.default_moe_mode, self.current_moe_mode, self.cfg.allow_request_hotswap) == self.current_moe_mode);
                                if (!moe_ok) continue;
                                const loop_ok = (batch_loop_T == null) or (wr.loop_passes == batch_loop_T.?);
                                if (wr.priority != 0) {
                                    iw_cnt += 1;
                                    if (loop_ok) iw_compat_cnt += 1;
                                } else {
                                    bw_cnt += 1;
                                }
                            }
                            const pol = computeAdmissionPolicy(.{
                                .max_slots = self.max_slots,
                                .reserve_interactive_slots = self.reserve_interactive_slots,
                                .interactive_idle_window_ms = self.interactive_idle_window_ms,
                                .interactive_active = ia_now,
                                .background_active = ba_now,
                                .interactive_waiting = iw_cnt,
                                .interactive_compat_waiting = iw_compat_cnt,
                                .background_waiting = bw_cnt,
                                .has_active_constraint = (batch_loop_T != null),
                                .now_ns = now_pol_ns,
                                .last_interactive_ns = @as(i128, self.last_interactive_ns.load(.acquire)),
                            });
                            if (pol.drain_for_loop) {
                                drain_for_loop = true;
                                if (pol.interactive_preemption and !preemption_counted_for_drain) {
                                    _ = self.interactive_preemptions.fetchAdd(1, .monotonic);
                                    preemption_counted_for_drain = true;
                                }
                                if (!self.hasPendingAdminBarrierLocked()) self.waiting_flag.store(false, .release);
                            }
                            // Count policy-eligible waiting requests for solo fast-path & coalesced admission
                            var same_cnt: usize = 0;
                            var only_same: ?*GenRequest = null;
                            if (!drain_for_loop) {
                                for (self.waiting.items) |wr| {
                                    if (self.hotswap_supported) {
                                        const tm = effectiveTargetMode(wr.desired_moe_mode, self.default_moe_mode, self.current_moe_mode, self.cfg.allow_request_hotswap);
                                        if (tm != self.current_moe_mode) continue;
                                    }
                                    const loop_ok = (batch_loop_T == null) or (wr.loop_passes == batch_loop_T.?);
                                        const prio_ok = if (wr.priority != 0)
                                        (pol.allow_interactive and pol.max_interactive_admit > 0)
                                    else
                                        (pol.allow_background and pol.max_background_admit > 0);
                                    if (!loop_ok or !prio_ok) continue;
                                    same_cnt += 1;
                                    if (only_same == null) only_same = wr;
                                }
                                if ((active_loop_T != null) and same_cnt == 0 and (iw_cnt > 0 or (pol.allow_background and bw_cnt > 0))) {
                                    drain_for_loop = true;
                                    if (!self.hasPendingAdminBarrierLocked()) self.waiting_flag.store(false, .release);
                                } else if (same_cnt == 0 and bw_cnt > 0 and !pol.allow_background) {
                                    defer_for_priority = true;
                                }
                            }
                            // Preserve solo single-stream spec/devloop path for short cold prompts;
                            // Wave 2C: route cold long prompts (> prefill_chunk) directly into in-place slot prefill (1.0x peak VMM VRAM, 0 single->slot copy!).
                            const skip_for_solo_single = blk: {
                                if (stop_for_swap or drain_for_loop or same_cnt == 0) break :blk true;
                                if (active.items.len == 0 and prefilling.items.len == 0 and same_cnt == 1) {
                                    const only = only_same.?;
                                    const only_ph_on = self.resolveRequestPhotonPlan(only).enabled;
                                    const solo_long_inplace = (((self.cfg.prefill_chunk > 0 and only.prompt_tokens.len > self.cfg.prefill_chunk) or (only_ph_on and only.loop_passes == 1 and only.prompt_tokens.len >= self.photon_threshold)) and self.isEligibleForBatchPrefill(only));
                                    const want_devloop = (!reqRequiresUnifiedSlotSpec(only) and !only.hasVision() and !only.want_spec and !only.needs_sampling and only.loop_passes <= 1 and self.devloop != null);
                                    if (!solo_long_inplace and (only.want_spec or want_devloop)) break :blk true;
                                }
                                break :blk false;
                            };
                            if (!skip_for_solo_single) {
                                var active_sigs: [MAX_SLOTS]u64 = undefined;
                                var active_teams: [MAX_SLOTS]u64 = [_]u64{0} ** MAX_SLOTS;
                                var n_act_sigs: usize = 0;
                                for (active.items) |ar| {
                                    if (n_act_sigs < active_sigs.len) {
                                        active_sigs[n_act_sigs] = ar.domain_sig;
                                        active_teams[n_act_sigs] = ar.team_hash;
                                        n_act_sigs += 1;
                                    }
                                }
                                for (0..n_packed) |pi| {
                                    if (n_act_sigs < active_sigs.len) {
                                        active_sigs[n_act_sigs] = packed_reqs[pi].domain_sig;
                                        active_teams[n_act_sigs] = packed_reqs[pi].team_hash;
                                        n_act_sigs += 1;
                                    }
                                }
                                const now_aff_ns = std.time.nanoTimestamp();
                                var ia_cur = ia_now;
                                var ba_cur = ba_now;
                                var newly_admitted: usize = 0;
                                while (newly_admitted < max_new and self.waiting.items.len > 0) {
                                    const b_rem: usize = if (flat_pos < slot_budget) slot_budget - flat_pos else 0;
                                    if (!(b_rem >= TAIL_ABSORB_THRESHOLD or (flat_pos == 0 and b_rem > 0))) break;

                                    var iw_l: usize = 0;
                                    var iw_compat_l: usize = 0;
                                    var bw_l: usize = 0;
                                    for (self.waiting.items) |wr| {
                                        const moe_ok_l = (!self.hotswap_supported) or
                                            (effectiveTargetMode(wr.desired_moe_mode, self.default_moe_mode, self.current_moe_mode, self.cfg.allow_request_hotswap) == self.current_moe_mode);
                                        if (!moe_ok_l) continue;
                                        const loop_ok_l = (batch_loop_T == null) or (wr.loop_passes == batch_loop_T.?);
                                        if (wr.priority != 0) {
                                            iw_l += 1;
                                            if (loop_ok_l) iw_compat_l += 1;
                                        } else {
                                            bw_l += 1;
                                        }
                                    }
                                    const pol_l = computeAdmissionPolicy(.{
                                        .max_slots = self.max_slots,
                                        .reserve_interactive_slots = self.reserve_interactive_slots,
                                        .interactive_idle_window_ms = self.interactive_idle_window_ms,
                                        .interactive_active = ia_cur,
                                        .background_active = ba_cur,
                                        .interactive_waiting = iw_l,
                                        .interactive_compat_waiting = iw_compat_l,
                                        .background_waiting = bw_l,
                                        .has_active_constraint = (batch_loop_T != null),
                                        .now_ns = now_aff_ns,
                                        .last_interactive_ns = @as(i128, self.last_interactive_ns.load(.acquire)),
                                    });
                                    if (pol_l.drain_for_loop) {
                                        drain_for_loop = true;
                                        if (pol_l.interactive_preemption and !preemption_counted_for_drain) {
                                            _ = self.interactive_preemptions.fetchAdd(1, .monotonic);
                                            preemption_counted_for_drain = true;
                                        }
                                        break;
                                    }

                                    var first_elig: ?usize = null;
                                    var cands: [256]batch_affinity.WaitingCandidate = undefined;
                                    const max_w = @min(self.waiting.items.len, cands.len);
                                    for (self.waiting.items, 0..) |wr, wi| {
                                        const moe_ok = (!self.hotswap_supported) or
                                            (effectiveTargetMode(wr.desired_moe_mode, self.default_moe_mode, self.current_moe_mode, self.cfg.allow_request_hotswap) == self.current_moe_mode);
                                        const loop_ok = (batch_loop_T == null) or (wr.loop_passes == batch_loop_T.?);
                                                const prio_ok = if (wr.priority != 0)
                                            (pol_l.allow_interactive and pol_l.max_interactive_admit > 0)
                                        else
                                            (pol_l.allow_background and pol_l.max_background_admit > 0);
                                        const ok = moe_ok and loop_ok and prio_ok;
                                        if (ok and first_elig == null) first_elig = wi;
                                        if (wi < max_w) {
                                            cands[wi] = .{
                                                .sig = wr.domain_sig,
                                                .enqueued_ns = wr.submitted_ns,
                                                .eligible = ok,
                                                .team_hash = wr.team_hash,
                                            };
                                        }
                                    }
                                    const fifo_idx = first_elig orelse break;

                                    var pick_idx: usize = fifo_idx;
                                    var starv_ov = false;
                                    if (self.batch_affinity_enabled and self.waiting.items.len > 1 and n_act_sigs > 0) {
                                        if (batch_affinity.selectBestWaitingWithTeams(
                                            active_sigs[0..n_act_sigs],
                                            active_teams[0..n_act_sigs],
                                            cands[0..max_w],
                                            now_aff_ns,
                                            batch_affinity.DEFAULT_MAX_WAIT_NS,
                                            self.team_affinity_bonus,
                                        )) |sel| {
                                            pick_idx = sel.index;
                                            starv_ov = sel.starvation_override;
                                        }
                                    }

                                    const cand = self.waiting.items[pick_idx];
                                    if (!self.isEligibleForBatchPrefill(cand)) break;
                                    const take = computeSlotPrefillTake(cand.prompt_tokens.len, b_rem, flat_pos);
                                    if (take == 0) break;
                                    const popped = self.waiting.orderedRemove(pick_idx);
                                    if (starv_ov) {
                                        _ = self.affinity_starvation_overrides.fetchAdd(1, .monotonic);
                                    }
                                    if (pick_idx != fifo_idx) {
                                        _ = self.affinity_reorders.fetchAdd(1, .monotonic);
                                    }
                                    if (popped.priority != 0) {
                                        ia_cur += 1;
                                        self.last_interactive_ns.store(clampNsToI64(now_aff_ns), .release);
                                        preemption_counted_for_drain = false;
                                    } else {
                                        ba_cur += 1;
                                    }
                                    if (batch_loop_T == null) batch_loop_T = popped.loop_passes;
                                    if (n_act_sigs < active_sigs.len) {
                                        active_sigs[n_act_sigs] = popped.domain_sig;
                                        active_teams[n_act_sigs] = popped.team_hash;
                                        n_act_sigs += 1;
                                    }
                                    packed_reqs[n_packed] = popped;
                                    packed_takes[n_packed] = take;
                                    packed_is_final[n_packed] = (take == popped.prompt_tokens.len);
                                    packed_from_prefilling[n_packed] = false;
                                    flat_pos += take;
                                    n_packed += 1;
                                    newly_admitted += 1;
                                }
                            }
                            self.updatePriorityWaitingCountersLocked();
                            if (drain_for_loop and !self.hasPendingAdminBarrierLocked()) {
                                self.waiting_flag.store(false, .release);
                                self.interactive_waiting_flag.store(false, .release);
                            } else if (defer_for_priority and !self.hasPendingAdminBarrierLocked()) {
                                self.interactive_waiting_flag.store(false, .release);
                            } else if (self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked()) {
                                self.waiting_flag.store(false, .release);
                            }
                            self.cond_mu.unlock();
                        }

                        if (n_packed > 0) {
                            // Promote running solo decoder to a batch slot first
                            if (active.items.len == 1 and active.items[0].slot_id == -1) {
                                const solo = active.items[0];
                                const sid = self.allocNextFreeSlot();
                                _ = self.lib.strata_single_to_slot(self.eng_handle, sid, solo.pos);
                                self.grace_suffix.moveSlot(sid, -1);
                                solo.slot_id = sid;
                                solo.orbital_published_slot = -1;
                                self.attachBranchIfRequested(solo);
                                solo.batch_used = true;
                            }
                            // Strictly Opt-In Post-L2 PHOTON v5 Fast-Path for cold single long prompt (>= photon_threshold)!
                            const ph_plan_cold = if (n_packed == 1) self.resolveRequestPhotonPlan(packed_reqs[0]) else PhotonExecPlan{};
                            if (n_packed == 1 and !packed_from_prefilling[0] and ph_plan_cold.enabled and
                                packed_reqs[0].loop_passes == 1 and !packed_reqs[0].hasVision() and
                                packed_reqs[0].prompt_tokens.len >= self.photon_threshold and
                                (self.lib.strata_slot_prefill_photon_ex != null or self.lib.strata_slot_prefill_photon != null))
                            {
                                const r = packed_reqs[0];
                                const t0_ph = std.time.nanoTimestamp();
                                r.prefill_pos = 0;
                                r.prefill_t0_ns = t0_ph;
                                self.noteAdmitted(r, t0_ph);
                                r.prefix_cached_tokens = 0;
                                self.prefix_cache.misses += 1;
                                r.prefix_seen_repeat = self.prefix_cache.noteAndCheckRepeat(r.prompt_tokens);
                                r.slot_id = self.allocLowestFreeSlot();
                                self.attachBranchIfRequested(r);
                                r.batch_used = true;
                                r.photon_used = true;
                                if (self.lib.strata_set_slot_loop_passes) |sslp_fn| {
                                    _ = sslp_fn(self.eng_handle, r.slot_id, 1);
                                }
                                if (self.lib.strata_set_slot_loop_cd_omega) |sscd_fn| {
                                    _ = sscd_fn(self.eng_handle, r.slot_id, 0.0);
                                }
                                if (self.lib.strata_set_slot_yarn) |ssy_fn| {
                                    _ = ssy_fn(self.eng_handle, r.slot_id, r.need_ctx);
                                }
                                const want_l = needsHostGuardLogits(r);
                                const lptr: ?[*]f32 = if (want_l) batch_logits.ptr else null;
                                var ph_first: i32 = 0;
                                const rc_ph = self.callSlotPrefillPhoton(
                                    r.slot_id,
                                    r.prompt_tokens.ptr,
                                    @intCast(r.prompt_tokens.len),
                                    0,
                                    ph_plan_cold,
                                    &ph_first,
                                    lptr,
                                );
                                const t1_ph = std.time.nanoTimestamp();
                                const unsafe_ph = self.auditTelemetry() catch |err| {
                                    self.pushError(r, err);
                                    self.releaseSlot(r);
                                    r.release();
                                    self.updatePriorityActiveCounters(active.items, prefilling.items);
                                    break;
                                };
                                if (rc_ph <= 0) {
                                    self.pushError(r, error.BatchPrefillFailed);
                                    self.releaseSlot(r);
                                    r.release();
                                    self.updatePriorityActiveCounters(active.items, prefilling.items);
                                    break;
                                }
                                r.prefill_pos = r.prompt_tokens.len;
                                r.prefill_ms = @as(f64, @floatFromInt(t1_ph - r.prefill_t0_ns)) / 1_000_000.0;
                                self.recordCostPrefill(r.prompt_tokens.len, r.prefill_ms * 1_000.0, r.loop_passes);
                                const lrow: ?[]f32 = if (want_l) batch_logits[0..vocab_n] else null;
                                if (self.finalizeAdmittedSlotPrefill(r, ph_first, lrow, unsafe_ph)) {
                                    active.append(r) catch {
                                        self.releaseSlot(r);
                                        r.release();
                                    };
                                } else {
                                    self.releaseSlot(r);
                                    r.release();
                                }
                                self.updatePriorityActiveCounters(active.items, prefilling.items);
                                if (active.items.len > 0) break;
                                continue;
                            }
                            const t0_bp = std.time.nanoTimestamp();
                            var bp_sids: [MAX_SLOTS]i32 = undefined;
                            var bp_offs: [MAX_SLOTS + 1]i32 = undefined;
                            var bp_starts: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
                            var bp_first: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
                            var bp_flat: [MAX_SLOT_PREFILL_BATCH_TOKENS]i32 = undefined;
                            var any_final = false;
                            var any_samp = false;
                            bp_offs[0] = 0;
                            var copy_pos: usize = 0;
                            for (0..n_packed) |bi| {
                                const r = packed_reqs[bi];
                                const take = packed_takes[bi];
                                if (!packed_from_prefilling[bi]) {
                                    r.prefill_pos = 0;
                                    r.prefill_t0_ns = t0_bp;
                                    self.noteAdmitted(r, t0_bp);
                                    r.prefix_cached_tokens = 0;
                                    self.prefix_cache.misses += 1;
                                    r.prefix_seen_repeat = self.prefix_cache.noteAndCheckRepeat(r.prompt_tokens);
                                    r.slot_id = self.allocNextFreeSlot();
                                    r.orbital_published_slot = -1;
                                    self.attachBranchIfRequested(r);
                                    if (self.lib.strata_set_slot_loop_passes) |sslp_fn| {
                                        _ = sslp_fn(self.eng_handle, r.slot_id, @intCast(r.loop_passes));
                                    }
                                    if (self.lib.strata_set_slot_loop_cd_omega) |sscd_fn| {
                                        _ = sscd_fn(self.eng_handle, r.slot_id, r.loop_cd_omega);
                                    }
                                    if (self.lib.strata_set_slot_yarn) |ssy_fn| {
                                        _ = ssy_fn(self.eng_handle, r.slot_id, r.need_ctx);
                                    }
                                }
                                bp_sids[bi] = r.slot_id;
                                bp_starts[bi] = @intCast(r.prefill_pos);
                                @memcpy(bp_flat[copy_pos .. copy_pos + take], r.prompt_tokens[r.prefill_pos .. r.prefill_pos + take]);
                                copy_pos += take;
                                bp_offs[bi + 1] = @intCast(copy_pos);
                                if (packed_is_final[bi]) {
                                    any_final = true;
                                    if (needsHostGuardLogits(r)) any_samp = true;
                                }
                            }
                            const bp_fptr: ?[*]i32 = if (any_final) @as([*]i32, &bp_first) else null;
                            const bp_lptr: ?[*]f32 = if (any_final and any_samp) batch_logits.ptr else null;
                            // Tier 2B: Warm Grace X925 L3/SLC for upcoming prefill chunks concurrently with GPU prefill!
                            for (0..n_packed) |bi| {
                                if (!packed_is_final[bi]) {
                                    self.prefetchPleNextChunk(packed_reqs[bi].prompt_tokens, packed_reqs[bi].prefill_pos, packed_takes[bi]);
                                }
                            }
                            const rc_bp = bp_fn(
                                self.eng_handle,
                                @intCast(n_packed),
                                &bp_sids,
                                &bp_flat,
                                &bp_offs,
                                &bp_starts,
                                bp_fptr,
                                bp_lptr,
                            );
                            const t1_bp = std.time.nanoTimestamp();
                            self.recordCostPrefill(copy_pos, @as(f64, @floatFromInt(t1_bp - t0_bp)) / 1_000.0, packed_reqs[0].loop_passes);
                            const unsafe_bp = self.auditTelemetry() catch |err| {
                                for (0..n_packed) |bi| {
                                    const r = packed_reqs[bi];
                                    if (packed_from_prefilling[bi]) removePrefillingPtr(&prefilling, r);
                                    self.pushError(r, err);
                                    self.releaseSlot(r);
                                    r.release();
                                }
                                self.updatePriorityActiveCounters(active.items, prefilling.items);
                                break;
                            };
                            if (rc_bp != @as(i32, @intCast(n_packed))) {
                                for (0..n_packed) |bi| {
                                    const r = packed_reqs[bi];
                                    if (packed_from_prefilling[bi]) removePrefillingPtr(&prefilling, r);
                                    self.pushError(r, error.BatchPrefillFailed);
                                    self.releaseSlot(r);
                                    r.release();
                                }
                                self.updatePriorityActiveCounters(active.items, prefilling.items);
                                break;
                            }
                            for (0..n_packed) |bi| {
                                const r = packed_reqs[bi];
                                r.prefill_pos += packed_takes[bi];
                                if (packed_is_final[bi]) {
                                    if (packed_from_prefilling[bi]) removePrefillingPtr(&prefilling, r);
                                    r.prefill_ms = @as(f64, @floatFromInt(t1_bp - r.prefill_t0_ns)) / 1_000_000.0;
                                    const lrow: ?[]f32 = if (any_samp and needsHostGuardLogits(r)) batch_logits[bi * vocab_n .. (bi + 1) * vocab_n] else null;
                                    if (self.finalizeAdmittedSlotPrefill(r, bp_first[bi], lrow, unsafe_bp)) {
                                        active.append(r) catch {
                                            self.releaseSlot(r);
                                            r.release();
                                        };
                                    } else {
                                        self.releaseSlot(r);
                                        r.release();
                                    }
                                } else {
                                    if (self.isRequestCancelled(r)) {
                                        if (self.branch_mgr.isSlotCancelled(r.slot_id)) {
                                            self.finishRequest(r, unsafe_bp);
                                        }
                                        if (packed_from_prefilling[bi]) removePrefillingPtr(&prefilling, r);
                                        self.releaseSlot(r);
                                        r.release();
                                    } else {
                                        r.prefilling = true;
                                        r.batch_used = true;
                                        if (!packed_from_prefilling[bi]) {
                                            prefilling.append(r) catch {
                                                self.releaseSlot(r);
                                                r.release();
                                            };
                                        }
                                    }
                                }
                            }
                            self.updatePriorityActiveCounters(active.items, prefilling.items);
                            // Critical Yield Rule: yield to Step 4 after ONE chunked prefill pass whenever decoders are active
                            if (active.items.len > 0) break;
                            continue;
                        }
                    }
                }

                // Legacy fallback when `strata_slot_prefill_batch` is unavailable or `max_slots == 1`
                if (prefilling.items.len > 0) {
                    const preq = prefilling.items[0];
                    const res = self.advanceChunkedPrefill(preq, active.items.len > 0, active.items.len, scratch_logits);
                    switch (res) {
                        .prefilling => {},
                        .decoding => {
                            _ = prefilling.orderedRemove(0);
                            active.append(preq) catch {
                                self.releaseSlot(preq);
                                preq.release();
                            };
                        },
                        .finished => {
                            _ = prefilling.orderedRemove(0);
                            self.releaseSlot(preq);
                            preq.release();
                        },
                    }
                    self.updatePriorityActiveCounters(active.items, prefilling.items);
                    if (active.items.len > 0) break;
                    continue;
                }

                if (drain_for_swap) break;
                if (active.items.len >= self.max_slots) break;
                if (active.items.len > 0 and !self.waiting_flag.load(.acquire)) break;

                // Fallback admission for solo single-stream, prefix-cache hits, and system-prompt boundaries
                var next_req: ?*GenRequest = null;
                var n_wait_now: usize = 0;
                {
                    self.cond_mu.lock();
                    _ = self.compactCancelledWaitingLocked(null);
                    const now_fb_ns = std.time.nanoTimestamp();
                    var iw_fb: usize = 0;
                    var iw_compat_fb: usize = 0;
                    var bw_fb: usize = 0;
                    for (self.waiting.items) |wr| {
                        const moe_ok = (!self.hotswap_supported) or
                            (effectiveTargetMode(wr.desired_moe_mode, self.default_moe_mode, self.current_moe_mode, self.cfg.allow_request_hotswap) == self.current_moe_mode);
                        if (!moe_ok) continue;
                        const loop_ok = (active_loop_T == null) or (wr.loop_passes == active_loop_T.?);
                        if (wr.priority != 0) {
                            iw_fb += 1;
                            if (loop_ok) iw_compat_fb += 1;
                        } else {
                            bw_fb += 1;
                        }
                    }
                    const pol_fb = computeAdmissionPolicy(.{
                        .max_slots = self.max_slots,
                        .reserve_interactive_slots = self.reserve_interactive_slots,
                        .interactive_idle_window_ms = self.interactive_idle_window_ms,
                        .interactive_active = ia_now,
                        .background_active = ba_now,
                        .interactive_waiting = iw_fb,
                        .interactive_compat_waiting = iw_compat_fb,
                        .background_waiting = bw_fb,
                        .has_active_constraint = (active_loop_T != null),
                        .now_ns = now_fb_ns,
                        .last_interactive_ns = @as(i128, self.last_interactive_ns.load(.acquire)),
                    });

                    var first_match: ?usize = null;
                    var cands: [256]batch_affinity.WaitingCandidate = undefined;
                    for (self.waiting.items, 0..) |wr, wi| {
                        const moe_ok = (!self.hotswap_supported) or
                            (effectiveTargetMode(wr.desired_moe_mode, self.default_moe_mode, self.current_moe_mode, self.cfg.allow_request_hotswap) == self.current_moe_mode);
                        const loop_ok = (active_loop_T == null) or (wr.loop_passes == active_loop_T.?);
                        const prio_ok = if (wr.priority != 0)
                            (pol_fb.allow_interactive and pol_fb.max_interactive_admit > 0)
                        else
                            (pol_fb.allow_background and pol_fb.max_background_admit > 0);
                        const ok = (!pol_fb.drain_for_loop) and moe_ok and loop_ok and prio_ok;
                        if (ok) {
                            n_wait_now += 1;
                            if (first_match == null) first_match = wi;
                        }
                        if (wi < cands.len) {
                            cands[wi] = .{
                                .sig = wr.domain_sig,
                                .enqueued_ns = wr.submitted_ns,
                                .eligible = ok,
                                .team_hash = wr.team_hash,
                            };
                        }
                    }
                    if (self.hasPendingAdminBarrierLocked()) {
                        drain_for_swap = true;
                    } else if (pol_fb.drain_for_loop) {
                        drain_for_loop = true;
                        if (pol_fb.interactive_preemption and !preemption_counted_for_drain) {
                            _ = self.interactive_preemptions.fetchAdd(1, .monotonic);
                            preemption_counted_for_drain = true;
                        }
                        if (!self.hasPendingAdminBarrierLocked()) self.waiting_flag.store(false, .release);
                    } else if (first_match) |mi| {
                        var pick_idx: usize = mi;
                        if (self.batch_affinity_enabled and self.waiting.items.len > 1 and active.items.len > 0) {
                            var active_sigs: [MAX_SLOTS]u64 = undefined;
                            var active_teams: [MAX_SLOTS]u64 = [_]u64{0} ** MAX_SLOTS;
                            const n_act = @min(active.items.len, active_sigs.len);
                            for (0..n_act) |ai| {
                                active_sigs[ai] = active.items[ai].domain_sig;
                                active_teams[ai] = active.items[ai].team_hash;
                            }
                            const max_w = @min(self.waiting.items.len, cands.len);
                            if (batch_affinity.selectBestWaitingWithTeams(
                                active_sigs[0..n_act],
                                active_teams[0..n_act],
                                cands[0..max_w],
                                now_fb_ns,
                                batch_affinity.DEFAULT_MAX_WAIT_NS,
                                self.team_affinity_bonus,
                            )) |sel| {
                                pick_idx = sel.index;
                                if (sel.starvation_override) {
                                    _ = self.affinity_starvation_overrides.fetchAdd(1, .monotonic);
                                }
                                if (pick_idx != mi) {
                                    _ = self.affinity_reorders.fetchAdd(1, .monotonic);
                                }
                            }
                        }
                        next_req = self.waiting.orderedRemove(pick_idx);
                        if (next_req.?.priority != 0) {
                            self.last_interactive_ns.store(clampNsToI64(now_fb_ns), .release);
                            preemption_counted_for_drain = false;
                        }
                    } else if ((active_loop_T != null) and (iw_fb > 0 or (pol_fb.allow_background and bw_fb > 0))) {
                        drain_for_loop = true;
                        if (!self.hasPendingAdminBarrierLocked()) self.waiting_flag.store(false, .release);
                    } else if (bw_fb > 0 and !pol_fb.allow_background) {
                        defer_for_priority = true;
                    }
                    self.updatePriorityWaitingCountersLocked();
                    if (drain_for_loop and !self.hasPendingAdminBarrierLocked()) {
                        self.waiting_flag.store(false, .release);
                        self.interactive_waiting_flag.store(false, .release);
                    } else if (defer_for_priority and !self.hasPendingAdminBarrierLocked()) {
                        self.interactive_waiting_flag.store(false, .release);
                    } else if (self.waiting.items.len == 0 and !self.hasPendingAdminBarrierLocked()) {
                        self.waiting_flag.store(false, .release);
                    }
                    self.cond_mu.unlock();
                }
                const req = next_req orelse break;

                const need_unified = reqRequiresUnifiedSlotSpec(req);
                const want_devloop = (!need_unified and !req.hasVision() and !req.want_spec and !req.needs_sampling and req.loop_passes <= 1 and self.devloop != null);
                const short_solo = (self.max_slots == 1) or (self.cfg.prefill_chunk == 0) or (req.prompt_tokens.len <= self.cfg.prefill_chunk * 2);
                const solo_single = (active.items.len == 0 and prefilling.items.len == 0 and n_wait_now == 1 and short_solo and req.branch_group_id == null and (req.want_spec or want_devloop or need_unified or self.max_slots == 1));
                if (solo_single) {
                    const use_df2_solo = self.canUseUnconstrainedSoloDf2(req);
                    const solo_needs_ex = need_unified or req.needs_sampling or req.is_chat or req.in_thinking or req.hasVision() or
                        (computeThinkGuard(req).flags != 0) or (computeSpecThinkGuard(req).flags != 0) or
                        shouldBlockPrematureEos(req);
                    const use_v14_slot = (self.lib.strata_slot_spec_step_batch_ex != null and
                        (((self.model_cfg.has_mtp != 0 or self.cfg.has_dflash2) and req.want_spec) or solo_needs_ex) and
                        !use_df2_solo);
                    if (self.admitRequest(req, use_v14_slot, scratch_logits)) {
                        active.append(req) catch {
                            if (req.slot_id >= 0) self.releaseSlot(req) else self.releaseSingleSeq();
                            req.release();
                        };
                    } else {
                        if (req.slot_id >= 0) self.releaseSlot(req) else self.releaseSingleSeq();
                        req.release();
                    }
                    self.updatePriorityActiveCounters(active.items, prefilling.items);
                    break;
                }

                // Multi-user admission: promote any running solo request into a batch slot first!
                if (active.items.len == 1 and active.items[0].slot_id == -1) {
                    const solo = active.items[0];
                    const sid = self.allocNextFreeSlot();
                    _ = self.lib.strata_single_to_slot(self.eng_handle, sid, solo.pos);
                    self.grace_suffix.moveSlot(sid, -1);
                    solo.slot_id = sid;
                    solo.orbital_published_slot = -1;
                    self.attachBranchIfRequested(solo);
                    solo.batch_used = true;
                }

                const had_decoders = (active.items.len > 0);
                const res = self.admitChunkedStart(req, had_decoders and self.max_slots > 1, active.items.len, scratch_logits);
                switch (res) {
                    .decoding => {
                        active.append(req) catch {
                            if (req.slot_id >= 0) self.releaseSlot(req) else self.releaseSingleSeq();
                            req.release();
                        };
                    },
                    .prefilling => {
                        prefilling.append(req) catch {
                            if (req.slot_id >= 0) self.releaseSlot(req) else self.releaseSingleSeq();
                            req.release();
                        };
                    },
                    .finished => {
                        if (req.slot_id >= 0) self.releaseSlot(req) else self.releaseSingleSeq();
                        req.release();
                    },
                }
                self.updatePriorityActiveCounters(active.items, prefilling.items);
                if (active.items.len > 0) break;
            }

            if (active.items.len == 0) continue;

            // 4. Execute decode step(s)
            if (active.items.len == 1 and active.items[0].slot_id == -1) {
                // If another user arrived during solo prefill, admit immediately before starting a solo spec round!
                if (!drain_for_swap and !drain_for_loop and !defer_for_priority and self.max_slots > 1 and self.waiting_flag.load(.acquire)) continue;
                const req = active.items[0];
                const rem = if (req.n_gen > req.gen_ids.items.len) req.n_gen - req.gen_ids.items.len else 0;
                const solo_unconstrained = !req.needs_sampling and !req.is_chat and !req.in_thinking and !req.hasVision() and
                    !reqRequiresUnifiedSlotSpec(req) and (computeThinkGuard(req).flags == 0) and !shouldBlockPrematureEos(req);
                if (req.want_spec and rem > 0 and solo_unconstrained) {
                    req.spec_used = true;
                    spec_out_buf.resize(rem) catch {
                        self.pushError(req, error.OutOfMemory);
                        active.clearRetainingCapacity();
                        req.release();
                        continue;
                    };
                    var cb_ctx = SpecCbCtx{ .engine = self, .req = req };
                    const eos = self.tokenizer.eos_token_ids.items;
                    const eos_ptr: ?[*]const i32 = if (!req.ignore_eos and eos.len > 0) eos.ptr else null;
                    const eos_len: i32 = if (!req.ignore_eos) @intCast(eos.len) else 0;
                    self.publishGraceSuffixHints(-1, req);
                    const nw = self.lib.strata_spec_decode_stream(
                        self.eng_handle,
                        req.cur_tok,
                        req.pos,
                        @intCast(rem),
                        self.cfg.draft_k,
                        self.cfg.spec_min_p,
                        eos_ptr,
                        eos_len,
                        specStreamCallback,
                        &cb_ctx,
                        spec_out_buf.items.ptr,
                    );
                    if (nw > 0) {
                        req.pos += nw;
                        req.cur_tok = spec_out_buf.items[@intCast(nw - 1)];
                    }
                    const unsafe_tot = self.auditTelemetry() catch |err| {
                        self.pushError(req, err);
                        active.clearRetainingCapacity();
                        req.release();
                        self.releaseSingleSeq();
                        self.updatePriorityActiveCounters(active.items, prefilling.items);
                        continue;
                    };
                    if (req.done or req.gen_ids.items.len >= req.n_gen or req.cancelled.load(.acquire)) {
                        self.finishRequest(req, unsafe_tot);
                        active.clearRetainingCapacity();
                        req.release();
                        self.releaseSingleSeq();
                    }
                } else if (!req.needs_sampling and !needsHostGuardLogits(req) and !req.async_grammar_armed and
                    !reqRequiresUnifiedSlotSpec(req) and req.loop_passes <= 1 and rem > 0 and self.devloop != null and
                    self.lib.strata_devloop_launch_decode != null and self.lib.strata_devloop_finish != null)
                {
                    req.devloop_used = true;
                    const chunk_budget = @min(rem, self.devloop_cap);
                    spec_out_buf.resize(chunk_budget) catch {
                        self.pushError(req, error.OutOfMemory);
                        active.clearRetainingCapacity();
                        req.release();
                        continue;
                    };
                    const eos = self.tokenizer.eos_token_ids.items;
                    const dl_ignore: i32 = if (req.ignore_eos) 1 else 0;
                    const rc_l = self.lib.strata_devloop_launch_decode.?(
                        self.devloop.?,
                        req.cur_tok,
                        req.pos,
                        @intCast(chunk_budget),
                        dl_ignore,
                        if (!req.ignore_eos and eos.len > 0) eos.ptr else null,
                        if (!req.ignore_eos) @intCast(eos.len) else 0,
                    );
                    var gen_cnt: i32 = 0;
                    var stop_reason: i32 = 0;
                    const rc_f = if (rc_l == 0)
                        self.lib.strata_devloop_finish.?(
                            self.devloop.?,
                            spec_out_buf.items.ptr,
                            &gen_cnt,
                            &stop_reason,
                            null,
                            null,
                        )
                    else
                        -1;
                    if (rc_l != 0 or rc_f != 0) {
                        self.pushError(req, error.DeviceLoopFailed);
                        active.clearRetainingCapacity();
                        req.release();
                        self.updatePriorityActiveCounters(active.items, prefilling.items);
                        continue;
                    }
                    const cnt: usize = @intCast(@max(@as(i32, 0), gen_cnt));
                    var done_now = false;
                    self.beginBurstDeltaCoalesce(req);
                    {
                        defer self.endBurstDeltaCoalesce(req);
                        for (0..cnt) |j| {
                            const nt = spec_out_buf.items[j];
                            req.pos += 1;
                            req.cur_tok = nt;
                            if (self.acceptToken(req, nt) or req.cancelled.load(.acquire)) {
                                done_now = true;
                                break;
                            }
                        }
                    }
                    const unsafe_tot = self.auditTelemetry() catch |err| {
                        self.pushError(req, err);
                        active.clearRetainingCapacity();
                        req.release();
                        self.releaseSingleSeq();
                        self.updatePriorityActiveCounters(active.items, prefilling.items);
                        continue;
                    };
                    if (done_now or req.done or req.gen_ids.items.len >= req.n_gen or req.cancelled.load(.acquire)) {
                        self.finishRequest(req, unsafe_tot);
                        active.clearRetainingCapacity();
                        req.release();
                        self.releaseSingleSeq();
                    }
                } else {
                    const lptr: ?[*]f32 = if (needsHostGuardLogits(req)) scratch_logits.ptr else null;
                    const t0_solo_dec = std.time.nanoTimestamp();
                    var nt = self.lib.strata_step(self.eng_handle, req.cur_tok, req.pos, lptr);
                    const t1_solo_dec = std.time.nanoTimestamp();
                    self.recordCostDecode(1, @as(f64, @floatFromInt(t1_solo_dec - t0_solo_dec)) / 1_000.0);
                    req.pos += 1;
                    if (needsHostGuardLogits(req)) {
                        nt = self.selectTokenFromLogits(req, scratch_logits) catch |err| {
                            self.pushError(req, err);
                            active.clearRetainingCapacity();
                            req.release();
                            self.releaseSingleSeq();
                            self.updatePriorityActiveCounters(active.items, prefilling.items);
                            continue;
                        };
                    }
                    req.cur_tok = nt;
                    if (req.needs_sampling and req.repetition_penalty != 1.0) {
                        req.seen_tokens.put(nt, {}) catch {};
                    }
                    const done_now = self.acceptToken(req, nt);
                    const unsafe_tot = self.auditTelemetry() catch |err| {
                        self.pushError(req, err);
                        active.clearRetainingCapacity();
                        req.release();
                        self.releaseSingleSeq();
                        self.updatePriorityActiveCounters(active.items, prefilling.items);
                        continue;
                    };
                    if (done_now or req.cancelled.load(.acquire)) {
                        self.finishRequest(req, unsafe_tot);
                        active.clearRetainingCapacity();
                        req.release();
                        self.releaseSingleSeq();
                    }
                }
                self.updatePriorityActiveCounters(active.items, prefilling.items);
            } else {
                // Continuous batched step across B_all = active.items.len slots (up to MAX_SLOTS = 64) simultaneously.
                const B_all = active.items.len;
                var dispatch_flags: [MAX_SLOTS]BatchSlotDispatchFlags = undefined;
                for (active.items, 0..) |r, idx| {
                    const legacy_active = if (r.tool_grammar) |*g| g.isActive() else false;
                    dispatch_flags[idx] = .{
                        .want_spec = r.want_spec,
                        .needs_sampling = r.needs_sampling,
                        .needs_host_guard_logits = needsHostGuardLogits(r),
                        .repetition_penalty_non_unit = (r.repetition_penalty != 1.0),
                        .legacy_grammar_active = legacy_active,
                        .async_grammar_armed = r.async_grammar_armed,
                        .host_grammar_active = (!r.in_thinking and (r.pending_async_eval != null or r.async_grammar_host_eval != null)),
                    };
                }

                const has_v14_ex = (self.lib.strata_slot_spec_step_batch_ex != null);
                const has_grammar_bitmaps = (self.lib.strata_slot_set_grammar_bitmaps != null);
                const df2_all_eligible = (self.cfg.has_dflash2 and B_all <= BATCH_SPEC_DEVLOOP_MAX_B);
                const adapt_all_active = (self.cfg.adaptive_batch_draft_k and B_all >= 2);
                const max_dk_all: i32 = if (adapt_all_active)
                    computeAdaptiveBatchDraftK(B_all, self.cfg.draft_k)
                else if (df2_all_eligible)
                    @min(@as(i32, if (B_all == 1) 15 else 7), @max(self.cfg.draft_k, self.cfg.batch_draft_k))
                else if (B_all == 1)
                    @max(self.cfg.draft_k, self.cfg.batch_draft_k)
                else
                    self.cfg.batch_draft_k;

                const plan = planBatchDispatch(
                    dispatch_flags[0..B_all],
                    has_v14_ex,
                    has_grammar_bitmaps,
                    max_dk_all,
                    self.model_cfg.has_mtp != 0 or df2_all_eligible,
                );

                if (plan.mode == .fail_closed_async_unavailable) {
                    var w_fc: usize = 0;
                    for (active.items) |r_fc| {
                        if (r_fc.async_grammar_armed) {
                            self.pushError(r_fc, error.AsyncGrammarDispatchUnavailable);
                            self.releaseSlot(r_fc);
                            r_fc.release();
                        } else {
                            active.items[w_fc] = r_fc;
                            w_fc += 1;
                        }
                    }
                    active.items.len = w_fc;
                    self.updatePriorityActiveCounters(active.items, prefilling.items);
                    continue;
                }

                var active_done: [MAX_SLOTS]bool = [_]bool{false} ** MAX_SLOTS;
                var active_errored: [MAX_SLOTS]bool = [_]bool{false} ** MAX_SLOTS;
                var any_finishing_tick = false;

                if (plan.gpu_len > 0) {
                    const B = plan.gpu_len;
                    var gpu_reqs: [MAX_SLOTS]*GenRequest = undefined;
                    var slot_ids: [MAX_SLOTS]i32 = undefined;
                    var toks: [MAX_SLOTS]i32 = undefined;
                    var positions: [MAX_SLOTS]i32 = undefined;
                    var need_logits = false;
                    var all_want_spec = true;
                    var any_legacy_grammar_active = false;
                    var any_async_grammar_active = false;
                    var was_async_armed: [MAX_SLOTS]bool = [_]bool{false} ** MAX_SLOTS;
                    for (0..B) |idx| {
                        const orig_i = plan.gpu_indices[idx];
                        const r = active.items[orig_i];
                        gpu_reqs[idx] = r;
                        slot_ids[idx] = r.slot_id;
                        toks[idx] = r.cur_tok;
                        positions[idx] = r.pos;
                        if (r.needs_sampling) need_logits = true;
                        if (!r.want_spec) all_want_spec = false;
                        if (r.tool_grammar) |*g| {
                            if (g.isActive()) any_legacy_grammar_active = true;
                        }
                        if (r.async_grammar_armed) {
                            any_async_grammar_active = true;
                            was_async_armed[idx] = true;
                        }
                    }
                    const gpu_slice = gpu_reqs[0..B];
                    const df2_batch_eligible = (self.cfg.has_dflash2 and B <= BATCH_SPEC_DEVLOOP_MAX_B);
                    const adapt_batch_k_active = (self.cfg.adaptive_batch_draft_k and B >= 2);
                    const adapt_batch_k: i32 = if (adapt_batch_k_active)
                        computeAdaptiveBatchDraftK(B, self.cfg.draft_k)
                    else
                        0;
                    const max_dk_cfg: i32 = if (adapt_batch_k_active)
                        adapt_batch_k
                    else if (df2_batch_eligible)
                        @min(@as(i32, if (B == 1) 15 else 7), @max(self.cfg.draft_k, self.cfg.batch_draft_k))
                    else if (B == 1)
                        @max(self.cfg.draft_k, self.cfg.batch_draft_k)
                    else
                        self.cfg.batch_draft_k;
                    const use_batched_mtp = (max_dk_cfg > 0 and
                        (self.model_cfg.has_mtp != 0 or df2_batch_eligible) and
                        all_want_spec and
                        (has_v14_ex or (!need_logits and !any_async_grammar_active)));

                    var slot_params: [MAX_SLOTS]cabi.SlotSpecParams = undefined;
                    var n_gram_rows: usize = 0;
                    var all_force_dk0 = true;
                    var bitmap_upload_failed = false;
                    if (self.lib.strata_slot_spec_step_batch_ex != null) {
                        for (gpu_slice, 0..) |r, idx| {
                            const tg = computeSpecThinkGuard(r);
                            const gram_active = if (r.tool_grammar) |*g| g.isActive() else false;
                            const use_gram_draft_cb = self.grammar_draft_cb_registered and self.grammar_spec_enabled;
                            const td = tool_gram.computeSlotToolMaskDecisionV2(
                                r.in_thinking,
                                r.pending_think_close != .none,
                                r.ban_in_think_tok,
                                r.ban_tool_call_always,
                                r.tool_grammar != null,
                                gram_active,
                                use_gram_draft_cb,
                            );
                            const ag_flags = computeAsyncGrammarFlags(r.in_thinking, r.async_grammar_wanted, r.async_grammar_armed);
                            var eff_flags: i32 = tg.flags | td.extra_flags | ag_flags.extra_flags;
                            var row_base: i32 = -1;
                            const need_hard_loop_break = (r.in_thinking and r.think_guard_enabled and
                                (r.pending_think_close != .none or
                                 (r.rep_loop_count >= 12 and r.think_tokens >= 64)));
                            const need_loop_cap = shouldCapSlotMaxKForLoopGuard(
                                r.think_guard_enabled,
                                r.in_thinking,
                                r.think_converged,
                                r.rep_loop_count,
                                r.think_tokens,
                                r.n_gen,
                                r.gen_ids.items.len,
                                max_dk_cfg,
                                r.ignore_eos,
                                r.content_rep_loop_count,
                            );
                            var smax_k: i32 = if (!r.want_spec or td.slot_max_k < 0 or need_hard_loop_break)
                                @as(i32, -1)
                            else if (need_loop_cap)
                                @as(i32, 1)
                            else
                                td.slot_max_k;
                            if (td.needs_grammar_bitmap) {
                                if (r.tool_grammar) |*g| {
                                    const row_slice = grammar_bitmap_host[n_gram_rows * gram_words .. (n_gram_rows + 1) * gram_words];
                                    const allowed = g.fillBitmask(&self.vocab_grammar_idx, row_slice);
                                    if (allowed > 0) {
                                        row_base = @intCast(n_gram_rows);
                                        n_gram_rows += 1;
                                    } else {
                                        // Deadlock safeguard already logged & disabled grammar; fall back to unconstrained
                                        eff_flags &= ~tool_gram.MASK_BIT_GRAMMAR_BITMAP;
                                        smax_k = if (need_loop_cap) @as(i32, 1) else @as(i32, 0);
                                    }
                                }
                            }
                            if (smax_k >= 0) all_force_dk0 = false;
                            const eff_t_f64: f64 = effectiveTemperature(r);
                            const eff_temp: f32 = if (r.top_k == 1 or eff_t_f64 <= 0.0) 0.0 else @floatCast(eff_t_f64);
                            if (r.in_thinking) {
                                if (eff_t_f64 != r.temperature or r.think_converge or (tg.flags & 4) != 0) eff_flags |= 16;
                            }
                            const round_seed: u64 = r.spec_seed ^
                                (r.spec_round *% 0x9E3779B97F4A7C15) ^
                                (@as(u64, @intCast(@max(@as(i32, 0), r.pos))) *% 0xBF58476D1CE4E5B9);
                            r.spec_round +%= 1;
                            slot_params[idx] = .{
                                .temp = eff_temp,
                                .top_p = @floatCast(r.top_p),
                                .top_k = r.top_k,
                                .min_p = @floatCast(r.min_p),
                                .rng_seed = round_seed,
                                .accept_top_k = r.accept_top_k orelse (if (self.cfg.spec_mode == .fast) @as(i32, 3) else @as(i32, 1)),
                                .accept_margin = r.accept_margin orelse (if (self.cfg.spec_mode == .fast) @as(f32, 2.0) else @as(f32, 0.0)),
                                .accept_soft = r.accept_soft orelse (if (self.cfg.spec_mode == .fast) @as(f32, 0.35) else @as(f32, 0.0)),
                                .think_mask_flags = eff_flags,
                                .think_close_bias = tg.bias,
                                .mtp_sample = 1,
                                .ban_tok_id = td.ban_tok_id,
                                .grammar_row_base = row_base,
                                .slot_max_k = smax_k,
                            };
                        }
                        if (n_gram_rows > 0) {
                            if (self.lib.strata_slot_set_grammar_bitmaps) |set_bm_fn| {
                                if (set_bm_fn(self.eng_handle, grammar_bitmap_host.ptr, @intCast(n_gram_rows), @intCast(gram_words)) < 0) {
                                    std.log.err("[ZIG-STRATA] strata_slot_set_grammar_bitmaps failed for {d} rows; failing affected grammar requests", .{n_gram_rows});
                                    for (gpu_slice, 0..) |r_bm, idx_bm| {
                                        if (slot_params[idx_bm].grammar_row_base >= 0) {
                                            const orig_i = plan.gpu_indices[idx_bm];
                                            self.pushError(r_bm, error.GrammarBitmapUploadFailed);
                                            active_done[orig_i] = true;
                                            active_errored[orig_i] = true;
                                            any_finishing_tick = true;
                                        }
                                    }
                                    bitmap_upload_failed = true;
                                }
                            }
                        }
                    } else {
                        all_force_dk0 = false;
                    }

                    if (!bitmap_upload_failed) {
                        var dk: i32 = if (!use_batched_mtp or all_force_dk0)
                            @as(i32, 0)
                        else if (adapt_batch_k_active) blk_adp: {
                            var max_alpha: f32 = 0.0;
                            for (gpu_slice) |r| max_alpha = @max(max_alpha, r.spec_ema_alpha);
                            break :blk_adp if (max_alpha >= 0.52)
                                @max(@as(i32, 1), adapt_batch_k)
                            else
                                self.chooseAdaptiveDraftK(gpu_slice, max_dk_cfg);
                        } else if (has_v14_ex)
                            self.chooseAdaptiveDraftK(gpu_slice, max_dk_cfg)
                        else
                            @max(@as(i32, 1), @min(@as(i32, 8), self.cfg.batch_draft_k));

                        if (B >= 2 and B <= BATCH_SPEC_DEVLOOP_MAX_B and dk >= 2 and use_batched_mtp and !all_force_dk0 and
                            has_v14_ex and self.cfg.adaptive_depth and self.lib.strata_slot_spec_step_batch_ex != null)
                        {
                            var wf_alphas: [MAX_SLOTS]f32 = undefined;
                            var wf_fixed: [MAX_SLOTS]i32 = undefined;
                            var wf_rems: [MAX_SLOTS]usize = undefined;
                            var wf_out_k: [MAX_SLOTS]i32 = undefined;
                            var wf_any_sampled = false;
                            var wf_max_t: u8 = 1;
                            for (gpu_slice, 0..) |r, idx| {
                                wf_alphas[idx] = r.spec_ema_alpha;
                                wf_fixed[idx] = slot_params[idx].slot_max_k;
                                wf_rems[idx] = if (r.n_gen > r.gen_ids.items.len) r.n_gen - r.gen_ids.items.len else 1;
                                if (slot_params[idx].temp > 0.0) wf_any_sampled = true;
                                if (r.loop_passes > wf_max_t) wf_max_t = r.loop_passes;
                            }
                            if (chooseWaterFillRaggedK(
                                wf_alphas[0..B],
                                wf_fixed[0..B],
                                wf_rems[0..B],
                                dk,
                                max_dk_cfg,
                                wf_max_t,
                                self.cfg.has_dflash2,
                                wf_any_sampled,
                                wf_out_k[0..B],
                            )) |rag_max_k| {
                                dk = rag_max_k;
                                for (0..B) |idx| {
                                    if (slot_params[idx].slot_max_k == 0) {
                                        slot_params[idx].slot_max_k = wf_out_k[idx];
                                    }
                                }
                            }
                        }

                        if (use_batched_mtp and dk > 0) {
                            for (gpu_slice) |r_h| {
                                self.publishGraceSuffixHints(r_h.slot_id, r_h);
                            }
                        }

                        var gpu_step_handled = false;

                        // On-device CUDA 13.0 conditional graph speculative loop (B=1)
                        if (B == 1 and dk >= 3 and self.cfg.has_dflash2 and
                            isDevloopEligibleForGrammar(any_legacy_grammar_active, any_async_grammar_active) and
                            !all_force_dk0 and self.lib.strata_slot_spec_devloop != null)
                        {
                            const r0 = gpu_slice[0];
                            const orig0 = plan.gpu_indices[0];
                            var sp0 = slot_params[0];
                            if (r0.in_thinking) sp0.think_mask_flags |= 16;
                            const rem0: usize = if (r0.n_gen > r0.gen_ids.items.len) r0.n_gen - r0.gen_ids.items.len else 0;
                            if (rem0 >= 4 and sp0.accept_top_k <= 1 and
                                sp0.slot_max_k >= 0 and
                                !(self.max_slots > 1 and self.interactive_waiting_flag.load(.acquire)) and
                                !self.admin_barrier_flag.load(.acquire) and
                                !self.stop_flag.load(.acquire))
                            {
                                var dl_toks: [256]i32 = undefined;
                                var dl_eos_saves: i32 = 0;
                                const eos_slice = self.tokenizer.eos_token_ids.items;
                                const eos_ptr: ?[*]const i32 = if (eos_slice.len > 0) eos_slice.ptr else null;
                                const n_eos_i32: i32 = @intCast(@min(eos_slice.len, @as(usize, 8)));
                                const blk_eos: i32 = if (shouldBlockPrematureEos(r0)) 1 else 0;
                                const think_max_rds: i32 = self.think_max_rds;
                                const think_dk_dl: i32 = self.think_dk_dl;
                                const out_max_rds: i32 = self.out_max_rds_override orelse if (self.cfg.has_dflash2)
                                    DEVLOOP_DEFAULT_MAX_RDS
                                else if (positions[0] >= 384 and self.model_cfg.suffix_lookup != 0)
                                    3
                                else
                                    DEVLOOP_DEFAULT_MAX_RDS;
                                const out_dk_dl: i32 = self.out_dk_dl;
                                const raw_dk_dl: i32 = @max(self.cfg.draft_k, self.cfg.batch_draft_k);
                                const dk_dl: i32 = if (sp0.slot_max_k == 0) (if (r0.in_thinking) @min(raw_dk_dl, think_dk_dl) else @min(max_dk_cfg, out_dk_dl)) else dk;
                                const target_max_rds: i32 = if (r0.in_thinking) think_max_rds else out_max_rds;
                                const max_rds: i32 = clampDevloopMaxRoundsForThinkGuard(
                                    computeDevloopMaxRoundsEx(
                                        target_max_rds,
                                        dk_dl,
                                        r0.devloop_bursts,
                                        r0.photon_used and self.photon_decode_lazy and r0.gen_ids.items.len < 24,
                                        self.max_slots == 1,
                                        r0.stops.len > 0,
                                    ),
                                    sp0.think_close_bias,
                                    r0.rep_loop_count,
                                );
                                const bud0: i32 = @intCast(@min(rem0, @as(usize, DEVLOOP_MAX_BURST_TOKS)));
                                const ag_ep_before_dl = if (was_async_armed[0]) self.asyncGrammarReqEpoch() else 0;
                                const t0_dl = std.time.nanoTimestamp();
                                const rc_dl: i32 = if (r0.ponder_on_fork and r0.loop_passes >= 2 and self.lib.strata_slot_ponder_on_fork != null) blk_pf: {
                                    const rc_pf = self.lib.strata_slot_ponder_on_fork.?(
                                        self.eng_handle,
                                        slot_ids[0],
                                        toks[0],
                                        positions[0],
                                        dk_dl,
                                        max_rds,
                                        bud0,
                                        &sp0,
                                        eos_ptr,
                                        n_eos_i32,
                                        if (r0.ignore_eos) 1 else 0,
                                        blk_eos,
                                        r0.ponder_tau,
                                        r0.ponder_omega,
                                        &dl_toks,
                                        &dl_eos_saves,
                                    );
                                    if (rc_pf > 0) {
                                        r0.ponder_used = true;
                                        break :blk_pf rc_pf;
                                    }
                                    if (rc_pf < -1) break :blk_pf rc_pf;
                                    break :blk_pf self.lib.strata_slot_spec_devloop.?(
                                        self.eng_handle,
                                        slot_ids[0],
                                        toks[0],
                                        positions[0],
                                        dk_dl,
                                        max_rds,
                                        bud0,
                                        &sp0,
                                        eos_ptr,
                                        n_eos_i32,
                                        if (r0.ignore_eos) 1 else 0,
                                        blk_eos,
                                        &dl_toks,
                                        &dl_eos_saves,
                                    );
                                } else self.lib.strata_slot_spec_devloop.?(
                                    self.eng_handle,
                                    slot_ids[0],
                                    toks[0],
                                    positions[0],
                                    dk_dl,
                                    max_rds,
                                    bud0,
                                    &sp0,
                                    eos_ptr,
                                    n_eos_i32,
                                    if (r0.ignore_eos) 1 else 0,
                                    blk_eos,
                                    &dl_toks,
                                    &dl_eos_saves,
                                );
                                if (rc_dl < -1) {
                                    // Hard fail-closed error (e.g. -13 async grammar timeout/abort/deadlock):
                                    // terminate slot cleanly rather than falling through to unconstrained decode.
                                    self.pushError(r0, if (was_async_armed[0] or rc_dl == STRATA_ERR_ASYNC_GRAMMAR_FAIL_CLOSED)
                                        error.AsyncGrammarFailedClosed
                                    else
                                        error.DeviceLoopFailed);
                                    active_done[orig0] = true;
                                    active_errored[orig0] = true;
                                    any_finishing_tick = true;
                                    gpu_step_handled = true;
                                } else if (rc_dl > 0) {
                                    const t1_dl = std.time.nanoTimestamp();
                                    const dl_us = @as(f64, @floatFromInt(t1_dl - t0_dl)) / 1_000.0;
                                    self.recordCostDecode(1, dl_us / @as(f64, @floatFromInt(@max(@as(i32, 1), max_rds))));
                                    self.branch_mgr.recordSlotDecodeStep(r0.slot_id);
                                    r0.spec_used = true;
                                    r0.devloop_bursts +|= 1;
                                    if (!r0.in_thinking and dl_eos_saves > 0) r0.eos_guard_saves += @intCast(dl_eos_saves);
                                    const n_emit: usize = @intCast(rc_dl);
                                    const last_dl = dl_toks[n_emit - 1];
                                    const was_thinking = r0.in_thinking;
                                    var done0 = false;
                                    self.beginBurstDeltaCoalesce(r0);
                                    {
                                        defer self.endBurstDeltaCoalesce(r0);
                                        for (0..n_emit) |j| {
                                            const nt = dl_toks[j];
                                            r0.pos += 1;
                                            r0.cur_tok = nt;
                                            if (self.acceptToken(r0, nt) or self.isRequestCancelled(r0)) {
                                                done0 = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (!done0 and was_async_armed[0]) {
                                        const ag_ep_after_dl = self.asyncGrammarReqEpoch();
                                        if (ag_ep_after_dl == ag_ep_before_dl + 1) {
                                            self.confirmAsyncGrammarCommitted(r0, ag_ep_after_dl, dl_toks[0..n_emit]);
                                        }
                                    }
                                    if (!done0 and n_emit < @as(usize, @intCast(bud0)) and !(was_thinking and last_dl == 248069)) {
                                        const avg_tok_rd: f32 = @as(f32, @floatFromInt(n_emit)) / @as(f32, @floatFromInt(max_rds));
                                        const avg_acc: f32 = @max(0.0, @min(@as(f32, @floatFromInt(dk)), avg_tok_rd - 1.0));
                                        const avg_tr: f32 = @min(@as(f32, @floatFromInt(dk)), avg_acc + 1.0);
                                        r0.spec_ema_acc = 0.70 * r0.spec_ema_acc + 0.30 * avg_acc * 4.0;
                                        r0.spec_ema_trials = 0.70 * r0.spec_ema_trials + 0.30 * avg_tr * 4.0;
                                        if (r0.spec_ema_trials > 1e-4) {
                                            r0.spec_ema_alpha = @max(0.05, @min(0.995, r0.spec_ema_acc / r0.spec_ema_trials));
                                        }
                                    }
                                    if (done0) {
                                        active_done[orig0] = true;
                                        any_finishing_tick = true;
                                    }
                                    batch_telem_steps += 1;
                                    gpu_step_handled = true;
                                }
                            }
                        }

                        // Batched B=2..32 on-device CUDA 13.0 conditional graph speculative loop
                        if (!gpu_step_handled and B >= 2 and B <= BATCH_SPEC_DEVLOOP_MAX_B and dk >= 2 and self.cfg.has_dflash2 and
                            isDevloopEligibleForGrammar(any_legacy_grammar_active, any_async_grammar_active) and
                            !all_force_dk0 and !self.interactive_waiting_flag.load(.acquire) and
                            self.lib.strata_slot_spec_devloop_batch != null)
                        {
                            var b_ok = true;
                            var b_buds: [MAX_SLOTS]i32 = undefined;
                            var b_ign: [MAX_SLOTS]i32 = undefined;
                            var b_blk: [MAX_SLOTS]i32 = undefined;
                            var b_sp: [MAX_SLOTS]cabi.SlotSpecParams = undefined;
                            var max_b_rds: i32 = 4;
                            for (gpu_slice, 0..) |r, idx| {
                                const rem_i: usize = if (r.n_gen > r.gen_ids.items.len) r.n_gen - r.gen_ids.items.len else 0;
                                b_sp[idx] = slot_params[idx];
                                if (r.in_thinking) b_sp[idx].think_mask_flags |= 16;
                                if (rem_i < 4 or r.stops.len != 0 or b_sp[idx].temp > 0.0 or
                                    b_sp[idx].accept_top_k > 1 or b_sp[idx].slot_max_k != 0)
                                {
                                    b_ok = false;
                                    break;
                                }
                                max_b_rds = clampDevloopMaxRoundsForThinkGuard(max_b_rds, b_sp[idx].think_close_bias, r.rep_loop_count);
                                b_buds[idx] = @intCast(@min(rem_i, @as(usize, 64)));
                                b_ign[idx] = if (r.ignore_eos) 1 else 0;
                                b_blk[idx] = if (shouldBlockPrematureEos(r)) 1 else 0;
                            }
                            if (b_ok) {
                                const b_stride: i32 = 64;
                                var b_out_toks: [MAX_SLOTS * 64]i32 = undefined;
                                var b_out_cnts: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
                                var b_eos_saves: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
                                const eos_slice = self.tokenizer.eos_token_ids.items;
                                const eos_ptr: ?[*]const i32 = if (eos_slice.len > 0) eos_slice.ptr else null;
                                const n_eos_i32: i32 = @intCast(@min(eos_slice.len, @as(usize, 8)));
                                const ag_ep_before_bdl = if (any_async_grammar_active) self.asyncGrammarReqEpoch() else 0;
                                const t0_bdl = std.time.nanoTimestamp();
                                const rc_bdl = self.lib.strata_slot_spec_devloop_batch.?(
                                    self.eng_handle,
                                    @intCast(B),
                                    &slot_ids,
                                    &toks,
                                    &positions,
                                    dk,
                                    max_b_rds,
                                    &b_buds,
                                    &b_sp,
                                    eos_ptr,
                                    n_eos_i32,
                                    &b_ign,
                                    &b_blk,
                                    b_stride,
                                    &b_out_toks,
                                    &b_out_cnts,
                                    &b_eos_saves,
                                );
                                if (rc_bdl < -1) {
                                    for (gpu_slice, 0..) |r, idx| {
                                        if (was_async_armed[idx] or !any_async_grammar_active) {
                                            const orig_i = plan.gpu_indices[idx];
                                            self.pushError(r, if (was_async_armed[idx] or rc_bdl == STRATA_ERR_ASYNC_GRAMMAR_FAIL_CLOSED)
                                                error.AsyncGrammarFailedClosed
                                            else
                                                error.DeviceLoopFailed);
                                            active_done[orig_i] = true;
                                            active_errored[orig_i] = true;
                                            any_finishing_tick = true;
                                        }
                                    }
                                    gpu_step_handled = true;
                                } else if (rc_bdl > 0) {
                                    const t1_bdl = std.time.nanoTimestamp();
                                    const ag_ep_after_bdl = if (any_async_grammar_active) self.asyncGrammarReqEpoch() else 0;
                                    const confirm_bdl_epoch: u64 = if (rc_bdl == 1 and ag_ep_after_bdl == ag_ep_before_bdl + 1) ag_ep_after_bdl else 0;
                                    const bdl_us = @as(f64, @floatFromInt(t1_bdl - t0_bdl)) / 1_000.0;
                                    self.recordCostDecode(B, bdl_us / @as(f64, @floatFromInt(rc_bdl)));
                                    const rds_f: f32 = @floatFromInt(rc_bdl);
                                    for (gpu_slice, 0..) |r, idx| {
                                        const orig_i = plan.gpu_indices[idx];
                                        self.branch_mgr.recordSlotDecodeStep(r.slot_id);
                                        r.spec_used = true;
                                        if (!r.in_thinking and b_eos_saves[idx] > 0) r.eos_guard_saves += @intCast(b_eos_saves[idx]);
                                        const ng: usize = @intCast(@max(@as(i32, 0), @min(b_out_cnts[idx], b_stride)));
                                        var d_i = false;
                                        self.beginBurstDeltaCoalesce(r);
                                        {
                                            defer self.endBurstDeltaCoalesce(r);
                                            for (0..ng) |j| {
                                                const nt = b_out_toks[idx * @as(usize, @intCast(b_stride)) + j];
                                                r.pos += 1;
                                                r.cur_tok = nt;
                                                if (self.acceptToken(r, nt) or self.isRequestCancelled(r)) {
                                                    d_i = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (!d_i and self.isRequestCancelled(r)) d_i = true;
                                        if (!d_i and was_async_armed[idx] and confirm_bdl_epoch > 0 and ng > 0) {
                                            const base_off = idx * @as(usize, @intCast(b_stride));
                                            self.confirmAsyncGrammarCommitted(r, confirm_bdl_epoch, b_out_toks[base_off .. base_off + ng]);
                                        }
                                        if (!d_i and ng > 0) {
                                            const avg_tok_rd: f32 = @as(f32, @floatFromInt(ng)) / rds_f;
                                            const avg_acc: f32 = @max(0.0, @min(@as(f32, @floatFromInt(dk)), avg_tok_rd - 1.0));
                                            const avg_tr: f32 = @min(@as(f32, @floatFromInt(dk)), avg_acc + 1.0);
                                            r.spec_ema_acc = 0.75 * r.spec_ema_acc + 0.25 * avg_acc * rds_f;
                                            r.spec_ema_trials = 0.75 * r.spec_ema_trials + 0.25 * avg_tr * rds_f;
                                            if (r.spec_ema_trials > 1e-4) {
                                                r.spec_ema_alpha = @max(0.05, @min(0.995, r.spec_ema_acc / r.spec_ema_trials));
                                            }
                                        }
                                        if (d_i) {
                                            active_done[orig_i] = true;
                                            any_finishing_tick = true;
                                        }
                                    }
                                    batch_telem_steps += 1;
                                    gpu_step_handled = true;
                                }
                            }
                        }

                        if (!gpu_step_handled) {
                            const stride: usize = @intCast(dk + 1);
                            var out_emitted: [MAX_SLOTS * 16]i32 = undefined;
                            var out_counts: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS;
                            var eos_alt: [MAX_SLOTS]i32 = [_]i32{-1} ** MAX_SLOTS;
                            const t0_sb = std.time.nanoTimestamp();
                            const ag_ep_before_ex = if (any_async_grammar_active) self.asyncGrammarReqEpoch() else 0;
                            const rc_sb: i32 = if (self.lib.strata_slot_spec_step_batch_ex) |spec_ex_fn| blk_ex: {
                                const use_gram_draft_cb_call = any_legacy_grammar_active and self.grammar_draft_cb_registered and self.grammar_spec_enabled;
                                if (use_gram_draft_cb_call) {
                                    for (gpu_slice) |r_g| {
                                        if (r_g.slot_id >= 0 and @as(usize, @intCast(r_g.slot_id)) < MAX_SLOTS) {
                                            self.grammar_draft_slots[@intCast(r_g.slot_id)] = r_g;
                                        }
                                    }
                                }
                                defer if (use_gram_draft_cb_call) {
                                    for (gpu_slice) |r_g| {
                                        if (r_g.slot_id >= 0 and @as(usize, @intCast(r_g.slot_id)) < MAX_SLOTS) {
                                            self.grammar_draft_slots[@intCast(r_g.slot_id)] = null;
                                        }
                                    }
                                };
                                const r_ex = spec_ex_fn(
                                    self.eng_handle,
                                    @intCast(B),
                                    &slot_ids,
                                    &toks,
                                    &positions,
                                    dk,
                                    &slot_params,
                                    &out_emitted,
                                    &out_counts,
                                );
                                if (r_ex >= 0) {
                                    if (self.lib.strata_slot_spec_last_noeos) |noeos_fn| {
                                        _ = noeos_fn(self.eng_handle, @intCast(B), &eos_alt);
                                    }
                                }
                                break :blk_ex r_ex;
                            } else self.lib.strata_slot_spec_step_batch(
                                self.eng_handle,
                                @intCast(B),
                                &slot_ids,
                                &toks,
                                &positions,
                                dk,
                                &out_emitted,
                                &out_counts,
                            );

                            if (rc_sb < 0) {
                                for (gpu_slice, 0..) |req, idx| {
                                    if (was_async_armed[idx] or !any_async_grammar_active) {
                                        const orig_i = plan.gpu_indices[idx];
                                        self.pushError(req, if (was_async_armed[idx] or rc_sb == STRATA_ERR_ASYNC_GRAMMAR_FAIL_CLOSED)
                                            error.AsyncGrammarFailedClosed
                                        else
                                            error.DeviceLoopFailed);
                                        active_done[orig_i] = true;
                                        active_errored[orig_i] = true;
                                        any_finishing_tick = true;
                                    }
                                }
                            } else {
                                const t1_sb = std.time.nanoTimestamp();
                                const ag_ep_after_ex = if (any_async_grammar_active) self.asyncGrammarReqEpoch() else 0;
                                const confirm_ex_epoch: u64 = if (ag_ep_after_ex == ag_ep_before_ex + 1) ag_ep_after_ex else 0;
                                self.recordCostDecode(B, @as(f64, @floatFromInt(t1_sb - t0_sb)) / 1_000.0);
                                batch_telem_steps += 1;
                                for (gpu_slice, 0..) |req, idx| {
                                    const orig_i = plan.gpu_indices[idx];
                                    self.branch_mgr.recordSlotDecodeStep(req.slot_id);
                                    if (use_batched_mtp and dk > 0) req.spec_used = true;
                                    var done_now = false;
                                    const cnt: usize = @intCast(@max(@as(i32, 0), out_counts[idx]));
                                    const slot_forced_dk0 = (self.lib.strata_slot_spec_step_batch_ex != null and slot_params[idx].slot_max_k < 0);
                                    if (dk > 0 and cnt > 0 and !slot_forced_dk0) {
                                        const eff_dk_i: i32 = if (self.lib.strata_slot_spec_step_batch_ex != null and slot_params[idx].slot_max_k > 0)
                                            @min(dk, slot_params[idx].slot_max_k)
                                        else
                                            dk;
                                        const dk_u: usize = @intCast(@max(@as(i32, 1), eff_dk_i));
                                        const acc_u: usize = @min(cnt - 1, dk_u);
                                        const trials_u: usize = @min(dk_u, acc_u + 1);
                                        req.spec_ema_acc = 0.90 * req.spec_ema_acc + @as(f32, @floatFromInt(acc_u));
                                        req.spec_ema_trials = 0.90 * req.spec_ema_trials + @as(f32, @floatFromInt(trials_u));
                                        if (req.spec_ema_trials > 1e-4) {
                                            req.spec_ema_alpha = @max(0.05, @min(0.995, req.spec_ema_acc / req.spec_ema_trials));
                                        }
                                    }
                                    self.beginBurstDeltaCoalesce(req);
                                    {
                                        defer self.endBurstDeltaCoalesce(req);
                                        for (0..cnt) |j| {
                                            var nt = out_emitted[idx * stride + j];
                                            if (j + 1 == cnt and !req.ignore_eos and self.isEos(nt) and
                                                shouldBlockPrematureEos(req) and eos_alt[idx] >= 0)
                                            {
                                                nt = eos_alt[idx];
                                                if (!req.in_thinking) req.eos_guard_saves += 1;
                                            }
                                            req.pos += 1;
                                            req.cur_tok = nt;
                                            if (self.acceptToken(req, nt) or self.isRequestCancelled(req)) {
                                                done_now = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (done_now or self.isRequestCancelled(req)) {
                                        active_done[orig_i] = true;
                                        any_finishing_tick = true;
                                    } else if (was_async_armed[idx] and confirm_ex_epoch > 0 and cnt > 0) {
                                        self.confirmAsyncGrammarCommitted(req, confirm_ex_epoch, out_emitted[idx * stride .. idx * stride + cnt]);
                                    }
                                }
                            }
                        }
                    }
                }

                if (plan.host_len > 0) {
                    const B_host = plan.host_len;
                    var host_slot_ids: [MAX_SLOTS]i32 = undefined;
                    var host_toks: [MAX_SLOTS]i32 = undefined;
                    var host_positions: [MAX_SLOTS]i32 = undefined;
                    var host_need_guard = false;
                    for (0..B_host) |idx| {
                        const r = active.items[plan.host_indices[idx]];
                        std.debug.assert(!r.async_grammar_armed);
                        host_slot_ids[idx] = r.slot_id;
                        host_toks[idx] = r.cur_tok;
                        host_positions[idx] = r.pos;
                        if (needsHostGuardLogits(r)) host_need_guard = true;
                    }
                    var next_toks: [MAX_SLOTS]i32 = undefined;
                    const lptr: ?[*]f32 = if (host_need_guard) batch_logits.ptr else null;
                    const t0_ar = std.time.nanoTimestamp();
                    _ = self.lib.strata_slot_step_batch(
                        self.eng_handle,
                        @intCast(B_host),
                        &host_slot_ids,
                        &host_toks,
                        &host_positions,
                        &next_toks,
                        lptr,
                    );
                    const t1_ar = std.time.nanoTimestamp();
                    self.recordCostDecode(B_host, @as(f64, @floatFromInt(t1_ar - t0_ar)) / 1_000.0);
                    batch_telem_steps += 1;
                    for (0..B_host) |idx| {
                        const orig_i = plan.host_indices[idx];
                        const req = active.items[orig_i];
                        self.branch_mgr.recordSlotDecodeStep(req.slot_id);
                        req.pos += 1;
                        var nt = next_toks[idx];
                        if (needsHostGuardLogits(req)) {
                            const row = batch_logits[idx * vocab_n .. (idx + 1) * vocab_n];
                            nt = self.selectTokenFromLogits(req, row) catch |err| {
                                self.pushError(req, err);
                                active_done[orig_i] = true;
                                active_errored[orig_i] = true;
                                any_finishing_tick = true;
                                req.cancelled.store(true, .release);
                                continue;
                            };
                        }
                        req.cur_tok = nt;
                        if (req.needs_sampling and req.repetition_penalty != 1.0) {
                            req.seen_tokens.put(nt, {}) catch {};
                        }
                        const done_now = self.acceptToken(req, nt);
                        if (done_now or self.isRequestCancelled(req)) {
                            active_done[orig_i] = true;
                            any_finishing_tick = true;
                        }
                    }
                }

                var unsafe_tot: f64 = 0.0;
                if (any_finishing_tick or (batch_telem_steps & 15) == 0) {
                    unsafe_tot = self.auditTelemetry() catch |err| {
                        for (active.items, 0..) |r, idx| {
                            if (!active_errored[idx]) self.pushError(r, err);
                            self.releaseSlot(r);
                            r.release();
                        }
                        active.clearRetainingCapacity();
                        self.updatePriorityActiveCounters(active.items, prefilling.items);
                        continue;
                    };
                }
                var w: usize = 0;
                for (active.items, 0..) |req, idx| {
                    if (active_errored[idx]) {
                        self.releaseSlot(req);
                        req.release();
                    } else if (active_done[idx]) {
                        self.finishRequest(req, unsafe_tot);
                        self.releaseSlot(req);
                        req.release();
                    } else {
                        active.items[w] = req;
                        w += 1;
                    }
                }
                active.items.len = w;
                self.updatePriorityActiveCounters(active.items, prefilling.items);
                if (any_finishing_tick and (self.interactive_waiting.load(.acquire) > 0 or self.background_waiting.load(.acquire) > 0)) {
                    self.waiting_flag.store(true, .release);
                }
                for (active.items) |req| self.tickPhotonLazy(req);
            }
            } // gpu_access_mu scope
        }
    }

    // -------------------------------------------------------------------------
    // Tier 5C: Disaggregated Spark <-> Strix KV/GDN Handoff Adapter
    // -------------------------------------------------------------------------
    fn disaggLockGpu(ctx: *anyopaque) void {
        const self: *NeuTRServingEngine = @ptrCast(@alignCast(ctx));
        self.gpu_access_mu.lock();
    }

    fn disaggUnlockGpu(ctx: *anyopaque) void {
        const self: *NeuTRServingEngine = @ptrCast(@alignCast(ctx));
        self.gpu_access_mu.unlock();
    }

    fn disaggResolveSnapshot(
        ctx: *anyopaque,
        allocator: std.mem.Allocator,
        sel: disagg.ExportSelection,
    ) anyerror!?disagg.ResolvedSnapshot {
        const self: *NeuTRServingEngine = @ptrCast(@alignCast(ctx));
        // Direct live-slot export if caller supplied explicit slot_id + kv_len
        if (sel.slot_id >= 0 and sel.kv_len > 0) {
            const toks = if (sel.tokens) |t| try allocator.dupe(i32, t) else try allocator.alloc(i32, 0);
            return disagg.ResolvedSnapshot{
                .snap_id = 0,
                .slot_id = sel.slot_id,
                .kv_len = sel.kv_len,
                .meta = .{
                    .yarn_tier = computeYarnTier(sel.kv_len, self.orig_max_pos, self.max_yarn_factor, self.dynamic_yarn_enabled),
                    .loop_passes = self.default_loop_passes,
                    .loop_cd_key = quantizeLoopCdKey(self.default_loop_passes, self.default_loop_cd_omega),
                },
                .tokens = toks,
            };
        }
        // Search RAM PrefixCache from MRU -> LRU (caller already holds gpu_access_mu via lockGpuFn)
        var best_idx: ?usize = null;
        var i: usize = self.prefix_cache.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = self.prefix_cache.entries.items[i];
            if (sel.snap_id > 0) {
                if (e.snap_id == sel.snap_id) {
                    best_idx = i;
                    break;
                }
                continue;
            }
            if (sel.tokens) |want_toks| {
                if (std.mem.eql(i32, e.tokens, want_toks)) {
                    best_idx = i;
                    break;
                }
                continue;
            }
            if (sel.min_kv_len > 0 and e.tokens.len < sel.min_kv_len) continue;
            if (sel.expected_kv_len > 0) {
                if (e.tokens.len == sel.expected_kv_len) {
                    best_idx = i;
                    break;
                }
                if (best_idx == null) best_idx = i;
                continue;
            }
            if (sel.latest) {
                best_idx = i;
                break;
            }
        }
        const idx = best_idx orelse return null;
        const entry = self.prefix_cache.entries.items[idx];
        const toks_copy = try allocator.dupe(i32, entry.tokens);
        var has_vis = false;
        for (entry.vision_hash) |b| {
            if (b != 0) {
                has_vis = true;
                break;
            }
        }
        return disagg.ResolvedSnapshot{
            .snap_id = entry.snap_id,
            .slot_id = -1,
            .kv_len = @intCast(entry.tokens.len),
            .meta = .{
                .yarn_tier = entry.yarn_tier,
                .loop_passes = entry.loop_passes,
                .loop_cd_key = entry.loop_cd_key,
                .has_vision = has_vis,
                .vision_hash = entry.vision_hash,
            },
            .tokens = toks_copy,
        };
    }

    fn disaggRegisterImported(
        ctx: *anyopaque,
        args: disagg.RegisterImportArgs,
    ) anyerror!bool {
        const self: *NeuTRServingEngine = @ptrCast(@alignCast(ctx));
        if (args.snap_id <= 0 or args.tokens.len == 0) return false;
        const ok = self.prefix_cache.put(
            args.tokens,
            args.snap_id,
            false,
            if (args.meta.yarn_tier > 0) args.meta.yarn_tier else 1,
            if (args.meta.loop_passes > 0) args.meta.loop_passes else 1,
            args.meta.loop_cd_key,
        );
        if (ok) {
            self.status_mu.lock();
            self.cached_pc_stats = self.prefix_cache.stats();
            self.status_mu.unlock();
        }
        return ok;
    }

    pub fn makeDisaggAdapter(self: *NeuTRServingEngine) disagg.HandoffEngineAdapter {
        const id = nvme_pck.ModelIdentity.fromConfig(
            self.model_cfg,
            self.disk_kv_dtype,
            self.cfg.qsa_enabled,
            self.cfg.has_dflash2,
            @intFromEnum(self.current_moe_mode),
            self.cfg.model_fingerprint_salt,
        );
        return .{
            .ctx = @ptrCast(self),
            .eng_handle = self.eng_handle,
            .cabi = .{
                .strata_slot_prefix_state_bytes = self.lib.strata_slot_prefix_state_bytes,
                .strata_slot_export_prefix_state = self.lib.strata_slot_export_prefix_state,
                .strata_slot_import_prefix_state = self.lib.strata_slot_import_prefix_state,
                .strata_prefix_restore = self.lib.strata_prefix_restore,
                .strata_prefix_save = self.lib.strata_prefix_save,
                .strata_prefix_free = self.lib.strata_prefix_free,
            },
            .identity = id,
            .fingerprint = id.fingerprintHash(),
            .max_context = @intCast(@max(@as(i32, 1), self.model_cfg.max_context)),
            .lockGpuFn = disaggLockGpu,
            .unlockGpuFn = disaggUnlockGpu,
            .resolveSnapshotFn = disaggResolveSnapshot,
            .registerImportedFn = disaggRegisterImported,
        };
    }
};

test "sampleNextToken greedy, seeded sampling, and fail-closed NaN check" {
    const alloc = std.testing.allocator;
    var seen = std.AutoHashMap(i32, void).init(alloc);
    defer seen.deinit();
    var prng = std.Random.DefaultPrng.init(42);

    const logits = [_]f32{ 0.1, 5.2, -1.0, 2.3 };
    const g = try sampleNextToken(alloc, &logits, 0.0, 1.0, 0, 0.0, 1.0, &seen, &prng);
    try std.testing.expectEqual(@as(i32, 1), g);

    const s = try sampleNextToken(alloc, &logits, 0.8, 0.9, 2, 0.05, 1.0, &seen, &prng);
    try std.testing.expect(s == 1 or s == 3);

    const bad = [_]f32{ 0.1, std.math.nan(f32), 0.2 };
    try std.testing.expectError(error.NonFiniteLogits, sampleNextToken(alloc, &bad, 0.0, 1.0, 0, 0.0, 1.0, &seen, &prng));
}

test "MAX_SLOTS=64 and computePrefillChunkLen interleaving schedule" {
    try std.testing.expectEqual(@as(usize, 64), MAX_SLOTS);
    // No active decoders -> finish full prompt in 1 shot
    try std.testing.expectEqual(@as(usize, 4096), computePrefillChunkLen(4096, 512, false));
    // Active decoders + long prompt -> chunk to 512 tokens to bound SSE ITL!
    try std.testing.expectEqual(@as(usize, 512), computePrefillChunkLen(4096, 512, true));
    // Remaining tail <= chunk -> finish in 1 turn
    try std.testing.expectEqual(@as(usize, 300), computePrefillChunkLen(300, 512, true));
    // Chunking disabled (0) -> full prompt
    try std.testing.expectEqual(@as(usize, 4096), computePrefillChunkLen(4096, 0, true));
}

test "V12.8 slot prefill idle vs interleaved budget and <64 tail absorption" {
    // Idle or chunking disabled -> full 8192-token batch budget (0% C=1 / cold-burst TTFT regression)
    try std.testing.expectEqual(@as(usize, 8192), computeSlotPrefillBudget(1024, false));
    try std.testing.expectEqual(@as(usize, 8192), computeSlotPrefillBudget(0, true));
    // Active decoders + chunking enabled -> bounded to min(prefill_chunk, 8192)
    try std.testing.expectEqual(@as(usize, 1024), computeSlotPrefillBudget(1024, true));
    try std.testing.expectEqual(@as(usize, 8192), computeSlotPrefillBudget(16384, true));

    // 4108-token prompt with 1024-token interleaved budget finishes in 4 passes (1024, 1024, 1024, 1036)
    var pos: usize = 0;
    var chunks: usize = 0;
    const prompt_len: usize = 4108;
    const budget = computeSlotPrefillBudget(1024, true);
    while (pos < prompt_len) {
        const take = computeSlotPrefillTake(prompt_len - pos, budget, 0);
        try std.testing.expect(take > 0);
        if (chunks < 3) {
            try std.testing.expectEqual(@as(usize, 1024), take);
        } else {
            try std.testing.expectEqual(@as(usize, 1036), take);
        }
        pos += take;
        chunks += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), chunks);

    // Tail absorption boundary: < 64 absorbs, == 64 does not
    try std.testing.expectEqual(@as(usize, 1087), computeSlotPrefillTake(1087, 1024, 0));
    try std.testing.expectEqual(@as(usize, 1024), computeSlotPrefillTake(1088, 1024, 0));

    // Never exceed hard 8192-token flat buffer ceiling even when tail < 64
    try std.testing.expectEqual(@as(usize, 52), computeSlotPrefillTake(100, 52, 8140));
    // Zero remaining budget takes 0 tokens (never absorbs past exhausted budget)
    try std.testing.expectEqual(@as(usize, 0), computeSlotPrefillTake(12, 0, 1024));
}

test "PrefixCache multi-agent sys-boundary pinning, grandparent pruning, and fork self-eviction" {
    const MockCtx = struct {
        freed: std.ArrayList(i32),
        fn freeFn(handle: *anyopaque, snap_id: i32) callconv(.c) void {
            const ctx: *@This() = @ptrCast(@alignCast(handle));
            ctx.freed.append(snap_id) catch unreachable;
        }
    };

    const alloc = std.testing.allocator;
    var ctx = MockCtx{ .freed = std.ArrayList(i32).init(alloc) };
    defer ctx.freed.deinit();

    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = &MockCtx.freeFn;

    // 1. System-boundary pinning + grandparent pruning + evictBySnapId
    {
        var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&ctx), 4, 4, 0, 14000, 1024);
        defer pc.deinit();

        const sys1 = [_]i32{ 1, 2, 3, 4 };
        const sys2 = [_]i32{ 1, 2, 3, 5 };
        try std.testing.expect(pc.put(&sys1, 100, true, 1, 1, 0));
        try std.testing.expect(pc.put(&sys2, 101, true, 1, 1, 0));
        // Self-eviction refuses to drop pinned system boundaries
        try std.testing.expect(!pc.evictBySnapId(100));

        // Agent 1 turns T0 -> T1 -> T2 on sys1
        const t0 = [_]i32{ 1, 2, 3, 4, 10, 11 };
        const t1 = [_]i32{ 1, 2, 3, 4, 10, 11, 12, 13 };
        const t2 = [_]i32{ 1, 2, 3, 4, 10, 11, 12, 13, 14, 15 };
        try std.testing.expect(pc.put(&t0, 200, false, 1, 1, 0));
        try std.testing.expect(pc.put(&t1, 201, false, 1, 1, 0));
        // T0 (parent of T1) must stay alive while T1 is tip
        try std.testing.expectEqual(@as(usize, 4), pc.entries.items.len);
        // Inserting T2 prunes grandparent T0 (snap 200), keeps T1 (snap 201) + both sys prompts!
        try std.testing.expect(pc.put(&t2, 202, false, 1, 1, 0));
        try std.testing.expectEqual(@as(usize, 4), pc.entries.items.len);
        try std.testing.expect(std.mem.indexOfScalar(i32, ctx.freed.items, 200) != null);
        try std.testing.expect(pc.hasKey(&sys1, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&sys2, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&t1, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&t2, 1, 1, 0));

        // Heavy churn from another agent must evict non-sys entries first, preserving sys1 & sys2
        const other = [_]i32{ 1, 2, 3, 5, 90, 91 };
        try std.testing.expect(pc.put(&other, 300, false, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&sys1, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&sys2, 1, 1, 0));
        try std.testing.expect(pc.evictBySnapId(300));
        try std.testing.expect(!pc.hasKey(&other, 1, 1, 0));
    }

    // 2. Five concurrent subagents across 2 system prompts + forked summary calls at capacity=14
    {
        var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&ctx), 14, 4, 0, 14000, 1024);
        defer pc.deinit();

        const sys_a = [_]i32{ 10, 20, 30, 40 };
        const sys_b = [_]i32{ 10, 20, 30, 41 };
        try std.testing.expect(pc.put(&sys_a, 1, true, 1, 1, 0));
        try std.testing.expect(pc.put(&sys_b, 2, true, 1, 1, 0));

        var agents: [5]std.ArrayList(i32) = undefined;
        for (&agents, 0..) |*a, i| {
            a.* = std.ArrayList(i32).init(alloc);
            try a.appendSlice(if (i < 3) &sys_a else &sys_b);
            try a.append(@intCast(1000 + i)); // unique agent root token
        }
        defer for (&agents) |*a| a.deinit();

        var next_snap: i32 = 10;
        for (0..8) |round| {
            for (&agents, 0..) |*a, i| {
                const prev_len = a.items.len;
                // First, a forked progress-summary call extends previous turn by +3 tokens & self-evicts
                var fork = std.ArrayList(i32).init(alloc);
                defer fork.deinit();
                try fork.appendSlice(a.items);
                try fork.appendSlice(&[_]i32{ 9990, @intCast(round), @intCast(i) });
                const fhit = pc.findLongestStrictPrefix(fork.items, 1, 1, 0) orelse unreachable;
                if (round > 0) {
                    try std.testing.expectEqual(prev_len, fhit.prefix_len);
                } else {
                    try std.testing.expectEqual(@as(usize, 4), fhit.prefix_len);
                }
                const fsnap = next_snap;
                next_snap += 1;
                try std.testing.expect(pc.put(fork.items, fsnap, false, 1, 1, 0));
                try std.testing.expect(pc.evictBySnapId(fsnap));

                // Next, real agent turn extends previous turn and stays cached
                try a.appendSlice(&[_]i32{ @intCast(2000 + round * 10 + i), @intCast(3000 + round) });
                const thit = pc.findLongestStrictPrefix(a.items, 1, 1, 0) orelse unreachable;
                if (round > 0) {
                    try std.testing.expectEqual(prev_len, thit.prefix_len);
                } else {
                    try std.testing.expectEqual(@as(usize, 4), thit.prefix_len);
                }
                const tsnap = next_snap;
                next_snap += 1;
                try std.testing.expect(pc.put(a.items, tsnap, false, 1, 1, 0));
            }
        }
        // Zero cold misses across all 80 requests; both system prompts still pinned; <= 12 entries!
        try std.testing.expectEqual(@as(u64, 0), pc.misses);
        try std.testing.expect(pc.hasKey(&sys_a, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&sys_b, 1, 1, 0));
        try std.testing.expect(pc.entries.items.len <= 12);
    }

    // 3. Hard byte-budget eviction (protects host RAM under 400K-1M snapshots)
    {
        // Cap = 2500 bytes, 100 B/tok + 100 B fixed -> 8-tok snap = 900 B (fits 2x=1800 <= 2500, 3x=2700 > 2500!)
        var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&ctx), 14, 4, 2500, 100, 100);
        defer pc.deinit();
        const k1 = [_]i32{ 1, 1, 1, 1, 1, 1, 1, 1 };
        const k2 = [_]i32{ 2, 2, 2, 2, 2, 2, 2, 2 };
        const k3 = [_]i32{ 3, 3, 3, 3, 3, 3, 3, 3 };
        const huge = [_]i32{ 9 } ** 30; // 3100 B > 2500 B cap -> rejected immediately without wiping cache!
        try std.testing.expect(pc.put(&k1, 501, false, 1, 1, 0));
        try std.testing.expect(pc.put(&k2, 502, false, 1, 1, 0));
        try std.testing.expectEqual(@as(usize, 2), pc.entries.items.len);
        try std.testing.expect(!pc.put(&huge, 599, false, 1, 1, 0));
        try std.testing.expectEqual(@as(usize, 2), pc.entries.items.len); // existing cache untouched!
        try std.testing.expect(pc.put(&k3, 503, false, 1, 1, 0));
        try std.testing.expect(pc.total_bytes <= 2500);
        try std.testing.expectEqual(@as(usize, 2), pc.entries.items.len);
        try std.testing.expect(!pc.hasKey(&k1, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&k2, 1, 1, 0));
        try std.testing.expect(pc.hasKey(&k3, 1, 1, 0));
    }

    // 4. Dynamic YaRN tier selection and cross-tier + cross-loop_passes + cross-LoopCD prefix cache isolation
    {
        try std.testing.expectEqual(@as(u16, 1), computeYarnTier(16_384, 1_048_576, 4.0, true));
        try std.testing.expectEqual(@as(u16, 1), computeYarnTier(1_048_576, 1_048_576, 4.0, true));
        try std.testing.expectEqual(@as(u16, 2), computeYarnTier(1_048_577, 1_048_576, 4.0, true));
        try std.testing.expectEqual(@as(u16, 2), computeYarnTier(2_097_152, 1_048_576, 4.0, true));
        try std.testing.expectEqual(@as(u16, 4), computeYarnTier(2_097_153, 1_048_576, 4.0, true));
        try std.testing.expectEqual(@as(u16, 4), computeYarnTier(4_194_304, 1_048_576, 4.0, true));
        try std.testing.expectEqual(@as(u16, 4), computeYarnTier(16_384, 1_048_576, 4.0, false));
        try std.testing.expectEqual(@as(u16, 0), quantizeLoopCdKey(1, 0.20));
        try std.testing.expectEqual(@as(u16, 0), quantizeLoopCdKey(2, 0.0));
        try std.testing.expectEqual(@as(u16, 150), quantizeLoopCdKey(3, 0.15));
        try std.testing.expectEqual(@as(u16, 200), quantizeLoopCdKey(2, 0.20));
        try std.testing.expectEqual(@as(u16, 1000), quantizeLoopCdKey(2, 1.50));

        var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&ctx), 8, 4, 0, 100, 100);
        defer pc.deinit();
        const shared_sys = [_]i32{ 42, 43, 44, 45 };
        const q_ext = [_]i32{ 42, 43, 44, 45, 99, 100 };
        try std.testing.expect(pc.put(&shared_sys, 701, true, 1, 1, 0));
        // Tier 1 hits snap 701; Tier 2 and Tier 4 MUST NOT match Tier 1 KV!
        try std.testing.expectEqual(@as(i32, 701), pc.findLongestStrictPrefix(&q_ext, 1, 1, 0).?.snap_id);
        try std.testing.expectEqual(@as(?@TypeOf(pc.findLongestStrictPrefix(&q_ext, 2, 1, 0).?), null), pc.findLongestStrictPrefix(&q_ext, 2, 1, 0));
        try std.testing.expect(!pc.hasStrictPrefix(&q_ext, 4, 1, 0));
        try std.testing.expect(!pc.hasKey(&shared_sys, 2, 1, 0));
        // Inserting identical tokens in Tier 2 coexists cleanly with Tier 1!
        try std.testing.expect(pc.put(&shared_sys, 702, true, 2, 1, 0));
        try std.testing.expectEqual(@as(i32, 701), pc.findLongestStrictPrefix(&q_ext, 1, 1, 0).?.snap_id);
        try std.testing.expectEqual(@as(i32, 702), pc.findLongestStrictPrefix(&q_ext, 2, 1, 0).?.snap_id);
        // Cross-loop_passes isolation: T=2 and T=3 MUST NOT hit T=1 snapshots and coexist cleanly!
        try std.testing.expect(!pc.hasStrictPrefix(&q_ext, 1, 2, 0));
        try std.testing.expect(!pc.hasKey(&shared_sys, 1, 2, 0));
        try std.testing.expect(pc.put(&shared_sys, 703, true, 1, 2, 0));
        try std.testing.expect(pc.put(&shared_sys, 704, true, 1, 3, 0));
        try std.testing.expectEqual(@as(i32, 701), pc.findLongestStrictPrefix(&q_ext, 1, 1, 0).?.snap_id);
        try std.testing.expectEqual(@as(i32, 703), pc.findLongestStrictPrefix(&q_ext, 1, 2, 0).?.snap_id);
        try std.testing.expectEqual(@as(i32, 704), pc.findLongestStrictPrefix(&q_ext, 1, 3, 0).?.snap_id);
        // Cross-LoopCD omega isolation: T=2 w=0.20 and T=3 w=0.15 MUST NOT hit w=0.0 coda KV snapshots!
        const k_200 = quantizeLoopCdKey(2, 0.20);
        const k_150 = quantizeLoopCdKey(3, 0.15);
        try std.testing.expect(!pc.hasStrictPrefix(&q_ext, 1, 2, k_200));
        try std.testing.expect(!pc.hasKey(&shared_sys, 1, 2, k_200));
        try std.testing.expect(pc.put(&shared_sys, 705, true, 1, 2, k_200));
        try std.testing.expect(pc.put(&shared_sys, 706, true, 1, 3, k_150));
        try std.testing.expectEqual(@as(i32, 703), pc.findLongestStrictPrefix(&q_ext, 1, 2, 0).?.snap_id);
        try std.testing.expectEqual(@as(i32, 705), pc.findLongestStrictPrefix(&q_ext, 1, 2, k_200).?.snap_id);
        try std.testing.expectEqual(@as(i32, 704), pc.findLongestStrictPrefix(&q_ext, 1, 3, 0).?.snap_id);
        try std.testing.expectEqual(@as(i32, 706), pc.findLongestStrictPrefix(&q_ext, 1, 3, k_150).?.snap_id);
    }
}

test "MoeMode parsing, string formatting, and C mode mapping" {
    try std.testing.expectEqual(MoeMode.nvfp4, MoeMode.parse("nvfp4").?);
    try std.testing.expectEqual(MoeMode.nvfp4, MoeMode.parse("quality").?);
    try std.testing.expectEqual(MoeMode.q3_32, MoeMode.parse("fast").?);
    try std.testing.expectEqual(MoeMode.q3_32, MoeMode.parse("Q3_32").?);
    try std.testing.expectEqual(MoeMode.q3_32_pruned, MoeMode.parse("fast_pruned").?);
    try std.testing.expectEqual(@as(?MoeMode, null), MoeMode.parse("bogus"));
    try std.testing.expectEqualStrings("nvfp4", MoeMode.nvfp4.asStr());
    try std.testing.expectEqualStrings("q3_32", MoeMode.q3_32.asStr());
    try std.testing.expectEqualStrings("q3_32_pruned", MoeMode.q3_32_pruned.asStr());
    try std.testing.expectEqual(@as(i32, 0), MoeMode.nvfp4.cMode());
    try std.testing.expectEqual(@as(i32, 1), MoeMode.q3_32.cMode());
    try std.testing.expectEqual(@as(i32, 1), MoeMode.q3_32_pruned.cMode());
}

test "decideAutoHotswap coalescing, cooldown anti-thrash, and anti-starvation" {
    const sec: i128 = std.time.ns_per_s;
    const cd = 30 * sec;
    const starve = 30 * sec;
    var wait_since: i128 = 0;

    // 1. Auto-hotswap disabled -> never triggers swap even when idle
    const q3_only = [_]MoeMode{.q3_32};
    try std.testing.expectEqual(AutoSwapDecision.none, decideAutoHotswap(&q3_only, .nvfp4, false, 100 * sec, 0, cd, &wait_since, starve, false));
    try std.testing.expectEqual(@as(i128, 0), wait_since);

    // 2. First swap after startup (last_swap_done_ns == 0) triggers immediately when idle
    try std.testing.expectEqual(AutoSwapDecision{ .swap_now = .q3_32 }, decideAutoHotswap(&q3_only, .nvfp4, false, 100 * sec, 0, cd, &wait_since, starve, true));
    try std.testing.expectEqual(@as(i128, 100 * sec), wait_since);

    // 3. Immediately after swapping to q3_32 (t=105s, cooldown=30s), opposite-mode nvfp4 waits out cooldown (no thrashing!)
    wait_since = 0;
    const nv_only = [_]MoeMode{.nvfp4};
    const d_cd = decideAutoHotswap(&nv_only, .q3_32, false, 105 * sec, 100 * sec, cd, &wait_since, starve, true);
    switch (d_cd) {
        .wait_cooldown_ns => |rem| try std.testing.expectEqual(@as(u64, 25 * std.time.ns_per_s), rem),
        else => return error.UnexpectedDecision,
    }

    // 4. Mixed queue [nvfp4, q3_32] while active=q3_32 -> coalesces q3_32 first even after cooldown!
    wait_since = 105 * sec;
    const mixed = [_]MoeMode{ .nvfp4, .q3_32 };
    try std.testing.expectEqual(AutoSwapDecision.none, decideAutoHotswap(&mixed, .q3_32, false, 131 * sec, 100 * sec, cd, &wait_since, starve, true));

    // 5. Once opposite-mode request hits anti-starvation cap (135s - 105s == 30s) AND cooldown elapsed, drain/swap!
    try std.testing.expectEqual(AutoSwapDecision{ .drain_for_swap = .nvfp4 }, decideAutoHotswap(&mixed, .q3_32, true, 135 * sec, 100 * sec, cd, &wait_since, starve, true));
    try std.testing.expectEqual(AutoSwapDecision{ .swap_now = .nvfp4 }, decideAutoHotswap(&mixed, .q3_32, false, 135 * sec, 100 * sec, cd, &wait_since, starve, true));

    // 6. effectiveTargetMode honors allow_request_hotswap for default vs current mode
    try std.testing.expectEqual(MoeMode.q3_32, effectiveTargetMode(null, .nvfp4, .q3_32, false));
    try std.testing.expectEqual(MoeMode.nvfp4, effectiveTargetMode(null, .nvfp4, .q3_32, true));
    try std.testing.expectEqual(MoeMode.q3_32, effectiveTargetMode(.q3_32, .nvfp4, .nvfp4, false));

    // 7. Fail-closed :8085 lossless firewall blocks all 3-bit MoE switches on lossless / port 8085;
    //    only non-lossless :8086 tiers permit q3_32 / q3_32_pruned / w3_qad switches.
    try std.testing.expect(!isMoeHotswapAllowedForProfile(.lossless, 8085));
    try std.testing.expect(!isMoeHotswapAllowedForProfile(.lossless, 8086));
    try std.testing.expect(!isMoeHotswapAllowedForProfile(.superluminal, 8085));
    try std.testing.expect(isMoeHotswapAllowedForProfile(.superluminal, 8086));
    try std.testing.expect(isMoeHotswapAllowedForProfile(.warp, 8086));
    try std.testing.expectError(error.LossyMoeModeInLosslessTier, validateMoeModeSwitchPolicy(.lossless, 8085, .q3_32));
    try std.testing.expectError(error.LossyMoeModeInLosslessTier, validateMoeModeSwitchPolicy(.lossless, 8085, .q3_32_pruned));
    try std.testing.expectError(error.LossyMoeModeInLosslessTier, validateMoeModeSwitchPolicy(.lossless, 8085, .w3_qad));
    try std.testing.expectError(error.LossyMoeModeInLosslessTier, validateMoeModeSwitchPolicy(.lossless, 8086, .q3_32));
    try std.testing.expectError(error.LossyMoeModeInLosslessTier, validateMoeModeSwitchPolicy(.superluminal, 8085, .q3_32));
    try validateMoeModeSwitchPolicy(.lossless, 8085, .nvfp4);
    try validateMoeModeSwitchPolicy(.superluminal, 8086, .q3_32);
    try validateMoeModeSwitchPolicy(.superluminal, 8086, .q3_32_pruned);
}

test "V14 chooseAdaptiveDraftKFromAlpha & SpecMode & MoeMode.w3_qad" {
    try std.testing.expectEqual(MoeMode.w3_qad, MoeMode.parse("w3").?);
    try std.testing.expectEqual(MoeMode.w3_qad, MoeMode.parse("w3_qad").?);
    try std.testing.expectEqualStrings("w3_qad", MoeMode.w3_qad.asStr());
    try std.testing.expectEqual(SpecMode.exact, SpecMode.parse("exact").?);
    try std.testing.expectEqual(SpecMode.fast, SpecMode.parse("fast").?);

    // High acceptance (code) at B=1 picks full K=8; B=4 caps cleanly at K=6
    try std.testing.expectEqual(@as(i32, 8), NeuTRServingEngine.chooseAdaptiveDraftKFromAlpha(1, 0.95, 8, true));
    try std.testing.expectEqual(@as(i32, 7), NeuTRServingEngine.chooseAdaptiveDraftKFromAlpha(2, 0.95, 8, true));
    try std.testing.expectEqual(@as(i32, 6), NeuTRServingEngine.chooseAdaptiveDraftKFromAlpha(4, 0.95, 8, true));
    // Low acceptance (high-entropy creative T=1.0) backs off to avoid wasted drafts
    const k_low = NeuTRServingEngine.chooseAdaptiveDraftKFromAlpha(1, 0.40, 8, true);
    try std.testing.expect(k_low >= 1 and k_low <= 3);
    // Non-adaptive returns exact batch-capped max_k
    try std.testing.expectEqual(@as(i32, 8), NeuTRServingEngine.chooseAdaptiveDraftKFromAlpha(1, 0.40, 8, false));
    try std.testing.expectEqual(@as(i32, 6), NeuTRServingEngine.chooseAdaptiveDraftKFromAlpha(4, 0.40, 8, false));

    // Issue #10: mid-line / quoted / fenced </think> blocked; clean post-newline close allowed!
    try std.testing.expect(!NeuTRServingEngine.isThinkCloseContextSafe("Let's check literal "));
    try std.testing.expect(!NeuTRServingEngine.isThinkCloseContextSafe("Check \""));
    try std.testing.expect(!NeuTRServingEngine.isThinkCloseContextSafe("```python\nx = 1\n"));
    try std.testing.expect(NeuTRServingEngine.isThinkCloseContextSafe("```python\nx = 1\n```\nDone.\n"));
    try std.testing.expect(NeuTRServingEngine.isThinkCloseContextSafe("Step 1: analyze.\n"));
}

test "V15 Issue #10 ThinkClose & EOS context guards handle fences, triple-quotes, inline prose, contractions, and indentation" {
    const E = NeuTRServingEngine;

    // 1. Valid column-0 newline close
    try std.testing.expect(E.isThinkCloseContextSafe("Count 3. Good.\n"));
    try std.testing.expect(E.isThinkCloseContextSafe("It's done. Don't worry about Qwen3's tags.\n"));

    // 2. Inline prose mentioning ```python must NOT leave fence stuck open!
    try std.testing.expect(E.isThinkCloseContextSafe(
        "The user asks for a literal </think> inside a ```python code block.\nEverything is ready.\n",
    ));

    // 3. Real line-start ```python fence MUST block close until line-start ``` closes it
    try std.testing.expect(!E.isThinkCloseContextSafe("Example:\n```python\nreturn \"</think>\"\n"));
    try std.testing.expect(E.isThinkCloseContextSafe("Example:\n```python\nreturn \"</think>\"\n```\nDone.\n"));

    // 4. Python triple-quoted docstring with nested fences + indented </think> MUST NOT close!
    try std.testing.expect(!E.isThinkCloseContextSafe(
        "def test_x():\n    llm_output = \"\"\"\n    Think.\n    ```python\n    return \"</think>\"\n    ```\n    ",
    ));
    // Even at column 0 inside open triple-quotes MUST NOT close!
    try std.testing.expect(!E.isThinkCloseContextSafe(
        "llm_output = \"\"\"\nThink.\n",
    ));
    // After closing triple-quotes and reaching column 0, close IS allowed
    try std.testing.expect(E.isThinkCloseContextSafe(
        "def test_x():\n    llm_output = \"\"\"\n    ```python\n    x\n    ```\n    \"\"\"\nDone.\n",
    ));

    // 5. Indented column (>0) or mid-line MUST NOT close
    try std.testing.expect(!E.isThinkCloseContextSafe("Line 1.\n    "));
    try std.testing.expect(!E.isThinkCloseContextSafe("i = j + len('"));
    try std.testing.expect(!E.isThinkCloseContextSafe("- If <think> inside code fence and "));

    // 6. EOS context guard in content mode
    try std.testing.expect(!E.isEosContextSafe("A naive splitter treats every literal occurrence of `"));
    try std.testing.expect(E.isEosContextSafe("A naive splitter treats every literal occurrence of `</think>` as a delimiter."));
    try std.testing.expect(!E.isEosContextSafe("```python\ntag = \""));
    try std.testing.expect(E.isEosContextSafe("```python\ntag = \"</think>\"\n```"));
    try std.testing.expect(!E.isEosContextSafe("- tag: r'<think>|"));
    try std.testing.expect(E.isEosContextSafe("- tag: r'<think>|</think>'"));
    // Contractions / possessives must NOT trigger unclosed single-quote EOS block!
    try std.testing.expect(E.isEosContextSafe("Qwen3's parser doesn't break when it's done."));
    try std.testing.expect(E.isEosContextSafe("`</think>`"));
    try std.testing.expect(!E.isEosContextSafe("`"));

    // 7. Inline prose `use """ for multiline` followed by `llm_output = """` MUST stay in_triple_dq!
    try std.testing.expect(!E.isThinkCloseContextSafe(
        "Note: use \"\"\" for multiline strings.\nllm_output = \"\"\"\nReasoning:\n```python\nreturn \"</think>\"\n```\n2. Second step.\n",
    ));
    // Even if an earlier unbalanced """ entered in_triple_dq, `llm_output = """` is an opener and MUST NOT invert to .normal!
    try std.testing.expect(!E.isThinkCloseContextSafe(
        "Draft: \"\"\"broken\nllm_output = \"\"\"\n2. Second step.\n",
    ));
    try std.testing.expect(E.isThinkCloseContextSafe(
        "Draft: \"\"\"broken\nllm_output = \"\"\"\n2. Second step.\n\"\"\"\nDone.\n",
    ));

    // 8. Trailing colon / comma before newline indicates an incomplete thought / block header -> MUST NOT close!
    try std.testing.expect(!E.isThinkCloseContextSafe("Need discuss Python string parsing:\n"));
    try std.testing.expect(!E.isThinkCloseContextSafe("def answer():\n"));
    try std.testing.expect(!E.isThinkCloseContextSafe("First we check,\n"));
    try std.testing.expect(E.isThinkCloseContextSafe("Need discuss Python string parsing. Good.\n"));

    // 9. CommonMark 4-backtick outer fence containing a 3-backtick inner fence and Python triple-quoted string!
    try std.testing.expect(!E.isThinkCloseContextSafe(
        "Example:\n````python\nllm_output = \"\"\"\n```python\nreturn \"</think>\"\n```\n\"\"\"\n",
    ));
    try std.testing.expect(E.isThinkCloseContextSafe(
        "Example:\n````python\nllm_output = \"\"\"\n```python\nreturn \"</think>\"\n```\n\"\"\"\n````\nLooks good.\n",
    ));

    // 10. 1-token `\n\n` lookahead separator classification (distinguishes genuine Qwen3.8 `\n</think>\n\n` from single-`\n` examples!)
    try std.testing.expectEqual(E.ThinkCloseSepKind.double_nl, E.classifyThinkCloseSepBytes("\n\n"));
    try std.testing.expectEqual(E.ThinkCloseSepKind.double_nl, E.classifyThinkCloseSepBytes("\n\n\n"));
    try std.testing.expectEqual(E.ThinkCloseSepKind.exact_single_nl, E.classifyThinkCloseSepBytes("\n"));
    try std.testing.expectEqual(E.ThinkCloseSepKind.leading_nl_plus, E.classifyThinkCloseSepBytes("\nFinal"));
    try std.testing.expectEqual(E.ThinkCloseSepKind.other, E.classifyThinkCloseSepBytes(" not"));
    try std.testing.expectEqual(E.ThinkCloseSepKind.other, E.classifyThinkCloseSepBytes("```python"));

    // 11. UTF-8 typographic curly quotes (“ ” and ‘ ’) vs apostrophe (model’s)
    try std.testing.expect(!E.isEosContextSafe("The parser treats the quoted \xe2\x80\x9c"));
    try std.testing.expect(E.isEosContextSafe("The parser treats the quoted \xe2\x80\x9c</think>\xe2\x80\x9d as a delimiter."));
    try std.testing.expect(!E.isEosContextSafe("The parser sees \xe2\x80\x98"));
    try std.testing.expect(E.isEosContextSafe("The model\xe2\x80\x99s output doesn\xe2\x80\x99t break."));

    // 12. Unclosed quote on the immediately preceding line rejects `\n</think>\n\n` mid-quote split
    try std.testing.expect(!E.isThinkCloseContextSafe("They likely want the string \"\n"));
    try std.testing.expect(E.isThinkCloseContextSafe("They likely want the string \"<think>\".\n"));

    // 13. Qwen4 answer openers right after `</think>` or `</think>\n` MUST commit, while literal tag quotes stay literal
    try std.testing.expect(!E.isThinkCloseLiteralFollow("**", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("Here", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("# ", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("- ", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("1.", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("**", true));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("Final", true));
    try std.testing.expect(E.isThinkCloseLiteralFollow(" not", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow(" is", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow("\"", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow("`", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow(")", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow("foo", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow("```python", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow("```python", true));
    try std.testing.expect(E.isThinkCloseLiteralFollow("<think>", true));
    try std.testing.expect(E.isThinkCloseLiteralFollow("</think>", true));

    // 14. Qwen4 native tight `</think>` (no preceding newline) & LaTeX answer openers (`\boxed`, `\[`)
    try std.testing.expect(E.isTightThinkCloseSafe("So the final answer is 204."));
    try std.testing.expect(E.isTightThinkCloseSafe("Answer = 110"));
    try std.testing.expect(E.isTightThinkCloseSafe("Verified: $\\boxed{204}$"));
    try std.testing.expect(E.isTightThinkCloseSafe("Checks out. \xe2\x9c\x93"));
    try std.testing.expect(!E.isTightThinkCloseSafe("Line 1.\n    "));
    try std.testing.expect(!E.isTightThinkCloseSafe("Example:\n```python\nx = 1."));
    try std.testing.expect(!E.isTightThinkCloseSafe("They wrote \"hello."));
    try std.testing.expect(!E.isTightThinkCloseSafe("Step 1:"));
    try std.testing.expect(!E.isTightThinkCloseSafe("We use the "));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("\\", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("\\boxed{204}", false));
    try std.testing.expect(!E.isThinkCloseLiteralFollow("\\[x = 204\\]", false));
    try std.testing.expect(E.isThinkCloseLiteralFollow("\\n", false));

    // 15. Multi-turn prefix-cache boundary strips trailing `<think>\n` / `<think>\n\n</think>\n\n`
    var think_prompt: [40]i32 = [_]i32{42} ** 40;
    think_prompt[38] = THINK_OPEN_TOK;
    think_prompt[39] = 198;
    try std.testing.expectEqual(@as(?usize, 38), E.findChatGenPromptPrefixEnd(&think_prompt));

    var nothink_prompt: [42]i32 = [_]i32{42} ** 42;
    nothink_prompt[38] = THINK_OPEN_TOK;
    nothink_prompt[39] = 271;
    nothink_prompt[40] = THINK_CLOSE_TOK;
    nothink_prompt[41] = 271;
    try std.testing.expectEqual(@as(?usize, 38), E.findChatGenPromptPrefixEnd(&nothink_prompt));

    // Native Qwen4 tight `<think>` and `<think></think>` multi-turn prefix boundaries
    var q4_think_prompt: [40]i32 = [_]i32{42} ** 40;
    q4_think_prompt[39] = THINK_OPEN_TOK;
    try std.testing.expectEqual(@as(?usize, 39), E.findChatGenPromptPrefixEnd(&q4_think_prompt));

    var q4_off_prompt: [40]i32 = [_]i32{42} ** 40;
    q4_off_prompt[38] = THINK_OPEN_TOK;
    q4_off_prompt[39] = THINK_CLOSE_TOK;
    try std.testing.expectEqual(@as(?usize, 38), E.findChatGenPromptPrefixEnd(&q4_off_prompt));

    var raw_prompt: [40]i32 = [_]i32{42} ** 40;
    try std.testing.expectEqual(@as(?usize, null), E.findChatGenPromptPrefixEnd(&raw_prompt));

    // 16. B=1..16 Batched DFlash2 depth caps keep B*K <= 56 and B*(K+1) <= 64
    const k_b12 = E.chooseAdaptiveDraftKForDFlash2(12, 0.85, 1, 7, true);
    try std.testing.expect(k_b12 >= 1 and k_b12 <= 4 and 12 * (k_b12 + 1) <= 64 and 12 * k_b12 <= 56);
    const k_b16 = E.chooseAdaptiveDraftKForDFlash2(16, 0.85, 1, 7, true);
    try std.testing.expect(k_b16 >= 1 and k_b16 <= 3 and 16 * (k_b16 + 1) <= 64 and 16 * k_b16 <= 56);

    // 17. Long-cycle (>180-tok) thinking repetition detector catches 220-tok paragraph loops
    var uniq_seq: [500]i32 = undefined;
    for (&uniq_seq, 0..) |*slot, idx| slot.* = @intCast(1000 + idx);
    try std.testing.expect(!E.hasRepLoop16Tail(&uniq_seq));

    var loop_seq: [260]i32 = undefined;
    for (&loop_seq, 0..) |*slot, idx| slot.* = @intCast(2000 + (idx % 220));
    try std.testing.expect(E.hasRepLoop16Tail(&loop_seq));
}

test "PHOTON v5 PhotonServerMode, JSON parsing (top-level + extra_body), and resolvePhotonPlan" {
    const alloc = std.testing.allocator;

    // 1. Server mode parsing
    try std.testing.expectEqual(PhotonServerMode.auto, PhotonServerMode.parse("auto").?);
    try std.testing.expectEqual(PhotonServerMode.on_demand, PhotonServerMode.parse("on_demand").?);
    try std.testing.expectEqual(PhotonServerMode.on_demand, PhotonServerMode.parse("ondemand").?);
    try std.testing.expectEqual(PhotonServerMode.always, PhotonServerMode.parse("always").?);
    try std.testing.expectEqual(@as(?PhotonServerMode, null), PhotonServerMode.parse("invalid_mode"));

    // 2. Per-request JSON parsing (top-level & extra_body)
    const cases = [_]struct { json: []const u8, want: PhotonReqMode }{
        .{ .json = "{}", .want = .inherit },
        .{ .json = "{\"photon\":null}", .want = .inherit },
        .{ .json = "{\"photon\":true}", .want = .auto },
        .{ .json = "{\"photon\":false}", .want = .off },
        .{ .json = "{\"photon\":\"off\"}", .want = .off },
        .{ .json = "{\"photon\":\"exact\"}", .want = .off },
        .{ .json = "{\"photon\":\"auto\"}", .want = .auto },
        .{ .json = "{\"photon\":\"fast\"}", .want = .fast },
        .{ .json = "{\"photon\":\"c8\"}", .want = .fast },
        .{ .json = "{\"photon\":\"c4\"}", .want = .c4 },
        .{ .json = "{\"extra_body\":{\"photon\":\"fast\"}}", .want = .fast },
        .{ .json = "{\"extra_body\":{\"photon\":\"c4\"}}", .want = .c4 },
        .{ .json = "{\"extra_body\":{\"photon\":true}}", .want = .auto },
        .{ .json = "{\"photon\":false,\"extra_body\":{\"photon\":\"fast\"}}", .want = .off },
    };
    for (cases) |c| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, c.json, .{});
        defer p.deinit();
        try std.testing.expectEqual(c.want, try parsePhotonFromJsonObj(p.value.object));
    }
    // Invalid values return error.InvalidPhotonMode
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"photon\":\"turbo99\"}", .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidPhotonMode, parsePhotonFromJsonObj(p.value.object));
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"extra_body\":{\"photon\":42}}", .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidPhotonMode, parsePhotonFromJsonObj(p.value.object));
    }

    // 3. resolvePhotonPlan matrix
    // When unloaded, always disabled regardless of request override
    try std.testing.expect(!resolvePhotonPlan(false, .always, 0.0, .fast).enabled);
    try std.testing.expect(!resolvePhotonPlan(false, .auto, 1.525, .auto).enabled);

    // Server mode = on_demand: default requests run 100% exact 0.0 KL; opt-in enables PHOTON
    try std.testing.expect(!resolvePhotonPlan(true, .on_demand, 0.0, .inherit).enabled);
    {
        const p_auto = resolvePhotonPlan(true, .on_demand, 0.0, .auto);
        try std.testing.expect(p_auto.enabled);
        try std.testing.expectApproxEqAbs(PHOTON_AUTO_DEFAULT_ADAPTIVE_R, p_auto.adaptive_r_override, 1e-6);
        try std.testing.expect(!p_auto.force_c4);
    }
    {
        // Respects explicit server adaptive_r_thresh when > 0
        const p_auto_srv = resolvePhotonPlan(true, .on_demand, 1.490, .auto);
        try std.testing.expect(p_auto_srv.enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 1.490), p_auto_srv.adaptive_r_override, 1e-6);
    }
    {
        const p_fast = resolvePhotonPlan(true, .on_demand, 1.525, .fast);
        try std.testing.expect(p_fast.enabled);
        try std.testing.expectEqual(@as(f32, 0.0), p_fast.adaptive_r_override);
        try std.testing.expect(!p_fast.force_c4);
    }
    {
        const p_c4 = resolvePhotonPlan(true, .on_demand, 1.525, .c4);
        try std.testing.expect(p_c4.enabled);
        try std.testing.expect(p_c4.force_c4);
    }

    // Server mode = always: default inherits server; per-request off forces exact 0.0 KL
    {
        const p_inh = resolvePhotonPlan(true, .always, 0.0, .inherit);
        try std.testing.expect(p_inh.enabled);
        try std.testing.expect(p_inh.adaptive_r_override < 0.0);
        try std.testing.expect(!resolvePhotonPlan(true, .always, 0.0, .off).enabled);
    }

    // Server mode = auto: default enables adaptive-R (1.525 fallback if server threshold == 0)
    {
        const p_srv_auto = resolvePhotonPlan(true, .auto, 0.0, .inherit);
        try std.testing.expect(p_srv_auto.enabled);
        try std.testing.expectApproxEqAbs(PHOTON_AUTO_DEFAULT_ADAPTIVE_R, p_srv_auto.adaptive_r_override, 1e-6);
        try std.testing.expect(!resolvePhotonPlan(true, .auto, 0.0, .off).enabled);
    }
}

test "VisionMode parse, asStr, and fromCMode round-trip" {
    try std.testing.expectEqual(@as(?VisionMode, .dynamic), VisionMode.parse("dynamic"));
    try std.testing.expectEqual(@as(?VisionMode, .dynamic), VisionMode.parse(" DYNAMIC "));
    try std.testing.expectEqual(@as(?VisionMode, .dynamic), VisionMode.parse("on_demand"));
    try std.testing.expectEqual(@as(?VisionMode, .resident), VisionMode.parse("resident"));
    try std.testing.expectEqual(@as(?VisionMode, .resident), VisionMode.parse("STATIC"));
    try std.testing.expectEqual(@as(?VisionMode, .off), VisionMode.parse("off"));
    try std.testing.expectEqual(@as(?VisionMode, .off), VisionMode.parse("disabled"));
    try std.testing.expectEqual(@as(?VisionMode, null), VisionMode.parse("turbo"));

    try std.testing.expectEqualStrings("dynamic", VisionMode.dynamic.asStr());
    try std.testing.expectEqualStrings("resident", VisionMode.resident.asStr());
    try std.testing.expectEqualStrings("off", VisionMode.off.asStr());

    try std.testing.expectEqual(VisionMode.off, VisionMode.fromCMode(0));
    try std.testing.expectEqual(VisionMode.resident, VisionMode.fromCMode(1));
    try std.testing.expectEqual(VisionMode.dynamic, VisionMode.fromCMode(2));
    try std.testing.expectEqual(VisionMode.off, VisionMode.fromCMode(-1));
}

fn initTestGenRequest(alloc: std.mem.Allocator) GenRequest {
    return .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = &.{},
        .n_gen = 4096,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = &.{},
        .ignore_eos = false,
        .is_chat = true,
        .in_thinking = false,
        .think_guard_enabled = true,
        .want_spec = true,
        .needs_sampling = false,
        .prng = std.Random.DefaultPrng.init(1),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
    };
}

fn deinitTestGenRequest(req: *GenRequest) void {
    req.gen_ids.deinit();
    req.seen_tokens.deinit();
    req.pending_raw.deinit();
    req.decoded_text.deinit();
    req.emitted_text.deinit();
    req.event_q.deinit();
}

test "content-mode repetition-loop guard and hard thinking-loop escalation" {
    const alloc = std.testing.allocator;
    const E = NeuTRServingEngine;

    // 1. Catches 35-token sentence loop repeated >32 tokens after content_start_idx
    {
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        for (0..40) |i| try req.gen_ids.append(@intCast(500 + i));
        req.content_start_idx = req.gen_ids.items.len;
        req.content_tokens = 0;
        req.content_rep_loop_count = 0;

        var halted_at: ?usize = null;
        for (0..180) |i| {
            try req.gen_ids.append(@intCast(3000 + (i % 35)));
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            if (E.shouldHaltContentRepLoop(&req)) {
                halted_at = req.content_tokens;
                break;
            }
        }
        try std.testing.expect(halted_at != null);
        try std.testing.expect(halted_at.? >= 96 and halted_at.? <= 120);
        try std.testing.expect(req.content_rep_loop_count >= 32);
    }

    // 2. Catches short 5-token synonym cycles ("errors, problems, complications, issues, failures" repeated)
    {
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        for (0..100) |i| {
            try req.gen_ids.append(@intCast(4000 + i));
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
        }
        const cycle = [_]i32{ 9101, 9102, 9103, 9104, 9105 };
        var halted = false;
        for (0..120) |i| {
            try req.gen_ids.append(cycle[i % cycle.len]);
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            if (E.shouldHaltContentRepLoop(&req)) {
                halted = true;
                break;
            }
        }
        try std.testing.expect(halted);
        try std.testing.expect(req.content_tokens < 180);
    }

    // 3. Does NOT fire on normal non-repetitive prose or when content verbatim-matches earlier <think> text
    {
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        for (0..120) |i| try req.gen_ids.append(@intCast(7000 + i));
        req.content_start_idx = req.gen_ids.items.len;
        for (0..120) |i| {
            try req.gen_ids.append(@intCast(7000 + i));
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
        }
        for (0..120) |i| {
            try req.gen_ids.append(@intCast(8000 + i));
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
        }
        try std.testing.expectEqual(@as(u32, 0), req.content_rep_loop_count);
    }

    // 4. Does NOT fire when ignore_eos == true (benchmarks remain 100% untouched)
    {
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        req.ignore_eos = true;
        for (0..250) |i| {
            try req.gen_ids.append(@intCast(3000 + (i % 5)));
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
        }
        try std.testing.expectEqual(@as(u32, 0), req.content_rep_loop_count);
    }

    // 5. Higher threshold (>=128) inside <tool_call> protects legitimate repetitive file writes, yet halts runaway tool loops
    {
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        req.in_tool_call = true;
        var halted_at: ?usize = null;
        for (0..220) |i| {
            try req.gen_ids.append(@intCast(6000 + (i % 20)));
            req.content_tokens += 1;
            E.updateContentRepLoop16(&req);
            if (req.content_rep_loop_count == 64) {
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
            }
            if (E.shouldHaltContentRepLoop(&req)) {
                halted_at = req.content_tokens;
                break;
            }
        }
        try std.testing.expect(halted_at != null);
        try std.testing.expect(req.content_rep_loop_count >= 128);
    }

    // 6. Hard thinking-loop break escalation: >=4 (6.5), >=12 (20.0), >=24 (100.0 even mid-line!)
    {
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        req.in_thinking = true;
        req.think_tokens = 128;
        req.think_open_byte_pos = 0;
        try req.decoded_text.appendSlice("Step 1 done.\n");

        req.rep_loop_count = 4;
        const tg4 = E.computeThinkGuard(&req);
        try std.testing.expect((tg4.flags & 4) != 0);
        try std.testing.expectApproxEqAbs(@as(f32, 6.5), tg4.bias, 1e-5);

        req.rep_loop_count = 12;
        const tg12 = E.computeThinkGuard(&req);
        try std.testing.expect((tg12.flags & 4) != 0);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), tg12.bias, 1e-5);

        // Mid-line (not col0!) with rep_loop_count >= 24 MUST force emergency close with bias 100.0!
        try req.decoded_text.appendSlice("repeating mid-line without newline");
        req.rep_loop_count = 12;
        try std.testing.expect(!E.shouldAllowThinkClose(&req));
        req.rep_loop_count = 24;
        try std.testing.expect(E.shouldAllowThinkClose(&req));
        const tg24 = E.computeThinkGuard(&req);
        try std.testing.expect((tg24.flags & 4) != 0);
        try std.testing.expectApproxEqAbs(@as(f32, 100.0), tg24.bias, 1e-5);
    }

    // 7. Regression: parallel Markdown tables (`| --- | --- |`), wide table separator rows,
    //    parallel bullet sections, and repeated JS/Canvas `ctx.roundRect` blocks MUST NOT trip
    {
        // (a) Three parallel Markdown tables (Logical Reasoning, Math, Coding) sharing a 47-token
        //     header + separator + row-label template separated by distinct prose verdicts.
        var req = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req);
        var shared_tbl: [47]i32 = undefined;
        for (&shared_tbl, 0..) |*t, idx| t.* = @intCast(10000 + idx);
        for (0..3) |sec| {
            // Distinct section heading + intro tokens
            for (0..18) |i| {
                try req.gen_ids.append(@intCast(11000 + sec * 100 + i));
                req.content_tokens += 1;
                E.updateContentRepLoop16(&req);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
            }
            // Shared header + `| --- | --- | --- | --- |` separator + shared row skeleton
            for (shared_tbl) |t| {
                try req.gen_ids.append(t);
                req.content_tokens += 1;
                E.updateContentRepLoop16(&req);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
            }
            // Distinct data cell + verdict prose tokens (~90 tokens)
            for (0..90) |i| {
                try req.gen_ids.append(@intCast(12000 + sec * 200 + i));
                req.content_tokens += 1;
                E.updateContentRepLoop16(&req);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
            }
        }
        try std.testing.expectEqual(@as(u32, 0), req.content_rep_loop_count);

        // (b) Standalone wide Markdown table separator (`| --- |` x 16 cols = 48 tokens) after prose
        var req_sep = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req_sep);
        for (0..100) |i| {
            try req_sep.gen_ids.append(@intCast(14000 + i));
            req_sep.content_tokens += 1;
            E.updateContentRepLoop16(&req_sep);
        }
        const sep_cell = [_]i32{ 15001, 15002, 15003 }; // "|", " ---", " "
        for (0..16) |_| {
            for (sep_cell) |t| {
                try req_sep.gen_ids.append(t);
                req_sep.content_tokens += 1;
                E.updateContentRepLoop16(&req_sep);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req_sep));
            }
        }
        for (0..20) |i| {
            try req_sep.gen_ids.append(@intCast(15100 + i));
            req_sep.content_tokens += 1;
            E.updateContentRepLoop16(&req_sep);
            try std.testing.expect(!E.shouldHaltContentRepLoop(&req_sep));
        }
        try std.testing.expectEqual(@as(u32, 0), req_sep.content_rep_loop_count);

        // (c) Structured JS/Canvas `ctx.roundRect` calls across distinct args AND shared 47-token
        //     button styling blocks in separate functions (`drawMenu`, `drawOverlay`, `drawPause`)
        var req_js = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&req_js);
        for (0..12) |row| {
            const prefix = [_]i32{ 16001, 16002, 16003, 16004 }; // ctx . roundRect (
            const args = [_]i32{ @intCast(16100 + row), 16010, @intCast(16200 + row), 16011, 16012 };
            for (prefix) |t| {
                try req_js.gen_ids.append(t);
                req_js.content_tokens += 1;
                E.updateContentRepLoop16(&req_js);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req_js));
            }
            for (args) |t| {
                try req_js.gen_ids.append(t);
                req_js.content_tokens += 1;
                E.updateContentRepLoop16(&req_js);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req_js));
            }
        }
        var shared_btn: [47]i32 = undefined;
        for (&shared_btn, 0..) |*t, idx| t.* = @intCast(17000 + idx);
        for (0..3) |fn_idx| {
            for (0..140) |i| {
                try req_js.gen_ids.append(@intCast(18000 + fn_idx * 300 + i));
                req_js.content_tokens += 1;
                E.updateContentRepLoop16(&req_js);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req_js));
            }
            for (shared_btn) |t| {
                try req_js.gen_ids.append(t);
                req_js.content_tokens += 1;
                E.updateContentRepLoop16(&req_js);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req_js));
            }
        }
        try std.testing.expectEqual(@as(u32, 0), req_js.content_rep_loop_count);
    }

    // 8. Real degenerate 1-token ("TheTheThe...", "LetLetLet...", "!!!!") and 2..8-token loops MUST still trip
    {
        const one_tok_cases = [_]i32{ 20001, 20002, 20003 }; // "The", "Let", "!"
        for (one_tok_cases) |rep_tok| {
            var req = initTestGenRequest(alloc);
            defer deinitTestGenRequest(&req);
            var halted = false;
            for (0..140) |_| {
                try req.gen_ids.append(rep_tok);
                req.content_tokens += 1;
                E.updateContentRepLoop16(&req);
                if (E.shouldHaltContentRepLoop(&req)) {
                    halted = true;
                    break;
                }
            }
            try std.testing.expect(halted);
            try std.testing.expectEqual(@as(usize, 96), req.content_tokens);
        }

        const periods = [_]usize{ 2, 4, 8 };
        for (periods) |period| {
            var req = initTestGenRequest(alloc);
            defer deinitTestGenRequest(&req);
            for (0..100) |i| {
                try req.gen_ids.append(@intCast(21000 + i));
                req.content_tokens += 1;
                E.updateContentRepLoop16(&req);
                try std.testing.expect(!E.shouldHaltContentRepLoop(&req));
            }
            var halted = false;
            for (0..120) |i| {
                try req.gen_ids.append(@intCast(22000 + (i % period)));
                req.content_tokens += 1;
                E.updateContentRepLoop16(&req);
                if (E.shouldHaltContentRepLoop(&req)) {
                    halted = true;
                    break;
                }
            }
            try std.testing.expect(halted);
            try std.testing.expect(req.content_tokens < 200);
        }
    }
}

test "Galaxy G2.4 + G3.1 + G3.2 engine integration: corpus fallback priority, B=32 ceiling, affinity sigs" {
    const alloc = std.testing.allocator;

    // 1. G2.4: Per-slot miss falls back to read-only GraceCorpusIndex; per-slot hit takes priority without corpus lookup
    {
        var pool = try grace_soc.GraceSlotSuffixPool.init(alloc, 4, true, 4);
        defer pool.deinit();

        const corpus_doc = [_]i32{
            400, 401, 402, 403, 404, 405, 406, 407,
            501, 502, 503, 504, 505, 506, 507, 508, 509, 510,
        };
        const doc_slices = [_][]const i32{&corpus_doc};
        const corpus_idx = try grace_corpus.GraceCorpusIndex.initFromTokenSlices(
            alloc,
            &doc_slices,
            .{ .max_mb = 4, .min_match_len = 5 },
        );
        defer corpus_idx.deinit();

        var lookups = std.atomic.Value(u64).init(0);
        var hits = std.atomic.Value(u64).init(0);
        var toks_prop = std.atomic.Value(u64).init(0);

        // Cold Turn-1 prompt ending with corpus_doc[0..8] (never repeated inside slot!)
        const cold_prompt = [_]i32{ 9001, 9002, 400, 401, 402, 403, 404, 405, 406, 407 };
        pool.seedSlot(0, &cold_prompt);

        var hints: [grace_soc.SUFFIX_MAX_DRAFT_TOKENS]i32 = undefined;
        var tail_ctx: [grace_corpus.CORPUS_MAX_MATCH_EXT]i32 = undefined;
        var tail_n: usize = 0;

        const n_cold = NeuTRServingEngine.proposeGraceSlotOrCorpus(
            &pool,
            corpus_idx,
            0,
            &hints,
            &tail_ctx,
            &tail_n,
            &lookups,
            &hits,
            &toks_prop,
        );
        try std.testing.expectEqual(@as(usize, 10), n_cold);
        try std.testing.expectEqual(@as(i32, 501), hints[0]);
        try std.testing.expectEqual(@as(i32, 510), hints[9]);
        try std.testing.expectEqual(@as(u64, 1), lookups.load(.monotonic));
        try std.testing.expectEqual(@as(u64, 1), hits.load(.monotonic));
        try std.testing.expectEqual(@as(u64, 10), toks_prop.load(.monotonic));

        // Now push a warm in-slot repetition: per-slot suffix hit MUST win and NOT touch corpus!
        const warm_tail = [_]i32{ 777, 778, 779, 400, 401, 402, 403, 404, 405, 406, 407 };
        for (warm_tail) |t| pool.pushToken(0, t);
        const n_warm = NeuTRServingEngine.proposeGraceSlotOrCorpus(
            &pool,
            corpus_idx,
            0,
            &hints,
            &tail_ctx,
            &tail_n,
            &lookups,
            &hits,
            &toks_prop,
        );
        try std.testing.expect(n_warm >= 3);
        try std.testing.expectEqual(@as(i32, 777), hints[0]);
        try std.testing.expectEqual(@as(u64, 1), lookups.load(.monotonic)); // unchanged!
    }

    // 2. G3.1: Concurrency ceiling raised cleanly to B=32 (MAX_SLOTS=64 >= 32)
    try std.testing.expectEqual(@as(usize, 32), BATCH_SPEC_DEVLOOP_MAX_B);
    try std.testing.expect(MAX_SLOTS >= BATCH_SPEC_DEVLOOP_MAX_B);
    const k_b24 = NeuTRServingEngine.chooseAdaptiveDraftKForDFlash2(24, 0.85, 1, 7, true);
    try std.testing.expect(k_b24 >= 1 and k_b24 <= 3 and 24 * (k_b24 + 1) <= 128 and 24 * k_b24 <= 112);
    const k_b32 = NeuTRServingEngine.chooseAdaptiveDraftKForDFlash2(32, 0.85, 1, 7, true);
    try std.testing.expect(k_b32 >= 1 and k_b32 <= 3 and 32 * (k_b32 + 1) <= 128 and 32 * k_b32 <= 112);

    // 3. G3.2: GenRequest.domain_sig affinity matches active domain & honors 250ms FIFO deadline
    {
        var active_code = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&active_code);
        active_code.domain_sig = batch_affinity.fingerprintCombined(
            &[_]i32{ 10, 20, 30, 40 },
            "pub fn solve_moe(x: []const f32) f32 { var s: f32 = 0; for (x) |v| s += v; return s; }",
        );

        var wait_cjk = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&wait_cjk);
        wait_cjk.domain_sig = batch_affinity.fingerprintCombined(
            &[_]i32{ 140000, 141000, 142000, 143000 },
            "请详细分析混合专家模型在大批量并发推理中的显存带宽与计算瓶颈。",
        );

        var wait_code = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&wait_code);
        wait_code.domain_sig = batch_affinity.fingerprintCombined(
            &[_]i32{ 10, 20, 30, 41 },
            "fn compute_dot(a: []const f32, b: []const f32) f32 { var acc: f32 = 0; return acc; }",
        );

        const now_ns: i128 = 5_000_000_000;
        const active_sigs = [_]u64{active_code.domain_sig};
        const cands_fresh = [_]batch_affinity.WaitingCandidate{
            .{ .sig = wait_cjk.domain_sig, .enqueued_ns = now_ns - 50 * std.time.ns_per_ms, .eligible = true },
            .{ .sig = wait_code.domain_sig, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms, .eligible = true },
        };
        const sel_fresh = batch_affinity.selectBestWaitingDetailed(&active_sigs, &cands_fresh, now_ns, batch_affinity.DEFAULT_MAX_WAIT_NS).?;
        try std.testing.expectEqual(@as(usize, 1), sel_fresh.index); // reordered to code!
        try std.testing.expect(!sel_fresh.starvation_override);

        const cands_aged = [_]batch_affinity.WaitingCandidate{
            .{ .sig = wait_cjk.domain_sig, .enqueued_ns = now_ns - 260 * std.time.ns_per_ms, .eligible = true },
            .{ .sig = wait_code.domain_sig, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms, .eligible = true },
        };
        const sel_aged = batch_affinity.selectBestWaitingDetailed(&active_sigs, &cands_aged, now_ns, batch_affinity.DEFAULT_MAX_WAIT_NS).?;
        try std.testing.expectEqual(@as(usize, 0), sel_aged.index); // starvation override!
        try std.testing.expect(sel_aged.starvation_override);
    }
}

test "Wave 12 (#3, #6a, #6b): adaptive batch_draft_k, short-turn prefix save, and team affinity" {
    const E = NeuTRServingEngine;
    const alloc = std.testing.allocator;

    // 1. (#3) Adaptive batch_draft_k tiers & strict hardware constraint compliance (B*(K+1)<=128, B*K<=112)
    try std.testing.expectEqual(@as(i32, 0), E.computeAdaptiveBatchDraftK(4, 0));
    try std.testing.expectEqual(@as(i32, 7), E.computeAdaptiveBatchDraftK(1, 7));
    try std.testing.expectEqual(@as(i32, 7), E.computeAdaptiveBatchDraftK(2, 11));
    try std.testing.expectEqual(@as(i32, 7), E.computeAdaptiveBatchDraftK(6, 15));
    try std.testing.expectEqual(@as(i32, 4), E.computeAdaptiveBatchDraftK(6, 4));
    try std.testing.expectEqual(@as(i32, 5), E.computeAdaptiveBatchDraftK(7, 7));
    try std.testing.expectEqual(@as(i32, 5), E.computeAdaptiveBatchDraftK(12, 11));
    try std.testing.expectEqual(@as(i32, 4), E.computeAdaptiveBatchDraftK(12, 4));
    try std.testing.expectEqual(@as(i32, 3), E.computeAdaptiveBatchDraftK(13, 7));
    try std.testing.expectEqual(@as(i32, 3), E.computeAdaptiveBatchDraftK(32, 15));
    try std.testing.expectEqual(@as(i32, 2), E.computeAdaptiveBatchDraftK(32, 2));

    // Exhaustive hardware-limit sweep across B = 1..48 for max_k = 15
    var b: usize = 1;
    while (b <= 48) : (b += 1) {
        const k = E.computeAdaptiveBatchDraftK(b, 15);
        try std.testing.expect(k >= 1);
        const k_u: usize = @intCast(k);
        try std.testing.expect(b * (k_u + 1) <= DF2_MAX_BATCH_M);
        try std.testing.expect(b * k_u <= DF2_MAX_DRAFT_M);
    }

    // effectiveWarmupK respects adaptive_batch_draft_k
    const cfg_base = EngineConfig{ .served_models = &.{"m"}, .draft_k = 7, .batch_draft_k = 3, .adaptive_batch_draft_k = false };
    try std.testing.expectEqual(@as(i32, 7), E.effectiveWarmupK(cfg_base));
    const cfg_adapt = EngineConfig{ .served_models = &.{"m"}, .draft_k = 7, .batch_draft_k = 3, .adaptive_batch_draft_k = true };
    try std.testing.expectEqual(@as(i32, 7), E.effectiveWarmupK(cfg_adapt));

    // 2. (#6a) Short-turn prefix save & no self-eviction when force_prefix_save == true
    // Without force_prefix_save: throwaway 16-tok small fork (+157 tok) on cached 4096-tok prompt self-evicts on stop;
    // cold-prefilled roots (cached=0 or delta>1024) MUST be kept even on a 4-tok "Acknowledged." reply!
    try std.testing.expect(E.shouldSkipThrowawayPrefixSave(false, 4096, 16));
    try std.testing.expect(!E.shouldComputeFullPrefixSaveBoundary(false, 16, 4096, true, false, 0, 4094, 0));
    try std.testing.expect(E.shouldSelfEvictShortTurnPrefix(42, false, 4253, 4096, 16, "stop"));
    try std.testing.expect(!E.shouldSelfEvictShortTurnPrefix(42, false, 83700, 0, 4, "stop"));
    try std.testing.expect(!E.shouldSelfEvictShortTurnPrefix(42, false, 83700, 196, 4, "stop"));
    try std.testing.expect(!E.shouldSelfEvictShortTurnPrefix(42, false, 4096, 2048, 16, "stop"));

    // With force_prefix_save (X-Strata-Cache-Prefix: 1 or agent_id): MUST save AND MUST NOT self-evict!
    try std.testing.expect(!E.shouldSkipThrowawayPrefixSave(true, 4096, 16));
    try std.testing.expect(E.shouldComputeFullPrefixSaveBoundary(true, 16, 4096, false, false, 0, 4094, 0));
    try std.testing.expect(E.shouldComputeFullPrefixSaveBoundary(true, 8, 512, false, false, 0, 510, 0));
    try std.testing.expect(E.shouldComputeFullPrefixSaveBoundary(true, 12, 3000, true, false, 2900, 2998, 2900));
    try std.testing.expect(!E.shouldSelfEvictShortTurnPrefix(42, true, 4253, 4096, 16, "stop"));
    try std.testing.expect(!E.shouldSelfEvictShortTurnPrefix(42, true, 4253, 4096, 8, "stop"));
    // Disagg-pd n_gen == 1 still defers to maybeSaveFullPrefix for exact toks.len export
    try std.testing.expect(!E.shouldComputeFullPrefixSaveBoundary(true, 1, 4096, false, false, 0, 4094, 0));

    // 3. (#6b) GenRequest.team_hash propagates cleanly to team-aware admission
    {
        const th_a = batch_affinity.hashTeamName("team-alpha");
        const th_b = batch_affinity.hashTeamName("team-beta");
        var active_r = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&active_r);
        active_r.domain_sig = batch_affinity.fingerprintText("Coordinate sprint status and check test logs.");
        active_r.team_hash = th_a;

        var wait_other = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&wait_other);
        wait_other.domain_sig = active_r.domain_sig;
        wait_other.team_hash = th_b;

        var wait_same = initTestGenRequest(alloc);
        defer deinitTestGenRequest(&wait_same);
        wait_same.domain_sig = active_r.domain_sig;
        wait_same.team_hash = th_a;

        const now_ns: i128 = 8_000_000_000;
        const act_sigs = [_]u64{active_r.domain_sig};
        const act_teams = [_]u64{active_r.team_hash};
        const cands = [_]batch_affinity.WaitingCandidate{
            .{ .sig = wait_other.domain_sig, .enqueued_ns = now_ns - 50 * std.time.ns_per_ms, .eligible = true, .team_hash = wait_other.team_hash },
            .{ .sig = wait_same.domain_sig, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms, .eligible = true, .team_hash = wait_same.team_hash },
        };
        const sel = batch_affinity.selectBestWaitingWithTeams(
            &act_sigs,
            &act_teams,
            &cands,
            now_ns,
            batch_affinity.DEFAULT_MAX_WAIT_NS,
            batch_affinity.DEFAULT_TEAM_BONUS_WEIGHT,
        ).?;
        try std.testing.expectEqual(@as(usize, 1), sel.index);
        try std.testing.expect(sel.team_bonus_bits > 20.0);
    }
}

test "Lane W1: PrefixCache respects AgentParkRegistry & BranchGroupManager pins with oldest-pinned preemption" {
    const alloc = std.testing.allocator;
    const MockFree = struct {
        freed: std.ArrayList(i32),
        fn freeFn(h: *anyopaque, snap_id: i32) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(h));
            self.freed.append(snap_id) catch {};
        }
    };
    var mf = MockFree{ .freed = std.ArrayList(i32).init(alloc) };
    defer mf.freed.deinit();

    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = &MockFree.freeFn;

    var park_reg = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 });
    defer park_reg.deinit();
    var branch_mgr = agent_pb.BranchGroupManager.init(alloc);
    defer branch_mgr.deinit();

    var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&mf), 3, 2, 0, 100, 100);
    pc.attachGcpuCoordinators(&park_reg, &branch_mgr);
    defer pc.deinit();

    const k1 = [_]i32{ 1, 2, 3, 4 };
    const k2 = [_]i32{ 5, 6, 7, 8 };
    const k3 = [_]i32{ 9, 10, 11, 12 };
    const k4 = [_]i32{ 13, 14, 15, 16 };
    const k5 = [_]i32{ 17, 18, 19, 20 };

    try std.testing.expect(pc.put(&k1, 101, false, 1, 1, 0));
    try std.testing.expect(pc.put(&k2, 102, false, 1, 1, 0));
    try std.testing.expect(pc.put(&k3, 103, false, 1, 1, 0));

    // Pin 101 via AgentParkRegistry and 102 via active BranchGroupManager
    const now_ms = std.time.milliTimestamp();
    _ = try park_reg.parkTokensAt("agent-1", 101, &k1, 60_000, now_ms);
    try branch_mgr.createGroup("br-1", 102, 2);

    // Insert k4 -> MUST skip pinned 101 & 102 and evict unpinned 103!
    try std.testing.expect(pc.put(&k4, 104, false, 1, 1, 0));
    try std.testing.expectEqual(@as(usize, 1), mf.freed.items.len);
    try std.testing.expectEqual(@as(i32, 103), mf.freed.items[0]);
    try std.testing.expect(pc.findEntryBySnapId(101) != null);
    try std.testing.expect(pc.findEntryBySnapId(102) != null);
    try std.testing.expect(pc.findEntryBySnapId(104) != null);

    // Pin 104 as well (newer than 101) -> now ALL victims {101, 102, 104} are pinned!
    _ = try park_reg.parkTokensAt("agent-2", 104, &k4, 60_000, now_ms + 1_000);
    // Insert k5 -> MUST preempt oldest parked session (agent-1 -> snap 101) and evict 101!
    try std.testing.expect(pc.put(&k5, 105, false, 1, 1, 0));
    try std.testing.expectEqual(@as(usize, 2), mf.freed.items.len);
    try std.testing.expectEqual(@as(i32, 101), mf.freed.items[1]);
    try std.testing.expect(!park_reg.isPinned(101));
    try std.testing.expect(park_reg.isPinned(104));
    try std.testing.expect(pc.findEntryBySnapId(102) != null);

    // Clear releases remaining parked pin (104) cleanly!
    pc.clear();
    try std.testing.expect(!park_reg.isPinned(104));
}

test "Lane W1: computeAdaptivePrefillChunk gates on >=4 updates, caps at cfg_prefill_chunk, and enforces safe floor" {
    var sched = batch_affinity.CostPlannedScheduler.init(.{ .min_prefill_chunk = 32, .max_prefill_chunk = 8192 });
    // Fewer than 4 updates -> always returns cfg_prefill_chunk verbatim
    sched.recordPrefillStep(4096, 400_000.0);
    sched.recordPrefillStep(4096, 400_000.0);
    sched.recordPrefillStep(4096, 400_000.0);
    try std.testing.expectEqual(@as(usize, 4096), computeAdaptivePrefillChunk(&sched, 4096, 4));

    // 4th slow prefill update -> adapts chunk downward from 4096 while respecting MIN_ADAPTIVE_PREFILL_CHUNK floor (1024)
    sched.recordDecodeStep(4, 15_000.0);
    sched.recordPrefillStep(4096, 400_000.0);
    const slow_chunk = computeAdaptivePrefillChunk(&sched, 4096, 4);
    try std.testing.expect(slow_chunk >= MIN_ADAPTIVE_PREFILL_CHUNK and slow_chunk < 4096);

    // Extreme slow prefill (e.g. uncalibrated outlier) MUST NEVER collapse below MIN_ADAPTIVE_PREFILL_CHUNK
    var extreme = batch_affinity.CostPlannedScheduler.init(.{ .min_prefill_chunk = 32, .max_prefill_chunk = 8192 });
    extreme.recordDecodeStep(4, 15_000.0);
    for (0..4) |_| extreme.recordPrefillStep(512, 300_000.0);
    try std.testing.expectEqual(MIN_ADAPTIVE_PREFILL_CHUNK, computeAdaptivePrefillChunk(&extreme, 8192, 4));
    // When cfg_prefill_chunk < MIN_ADAPTIVE_PREFILL_CHUNK, still strictly caps at cfg_prefill_chunk
    try std.testing.expectEqual(@as(usize, 512), computeAdaptivePrefillChunk(&extreme, 512, 4));

    // Fast GPU -> optimal chunk can exceed cfg_prefill_chunk, MUST still clamp to cfg_prefill_chunk
    var fast = batch_affinity.CostPlannedScheduler.init(.{ .min_prefill_chunk = 32, .max_prefill_chunk = 4096 });
    fast.recordDecodeStep(4, 10_000.0);
    for (0..4) |_| fast.recordPrefillStep(2048, 8_000.0);
    try std.testing.expectEqual(@as(usize, 2048), computeAdaptivePrefillChunk(&fast, 2048, 4));
    // No active decoders -> returns cfg_prefill_chunk verbatim
    try std.testing.expectEqual(@as(usize, 4096), computeAdaptivePrefillChunk(&sched, 4096, 0));
}

test "Lane W1: engine acceptToken emits .tool_call_open/.tool_call_close and finishRequest populates token_ids & auto-parks" {
    const alloc = std.testing.allocator;
    const tok_json =
        \\{
        \\  "model": {"vocab": {"A": 0, "B": 1, "C": 2}, "merges": []},
        \\  "added_tokens": [
        \\    {"id": 248045, "content": "<|im_start|>", "special": true},
        \\    {"id": 248046, "content": "<|im_end|>", "special": true},
        \\    {"id": 248058, "content": "<tool_call>", "special": false},
        \\    {"id": 248059, "content": "</tool_call>", "special": false},
        \\    {"id": 248068, "content": "<think>", "special": false},
        \\    {"id": 248069, "content": "</think>", "special": false}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();

    const MockFree = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var dummy: u8 = 0;
    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = &MockFree.freeFn;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var vidx = try tool_gram.VocabGrammarIndex.init(alloc, &tok, 248100);
    defer vidx.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = &tok,
        .cfg = .{ .served_models = &.{"m"} },
        .created_ts = 0,
        .max_slots = 2,
        .prefix_cache = PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .tool_ids = tool_shield.ToolTokenIds.fromTokenizer(&tok),
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = vidx,
        .host_grammar_scratch = &.{},
    };
    eng.prefix_cache.attachGcpuCoordinators(&eng.park_registry, &eng.branch_mgr);
    defer {
        var sit = eng.session_last_snap.keyIterator();
        while (sit.next()) |kp| alloc.free(kp.*);
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    // Seed prefix snapshot snap_id=55 for auto-park verification
    const ptoks = [_]i32{ 0, 1, 2, 0 };
    try std.testing.expect(eng.prefix_cache.put(&ptoks, 55, false, 1, 1, 0));

    const req = try alloc.create(GenRequest);
    req.* = .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = try alloc.dupe(i32, &ptoks),
        .n_gen = 16,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = try alloc.alloc([]u8, 0),
        .is_chat = true,
        .started_in_think = false,
        .in_thinking = false,
        .return_token_ids = false, // even when false, chat completions populate DoneStats.token_ids!
        .want_spec = false,
        .needs_sampling = false,
        .prng = std.Random.DefaultPrng.init(1),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
        .saved_prefix_snap_id = 55,
        .force_prefix_save = true,
        .session_id = try alloc.dupe(u8, "auto-park-sess"),
        .park_on_finish = true,
        .park_ttl_ms = 60_000,
    };
    defer req.release();

    // Feed: A -> <tool_call> -> B -> </tool_call> -> C
    try std.testing.expect(!eng.acceptToken(req, 0));
    try std.testing.expect(!eng.acceptToken(req, 248058));
    try std.testing.expect(!eng.acceptToken(req, 1));
    try std.testing.expect(!eng.acceptToken(req, 248059));
    try std.testing.expect(!eng.acceptToken(req, 2));
    eng.finishRequest(req, 0.0);

    // Verify exact event sequence: delta("A"), tool_call_open, delta("B"), tool_call_close, delta("C"), done(token_ids=[...])
    var saw_open = false;
    var saw_close = false;
    var saw_done = false;
    while (req.event_q.popTimeout(1_000_000)) |ev_const| {
        var ev = ev_const;
        defer ev.deinit(alloc);
        switch (ev) {
            .tool_call_open => saw_open = true,
            .tool_call_close => saw_close = true,
            .done => |ds| {
                saw_done = true;
                try std.testing.expect(ds.token_ids != null);
                try std.testing.expectEqualSlices(i32, &.{ 0, 248058, 1, 248059, 2 }, ds.token_ids.?);
            },
            else => {},
        }
    }
    try std.testing.expect(saw_open);
    try std.testing.expect(saw_close);
    try std.testing.expect(saw_done);
    // Auto-parked session MUST pin snap_id 55!
    try std.testing.expect(eng.park_registry.isPinned(55));
}

test "Wave-22 computeAdmissionPolicy: overnight 4/4, active-window 3/4 cap, strict interactive preemption, reserve clamping" {
    const sec: i128 = std.time.ns_per_s;

    // 1. Reserve clamping & env resolution
    try std.testing.expectEqual(@as(usize, 0), clampReserveInteractiveSlots(1, 1));
    try std.testing.expectEqual(@as(usize, 1), clampReserveInteractiveSlots(4, 1));
    try std.testing.expectEqual(@as(usize, 3), clampReserveInteractiveSlots(4, 9));
    try std.testing.expectEqual(@as(usize, 0), clampReserveInteractiveSlots(4, 0));
    try std.testing.expectEqual(@as(u64, 15_000), resolveInteractiveIdleWindowMs(15_000, null));
    try std.testing.expectEqual(@as(u64, 30_000), resolveInteractiveIdleWindowMs(15_000, "30000"));
    try std.testing.expectEqual(@as(u64, 0), resolveInteractiveIdleWindowMs(15_000, "0"));
    try std.testing.expectEqual(@as(u64, 15_000), resolveInteractiveIdleWindowMs(15_000, "not-a-num"));

    // 2. Overnight fresh boot (last_interactive_ns == 0): full 4/4 utilization for background batch
    {
        const d = computeAdmissionPolicy(.{
            .max_slots = 4,
            .reserve_interactive_slots = 1,
            .interactive_idle_window_ms = 15_000,
            .interactive_active = 0,
            .background_active = 0,
            .interactive_waiting = 0,
            .interactive_compat_waiting = 0,
            .background_waiting = 4,
            .has_active_constraint = false,
            .now_ns = 100 * sec,
            .last_interactive_ns = 0,
        });
        try std.testing.expect(!d.in_interactive_window);
        try std.testing.expect(d.allow_background);
        try std.testing.expectEqual(@as(usize, 4), d.max_background_admit);
        try std.testing.expect(!d.drain_for_loop);
    }

    // 3. Overnight idle (>= 15s since last interactive): allows 4th background slot (4/4)
    {
        const d = computeAdmissionPolicy(.{
            .max_slots = 4,
            .reserve_interactive_slots = 1,
            .interactive_idle_window_ms = 15_000,
            .interactive_active = 0,
            .background_active = 3,
            .interactive_waiting = 0,
            .interactive_compat_waiting = 0,
            .background_waiting = 2,
            .has_active_constraint = true,
            .now_ns = 120 * sec,
            .last_interactive_ns = 100 * sec,
        });
        try std.testing.expect(!d.in_interactive_window);
        try std.testing.expect(d.allow_background);
        try std.testing.expectEqual(@as(usize, 1), d.max_background_admit);
    }

    // 4. Inside active interactive window (< 15s since last interactive): caps background at 3/4
    {
        const d_empty = computeAdmissionPolicy(.{
            .max_slots = 4,
            .reserve_interactive_slots = 1,
            .interactive_idle_window_ms = 15_000,
            .interactive_active = 0,
            .background_active = 0,
            .interactive_waiting = 0,
            .interactive_compat_waiting = 0,
            .background_waiting = 4,
            .has_active_constraint = false,
            .now_ns = 110 * sec,
            .last_interactive_ns = 100 * sec,
        });
        try std.testing.expect(d_empty.in_interactive_window);
        try std.testing.expect(d_empty.allow_background);
        try std.testing.expectEqual(@as(usize, 3), d_empty.max_background_admit);

        const d_capped = computeAdmissionPolicy(.{
            .max_slots = 4,
            .reserve_interactive_slots = 1,
            .interactive_idle_window_ms = 15_000,
            .interactive_active = 0,
            .background_active = 3,
            .interactive_waiting = 0,
            .interactive_compat_waiting = 0,
            .background_waiting = 2,
            .has_active_constraint = true,
            .now_ns = 110 * sec,
            .last_interactive_ns = 100 * sec,
        });
        try std.testing.expect(d_capped.in_interactive_window);
        try std.testing.expect(!d_capped.allow_background);
        try std.testing.expectEqual(@as(usize, 0), d_capped.max_background_admit);
        try std.testing.expect(!d_capped.drain_for_loop);
    }

    // 5. Strict Interactive Preemption: T=1 interactive waiting behind T=3 background slots!
    {
        const d_preempt = computeAdmissionPolicy(.{
            .max_slots = 4,
            .reserve_interactive_slots = 1,
            .interactive_idle_window_ms = 15_000,
            .interactive_active = 0,
            .background_active = 3,
            .interactive_waiting = 1,
            .interactive_compat_waiting = 0,
            .background_waiting = 5,
            .has_active_constraint = true,
            .now_ns = 120 * sec,
            .last_interactive_ns = 0,
        });
        try std.testing.expect(d_preempt.in_interactive_window);
        try std.testing.expect(!d_preempt.allow_background);
        try std.testing.expectEqual(@as(usize, 0), d_preempt.max_background_admit);
        try std.testing.expect(d_preempt.drain_for_loop);
        try std.testing.expect(d_preempt.interactive_preemption);
    }

    // 6. Strict Interactive Priority without preemption: compatible interactive immediately takes free warm slot
    {
        const d_immed = computeAdmissionPolicy(.{
            .max_slots = 4,
            .reserve_interactive_slots = 1,
            .interactive_idle_window_ms = 15_000,
            .interactive_active = 0,
            .background_active = 3,
            .interactive_waiting = 1,
            .interactive_compat_waiting = 1,
            .background_waiting = 5,
            .has_active_constraint = true,
            .now_ns = 110 * sec,
            .last_interactive_ns = 100 * sec,
        });
        try std.testing.expect(d_immed.allow_interactive);
        try std.testing.expect(!d_immed.allow_background);
        try std.testing.expectEqual(@as(usize, 1), d_immed.max_interactive_admit);
        try std.testing.expectEqual(@as(usize, 0), d_immed.max_background_admit);
        try std.testing.expect(!d_immed.drain_for_loop);
        try std.testing.expect(!d_immed.interactive_preemption);
    }
}

test "Wave-22/23 P1-2 + P0-Ops: interactive_waiting_flag DevLoop isolation & cancel re-arm, and startup .ntrpck disk prune" {
    const alloc = std.testing.allocator;

    const MockNoop = struct {
        fn resetFn(_: *anyopaque) callconv(.c) void {}
        fn prefixFreeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn getStatsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var mock = MockNoop{};
    var mock_lib: cabi.StrataLib = .{
        .handle = undefined,
        .strata_create = undefined,
        .strata_destroy = undefined,
        .strata_reset = &MockNoop.resetFn,
        .strata_reset_cache_stats = undefined,
        .strata_step = undefined,
        .strata_prefill = undefined,
        .strata_spec_decode_stream = undefined,
        .strata_slot_pool_init = undefined,
        .strata_single_to_slot = undefined,
        .strata_slot_to_single = undefined,
        .strata_slot_step_batch = undefined,
        .strata_slot_spec_step_batch = undefined,
        .strata_prefix_save = undefined,
        .strata_prefix_restore = undefined,
        .strata_prefix_free = &MockNoop.prefixFreeFn,
        .strata_get_telemetry = undefined,
        .strata_get_stats = &MockNoop.getStatsFn,
    };

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 4, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&mock),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"m"} },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = PrefixCache.init(alloc, &mock_lib, @ptrCast(&mock), 8, 4, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
    };
    defer {
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.session_last_snap.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    // 2. P1-2: interactive_waiting_flag stays false when ONLY deferred background requests are queued,
    // flips true for interactive requests or admin barriers, and re-arms waiting_flag on cancellation!
    const bg_req = try alloc.create(GenRequest);
    bg_req.* = .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = &.{},
        .n_gen = 8,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = &.{},
        .ignore_eos = false,
        .want_spec = false,
        .needs_sampling = false,
        .loop_passes = 3,
        .priority = 0, // background
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .prng = std.Random.DefaultPrng.init(3),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
    };
    const int_req = try alloc.create(GenRequest);
    int_req.* = .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = &.{},
        .n_gen = 8,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = &.{},
        .ignore_eos = false,
        .want_spec = false,
        .needs_sampling = false,
        .loop_passes = 3,
        .priority = 1, // interactive
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .prng = std.Random.DefaultPrng.init(4),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
    };

    try eng.waiting.append(bg_req);
    eng.waiting_flag.store(true, .release);
    eng.updatePriorityWaitingCountersLocked();
    try std.testing.expectEqual(@as(u64, 1), eng.background_waiting.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0), eng.interactive_waiting.load(.acquire));
    // DevLoop stays enabled because ONLY a background request is queued!
    try std.testing.expect(!eng.interactive_waiting_flag.load(.acquire));

    // Queue an interactive request -> interactive_waiting_flag flips true
    try eng.waiting.append(int_req);
    eng.updatePriorityWaitingCountersLocked();
    try std.testing.expect(eng.interactive_waiting_flag.load(.acquire));

    // Simulate drain_for_loop clearing waiting_flag=false, then cancelling int_req while bg_req remains:
    // compactCancelledWaitingLocked MUST re-arm waiting_flag=true (no starvation!) and clear interactive_waiting_flag=false!
    eng.waiting_flag.store(false, .release);
    int_req.cancelled.store(true, .release);
    const comp_res = eng.compactCancelledWaitingLocked(null);
    try std.testing.expectEqual(@as(usize, 1), comp_res.cancelled);
    try std.testing.expectEqual(@as(usize, 1), eng.waiting.items.len);
    try std.testing.expect(eng.waiting_flag.load(.acquire));
    try std.testing.expect(!eng.interactive_waiting_flag.load(.acquire));

    // Cleanup remaining bg_req via cancellation
    bg_req.cancelled.store(true, .release);
    const comp_res2 = eng.compactCancelledWaitingLocked(null);
    try std.testing.expectEqual(@as(usize, 1), comp_res2.cancelled);
    try std.testing.expectEqual(@as(usize, 0), eng.waiting.items.len);
    try std.testing.expect(!eng.waiting_flag.load(.acquire));
    try std.testing.expect(!eng.interactive_waiting_flag.load(.acquire));

    // 3. P0-Ops: Startup .ntrpck disk cache pruning removes untracked orphans + .tmp and obeys max_bytes by oldest mtime!
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const tmp_abs = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(tmp_abs);

    // Create: 1 crash .tmp, 1 orphaned stale .ntrpck, and 3 tracked .ntrpck files (4096 B each) with distinct mtimes
    var f_tmp = try tmp_dir.dir.createFile("stale.ntrpck.1.tmp", .{});
    try f_tmp.writeAll(&[_]u8{0xAA} ** 512);
    f_tmp.close();

    var f_orphan = try tmp_dir.dir.createFile("orphan_old_model.ntrpck", .{});
    try f_orphan.writeAll(&[_]u8{0xBB} ** 4096);
    f_orphan.close();

    var f_old = try tmp_dir.dir.createFile("tracked_oldest.ntrpck", .{});
    try f_old.writeAll(&[_]u8{0x11} ** 4096);
    try f_old.updateTimes(1_000_000_000, 1_000_000_000);
    f_old.close();

    var f_mid = try tmp_dir.dir.createFile("tracked_mid.ntrpck", .{});
    try f_mid.writeAll(&[_]u8{0x22} ** 4096);
    try f_mid.updateTimes(2_000_000_000, 2_000_000_000);
    f_mid.close();

    var f_new = try tmp_dir.dir.createFile("tracked_newest.ntrpck", .{});
    try f_new.writeAll(&[_]u8{0x33} ** 4096);
    try f_new.updateTimes(3_000_000_000, 3_000_000_000);
    f_new.close();

    // Also create a non-.ntrpck file that MUST be left untouched!
    var f_note = try tmp_dir.dir.createFile("README.txt", .{});
    try f_note.writeAll("keep me");
    f_note.close();

    var tracked = std.StringHashMap(void).init(alloc);
    defer tracked.deinit();
    try tracked.put("tracked_oldest.ntrpck", {});
    try tracked.put("tracked_mid.ntrpck", {});
    try tracked.put("tracked_newest.ntrpck", {});

    // Max quota = 8192 bytes -> orphan + tmp deleted, oldest tracked evicted, mid + newest preserved!
    const pst = prunePrefixCacheDiskFiles(alloc, tmp_abs, 8192, &tracked, true);
    try std.testing.expectEqual(@as(usize, 1), pst.tmp_removed);
    try std.testing.expectEqual(@as(usize, 1), pst.orphans_removed);
    try std.testing.expectEqual(@as(usize, 1), pst.quota_evicted);
    try std.testing.expectEqual(@as(usize, 2), pst.remaining_files);
    try std.testing.expectEqual(@as(u64, 8192), pst.remaining_bytes);
    try std.testing.expectError(error.FileNotFound, tmp_dir.dir.statFile("stale.ntrpck.1.tmp"));
    try std.testing.expectError(error.FileNotFound, tmp_dir.dir.statFile("orphan_old_model.ntrpck"));
    try std.testing.expectError(error.FileNotFound, tmp_dir.dir.statFile("tracked_oldest.ntrpck"));
    _ = try tmp_dir.dir.statFile("tracked_mid.ntrpck");
    _ = try tmp_dir.dir.statFile("tracked_newest.ntrpck");
    _ = try tmp_dir.dir.statFile("README.txt");

    // 3b. End-to-end NvmePrefixCache startup prune: mismatched-fingerprint .ntrpck file on disk is purged while matching one survives!
    var tmp_dir2 = std.testing.tmpDir(.{});
    defer tmp_dir2.cleanup();
    const tmp_abs2 = try tmp_dir2.dir.realpathAlloc(alloc, ".");
    defer alloc.free(tmp_abs2);

    const id_old = nvme_pck.ModelIdentity{ .n_layers = 4, .hidden = 16, .vocab = 100, .model_salt = "model_v1" };
    const id_new = nvme_pck.ModelIdentity{ .n_layers = 4, .hidden = 16, .vocab = 100, .model_salt = "model_v2" };
    const payload = [_]u8{0x5A} ** 4096;
    const ck_toks = [_]i32{ 1, 2, 3, 4 };
    {
        const dpc_old = try nvme_pck.NvmePrefixCache.init(alloc, .{
            .dir_path = tmp_abs2,
            .max_disk_gb = 1.0,
            .min_tokens = 2,
            .spawn_writer_thread = false,
        }, id_old);
        defer dpc_old.deinit();
        try std.testing.expect(try dpc_old.saveSync(&ck_toks, &payload, 1, 3, 0));
    }
    {
        const dpc_new = try nvme_pck.NvmePrefixCache.init(alloc, .{
            .dir_path = tmp_abs2,
            .max_disk_gb = 1.0,
            .min_tokens = 2,
            .spawn_writer_thread = false,
        }, id_new);
        defer dpc_new.deinit();
        // Prior model_v1 checkpoint was rejected on scan -> pruneNvmePrefixCacheOnStartup MUST delete it!
        try std.testing.expectEqual(@as(usize, 0), dpc_new.stats().entries);
        const st2 = pruneNvmePrefixCacheOnStartup(alloc, dpc_new);
        try std.testing.expectEqual(@as(usize, 1), st2.orphans_removed);
        try std.testing.expectEqual(@as(usize, 0), st2.remaining_files);
        try std.testing.expectEqual(@as(u64, 0), st2.remaining_bytes);
    }
}

test "Wave 24: FERN Dual-Bank KV CLI flag parsing & bounds validation" {
    // 1. Defaults (strictly OFF, W=256, halt_eps=0.0)
    {
        const empty = [_][]const u8{};
        const cfg = try parseFernDualBankCliArgs(&empty);
        try std.testing.expect(!cfg.enabled);
        try std.testing.expectEqual(@as(i32, 256), cfg.window_w);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), cfg.halt_eps, 1e-7);
    }

    // 2. Full valid flags (min, default, max window bounds + non-zero halt_eps)
    {
        const args = [_][]const u8{
            "--loop-pack",
            "/tmp/loop",
            "--loop-dual-bank-kv",
            "--loop-dual-bank-w",
            "512",
            "--loop-fern-halt-eps",
            "0.015",
        };
        const cfg = try parseFernDualBankCliArgs(&args);
        try std.testing.expect(cfg.enabled);
        try std.testing.expectEqual(@as(i32, 512), cfg.window_w);
        try std.testing.expectApproxEqAbs(@as(f32, 0.015), cfg.halt_eps, 1e-6);
    }
    try std.testing.expectEqual(@as(i32, 32), try parseFernDualBankWindowW("32"));
    try std.testing.expectEqual(@as(i32, 2048), try parseFernDualBankWindowW("2048"));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), try parseFernHaltEps("0.0"), 1e-7);

    // 3. Invalid bounds and malformed values rejected cleanly
    try std.testing.expectError(error.InvalidFernWindowW, parseFernDualBankWindowW("31"));
    try std.testing.expectError(error.InvalidFernWindowW, parseFernDualBankWindowW("2049"));
    try std.testing.expectError(error.InvalidFernWindowW, parseFernDualBankWindowW("0"));
    try std.testing.expectError(error.InvalidFernWindowW, parseFernDualBankWindowW("abc"));
    try std.testing.expectError(error.InvalidFernHaltEps, parseFernHaltEps("-0.01"));
    try std.testing.expectError(error.InvalidFernHaltEps, parseFernHaltEps("nan"));
    try std.testing.expectError(error.InvalidFernHaltEps, parseFernHaltEps("inf"));
    const missing_w = [_][]const u8{"--loop-dual-bank-w"};
    try std.testing.expectError(error.MissingFlagValue, parseFernDualBankCliArgs(&missing_w));
    const missing_eps = [_][]const u8{"--loop-fern-halt-eps"};
    try std.testing.expectError(error.MissingFlagValue, parseFernDualBankCliArgs(&missing_eps));
}

test "Wave 24: FERN Dual-Bank KV mock C-ABI dispatch & graceful null-symbol fallback" {
    const MockFernState = struct {
        var calls: usize = 0;
        var last_enabled: i32 = -1;
        var last_w: i32 = -1;
        var last_eps: f32 = -1.0;
        var active: bool = false;
        var fail_next: bool = false;
        var kv_bytes_saved: i64 = 0;
        var tokens_halted: i64 = 0;
        var passes_saved: i64 = 0;

        fn reset() void {
            calls = 0;
            last_enabled = -1;
            last_w = -1;
            last_eps = -1.0;
            active = false;
            fail_next = false;
            kv_bytes_saved = 0;
            tokens_halted = 0;
            passes_saved = 0;
        }

        fn mockConfigure(_: *anyopaque, en: i32, w: i32, eps: f32) callconv(.c) i32 {
            calls += 1;
            last_enabled = en;
            last_w = w;
            last_eps = eps;
            if (fail_next) return -1;
            active = (en != 0);
            kv_bytes_saved = if (active) (256 * 1024 * 1024 - @as(i64, w) * 4 * 2 * 256 * 4) else 0;
            return 0;
        }

        fn mockGetStats(_: *anyopaque, out_kv: ?*i64, out_tok: ?*i64, out_pass: ?*i64) callconv(.c) i32 {
            if (out_kv) |p| p.* = kv_bytes_saved;
            if (out_tok) |p| p.* = tokens_halted;
            if (out_pass) |p| p.* = passes_saved;
            return if (active) 1 else 0;
        }
    };

    var dummy_handle: u8 = 0;
    const h_ptr: *anyopaque = @ptrCast(&dummy_handle);

    // 1. Graceful null-symbol fallback (older .so lacking Wave 24 FERN symbols)
    {
        var old_lib: cabi.StrataLib = .{
            .handle = undefined,
            .strata_create = undefined,
            .strata_destroy = undefined,
            .strata_reset = undefined,
            .strata_reset_cache_stats = undefined,
            .strata_step = undefined,
            .strata_prefill = undefined,
            .strata_spec_decode_stream = undefined,
            .strata_slot_pool_init = undefined,
            .strata_single_to_slot = undefined,
            .strata_slot_to_single = undefined,
            .strata_slot_step_batch = undefined,
            .strata_slot_spec_step_batch = undefined,
            .strata_prefix_save = undefined,
            .strata_prefix_restore = undefined,
            .strata_prefix_free = undefined,
            .strata_get_telemetry = undefined,
            .strata_get_stats = undefined,
            .strata_configure_fern_dual_bank = null,
            .strata_get_fern_dual_bank_stats = null,
        };
        const en_cfg: FernDualBankConfig = .{ .enabled = true, .window_w = 256, .halt_eps = 0.02 };
        try std.testing.expectEqual(FernConfigureOutcome.unsupported_symbol, configureFernDualBankOnHandle(&old_lib, h_ptr, en_cfg));
        const st = queryFernDualBankStatsOnHandle(&old_lib, h_ptr, en_cfg);
        try std.testing.expect(!st.enabled);
        try std.testing.expectEqual(@as(i64, 0), st.kv_bytes_saved);
        try std.testing.expectEqual(@as(i64, 0), st.tokens_halted);
        try std.testing.expectEqual(@as(i64, 0), st.passes_saved);
    }

    // 2. Active C-ABI dispatch: default-OFF skips configure; opt-in forwards exact params & reads telemetry
    {
        MockFernState.reset();
        var lib: cabi.StrataLib = .{
            .handle = undefined,
            .strata_create = undefined,
            .strata_destroy = undefined,
            .strata_reset = undefined,
            .strata_reset_cache_stats = undefined,
            .strata_step = undefined,
            .strata_prefill = undefined,
            .strata_spec_decode_stream = undefined,
            .strata_slot_pool_init = undefined,
            .strata_single_to_slot = undefined,
            .strata_slot_to_single = undefined,
            .strata_slot_step_batch = undefined,
            .strata_slot_spec_step_batch = undefined,
            .strata_prefix_save = undefined,
            .strata_prefix_restore = undefined,
            .strata_prefix_free = undefined,
            .strata_get_telemetry = undefined,
            .strata_get_stats = undefined,
            .strata_configure_fern_dual_bank = &MockFernState.mockConfigure,
            .strata_get_fern_dual_bank_stats = &MockFernState.mockGetStats,
        };

        // Default OFF must NEVER call strata_configure_fern_dual_bank
        const off_cfg: FernDualBankConfig = .{};
        try std.testing.expectEqual(FernConfigureOutcome.skipped_disabled, configureFernDualBankOnHandle(&lib, h_ptr, off_cfg));
        try std.testing.expectEqual(@as(usize, 0), MockFernState.calls);
        const st_off = queryFernDualBankStatsOnHandle(&lib, h_ptr, off_cfg);
        try std.testing.expect(!st_off.enabled);

        // Enabled opt-in forwards (1, 512, 0.025) cleanly and exposes saved KV + halt telemetry
        const on_cfg: FernDualBankConfig = .{ .enabled = true, .window_w = 512, .halt_eps = 0.025 };
        try std.testing.expectEqual(FernConfigureOutcome.configured, configureFernDualBankOnHandle(&lib, h_ptr, on_cfg));
        try std.testing.expectEqual(@as(usize, 1), MockFernState.calls);
        try std.testing.expectEqual(@as(i32, 1), MockFernState.last_enabled);
        try std.testing.expectEqual(@as(i32, 512), MockFernState.last_w);
        try std.testing.expectApproxEqAbs(@as(f32, 0.025), MockFernState.last_eps, 1e-6);

        MockFernState.tokens_halted = 42;
        MockFernState.passes_saved = 84;
        const st_on = queryFernDualBankStatsOnHandle(&lib, h_ptr, on_cfg);
        try std.testing.expect(st_on.enabled);
        try std.testing.expectEqual(@as(i32, 512), st_on.window_w);
        try std.testing.expectApproxEqAbs(@as(f32, 0.025), st_on.halt_eps, 1e-6);
        try std.testing.expect(st_on.kv_bytes_saved > 0);
        try std.testing.expectEqual(@as(i64, 42), st_on.tokens_halted);
        try std.testing.expectEqual(@as(i64, 84), st_on.passes_saved);

        // Failure return code propagates cleanly as .failed
        MockFernState.fail_next = true;
        try std.testing.expectEqual(FernConfigureOutcome.failed, configureFernDualBankOnHandle(&lib, h_ptr, on_cfg));
    }
}

test "max_slots=1 devloop barrier isolation and resolveEffectiveMaxSlots cap" {
    try std.testing.expectEqual(@as(usize, 1), resolveEffectiveMaxSlots(1, 4));
    try std.testing.expectEqual(@as(usize, 1), resolveEffectiveMaxSlots(0, 4));
    try std.testing.expectEqual(@as(usize, 4), resolveEffectiveMaxSlots(8, 4));
    try std.testing.expectEqual(@as(usize, 4), resolveEffectiveMaxSlots(4, 8));
    try std.testing.expectEqual(@as(usize, 1), resolveEffectiveMaxSlots(1, 0));
    try std.testing.expectEqual(@as(usize, MAX_SLOTS), resolveEffectiveMaxSlots(MAX_SLOTS + 16, MAX_SLOTS + 32));

    const alloc = std.testing.allocator;
    const MockNoop = struct {
        fn resetFn(_: *anyopaque) callconv(.c) void {}
        fn prefixFreeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn getStatsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var mock = MockNoop{};
    var mock_lib: cabi.StrataLib = .{
        .handle = undefined,
        .strata_create = undefined,
        .strata_destroy = undefined,
        .strata_reset = &MockNoop.resetFn,
        .strata_reset_cache_stats = undefined,
        .strata_step = undefined,
        .strata_prefill = undefined,
        .strata_spec_decode_stream = undefined,
        .strata_slot_pool_init = undefined,
        .strata_single_to_slot = undefined,
        .strata_slot_to_single = undefined,
        .strata_slot_step_batch = undefined,
        .strata_slot_spec_step_batch = undefined,
        .strata_prefix_save = undefined,
        .strata_prefix_restore = undefined,
        .strata_prefix_free = &MockNoop.prefixFreeFn,
        .strata_get_telemetry = undefined,
        .strata_get_stats = &MockNoop.getStatsFn,
    };

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 1, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&mock),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"m"}, .max_slots = 1 },
        .created_ts = 0,
        .max_slots = resolveEffectiveMaxSlots(1, 4),
        .prefix_cache = PrefixCache.init(alloc, &mock_lib, @ptrCast(&mock), 8, 4, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
    };
    defer {
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.session_last_snap.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    const int_req = try alloc.create(GenRequest);
    int_req.* = .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = &.{},
        .n_gen = 8,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = &.{},
        .ignore_eos = false,
        .want_spec = false,
        .needs_sampling = false,
        .loop_passes = 1,
        .priority = 1,
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .prng = std.Random.DefaultPrng.init(7),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
    };
    try eng.waiting.append(int_req);
    eng.updatePriorityWaitingCountersLocked();
    try std.testing.expectEqual(@as(usize, 1), eng.max_slots);
    try std.testing.expect(eng.interactive_waiting_flag.load(.acquire));
    try std.testing.expect(!eng.admin_barrier_flag.load(.acquire));

    // Pending hotswap flips admin_barrier_flag true, clearing when pending_hotswap clears.
    var fake_hs = HotswapTask{ .target = .q3_32, .update_default = false, .force = false };
    eng.pending_hotswap = &fake_hs;
    eng.updatePriorityWaitingCountersLocked();
    try std.testing.expect(eng.admin_barrier_flag.load(.acquire));
    eng.pending_hotswap = null;
    eng.updateAdminBarrierFlagLocked();
    try std.testing.expect(!eng.admin_barrier_flag.load(.acquire));

    // stop_flag flips admin_barrier_flag true even with no pending hotswap.
    eng.stop_flag.store(true, .release);
    eng.updatePriorityWaitingCountersLocked();
    try std.testing.expect(eng.admin_barrier_flag.load(.acquire));

    int_req.cancelled.store(true, .release);
    _ = eng.compactCancelledWaitingLocked(null);
}

test "v16.0 computeDevloopMaxRounds ramps 2 -> 8 -> steady, enforces kMaxBurstToks cap, and ThinkGuard clamps to 1" {
    const E = NeuTRServingEngine;
    // Default steady target is 8 (reverted from 24 so streaming clients get responsive per-burst deltas)
    try std.testing.expectEqual(@as(i32, 8), E.DEVLOOP_DEFAULT_MAX_RDS);
    try std.testing.expectEqual(@as(i32, 2), E.computeDevloopMaxRounds(E.DEVLOOP_DEFAULT_MAX_RDS, 7, 0, false));
    try std.testing.expectEqual(@as(i32, 8), E.computeDevloopMaxRounds(E.DEVLOOP_DEFAULT_MAX_RDS, 7, 1, false));
    try std.testing.expectEqual(@as(i32, 8), E.computeDevloopMaxRounds(E.DEVLOOP_DEFAULT_MAX_RDS, 7, 2, false));

    // Explicit env override (e.g. target=24): dk=7 -> burst_cap=32 -> 2, 8, 24 (24 * 8 = 192 <= 256)
    try std.testing.expectEqual(@as(i32, 2), E.computeDevloopMaxRounds(24, 7, 0, false));
    try std.testing.expectEqual(@as(i32, 8), E.computeDevloopMaxRounds(24, 7, 1, false));
    try std.testing.expectEqual(@as(i32, 24), E.computeDevloopMaxRounds(24, 7, 2, false));
    try std.testing.expectEqual(@as(i32, 24), E.computeDevloopMaxRounds(24, 7, 99, false));

    // dk=15: burst_cap = 256 / 16 = 16 -> steady MUST clamp to 16 so 16 * 16 = 256 <= 256!
    try std.testing.expectEqual(@as(i32, 2), E.computeDevloopMaxRounds(24, 15, 0, false));
    try std.testing.expectEqual(@as(i32, 8), E.computeDevloopMaxRounds(24, 15, 1, false));
    try std.testing.expectEqual(@as(i32, 16), E.computeDevloopMaxRounds(24, 15, 2, false));
    try std.testing.expectEqual(@as(i32, 16), E.computeDevloopMaxRounds(32, 15, 5, false));

    // Explicit smaller override honored on every burst
    try std.testing.expectEqual(@as(i32, 1), E.computeDevloopMaxRounds(1, 7, 0, false));
    try std.testing.expectEqual(@as(i32, 1), E.computeDevloopMaxRounds(1, 7, 2, false));
    try std.testing.expectEqual(@as(i32, 2), E.computeDevloopMaxRounds(4, 7, 0, false));
    try std.testing.expectEqual(@as(i32, 4), E.computeDevloopMaxRounds(4, 7, 1, false));
    try std.testing.expectEqual(@as(i32, 4), E.computeDevloopMaxRounds(4, 7, 2, false));

    // Lazy Photon decode warmup always stays at 1
    try std.testing.expectEqual(@as(i32, 1), E.computeDevloopMaxRounds(24, 7, 5, true));

    // ThinkGuard multi-round clamp: any positive think_close_bias or rep_loop_count >= 4 clamps max_rds to 1
    try std.testing.expectEqual(@as(i32, 8), E.clampDevloopMaxRoundsForThinkGuard(8, 0.0, 0));
    try std.testing.expectEqual(@as(i32, 8), E.clampDevloopMaxRoundsForThinkGuard(8, 0.0, 3));
    try std.testing.expectEqual(@as(i32, 1), E.clampDevloopMaxRoundsForThinkGuard(8, 4.0, 0));
    try std.testing.expectEqual(@as(i32, 1), E.clampDevloopMaxRoundsForThinkGuard(8, 0.5, 0));
    try std.testing.expectEqual(@as(i32, 1), E.clampDevloopMaxRoundsForThinkGuard(8, 0.0, 4));
    try std.testing.expectEqual(@as(i32, 1), E.clampDevloopMaxRoundsForThinkGuard(24, 6.5, 12));
}

test "v16.0 shouldCapSlotMaxKForLoopGuard caps thinking at >= 75% of >= 2048 budget and on active loops" {
    const E = NeuTRServingEngine;
    // Below 75% of >= 2048 budget inside <think> with no loop -> stays in multi-token SpecDevLoop
    try std.testing.expect(!E.shouldCapSlotMaxKForLoopGuard(true, true, false, 0, 3071, 4096, 3071, 15, false, 0));
    try std.testing.expect(!E.shouldCapSlotMaxKForLoopGuard(true, true, false, 0, 1535, 2048, 1535, 7, false, 0));
    // At or past 75% of >= 2048 budget inside <think> -> MUST cap to smax_k=1 so ThinkGuard closes cleanly!
    try std.testing.expect(E.shouldCapSlotMaxKForLoopGuard(true, true, false, 0, 3072, 4096, 3072, 15, false, 0));
    try std.testing.expect(E.shouldCapSlotMaxKForLoopGuard(true, true, false, 0, 3100, 4096, 3100, 15, false, 0));
    try std.testing.expect(E.shouldCapSlotMaxKForLoopGuard(true, true, false, 0, 1536, 2048, 1536, 7, false, 0));
    // Budgets below 2048 do not trigger the 75% >=2048 cap
    try std.testing.expect(!E.shouldCapSlotMaxKForLoopGuard(true, true, false, 0, 900, 1024, 900, 7, false, 0));
    // Genuine rep loop, think convergence, and content rep loop still cap as expected
    try std.testing.expect(E.shouldCapSlotMaxKForLoopGuard(true, true, true, 0, 1200, 4096, 1200, 15, false, 0));
    try std.testing.expect(E.shouldCapSlotMaxKForLoopGuard(true, true, false, 4, 64, 4096, 64, 15, false, 0));
    try std.testing.expect(E.shouldCapSlotMaxKForLoopGuard(true, false, false, 0, 0, 4096, 100, 15, false, 16));
    try std.testing.expect(!E.shouldCapSlotMaxKForLoopGuard(false, true, true, 10, 4090, 4096, 4090, 15, false, 32));
}

test "v16.0 burst delta coalescing collapses contiguous deltas and flushes before control transitions & stop sequences" {
    const alloc = std.testing.allocator;
    const tok_json =
        \\{
        \\  "model": {"vocab": {"He": 0, "llo": 1, " ": 2, "wo": 3, "rld": 4, "A": 5, "B": 6, "STOP": 7, "\n": 8, "\n\n": 9}, "merges": []},
        \\  "added_tokens": [
        \\    {"id": 248045, "content": "<|im_start|>", "special": true},
        \\    {"id": 248046, "content": "<|im_end|>", "special": true},
        \\    {"id": 248058, "content": "<tool_call>", "special": false},
        \\    {"id": 248059, "content": "</tool_call>", "special": false},
        \\    {"id": 248068, "content": "<think>", "special": false},
        \\    {"id": 248069, "content": "</think>", "special": false}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();

    const MockFree = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var dummy: u8 = 0;
    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = &MockFree.freeFn;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var vidx = try tool_gram.VocabGrammarIndex.init(alloc, &tok, 248100);
    defer vidx.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = &tok,
        .cfg = .{ .served_models = &.{"m"} },
        .created_ts = 0,
        .max_slots = 2,
        .prefix_cache = PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .tool_ids = tool_shield.ToolTokenIds.fromTokenizer(&tok),
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = vidx,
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

    // Case 0: Default (burst_sse_coalesce = false) emits per-token deltas immediately (no burst-wide coalescing)
    {
        try std.testing.expect(!eng.burst_sse_coalesce);
        const req = try alloc.create(GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.alloc(i32, 0),
            .n_gen = 32,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = try alloc.alloc([]u8, 0),
            .is_chat = false,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(0),
            .event_q = EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();

        const burst = [_]i32{ 0, 1, 2, 3, 4 }; // "He", "llo", " ", "wo", "rld"
        eng.beginBurstDeltaCoalesce(req);
        {
            defer eng.endBurstDeltaCoalesce(req);
            for (burst) |t| {
                if (eng.acceptToken(req, t)) break;
            }
        }
        var events = std.ArrayList(StreamEvent).init(alloc);
        defer {
            for (events.items) |*ev| ev.deinit(alloc);
            events.deinit();
        }
        while (req.event_q.popTimeout(0)) |ev| try events.append(ev);
        try std.testing.expectEqual(@as(usize, 5), events.items.len);
        try std.testing.expectEqualStrings("He", events.items[0].delta);
        try std.testing.expectEqualStrings("llo", events.items[1].delta);
        try std.testing.expectEqualStrings(" ", events.items[2].delta);
        try std.testing.expectEqualStrings("wo", events.items[3].delta);
        try std.testing.expectEqualStrings("rld", events.items[4].delta);
    }

    // Opt-in STRATA_BURST_SSE_COALESCE=1 behavior:
    eng.burst_sse_coalesce = true;

    // Case 1: Think -> coalesced reasoning -> </think>\n\n -> coalesced content -> <tool_call> -> coalesced tool body -> </tool_call> -> EOS
    {
        const req = try alloc.create(GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.alloc(i32, 0),
            .n_gen = 64,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = try alloc.alloc([]u8, 0),
            .is_chat = true,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(1),
            .event_q = EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();

        // Feed an entire multi-transition burst under coalescing:
        // <think> He llo \n </think> \n\n wo rld <tool_call> A B </tool_call> He <|im_end|>
        const burst = [_]i32{ 248068, 0, 1, 8, 248069, 9, 3, 4, 248058, 5, 6, 248059, 0, 248046 };
        eng.beginBurstDeltaCoalesce(req);
        {
            defer eng.endBurstDeltaCoalesce(req);
            for (burst) |t| {
                if (eng.acceptToken(req, t)) break;
            }
        }

        // Expect exact coalesced event order:
        // 1: think_open
        // 2: delta("Hello\n")
        // 3: think_close
        // 4: delta("\n\nworld")
        // 5: tool_call_open
        // 6: delta("AB")
        // 7: tool_call_close
        // 8: delta("He")
        var events = std.ArrayList(StreamEvent).init(alloc);
        defer {
            for (events.items) |*ev| ev.deinit(alloc);
            events.deinit();
        }
        while (req.event_q.popTimeout(0)) |ev| try events.append(ev);

        try std.testing.expectEqual(@as(usize, 8), events.items.len);
        try std.testing.expect(events.items[0] == .think_open);
        try std.testing.expectEqualStrings("Hello\n", events.items[1].delta);
        try std.testing.expect(events.items[2] == .think_close);
        try std.testing.expectEqualStrings("\n\nworld", events.items[3].delta);
        try std.testing.expect(events.items[4] == .tool_call_open);
        try std.testing.expectEqualStrings("AB", events.items[5].delta);
        try std.testing.expect(events.items[6] == .tool_call_close);
        try std.testing.expectEqualStrings("He", events.items[7].delta);
        try std.testing.expectEqualStrings("stop", req.finish_reason);
    }

    // Case 2: Stop sequence mid-burst flushes exact trimmed coalesced prefix and halts cleanly
    {
        const stops = try alloc.alloc([]u8, 1);
        stops[0] = try alloc.dupe(u8, "STOP");
        const req = try alloc.create(GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.alloc(i32, 0),
            .n_gen = 32,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = stops,
            .is_chat = false,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(2),
            .event_q = EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();

        const burst = [_]i32{ 0, 1, 2, 7, 3, 4 }; // "He", "llo", " ", "STOP", "wo", "rld"
        eng.beginBurstDeltaCoalesce(req);
        {
            defer eng.endBurstDeltaCoalesce(req);
            for (burst) |t| {
                if (eng.acceptToken(req, t)) break;
            }
        }
        var ev = req.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        defer ev.deinit(alloc);
        try std.testing.expectEqualStrings("Hello ", ev.delta);
        try std.testing.expectEqual(@as(?StreamEvent, null), req.event_q.popTimeout(0));
        try std.testing.expectEqualStrings("stop", req.finish_reason);
    }
}

test "v17 computeDevloopMaxRoundsEx skips solo ramp on max_slots == 1 and bounds stop bursts" {
    const E = NeuTRServingEngine;
    // Solo serving (solo_no_ramp = true, has_stops = false): skips 2 -> 8 ramp immediately on burst 0!
    try std.testing.expectEqual(@as(i32, 24), E.computeDevloopMaxRoundsEx(24, 7, 0, false, true, false));
    try std.testing.expectEqual(@as(i32, 16), E.computeDevloopMaxRoundsEx(24, 15, 0, false, true, false));
    try std.testing.expectEqual(@as(i32, 16), E.computeDevloopMaxRoundsEx(32, 15, 0, false, true, false));
    try std.testing.expectEqual(@as(i32, 4), E.computeDevloopMaxRoundsEx(4, 7, 0, false, true, false));

    // Solo serving with client stop sequences (solo_no_ramp = true, has_stops = true):
    // skips 2-round ramp AND bounds burst to DEVLOOP_STOP_MAX_RDS (8) on burst 0+!
    try std.testing.expectEqual(@as(i32, E.DEVLOOP_STOP_MAX_RDS), E.computeDevloopMaxRoundsEx(24, 7, 0, false, true, true));
    try std.testing.expectEqual(@as(i32, E.DEVLOOP_STOP_MAX_RDS), E.computeDevloopMaxRoundsEx(24, 15, 0, false, true, true));
    try std.testing.expectEqual(@as(i32, 4), E.computeDevloopMaxRoundsEx(4, 15, 0, false, true, true));

    // Multi-slot serving with stop sequences (solo_no_ramp = false, has_stops = true):
    // preserves 2 -> 8 ramp and caps steady state at DEVLOOP_STOP_MAX_RDS (8).
    try std.testing.expectEqual(@as(i32, 2), E.computeDevloopMaxRoundsEx(24, 7, 0, false, false, true));
    try std.testing.expectEqual(@as(i32, 8), E.computeDevloopMaxRoundsEx(24, 7, 1, false, false, true));
    try std.testing.expectEqual(@as(i32, E.DEVLOOP_STOP_MAX_RDS), E.computeDevloopMaxRoundsEx(24, 7, 2, false, false, true));
    try std.testing.expectEqual(@as(i32, E.DEVLOOP_STOP_MAX_RDS), E.computeDevloopMaxRoundsEx(24, 15, 5, false, false, true));

    // Lazy Photon decode warmup always stays at 1 regardless of solo_no_ramp / has_stops.
    try std.testing.expectEqual(@as(i32, 1), E.computeDevloopMaxRoundsEx(24, 15, 0, true, true, false));
    try std.testing.expectEqual(@as(i32, 1), E.computeDevloopMaxRoundsEx(24, 15, 0, true, true, true));
}

test "v17 proposeFullHistorySuffix matches tool schemas beyond 4K ring and guards natural prose" {
    const alloc = std.testing.allocator;
    const E = NeuTRServingEngine;

    // Construct a >5K-token prompt whose system-prompt tool schema sits at tokens [0..14]
    // (evicted from the 4096-token GPU ring!), followed by 5000 filler tokens.
    var prompt = try alloc.alloc(i32, 5020);
    defer alloc.free(prompt);
    for (prompt, 0..) |*slot, i| slot.* = @intCast(10000 + i);

    // System-prompt tool call template at offset 10..20 (distance > 5000 tokens from end!)
    const schema_prefix = [_]i32{ 248058, 101, 102, 103 }; // 4-token tool/XML prefix
    const schema_cont = [_]i32{ 201, 202, 203, 204, 205, 206 }; // 6-token continuation
    for (schema_prefix, 0..) |t, j| prompt[10 + j] = t;
    for (schema_cont, 0..) |t, j| prompt[14 + j] = t;

    // Model has just emitted the same 4-token tool/XML prefix in gen_ids
    const gen_ids = [_]i32{ 248058, 101, 102, 103 };
    var hints: [grace_soc.SUFFIX_MAX_DRAFT_TOKENS]i32 = undefined;

    // Tool/XML context (min_match_len = 4, min_cont = 4) MUST match across >5K distance!
    const prop_tool = E.proposeFullHistorySuffix(prompt, &gen_ids, 103, 4, 4, &hints);
    try std.testing.expectEqual(@as(usize, 15), prop_tool.len);
    try std.testing.expectEqual(@as(usize, 4), prop_tool.match_len);
    try std.testing.expect(prop_tool.match_distance > 4096);
    try std.testing.expectEqualSlices(i32, &schema_cont, hints[0..schema_cont.len]);

    // Natural prose mode (min_match_len = 5) MUST reject the 4-token match -> zero false positives!
    const prop_prose = E.proposeFullHistorySuffix(prompt, &gen_ids, 103, 5, 4, &hints);
    try std.testing.expectEqual(@as(usize, 0), prop_prose.len);

    // Wrong expected_anchor MUST reject cleanly
    const prop_bad_anc = E.proposeFullHistorySuffix(prompt, &gen_ids, 999, 4, 4, &hints);
    try std.testing.expectEqual(@as(usize, 0), prop_bad_anc.len);

    // Multi-turn match spanning prompt tail into gen_ids with ml == 5 and exact 6-token continuation
    const p2 = [_]i32{ 1, 2, 3, 4, 5, 50, 51, 52, 53, 54, 55, 90, 91, 92, 1, 2, 3 };
    const g2 = [_]i32{ 4, 5 };
    const prop_span = E.proposeFullHistorySuffix(&p2, &g2, 5, 5, 4, &hints);
    try std.testing.expectEqual(@as(usize, 5), prop_span.match_len);
    try std.testing.expectEqual(@as(usize, 14), prop_span.len);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 50, 51, 52, 53, 54, 55 }, hints[0..6]);
}

test "v17 devloop stop-sequence bursts trim multi-token stops and </tool_call> without leaking overshoot" {
    const alloc = std.testing.allocator;
    const tok_json =
        \\{
        \\  "model": {"vocab": {"He": 0, "llo": 1, " ": 2, "wo": 3, "rld": 4, "A": 5, "B": 6, "```": 7, "\n": 8, "\n\n": 9}, "merges": []},
        \\  "added_tokens": [
        \\    {"id": 248045, "content": "<|im_start|>", "special": true},
        \\    {"id": 248046, "content": "<|im_end|>", "special": true},
        \\    {"id": 248058, "content": "<tool_call>", "special": false},
        \\    {"id": 248059, "content": "</tool_call>", "special": false},
        \\    {"id": 248068, "content": "<think>", "special": false},
        \\    {"id": 248069, "content": "</think>", "special": false}
        \\  ]
        \\}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();

    const MockFree = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var dummy: u8 = 0;
    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = &MockFree.freeFn;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var vidx = try tool_gram.VocabGrammarIndex.init(alloc, &tok, 248100);
    defer vidx.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = &tok,
        .cfg = .{ .served_models = &.{"m"} },
        .created_ts = 0,
        .max_slots = 1,
        .burst_sse_coalesce = true,
        .prefix_cache = PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .tool_ids = tool_shield.ToolTokenIds.fromTokenizer(&tok),
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = vidx,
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

    // Case 1: Multi-token split stop `"\n```"` inside a devloop burst followed by overshoot tokens ("wo", "rld").
    // Must hold back `"\n"`, halt immediately on `"```"`, set finish_reason="stop", and leak ZERO bytes!
    {
        const stops = try alloc.alloc([]u8, 1);
        stops[0] = try alloc.dupe(u8, "\n```");
        const req = try alloc.create(GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.alloc(i32, 0),
            .n_gen = 32,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = stops,
            .is_chat = false,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(3),
            .event_q = EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();

        // Burst: "He", "llo", "\n", "```", "wo", "rld"
        const burst = [_]i32{ 0, 1, 8, 7, 3, 4 };
        var stopped_at: usize = 999;
        eng.beginBurstDeltaCoalesce(req);
        {
            defer eng.endBurstDeltaCoalesce(req);
            for (burst, 0..) |t, j| {
                if (eng.acceptToken(req, t)) {
                    stopped_at = j;
                    break;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 3), stopped_at);
        try std.testing.expectEqualStrings("stop", req.finish_reason);
        try std.testing.expectEqualStrings("Hello", req.emitted_text.items);
        var ev = req.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        defer ev.deinit(alloc);
        try std.testing.expectEqualStrings("Hello", ev.delta);
        try std.testing.expectEqual(@as(?StreamEvent, null), req.event_q.popTimeout(0));
    }

    // Case 2: Chat request with `stop: ["</tool_call>"]` and trailing overshoot tokens after 248059.
    // Must close `.tool_call_close`, halt at 248059 with finish_reason="stop", and leak ZERO trailing tokens!
    {
        const stops = try alloc.alloc([]u8, 1);
        stops[0] = try alloc.dupe(u8, "</tool_call>");
        const req = try alloc.create(GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.alloc(i32, 0),
            .n_gen = 32,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = stops,
            .is_chat = true,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(4),
            .event_q = EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();

        // Burst: <tool_call>, "A", "B", </tool_call>, "wo", "rld" (overshoot!)
        const burst = [_]i32{ 248058, 5, 6, 248059, 3, 4 };
        var stopped_at: usize = 999;
        eng.beginBurstDeltaCoalesce(req);
        {
            defer eng.endBurstDeltaCoalesce(req);
            for (burst, 0..) |t, j| {
                if (eng.acceptToken(req, t)) {
                    stopped_at = j;
                    break;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 3), stopped_at);
        try std.testing.expectEqualStrings("stop", req.finish_reason);
        var events = std.ArrayList(StreamEvent).init(alloc);
        defer {
            for (events.items) |*ev| ev.deinit(alloc);
            events.deinit();
        }
        while (req.event_q.popTimeout(0)) |ev| try events.append(ev);
        try std.testing.expectEqual(@as(usize, 3), events.items.len);
        try std.testing.expect(events.items[0] == .tool_call_open);
        try std.testing.expectEqualStrings("AB", events.items[1].delta);
        try std.testing.expect(events.items[2] == .tool_call_close);
    }

    // Case 3: Non-matching partial prefix `"\n"` followed by `"wo"` does NOT lose `"\n"`.
    {
        const stops = try alloc.alloc([]u8, 1);
        stops[0] = try alloc.dupe(u8, "\n```");
        const req = try alloc.create(GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.alloc(i32, 0),
            .n_gen = 32,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = stops,
            .is_chat = false,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(5),
            .event_q = EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();

        const burst = [_]i32{ 0, 1, 8, 3, 4 }; // "He", "llo", "\n", "wo", "rld"
        eng.beginBurstDeltaCoalesce(req);
        {
            defer eng.endBurstDeltaCoalesce(req);
            for (burst) |t| {
                if (eng.acceptToken(req, t)) break;
            }
        }
        try std.testing.expect(!req.done);
        try std.testing.expectEqualStrings("Hello\nworld", req.emitted_text.items);
    }
}

test "Qwen Orbital C2C: slot-0 preservation across finalizeAdmittedPrefill/releaseSingleSeq and cached telemetry" {
    const alloc = std.testing.allocator;
    const Mock = struct {
        set_slots: [8]i32 = [_]i32{-1} ** 8,
        set_n: usize = 0,
        clr_slots: [8]i32 = [_]i32{-1} ** 8,
        clr_n: usize = 0,
        s2s_calls: usize = 0,
        stats_calls: usize = 0,
        event_log: [16]u8 = [_]u8{0} ** 16, // 'P'=publish0, 'C'=clear0, 'M'=single_to_slot
        event_n: usize = 0,

        fn record(self: *@This(), tag: u8) void {
            if (self.event_n < self.event_log.len) {
                self.event_log[self.event_n] = tag;
                self.event_n += 1;
            }
        }
        fn getStats(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
        fn getTelemetry(_: *anyopaque, ex: *[cabi.CH_COUNT]f32, tl: *[cabi.CH_COUNT]f32) callconv(.c) void {
            ex.* = [_]f32{0.0} ** cabi.CH_COUNT;
            tl.* = [_]f32{0.0} ** cabi.CH_COUNT;
        }
        fn reset(_: *anyopaque) callconv(.c) void {}
        fn singleToSlot(h: *anyopaque, _: i32, _: i32) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(h));
            self.s2s_calls += 1;
            self.record('M');
            return 0;
        }
        fn orbSet(h: *anyopaque, sid: i32, _: u64, _: ?[*]const u32, _: i32, _: i32, _: u32, _: u32) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(h));
            if (self.set_n < self.set_slots.len) self.set_slots[self.set_n] = sid;
            self.set_n += 1;
            if (sid == 0) self.record('P');
            return 0;
        }
        fn orbClr(h: *anyopaque, sid: i32) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(h));
            if (self.clr_n < self.clr_slots.len) self.clr_slots[self.clr_n] = sid;
            self.clr_n += 1;
            if (sid == 0) self.record('C');
            return 0;
        }
        fn orbStats(h: *anyopaque, out: *cabi.StrataQwenOrbitalStats) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(h));
            self.stats_calls += 1;
            out.* = .{
                .orbital_blocks_injected_total = 42,
                .orbital_calls_total = 7,
                .orbital_evictions_total = 1,
                .orbital_rejects_total = 0,
                .enabled = 1,
            };
            return 0;
        }
    };

    var m = Mock{};
    var lib: cabi.StrataLib = undefined;
    lib.strata_get_stats = Mock.getStats;
    lib.strata_get_telemetry = Mock.getTelemetry;
    lib.strata_reset = Mock.reset;
    lib.strata_single_to_slot = Mock.singleToSlot;
    lib.strata_qwen_orbital_set_forced_blocks = Mock.orbSet;
    lib.strata_qwen_orbital_clear_slot = Mock.orbClr;
    lib.strata_qwen_orbital_get_stats = Mock.orbStats;
    lib.strata_slot_set_cpu_suffix_hints = null;
    lib.strata_slot_set_cpu_suffix_hints_ex = null;
    lib.strata_get_cached_argmax = null;
    lib.strata_resume_lm_head = null;
    lib.strata_sleep = null;
    lib.strata_wake_up = null;
    lib.strata_is_sleeping = null;
    lib.strata_slot_release = null;
    lib.strata_get_vmm_stats = null;
    lib.strata_get_vmm_warm_cap = null;
    lib.strata_get_fern_dual_bank_stats = null;
    lib.strata_get_vision_info = null;
    lib.strata_get_vision_mode = null;
    lib.strata_get_hyperdrive_stats = null;

    const tok_json =
        \\{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5},"merges":[]},"added_tokens":[]}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 4, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&m),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 },
        .tokenizer = &tok,
        .cfg = .{
            .served_models = &.{"m"},
            .orbital_c2c_armed = true,
            .orbital_tier_commit_hash = 0x8086_1234,
        },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = PrefixCache.init(alloc, &lib, @ptrCast(&m), 0, 16, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
        .orbital_c2c_armed = true,
        .orbital_tier_commit_hash = 0x8086_1234,
    };
    defer {
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }
    try eng.free_slots.append(0);
    try eng.free_slots.append(1);

    // 1. releaseSingleSeq clears slot 0 when no batch slot owns slot 0
    eng.releaseSingleSeq();
    try std.testing.expectEqual(@as(usize, 1), m.clr_n);
    try std.testing.expectEqual(@as(i32, 0), m.clr_slots[0]);

    // 2. finalizeAdmittedPrefill with use_slot_pool=true allocates slot 0, migrates,
    //    does NOT wipe slot 0 in releaseSingleSeq, and publishes forced blocks to slot 0 AFTER!
    const req1 = try alloc.create(GenRequest);
    req1.* = .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = try alloc.dupe(i32, &.{ 1, 2, 3 }),
        .n_gen = 8,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = try alloc.alloc([]u8, 0),
        .is_chat = false,
        .started_in_think = false,
        .in_thinking = false,
        .want_spec = false,
        .needs_sampling = false,
        .prng = std.Random.DefaultPrng.init(1),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
        .orbital_forced_blocks = try alloc.dupe(u32, &.{ 10, 20 }),
    };
    defer req1.release();

    m.event_n = 0;
    const ok1 = eng.finalizeAdmittedPrefill(req1, 5, true, &.{});
    try std.testing.expect(ok1);
    try std.testing.expectEqual(@as(i32, 0), req1.slot_id);
    try std.testing.expect(eng.isBatchSlotOwned(0));
    try std.testing.expectEqualSlices(u8, "MP", m.event_log[0..m.event_n]);

    // While batch slot 0 is owned, releaseSingleSeq MUST NOT wipe orbital slot 0!
    const clr_before = m.clr_n;
    eng.releaseSingleSeq();
    try std.testing.expectEqual(clr_before, m.clr_n);

    // Releasing slot 0 clears ownership and refreshes cached_orbital_stats on sched_thread path!
    eng.releaseSlot(req1);
    try std.testing.expect(!eng.isBatchSlotOwned(0));
    try std.testing.expect(m.stats_calls >= 1);
    const snap = eng.healthSnapshot();
    try std.testing.expectEqual(@as(u64, 42), snap.orbital_stats.orbital_blocks_injected_total);
    try std.testing.expectEqual(@as(u64, 7), snap.orbital_stats.orbital_calls_total);
    try std.testing.expectEqual(@as(u64, 1), snap.orbital_stats.orbital_evictions_total);

    // 3. finalizeAdmittedPrefill with use_slot_pool=false publishes forced blocks to slot 0!
    const req2 = try alloc.create(GenRequest);
    req2.* = .{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = try alloc.dupe(i32, &.{ 1, 2, 3 }),
        .n_gen = 8,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = try alloc.alloc([]u8, 0),
        .is_chat = false,
        .started_in_think = false,
        .in_thinking = false,
        .want_spec = false,
        .needs_sampling = false,
        .prng = std.Random.DefaultPrng.init(2),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
        .orbital_forced_blocks = try alloc.dupe(u32, &.{ 30, 40 }),
    };
    defer req2.release();

    const sets_before_solo = m.set_n;
    const ok2 = eng.finalizeAdmittedPrefill(req2, 5, false, &.{});
    try std.testing.expect(ok2);
    try std.testing.expectEqual(@as(i32, -1), req2.slot_id);
    try std.testing.expectEqual(sets_before_solo + 1, m.set_n);
    try std.testing.expectEqual(@as(i32, 0), m.set_slots[sets_before_solo]);
}

test "PrefixCache exact-hit resume, ephemeral-first eviction, and DELETE evictEntries" {
    const alloc = std.testing.allocator;
    const MockFns = struct {
        var freed_snaps: [16]i32 = [_]i32{0} ** 16;
        var freed_n: usize = 0;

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
        fn freeFn(_: *anyopaque, snap: i32) callconv(.c) void {
            if (freed_n < freed_snaps.len) {
                freed_snaps[freed_n] = snap;
                freed_n += 1;
            }
        }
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
    MockFns.freed_n = 0;

    var dummy_state: u8 = 0;
    const mock_lib = cabi.StrataLib{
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

    var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy_state), 3, 2, 0, 100, 1000);
    defer pc.deinit();

    const p1 = [_]i32{ 10, 20, 30, 40 };
    const p2 = [_]i32{ 10, 20, 30, 40, 50, 60 };
    const p3 = [_]i32{ 70, 80, 90, 100 };
    const p4 = [_]i32{ 110, 120, 130, 140 };

    // Insert non-ephemeral p1 (no last_hidden), ephemeral p2 (with last_hidden + argmax + tag 0xAA), non-ephemeral p3 (tag 0xBB)
    try std.testing.expect(pc.putVisEx(&p1, 1, false, 1, 1, 0, &.{}, .{ .has_last_hidden = false, .ephemeral = false, .tag_hash = 0x11 }));
    try std.testing.expect(pc.putVisEx(&p2, 2, false, 1, 1, 0, &.{}, .{ .has_last_hidden = true, .cached_argmax_tok = 999, .ephemeral = true, .tag_hash = 0xAA }));
    try std.testing.expect(pc.putVisEx(&p3, 3, false, 1, 1, 0, &.{}, .{ .has_last_hidden = true, .cached_argmax_tok = 777, .ephemeral = false, .tag_hash = 0xBB }));

    // 1. Strict prefix rejects exact match on p2
    const strict_hit = pc.findLongestStrictPrefixVis(&p2, 1, 1, 0, &.{});
    try std.testing.expect(strict_hit != null);
    try std.testing.expectEqual(@as(i32, 1), strict_hit.?.snap_id);
    try std.testing.expect(!strict_hit.?.is_exact);

    // 2. Exact match on p1 fails for generation (has_last_hidden=false), succeeds for prefill_only!
    const exact_p1_gen = pc.findLongestPrefixVis(&p1, 1, 1, 0, &.{}, true, false, true, true);
    try std.testing.expect(exact_p1_gen == null);
    const exact_p1_po = pc.findLongestPrefixVis(&p1, 1, 1, 0, &.{}, true, true, false, false);
    try std.testing.expect(exact_p1_po != null);
    try std.testing.expect(exact_p1_po.?.is_exact);
    try std.testing.expectEqual(@as(i32, 1), exact_p1_po.?.snap_id);

    // 3. Exact match on p2 succeeds for Tier A (cached_argmax_tok=999, has_last_hidden=true)
    const exact_p2 = pc.findLongestPrefixVis(&p2, 1, 1, 0, &.{}, true, false, false, true);
    try std.testing.expect(exact_p2 != null);
    try std.testing.expect(exact_p2.?.is_exact);
    try std.testing.expectEqual(@as(i32, 2), exact_p2.?.snap_id);
    try std.testing.expectEqual(@as(i32, 999), exact_p2.?.cached_argmax_tok);

    // 4. Inserting 4th entry into max_entries=3 MUST evict ephemeral snap 2 FIRST (even though snap 3 is older in LRU!)
    try std.testing.expect(pc.putVisEx(&p4, 4, false, 1, 1, 0, &.{}, .{ .has_last_hidden = true, .ephemeral = false, .tag_hash = 0xCC }));
    try std.testing.expectEqual(@as(usize, 3), pc.entries.items.len);
    try std.testing.expectEqual(@as(usize, 1), MockFns.freed_n);
    try std.testing.expectEqual(@as(i32, 2), MockFns.freed_snaps[0]);

    // 5. Evict by tag_hash (0xBB -> snap 3)
    const ev1 = pc.evictEntries(null, 0xBB, false);
    try std.testing.expectEqual(@as(usize, 1), ev1.evicted);
    try std.testing.expect(ev1.freed_bytes > 0);
    try std.testing.expectEqual(@as(usize, 2), pc.entries.items.len);

    // 6. Re-insert child p2 (extends p1), test evict_children=true on p1 evicts BOTH p1 and p2!
    try std.testing.expect(pc.putVisEx(&p2, 5, false, 1, 1, 0, &.{}, .{ .ephemeral = false, .tag_hash = 0xDD }));
    const ev2 = pc.evictEntries(&p1, 0, true);
    try std.testing.expectEqual(@as(usize, 2), ev2.evicted);
    try std.testing.expectEqual(@as(usize, 1), pc.entries.items.len);
    try std.testing.expectEqual(@as(i32, 4), pc.entries.items[0].snap_id);
}

test "require_exact_prefix fails closed with zero prefill layers and zero cache mutations before noteAdmitted" {
    const alloc = std.testing.allocator;
    const Mock = struct {
        prefill_calls: usize = 0,
        restore_calls: usize = 0,
        reset_calls: usize = 0,
        resume_ret: i32 = 55,

        fn resetFn(h: *anyopaque) callconv(.c) void {
            const m: *@This() = @ptrCast(@alignCast(h));
            m.reset_calls += 1;
        }
        fn prefillFn(h: *anyopaque, _: [*]const i32, _: i32, _: i32, logits: ?[*]f32) callconv(.c) i32 {
            const m: *@This() = @ptrCast(@alignCast(h));
            m.prefill_calls += 1;
            if (logits) |lp| {
                for (0..8) |i| lp[i] = 0.0;
                lp[2] = 10.0;
            }
            return 2;
        }
        fn prefixSaveFn(_: *anyopaque, _: i32) callconv(.c) i32 {
            return 99;
        }
        fn prefixRestoreFn(h: *anyopaque, _: i32) callconv(.c) i32 {
            const m: *@This() = @ptrCast(@alignCast(h));
            m.restore_calls += 1;
            return 0;
        }
        fn prefixFreeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn singleToSlotFn(_: *anyopaque, _: i32, _: i32) callconv(.c) i32 {
            return 0;
        }
        fn telemFn(_: *anyopaque, ex: *[cabi.CH_COUNT]f32, tl: *[cabi.CH_COUNT]f32) callconv(.c) void {
            @memset(ex, 0.0);
            @memset(tl, 0.0);
        }
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
        fn resumeLmHeadFn(h: *anyopaque, logits: ?[*]f32) callconv(.c) i32 {
            const m: *@This() = @ptrCast(@alignCast(h));
            if (m.resume_ret < 0) return -1;
            if (logits) |lp| {
                for (0..8) |i| lp[i] = 0.0;
                lp[@intCast(m.resume_ret)] = 10.0;
            }
            return m.resume_ret;
        }
    };

    var m = Mock{};
    var lib: cabi.StrataLib = undefined;
    lib.strata_reset = &Mock.resetFn;
    lib.strata_prefill = &Mock.prefillFn;
    lib.strata_prefix_save = &Mock.prefixSaveFn;
    lib.strata_prefix_restore = &Mock.prefixRestoreFn;
    lib.strata_prefix_free = &Mock.prefixFreeFn;
    lib.strata_single_to_slot = &Mock.singleToSlotFn;
    lib.strata_get_telemetry = &Mock.telemFn;
    lib.strata_get_stats = &Mock.statsFn;
    lib.strata_get_vmm_stats = null;
    lib.strata_get_vmm_warm_cap = null;
    lib.strata_get_fern_dual_bank_stats = null;
    lib.strata_get_hyperdrive_stats = null;
    lib.strata_set_single_loop_passes = null;
    lib.strata_set_single_loop_cd_omega = null;
    lib.strata_set_single_yarn = null;
    lib.strata_prefill_interruptible = null;
    lib.strata_slot_prefill_photon = null;
    lib.strata_slot_prefill_photon_ex = null;
    lib.strata_slot_prefix_state_bytes = null;
    lib.strata_slot_export_prefix_state = null;
    lib.strata_slot_import_prefix_state = null;
    lib.strata_slot_release = null;
    lib.strata_slot_set_cpu_suffix_hints = null;
    lib.strata_slot_set_cpu_suffix_hints_ex = null;
    lib.strata_get_cached_argmax = null;
    lib.strata_resume_lm_head = &Mock.resumeLmHeadFn;
    lib.strata_slot_spec_step_batch_ex = null;

    const tok_json =
        \\{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]},"added_tokens":[]}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 4, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();
    var vg = try tool_gram.VocabGrammarIndex.init(alloc, &tok, 8);
    defer vg.deinit();
    const scratch_bm = try alloc.alloc(u32, vg.bitmap_words);
    defer alloc.free(scratch_bm);

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&m),
        .model_cfg = .{ .n_layers = 40, .vocab = 8, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 },
        .tokenizer = &tok,
        .cfg = .{ .served_models = &.{"m"}, .prefill_chunk = 256, .min_prefix_tokens = 2 },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = PrefixCache.init(alloc, &lib, @ptrCast(&m), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = vg,
        .host_grammar_scratch = scratch_bm,
    };
    defer {
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }
    try eng.free_slots.append(0);
    try eng.free_slots.append(1);

    const parent_hash = http_common.hashPrefixTag("parent-a");
    const p_parent = [_]i32{ 0, 1, 2, 3 };
    const p_no_resume = [_]i32{ 4, 5, 6, 7 };
    try std.testing.expect(eng.prefix_cache.putVisEx(&p_parent, 11, false, 1, 1, 0, &.{}, .{
        .has_last_hidden = true,
        .cached_argmax_tok = 2,
        .tag_hash = parent_hash,
    }));
    try std.testing.expect(eng.prefix_cache.putVisEx(&p_no_resume, 12, false, 1, 1, 0, &.{}, .{
        .has_last_hidden = false,
        .cached_argmax_tok = -1,
    }));

    const mkReq = struct {
        fn build(a: std.mem.Allocator, toks_in: []const i32, opts: http_common.ExactPrefixReqOpts, needs_samp: bool) !*GenRequest {
            const r = try a.create(GenRequest);
            r.* = .{
                .allocator = a,
                .ref_count = std.atomic.Value(u32).init(1),
                .prompt_tokens = try a.dupe(i32, toks_in),
                .n_gen = 4,
                .temperature = if (needs_samp) 0.5 else 0.0,
                .top_p = 1.0,
                .top_k = 0,
                .min_p = 0.0,
                .repetition_penalty = 1.0,
                .stops = try a.alloc([]u8, 0),
                .is_chat = false,
                .started_in_think = false,
                .in_thinking = false,
                .think_guard_enabled = false,
                .want_spec = false,
                .needs_sampling = needs_samp,
                .prng = std.Random.DefaultPrng.init(1),
                .event_q = EventQueue.init(a),
                .cancelled = std.atomic.Value(bool).init(false),
                .gen_ids = std.ArrayList(i32).init(a),
                .seen_tokens = std.AutoHashMap(i32, void).init(a),
                .pending_raw = std.ArrayList(u8).init(a),
                .decoded_text = std.ArrayList(u8).init(a),
                .emitted_text = std.ArrayList(u8).init(a),
                .exact_prefix_opts = opts,
            };
            return r;
        }
    }.build;

    var scratch_logits: [8]f32 = [_]f32{0.0} ** 8;

    // 1. Cold batch prefill bypasses BatchPrefill whenever exact-prefix is enforced
    {
        const r_enf = try mkReq(alloc, &.{ 5, 5, 5, 5 }, .{ .require_exact_prefix = true }, false);
        defer r_enf.release();
        try std.testing.expect(!eng.isEligibleForBatchPrefill(r_enf));

        const r_free = try mkReq(alloc, &.{ 5, 5, 5, 5 }, .{}, false);
        defer r_free.release();
        try std.testing.expect(eng.isEligibleForBatchPrefill(r_free));
    }

    // 2. Complete miss fails closed BEFORE noteAdmitted on BOTH admitRequest and admitChunkedStart
    {
        const hits_before = eng.prefix_cache.hits;
        const misses_before = eng.prefix_cache.misses;
        const r1 = try mkReq(alloc, &.{ 7, 7, 7, 7 }, .{ .require_exact_prefix = true }, false);
        defer r1.release();
        try std.testing.expect(!eng.admitRequest(r1, false, &scratch_logits));
        const ev1 = r1.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev1 == .prefix_miss);
        try std.testing.expectEqual(@as(usize, 0), ev1.prefix_miss.matched_tokens);
        try std.testing.expectEqual(@as(usize, 4), ev1.prefix_miss.required_tokens);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);
        try std.testing.expectEqual(@as(usize, 0), m.restore_calls);
        try std.testing.expectEqual(hits_before, eng.prefix_cache.hits);
        try std.testing.expectEqual(misses_before, eng.prefix_cache.misses);

        const r2 = try mkReq(alloc, &.{ 7, 7, 7, 7 }, .{ .require_exact_prefix = true }, false);
        defer r2.release();
        try std.testing.expectEqual(NeuTRServingEngine.AdmitResult.finished, eng.admitChunkedStart(r2, false, 0, &scratch_logits));
        const ev2 = r2.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev2 == .prefix_miss);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);
        try std.testing.expectEqual(@as(usize, 0), m.restore_calls);
    }

    // 3. Partial hit (4/6 matched) fails closed when bare require_exact_prefix=true
    {
        const r = try mkReq(alloc, &.{ 0, 1, 2, 3, 4, 5 }, .{ .require_exact_prefix = true }, false);
        defer r.release();
        try std.testing.expect(!eng.admitRequest(r, false, &scratch_logits));
        const ev = r.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev == .prefix_miss);
        try std.testing.expectEqual(@as(usize, 4), ev.prefix_miss.matched_tokens);
        try std.testing.expectEqual(@as(usize, 6), ev.prefix_miss.required_tokens);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);
        try std.testing.expectEqual(@as(usize, 0), m.restore_calls);
    }

    // 4. Missing parent_prefix_id fails closed with parent_not_found=true
    {
        const r = try mkReq(alloc, &.{ 0, 1, 2, 3, 4 }, .{
            .require_exact_prefix = true,
            .parent_prefix_hash = http_common.hashPrefixTag("missing-parent"),
        }, false);
        defer r.release();
        try std.testing.expectEqual(NeuTRServingEngine.AdmitResult.finished, eng.admitChunkedStart(r, false, 0, &scratch_logits));
        const ev = r.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev == .prefix_miss);
        try std.testing.expect(ev.prefix_miss.parent_not_found);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);
        try std.testing.expectEqual(@as(usize, 0), m.restore_calls);
    }

    // 5. Exact-resume unavailable: both missing has_last_hidden AND runtime resume failure (-1) fail closed with 0 prefill layers
    {
        const r_no_lh = try mkReq(alloc, &p_no_resume, .{ .require_exact_prefix = true }, false);
        defer r_no_lh.release();
        try std.testing.expect(!eng.admitRequest(r_no_lh, false, &scratch_logits));
        const ev = r_no_lh.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev == .prefix_miss);
        try std.testing.expect(ev.prefix_miss.exact_resume_unavailable);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);

        m.resume_ret = -1;
        defer m.resume_ret = 2;
        const r_rt = try mkReq(alloc, &p_parent, .{ .require_exact_prefix = true }, true);
        defer r_rt.release();
        try std.testing.expectEqual(NeuTRServingEngine.AdmitResult.finished, eng.admitChunkedStart(r_rt, false, 0, &scratch_logits));
        const ev_rt = r_rt.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev_rt == .prefix_miss);
        try std.testing.expect(ev_rt.prefix_miss.exact_resume_unavailable);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);
    }

    // 6. Exact hit succeeds with 0 prefill layers and emits .admitted
    {
        m.prefill_calls = 0;
        const r = try mkReq(alloc, &p_parent, .{ .require_exact_prefix = true }, false);
        defer r.release();
        try std.testing.expect(eng.admitRequest(r, false, &scratch_logits));
        const ev = r.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev == .admitted);
        try std.testing.expectEqual(@as(usize, 0), m.prefill_calls);
        try std.testing.expectEqual(@as(usize, 4), r.prefix_cached_tokens);
        try std.testing.expect(r.exact_prefix_hit);
    }

    // 7. Matching parent_prefix_id succeeds and prefills suffix
    {
        m.prefill_calls = 0;
        const r = try mkReq(alloc, &.{ 0, 1, 2, 3, 4, 5 }, .{
            .require_exact_prefix = true,
            .parent_prefix_hash = parent_hash,
        }, false);
        defer r.release();
        try std.testing.expect(eng.admitRequest(r, false, &scratch_logits));
        const ev = r.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev == .admitted);
        try std.testing.expectEqual(@as(usize, 4), r.prefix_cached_tokens);
        try std.testing.expectEqual(@as(usize, 1), m.prefill_calls);
    }

    // 8. require_exact_prefix_tokens=4 succeeds on 6-token prompt sharing 4-token prefix, and K > prompt_len fails in submitTokens
    {
        m.prefill_calls = 0;
        const r = try mkReq(alloc, &.{ 0, 1, 2, 3, 6, 7 }, .{
            .require_exact_prefix = true,
            .require_exact_prefix_tokens = 4,
        }, false);
        defer r.release();
        try std.testing.expect(eng.admitRequest(r, false, &scratch_logits));
        const ev = r.event_q.popTimeout(0) orelse return error.TestUnexpectedResult;
        try std.testing.expect(ev == .admitted);
        try std.testing.expectEqual(@as(usize, 4), r.prefix_cached_tokens);
        try std.testing.expectEqual(@as(usize, 1), m.prefill_calls);

        try std.testing.expectError(error.ExactPrefixTokensExceedPrompt, eng.submitTokens(&.{ 0, 1, 2, 3 }, .{
            .exact_prefix_opts = .{
                .require_exact_prefix = true,
                .require_exact_prefix_tokens = 5,
            },
        }));
    }
}

test "maybeEnqueueDiskPrefixSave shrinks variable-length NTLK compressed payload cleanly" {
    const alloc = std.testing.allocator;
    const MockExport = struct {
        need_bytes: i64 = 16384,
        written_bytes: i64 = 3127,

        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
        fn stateBytesFn(h: *anyopaque, _: i32, _: i32) callconv(.c) i64 {
            const m: *@This() = @ptrCast(@alignCast(h));
            return m.need_bytes;
        }
        fn exportFn(h: *anyopaque, _: i32, _: i32, out_ptr: [*]u8, cap_bytes: i64) callconv(.c) i64 {
            const m: *@This() = @ptrCast(@alignCast(h));
            if (m.written_bytes <= 0 or m.written_bytes > cap_bytes) return m.written_bytes;
            const n: usize = @intCast(m.written_bytes);
            out_ptr[0] = 'N';
            out_ptr[1] = 'T';
            out_ptr[2] = 'L';
            out_ptr[3] = 'K';
            for (4..n) |i| out_ptr[i] = @intCast((i * 31) & 0xFF);
            return m.written_bytes;
        }
    };

    var m = MockExport{};
    var lib: cabi.StrataLib = undefined;
    lib.strata_prefix_free = &MockExport.freeFn;
    lib.strata_slot_prefix_state_bytes = &MockExport.stateBytesFn;
    lib.strata_slot_export_prefix_state = &MockExport.exportFn;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const model_cfg = cabi.Qwen38Config{ .n_layers = 40, .vocab = 16, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 };
    const id = nvme_pck.ModelIdentity.fromConfig(model_cfg, .fp16, false, false, 0, "codec-test");
    const dpc = try nvme_pck.NvmePrefixCache.init(alloc, .{
        .dir_path = dir_path,
        .max_disk_gb = 1.0,
        .min_tokens = 4,
        .spawn_writer_thread = true,
    }, id);
    defer dpc.deinit();

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&m),
        .model_cfg = model_cfg,
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"m"} },
        .created_ts = 0,
        .max_slots = 2,
        .prefix_cache = PrefixCache.init(alloc, &lib, @ptrCast(&m), 4, 2, 0, 100, 100),
        .disk_prefix_cache = dpc,
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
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

    const p_toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var req = GenRequest{
        .allocator = alloc,
        .ref_count = std.atomic.Value(u32).init(1),
        .prompt_tokens = try alloc.dupe(i32, &p_toks),
        .n_gen = 4,
        .temperature = 0.0,
        .top_p = 1.0,
        .top_k = 0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .stops = try alloc.alloc([]u8, 0),
        .is_chat = false,
        .started_in_think = false,
        .in_thinking = false,
        .want_spec = false,
        .needs_sampling = false,
        .prng = std.Random.DefaultPrng.init(1),
        .event_q = EventQueue.init(alloc),
        .cancelled = std.atomic.Value(bool).init(false),
        .gen_ids = std.ArrayList(i32).init(alloc),
        .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
        .pending_raw = std.ArrayList(u8).init(alloc),
        .decoded_text = std.ArrayList(u8).init(alloc),
        .emitted_text = std.ArrayList(u8).init(alloc),
    };
    defer {
        alloc.free(req.prompt_tokens);
        alloc.free(req.stops);
        req.event_q.deinit();
        req.gen_ids.deinit();
        req.seen_tokens.deinit();
        req.pending_raw.deinit();
        req.decoded_text.deinit();
        req.emitted_text.deinit();
    }

    // 1. Variable-length NTLK payload (3127 < 16384) shrinks cleanly & persists exact compressed length
    eng.maybeEnqueueDiskPrefixSave(&req, 0, 8);
    dpc.flushPending();
    const st = dpc.stats();
    try std.testing.expectEqual(@as(u64, 1), st.saves);
    try std.testing.expect(st.bytes_saved < 16384);

    var hit = dpc.findAndLoadLongestPrefixVis(&p_toks, 1, 1, 0, &.{}, true, 0) orelse return error.TestUnexpectedResult;
    defer hit.deinit(alloc);
    try std.testing.expect(hit.isCompressedNtlk());
    try std.testing.expectEqual(@as(usize, 3127), hit.payload.len);
    try std.testing.expectEqualStrings("NTLK", hit.payload[0..4]);

    // 2. Invalid written <= 0 or written > need_b is rejected cleanly without leak
    m.written_bytes = 0;
    eng.maybeEnqueueDiskPrefixSave(&req, 0, 6);
    m.written_bytes = 20000;
    eng.maybeEnqueueDiskPrefixSave(&req, 0, 6);
    dpc.flushPending();
    try std.testing.expectEqual(@as(u64, 1), dpc.stats().saves);
}

test "async grammar routing, MASK_BIT_ASYNC_GRAMMAR flags, W>1 DevLoop eligibility, and mailbox worker lifecycle" {
    const alloc = std.testing.allocator;
    const MockMb = struct {
        arena: []align(64) u8,
        set_calls: usize = 0,
        last_slot: i32 = -1,
        last_gen: u64 = 0,
        last_enable: i32 = -1,
        clear_calls: usize = 0,

        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
        fn getMbPtr(h: ?*anyopaque, out_bytes: *u64) callconv(.c) ?*anyopaque {
            const m: *@This() = @ptrCast(@alignCast(h.?));
            out_bytes.* = @intCast(m.arena.len);
            return @ptrCast(m.arena.ptr);
        }
        fn setAsyncGram(h: ?*anyopaque, slot_id: i32, gen: u64, enable: i32) callconv(.c) i32 {
            const m: *@This() = @ptrCast(@alignCast(h.?));
            m.set_calls += 1;
            m.last_slot = slot_id;
            m.last_gen = gen;
            m.last_enable = enable;
            return 0;
        }
        fn clearCarry(h: ?*anyopaque, _: i32) callconv(.c) i32 {
            const m: *@This() = @ptrCast(@alignCast(h.?));
            m.clear_calls += 1;
            return 0;
        }
        fn getMbStats(h: ?*anyopaque, out: *cabi.StrataAsyncGrammarStats) callconv(.c) i32 {
            const m: *@This() = @ptrCast(@alignCast(h.?));
            const hdr: *const grammar_worker.NeutrGmHeader = @ptrCast(@alignCast(m.arena.ptr));
            out.* = .{
                .initialized = 1,
                .active_slots = 1,
                .last_fail_closed = @intCast(hdr.gpu_last_fail_closed),
                .max_compact_rows = hdr.max_compact_rows,
                .req_epoch = hdr.req_epoch,
                .resp_epoch = hdr.resp_epoch,
                .gpu_wait_hits = hdr.gpu_wait_hits,
                .gpu_wait_stalls = hdr.gpu_wait_stalls,
                .gpu_timeouts = hdr.gpu_timeouts,
                .gpu_wait_ns_total = hdr.gpu_wait_ns_total,
            };
            return 0;
        }
    };

    const layout = grammar_worker.computeMailboxLayout(16, 16, 8) orelse return error.TestUnexpectedResult;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    grammar_worker.initMailboxArena(arena, layout, 200_000_000);

    var m = MockMb{ .arena = arena };
    var lib: cabi.StrataLib = undefined;
    lib.strata_prefix_free = &MockMb.freeFn;
    lib.strata_slot_spec_step_batch_ex = null;
    lib.strata_get_grammar_mailbox_ptr = &MockMb.getMbPtr;
    lib.strata_slot_set_async_grammar = &MockMb.setAsyncGram;
    lib.strata_slot_clear_async_grammar_carryover = &MockMb.clearCarry;
    lib.strata_get_grammar_mailbox_stats = &MockMb.getMbStats;
    lib.strata_slot_release = null;
    lib.strata_slot_set_cpu_suffix_hints = null;
    lib.strata_slot_set_cpu_suffix_hints_ex = null;
    lib.strata_get_stats = &MockMb.statsFn;
    lib.strata_get_vmm_stats = null;
    lib.strata_get_fern_dual_bank_stats = null;
    lib.strata_get_vision_info = null;
    lib.strata_get_vision_mode = null;
    lib.strata_get_hyperdrive_stats = null;

    const tok_json =
        \\{"model":{"vocab":{"{":0,"}":1,"\"":2,"a":3,":":4,"1":5," ":6,"<|im_end|>":7},"merges":[]},"added_tokens":[{"id":7,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();
    var vg = try tool_gram.VocabGrammarIndex.init(alloc, &tok, 16);
    defer vg.deinit();
    const scratch_bm = try alloc.alloc(u32, vg.bitmap_words);
    defer alloc.free(scratch_bm);

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 4, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&m),
        .model_cfg = .{ .n_layers = 40, .vocab = 16, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 },
        .tokenizer = &tok,
        .cfg = .{ .served_models = &.{"m"}, .async_grammar = .auto },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = PrefixCache.init(alloc, &lib, @ptrCast(&m), 4, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = vg,
        .host_grammar_scratch = scratch_bm,
        .async_grammar_cabi_enabled = true,
        .async_grammar_stats_poll_enabled = true,
    };
    defer {
        if (eng.async_grammar_worker) |w| {
            w.stop();
            w.deinit();
            alloc.destroy(w);
            eng.async_grammar_worker = null;
        }
        for (eng.waiting.items) |wr| wr.release();
        if (eng.grammar_cache) |*gc| {
            gc.deinit();
            eng.grammar_cache = null;
        }
        if (eng.token_vocab_view) |*tv| {
            tv.deinit(alloc);
            eng.token_vocab_view = null;
        }
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    // 1. Flag and W>1 DevLoop eligibility invariants
    const f_think = computeAsyncGrammarFlags(true, true, false);
    try std.testing.expectEqual(@as(i32, 16), f_think.extra_flags);
    try std.testing.expectEqual(@as(i32, -1), f_think.row_base);
    const f_armed = computeAsyncGrammarFlags(false, true, true);
    try std.testing.expectEqual(MASK_BIT_ASYNC_GRAMMAR, f_armed.extra_flags);
    try std.testing.expectEqual(@as(i32, -1), f_armed.row_base);
    try std.testing.expect(f_armed.allow_full_k);
    try std.testing.expect(isDevloopEligibleForGrammar(false, true));
    try std.testing.expect(!isDevloopEligibleForGrammar(true, false));

    // 2. async_grammar=.off rejects constrained response_format cleanly
    eng.cfg.async_grammar = .off;
    try std.testing.expectError(error.AsyncGrammarDisabled, eng.submitTokens(&.{ 0, 1 }, .{
        .grammar_spec = .json_object,
    }));

    // 3. async_grammar=.auto routes response_format to async mailbox & arms slot 0
    eng.cfg.async_grammar = .auto;
    const req_json = try eng.submitTokens(&.{ 0, 1 }, .{
        .grammar_spec = .json_object,
    });
    defer req_json.release();
    try std.testing.expect(req_json.async_grammar_wanted);
    try std.testing.expect(req_json.pending_async_eval != null);
    try std.testing.expect(req_json.tool_grammar == null);
    try std.testing.expect(NeuTRServingEngine.reqRequiresUnifiedSlotSpec(req_json));

    req_json.slot_id = 0;
    eng.armAsyncGrammarForSlot(req_json);
    try std.testing.expect(req_json.async_grammar_armed);
    try std.testing.expect(req_json.pending_async_eval == null);
    try std.testing.expectEqual(@as(i32, 0), m.last_slot);
    try std.testing.expectEqual(@as(i32, 1), m.last_enable);
    try std.testing.expect(m.last_gen > 0);
    try std.testing.expect(eng.async_grammar_worker != null);

    // Trigger a live epoch on the mailbox arena and verify worker responds with resp_epoch == 1
    const hdr: *grammar_worker.NeutrGmHeader = @ptrCast(@alignCast(arena.ptr));
    const lanes: [*]grammar_worker.NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + hdr.lanes_offset));
    lanes[0] = std.mem.zeroes(grammar_worker.NeutrGmLaneReq);
    lanes[0].slot_id = 0;
    lanes[0].lane_flags = grammar_worker.NEUTR_GM_LANE_CONSTRAINED;
    lanes[0].generation = req_json.async_grammar_gen;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 1;
    lanes[0].verify_toks[0] = 0;
    hdr.lane_count = 1;
    hdr.packed_rows = 1;
    @atomicStore(u64, &hdr.req_epoch, 1, .release);

    var spins: usize = 0;
    while (@atomicLoad(u64, &hdr.resp_epoch, .acquire) < 1 and spins < 10_000) : (spins += 1) {
        std.time.sleep(100 * std.time.ns_per_us);
    }
    try std.testing.expectEqual(@as(u64, 1), @atomicLoad(u64, &hdr.resp_epoch, .acquire));
    try std.testing.expectEqual(grammar_worker.NEUTR_GM_STATUS_OK, hdr.resp_status);

    // Poll telemetry and disarm cleanly
    eng.pollCodecAndGrammarTelemetry();
    const h = eng.healthSnapshot();
    try std.testing.expect(h.async_grammar != null);
    try std.testing.expectEqual(@as(i32, 1), h.async_grammar.?.initialized);

    eng.disarmAsyncGrammarForSlot(req_json);
    try std.testing.expect(!req_json.async_grammar_armed);
    try std.testing.expectEqual(@as(i32, 0), m.last_enable);

    // 4. async_grammar=.on routes XML tool grammar through ToolGrammarAsyncAdapter
    eng.cfg.async_grammar = .on;
    var parsed_tools = try std.json.parseFromSlice(
        std.json.Value,
        alloc,
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]",
        .{},
    );
    defer parsed_tools.deinit();
    const req_tool = try eng.submitTokens(&.{ 0, 1 }, .{
        .tools_json = parsed_tools.value.array.items,
        .tool_choice = .required,
    });
    defer req_tool.release();
    try std.testing.expect(req_tool.async_grammar_wanted);
    try std.testing.expect(req_tool.async_grammar_is_tool);
    try std.testing.expect(req_tool.pending_async_eval != null);
    try std.testing.expect(req_tool.tool_grammar == null);
    try std.testing.expect(ToolGrammarAsyncAdapter.VTABLE.state_key_fn != null);
    const tool_ev = &req_tool.pending_async_eval.?;
    const tk1 = tool_ev.custom.vtable.state_key_fn.?(tool_ev.custom.ctx);
    try std.testing.expect(tk1 != 0);
    const cloned_tool = try tool_ev.custom.vtable.clone_fn(tool_ev.custom.ctx, alloc);
    defer tool_ev.custom.vtable.deinit_fn(cloned_tool, alloc);
    try std.testing.expectEqual(tk1, tool_ev.custom.vtable.state_key_fn.?(cloned_tool));

    // Repeated grammar_spec request hits CompiledGrammarCache on NeuTRServingEngine
    const req_json2 = try eng.submitTokens(&.{ 0, 1 }, .{
        .grammar_spec = .json_object,
    });
    defer req_json2.release();
    try std.testing.expect(eng.grammar_cache != null);
    try std.testing.expect(eng.grammar_cache.?.stats().hits >= 1);

    // 5. Conflicting response_format + required tool_choice rejected cleanly
    try std.testing.expectError(error.ConflictingGrammarConstraints, eng.submitTokens(&.{ 0, 1 }, .{
        .tools_json = parsed_tools.value.array.items,
        .tool_choice = .required,
        .grammar_spec = .json_object,
    }));
}

test "planBatchDispatch never routes async_grammar_armed slots to strata_slot_step_batch" {
    // 1. Greedy Pure AR (draft_k == 0) with async_grammar_armed -> batched_gpu_ar (never host AR)
    {
        const slots = [_]BatchSlotDispatchFlags{
            .{ .want_spec = false, .async_grammar_armed = true },
        };
        const p = planBatchDispatch(&slots, true, true, 0, false);
        try std.testing.expectEqual(BatchDispatchMode.batched_gpu_ar, p.mode);
        try std.testing.expectEqual(@as(usize, 1), p.gpu_len);
        try std.testing.expectEqual(@as(usize, 0), p.host_len);
    }

    // 2. Mixed batch: async_grammar_armed + repetition_penalty != 1.0 -> splits cleanly
    {
        const slots = [_]BatchSlotDispatchFlags{
            .{ .want_spec = true, .async_grammar_armed = true },
            .{ .want_spec = false, .needs_sampling = true, .needs_host_guard_logits = true, .repetition_penalty_non_unit = true },
        };
        const p = planBatchDispatch(&slots, true, true, 4, true);
        try std.testing.expectEqual(BatchDispatchMode.split_async_and_host, p.mode);
        try std.testing.expectEqual(@as(usize, 1), p.gpu_len);
        try std.testing.expectEqual(@as(usize, 0), p.gpu_indices[0]);
        try std.testing.expectEqual(@as(usize, 1), p.host_len);
        try std.testing.expectEqual(@as(usize, 1), p.host_indices[0]);
    }

    // 3. Mixed batch: async_grammar_armed + host-only grammar + unconstrained -> async stays on GPU
    {
        const slots = [_]BatchSlotDispatchFlags{
            .{ .want_spec = true, .host_grammar_active = true, .needs_host_guard_logits = true },
            .{ .want_spec = true, .async_grammar_armed = true },
            .{ .want_spec = true, .legacy_grammar_active = true },
        };
        const p = planBatchDispatch(&slots, true, true, 4, true);
        try std.testing.expectEqual(BatchDispatchMode.split_async_and_host, p.mode);
        try std.testing.expectEqual(@as(usize, 1), p.gpu_len);
        try std.testing.expectEqual(@as(usize, 1), p.gpu_indices[0]);
        try std.testing.expectEqual(@as(usize, 2), p.host_len);
        for (p.host_indices[0..p.host_len]) |hi| {
            try std.testing.expect(!slots[hi].async_grammar_armed);
        }
    }

    // 4. async_grammar_armed with strata_slot_spec_step_batch_ex unavailable -> fail closed
    {
        const slots = [_]BatchSlotDispatchFlags{
            .{ .want_spec = true, .async_grammar_armed = true },
        };
        const p = planBatchDispatch(&slots, false, true, 4, true);
        try std.testing.expectEqual(BatchDispatchMode.fail_closed_async_unavailable, p.mode);
        try std.testing.expectEqual(@as(usize, 0), p.host_len);
    }

    // 5. Unconstrained greedy AR without async grammar keeps fast batched_host_ar path
    {
        const slots = [_]BatchSlotDispatchFlags{
            .{ .want_spec = false },
        };
        const p = planBatchDispatch(&slots, true, true, 0, false);
        try std.testing.expectEqual(BatchDispatchMode.batched_host_ar, p.mode);
        try std.testing.expectEqual(@as(usize, 1), p.host_len);
    }
}

test "applyAnyEvalHostLogitsMask fails closed on evaluator error and zero-allowed deadlock" {
    const alloc = std.testing.allocator;
    const pieces = [_][]const u8{ "a", "b", "<eos>" };
    const specials = [_]bool{ false, false, true };
    const eos_ids = [_]u32{2};
    var vocab = try grammar_rx.TokenVocabView.initFromSlices(alloc, 3, &pieces, &specials, &eos_ids);
    defer vocab.deinit(alloc);

    const ErrCustom = struct {
        mode: enum { err_limit, zero_allowed, allow_zero },

        fn cloneFn(raw: *anyopaque, a: std.mem.Allocator) anyerror!*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cp = try a.create(@This());
            cp.* = self.*;
            return @ptrCast(cp);
        }
        fn advFn(_: *anyopaque, _: *const grammar_rx.TokenVocabView, _: i32) anyerror!grammar_worker.StepOutcome {
            return .advanced;
        }
        fn fillFn(raw: *anyopaque, _: *const grammar_rx.TokenVocabView, out_words: []u32) anyerror!usize {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return switch (self.mode) {
                .err_limit => error.RegexStateLimitExceeded,
                .zero_allowed => 0,
                .allow_zero => blk: {
                    out_words[0] = 1;
                    break :blk 1;
                },
            };
        }
        fn allOnesFn(_: *const anyopaque, _: *const grammar_rx.TokenVocabView) bool {
            return false;
        }
        fn deinitFn(_: *anyopaque, _: std.mem.Allocator) void {}

        const VT = grammar_worker.CustomVTable{
            .clone_fn = cloneFn,
            .advance_token_fn = advFn,
            .fill_mask_fn = fillFn,
            .is_all_ones_fn = allOnesFn,
            .deinit_fn = deinitFn,
        };
    };

    var scratch = [_]u32{0} ** 4;

    // 1. Evaluator error -> returns false (fail closed)
    var err_ctx = ErrCustom{ .mode = .err_limit };
    var ev_err = grammar_worker.AnyGrammarEvaluator{
        .custom = .{ .ctx = @ptrCast(&err_ctx), .vtable = &ErrCustom.VT },
    };
    var logits_err = [_]f32{ 1.0, 2.0, 3.0 };
    try std.testing.expect(!applyAnyEvalHostLogitsMask(&ev_err, &vocab, &logits_err, &scratch));

    // 2. Zero allowed tokens (deadlock) -> returns false (fail closed)
    var zero_ctx = ErrCustom{ .mode = .zero_allowed };
    var ev_zero = grammar_worker.AnyGrammarEvaluator{
        .custom = .{ .ctx = @ptrCast(&zero_ctx), .vtable = &ErrCustom.VT },
    };
    var logits_zero = [_]f32{ 1.0, 2.0, 3.0 };
    try std.testing.expect(!applyAnyEvalHostLogitsMask(&ev_zero, &vocab, &logits_zero, &scratch));

    // 3. Undersized scratch -> returns false (fail closed)
    var ok_ctx = ErrCustom{ .mode = .allow_zero };
    var ev_ok = grammar_worker.AnyGrammarEvaluator{
        .custom = .{ .ctx = @ptrCast(&ok_ctx), .vtable = &ErrCustom.VT },
    };
    var logits_ok = [_]f32{ 1.0, 2.0, 3.0 };
    try std.testing.expect(!applyAnyEvalHostLogitsMask(&ev_ok, &vocab, &logits_ok, scratch[0..0]));

    // 4. Valid mask -> returns true and masks disallowed tokens
    try std.testing.expect(applyAnyEvalHostLogitsMask(&ev_ok, &vocab, &logits_ok, &scratch));
    try std.testing.expectEqual(@as(f32, 1.0), logits_ok[0]);
    try std.testing.expect(logits_ok[1] <= -1.0e29);
    try std.testing.expect(logits_ok[2] <= -1.0e29);

    // 5. selectTokenFromLogits fails closed on evaluator error/deadlock and forces EOS when finished
    const tok_json =
        \\{"model":{"vocab":{"a":0,"b":1,"<|im_end|>":2},"merges":[]},"added_tokens":[{"id":2,"content":"<|im_end|>","special":true}]}
    ;
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
    defer tok.deinit();
    var vg = try tool_gram.VocabGrammarIndex.init(alloc, &tok, 3);
    defer vg.deinit();
    const scratch_bm = try alloc.alloc(u32, vg.bitmap_words);
    defer alloc.free(scratch_bm);
    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 1, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();
    var dummy_lib: cabi.StrataLib = undefined;
    var dummy_eng_h: u8 = 0;

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &dummy_lib,
        .eng_handle = @ptrCast(&dummy_eng_h),
        .model_cfg = .{ .n_layers = 1, .vocab = 3, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 64 },
        .tokenizer = &tok,
        .cfg = .{ .served_models = &.{"m"}, .async_grammar = .auto },
        .created_ts = 0,
        .max_slots = 1,
        .prefix_cache = PrefixCache.init(alloc, &dummy_lib, @ptrCast(&dummy_eng_h), 1, 1, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = vg,
        .host_grammar_scratch = scratch_bm,
    };
    defer {
        for (eng.waiting.items) |wr| wr.release();
        if (eng.grammar_cache) |*gc| {
            gc.deinit();
            eng.grammar_cache = null;
        }
        if (eng.token_vocab_view) |*tv| {
            tv.deinit(alloc);
            eng.token_vocab_view = null;
        }
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    var pat_a = [_]u8{'a'};
    const req = try eng.submitTokens(&.{0}, .{ .grammar_spec = .{ .regex = &pat_a } });
    defer req.release();
    // Replace evaluator with error-returning custom evaluator -> selectTokenFromLogits must fail closed
    if (req.pending_async_eval) |*old_ev| old_ev.deinit(alloc);
    req.pending_async_eval = null;
    req.async_grammar_host_eval = .{
        .custom = .{ .ctx = @ptrCast(&err_ctx), .vtable = &ErrCustom.VT },
    };
    var l_fail = [_]f32{ 1.0, 5.0, 0.2 };
    try std.testing.expectError(error.GrammarMaskFailedClosed, eng.selectTokenFromLogits(req, &l_fail));

    // When evaluator is cleanly finished and EOS is allowed -> selectTokenFromLogits forces EOS
    req.async_grammar_host_eval = try grammar_worker.AnyGrammarEvaluator.fromParsedSpec(alloc, .{ .regex = &pat_a });
    const v_view = eng.ensureTokenVocabView();
    try std.testing.expectEqual(grammar_worker.StepOutcome.advanced, try req.async_grammar_host_eval.?.advanceCommitted(v_view, 0));
    try std.testing.expectEqual(grammar_worker.StepOutcome.finished, try req.async_grammar_host_eval.?.advanceCommitted(v_view, 2));
    var l_fin = [_]f32{ 5.0, 4.0, -2.0 };
    try std.testing.expectEqual(@as(i32, 2), try eng.selectTokenFromLogits(req, &l_fin));
}

test "Qwen4 LINE_STRIP prompt cue detection and PrefixCache O(1) fast-reject" {
    const alloc = std.testing.allocator;

    // Build byte-level single-char ASCII tokenizer for promptHasNumberedLineCue tests
    var tj = std.ArrayList(u8).init(alloc);
    defer tj.deinit();
    const tw = tj.writer();
    try tw.writeAll("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    var first = true;
    for (0..128) |ch| {
        const b: u8 = @intCast(ch);
        if (!first) try tw.writeByte(',');
        first = false;
        if (b == ' ') {
            try tw.print("\"\xC4\xA0\":{d}", .{ch});
        } else if (b == '\n') {
            try tw.print("\"\xC4\x8A\":{d}", .{ch});
        } else if (b == '\t') {
            try tw.print("\"\xC4\x89\":{d}", .{ch});
        } else if (b == '\r') {
            try tw.print("\"\xC4\x8D\":{d}", .{ch});
        } else if (b >= 0x21 and b <= 0x7E) {
            try std.json.stringify(&[_]u8{b}, .{}, tw);
            try tw.print(":{d}", .{ch});
        } else {
            try tw.print("\"__c{d}__\":{d}", .{ ch, ch });
        }
    }
    try tw.writeAll("},\"merges\":[]},\"added_tokens\":[]}");
    var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tj.items);
    defer tok.deinit();

    const encodeAscii = struct {
        fn run(a: std.mem.Allocator, s: []const u8) ![]i32 {
            const out = try a.alloc(i32, s.len);
            for (s, 0..) |b, i| out[i] = @intCast(b);
            return out;
        }
    }.run;

    // 1. Colon-delimited Read tool output triggers LINE_STRIP
    const colon_src =
        "101: fn alpha() {\n" ++
        "102:     return 1;\n" ++
        "103: }\n" ++
        "104: fn beta() {\n" ++
        "105:     return 2;\n";
    const colon_ids = try encodeAscii(alloc, colon_src);
    defer alloc.free(colon_ids);
    try std.testing.expect(NeuTRServingEngine.promptHasNumberedLineCue(&tok, colon_ids));

    // 2. Tab-delimited cat -n / Read tool output triggers LINE_STRIP
    const tab_src =
        "  1\tconst a = 1;\n" ++
        "  2\tconst b = 2;\n" ++
        "  3\tconst c = 3;\n" ++
        "  4\tconst d = 4;\n" ++
        "  5\tconst e = 5;\n";
    const tab_ids = try encodeAscii(alloc, tab_src);
    defer alloc.free(tab_ids);
    try std.testing.expect(NeuTRServingEngine.promptHasNumberedLineCue(&tok, tab_ids));

    // 3. Plain prose and numeric port mappings do NOT trigger LINE_STRIP
    const prose_ids = try encodeAscii(alloc, "Plain prose paragraph without numbered lines.\nSecond line of prose.\n");
    defer alloc.free(prose_ids);
    try std.testing.expect(!NeuTRServingEngine.promptHasNumberedLineCue(&tok, prose_ids));

    const ports_ids = try encodeAscii(alloc, "1: 8080\n2: 8081\n3: 8082\n4: 8083\n5: 8084\n");
    defer alloc.free(ports_ids);
    try std.testing.expect(!NeuTRServingEngine.promptHasNumberedLineCue(&tok, ports_ids));

    // 4. PrefixCache fast-reject (last_tok / mid_tok) preserves exact hit/miss semantics
    const MockFree = struct {
        fn freeSnap(_: *anyopaque, _: i32) callconv(.c) void {}
    };
    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = MockFree.freeSnap;
    var dummy_h: u8 = 0;
    var pc = PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy_h), 8, 2, 0, 16, 16);
    defer pc.deinit();

    const pfx = [_]i32{ 10, 20, 30, 40, 50, 60 };
    try std.testing.expect(pc.putVisEx(&pfx, 1, false, 1, 1, 0, &.{}, .{ .has_last_hidden = true }));

    // Extended query hits
    const q_hit = [_]i32{ 10, 20, 30, 40, 50, 60, 70 };
    const h1 = pc.peekLongestPrefixVis(&q_hit, 1, 1, 0, &.{}, false, false, false, false);
    try std.testing.expect(h1 != null);
    try std.testing.expectEqual(@as(usize, 6), h1.?.prefix_len);

    // Mismatch at last_tok of prefix (index 5) misses
    const q_bad_last = [_]i32{ 10, 20, 30, 40, 50, 99, 70 };
    try std.testing.expect(pc.peekLongestPrefixVis(&q_bad_last, 1, 1, 0, &.{}, false, false, false, false) == null);

    // Mismatch at mid_tok of prefix (index 3) misses
    const q_bad_mid = [_]i32{ 10, 20, 30, 99, 50, 60, 70 };
    try std.testing.expect(pc.peekLongestPrefixVis(&q_bad_mid, 1, 1, 0, &.{}, false, false, false, false) == null);

    // Full lookup mutates LRU and hits on valid query
    const h2 = pc.findLongestPrefixVis(&q_hit, 1, 1, 0, &.{}, false, false, false, false);
    try std.testing.expect(h2 != null);
    try std.testing.expectEqual(@as(i32, 1), h2.?.snap_id);
}

test "healthSnapshot reads cached hyperdrive stats without invoking C ABI on HTTP threads" {
    const alloc = std.testing.allocator;
    const Mock = struct {
        calls: usize = 0,
        fn freeSnap(_: *anyopaque, _: i32) callconv(.c) void {}
        fn hdStats(h: *anyopaque, out: *hyperdrive.HyperdriveCStats) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(h));
            self.calls += 1;
            out.* = .{
                .lenient_accepts = 123,
                .exact_accepts = 456,
                .mean_lenient_nll = 0.042,
                .avg_k_eff = 5.5,
                .skipped_moe_layers = 4,
                .shortlist_vocab = 65536,
                .shortlist_fallbacks = 7,
                .lenient_eps = 0.85,
            };
            return 0;
        }
    };
    var m = Mock{};
    var lib: cabi.StrataLib = undefined;
    lib.strata_prefix_free = Mock.freeSnap;
    lib.strata_get_vision_info = null;
    lib.strata_get_vision_mode = null;
    lib.strata_get_hyperdrive_stats = Mock.hdStats;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();

    var eng = NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&m),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"m"}, .hyperdrive_cfg = hyperdrive.forTier(.superluminal) },
        .created_ts = 0,
        .max_slots = 2,
        .prefix_cache = PrefixCache.init(alloc, &lib, @ptrCast(&m), 0, 16, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
        .hd_stats_poll_enabled = true,
    };
    defer {
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    // 1. healthSnapshot() before any GPU-thread refresh MUST NOT invoke strata_get_hyperdrive_stats
    const snap0 = eng.healthSnapshot();
    try std.testing.expectEqual(@as(usize, 0), m.calls);
    try std.testing.expectEqual(hyperdrive.Tier.superluminal, snap0.hyperdrive.tier);
    try std.testing.expectEqual(@as(u64, 0), snap0.hyperdrive.lenient_accepts);

    // 2. Refresh on GPU scheduler thread updates cached snapshot; subsequent healthSnapshot()
    //    serves refreshed values without touching the C ABI again.
    eng.refreshHyperdriveTelemetryOnGpuThread();
    try std.testing.expectEqual(@as(usize, 1), m.calls);
    const snap1 = eng.healthSnapshot();
    try std.testing.expectEqual(@as(usize, 1), m.calls);
    try std.testing.expectEqual(@as(u64, 123), snap1.hyperdrive.lenient_accepts);
    try std.testing.expectEqual(@as(u64, 456), snap1.hyperdrive.exact_accepts);
    try std.testing.expectEqual(@as(i32, 65536), snap1.hyperdrive.shortlist_vocab);
    try std.testing.expectEqual(@as(u64, 7), snap1.hyperdrive.shortlist_fallbacks);
    try std.testing.expectEqual(@as(u8, 4), snap1.hyperdrive.skipped_moe_layers);
}
