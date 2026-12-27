// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_wave8_bridge.zig — Wave 8 Unified Runtime Bridge for Muse Glimmer 1.5
// =============================================================================
// Connects:
//   - `cabi.zig` Wave 8 optional C-ABI symbols (`glimmer/glimmer_wave8_cabi.h`)
//   - `glimmer_grammar_pda.zig` (202K VocabPreclassifier, WarpPdaTable 144,256 B,
//     thread-safe refcounted CompiledSchemaCache, JSON Schema + ATEM compiler)
//   - `glimmer_api_v2_wire.zig` (Responses API v2 parser/serializer/SSE,
//     ResponseChainStore, GET /v1/models/{id}, 168B top_logprobs, 32B penalties)
//
// Strict Invariants:
//   1. LOSSLESS FIREWALL: Any bit in `GLIMMER_W8_SUPERLUMINAL_MASK` (bits 16..23)
//      is HARD-REJECTED (`error.SuperluminalFlagOnLosslessServer`) unless
//      `hyperdrive_tier == .superluminal` (and `!deterministic`).
//   2. BACKWARD COMPATIBILITY: Older `libstrata_glimmer_cuda.so` builds lacking
//      Wave 8 symbols load cleanly (`cabi_supported == false`) with zero crashes.
//   3. ZERO PROMPT MUTATION: `response_format` (`json_schema` / `json_object`)
//      and `tool_choice` (`required` / named) bind directly to GPU
//      `WarpPDA-ForcedSplice` via `glimmer_wave8_set_slot_warp_pda` without
//      mutating system/user prompt text.
//   4. ZERO LEAKS / ZERO STALE SLOT STATE: Every slot-bound Wave 8 handle
//      (WarpPDA, penalties/logit_bias, top_logprobs, adaptive K* hint) is
//      unbound cleanly on slot teardown / error / migration.
// =============================================================================

const std = @import("std");
const cabi = @import("cabi.zig");
const hyperdrive = @import("hyperdrive.zig");
const grammar_pda = @import("glimmer_grammar_pda.zig");
const grammar_regex = @import("grammar_regex.zig");
const grammar_worker = @import("grammar_mailbox_worker.zig");
const api_v2 = @import("glimmer_api_v2_wire.zig");
const tok_mod = @import("tokenizer.zig");

/// Lossless async mid-graph grammar mailbox flag (bit 8, permitted on lossless :8085).
pub const GLIMMER_W8_FLAG_ASYNC_GRAMMAR: u64 = cabi.GLIMMER_W8_FLAG_ASYNC_GRAMMAR;

// Compile-time binary ABI parity lock across cabi.zig, glimmer_api_v2_wire.zig, and glimmer_grammar_pda.zig!
comptime {
    if (@sizeOf(cabi.GlimmerWave8TopLogprobsResult) != @sizeOf(api_v2.GlimmerTopLogprobsResult) or
        @alignOf(cabi.GlimmerWave8TopLogprobsResult) != @alignOf(api_v2.GlimmerTopLogprobsResult) or
        @sizeOf(cabi.GlimmerWave8TopLogprobsResult) != 168)
    {
        @compileError("Wave 8 TopLogprobsResult ABI divergence between cabi.zig and glimmer_api_v2_wire.zig");
    }
    if (@sizeOf(cabi.GlimmerWave8SlotPenaltyConfig) != @sizeOf(api_v2.GlimmerSlotPenaltyConfig) or
        @alignOf(cabi.GlimmerWave8SlotPenaltyConfig) != @alignOf(api_v2.GlimmerSlotPenaltyConfig) or
        @sizeOf(cabi.GlimmerWave8SlotPenaltyConfig) != 32)
    {
        @compileError("Wave 8 SlotPenaltyConfig ABI divergence between cabi.zig and glimmer_api_v2_wire.zig");
    }
    if (@sizeOf(grammar_pda.WarpPdaTable) != cabi.GLIMMER_W8_WARP_PDA_TABLE_BYTES) {
        @compileError("WarpPdaTable size divergence vs GLIMMER_W8_WARP_PDA_TABLE_BYTES (144,256 B)");
    }
    if (cabi.GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES != grammar_pda.PDA_VOCAB_LEN) {
        @compileError("GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES divergence vs PDA_VOCAB_LEN (202,048 B)");
    }
    if (cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES != @sizeOf(grammar_pda.WarpPdaTable) + 202_048 or
        cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES != @sizeOf(grammar_pda.WarpPdaWirePayload))
    {
        @compileError("GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES divergence vs WarpPdaWirePayload (346,304 B)");
    }
}

pub const DEFAULT_SCHEMA_CACHE_CAPACITY: usize = 256;
pub const DEFAULT_RESPONSE_STORE_CAPACITY: usize = 1024;
pub const MAX_HISTORY_ENTRY_BYTES: usize = 256 * 1024; // 256 KiB per stored response history
pub const MAX_HISTORY_TOTAL_BYTES: usize = 16 * 1024 * 1024; // 16 MiB total RAM cap across all histories

/// Wave 9 Track 7: NEVER shrink DFlash-2 below its trained `block_size = 16` (`K = 15`).
/// Passing `(GLIMMER_EFFORT_NONE, 0)` signals cold-prose mode to CUDA so it runs full trained
/// `block_size = 16` and WIDENS verification to `OmniTrie-64` at strict `0.000000 KL`!
pub const ADAPTIVE_K_STAR_COLD_PROSE: i32 = 0;

/// Wave 9 default lossless flags: enables `OmniTrie-64` (`TREE64_OMNITRIE`, bit 4) and
/// `B = 64` Preemptive Chunked Batching (`CHUNKED_BATCH_B64`, bit 5) out of the box at strict
/// `0.000000 KL` (strictly inside `GLIMMER_W8_LOSSLESS_MASK`, 0 superluminal bits).
pub const WAVE9_DEFAULT_LOSSLESS_FLAGS: u64 =
    cabi.GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
    cabi.GLIMMER_W8_FLAG_TREE64_OMNITRIE |
    cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;

comptime {
    if ((WAVE9_DEFAULT_LOSSLESS_FLAGS & cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0 or
        (WAVE9_DEFAULT_LOSSLESS_FLAGS & ~cabi.GLIMMER_W8_LOSSLESS_MASK) != 0)
    {
        @compileError("WAVE9_DEFAULT_LOSSLESS_FLAGS must remain strictly lossless (0 superluminal bits)");
    }
    if ((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0 or
        (GLIMMER_W8_FLAG_ASYNC_GRAMMAR & cabi.GLIMMER_W8_LOSSLESS_MASK) == 0)
    {
        @compileError("GLIMMER_W8_FLAG_ASYNC_GRAMMAR must remain strictly lossless (0 superluminal bits)");
    }
    if ((cabi.GLIMMER_W11_ALL_SUPER_FLAGS & cabi.GLIMMER_W8_LOSSLESS_MASK) != 0 or
        (cabi.GLIMMER_W11_ALL_SUPER_FLAGS & ~cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0)
    {
        @compileError("HARD DUAL-PORT FIREWALL: Wave 11 flags must stay strictly inside GLIMMER_W8_SUPERLUMINAL_MASK");
    }
}

pub const Wave8Error = error{
    SuperluminalFlagOnLosslessServer,
    InvalidWave8Flags,
    Wave8FlagsRejectedByEngine,
    VocabPreclassifierUnavailable,
    InvalidResponseFormat,
    WarpPdaBindFailed,
    OutOfMemory,
};

pub const Wave8Config = struct {
    hyperdrive_tier: hyperdrive.Tier = .lossless,
    explicit_flags: ?u64 = null,
    no_streamk: bool = false,
    no_pdl: bool = false,
    no_adaptive_k: bool = false,
    tree64: bool = false,
    no_tree64: bool = false,
    chunked_b64: bool = false,
    no_chunked_b64: bool = false,
    async_grammar: bool = false,
    thought_gate: bool = false,
    turboquant: bool = false,
    lexhash: bool = false,
    mflash_kv: bool = false,
    mflash_lookahead: bool = false,
    mflash_async_io: bool = false,
    mflash_exl3: bool = false,
    mflash_tq2_storage: bool = false,
    deterministic: bool = false,
    no_graphs: bool = false,
    schema_cache_capacity: usize = DEFAULT_SCHEMA_CACHE_CAPACITY,
    response_store_capacity: usize = DEFAULT_RESPONSE_STORE_CAPACITY,
    max_history_entry_bytes: usize = MAX_HISTORY_ENTRY_BYTES,
    max_history_total_bytes: usize = MAX_HISTORY_TOTAL_BYTES,
};

/// Parses `--wave8-flags <hex|dec>` accepting `0x...`/`0X...` hexadecimal or base-10 integers.
pub fn parseWave8FlagsValue(raw: []const u8) error{InvalidWave8Flags}!u64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidWave8Flags;
    if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X")) {
        if (trimmed.len <= 2) return error.InvalidWave8Flags;
        return std.fmt.parseInt(u64, trimmed[2..], 16) catch return error.InvalidWave8Flags;
    }
    return std.fmt.parseInt(u64, trimmed, 10) catch return error.InvalidWave8Flags;
}

/// Computes effective Wave 8 flags from CLI config with a STRICT LOSSLESS FIREWALL:
/// if ANY bit in `GLIMMER_W8_SUPERLUMINAL_MASK` is requested while
/// `hyperdrive_tier != .superluminal` (or `deterministic == true` or `no_graphs == true`),
/// returns `error.SuperluminalFlagOnLosslessServer` immediately!
pub fn resolveWave8Flags(cfg: Wave8Config) Wave8Error!u64 {
    var flags: u64 = cfg.explicit_flags orelse WAVE9_DEFAULT_LOSSLESS_FLAGS;

    if (cfg.no_streamk) flags &= ~cabi.GLIMMER_W8_FLAG_STREAMK_GEMM;
    if (cfg.no_pdl) flags &= ~cabi.GLIMMER_W8_FLAG_PDL_ATTN;
    if (cfg.no_adaptive_k) flags &= ~cabi.GLIMMER_W8_FLAG_ADAPTIVE_K_STAR;
    if (cfg.tree64) flags |= cabi.GLIMMER_W8_FLAG_TREE64_OMNITRIE;
    if (cfg.no_tree64) flags &= ~cabi.GLIMMER_W8_FLAG_TREE64_OMNITRIE;
    if (cfg.chunked_b64) flags |= cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;
    if (cfg.no_chunked_b64) flags &= ~cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;
    if (cfg.async_grammar) flags |= GLIMMER_W8_FLAG_ASYNC_GRAMMAR;
    if (cfg.turboquant) flags |= cabi.GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV;
    if (cfg.lexhash) flags |= cabi.GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA;
    if (cfg.thought_gate) flags |= cabi.GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE;
    if (cfg.mflash_kv) flags |= cabi.GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K;
    if (cfg.mflash_lookahead) flags |= cabi.GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L;
    if (cfg.mflash_async_io) flags |= cabi.GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO;
    if (cfg.mflash_exl3) flags |= cabi.GLIMMER_W11_FLAG_SUPER_EXL3_MLP;
    if (cfg.mflash_tq2_storage) flags |= cabi.GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE;

    if ((flags & cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0) {
        if (cfg.hyperdrive_tier != .superluminal or cfg.deterministic or cfg.no_graphs) {
            return error.SuperluminalFlagOnLosslessServer;
        }
    }

    // Valid defined lossless bits (0..8, including async grammar) and superluminal bits (16..23).
    const defined_lossless_mask: u64 = 0x0000_0000_0000_01FF;
    const defined_super_mask: u64 = 0x0000_0000_00FF_0000;
    const valid_mask: u64 = defined_lossless_mask | defined_super_mask;
    if ((flags & ~valid_mask) != 0) {
        return error.InvalidWave8Flags;
    }
    return flags;
}

/// Exact zero-cost conversion from `api_v2.GlimmerSlotPenaltyConfig` -> `cabi.GlimmerWave8SlotPenaltyConfig`.
pub inline fn toCabiPenaltyConfig(cfg: api_v2.GlimmerSlotPenaltyConfig) cabi.GlimmerWave8SlotPenaltyConfig {
    return .{
        .repeat_penalty = cfg.repeat_penalty,
        .presence_penalty = cfg.presence_penalty,
        .frequency_penalty = cfg.frequency_penalty,
        .n_hist_unique = cfg.n_hist_unique,
        .n_bias = cfg.n_bias,
        .hist_offset = cfg.hist_offset,
        .bias_offset = cfg.bias_offset,
        .max_hist_capacity = cfg.max_hist_capacity,
    };
}

/// Exact zero-cost conversion from `cabi.GlimmerWave8TopLogprobsResult` -> `api_v2.GlimmerTopLogprobsResult`.
pub inline fn fromCabiTopLogprobs(pkt: cabi.GlimmerWave8TopLogprobsResult) api_v2.GlimmerTopLogprobsResult {
    return .{
        .chosen_token_id = pkt.chosen_token_id,
        .chosen_logprob = pkt.chosen_logprob,
        .top_token_ids = pkt.top_token_ids,
        .top_logprobs = pkt.top_logprobs,
    };
}

/// Sanitize non-finite floating point values for JSON and Prometheus export.
inline fn sanitizeF64(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

// =============================================================================
// Thread-Safe Per-Job Logprobs Packet Buffer (Zero Bloat on GlimmerJob!)
// =============================================================================

/// Lightweight heap-allocated thread-safe buffer for streaming and collecting
/// 168-byte GPU `GlimmerTopLogprobsResult` packets between the GPU scheduler
/// thread and the HTTP worker thread without enlarging `GlimmerJob`.
pub const LogprobsPacketBuffer = struct {
    mu: std.Thread.Mutex = .{},
    packets: std.ArrayListUnmanaged(api_v2.GlimmerTopLogprobsResult) = .{},
    read_idx: usize = 0,

    pub fn create(allocator: std.mem.Allocator) !*LogprobsPacketBuffer {
        const self = try allocator.create(LogprobsPacketBuffer);
        self.* = .{};
        return self;
    }

    pub fn destroy(self: *LogprobsPacketBuffer, allocator: std.mem.Allocator) void {
        self.mu.lock();
        self.packets.deinit(allocator);
        self.mu.unlock();
        allocator.destroy(self);
    }

    pub fn pushCabiSlice(
        self: *LogprobsPacketBuffer,
        allocator: std.mem.Allocator,
        raw_packets: []const cabi.GlimmerWave8TopLogprobsResult,
    ) void {
        if (raw_packets.len == 0) return;
        self.mu.lock();
        defer self.mu.unlock();
        self.packets.ensureUnusedCapacity(allocator, raw_packets.len) catch return;
        for (raw_packets) |pkt| {
            self.packets.appendAssumeCapacity(fromCabiTopLogprobs(pkt));
        }
    }

    /// Pops the next unread packet for streaming token-by-token emission.
    pub fn popNext(self: *LogprobsPacketBuffer) ?api_v2.GlimmerTopLogprobsResult {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.read_idx >= self.packets.items.len) return null;
        const pkt = self.packets.items[self.read_idx];
        self.read_idx += 1;
        return pkt;
    }

    /// Pops the packet matching `tid` in strict 1-to-1 lockstep with `parser.feedToken`!
    /// Fast O(1) when head matches `tid`; skips up to 16 intervening control/stop packets
    /// if aligned ahead; returns `null` without advancing if `tid` has no matching packet.
    pub fn popMatchingToken(self: *LogprobsPacketBuffer, tid: i32) ?api_v2.GlimmerTopLogprobsResult {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.read_idx >= self.packets.items.len) return null;
        if (self.packets.items[self.read_idx].chosen_token_id == tid) {
            const pkt = self.packets.items[self.read_idx];
            self.read_idx += 1;
            return pkt;
        }
        var probe = self.read_idx + 1;
        const limit = @min(self.packets.items.len, self.read_idx + 16);
        while (probe < limit) : (probe += 1) {
            if (self.packets.items[probe].chosen_token_id == tid) {
                const pkt = self.packets.items[probe];
                self.read_idx = probe + 1;
                return pkt;
            }
        }
        return null;
    }

    /// Pops all currently unread packets into `out` (appending) for burst-coalesced SSE.
    pub fn popAvailable(
        self: *LogprobsPacketBuffer,
        allocator: std.mem.Allocator,
        out: *std.ArrayListUnmanaged(api_v2.GlimmerTopLogprobsResult),
    ) !usize {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.read_idx >= self.packets.items.len) return 0;
        const avail = self.packets.items[self.read_idx..];
        try out.appendSlice(allocator, avail);
        self.read_idx = self.packets.items.len;
        return avail.len;
    }

    /// Copies all collected packets into a caller-owned slice (for non-streaming / final response).
    pub fn copyAllAlloc(
        self: *LogprobsPacketBuffer,
        allocator: std.mem.Allocator,
    ) ![]api_v2.GlimmerTopLogprobsResult {
        self.mu.lock();
        defer self.mu.unlock();
        return allocator.dupe(api_v2.GlimmerTopLogprobsResult, self.packets.items);
    }

    pub fn count(self: *LogprobsPacketBuffer) usize {
        self.mu.lock();
        defer self.mu.unlock();
        return self.packets.items.len;
    }
};

// =============================================================================
// Wave8Runtime (Owns Preclassified Vocab, Schema Cache & Response Chain Store)
// =============================================================================

const HistoryEntry = struct {
    response_id: []u8,
    messages_json: []u8,
    last_used_tick: u64,

    fn deinit(self: *HistoryEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.response_id);
        allocator.free(self.messages_json);
    }
};

pub const Wave8Runtime = struct {
    allocator: std.mem.Allocator,
    vocab_pre: ?grammar_pda.VocabPreclassifier = null,
    schema_cache: grammar_pda.CompiledSchemaCache,
    response_store: api_v2.ResponseChainStore,

    // Bounded per-schema CPU WarpPDA bitmask caches shared across concurrent slots & requests
    pda_mask_cache_mu: std.Thread.Mutex = .{},
    pda_mask_caches: std.AutoHashMapUnmanaged([32]u8, *WarpPdaMaskCache) = .{},
    pda_mask_cache_tick: u64 = 0,

    // Synchronized bounded LRU history for `POST /v1/responses` multi-turn `previous_response_id`
    // Evicts atomically alongside `response_store` under `history_mu` with per-entry & total RAM caps!
    history_mu: std.Thread.Mutex = .{},
    history_map: std.StringHashMapUnmanaged(HistoryEntry) = .{},
    history_tick: u64 = 0,
    history_capacity: usize,
    history_total_bytes: usize = 0,
    max_history_entry_bytes: usize = MAX_HISTORY_ENTRY_BYTES,
    max_history_total_bytes: usize = MAX_HISTORY_TOTAL_BYTES,

    configured_flags: u64 = 0,
    active_flags: u64 = 0,
    is_lossless_server: bool = true,
    cabi_supported: bool = false,
    warp_pda_cabi_available: bool = false,
    penalties_cabi_available: bool = false,
    logprobs_cabi_available: bool = false,
    adaptive_k_cabi_available: bool = false,
    async_grammar_cabi_available: bool = false,
    preclassify_ms: f64 = 0.0,

    // Zig-side observability counters
    warp_pda_binds_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    penalties_binds_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    logprobs_requests_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    responses_requests_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    adaptive_k_star_hints_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn deinit(self: *Wave8Runtime) void {
        const alloc = self.allocator;
        {
            self.history_mu.lock();
            defer self.history_mu.unlock();
            var it = self.history_map.valueIterator();
            while (it.next()) |ent| {
                ent.deinit(alloc);
            }
            self.history_map.deinit(alloc);
            self.history_total_bytes = 0;
        }
        {
            self.pda_mask_cache_mu.lock();
            defer self.pda_mask_cache_mu.unlock();
            var mit = self.pda_mask_caches.valueIterator();
            while (mit.next()) |mc_ptr| {
                mc_ptr.*.release();
            }
            self.pda_mask_caches.deinit(alloc);
        }
        self.response_store.deinit();
        self.schema_cache.deinit();
        if (self.vocab_pre) |*pre| {
            pre.deinit();
        }
        alloc.destroy(self);
    }

    pub fn warpPdaEnabled(self: *const Wave8Runtime) bool {
        return self.cabi_supported and
            self.warp_pda_cabi_available and
            (self.active_flags & cabi.GLIMMER_W8_FLAG_WARP_PDA_SPLICE) != 0 and
            self.vocab_pre != null;
    }

    pub fn adaptiveKStarEnabled(self: *const Wave8Runtime) bool {
        return self.cabi_supported and
            self.adaptive_k_cabi_available and
            (self.active_flags & cabi.GLIMMER_W8_FLAG_ADAPTIVE_K_STAR) != 0;
    }

    pub fn gpuPenaltiesEnabled(self: *const Wave8Runtime) bool {
        return self.cabi_supported and
            self.penalties_cabi_available and
            (self.active_flags & cabi.GLIMMER_W8_FLAG_GPU_PENALTIES) != 0;
    }

    pub fn gpuLogprobsEnabled(self: *const Wave8Runtime) bool {
        return self.cabi_supported and
            self.logprobs_cabi_available and
            (self.active_flags & cabi.GLIMMER_W8_FLAG_GPU_PENALTIES) != 0;
    }

    pub fn asyncGrammarEnabled(self: *const Wave8Runtime) bool {
        return self.async_grammar_cabi_available and
            (self.active_flags & GLIMMER_W8_FLAG_ASYNC_GRAMMAR) != 0;
    }

    /// Thread-safe compile + refcounted SHA-256 cache lookup for WarpPDA schemas.
    pub fn compileWarpPda(
        self: *Wave8Runtime,
        req: WarpPdaCompileRequest,
    ) (grammar_pda.CompileError || error{VocabPreclassifierUnavailable})!grammar_pda.CompiledSchemaHandle {
        switch (req) {
            .precompiled => |handle| return handle,
            .json_object => {
                const pre = if (self.vocab_pre) |*p| p else return error.VocabPreclassifierUnavailable;
                return self.schema_cache.getOrCompileJsonSchema(pre, "{\"type\":\"json_object\"}");
            },
            .json_schema => |schema_json| {
                const pre = if (self.vocab_pre) |*p| p else return error.VocabPreclassifierUnavailable;
                return self.schema_cache.getOrCompileJsonSchema(pre, schema_json);
            },
            .atem_tools => |at| {
                const pre = if (self.vocab_pre) |*p| p else return error.VocabPreclassifierUnavailable;
                return self.schema_cache.getOrCompileAtemTools(pre, at.tools_json, at.tool_choice, at.format);
            },
        }
    }

    fn evictOldestHistoryLocked(self: *Wave8Runtime, also_delete_chain: bool) bool {
        var victim_key: ?[]const u8 = null;
        var oldest: u64 = std.math.maxInt(u64);
        var it = self.history_map.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.last_used_tick < oldest) {
                oldest = kv.value_ptr.last_used_tick;
                victim_key = kv.key_ptr.*;
            }
        }
        const vk = victim_key orelse return false;
        if (self.history_map.fetchRemove(vk)) |rem| {
            var h = rem.value;
            self.history_total_bytes -|= h.messages_json.len;
            if (also_delete_chain) {
                _ = self.response_store.delete(h.response_id);
            }
            h.deinit(self.allocator);
            return true;
        }
        return false;
    }

    /// Atomically records BOTH the `ResponseChainStore` entry AND bounded multi-turn
    /// history under a single lock (`history_mu`), enforcing per-entry (`max_history_entry_bytes`)
    /// and total (`max_history_total_bytes`) RAM caps and synchronized LRU eviction!
    pub fn recordResponseChainAndHistory(
        self: *Wave8Runtime,
        response_id: []const u8,
        model: []const u8,
        radix_node_id: u32,
        radix_prefix_hash: [16]u8,
        radix_tier_hash: [32]u8,
        input_tokens: u32,
        cached_tokens: u32,
        output_tokens: u32,
        created_at: i64,
        instructions: ?[]const u8,
        history_messages_json: ?[]const u8,
    ) !void {
        self.history_mu.lock();
        defer self.history_mu.unlock();

        // Remove any prior entry for this ID before checking capacity/bytes
        if (self.history_map.fetchRemove(response_id)) |old| {
            var h = old.value;
            self.history_total_bytes -|= h.messages_json.len;
            h.deinit(self.allocator);
        }

        // Enforce synchronized capacity eviction across BOTH history_map and response_store!
        while (self.history_map.count() >= self.history_capacity) {
            if (!self.evictOldestHistoryLocked(true)) break;
        }

        // If history JSON is supplied and exceeds per-entry or total RAM cap, skip BOTH maps
        // atomically so a later `previous_response_id` never sees a chain handle with missing history!
        if (history_messages_json) |mjson| {
            if (mjson.len > self.max_history_entry_bytes or mjson.len > self.max_history_total_bytes) {
                return;
            }
            while (self.history_total_bytes + mjson.len > self.max_history_total_bytes) {
                if (!self.evictOldestHistoryLocked(true)) break;
            }
            if (self.history_total_bytes + mjson.len > self.max_history_total_bytes) {
                return;
            }
        }

        // Record into response_store first, rolling back if history_map allocation fails!
        try self.response_store.record(
            response_id,
            model,
            radix_node_id,
            radix_prefix_hash,
            radix_tier_hash,
            input_tokens,
            cached_tokens,
            output_tokens,
            created_at,
            instructions,
        );
        errdefer _ = self.response_store.delete(response_id);

        if (history_messages_json) |mjson| {
            const id_copy = try self.allocator.dupe(u8, response_id);
            errdefer self.allocator.free(id_copy);
            const msg_copy = try self.allocator.dupe(u8, mjson);
            errdefer self.allocator.free(msg_copy);

            self.history_tick += 1;
            try self.history_map.put(self.allocator, id_copy, .{
                .response_id = id_copy,
                .messages_json = msg_copy,
                .last_used_tick = self.history_tick,
            });
            self.history_total_bytes += msg_copy.len;
        }
    }

    /// Records ONLY the serialized JSON message array for a stored `/v1/responses` turn
    /// (enforcing strict per-entry and total RAM caps).
    pub fn recordResponseHistory(
        self: *Wave8Runtime,
        response_id: []const u8,
        messages_json: []const u8,
    ) !void {
        self.history_mu.lock();
        defer self.history_mu.unlock();

        if (self.history_map.fetchRemove(response_id)) |old| {
            var h = old.value;
            self.history_total_bytes -|= h.messages_json.len;
            h.deinit(self.allocator);
        }
        if (messages_json.len > self.max_history_entry_bytes or messages_json.len > self.max_history_total_bytes) {
            return;
        }
        while (self.history_map.count() >= self.history_capacity or
            self.history_total_bytes + messages_json.len > self.max_history_total_bytes)
        {
            if (!self.evictOldestHistoryLocked(false)) break;
        }

        const id_copy = try self.allocator.dupe(u8, response_id);
        errdefer self.allocator.free(id_copy);
        const msg_copy = try self.allocator.dupe(u8, messages_json);
        errdefer self.allocator.free(msg_copy);

        self.history_tick += 1;
        try self.history_map.put(self.allocator, id_copy, .{
            .response_id = id_copy,
            .messages_json = msg_copy,
            .last_used_tick = self.history_tick,
        });
        self.history_total_bytes += msg_copy.len;
    }

    /// Returns a caller-owned copy of prior conversation messages JSON if available.
    pub fn lookupResponseHistoryAlloc(
        self: *Wave8Runtime,
        out_allocator: std.mem.Allocator,
        response_id: []const u8,
    ) !?[]u8 {
        self.history_mu.lock();
        defer self.history_mu.unlock();
        if (self.history_map.getPtr(response_id)) |ent| {
            self.history_tick += 1;
            ent.last_used_tick = self.history_tick;
            return try out_allocator.dupe(u8, ent.messages_json);
        }
        return null;
    }

    pub fn historyBytesUsed(self: *Wave8Runtime) usize {
        self.history_mu.lock();
        defer self.history_mu.unlock();
        return self.history_total_bytes;
    }

    pub fn schemaCacheStats(self: *Wave8Runtime) struct { entries: usize, hits: u64, misses: u64 } {
        self.schema_cache.mutex.lock();
        defer self.schema_cache.mutex.unlock();
        return .{
            .entries = self.schema_cache.entries.count(),
            .hits = self.schema_cache.hits,
            .misses = self.schema_cache.misses,
        };
    }

    pub fn responseStoreStats(self: *Wave8Runtime) struct { entries: usize, lookups: u64, hits: u64 } {
        self.response_store.mutex.lock();
        defer self.response_store.mutex.unlock();
        return .{
            .entries = self.response_store.map.count(),
            .lookups = self.response_store.lookups,
            .hits = self.response_store.hits,
        };
    }

    pub fn getOrCreateWarpPdaMaskCache(
        self: *Wave8Runtime,
        schema_sha256: [32]u8,
    ) !*WarpPdaMaskCache {
        var all_zero = true;
        for (schema_sha256) |b| {
            if (b != 0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            return WarpPdaMaskCache.create(self.allocator);
        }

        self.pda_mask_cache_mu.lock();
        defer self.pda_mask_cache_mu.unlock();

        if (self.pda_mask_caches.get(schema_sha256)) |existing| {
            self.pda_mask_cache_tick +%= 1;
            existing.last_used_in_rt = self.pda_mask_cache_tick;
            existing.acquire();
            return existing;
        }

        const max_schemas: usize = 64;
        if (self.pda_mask_caches.count() >= max_schemas) {
            var victim_key: ?[32]u8 = null;
            var oldest_tick: u64 = std.math.maxInt(u64);
            var it = self.pda_mask_caches.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.*.last_used_in_rt < oldest_tick) {
                    oldest_tick = kv.value_ptr.*.last_used_in_rt;
                    victim_key = kv.key_ptr.*;
                }
            }
            if (victim_key) |vk| {
                if (self.pda_mask_caches.fetchRemove(vk)) |rem| {
                    rem.value.release();
                }
            }
        }

        const created = try WarpPdaMaskCache.create(self.allocator);
        errdefer created.release();
        self.pda_mask_cache_tick +%= 1;
        created.last_used_in_rt = self.pda_mask_cache_tick;
        // Map owns 1 ref and caller receives 1 ref.
        created.acquire();
        try self.pda_mask_caches.put(self.allocator, schema_sha256, created);
        return created;
    }
};

/// Initializes `Wave8Runtime` from `tokenizer_json_path`, pushes validated Wave 8
/// flags via `glimmer_wave8_set_flags` (if exported by `.so`), preclassifies vocab
/// ONCE at startup, and initializes `CompiledSchemaCache` + `ResponseChainStore`.
pub fn initWave8ForEngine(
    allocator: std.mem.Allocator,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    cfg: Wave8Config,
    tokenizer_json_path: ?[]const u8,
) !*Wave8Runtime {
    return initWave8ForEngineWithTokenizer(allocator, lib, eng, cfg, null, tokenizer_json_path);
}

/// Variant accepting an already-loaded in-memory `Tokenizer` (avoids re-reading
/// `tokenizer.json` from disk and supports synthetic tokenizers in unit tests!).
pub fn initWave8ForEngineWithTokenizer(
    allocator: std.mem.Allocator,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    cfg: Wave8Config,
    tok: ?*const tok_mod.Tokenizer,
    tokenizer_json_path: ?[]const u8,
) !*Wave8Runtime {
    // 1. STRICT LOSSLESS FIREWALL before touching CUDA engine or allocating caches!
    const configured = try resolveWave8Flags(cfg);
    const is_lossless_server = (cfg.hyperdrive_tier != .superluminal or cfg.deterministic or cfg.no_graphs);

    // 2. Push Wave 8 flags to CUDA engine if Wave 8 C-ABI is exported (graceful fallback on old .so)
    var cabi_supported = false;
    var active_flags: u64 = 0;

    if (lib.glimmer_wave8_set_flags) |set_flags| {
        const rc = set_flags(eng, configured);
        if (rc == cabi.GLIMMER_W8_ERR_SUPER_DENIED) {
            return error.SuperluminalFlagOnLosslessServer;
        }
        if (rc != cabi.GLIMMER_W8_OK) {
            return error.Wave8FlagsRejectedByEngine;
        }
        cabi_supported = true;
        active_flags = if (lib.glimmer_wave8_get_flags) |get_flags|
            get_flags(eng)
        else
            configured;
    } else if (lib.glimmer_wave8_get_flags) |get_flags| {
        cabi_supported = true;
        active_flags = get_flags(eng);
    }

    // P1-2: Fail-closed verification that the engine NEVER reports superluminal bits on a lossless server!
    if (is_lossless_server and (active_flags & cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0) {
        return error.SuperluminalFlagOnLosslessServer;
    }

    // Record exact per-capability C-ABI symbol availability (P0-2)
    const warp_pda_avail = (lib.glimmer_wave8_set_slot_warp_pda != null);
    const penalties_avail = (lib.glimmer_wave8_set_slot_penalties != null);
    const logprobs_avail = (lib.glimmer_wave8_set_slot_logprobs != null and lib.glimmer_wave8_get_slot_top_logprobs != null);
    const adaptive_k_avail = (lib.glimmer_wave8_set_slot_draft_k_hint != null);
    const async_grammar_avail = (lib.glimmer_wave8_get_grammar_mailbox_ptr != null and lib.glimmer_wave8_set_slot_async_grammar != null);

    // 3. One-time boot vocab preclassification for sub-millisecond WarpPDA compilation!
    var vocab_pre: ?grammar_pda.VocabPreclassifier = null;
    var preclassify_ms: f64 = 0.0;
    errdefer if (vocab_pre) |*vp| vp.deinit();

    if (tok) |t| {
        vocab_pre = try grammar_pda.VocabPreclassifier.initFromTokenizer(allocator, t);
        preclassify_ms = @as(f64, @floatFromInt(vocab_pre.?.preclassify_only_ns)) / 1e6;
    } else if (tokenizer_json_path) |p| {
        if (p.len > 0) {
            vocab_pre = try grammar_pda.VocabPreclassifier.initFromTokenizerJson(allocator, p);
            preclassify_ms = @as(f64, @floatFromInt(vocab_pre.?.preclassify_only_ns)) / 1e6;
        }
    }

    const rt = try allocator.create(Wave8Runtime);
    errdefer allocator.destroy(rt);
    rt.* = .{
        .allocator = allocator,
        .vocab_pre = vocab_pre,
        .schema_cache = grammar_pda.CompiledSchemaCache.init(allocator, cfg.schema_cache_capacity),
        .response_store = api_v2.ResponseChainStore.init(allocator, cfg.response_store_capacity),
        .history_capacity = @max(cfg.response_store_capacity, 1),
        .max_history_entry_bytes = cfg.max_history_entry_bytes,
        .max_history_total_bytes = cfg.max_history_total_bytes,
        .configured_flags = configured,
        .active_flags = active_flags,
        .is_lossless_server = is_lossless_server,
        .cabi_supported = cabi_supported,
        .warp_pda_cabi_available = warp_pda_avail,
        .penalties_cabi_available = penalties_avail,
        .logprobs_cabi_available = logprobs_avail,
        .adaptive_k_cabi_available = adaptive_k_avail,
        .async_grammar_cabi_available = async_grammar_avail,
        .preclassify_ms = preclassify_ms,
    };

    std.log.info(
        "[GLIMMER-ZIG] Wave 8 runtime active (tier={s}, cabi_supported={}, configured_flags=0x{x:0>16}, active_flags=0x{x:0>16}, warp_pda={}, vocab_pre={}, preclassify_ms={d:.2})",
        .{
            cfg.hyperdrive_tier.asStr(),
            cabi_supported,
            configured,
            active_flags,
            rt.warpPdaEnabled(),
            rt.vocab_pre != null,
            preclassify_ms,
        },
    );
    return rt;
}

// =============================================================================
// Chat `response_format` Extraction & WarpPDA Compilation Helpers
// =============================================================================

pub const ExtractedResponseFormat = union(enum) {
    none,
    json_object,
    json_schema: []u8,

    pub fn deinit(self: *ExtractedResponseFormat, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .json_schema => |s| allocator.free(s),
            else => {},
        }
        self.* = .none;
    }
};

const BoundedSchemaWriter = struct {
    list: *std.ArrayListUnmanaged(u8),
    allocator: std.mem.Allocator,
    max_bytes: usize,

    const Error = error{ OutOfMemory, SchemaTooLarge };

    fn writeFn(self: *BoundedSchemaWriter, bytes: []const u8) Error!usize {
        if (bytes.len > self.max_bytes -| self.list.items.len) {
            return error.SchemaTooLarge;
        }
        try self.list.appendSlice(self.allocator, bytes);
        return bytes.len;
    }

    fn writer(self: *BoundedSchemaWriter) std.io.Writer(*BoundedSchemaWriter, Error, writeFn) {
        return .{ .context = self };
    }
};

/// Validates & extracts an OpenAI Chat Completions `response_format` object cleanly.
/// Returns `.none` for null/omitted/`{"type":"text"}`, `.json_object` for
/// `{"type":"json_object"}`, or `.json_schema` with the canonical schema JSON string
/// (excluding `name`/`description` so `CompiledSchemaCache` never fragments!).
/// Enforces `grammar_pda.MAX_SCHEMA_JSON_BYTES` BEFORE unbounded stringification (P1-7),
/// rejecting malformed or oversized `response_format` with `error.InvalidResponseFormat`.
pub fn extractChatResponseFormat(
    allocator: std.mem.Allocator,
    rf_opt: ?std.json.Value,
) (Wave8Error || error{OutOfMemory})!ExtractedResponseFormat {
    const rf = rf_opt orelse return .none;
    if (rf == .null) return .none;
    if (rf != .object) return error.InvalidResponseFormat;

    const tv = rf.object.get("type") orelse return error.InvalidResponseFormat;
    if (tv != .string) return error.InvalidResponseFormat;

    if (std.mem.eql(u8, tv.string, "text")) {
        return .none;
    } else if (std.mem.eql(u8, tv.string, "json_object")) {
        return .json_object;
    } else if (std.mem.eql(u8, tv.string, "json_schema")) {
        const schema_val: std.json.Value = blk: {
            if (rf.object.get("json_schema")) |js_wrap| {
                if (js_wrap != .object) return error.InvalidResponseFormat;
                const sv = js_wrap.object.get("schema") orelse return error.InvalidResponseFormat;
                if (sv != .object) return error.InvalidResponseFormat;
                break :blk sv;
            }
            if (rf.object.get("schema")) |direct_s| {
                if (direct_s != .object) return error.InvalidResponseFormat;
                break :blk direct_s;
            }
            return error.InvalidResponseFormat;
        };
        var sb = std.ArrayListUnmanaged(u8){};
        errdefer sb.deinit(allocator);
        var bw = BoundedSchemaWriter{
            .list = &sb,
            .allocator = allocator,
            .max_bytes = grammar_pda.MAX_SCHEMA_JSON_BYTES,
        };
        std.json.stringify(schema_val, .{}, bw.writer()) catch |err| switch (err) {
            error.SchemaTooLarge => return error.InvalidResponseFormat,
            error.OutOfMemory => return error.OutOfMemory,
        };
        return .{ .json_schema = try sb.toOwnedSlice(allocator) };
    }
    return error.InvalidResponseFormat;
}

// =============================================================================
// RAII Slot Helpers: WarpPDA, GPU Penalties + Logprobs, Adaptive K* Hint
// =============================================================================

pub const WarpPdaCompileRequest = union(enum) {
    json_schema: []const u8,
    json_object,
    atem_tools: struct {
        tools_json: []const u8,
        tool_choice: grammar_pda.ToolChoiceConstraint,
        format: grammar_pda.AtemToolFormat = .atem_function_calls_xml,
    },
    precompiled: grammar_pda.CompiledSchemaHandle,
};

/// Returns `true` iff `tc` forces output to begin immediately at `<atem:function_calls>`
/// (`.required`, `.named`, `.required_subset`), and `false` for `.auto_subset` (where normal
/// prose/thinking is permitted before or instead of an allowed tool invocation).
pub inline fn isForcedAtemToolChoice(tc: grammar_pda.ToolChoiceConstraint) bool {
    return switch (tc) {
        .required, .named, .required_subset => true,
        .auto_subset => false,
    };
}

/// Uploads a pinned `CompiledSchemaHandle`'s contiguous 346,304-byte wire payload
/// (`[WarpPdaTable (144,256 B) | uint8_t token_trans_cls[202,048]]`) to GPU `slot_id` with ZERO copy!
/// Returns `GLIMMER_W8_ERR_UNSUPPORTED` when the loaded `.so` lacks `glimmer_wave8_set_slot_warp_pda` (P0-2).
pub fn bindCompiledHandleToSlot(
    runtime: ?*Wave8Runtime,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    handle: grammar_pda.CompiledSchemaHandle,
) i32 {
    const set_pda = lib.glimmer_wave8_set_slot_warp_pda orelse return cabi.GLIMMER_W8_ERR_UNSUPPORTED;
    const wire_ptr: *const anyopaque = @ptrCast(handle.ptr().wirePayloadPtr());
    const rc = set_pda(eng, slot_id, wire_ptr, cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, 1);
    if (rc == cabi.GLIMMER_W8_OK) {
        if (runtime) |rt| _ = rt.warp_pda_binds_total.fetchAdd(1, .monotonic);
    }
    return rc;
}

/// Clears GPU WarpPDA state for `slot_id` (`enable = 0`).
pub fn unbindSlotWarpPda(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
) void {
    if (lib.glimmer_wave8_set_slot_warp_pda) |set_pda| {
        _ = set_pda(eng, slot_id, null, 0, 0);
    }
}

// =============================================================================
// Async Mid-Graph Grammar Mailbox C-ABI Wrappers & CPU WarpPDA Adapter
// =============================================================================

pub const GrammarMailboxArena = struct {
    ptr: [*]u8,
    len: usize,
};

pub fn getGrammarMailboxPtr(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
) ?GrammarMailboxArena {
    const get_fn = lib.glimmer_wave8_get_grammar_mailbox_ptr orelse return null;
    var byte_len: u64 = 0;
    const raw = get_fn(eng, &byte_len) orelse return null;
    if (byte_len == 0) return null;
    return .{
        .ptr = @ptrCast(raw),
        .len = @intCast(byte_len),
    };
}

pub fn setSlotAsyncGrammar(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    generation: u64,
    enable: bool,
) i32 {
    const set_fn = lib.glimmer_wave8_set_slot_async_grammar orelse return cabi.GLIMMER_W8_ERR_UNSUPPORTED;
    return set_fn(eng, slot_id, generation, if (enable) 1 else 0);
}

pub fn moveSlotAsyncGrammar(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    dst_slot: i32,
    src_slot: i32,
) i32 {
    const move_fn = lib.glimmer_wave8_move_slot_async_grammar orelse return cabi.GLIMMER_W8_ERR_UNSUPPORTED;
    return move_fn(eng, dst_slot, src_slot);
}

pub fn getGrammarMailboxStats(
    lib: *const cabi.GlimmerCabi,
    eng: *const anyopaque,
    out: *cabi.GlimmerAsyncGrammarStats,
) i32 {
    const stats_fn = lib.glimmer_wave8_get_grammar_mailbox_stats orelse return cabi.GLIMMER_W8_ERR_UNSUPPORTED;
    return stats_fn(eng, out);
}

/// Ref-counted, mutex-protected 64-entry bitmask cache for CPU WarpPDA evaluation.
/// Keys each cached vocabulary bitmask by `ev.valid_cls_mask` (`[CLASS_MASK_WORDS]u32`)
/// and effective vocabulary limit so repeated states copy the cached bitmask instead of
/// rescanning all 202,048 tokens on every speculative row.
pub const WarpPdaMaskCache = struct {
    pub const CAPACITY: usize = 64;

    const Slot = struct {
        valid: bool = false,
        cls_mask: [grammar_pda.CLASS_MASK_WORDS]u32 = .{0} ** grammar_pda.CLASS_MASK_WORDS,
        lim: usize = 0,
        words: []u32 = &.{},
        count: usize = 0,
        last_used: u64 = 0,
    };

    pub const Stats = struct {
        hits: u64 = 0,
        misses: u64 = 0,
        entries: usize = 0,
    };

    allocator: std.mem.Allocator,
    refs: std.atomic.Value(u32),
    mu: std.Thread.Mutex = .{},
    slots: [CAPACITY]Slot = [_]Slot{.{}} ** CAPACITY,
    clock: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    last_used_in_rt: u64 = 0,

    pub fn create(allocator: std.mem.Allocator) !*WarpPdaMaskCache {
        const self = try allocator.create(WarpPdaMaskCache);
        self.* = .{
            .allocator = allocator,
            .refs = std.atomic.Value(u32).init(1),
        };
        return self;
    }

    pub fn acquire(self: *WarpPdaMaskCache) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *WarpPdaMaskCache) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.allocator;
            for (&self.slots) |*s| {
                if (s.words.len > 0) alloc.free(s.words);
            }
            alloc.destroy(self);
        }
    }

    pub fn stats(self: *WarpPdaMaskCache) Stats {
        self.mu.lock();
        defer self.mu.unlock();
        var n: usize = 0;
        for (self.slots) |s| {
            if (s.valid) n += 1;
        }
        return .{
            .hits = self.hits,
            .misses = self.misses,
            .entries = n,
        };
    }

    pub fn lookupInto(
        self: *WarpPdaMaskCache,
        cls_mask: [grammar_pda.CLASS_MASK_WORDS]u32,
        lim: usize,
        out_words: []u32,
    ) ?usize {
        const n_words = (lim + 31) / 32;
        if (out_words.len < n_words) return null;
        self.mu.lock();
        defer self.mu.unlock();
        for (&self.slots) |*s| {
            if (s.valid and s.lim == lim and std.mem.eql(u32, &s.cls_mask, &cls_mask)) {
                self.clock +%= 1;
                s.last_used = self.clock;
                self.hits += 1;
                if (n_words > 0) {
                    @memcpy(out_words[0..n_words], s.words[0..n_words]);
                }
                return s.count;
            }
        }
        return null;
    }

    pub fn insertFrom(
        self: *WarpPdaMaskCache,
        cls_mask: [grammar_pda.CLASS_MASK_WORDS]u32,
        lim: usize,
        src_words: []const u32,
        count: usize,
    ) void {
        const n_words = (lim + 31) / 32;
        if (src_words.len < n_words) return;
        self.mu.lock();
        defer self.mu.unlock();

        for (&self.slots) |*s| {
            if (s.valid and s.lim == lim and std.mem.eql(u32, &s.cls_mask, &cls_mask)) {
                self.clock +%= 1;
                s.last_used = self.clock;
                return;
            }
        }

        var victim_idx: usize = 0;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (&self.slots, 0..) |*s, idx| {
            if (!s.valid) {
                victim_idx = idx;
                break;
            }
            if (s.last_used < oldest_tick) {
                oldest_tick = s.last_used;
                victim_idx = idx;
            }
        }

        var dst = &self.slots[victim_idx];
        if (dst.words.len != n_words) {
            const new_buf = if (n_words > 0)
                (self.allocator.alloc(u32, n_words) catch return)
            else
                @as([]u32, &.{});
            if (dst.words.len > 0) self.allocator.free(dst.words);
            dst.words = new_buf;
        }
        if (n_words > 0) {
            @memcpy(dst.words[0..n_words], src_words[0..n_words]);
        }
        self.clock +%= 1;
        dst.valid = true;
        dst.cls_mask = cls_mask;
        dst.lim = lim;
        dst.count = count;
        dst.last_used = self.clock;
        self.misses += 1;
    }
};

const WarpPdaCpuCtx = struct {
    handle: grammar_pda.CompiledSchemaHandle,
    mask_cache: *WarpPdaMaskCache,
    cursor: grammar_pda.WarpPdaCursor,
    finished: bool = false,

    fn cloneFn(raw: *anyopaque, allocator: std.mem.Allocator) anyerror!*anyopaque {
        const src: *const WarpPdaCpuCtx = @ptrCast(@alignCast(raw));
        const copy = try allocator.create(WarpPdaCpuCtx);
        _ = src.handle.entry.refs.fetchAdd(1, .monotonic);
        src.mask_cache.acquire();
        copy.* = .{
            .handle = src.handle,
            .mask_cache = src.mask_cache,
            .cursor = src.cursor,
            .finished = src.finished,
        };
        return copy;
    }

    fn advanceTokenFn(
        raw: *anyopaque,
        vocab: *const grammar_regex.TokenVocabView,
        tok_id: i32,
    ) anyerror!grammar_worker.StepOutcome {
        const self: *WarpPdaCpuCtx = @ptrCast(@alignCast(raw));
        if (self.finished) return .invalid;
        const pda = self.handle.ptr();
        const at_accept = (self.cursor.state == pda.table.accept_state and self.cursor.stack == 0);
        if (tok_id >= 0 and vocab.isEosToken(@intCast(tok_id))) {
            if (at_accept) {
                self.finished = true;
                return .finished;
            }
            return .invalid;
        }
        if (!pda.advanceCursor(&self.cursor, tok_id)) {
            return .invalid;
        }
        return .advanced;
    }

    fn fillMaskFn(
        raw: *anyopaque,
        vocab: *const grammar_regex.TokenVocabView,
        out_words: []u32,
    ) anyerror!usize {
        const self: *const WarpPdaCpuCtx = @ptrCast(@alignCast(raw));
        if (self.finished) return 0;
        const pda = self.handle.ptr();
        const ev = grammar_pda.evalStateValidClassesCpu(pda.table, self.cursor.state, self.cursor.stack);
        const lim = @min(vocab.vocab_size, pda.token_trans_cls.len);
        var count: usize = 0;

        if (ev.valid_tok_count == 1 and ev.forced_tok_id >= 0) {
            const ftid: usize = @intCast(ev.forced_tok_id);
            if (ftid < lim) {
                grammar_regex.setMaskBit(out_words, ftid);
                count = 1;
            }
        } else if (ev.valid_tok_count > 0) {
            if (self.mask_cache.lookupInto(ev.valid_cls_mask, lim, out_words)) |cached_count| {
                count = cached_count;
            } else {
                const n_words = @min(out_words.len, (lim + 31) / 32);
                if (n_words > 0) @memset(out_words[0..n_words], 0);
                for (0..lim) |tid| {
                    const cls = pda.token_trans_cls[tid];
                    if (((ev.valid_cls_mask[cls >> 5] >> @as(u5, @intCast(cls & 31))) & 1) != 0) {
                        grammar_regex.setMaskBit(out_words, tid);
                        count += 1;
                    }
                }
                self.mask_cache.insertFrom(ev.valid_cls_mask, lim, out_words, count);
            }
        }

        if (self.cursor.state == pda.table.accept_state and self.cursor.stack == 0) {
            for (vocab.eos_ids) |eid| {
                const uid: usize = @intCast(eid);
                if (uid < vocab.vocab_size and !grammar_regex.getMaskBit(out_words, uid)) {
                    grammar_regex.setMaskBit(out_words, uid);
                    count += 1;
                }
            }
        }
        return count;
    }

    fn stateKeyFn(raw: *const anyopaque) u64 {
        const self: *const WarpPdaCpuCtx = @ptrCast(@alignCast(raw));
        const pda = self.handle.ptr();
        var h = std.hash.Wyhash.init(0x517C_C1B7_2722_0A95);
        const entry_id: usize = @intFromPtr(self.handle.entry);
        h.update(std.mem.asBytes(&entry_id));
        h.update(pda.schema_sha256[0..8]);
        var state_buf: [10]u8 = undefined;
        std.mem.writeInt(u64, state_buf[0..8], self.cursor.stack, .little);
        state_buf[8] = self.cursor.state;
        state_buf[9] = @intFromBool(self.finished);
        h.update(&state_buf);
        const k = h.final();
        return if (k == 0) 1 else k;
    }

    fn isAllOnesFn(_: *const anyopaque, _: *const grammar_regex.TokenVocabView) bool {
        return false;
    }

    fn deinitFn(raw: *anyopaque, allocator: std.mem.Allocator) void {
        const self: *WarpPdaCpuCtx = @ptrCast(@alignCast(raw));
        self.mask_cache.release();
        self.handle.release();
        allocator.destroy(self);
    }

    const VTABLE = grammar_worker.CustomVTable{
        .clone_fn = cloneFn,
        .advance_token_fn = advanceTokenFn,
        .fill_mask_fn = fillMaskFn,
        .is_all_ones_fn = isAllOnesFn,
        .deinit_fn = deinitFn,
        .state_key_fn = stateKeyFn,
    };
};

/// Wraps a compiled `CompiledSchemaHandle` in an `AnyGrammarEvaluator.custom` adapter
/// for `AsyncGrammarWorker`. Shares a per-schema 64-entry bitmask cache through `runtime`
/// when provided, or allocates a ref-counted cache shared across clones of this evaluator.
pub fn createWarpPdaCpuEvaluatorCached(
    runtime: ?*Wave8Runtime,
    allocator: std.mem.Allocator,
    handle: grammar_pda.CompiledSchemaHandle,
) !grammar_worker.AnyGrammarEvaluator {
    const mask_cache = if (runtime) |rt|
        try rt.getOrCreateWarpPdaMaskCache(handle.ptr().schema_sha256)
    else
        try WarpPdaMaskCache.create(allocator);
    errdefer mask_cache.release();

    const ctx = try allocator.create(WarpPdaCpuCtx);
    _ = handle.entry.refs.fetchAdd(1, .monotonic);
    ctx.* = .{
        .handle = handle,
        .mask_cache = mask_cache,
        .cursor = handle.ptr().initCursor(),
        .finished = false,
    };
    return .{ .custom = .{
        .ctx = ctx,
        .vtable = &WarpPdaCpuCtx.VTABLE,
    } };
}

/// Wraps a compiled `CompiledSchemaHandle` in an `AnyGrammarEvaluator.custom` adapter
/// for `AsyncGrammarWorker`. Takes a retained reference to `handle` (caller retains its own ref).
pub fn createWarpPdaCpuEvaluator(
    allocator: std.mem.Allocator,
    handle: grammar_pda.CompiledSchemaHandle,
) !grammar_worker.AnyGrammarEvaluator {
    return createWarpPdaCpuEvaluatorCached(null, allocator, handle);
}

/// Returns mask cache stats for a `WarpPdaCpuCtx`-backed evaluator, or `null` for other evaluators.
pub fn warpPdaCpuMaskCacheStats(ev: *const grammar_worker.AnyGrammarEvaluator) ?WarpPdaMaskCache.Stats {
    if (ev.* != .custom or ev.custom.vtable != &WarpPdaCpuCtx.VTABLE) return null;
    const ctx: *const WarpPdaCpuCtx = @ptrCast(@alignCast(ev.custom.ctx));
    return ctx.mask_cache.stats();
}

/// Computes the deterministic WarpPDA state key for a `WarpPdaCpuCtx`-backed evaluator.
pub fn warpPdaCpuStateKey(ev: *const grammar_worker.AnyGrammarEvaluator) ?u64 {
    if (ev.* != .custom or ev.custom.vtable != &WarpPdaCpuCtx.VTABLE) return null;
    return WarpPdaCpuCtx.stateKeyFn(ev.custom.ctx);
}

/// RAII guard pinning a compiled `WarpPdaTable` on `slot_id` and releasing both
/// GPU slot state (`enable=0`) and the refcounted `CompiledSchemaHandle` on `deinit()`.
pub const WarpPdaSlotGuard = struct {
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    handle: ?grammar_pda.CompiledSchemaHandle,
    owns_handle: bool = true,
    active: bool = false,

    pub fn deinit(self: *WarpPdaSlotGuard) void {
        if (self.active) {
            unbindSlotWarpPda(self.lib, self.eng, self.slot_id);
            self.active = false;
        }
        if (self.handle) |h| {
            if (self.owns_handle) h.release();
            self.handle = null;
        }
    }
};

/// Compiles `response_format` (`json_schema`/`json_object`) or `tool_choice` via
/// `CompiledSchemaCache`, pins `CompiledSchemaHandle`, uploads the contiguous 346,304 B
/// `[WarpPdaTable | token_trans_cls[202048]]` wire payload via
/// `glimmer_wave8_set_slot_warp_pda(eng, slot, ptr, 346304, 1)`,
/// and returns an RAII `WarpPdaSlotGuard` that clears (`enable=0`) & releases on `deinit()`.
/// ZERO prompt mutation and ZERO per-request copy!
pub fn bindSlotWarpPda(
    runtime: *Wave8Runtime,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    req: WarpPdaCompileRequest,
) (grammar_pda.CompileError || Wave8Error)!WarpPdaSlotGuard {
    const owns_handle = (req != .precompiled);
    const handle = try runtime.compileWarpPda(req);
    errdefer if (owns_handle) handle.release();

    const rc = bindCompiledHandleToSlot(runtime, lib, eng, slot_id, handle);
    if (rc != cabi.GLIMMER_W8_OK) {
        return error.WarpPdaBindFailed;
    }

    return .{
        .lib = lib,
        .eng = eng,
        .slot_id = slot_id,
        .handle = handle,
        .owns_handle = owns_handle,
        .active = true,
    };
}

pub const SlotPenaltiesLogprobsResult = struct {
    penalties_bound: bool = false,
    logprobs_bound: bool = false,
    penalties_rc: i32 = cabi.GLIMMER_W8_OK,
    logprobs_rc: i32 = cabi.GLIMMER_W8_OK,
};

/// Applies GPU-native penalties (`repeat_penalty`, `presence_penalty`, `frequency_penalty`,
/// `logit_bias`) and GPU `top_logprobs` capture to `slot_id`, reporting exact C-ABI status codes!
pub fn applySlotPenaltiesAndLogprobs(
    runtime: ?*Wave8Runtime,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    sampling: *const api_v2.SamplingControlsV2,
) SlotPenaltiesLogprobsResult {
    var out = SlotPenaltiesLogprobsResult{};

    const needs_wave8_penalties = (sampling.presence_penalty != 0.0 or
        sampling.frequency_penalty != 0.0 or
        sampling.n_logit_bias > 0);
    if (lib.glimmer_wave8_set_slot_penalties) |set_pen| {
        if (!sampling.isPenaltyNeutral()) {
            const gpu_cfg = toCabiPenaltyConfig(sampling.toGpuSlotPenaltyConfig(0, 0, 0, 0));
            const n_bias: i32 = @intCast(sampling.n_logit_bias);
            const tids_ptr: ?[*]const i32 = if (n_bias > 0) &sampling.logit_bias_tokens else null;
            const vals_ptr: ?[*]const f32 = if (n_bias > 0) &sampling.logit_bias_vals else null;
            const rc = set_pen(eng, slot_id, &gpu_cfg, tids_ptr, vals_ptr, n_bias);
            out.penalties_rc = rc;
            if (rc == cabi.GLIMMER_W8_OK) {
                out.penalties_bound = true;
                if (runtime) |rt| _ = rt.penalties_binds_total.fetchAdd(1, .monotonic);
            }
        } else {
            _ = set_pen(eng, slot_id, null, null, null, 0);
        }
    } else if (needs_wave8_penalties) {
        out.penalties_rc = cabi.GLIMMER_W8_ERR_UNSUPPORTED;
    }

    if (lib.glimmer_wave8_set_slot_logprobs) |set_lp| {
        if (sampling.logprobs) {
            // Note: top_k == 0 disables GPU capture in glimmer_wave8_cabi.h!
            // When `logprobs: true` with `top_logprobs: 0`, request top_k=1 on GPU so
            // `chosen_token_id` + `chosen_logprob` are materialized while JSON emits top_logprobs=[].
            const gpu_top_k: i32 = @max(
                @as(i32, 1),
                @min(@as(i32, cabi.GLIMMER_W8_MAX_TOP_LOGPROBS), @as(i32, sampling.top_logprobs)),
            );
            const rc = set_lp(eng, slot_id, gpu_top_k);
            out.logprobs_rc = rc;
            if (rc == cabi.GLIMMER_W8_OK) {
                out.logprobs_bound = true;
                if (runtime) |rt| _ = rt.logprobs_requests_total.fetchAdd(1, .monotonic);
            }
        } else {
            _ = set_lp(eng, slot_id, 0);
        }
    } else if (sampling.logprobs) {
        out.logprobs_rc = cabi.GLIMMER_W8_ERR_UNSUPPORTED;
    }

    return out;
}

/// Clears GPU penalties and disables GPU top_logprobs capture for `slot_id`.
pub fn unbindSlotPenaltiesAndLogprobs(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
) void {
    if (lib.glimmer_wave8_set_slot_penalties) |set_pen| {
        _ = set_pen(eng, slot_id, null, null, null, 0);
    }
    if (lib.glimmer_wave8_set_slot_logprobs) |set_lp| {
        _ = set_lp(eng, slot_id, 0);
    }
}

/// RAII guard binding GPU penalties / `logit_bias` and `top_logprobs` on `slot_id`,
/// clearing both cleanly on `deinit()`.
pub const SlotPenaltiesLogprobsGuard = struct {
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    penalties_bound: bool = false,
    logprobs_bound: bool = false,

    pub fn deinit(self: *SlotPenaltiesLogprobsGuard) void {
        if (self.penalties_bound) {
            if (self.lib.glimmer_wave8_set_slot_penalties) |set_pen| {
                _ = set_pen(self.eng, self.slot_id, null, null, null, 0);
            }
            self.penalties_bound = false;
        }
        if (self.logprobs_bound) {
            if (self.lib.glimmer_wave8_set_slot_logprobs) |set_lp| {
                _ = set_lp(self.eng, self.slot_id, 0);
            }
            self.logprobs_bound = false;
        }
    }
};

pub fn bindSlotPenaltiesAndLogprobs(
    runtime: ?*Wave8Runtime,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    sampling: *const api_v2.SamplingControlsV2,
) SlotPenaltiesLogprobsGuard {
    const res = applySlotPenaltiesAndLogprobs(runtime, lib, eng, slot_id, sampling);
    return .{
        .lib = lib,
        .eng = eng,
        .slot_id = slot_id,
        .penalties_bound = res.penalties_bound,
        .logprobs_bound = res.logprobs_bound,
    };
}

/// Drains materialized 168-byte GPU top_logprobs records for `slot_id` into `out_buf`.
/// Returns total number of drained records.
pub fn drainSlotTopLogprobs(
    allocator: std.mem.Allocator,
    lib: *const cabi.GlimmerCabi,
    eng: *const anyopaque,
    slot_id: i32,
    out_buf: *LogprobsPacketBuffer,
) usize {
    const get_lp = lib.glimmer_wave8_get_slot_top_logprobs orelse return 0;
    var tmp: [64]cabi.GlimmerWave8TopLogprobsResult = undefined;
    var total: usize = 0;
    // Bounded drain loop (max 32 chunks = 2048 packets per step to avoid runaway on broken mocks)
    var iter: usize = 0;
    while (iter < 32) : (iter += 1) {
        const n = get_lp(eng, slot_id, &tmp, @intCast(tmp.len));
        if (n <= 0) break;
        const n_u: usize = @min(@as(usize, @intCast(n)), tmp.len);
        out_buf.pushCabiSlice(allocator, tmp[0..n_u]);
        total += n_u;
        if (n_u < tmp.len) break;
    }
    return total;
}

// =============================================================================
// Wave 9 Track 7 Cold-Prose Effort Hint (Inverted [F5-3]: NEVER shrink to K*=7!)
// =============================================================================

pub const AdaptiveKStarHint = struct {
    effort_level: i32,
    k_hint: i32,
};

/// Maps reasoning effort strings into CUDA C-ABI parameters (Wave 9 Track 7):
///   - `"none"` / `"off"` / `"disabled"` -> `(GLIMMER_EFFORT_NONE, 0)` (NEVER `k_hint=7`!
///     Runs full trained `block_size=16` DFlash-2 and widens into `OmniTrie-64` at `0.000000 KL`!)
///   - `"minimal"` / `"low"`             -> `(GLIMMER_EFFORT_LOW, 0)`
///   - `"medium"`                        -> `(GLIMMER_EFFORT_MEDIUM, 0)`
///   - `"high"`                          -> `(GLIMMER_EFFORT_HIGH, 0)`
///   - `"xhigh"` / `"max"`               -> `(GLIMMER_EFFORT_XHIGH, 0)`
pub fn resolveAdaptiveKStarHint(effort_str: []const u8, adaptive_k_enabled: bool) AdaptiveKStarHint {
    if (!adaptive_k_enabled) {
        return .{ .effort_level = cabi.GLIMMER_EFFORT_MEDIUM, .k_hint = 0 };
    }
    const trimmed = std.mem.trim(u8, effort_str, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(trimmed, "none") or
        std.ascii.eqlIgnoreCase(trimmed, "off") or
        std.ascii.eqlIgnoreCase(trimmed, "disabled"))
    {
        return .{
            .effort_level = cabi.GLIMMER_EFFORT_NONE,
            .k_hint = ADAPTIVE_K_STAR_COLD_PROSE, // 0: full trained block_size=16 + OmniTrie-64 widen!
        };
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "minimal") or std.ascii.eqlIgnoreCase(trimmed, "low")) {
        return .{ .effort_level = cabi.GLIMMER_EFFORT_LOW, .k_hint = 0 };
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "medium")) {
        return .{ .effort_level = cabi.GLIMMER_EFFORT_MEDIUM, .k_hint = 0 };
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "high")) {
        return .{ .effort_level = cabi.GLIMMER_EFFORT_HIGH, .k_hint = 0 };
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "xhigh") or std.ascii.eqlIgnoreCase(trimmed, "max")) {
        return .{ .effort_level = cabi.GLIMMER_EFFORT_XHIGH, .k_hint = 0 };
    }
    return .{ .effort_level = cabi.GLIMMER_EFFORT_MEDIUM, .k_hint = 0 };
}

/// Applies per-slot effort / draft-K hint for `slot_id` directly from `effort_str`.
pub fn applyAdaptiveKStarHint(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    effort_str: []const u8,
) i32 {
    const h = resolveAdaptiveKStarHint(effort_str, true);
    return applySlotDraftKHint(null, lib, eng, slot_id, h.effort_level, h.k_hint);
}

pub fn applySlotDraftKHint(
    runtime: ?*Wave8Runtime,
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
    effort_level: i32,
    k_hint: i32,
) i32 {
    if (runtime) |rt| {
        if (!rt.adaptiveKStarEnabled()) return cabi.GLIMMER_W8_OK;
    }
    const set_hint = lib.glimmer_wave8_set_slot_draft_k_hint orelse return cabi.GLIMMER_W8_OK;
    const rc = set_hint(eng, slot_id, effort_level, k_hint);
    if (rc == cabi.GLIMMER_W8_OK and (k_hint > 0 or effort_level == cabi.GLIMMER_EFFORT_NONE)) {
        if (runtime) |rt| _ = rt.adaptive_k_star_hints_total.fetchAdd(1, .monotonic);
    }
    return rc;
}

/// Restores auto draft K* (`k_hint = 0`) on slot release so stale `K*=7` never leaks across requests.
pub fn clearAdaptiveKStarHint(
    lib: *const cabi.GlimmerCabi,
    eng: *anyopaque,
    slot_id: i32,
) void {
    if (lib.glimmer_wave8_set_slot_draft_k_hint) |set_hint| {
        _ = set_hint(eng, slot_id, cabi.GLIMMER_EFFORT_MEDIUM, 0);
    }
}

// =============================================================================
// Wave 8 Telemetry Export: `/health` JSON & `/metrics` Prometheus
// =============================================================================

/// Plain-value snapshot safe to pass from `ServerState.collectHealthSnapshot()`
/// to HTTP formatting threads with ZERO off-GPU-thread CUDA calls!
pub const Wave8HealthSnapshot = struct {
    cabi_supported: bool = false,
    configured_flags: u64 = 0,
    active_flags: u64 = 0,
    telemetry_valid: bool = false,
    telemetry: cabi.GlimmerWave8Telemetry = .{},
    schema_cache_entries: usize = 0,
    schema_cache_hits: u64 = 0,
    schema_cache_misses: u64 = 0,
    response_store_entries: usize = 0,
    response_store_lookups: u64 = 0,
    response_store_hits: u64 = 0,
    warp_pda_binds_total: u64 = 0,
    penalties_binds_total: u64 = 0,
    logprobs_requests_total: u64 = 0,
    responses_requests_total: u64 = 0,
    adaptive_k_star_hints_total: u64 = 0,
    preclassify_ms: f64 = 0.0,
};

pub fn buildHealthSnapshot(
    cached_tel: cabi.GlimmerWave8Telemetry,
    cached_valid: bool,
    runtime: ?*Wave8Runtime,
) Wave8HealthSnapshot {
    var snap = Wave8HealthSnapshot{
        .telemetry = cached_tel,
        .telemetry_valid = cached_valid,
    };
    if (runtime) |rt| {
        snap.cabi_supported = rt.cabi_supported;
        snap.configured_flags = rt.configured_flags;
        snap.active_flags = if (cached_valid and cached_tel.active_flags != 0)
            cached_tel.active_flags
        else
            rt.active_flags;
        snap.preclassify_ms = rt.preclassify_ms;
        const sc = rt.schemaCacheStats();
        snap.schema_cache_entries = sc.entries;
        snap.schema_cache_hits = sc.hits;
        snap.schema_cache_misses = sc.misses;
        const rs = rt.responseStoreStats();
        snap.response_store_entries = rs.entries;
        snap.response_store_lookups = rs.lookups;
        snap.response_store_hits = rs.hits;
        snap.warp_pda_binds_total = rt.warp_pda_binds_total.load(.monotonic);
        snap.penalties_binds_total = rt.penalties_binds_total.load(.monotonic);
        snap.logprobs_requests_total = rt.logprobs_requests_total.load(.monotonic);
        snap.responses_requests_total = rt.responses_requests_total.load(.monotonic);
        snap.adaptive_k_star_hints_total = rt.adaptive_k_star_hints_total.load(.monotonic);
    } else if (cached_valid) {
        snap.active_flags = cached_tel.active_flags;
    }
    return snap;
}

/// Hard Dual-Port Firewall runtime telemetry verifier for Wave 11 (:8085 vs :8086).
/// Returns `true` if a lossless server EVER reports any non-zero Wave 11 / Superluminal state!
pub fn checkWave11FirewallViolation(
    lossless_enforced: bool,
    active_flags: u64,
    w11_tel: cabi.GlimmerWave11Telemetry,
) bool {
    if (!lossless_enforced) return false;
    if ((active_flags & cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0) return true;
    if (w11_tel.exl3_layers_active != 0) return true;
    if (w11_tel.tq2_storage_active != 0) return true;
    if (w11_tel.pool_resident_pages != 0) return true;
    if (!std.math.isFinite(w11_tel.unsafe_excess_total) or w11_tel.unsafe_excess_total != 0.0) return true;
    return false;
}

/// Plain-value Wave 11 telemetry snapshot for `/health` JSON (zeroed on `:8085`).
pub const Wave11HealthSnapshot = struct {
    cabi_supported: bool = false,
    mflash_enabled: bool = false,
    telemetry_valid: bool = false,
    telemetry: cabi.GlimmerWave11Telemetry = .{},
};

/// Writes `"wave11":{...}` JSON fragment (without leading comma) from a thread-safe snapshot.
pub fn writeWave11HealthJsonFromSnapshot(writer: anytype, snap: Wave11HealthSnapshot) !void {
    const t = snap.telemetry;
    try writer.print(
        "\"wave11\":{{" ++
            "\"cabi_supported\":{s}," ++
            "\"mflash_enabled\":{s}," ++
            "\"telemetry_valid\":{s}," ++
            "\"mflash_hbm_hits\":{d}," ++
            "\"mflash_hbm_misses\":{d}," ++
            "\"mflash_prefetch_issued\":{d}," ++
            "\"mflash_prefetch_useful\":{d}," ++
            "\"mflash_late_miss_stalls\":{d}," ++
            "\"ssd_4k_reads\":{d}," ++
            "\"ssd_4k_writes\":{d}," ++
            "\"tq2_pass2_fallbacks\":{d}," ++
            "\"io_crc_errors\":{d}," ++
            "\"ssd_read_amp_ratio\":{d:.3}," ++
            "\"avg_nvme_read_us\":{d:.2}," ++
            "\"unsafe_excess_total\":{d:.6}," ++
            "\"exl3_layers_active\":{d}," ++
            "\"tq2_storage_active\":{d}," ++
            "\"io_backend_mode\":{d}," ++
            "\"pool_resident_pages\":{d}" ++
            "}}",
        .{
            if (snap.cabi_supported) "true" else "false",
            if (snap.mflash_enabled) "true" else "false",
            if (snap.telemetry_valid) "true" else "false",
            t.mflash_hbm_hits,
            t.mflash_hbm_misses,
            t.mflash_prefetch_issued,
            t.mflash_prefetch_useful,
            t.mflash_late_miss_stalls,
            t.ssd_4k_reads,
            t.ssd_4k_writes,
            t.tq2_pass2_fallbacks,
            t.io_crc_errors,
            sanitizeF64(t.ssd_read_amp_ratio),
            sanitizeF64(t.avg_nvme_read_us),
            sanitizeF64(t.unsafe_excess_total),
            t.exl3_layers_active,
            t.tq2_storage_active,
            t.io_backend_mode,
            t.pool_resident_pages,
        },
    );
}

/// Writes `"wave8":{...}` JSON fragment (without leading comma) from a thread-safe snapshot.
pub fn writeWave8HealthJsonFromSnapshot(writer: anytype, snap: Wave8HealthSnapshot) !void {
    const t = snap.telemetry;
    try writer.print(
        "\"wave8\":{{" ++
            "\"cabi_supported\":{s}," ++
            "\"configured_flags\":\"0x{x:0>16}\"," ++
            "\"active_flags\":\"0x{x:0>16}\"," ++
            "\"active_flags_u64\":{d}," ++
            "\"telemetry_valid\":{s}," ++
            "\"streamk_gemm_dispatches\":{d}," ++
            "\"pdl_attn_dispatches\":{d}," ++
            "\"lm_unified_dispatches\":{d}," ++
            "\"warp_pda_spliced_tokens\":{d}," ++
            "\"warp_pda_masked_steps\":{d}," ++
            "\"adaptive_k_star_overrides\":{d}," ++
            "\"tree64_omnitrie_steps\":{d}," ++
            "\"chunked_batch_steps\":{d}," ++
            "\"gpu_penalty_steps\":{d}," ++
            "\"top_logprobs_tokens\":{d}," ++
            "\"mmap_brain_loads\":{d}," ++
            "\"super_thought_gate_triggers\":{d}," ++
            "\"super_turboquant_certified\":{d},",
        .{
            if (snap.cabi_supported) "true" else "false",
            snap.configured_flags,
            snap.active_flags,
            snap.active_flags,
            if (snap.telemetry_valid) "true" else "false",
            t.streamk_gemm_dispatches,
            t.pdl_attn_dispatches,
            t.lm_unified_dispatches,
            t.warp_pda_spliced_tokens,
            t.warp_pda_masked_steps,
            t.adaptive_k_star_overrides,
            t.tree64_omnitrie_steps,
            t.chunked_batch_steps,
            t.gpu_penalty_steps,
            t.top_logprobs_tokens,
            t.mmap_brain_loads,
            t.super_thought_gate_triggers,
            t.super_turboquant_certified,
        },
    );
    try writer.print(
        "\"unsafe_excess_total\":{d:.6}," ++
            "\"sm_count\":{d}," ++
            "\"active_k_star_slot0\":{d}," ++
            "\"schema_cache_entries\":{d}," ++
            "\"schema_cache_hits\":{d}," ++
            "\"schema_cache_misses\":{d}," ++
            "\"response_store_entries\":{d}," ++
            "\"response_store_lookups\":{d}," ++
            "\"response_store_hits\":{d}," ++
            "\"warp_pda_binds_total\":{d}," ++
            "\"penalties_binds_total\":{d}," ++
            "\"logprobs_requests_total\":{d}," ++
            "\"responses_requests_total\":{d}," ++
            "\"adaptive_k_star_hints_total\":{d}," ++
            "\"preclassify_ms\":{d:.2}" ++
            "}}",
        .{
            sanitizeF64(t.unsafe_excess_total),
            t.sm_count,
            t.active_k_star_slot0,
            snap.schema_cache_entries,
            snap.schema_cache_hits,
            snap.schema_cache_misses,
            snap.response_store_entries,
            snap.response_store_lookups,
            snap.response_store_hits,
            snap.warp_pda_binds_total,
            snap.penalties_binds_total,
            snap.logprobs_requests_total,
            snap.responses_requests_total,
            snap.adaptive_k_star_hints_total,
            sanitizeF64(snap.preclassify_ms),
        },
    );
}

/// Queries `glimmer_wave8_get_telemetry` directly (when `lib`/`eng` are provided)
/// and writes `"wave8":{...}` JSON fragment.
pub fn writeWave8HealthJson(
    writer: anytype,
    lib: ?*const cabi.GlimmerCabi,
    eng: ?*const anyopaque,
    runtime: ?*Wave8Runtime,
) !void {
    var tel: cabi.GlimmerWave8Telemetry = .{};
    var tel_valid = false;
    if (lib != null and eng != null) {
        if (lib.?.glimmer_wave8_get_telemetry) |get_w8| {
            if (get_w8(eng.?, &tel) == cabi.GLIMMER_W8_OK) {
                tel_valid = true;
            }
        }
    }
    const snap = buildHealthSnapshot(tel, tel_valid, runtime);
    try writeWave8HealthJsonFromSnapshot(writer, snap);
}

/// Writes `neutr_wave8_*` Prometheus gauges and counters from a thread-safe snapshot.
pub fn writeWave8MetricsPromFromSnapshot(writer: anytype, snap: Wave8HealthSnapshot) !void {
    const t = snap.telemetry;
    try writer.print(
        "# TYPE neutr_wave8_cabi_supported gauge\nneutr_wave8_cabi_supported {d}\n" ++
            "# TYPE neutr_wave8_active_flags gauge\nneutr_wave8_active_flags {d}\n" ++
            "# TYPE neutr_wave8_streamk_gemm_dispatches counter\nneutr_wave8_streamk_gemm_dispatches {d}\n" ++
            "# TYPE neutr_wave8_pdl_attn_dispatches counter\nneutr_wave8_pdl_attn_dispatches {d}\n" ++
            "# TYPE neutr_wave8_lm_unified_dispatches counter\nneutr_wave8_lm_unified_dispatches {d}\n" ++
            "# TYPE neutr_wave8_warp_pda_spliced_tokens counter\nneutr_wave8_warp_pda_spliced_tokens {d}\n" ++
            "# TYPE neutr_wave8_warp_pda_masked_steps counter\nneutr_wave8_warp_pda_masked_steps {d}\n" ++
            "# TYPE neutr_wave8_adaptive_k_star_overrides counter\nneutr_wave8_adaptive_k_star_overrides {d}\n" ++
            "# TYPE neutr_wave8_tree64_omnitrie_steps counter\nneutr_wave8_tree64_omnitrie_steps {d}\n" ++
            "# TYPE neutr_wave8_chunked_batch_steps counter\nneutr_wave8_chunked_batch_steps {d}\n" ++
            "# TYPE neutr_wave8_gpu_penalty_steps counter\nneutr_wave8_gpu_penalty_steps {d}\n" ++
            "# TYPE neutr_wave8_top_logprobs_tokens counter\nneutr_wave8_top_logprobs_tokens {d}\n" ++
            "# TYPE neutr_wave8_mmap_brain_loads counter\nneutr_wave8_mmap_brain_loads {d}\n" ++
            "# TYPE neutr_wave8_super_thought_gate_triggers counter\nneutr_wave8_super_thought_gate_triggers {d}\n" ++
            "# TYPE neutr_wave8_super_turboquant_certified counter\nneutr_wave8_super_turboquant_certified {d}\n" ++
            "# TYPE neutr_wave8_unsafe_excess_total gauge\nneutr_wave8_unsafe_excess_total {d:.6}\n" ++
            "# TYPE neutr_wave8_sm_count gauge\nneutr_wave8_sm_count {d}\n" ++
            "# TYPE neutr_wave8_active_k_star_slot0 gauge\nneutr_wave8_active_k_star_slot0 {d}\n" ++
            "# TYPE neutr_wave8_schema_cache_entries gauge\nneutr_wave8_schema_cache_entries {d}\n" ++
            "# TYPE neutr_wave8_schema_cache_hits counter\nneutr_wave8_schema_cache_hits {d}\n" ++
            "# TYPE neutr_wave8_schema_cache_misses counter\nneutr_wave8_schema_cache_misses {d}\n" ++
            "# TYPE neutr_wave8_response_store_entries gauge\nneutr_wave8_response_store_entries {d}\n" ++
            "# TYPE neutr_wave8_response_store_hits counter\nneutr_wave8_response_store_hits {d}\n" ++
            "# TYPE neutr_wave8_warp_pda_binds_total counter\nneutr_wave8_warp_pda_binds_total {d}\n" ++
            "# TYPE neutr_wave8_penalties_binds_total counter\nneutr_wave8_penalties_binds_total {d}\n" ++
            "# TYPE neutr_wave8_logprobs_requests_total counter\nneutr_wave8_logprobs_requests_total {d}\n" ++
            "# TYPE neutr_wave8_responses_requests_total counter\nneutr_wave8_responses_requests_total {d}\n" ++
            "# TYPE neutr_wave8_adaptive_k_star_hints_total counter\nneutr_wave8_adaptive_k_star_hints_total {d}\n",
        .{
            @as(u8, if (snap.cabi_supported) 1 else 0),
            snap.active_flags,
            t.streamk_gemm_dispatches,
            t.pdl_attn_dispatches,
            t.lm_unified_dispatches,
            t.warp_pda_spliced_tokens,
            t.warp_pda_masked_steps,
            t.adaptive_k_star_overrides,
            t.tree64_omnitrie_steps,
            t.chunked_batch_steps,
            t.gpu_penalty_steps,
            t.top_logprobs_tokens,
            t.mmap_brain_loads,
            t.super_thought_gate_triggers,
            t.super_turboquant_certified,
            sanitizeF64(t.unsafe_excess_total),
            t.sm_count,
            t.active_k_star_slot0,
            snap.schema_cache_entries,
            snap.schema_cache_hits,
            snap.schema_cache_misses,
            snap.response_store_entries,
            snap.response_store_hits,
            snap.warp_pda_binds_total,
            snap.penalties_binds_total,
            snap.logprobs_requests_total,
            snap.responses_requests_total,
            snap.adaptive_k_star_hints_total,
        },
    );
}

/// Queries `glimmer_wave8_get_telemetry` directly (when `lib`/`eng` are provided)
/// and writes `neutr_wave8_*` Prometheus gauges/counters.
pub fn writeWave8MetricsProm(
    writer: anytype,
    lib: ?*const cabi.GlimmerCabi,
    eng: ?*const anyopaque,
    runtime: ?*Wave8Runtime,
) !void {
    var tel: cabi.GlimmerWave8Telemetry = .{};
    var tel_valid = false;
    if (lib != null and eng != null) {
        if (lib.?.glimmer_wave8_get_telemetry) |get_w8| {
            if (get_w8(eng.?, &tel) == cabi.GLIMMER_W8_OK) {
                tel_valid = true;
            }
        }
    }
    const snap = buildHealthSnapshot(tel, tel_valid, runtime);
    try writeWave8MetricsPromFromSnapshot(writer, snap);
}

// =============================================================================
// Comprehensive CPU-Only Unit Tests (0 Leaks, Mock C-ABI, Full Contract!)
// =============================================================================

const MockWave8Engine = struct {
    hyperdrive_mode: i32 = cabi.GLIMMER_HYPERDRIVE_SAFE,
    flags: u64 = 0,
    set_flags_calls: usize = 0,

    warp_pda_bind_calls: usize = 0,
    warp_pda_unbind_calls: usize = 0,
    warp_pda_last_slot: i32 = -1,
    warp_pda_last_bytes: u32 = 0,
    warp_pda_last_ptr: ?*const anyopaque = null,
    warp_pda_active: bool = false,

    penalties_bind_calls: usize = 0,
    penalties_clear_calls: usize = 0,
    last_penalty_cfg: cabi.GlimmerWave8SlotPenaltyConfig = .{},
    last_n_bias: i32 = 0,
    last_bias_tid0: i32 = -1,
    last_bias_val0: f32 = 0.0,

    logprobs_set_calls: usize = 0,
    last_logprobs_top_k: i32 = -1,
    queued_logprobs: [4]cabi.GlimmerWave8TopLogprobsResult = undefined,
    queued_logprobs_len: usize = 0,
    queued_logprobs_pos: usize = 0,

    k_hint_calls: usize = 0,
    last_effort_level: i32 = -1,
    last_k_hint: i32 = -1,

    telemetry: cabi.GlimmerWave8Telemetry = .{
        .active_flags = cabi.GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS,
        .streamk_gemm_dispatches = 1234,
        .pdl_attn_dispatches = 5678,
        .lm_unified_dispatches = 910,
        .warp_pda_spliced_tokens = 42,
        .warp_pda_masked_steps = 17,
        .adaptive_k_star_overrides = 3,
        .gpu_penalty_steps = 25,
        .top_logprobs_tokens = 12,
        .unsafe_excess_total = 0.0,
        .sm_count = 48,
        .active_k_star_slot0 = 7,
    },

    fn setFlags(raw: *anyopaque, flags: u64) callconv(.c) i32 {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.set_flags_calls += 1;
        if ((flags & cabi.GLIMMER_W8_SUPERLUMINAL_MASK) != 0 and self.hyperdrive_mode < 2) {
            return cabi.GLIMMER_W8_ERR_SUPER_DENIED;
        }
        self.flags = flags;
        self.telemetry.active_flags = flags;
        return cabi.GLIMMER_W8_OK;
    }

    fn getFlags(raw: *const anyopaque) callconv(.c) u64 {
        const self: *const @This() = @ptrCast(@alignCast(raw));
        return self.flags;
    }

    fn setSlotWarpPda(raw: *anyopaque, slot_id: i32, ptr: ?*const anyopaque, table_bytes: u32, enable: i32) callconv(.c) i32 {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.warp_pda_last_slot = slot_id;
        if (enable != 0) {
            if (ptr == null or table_bytes != cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES) {
                return cabi.GLIMMER_W8_ERR_INVALID;
            }
            self.warp_pda_bind_calls += 1;
            self.warp_pda_last_bytes = table_bytes;
            self.warp_pda_last_ptr = ptr;
            self.warp_pda_active = true;
        } else {
            self.warp_pda_unbind_calls += 1;
            self.warp_pda_active = false;
        }
        return cabi.GLIMMER_W8_OK;
    }

    fn setSlotPenalties(
        raw: *anyopaque,
        _: i32,
        cfg: ?*const cabi.GlimmerWave8SlotPenaltyConfig,
        bias_tids: ?[*]const i32,
        bias_vals: ?[*]const f32,
        n_bias: i32,
    ) callconv(.c) i32 {
        const self: *@This() = @ptrCast(@alignCast(raw));
        if (cfg) |c| {
            self.penalties_bind_calls += 1;
            self.last_penalty_cfg = c.*;
            self.last_n_bias = n_bias;
            if (n_bias > 0 and bias_tids != null and bias_vals != null) {
                self.last_bias_tid0 = bias_tids.?[0];
                self.last_bias_val0 = bias_vals.?[0];
            }
        } else {
            self.penalties_clear_calls += 1;
            self.last_n_bias = 0;
        }
        return cabi.GLIMMER_W8_OK;
    }

    fn setSlotLogprobs(raw: *anyopaque, _: i32, top_k: i32) callconv(.c) i32 {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.logprobs_set_calls += 1;
        self.last_logprobs_top_k = top_k;
        return cabi.GLIMMER_W8_OK;
    }

    fn getSlotTopLogprobs(
        raw: *const anyopaque,
        _: i32,
        out_buf: [*]cabi.GlimmerWave8TopLogprobsResult,
        max_records: i32,
    ) callconv(.c) i32 {
        const self: *@This() = @ptrCast(@alignCast(@constCast(raw)));
        if (max_records <= 0 or self.queued_logprobs_pos >= self.queued_logprobs_len) return 0;
        const avail = self.queued_logprobs_len - self.queued_logprobs_pos;
        const take: usize = @min(avail, @as(usize, @intCast(max_records)));
        for (0..take) |i| {
            out_buf[i] = self.queued_logprobs[self.queued_logprobs_pos + i];
        }
        self.queued_logprobs_pos += take;
        return @intCast(take);
    }

    fn setSlotDraftKHint(raw: *anyopaque, _: i32, effort_level: i32, k_hint: i32) callconv(.c) i32 {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.k_hint_calls += 1;
        self.last_effort_level = effort_level;
        self.last_k_hint = k_hint;
        self.telemetry.active_k_star_slot0 = if (k_hint > 0) k_hint else 15;
        return cabi.GLIMMER_W8_OK;
    }

    fn getTelemetry(raw: *const anyopaque, out: *cabi.GlimmerWave8Telemetry) callconv(.c) i32 {
        const self: *const @This() = @ptrCast(@alignCast(raw));
        out.* = self.telemetry;
        return cabi.GLIMMER_W8_OK;
    }

    fn makeMockCabi(with_wave8: bool) cabi.GlimmerCabi {
        var lib: cabi.GlimmerCabi = undefined;
        @memset(std.mem.asBytes(&lib), 0);
        if (with_wave8) {
            lib.glimmer_wave8_set_flags = setFlags;
            lib.glimmer_wave8_get_flags = getFlags;
            lib.glimmer_wave8_set_slot_warp_pda = setSlotWarpPda;
            lib.glimmer_wave8_set_slot_penalties = setSlotPenalties;
            lib.glimmer_wave8_set_slot_logprobs = setSlotLogprobs;
            lib.glimmer_wave8_get_slot_top_logprobs = getSlotTopLogprobs;
            lib.glimmer_wave8_set_slot_draft_k_hint = setSlotDraftKHint;
            lib.glimmer_wave8_get_telemetry = getTelemetry;
        }
        return lib;
    }
};

fn buildSyntheticAsciiTokenizer(alloc: std.mem.Allocator) !tok_mod.Tokenizer {
    var tj = std.ArrayList(u8).init(alloc);
    defer tj.deinit();
    const tw = tj.writer();
    try tw.writeAll("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    var first = true;
    // Map all printable ASCII + whitespace (0x09, 0x0A, 0x0D, 0x20..0x7E) into single-char tokens
    var id: usize = 0;
    for (0..128) |ch| {
        const b: u8 = @intCast(ch);
        if (!first) try tw.writeByte(',');
        first = false;
        // Byte-level GPT-2 encoding for space (0x20 -> Ġ), newline (0x0A -> Ċ), tab (0x09 -> ĉ), cr (0x0D -> č)
        if (b == ' ') {
            try tw.print("\"\xC4\xA0\":{d}", .{id});
        } else if (b == '\n') {
            try tw.print("\"\xC4\x8A\":{d}", .{id});
        } else if (b == '\t') {
            try tw.print("\"\xC4\x89\":{d}", .{id});
        } else if (b == '\r') {
            try tw.print("\"\xC4\x8D\":{d}", .{id});
        } else if (b >= 0x21 and b <= 0x7E) {
            try std.json.stringify(&[_]u8{b}, .{}, tw);
            try tw.print(":{d}", .{id});
        } else {
            try tw.print("\"__ctrl_{d}__\":{d}", .{ ch, id });
        }
        id += 1;
    }
    const extra_toks = [_][]const u8{
        "true", "false", "null", "\":", "\",", "\"}", "{\"", "[]", "{}",
    };
    for (extra_toks) |et| {
        try tw.writeByte(',');
        try std.json.stringify(et, .{}, tw);
        try tw.print(":{d}", .{id});
        id += 1;
    }
    try tw.writeAll("},\"merges\":[]},\"added_tokens\":[]}");
    return tok_mod.Tokenizer.loadFromSlice(alloc, tj.items);
}

test "glimmer_wave8_bridge: 1. C-ABI struct sizes, offsets & cross-module binary parity" {
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(cabi.GlimmerWave8TopLogprobsResult));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(cabi.GlimmerWave8TopLogprobsResult));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(cabi.GlimmerWave8TopLogprobsResult, "top_token_ids"));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(cabi.GlimmerWave8TopLogprobsResult, "top_logprobs"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(cabi.GlimmerWave8SlotPenaltyConfig));
    try std.testing.expectEqual(@as(usize, 16), @alignOf(cabi.GlimmerWave8SlotPenaltyConfig));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(cabi.GlimmerWave8SlotPenaltyConfig, "max_hist_capacity"));

    try std.testing.expectEqual(@as(usize, 128), @sizeOf(cabi.GlimmerWave8Telemetry));
    try std.testing.expectEqual(@as(usize, 112), @offsetOf(cabi.GlimmerWave8Telemetry, "unsafe_excess_total"));
    try std.testing.expectEqual(@as(usize, 124), @offsetOf(cabi.GlimmerWave8Telemetry, "active_k_star_slot0"));

    try std.testing.expectEqual(@as(usize, 144_256), @sizeOf(grammar_pda.WarpPdaTable));
}

test "glimmer_wave8_bridge: 2. STRICT LOSSLESS FIREWALL rejects superluminal flags unless hyperdrive==superluminal" {
    // Default lossless config -> WAVE9_DEFAULT_LOSSLESS_FLAGS (0xFF: includes OmniTrie-64 + Chunked-B64, 0 superluminal bits!)
    const def_flags = try resolveWave8Flags(.{ .hyperdrive_tier = .lossless });
    try std.testing.expectEqual(WAVE9_DEFAULT_LOSSLESS_FLAGS, def_flags);
    try std.testing.expect((def_flags & cabi.GLIMMER_W8_FLAG_TREE64_OMNITRIE) != 0);
    try std.testing.expect((def_flags & cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64) != 0);
    try std.testing.expectEqual(@as(u64, 0), def_flags & cabi.GLIMMER_W8_SUPERLUMINAL_MASK);

    // Lossless CLI disable toggles (`--no-wave8-tree64`, `--no-wave8-chunked-b64`, etc.) work cleanly on :8085
    const toggled_off = try resolveWave8Flags(.{
        .hyperdrive_tier = .lossless,
        .no_streamk = true,
        .no_pdl = true,
        .no_adaptive_k = true,
        .no_tree64 = true,
        .no_chunked_b64 = true,
    });
    try std.testing.expectEqual(@as(u64, 0), toggled_off & cabi.GLIMMER_W8_FLAG_STREAMK_GEMM);
    try std.testing.expectEqual(@as(u64, 0), toggled_off & cabi.GLIMMER_W8_FLAG_PDL_ATTN);
    try std.testing.expectEqual(@as(u64, 0), toggled_off & cabi.GLIMMER_W8_FLAG_ADAPTIVE_K_STAR);
    try std.testing.expectEqual(@as(u64, 0), toggled_off & cabi.GLIMMER_W8_FLAG_TREE64_OMNITRIE);
    try std.testing.expectEqual(@as(u64, 0), toggled_off & cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64);

    // Explicit opt-in toggles still layer cleanly on top of explicit base `--wave8-flags 0xCF`
    const toggled_on = try resolveWave8Flags(.{
        .hyperdrive_tier = .lossless,
        .explicit_flags = cabi.GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS,
        .tree64 = true,
        .chunked_b64 = true,
    });
    try std.testing.expect((toggled_on & cabi.GLIMMER_W8_FLAG_TREE64_OMNITRIE) != 0);
    try std.testing.expect((toggled_on & cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64) != 0);

    // Every superluminal bit MUST be rejected on .lossless, .warp, and .singularity!
    for ([_]hyperdrive.Tier{ .lossless, .warp, .singularity }) |tier| {
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .turboquant = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .lexhash = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .thought_gate = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .explicit_flags = cabi.GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS | cabi.GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE,
        }));
    }

    // Even on .superluminal, deterministic=true forbids superluminal flags!
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .deterministic = true,
        .thought_gate = true,
    }));

    // Permitted on .superluminal (:8086)!
    const super_flags = try resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .turboquant = true,
        .lexhash = true,
        .thought_gate = true,
    });
    try std.testing.expect((super_flags & cabi.GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV) != 0);
    try std.testing.expect((super_flags & cabi.GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA) != 0);
    try std.testing.expect((super_flags & cabi.GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE) != 0);

    // Flag parser (hex & dec) + unknown bit rejection
    try std.testing.expectEqual(@as(u64, 0xCF), try parseWave8FlagsValue("0xCF"));
    try std.testing.expectEqual(@as(u64, 207), try parseWave8FlagsValue("207"));
    try std.testing.expectError(error.InvalidWave8Flags, parseWave8FlagsValue("0x"));
    try std.testing.expectError(error.InvalidWave8Flags, parseWave8FlagsValue("not_a_number"));
    try std.testing.expectError(error.InvalidWave8Flags, resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .explicit_flags = 1 << 40,
    }));
    // Wave 11 (:8086 ONLY) flags (bits 19..23): HARD-REJECTED on lossless/warp/singularity/deterministic/no_graphs!
    for ([_]hyperdrive.Tier{ .lossless, .warp, .singularity }) |tier| {
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .mflash_kv = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .mflash_lookahead = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .mflash_exl3 = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .mflash_tq2_storage = true,
        }));
        try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .explicit_flags = WAVE9_DEFAULT_LOSSLESS_FLAGS | cabi.GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K,
        }));
    }
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .deterministic = true,
        .mflash_kv = true,
    }));
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .no_graphs = true,
        .mflash_kv = true,
    }));

    // Permitted opt-in on .superluminal (:8086)!
    const w11_super = try resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .mflash_kv = true,
        .mflash_lookahead = true,
        .mflash_async_io = true,
        .mflash_exl3 = true,
        .mflash_tq2_storage = true,
    });
    try std.testing.expectEqual(cabi.GLIMMER_W11_ALL_SUPER_FLAGS, w11_super & cabi.GLIMMER_W11_ALL_SUPER_FLAGS);

    // Bit 8 (GLIMMER_W8_FLAG_ASYNC_GRAMMAR) is strictly lossless (:8085-safe); undefined bit 9 and bit 24 are rejected.
    const ag_flags = try resolveWave8Flags(.{
        .hyperdrive_tier = .lossless,
        .deterministic = true,
        .async_grammar = true,
    });
    try std.testing.expect((ag_flags & GLIMMER_W8_FLAG_ASYNC_GRAMMAR) != 0);
    try std.testing.expectEqual(@as(u64, 0), ag_flags & cabi.GLIMMER_W8_SUPERLUMINAL_MASK);

    const ag_explicit = try resolveWave8Flags(.{
        .hyperdrive_tier = .lossless,
        .explicit_flags = GLIMMER_W8_FLAG_ASYNC_GRAMMAR,
    });
    try std.testing.expectEqual(GLIMMER_W8_FLAG_ASYNC_GRAMMAR, ag_explicit);

    try std.testing.expectError(error.InvalidWave8Flags, resolveWave8Flags(.{
        .hyperdrive_tier = .lossless,
        .explicit_flags = 1 << 9,
    }));
    try std.testing.expectError(error.InvalidWave8Flags, resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .explicit_flags = 1 << 24,
    }));
}

test "glimmer_wave8_bridge: 3. Wave 9 Track 7 cold-prose effort=none passes (EFFORT_NONE, 0) — NEVER K*=7 shrink!" {
    var eng = MockWave8Engine{};
    const lib = MockWave8Engine.makeMockCabi(true);

    // effort=none -> (GLIMMER_EFFORT_NONE, 0): NEVER shrinks DFlash-2 to k_hint=7!
    // Signals cold-prose mode to CUDA so DFlash-2 runs full block_size=16 + widens to OmniTrie-64!
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, applyAdaptiveKStarHint(&lib, @ptrCast(&eng), 0, "none"));
    try std.testing.expectEqual(cabi.GLIMMER_EFFORT_NONE, eng.last_effort_level);
    try std.testing.expectEqual(@as(i32, 0), eng.last_k_hint);
    try std.testing.expectEqual(@as(i32, 15), eng.telemetry.active_k_star_slot0);

    // off / disabled also map cleanly to (GLIMMER_EFFORT_NONE, 0)
    for ([_][]const u8{ "none", "off", "disabled" }) |s| {
        const h = resolveAdaptiveKStarHint(s, true);
        try std.testing.expectEqual(cabi.GLIMMER_EFFORT_NONE, h.effort_level);
        try std.testing.expectEqual(@as(i32, 0), h.k_hint);
    }

    // low / medium / high / xhigh -> (effort_code, 0)
    const cases = [_]struct { s: []const u8, code: i32 }{
        .{ .s = "low", .code = cabi.GLIMMER_EFFORT_LOW },
        .{ .s = "medium", .code = cabi.GLIMMER_EFFORT_MEDIUM },
        .{ .s = "high", .code = cabi.GLIMMER_EFFORT_HIGH },
        .{ .s = "xhigh", .code = cabi.GLIMMER_EFFORT_XHIGH },
    };
    for (cases) |c| {
        try std.testing.expectEqual(cabi.GLIMMER_W8_OK, applyAdaptiveKStarHint(&lib, @ptrCast(&eng), 0, c.s));
        try std.testing.expectEqual(c.code, eng.last_effort_level);
        try std.testing.expectEqual(@as(i32, 0), eng.last_k_hint);
    }

    // Disabled adaptive_k flag forces neutral (GLIMMER_EFFORT_MEDIUM, 0) AND applySlotDraftKHint is a no-op!
    const h_dis = resolveAdaptiveKStarHint("none", false);
    try std.testing.expectEqual(cabi.GLIMMER_EFFORT_MEDIUM, h_dis.effort_level);
    try std.testing.expectEqual(@as(i32, 0), h_dis.k_hint);

    {
        const alloc = std.testing.allocator;
        var tok = try buildSyntheticAsciiTokenizer(alloc);
        defer tok.deinit();
        var eng_no_ak = MockWave8Engine{};
        const rt_no_ak = try initWave8ForEngineWithTokenizer(
            alloc,
            &lib,
            @ptrCast(&eng_no_ak),
            .{ .no_adaptive_k = true },
            &tok,
            null,
        );
        defer rt_no_ak.deinit();
        try std.testing.expect(!rt_no_ak.adaptiveKStarEnabled());
        try std.testing.expectEqual(
            cabi.GLIMMER_W8_OK,
            applySlotDraftKHint(rt_no_ak, &lib, @ptrCast(&eng_no_ak), 0, cabi.GLIMMER_EFFORT_NONE, 0),
        );
        try std.testing.expectEqual(@as(usize, 0), eng_no_ak.k_hint_calls);
    }

    // Clear restores auto medium (k_hint == 0)
    clearAdaptiveKStarHint(&lib, @ptrCast(&eng), 0);
    try std.testing.expectEqual(cabi.GLIMMER_EFFORT_MEDIUM, eng.last_effort_level);
    try std.testing.expectEqual(@as(i32, 0), eng.last_k_hint);
}

test "glimmer_wave8_bridge: 4. WarpPDA RAII bind/unbind (144,256B), Penalties + Logprobs drain, Health JSON & Metrics Prom" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticAsciiTokenizer(alloc);
    defer tok.deinit();

    var eng = MockWave8Engine{};
    const lib = MockWave8Engine.makeMockCabi(true);

    // Backward-compatibility check: older .so lacking Wave 8 symbols still inits cleanly!
    {
        const old_lib = MockWave8Engine.makeMockCabi(false);
        const old_rt = try initWave8ForEngineWithTokenizer(alloc, &old_lib, @ptrCast(&eng), .{}, &tok, null);
        defer old_rt.deinit();
        try std.testing.expect(!old_rt.cabi_supported);
        try std.testing.expectEqual(@as(u64, 0), old_rt.active_flags);
    }

    // Full Wave 8/9 runtime init
    const rt = try initWave8ForEngineWithTokenizer(alloc, &lib, @ptrCast(&eng), .{}, &tok, null);
    defer rt.deinit();
    try std.testing.expect(rt.cabi_supported);
    try std.testing.expectEqual(WAVE9_DEFAULT_LOSSLESS_FLAGS, rt.active_flags);
    try std.testing.expectEqual(@as(usize, 1), eng.set_flags_calls);

    // 4A. RAII WarpPDA bind/unbind with JSON schema (contiguous 346,304 B [WarpPdaTable | token_trans_cls]!)
    const schema_json = "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}";
    {
        var guard = try bindSlotWarpPda(rt, &lib, @ptrCast(&eng), 2, .{ .json_schema = schema_json });
        defer guard.deinit();
        try std.testing.expect(eng.warp_pda_active);
        try std.testing.expectEqual(@as(usize, 1), eng.warp_pda_bind_calls);
        try std.testing.expectEqual(@as(i32, 2), eng.warp_pda_last_slot);
        try std.testing.expectEqual(@as(u32, 346_304), eng.warp_pda_last_bytes);
        try std.testing.expect(eng.warp_pda_last_ptr != null);
    }
    try std.testing.expect(!eng.warp_pda_active);
    try std.testing.expectEqual(@as(usize, 1), eng.warp_pda_unbind_calls);

    // Second compile hits SHA-256 cache!
    {
        var guard2 = try bindSlotWarpPda(rt, &lib, @ptrCast(&eng), 2, .{ .json_schema = schema_json });
        defer guard2.deinit();
        try std.testing.expectEqual(@as(u64, 1), rt.schemaCacheStats().hits);
    }

    // 4B. RAII Penalties + Logprobs bind/drain/unbind (including logprobs:true + top_logprobs:0 -> GPU top_k=1!)
    var sc = api_v2.SamplingControlsV2{
        .repeat_penalty = 1.15,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.25,
        .n_logit_bias = 1,
        .logprobs = true,
        .top_logprobs = 0, // Must pass top_k=1 to GPU so chosen_logprob is captured!
    };
    sc.logit_bias_tokens[0] = 65;
    sc.logit_bias_vals[0] = -10.0;

    eng.queued_logprobs[0] = .{
        .chosen_token_id = 65,
        .chosen_logprob = -0.125,
    };
    eng.queued_logprobs[0].top_token_ids[0] = 65;
    eng.queued_logprobs[0].top_logprobs[0] = -0.125;
    eng.queued_logprobs_len = 1;
    eng.queued_logprobs_pos = 0;

    const lp_buf = try LogprobsPacketBuffer.create(alloc);
    defer lp_buf.destroy(alloc);
    {
        var pg = bindSlotPenaltiesAndLogprobs(rt, &lib, @ptrCast(&eng), 0, &sc);
        defer pg.deinit();
        try std.testing.expect(pg.penalties_bound);
        try std.testing.expect(pg.logprobs_bound);
        try std.testing.expectEqual(@as(i32, 1), eng.last_logprobs_top_k);
        try std.testing.expectEqual(@as(i32, 1), eng.last_n_bias);
        try std.testing.expectEqual(@as(i32, 65), eng.last_bias_tid0);
        try std.testing.expectApproxEqAbs(@as(f32, -10.0), eng.last_bias_val0, 1e-6);

        const drained = drainSlotTopLogprobs(alloc, &lib, @ptrCast(&eng), 0, lp_buf);
        try std.testing.expectEqual(@as(usize, 1), drained);
        const pkt = lp_buf.popNext().?;
        try std.testing.expectEqual(@as(i32, 65), pkt.chosen_token_id);
        try std.testing.expectApproxEqAbs(@as(f32, -0.125), pkt.chosen_logprob, 1e-6);
    }
    try std.testing.expectEqual(@as(i32, 0), eng.last_logprobs_top_k);
    try std.testing.expectEqual(@as(usize, 1), eng.penalties_clear_calls);

    // 4C. /health JSON fragment parses cleanly with exact Wave 8 fields
    var hbuf = std.ArrayList(u8).init(alloc);
    defer hbuf.deinit();
    try hbuf.append('{');
    try writeWave8HealthJson(hbuf.writer(), &lib, @ptrCast(&eng), rt);
    try hbuf.append('}');

    var hp = try std.json.parseFromSlice(std.json.Value, alloc, hbuf.items, .{});
    defer hp.deinit();
    const w8o = hp.value.object.get("wave8").?.object;
    try std.testing.expect(w8o.get("cabi_supported").?.bool);
    try std.testing.expect(w8o.get("telemetry_valid").?.bool);
    try std.testing.expectEqual(@as(i64, 1234), w8o.get("streamk_gemm_dispatches").?.integer);
    try std.testing.expectEqual(@as(i64, 48), w8o.get("sm_count").?.integer);
    try std.testing.expectEqual(@as(i64, 7), w8o.get("active_k_star_slot0").?.integer);
    try std.testing.expectEqual(@as(i64, 2), w8o.get("warp_pda_binds_total").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), w8o.get("unsafe_excess_total").?.float, 1e-9);

    // 4D. /metrics Prometheus output includes neutr_wave8_* gauges and counters
    var mbuf = std.ArrayList(u8).init(alloc);
    defer mbuf.deinit();
    try writeWave8MetricsProm(mbuf.writer(), &lib, @ptrCast(&eng), rt);
    try std.testing.expect(std.mem.indexOf(u8, mbuf.items, "neutr_wave8_cabi_supported 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, mbuf.items, "neutr_wave8_streamk_gemm_dispatches 1234\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, mbuf.items, "neutr_wave8_active_k_star_slot0 7\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, mbuf.items, "neutr_wave8_unsafe_excess_total 0.000000\n") != null);

    // 4E. Response history LRU store works without leaks
    try rt.recordResponseHistory("resp_abc", "[{\"role\":\"user\",\"content\":\"hi\"}]");
    const got_hist = (try rt.lookupResponseHistoryAlloc(alloc, "resp_abc")).?;
    defer alloc.free(got_hist);
    try std.testing.expectEqualStrings("[{\"role\":\"user\",\"content\":\"hi\"}]", got_hist);
}

test "glimmer_wave8_bridge: 5. extractChatResponseFormat validates text, json_object, json_schema & rejects invalid" {
    const alloc = std.testing.allocator;

    // text -> .none
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"text\"}", .{});
        defer p.deinit();
        var rf = try extractChatResponseFormat(alloc, p.value);
        defer rf.deinit(alloc);
        try std.testing.expect(rf == .none);
    }
    // json_object -> .json_object
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"json_object\"}", .{});
        defer p.deinit();
        var rf = try extractChatResponseFormat(alloc, p.value);
        defer rf.deinit(alloc);
        try std.testing.expect(rf == .json_object);
    }
    // OpenAI json_schema nested wrapper extracts ONLY schema object
    {
        var p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}}}",
            .{},
        );
        defer p.deinit();
        var rf = try extractChatResponseFormat(alloc, p.value);
        defer rf.deinit(alloc);
        try std.testing.expect(rf == .json_schema);
        try std.testing.expect(std.mem.indexOf(u8, rf.json_schema, "\"name\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, rf.json_schema, "\"integer\"") != null);
    }
    // Invalid type or missing schema -> error.InvalidResponseFormat
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"xml_magic\"}", .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidResponseFormat, extractChatResponseFormat(alloc, p.value));
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"missing\"}}", .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidResponseFormat, extractChatResponseFormat(alloc, p.value));
    }
}

test "glimmer_wave8_bridge: 6. Audit P0-2, P1-2, P1-3, P1-7, P2-1 regression checks" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticAsciiTokenizer(alloc);
    defer tok.deinit();

    // P2-1: `no_graphs == true` forbids superluminal Wave 8 flags even with `--hyperdrive superluminal`!
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, resolveWave8Flags(.{
        .hyperdrive_tier = .superluminal,
        .no_graphs = true,
        .thought_gate = true,
    }));

    // P0-2: Older .so (null Wave 8 symbols) reports all capabilities disabled & returns GLIMMER_W8_ERR_UNSUPPORTED
    {
        var eng = MockWave8Engine{};
        const old_lib = MockWave8Engine.makeMockCabi(false);
        const old_rt = try initWave8ForEngineWithTokenizer(alloc, &old_lib, @ptrCast(&eng), .{}, &tok, null);
        defer old_rt.deinit();
        try std.testing.expect(!old_rt.cabi_supported);
        try std.testing.expect(!old_rt.warpPdaEnabled());
        try std.testing.expect(!old_rt.adaptiveKStarEnabled());
        try std.testing.expect(!old_rt.gpuPenaltiesEnabled());
        try std.testing.expect(!old_rt.gpuLogprobsEnabled());

        const handle = try old_rt.compileWarpPda(.json_object);
        defer handle.release();
        try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_UNSUPPORTED, bindCompiledHandleToSlot(old_rt, &old_lib, @ptrCast(&eng), 0, handle));
    }

    // P1-2: If engine's `glimmer_wave8_get_flags` leaks a superluminal bit on lossless server, init fails closed!
    {
        const LeakyEng = struct {
            fn setFlags(_: *anyopaque, _: u64) callconv(.c) i32 {
                return cabi.GLIMMER_W8_OK;
            }
            fn getFlags(_: *const anyopaque) callconv(.c) u64 {
                return cabi.GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS | cabi.GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV;
            }
        };
        var dummy: u8 = 0;
        var leaky_lib = MockWave8Engine.makeMockCabi(true);
        leaky_lib.glimmer_wave8_set_flags = LeakyEng.setFlags;
        leaky_lib.glimmer_wave8_get_flags = LeakyEng.getFlags;
        try std.testing.expectError(
            error.SuperluminalFlagOnLosslessServer,
            initWave8ForEngineWithTokenizer(alloc, &leaky_lib, @ptrCast(&dummy), .{ .hyperdrive_tier = .lossless }, &tok, null),
        );
    }

    // P1-3: Synchronized atomic `recordResponseChainAndHistory` enforces total RAM cap & evicts BOTH maps in sync!
    {
        var eng = MockWave8Engine{};
        const lib = MockWave8Engine.makeMockCabi(true);
        const rt = try initWave8ForEngineWithTokenizer(alloc, &lib, @ptrCast(&eng), .{
            .response_store_capacity = 8,
            .max_history_entry_bytes = 64,
            .max_history_total_bytes = 100,
        }, &tok, null);
        defer rt.deinit();

        const pfx = [_]u8{1} ** 16;
        const tier = [_]u8{2} ** 32;
        const msg60 = "012345678901234567890123456789012345678901234567890123456789"; // 60 B
        try rt.recordResponseChainAndHistory("resp_1", "m", 1, pfx, tier, 10, 0, 5, 100, null, msg60);
        try std.testing.expectEqual(@as(usize, 60), rt.historyBytesUsed());
        // Adding second 60 B entry exceeds 100 B total cap -> MUST evict resp_1 from BOTH history_map AND response_store!
        try rt.recordResponseChainAndHistory("resp_2", "m", 2, pfx, tier, 10, 0, 5, 101, null, msg60);
        try std.testing.expect(rt.historyBytesUsed() <= 100);
        try std.testing.expect((try rt.lookupResponseHistoryAlloc(alloc, "resp_1")) == null);
        try std.testing.expect((try rt.response_store.lookup(alloc, "resp_1")) == null);
        const h2 = (try rt.lookupResponseHistoryAlloc(alloc, "resp_2")).?;
        defer alloc.free(h2);
        try std.testing.expectEqualStrings(msg60, h2);
        // Oversized entry (> 64 B per-entry cap) MUST be skipped atomically from BOTH maps!
        const msg80 = "01234567890123456789012345678901234567890123456789012345678901234567890123456789";
        try rt.recordResponseChainAndHistory("resp_big", "m", 3, pfx, tier, 10, 0, 5, 102, null, msg80);
        try std.testing.expect((try rt.lookupResponseHistoryAlloc(alloc, "resp_big")) == null);
        try std.testing.expect((try rt.response_store.lookup(alloc, "resp_big")) == null);
    }

    // P1-7: Oversized schema (> MAX_SCHEMA_JSON_BYTES) aborted inside extractChatResponseFormat!
    {
        var huge = std.ArrayList(u8).init(alloc);
        defer huge.deinit();
        try huge.appendSlice("{\"type\":\"json_schema\",\"schema\":{\"type\":\"object\",\"description\":\"");
        try huge.appendNTimes('x', grammar_pda.MAX_SCHEMA_JSON_BYTES + 128);
        try huge.appendSlice("\"}}");
        var p = try std.json.parseFromSlice(std.json.Value, alloc, huge.items, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidResponseFormat, extractChatResponseFormat(alloc, p.value));
    }
}

test "7. CUDA P0-1: 346,304 B contiguous [WarpPdaTable | token_trans_cls[202048]] multi-token JSON Schema wire parity" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticAsciiTokenizer(alloc);
    defer tok.deinit();

    var eng = MockWave8Engine{};
    const lib = MockWave8Engine.makeMockCabi(true);
    const rt = try initWave8ForEngineWithTokenizer(alloc, &lib, @ptrCast(&eng), .{}, &tok, null);
    defer rt.deinit();

    // Real multi-token-class JSON Schema exercising string, integer, boolean, and enum!
    const multi_class_schema =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "name": {"type": "string"},
        \\    "count": {"type": "integer"},
        \\    "active": {"type": "boolean"},
        \\    "status": {"type": "string", "enum": ["ok", "fail", "pending"]}
        \\  },
        \\  "required": ["name", "count", "active", "status"]
        \\}
    ;

    var guard = try bindSlotWarpPda(rt, &lib, @ptrCast(&eng), 1, .{ .json_schema = multi_class_schema });
    defer guard.deinit();

    // 1. Exact wire byte size: 346,304 B (144,256 B table + 202,048 B token_trans_cls)
    try std.testing.expectEqual(cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, eng.warp_pda_last_bytes);
    try std.testing.expectEqual(@as(u32, 346_304), eng.warp_pda_last_bytes);

    // 2. Zero per-request copy: passed pointer aliases the refcounted CompiledWarpPda wire_payload directly!
    const schema = guard.handle.?.ptr();
    const wire_raw: [*]const u8 = @ptrCast(eng.warp_pda_last_ptr.?);
    try std.testing.expectEqual(@intFromPtr(schema.wirePayloadPtr()), @intFromPtr(wire_raw));
    try std.testing.expectEqual(@intFromPtr(schema.table), @intFromPtr(wire_raw));
    try std.testing.expectEqual(@intFromPtr(schema.table) + cabi.GLIMMER_W8_WARP_PDA_TABLE_BYTES, @intFromPtr(schema.token_trans_cls.ptr));

    // 3. Bytes [0 .. 144,256] match WarpPdaTable byte-for-byte
    const wire_slice = wire_raw[0..cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES];
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(schema.table), wire_slice[0..cabi.GLIMMER_W8_WARP_PDA_TABLE_BYTES]);

    // 4. Bytes [144,256 .. 346,304] match schema.token_trans_cls byte-for-byte!
    const wire_cls = wire_slice[cabi.GLIMMER_W8_WARP_PDA_TABLE_BYTES..cabi.GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES];
    try std.testing.expectEqual(@as(usize, 202_048), wire_cls.len);
    try std.testing.expectEqualSlices(u8, schema.token_trans_cls[0..202_048], wire_cls);

    // 5. Verify genuine multi-token classes exist (>1 token in string/digit classes) in both table & wire tail!
    var multi_tok_classes: usize = 0;
    for (1..grammar_pda.MAX_TRANS_CLASSES) |c| {
        if (schema.table.cls_tok_count[c] > 1) multi_tok_classes += 1;
    }
    try std.testing.expect(multi_tok_classes >= 2);
    // Verify printable ASCII string/digit tokens map to non-zero transition classes in wire_cls!
    try std.testing.expect(wire_cls['a'] != 0);
    try std.testing.expect(wire_cls['5'] != 0);
}

test "8. Wave8Runtime ATEM allowed_tools required_subset & auto_subset compilation + cache reuse" {
    const alloc = std.testing.allocator;
    const pieces = [_][]const u8{
        "{",          "}",            "[",            "]",             ":",
        ",",          "\"",           "0",            "-",             ".",
        "true",       "false",        "null",         "{\"",           "\":\"",
        "\":{\"",     "\":",          ",\"",          "\",",           "\",\"",
        "\"}",        "\":[",         "\"]",          "<",             "</",
        ">",          "=\"",          "\">",          "atem",          "call",
        " name",      "\n",           "function",     "_calls",        "invoke",
        "parameter",  "alpha",        "beta",         "gamma",         "x",
    };
    const is_sp = [_]bool{false} ** pieces.len;
    var pre = try grammar_pda.VocabPreclassifier.initFromDecodedSlices(alloc, &pieces, &is_sp);
    defer pre.deinit();

    var eng = MockWave8Engine{};
    const lib = MockWave8Engine.makeMockCabi(true);
    const rt = try alloc.create(Wave8Runtime);
    rt.* = .{
        .allocator = alloc,
        .vocab_pre = pre,
        .schema_cache = grammar_pda.CompiledSchemaCache.init(alloc, 16),
        .response_store = api_v2.ResponseChainStore.init(alloc, 16),
        .history_capacity = 16,
        .configured_flags = WAVE9_DEFAULT_LOSSLESS_FLAGS,
        .active_flags = WAVE9_DEFAULT_LOSSLESS_FLAGS,
        .cabi_supported = true,
        .warp_pda_cabi_available = true,
    };
    // Ownership of `pre` transferred into `rt.vocab_pre`; prevent double-free by not calling `pre.deinit()` directly.
    defer {
        rt.vocab_pre = null;
        rt.deinit();
    }

    const tj =
        \\[{"type":"function","function":{"name":"alpha","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"beta","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"gamma","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}]
    ;

    const sub_ab = [_][]const u8{ "alpha", "beta" };
    const sub_ba = [_][]const u8{ "beta", "alpha" };
    try std.testing.expect(isForcedAtemToolChoice(.{ .required_subset = &sub_ab }));
    try std.testing.expect(!isForcedAtemToolChoice(.{ .auto_subset = &sub_ab }));
    try std.testing.expect(!isForcedAtemToolChoice(.{ .auto_subset = &.{} }));

    {
        var g1 = try bindSlotWarpPda(rt, &lib, @ptrCast(&eng), 0, .{
            .atem_tools = .{ .tools_json = tj, .tool_choice = .{ .auto_subset = &sub_ab }, .format = .atem_function_calls_xml },
        });
        defer g1.deinit();
        try std.testing.expectEqual(@as(u32, 346_304), eng.warp_pda_last_bytes);
    }
    {
        var g2 = try bindSlotWarpPda(rt, &lib, @ptrCast(&eng), 0, .{
            .atem_tools = .{ .tools_json = tj, .tool_choice = .{ .auto_subset = &sub_ba }, .format = .atem_function_calls_xml },
        });
        defer g2.deinit();
        try std.testing.expectEqual(@as(u64, 1), rt.schemaCacheStats().hits);
    }
    {
        var g3 = try bindSlotWarpPda(rt, &lib, @ptrCast(&eng), 0, .{
            .atem_tools = .{ .tools_json = tj, .tool_choice = .{ .required_subset = &sub_ab }, .format = .atem_function_calls_xml },
        });
        defer g3.deinit();
        try std.testing.expectEqual(@as(u64, 2), rt.schemaCacheStats().misses);
    }
}

test "glimmer_wave8_bridge: 9. GLIMMER_W8_FLAG_ASYNC_GRAMMAR lossless firewall, C-ABI wrappers, and CPU WarpPDA adapter" {
    const alloc = std.testing.allocator;

    // 1. Flag bit 8 is strictly lossless and allowed across all tiers including deterministic lossless (:8085)
    try std.testing.expectEqual(@as(u64, 1 << 8), GLIMMER_W8_FLAG_ASYNC_GRAMMAR);
    try std.testing.expect((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & cabi.GLIMMER_W8_LOSSLESS_MASK) != 0);
    try std.testing.expectEqual(@as(u64, 0), GLIMMER_W8_FLAG_ASYNC_GRAMMAR & cabi.GLIMMER_W8_SUPERLUMINAL_MASK);
    for ([_]hyperdrive.Tier{ .lossless, .warp, .singularity, .superluminal }) |tier| {
        const f = try resolveWave8Flags(.{
            .hyperdrive_tier = tier,
            .deterministic = true,
            .no_graphs = true,
            .async_grammar = true,
        });
        try std.testing.expect((f & GLIMMER_W8_FLAG_ASYNC_GRAMMAR) != 0);
        try std.testing.expectEqual(@as(u64, 0), f & cabi.GLIMMER_W8_SUPERLUMINAL_MASK);
    }

    // 2. Null C-ABI symbols degrade cleanly with null / GLIMMER_W8_ERR_UNSUPPORTED
    var dummy: u8 = 0;
    const old_lib = MockWave8Engine.makeMockCabi(false);
    try std.testing.expect(getGrammarMailboxPtr(&old_lib, @ptrCast(&dummy)) == null);
    try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_UNSUPPORTED, setSlotAsyncGrammar(&old_lib, @ptrCast(&dummy), 0, 1, true));
    try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_UNSUPPORTED, moveSlotAsyncGrammar(&old_lib, @ptrCast(&dummy), 0, 2));
    var empty_stats: cabi.GlimmerAsyncGrammarStats = .{};
    try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_UNSUPPORTED, getGrammarMailboxStats(&old_lib, @ptrCast(&dummy), &empty_stats));

    // 3. Populated C-ABI wrappers round-trip slot bind, move, mailbox ptr, and stats
    const MockAgEng = struct {
        arena: [256]u8 align(64) = [_]u8{0} ** 256,
        bound_slot: i32 = -1,
        bound_gen: u64 = 0,
        bound_en: i32 = 0,
        moved_dst: i32 = -1,
        moved_src: i32 = -1,
        stats: cabi.GlimmerAsyncGrammarStats = .{
            .initialized = 1,
            .active_slots = 2,
            .max_compact_rows = 128,
            .req_epoch = 17,
            .resp_epoch = 17,
            .gpu_wait_hits = 15,
            .gpu_wait_stalls = 2,
        },

        fn getPtr(raw: ?*anyopaque, out_bytes: *u64) callconv(.c) ?*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            out_bytes.* = self.arena.len;
            return @ptrCast(&self.arena);
        }
        fn setSlot(raw: ?*anyopaque, slot_id: i32, gen: u64, en: i32) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.bound_slot = slot_id;
            self.bound_gen = gen;
            self.bound_en = en;
            return cabi.GLIMMER_W8_OK;
        }
        fn moveSlot(raw: ?*anyopaque, dst_slot: i32, src_slot: i32) callconv(.c) i32 {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.moved_dst = dst_slot;
            self.moved_src = src_slot;
            return cabi.GLIMMER_W8_OK;
        }
        fn getStats(raw: ?*const anyopaque, out: *cabi.GlimmerAsyncGrammarStats) callconv(.c) i32 {
            const self: *const @This() = @ptrCast(@alignCast(raw.?));
            out.* = self.stats;
            return cabi.GLIMMER_W8_OK;
        }
    };
    var ag_eng = MockAgEng{};
    var new_lib = MockWave8Engine.makeMockCabi(true);
    new_lib.glimmer_wave8_get_grammar_mailbox_ptr = MockAgEng.getPtr;
    new_lib.glimmer_wave8_set_slot_async_grammar = MockAgEng.setSlot;
    new_lib.glimmer_wave8_move_slot_async_grammar = MockAgEng.moveSlot;
    new_lib.glimmer_wave8_get_grammar_mailbox_stats = MockAgEng.getStats;

    const arena = getGrammarMailboxPtr(&new_lib, @ptrCast(&ag_eng)).?;
    try std.testing.expectEqual(@as(usize, 256), arena.len);
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, setSlotAsyncGrammar(&new_lib, @ptrCast(&ag_eng), 3, 42, true));
    try std.testing.expectEqual(@as(i32, 3), ag_eng.bound_slot);
    try std.testing.expectEqual(@as(u64, 42), ag_eng.bound_gen);
    try std.testing.expectEqual(@as(i32, 1), ag_eng.bound_en);
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, moveSlotAsyncGrammar(&new_lib, @ptrCast(&ag_eng), 0, 3));
    try std.testing.expectEqual(@as(i32, 0), ag_eng.moved_dst);
    try std.testing.expectEqual(@as(i32, 3), ag_eng.moved_src);
    var got_stats: cabi.GlimmerAsyncGrammarStats = .{};
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, getGrammarMailboxStats(&new_lib, @ptrCast(&ag_eng), &got_stats));
    try std.testing.expectEqual(@as(i32, 1), got_stats.initialized);
    try std.testing.expectEqual(@as(u64, 17), got_stats.req_epoch);

    // 4. CPU WarpPDA custom evaluator adapter produces valid bitmasks and advances cleanly
    var tok = try buildSyntheticAsciiTokenizer(alloc);
    defer tok.deinit();
    var mock_w8 = MockWave8Engine{};
    const rt = try initWave8ForEngineWithTokenizer(alloc, &new_lib, @ptrCast(&mock_w8), .{ .async_grammar = true }, &tok, null);
    defer rt.deinit();
    try std.testing.expect(rt.asyncGrammarEnabled());

    const schema_json = "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}";
    const handle = try rt.compileWarpPda(.{ .json_schema = schema_json });
    defer handle.release();

    const pre = &rt.vocab_pre.?;
    const eos_ids = [_]u32{136};
    var vocab = try grammar_regex.TokenVocabView.initFromFlatTable(
        alloc,
        pre.vocab_size,
        &eos_ids,
        pre.decoded_blob,
        pre.decoded_offsets,
        pre.decoded_lengths,
        pre.is_special,
    );
    defer vocab.deinit(alloc);

    var ev = try createWarpPdaCpuEvaluator(alloc, handle);
    defer ev.deinit(alloc);
    const mask_words = try alloc.alloc(u32, vocab.bitmap_words);
    defer alloc.free(mask_words);
    @memset(mask_words, 0);
    const n_allowed = try ev.custom.vtable.fill_mask_fn(ev.custom.ctx, &vocab, mask_words);
    try std.testing.expect(n_allowed >= 1);
}

test "glimmer_wave8_bridge: 10. WarpPdaCpuCtx 64-entry mask cache parity, clone/runtime sharing, and stateKeyFn" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticAsciiTokenizer(alloc);
    defer tok.deinit();

    var eng = MockWave8Engine{};
    const lib = MockWave8Engine.makeMockCabi(true);
    const rt = try initWave8ForEngineWithTokenizer(alloc, &lib, @ptrCast(&eng), .{ .async_grammar = true }, &tok, null);
    defer rt.deinit();

    // Schema with multi-token string value class so fillMaskFn exercises the mask cache
    const schema_json = "{\"type\":\"object\",\"properties\":{\"msg\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},\"required\":[\"msg\",\"n\"]}";
    const handle = try rt.compileWarpPda(.{ .json_schema = schema_json });
    defer handle.release();

    const pre = &rt.vocab_pre.?;
    const eos_ids = [_]u32{136};
    var vocab = try grammar_regex.TokenVocabView.initFromFlatTable(
        alloc,
        pre.vocab_size,
        &eos_ids,
        pre.decoded_blob,
        pre.decoded_offsets,
        pre.decoded_lengths,
        pre.is_special,
    );
    defer vocab.deinit(alloc);

    var ev1 = try createWarpPdaCpuEvaluatorCached(rt, alloc, handle);
    defer ev1.deinit(alloc);
    var ev2 = try createWarpPdaCpuEvaluatorCached(rt, alloc, handle);
    defer ev2.deinit(alloc);

    const mask_a = try alloc.alloc(u32, vocab.bitmap_words);
    defer alloc.free(mask_a);
    const mask_b = try alloc.alloc(u32, vocab.bitmap_words);
    defer alloc.free(mask_b);
    const mask_ref = try alloc.alloc(u32, vocab.bitmap_words);
    defer alloc.free(mask_ref);

    // Advance both evaluators through any forced prefix tokens until a multi-token state is reached
    // (the first fill_mask_fn with >1 valid token populates the shared runtime mask cache).
    var step_cnt: usize = 0;
    var multi_cnt: usize = 0;
    var sample_allowed_tok: i32 = -1;
    while (step_cnt < 16) : (step_cnt += 1) {
        @memset(mask_a, 0);
        const cnt = try ev1.custom.vtable.fill_mask_fn(ev1.custom.ctx, &vocab, mask_a);
        try std.testing.expect(cnt >= 1);
        var picked: i32 = -1;
        for (0..vocab.vocab_size) |tid| {
            if (grammar_regex.getMaskBit(mask_a, tid) and !vocab.isEosToken(@intCast(tid))) {
                picked = @intCast(tid);
                break;
            }
        }
        try std.testing.expect(picked >= 0);
        if (cnt > 1) {
            multi_cnt = cnt;
            sample_allowed_tok = picked;
            break;
        }
        try std.testing.expectEqual(grammar_worker.StepOutcome.advanced, try ev1.advanceCommitted(&vocab, picked));
        try std.testing.expectEqual(grammar_worker.StepOutcome.advanced, try ev2.advanceCommitted(&vocab, picked));
    }
    try std.testing.expect(multi_cnt > 1);

    // Identical states produce identical non-zero state keys via both helper and VTABLE.state_key_fn
    try std.testing.expect(ev1.custom.vtable.state_key_fn != null);
    const k1 = ev1.custom.vtable.state_key_fn.?(ev1.custom.ctx);
    const k2 = warpPdaCpuStateKey(&ev2).?;
    try std.testing.expect(k1 != 0);
    try std.testing.expectEqual(k1, k2);

    // The multi-token fill above missed once and populated the shared runtime mask cache
    const st1 = warpPdaCpuMaskCacheStats(&ev1).?;
    try std.testing.expectEqual(@as(u64, 1), st1.misses);
    try std.testing.expectEqual(@as(u64, 0), st1.hits);

    // Second request sharing `rt` hits the exact same cached mask in O(1) memcpy
    @memset(mask_b, 0);
    const cnt_b = try ev2.custom.vtable.fill_mask_fn(ev2.custom.ctx, &vocab, mask_b);
    try std.testing.expectEqual(multi_cnt, cnt_b);
    try std.testing.expectEqualSlices(u32, mask_a, mask_b);
    const st2 = warpPdaCpuMaskCacheStats(&ev2).?;
    try std.testing.expectEqual(@as(u64, 1), st2.misses);
    try std.testing.expectEqual(@as(u64, 1), st2.hits);

    // Cloned evaluator also shares the cache and hits on fillMaskFn
    const cloned_raw = try ev1.custom.vtable.clone_fn(ev1.custom.ctx, alloc);
    defer ev1.custom.vtable.deinit_fn(cloned_raw, alloc);
    @memset(mask_ref, 0);
    const cnt_clone = try ev1.custom.vtable.fill_mask_fn(cloned_raw, &vocab, mask_ref);
    try std.testing.expectEqual(multi_cnt, cnt_clone);
    try std.testing.expectEqualSlices(u32, mask_a, mask_ref);
    try std.testing.expectEqual(@as(u64, 2), warpPdaCpuMaskCacheStats(&ev1).?.hits);

    // Advancing ev2 to a different token (or closing quote if allowed) updates cursor and state key
    const close_tok: i32 = if (grammar_regex.getMaskBit(mask_a, '"')) @as(i32, '"') else sample_allowed_tok;
    try std.testing.expectEqual(grammar_worker.StepOutcome.advanced, try ev2.advanceCommitted(&vocab, close_tok));
    const k2_after = warpPdaCpuStateKey(&ev2).?;
    if (close_tok == '"') {
        try std.testing.expect(k2_after != k1);
    }
}
