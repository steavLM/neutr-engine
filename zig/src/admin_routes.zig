// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// admin_routes.zig -- Health, Models, Admin MoE Hotswap, GCPU-OS & Tokenize
// =============================================================================
// Handles `/`, `/health`, `/v1/models`, `GET/POST /v1/admin/moe_mode`,
// `/v1/sessions/{park,release}`, `/v1/branches/*`, and `POST /v1/tokenize`.
// =============================================================================

const std = @import("std");

const http_common = @import("server_http_common.zig");
const server_ctx = @import("server_ctx.zig");
const eng_mod = @import("engine.zig");
const tok_mod = @import("tokenizer.zig");
const hyperdrive = @import("hyperdrive.zig");
const json_util = @import("json_util.zig");
const agent_pb = @import("agent_park_branch.zig");
const vision_mod = @import("vision.zig");
const cabi = @import("cabi.zig");
const grace_soc = @import("grace_soc.zig");
const grammar_pda = @import("glimmer_grammar_pda.zig");
const orbital_qsa = @import("glimmer_orbital_qsa.zig");
const orbital_routes = @import("orbital_routes.zig");

const ServerCtx = server_ctx.ServerCtx;
const sendJson = server_ctx.sendJson;
const sendErrorJson = server_ctx.sendErrorJson;

pub const PHASE_AWARE_DEFAULT_THINKING_TEMP: f64 = 0.9;

pub fn writeSchedulerPriorityHealthField(w: anytype, sc: eng_mod.SchedulerPriorityStats) !void {
    try w.print(
        "\"scheduler\":{{\"interactive_active\":{d},\"background_active\":{d},\"interactive_waiting\":{d},\"background_waiting\":{d},\"reserve_interactive_slots\":{d},\"interactive_idle_window_ms\":{d},\"interactive_preemptions\":{d}}}",
        .{
            sc.interactive_active,
            sc.background_active,
            sc.interactive_waiting,
            sc.background_waiting,
            sc.reserve_interactive_slots,
            sc.interactive_idle_window_ms,
            sc.interactive_preemptions,
        },
    );
}

pub fn writeVisionHealthJson(
    w: anytype,
    loaded: bool,
    mode: eng_mod.VisionMode,
    vram_bytes: i64,
    video_max_tokens: usize,
) !void {
    const mib_div: f64 = 1024.0 * 1024.0;
    try w.print(
        "{{\"loaded\":{s},\"mode\":\"{s}\",\"vram_mib\":{d:.1},\"video\":true,\"video_max_tokens\":{d}}}",
        .{
            if (loaded) "true" else "false",
            mode.asStr(),
            @as(f64, @floatFromInt(vram_bytes)) / mib_div,
            video_max_tokens,
        },
    );
}

pub fn writeDefaultThinkingTempHealthField(w: anytype, val: ?f64) !void {
    try w.writeAll("\"default_thinking_temperature\":");
    if (val) |t| {
        if (std.math.isFinite(t)) {
            try json_util.writeCompactFloat(w, t);
            return;
        }
    }
    try w.writeAll("null");
}

pub fn writeGcpuOsHealthField(w: anytype, g: eng_mod.GcpuOsHealthStats) !void {
    const p = g.park;
    const b = g.branches;
    const cp = g.cost_planner;
    try w.print(
        "\"gcpu_os\":{{\"tool_shield_active\":{s},\"tool_shield_spoofs_blocked\":{d}," ++
            "\"park\":{{\"parked_count\":{d},\"pinned_prefix_slots\":{d},\"parks_total\":{d},\"resumes_hit\":{d},\"resumes_miss\":{d},\"tokens_saved_by_park\":{d},\"releases_explicit\":{d},\"evictions_ttl\":{d},\"evictions_quota\":{d}}}," ++
            "\"branches\":{{\"groups_created\":{d},\"active_groups\":{d},\"attached_slots\":{d},\"groups_resolved_with_winner\":{d},\"groups_cancelled\":{d},\"branches_cancelled_early\":{d},\"decode_steps_saved_est\":{d}}}," ++
            "\"cost_planner\":{{\"boot_calibrated\":{s},\"decode_buckets_measured\":{d},\"prefill_buckets_measured\":{d},\"total_decode_updates\":{d},\"total_prefill_updates\":{d},\"decode_b1_us\":{d:.1},\"decode_b8_us\":{d:.1},\"prefill_512_us\":{d:.1}}}}}",
        .{
            if (g.tool_shield_active) "true" else "false",
            g.tool_shield_spoofs_blocked,
            p.parked_count,
            p.pinned_prefix_slots,
            p.parks_total,
            p.resumes_hit,
            p.resumes_miss,
            p.tokens_saved_by_park,
            p.releases_explicit,
            p.evictions_ttl,
            p.evictions_quota,
            b.groups_created,
            b.active_groups,
            b.attached_slots,
            b.groups_resolved_with_winner,
            b.groups_cancelled,
            b.branches_cancelled_early,
            b.decode_steps_saved_est,
            if (cp.boot_calibrated) "true" else "false",
            cp.decode_buckets_measured,
            cp.prefill_buckets_measured,
            cp.total_decode_updates,
            cp.total_prefill_updates,
            cp.decode_us[0],
            cp.decode_us[3],
            cp.prefill_us[4],
        },
    );
}

pub fn writeFernDualBankHealthField(w: anytype, f: eng_mod.FernDualBankHealthStats) !void {
    const safe_eps: f64 = if (std.math.isFinite(f.halt_eps) and f.halt_eps >= 0.0) @floatCast(f.halt_eps) else 0.0;
    try w.print(
        "\"fern_dual_bank\":{{\"enabled\":{s},\"window_w\":{d},\"halt_eps\":{d:.6},\"kv_bytes_saved\":{d},\"tokens_halted\":{d},\"passes_saved\":{d}}}",
        .{
            if (f.enabled) "true" else "false",
            f.window_w,
            safe_eps,
            f.kv_bytes_saved,
            f.tokens_halted,
            f.passes_saved,
        },
    );
}

pub fn formatHealthJson(allocator: std.mem.Allocator, ctx: *ServerCtx) !struct { ok: bool, json: []u8 } {
    return formatHealthJsonEx(allocator, ctx, true);
}

pub fn formatHealthJsonEx(allocator: std.mem.Allocator, ctx: *ServerCtx, include_details: bool) !struct { ok: bool, json: []u8 } {
    const h = ctx.engine.healthSnapshot();
    const status_ok: bool = if (ctx.engine_handle) |eh| eh.health().isHealthy() else h.status_ok;
    const st_str = if (status_ok) "ok" else "degraded";
    if (!include_details) {
        const min_json = try std.fmt.allocPrint(allocator, "{{\"status\":\"{s}\"}}", .{st_str});
        return .{ .ok = status_ok, .json = min_json };
    }
    const mem = server_ctx.readProcMemInfo();
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    const w = buf.writer();

    try w.print("{{\"status\":\"{s}\",\"engine\":\"neutr-strata-zig\",\"mode\":\"{s}\",\"models\":[", .{ st_str, h.mode.asStr() });
    for (ctx.engine.cfg.served_models, 0..) |m, i| {
        if (i > 0) try w.writeByte(',');
        try std.json.stringify(m, .{}, w);
    }
    const rs = h.runtime_stats;
    const orbital_100m_on = ctx.orbital_is_lossy_tier and ctx.orbital_lazy_prefill and (ctx.orbital_session_mgr != null);
    const eff_max_context: u64 = if (orbital_100m_on) orbital_qsa.MAX_100M_TOKENS else @intCast(@max(h.max_context, 0));
    const mib_div: f64 = 1024.0 * 1024.0;
    const gib_div: f64 = 1024.0 * 1024.0 * 1024.0;
    try w.print(
        "],\"moe_mode\":\"{s}\",\"default_moe_mode\":\"{s}\",\"hotswap_supported\":{s},\"allow_request_hotswap\":{s}," ++
            "\"hotswap_cooldown_sec\":{d:.1},\"hotswap_cooldown_remaining_ms\":{d:.1},\"moe_hotswaps\":{d},\"last_hotswap_ms\":{d:.1},\"experts_vram_gib\":{d:.2}," ++
            "\"max_context\":{d},\"orig_max_pos\":{d},\"max_yarn_factor\":{d:.2},\"dynamic_yarn\":{s},\"default_max_tokens\":{d},\"default_enable_thinking\":{s},\"default_reasoning_effort\":\"{s}\",\"chat_template\":\"{s}\",\"max_slots\":{d},\"active_slots\":{d},\"prefill_chunk\":{d}," ++
            "\"prefix_cache\":{{\"entries\":{d},\"capacity\":{d},\"est_mib\":{d:.1},\"max_mib\":{d:.1},\"hits\":{d},\"misses\":{d},\"saved_tokens\":{d}}},",
        .{
            h.moe_mode.asStr(),
            h.default_moe_mode.asStr(),
            if (h.hotswap_supported) "true" else "false",
            if (h.allow_request_hotswap) "true" else "false",
            @as(f64, @floatFromInt(h.hotswap_cooldown_ms)) / 1000.0,
            h.cooldown_remaining_ms,
            h.hotswap_count,
            h.last_hotswap_ms,
            @as(f64, @floatFromInt(rs.experts_vram_bytes)) / gib_div,
            eff_max_context,
            h.orig_max_pos,
            h.max_yarn_factor,
            if (h.dynamic_yarn) "true" else "false",
            ctx.engine.cfg.default_max_tokens,
            if (ctx.engine.cfg.default_enable_thinking) "true" else "false",
            ctx.engine.cfg.default_reasoning_effort,
            ctx.chat_template.asStr(),
            h.max_slots,
            h.active_slots,
            h.prefill_chunk,
            h.prefix_cache.entries,
            h.prefix_cache.capacity,
            @as(f64, @floatFromInt(h.prefix_cache.est_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.prefix_cache.max_bytes)) / mib_div,
            h.prefix_cache.hits,
            h.prefix_cache.misses,
            h.prefix_cache.saved_tokens,
        },
    );
    const pcd = h.prefix_cache_disk;
    try w.print(
        "\"prefix_cache_disk\":{{\"enabled\":{s},\"entries\":{d},\"disk_mb\":{d:.1},\"max_gb\":{d:.2},\"hits\":{d},\"saves\":{d},\"bytes_saved\":{d},\"bytes_loaded\":{d},\"last_restore_ms\":{d:.2}}},",
        .{
            if (pcd.enabled) "true" else "false",
            pcd.entries,
            pcd.disk_mb,
            pcd.max_gb,
            pcd.hits,
            pcd.saves,
            pcd.bytes_saved,
            pcd.bytes_loaded,
            pcd.last_restore_ms,
        },
    );
    const gs = h.grace_soc;
    try w.print(
        "\"grace_soc\":{{\"suffix_enabled\":{s},\"suffix_active_slots\":{d},\"suffix_mem_mib\":{d:.1},\"suffix_lookups\":{d},\"suffix_hits\":{d},\"suffix_deep_hits_gt4k\":{d},\"suffix_tokens_proposed\":{d},\"suffix_max_match_distance\":{d}," ++
            "\"ple_prefetch_enabled\":{s},\"ple_prefetch_jobs\":{d},\"ple_prefetch_tokens\":{d},\"ple_prefetch_rows\":{d},\"ple_prefetch_bytes\":{d}}},",
        .{
            if (gs.suffix_enabled) "true" else "false",
            gs.suffix_active_slots,
            gs.suffix_mem_mib,
            gs.suffix_lookups,
            gs.suffix_hits,
            gs.suffix_deep_hits_gt4k,
            gs.suffix_tokens_proposed,
            gs.suffix_max_match_distance,
            if (gs.ple_prefetch_enabled) "true" else "false",
            gs.ple_prefetch_jobs,
            gs.ple_prefetch_tokens,
            gs.ple_prefetch_rows,
            gs.ple_prefetch_bytes,
        },
    );
    const gc = h.grace_corpus;
    try w.print(
        "\"grace_corpus\":{{\"enabled\":{s},\"is_mmap\":{s},\"tokens\":{d},\"files\":{d},\"mem_mib\":{d:.2},\"lookups\":{d},\"hits\":{d},\"tokens_proposed\":{d}}}," ++
            "\"batch_affinity_enabled\":{s},\"affinity_reorders\":{d},\"affinity_starvation_overrides\":{d},",
        .{
            if (gc.enabled) "true" else "false",
            if (gc.is_mmap) "true" else "false",
            gc.tokens,
            gc.files,
            gc.mem_mib,
            gc.lookups,
            gc.hits,
            gc.tokens_proposed,
            if (h.batch_affinity_enabled) "true" else "false",
            h.affinity_reorders,
            h.affinity_starvation_overrides,
        },
    );
    try w.print(
        "\"vmm_kv\":{{\"enabled\":{s},\"mapped_mib\":{d:.1},\"cap_mib\":{d:.1},\"warm_cap_mib\":{d:.1},\"free_cache_mib\":{d:.1},\"peak_mib\":{d:.1}}}," ++
            "\"loop_pack\":{{\"loaded\":{s},\"default_passes\":{d},\"max_passes\":{d},\"default_cd_omega\":{d:.3},\"core_start\":{d},\"core_end\":{d},\"halt_eps_enabled\":{s},\"halt_eps_by_pass\":[{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}]}},",
        .{
            if (h.vmm_kv.enabled) "true" else "false",
            @as(f64, @floatFromInt(h.vmm_kv.mapped_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.vmm_kv.cap_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.vmm_kv.warm_cap_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.vmm_kv.free_cache_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.vmm_kv.peak_bytes)) / mib_div,
            if (h.loop_pack_loaded) "true" else "false",
            h.default_loop_passes,
            h.max_loop_passes,
            h.default_loop_cd_omega,
            h.loop_core_start,
            h.loop_core_end,
            if (h.loop_halt_eps_enabled) "true" else "false",
            h.loop_halt_eps_by_pass[0],
            h.loop_halt_eps_by_pass[1],
            h.loop_halt_eps_by_pass[2],
            h.loop_halt_eps_by_pass[3],
            h.loop_halt_eps_by_pass[4],
            h.loop_halt_eps_by_pass[5],
            h.loop_halt_eps_by_pass[6],
            h.loop_halt_eps_by_pass[7],
        },
    );
    try w.print(
        "\"photon\":{{\"loaded\":{s},\"mode\":\"{s}\",\"compress_factor\":{d},\"c4_loaded\":{s},\"adaptive_r_c4\":{d:.3},\"c4_weight_mib\":{d:.2},\"threshold\":{d},\"lazy_spans\":{d},\"front_anchor\":{d},\"tail_exact\":{d},\"adaptive_r_thresh\":{d:.3},\"decode_lazy\":{s},\"vram_mib\":{d:.2}}},",
        .{
            if (h.photon_loaded) "true" else "false",
            h.photon_mode.asStr(),
            h.photon_compress_factor,
            if (h.photon_c4_loaded) "true" else "false",
            h.photon_adaptive_r_c4,
            @as(f64, @floatFromInt(h.photon_c4_weight_bytes)) / mib_div,
            h.photon_threshold,
            h.photon_lazy_spans,
            h.photon_front_anchor,
            h.photon_tail_exact,
            h.photon_adaptive_r_thresh,
            if (h.photon_decode_lazy) "true" else "false",
            @as(f64, @floatFromInt(h.photon_vram_bytes)) / mib_div,
        },
    );
    try w.writeAll("\"vision\":");
    try writeVisionHealthJson(w, h.vision_loaded, h.vision_mode, h.vision_vram_bytes, h.video_max_tokens);
    try w.writeByte(',');
    try hyperdrive.writeHealthFieldJson(w, h.hyperdrive);
    try w.writeByte(',');
    try writeSchedulerPriorityHealthField(w, h.scheduler);
    try w.writeByte(',');
    try writeGcpuOsHealthField(w, h.gcpu_os);
    try w.writeByte(',');
    try writeFernDualBankHealthField(w, h.fern_dual_bank);
    try w.writeByte(',');
    try writeDefaultThinkingTempHealthField(w, ctx.engine.cfg.default_thinking_temperature);
    try w.writeByte(',');
    {
        try w.writeAll("\"solospec\":");
        var ss_buf: [1024]u8 = undefined;
        var wrote_ss = false;
        if (ctx.engine.lib.strata_get_solospec_status) |fn_ss| {
            const n = fn_ss(ctx.engine.eng_handle, &ss_buf, @intCast(ss_buf.len));
            if (n > 0 and @as(usize, @intCast(n)) < ss_buf.len) {
                try w.writeAll(ss_buf[0..@as(usize, @intCast(n))]);
                wrote_ss = true;
            }
        }
        if (!wrote_ss) {
            try w.writeAll("{\"adapter_loaded\":false,\"litetree_dflash_enabled\":true,\"onepass_tree_ovl_enabled\":true}");
        }
        try w.writeByte(',');
    }
    if (ctx.board) |b| {
        try w.writeAll("\"agent_board\":");
        try b.writeBoardStatsJson(w);
        try w.writeByte(',');
    }
    if (orbital_100m_on) {
        const orb_st = h.orbital_stats;
        try w.print(
            "\"orbital_ring_active\":{s},\"orbital_blocks_injected_total\":{d},\"orbital_calls_total\":{d},\"orbital_evictions_total\":{d},\"orbital_rejects_total\":{d},",
            .{
                if (ctx.orbital_c2c.armed) "true" else "false",
                orb_st.orbital_blocks_injected_total,
                orb_st.orbital_calls_total,
                orb_st.orbital_evictions_total,
                orb_st.orbital_rejects_total,
            },
        );
        try orbital_routes.writeContextTiersHealthJson(
            w,
            ctx.orbital_session_mgr.?,
            @intCast(@max(h.max_context, 0)),
            0,
            ctx.kv_dtype,
            ctx.qsa_enabled,
        );
        try w.writeByte(',');
    }
    if (h.kv_codec) |kc| {
        const mode_str: []const u8 = switch (kc.mode) {
            1 => "cpu",
            2 => "gpu",
            else => "off",
        };
        try w.print(
            "\"kv_codec\":{{\"mode\":\"{s}\",\"green_ctx_active\":{s},\"codec_sms\":{d},\"encode_calls\":{d},\"decode_calls\":{d},\"raw_bytes_total\":{d},\"compressed_bytes_total\":{d},\"crc_errors\":{d}}},",
            .{
                mode_str,
                if (kc.green_ctx_active != 0) "true" else "false",
                kc.codec_sms,
                kc.encode_calls,
                kc.decode_calls,
                kc.raw_bytes_total,
                kc.compressed_bytes_total,
                kc.crc_errors,
            },
        );
    }
    if (h.async_grammar) |ag| {
        try w.print(
            "\"async_grammar\":{{\"initialized\":{s},\"active_slots\":{d},\"gpu_wait_hits\":{d},\"gpu_wait_stalls\":{d},\"gpu_timeouts\":{d},\"last_fail_closed\":{d}}},",
            .{
                if (ag.initialized != 0) "true" else "false",
                ag.active_slots,
                ag.gpu_wait_hits,
                ag.gpu_wait_stalls,
                ag.gpu_timeouts,
                ag.last_fail_closed,
            },
        );
    }
    try w.print(
        "\"ple_io\":\"{s}\",\"qsa\":{s},\"kv_dtype\":\"{s}\",\"device_loop\":{s}," ++
            "\"has_mtp\":{s},\"has_dflash2\":{s},\"has_vision\":{s},\"draft_k\":{d},\"batch_draft_k\":{d},\"adaptive_batch_draft_k\":{s},\"mtp_draft_vocab\":{d},\"tree_spec\":{d},\"suffix_lookup\":{s}," ++
            "\"spec_mode\":\"{s}\",\"adaptive_depth\":{s},\"think_guard\":{s},",
        .{
            ctx.ple_io,
            if (ctx.qsa_enabled) "true" else "false",
            ctx.kv_dtype,
            if (h.device_loop) "true" else "false",
            if (h.has_mtp) "true" else "false",
            if (ctx.has_dflash2) "true" else "false",
            if (h.vision_loaded) "true" else "false",
            h.draft_k,
            h.batch_draft_k,
            if (h.adaptive_batch_draft_k) "true" else "false",
            h.mtp_draft_vocab,
            h.tree_spec,
            if (h.suffix_lookup) "true" else "false",
            ctx.engine.cfg.spec_mode.asStr(),
            if (ctx.engine.cfg.adaptive_depth) "true" else "false",
            if (ctx.engine.cfg.think_guard_enabled) "true" else "false",
        },
    );
    try w.print(
        "\"unsafe_excess_total\":{d:.6},\"sleeping\":{s},\"sleep_level\":{d},\"sleep_on_idle_sec\":{d},\"sleep_count\":{d},\"last_sleep_ms\":{d:.2},\"last_wake_ms\":{d:.2},\"host_rss_gib\":{d:.3},\"mem_total_gib\":{d:.2},\"mem_available_gib\":{d:.2}," ++
            "\"runtime_stats\":{{\"total_vram_bytes\":{d},\"mtp_vram_bytes\":{d},\"ple_host_ram_bytes\":{d}," ++
            "\"cuda_graph_captured\":{d},\"mtp_graph_captured\":{d}," ++
            "\"spec_rounds\":{d},\"spec_drafts_offered\":{d},\"spec_drafts_accepted\":{d}," ++
            "\"spec_draft_ms\":{d:.2},\"spec_verify_ms\":{d:.2}}}}}",
        .{
            h.unsafe_excess_total,
            if (h.sleeping) "true" else "false",
            h.sleep_level,
            h.sleep_on_idle_sec,
            h.sleep_count,
            h.last_sleep_ms,
            h.last_wake_ms,
            mem.host_rss_gib,
            mem.mem_total_gib,
            mem.mem_avail_gib,
            rs.total_vram_bytes,
            rs.mtp_vram_bytes,
            rs.ple_host_ram_bytes,
            rs.cuda_graph_captured,
            rs.mtp_graph_captured,
            rs.spec_rounds,
            rs.spec_drafts_offered,
            rs.spec_drafts_accepted,
            rs.spec_draft_ms,
            rs.spec_verify_ms,
        },
    );
    return .{ .ok = status_ok, .json = try buf.toOwnedSlice() };
}

pub fn formatMetricsPrometheus(allocator: std.mem.Allocator, ctx: *ServerCtx) ![]u8 {
    const h = ctx.engine.healthSnapshot();
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    const w = buf.writer();
    try w.print(
        "# HELP neutr_gpu_sleeping Whether the GPU backend is currently in VMM sleep (1=sleeping, 0=awake)\n" ++
            "# TYPE neutr_gpu_sleeping gauge\n" ++
            "neutr_gpu_sleeping {d}\n" ++
            "# HELP neutr_gpu_sleep_level Active GPU sleep level (0=awake, 1=CPU offload, 2=discard weights)\n" ++
            "# TYPE neutr_gpu_sleep_level gauge\n" ++
            "neutr_gpu_sleep_level {d}\n" ++
            "# HELP neutr_gpu_sleep_total Total number of GPU sleep transitions\n" ++
            "# TYPE neutr_gpu_sleep_total counter\n" ++
            "neutr_gpu_sleep_total {d}\n" ++
            "# HELP neutr_gpu_last_sleep_ms Duration of the most recent GPU sleep transition in ms\n" ++
            "# TYPE neutr_gpu_last_sleep_ms gauge\n" ++
            "neutr_gpu_last_sleep_ms {d:.2}\n" ++
            "# HELP neutr_gpu_last_wake_ms Duration of the most recent GPU wake transition in ms\n" ++
            "# TYPE neutr_gpu_last_wake_ms gauge\n" ++
            "neutr_gpu_last_wake_ms {d:.2}\n" ++
            "# HELP neutr_active_slots Currently active serving slots\n" ++
            "# TYPE neutr_active_slots gauge\n" ++
            "neutr_active_slots {d}\n" ++
            "# HELP neutr_max_slots Configured maximum concurrent slots\n" ++
            "# TYPE neutr_max_slots gauge\n" ++
            "neutr_max_slots {d}\n" ++
            "# HELP neutr_prefix_cache_entries Number of cached prefix entries in RAM\n" ++
            "# TYPE neutr_prefix_cache_entries gauge\n" ++
            "neutr_prefix_cache_entries {d}\n" ++
            "# HELP neutr_prefix_cache_hits_total Total prefix cache hits\n" ++
            "# TYPE neutr_prefix_cache_hits_total counter\n" ++
            "neutr_prefix_cache_hits_total {d}\n" ++
            "# HELP neutr_prefix_cache_misses_total Total prefix cache misses\n" ++
            "# TYPE neutr_prefix_cache_misses_total counter\n" ++
            "neutr_prefix_cache_misses_total {d}\n" ++
            "# HELP neutr_prefix_cache_saved_tokens_total Total prompt tokens saved by prefix cache\n" ++
            "# TYPE neutr_prefix_cache_saved_tokens_total counter\n" ++
            "neutr_prefix_cache_saved_tokens_total {d}\n" ++
            "# HELP neutr_vmm_kv_mapped_bytes Current VMM KV mapped bytes on GPU\n" ++
            "# TYPE neutr_vmm_kv_mapped_bytes gauge\n" ++
            "neutr_vmm_kv_mapped_bytes {d}\n" ++
            "# HELP neutr_unsafe_excess_total Latched NeuTR fail-closed domain excess\n" ++
            "# TYPE neutr_unsafe_excess_total gauge\n" ++
            "neutr_unsafe_excess_total {d:.6}\n",
        .{
            @as(u8, if (h.sleeping) 1 else 0),
            h.sleep_level,
            h.sleep_count,
            h.last_sleep_ms,
            h.last_wake_ms,
            h.active_slots,
            h.max_slots,
            h.prefix_cache.entries,
            h.prefix_cache.hits,
            h.prefix_cache.misses,
            h.prefix_cache.saved_tokens,
            h.vmm_kv.mapped_bytes,
            h.unsafe_excess_total,
        },
    );
    if (h.kv_codec) |kc| {
        try w.print(
            "# HELP neutr_kv_codec_mode Active lossless KV prefix codec mode (0=off, 1=cpu, 2=gpu)\n" ++
                "# TYPE neutr_kv_codec_mode gauge\n" ++
                "neutr_kv_codec_mode {d}\n" ++
                "# HELP neutr_kv_codec_green_ctx_active Whether CUDA Green Context is active for KV codec (1=active, 0=inactive)\n" ++
                "# TYPE neutr_kv_codec_green_ctx_active gauge\n" ++
                "neutr_kv_codec_green_ctx_active {d}\n" ++
                "# HELP neutr_kv_codec_sms Configured SM partition count for KV codec\n" ++
                "# TYPE neutr_kv_codec_sms gauge\n" ++
                "neutr_kv_codec_sms {d}\n" ++
                "# HELP neutr_kv_codec_encode_calls_total Total KV prefix codec encode calls\n" ++
                "# TYPE neutr_kv_codec_encode_calls_total counter\n" ++
                "neutr_kv_codec_encode_calls_total {d}\n" ++
                "# HELP neutr_kv_codec_decode_calls_total Total KV prefix codec decode calls\n" ++
                "# TYPE neutr_kv_codec_decode_calls_total counter\n" ++
                "neutr_kv_codec_decode_calls_total {d}\n" ++
                "# HELP neutr_kv_codec_raw_bytes_total Total uncompressed KV prefix bytes processed by codec\n" ++
                "# TYPE neutr_kv_codec_raw_bytes_total counter\n" ++
                "neutr_kv_codec_raw_bytes_total {d}\n" ++
                "# HELP neutr_kv_codec_compressed_bytes_total Total compressed KV prefix bytes produced by codec\n" ++
                "# TYPE neutr_kv_codec_compressed_bytes_total counter\n" ++
                "neutr_kv_codec_compressed_bytes_total {d}\n" ++
                "# HELP neutr_kv_codec_crc_errors_total Total KV prefix codec CRC verification errors\n" ++
                "# TYPE neutr_kv_codec_crc_errors_total counter\n" ++
                "neutr_kv_codec_crc_errors_total {d}\n",
            .{
                kc.mode,
                @as(u8, if (kc.green_ctx_active != 0) 1 else 0),
                kc.codec_sms,
                kc.encode_calls,
                kc.decode_calls,
                kc.raw_bytes_total,
                kc.compressed_bytes_total,
                kc.crc_errors,
            },
        );
    }
    return buf.toOwnedSlice();
}

pub fn hashPrefixId(raw_opt: ?[]const u8) u64 {
    const raw = raw_opt orelse return 0;
    return http_common.hashPrefixTag(raw);
}

pub fn parseSleepLevelFromRequest(allocator: std.mem.Allocator, raw_target: []const u8, body_buf: []const u8) error{ InvalidSleepLevel, InvalidJsonBody }!i32 {
    var level_opt: ?i32 = null;

    if (std.mem.indexOfScalar(u8, raw_target, '?')) |qidx| {
        const qs = raw_target[qidx + 1 ..];
        var it = std.mem.splitScalar(u8, qs, '&');
        while (it.next()) |kv| {
            if (std.mem.startsWith(u8, kv, "level=")) {
                const raw_v = std.mem.trim(u8, kv["level=".len..], " \t\r\n");
                const parsed_lvl = std.fmt.parseInt(i32, raw_v, 10) catch return error.InvalidSleepLevel;
                if (parsed_lvl != 1 and parsed_lvl != 2) return error.InvalidSleepLevel;
                level_opt = parsed_lvl;
            }
        }
    }

    const trimmed_body = std.mem.trim(u8, body_buf, " \t\r\n");
    if (trimmed_body.len > 0) {
        if (!grammar_pda.validateJsonNestingDepth(trimmed_body, 32)) return error.InvalidJsonBody;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed_body, .{}) catch return error.InvalidJsonBody;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJsonBody;
        if (parsed.value.object.get("level")) |lv| {
            if (lv != .null) {
                const parsed_lvl: i32 = switch (lv) {
                    .integer => |iv| if (iv == 1 or iv == 2) @intCast(iv) else return error.InvalidSleepLevel,
                    .string => |sv| blk_s: {
                        const v = std.fmt.parseInt(i32, std.mem.trim(u8, sv, " \t\r\n"), 10) catch return error.InvalidSleepLevel;
                        if (v != 1 and v != 2) return error.InvalidSleepLevel;
                        break :blk_s v;
                    },
                    else => return error.InvalidSleepLevel,
                };
                if (level_opt) |ql| {
                    if (ql != parsed_lvl) return error.InvalidSleepLevel;
                }
                level_opt = parsed_lvl;
            }
        }
    }

    return level_opt orelse 1;
}

pub fn handleSleepPost(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    writer: anytype,
    raw_target: []const u8,
    body_buf: []const u8,
) void {
    const level = parseSleepLevelFromRequest(allocator, raw_target, body_buf) catch |err| {
        const msg = if (err == error.InvalidSleepLevel)
            "Invalid sleep level: expected 1 or 2"
        else
            "Invalid JSON body";
        sendErrorJson(allocator, writer, 400, msg, "invalid_request_error") catch {};
        return;
    };
    const res = ctx.engine.requestSleep(level) catch |err| {
        const code: u16 = switch (err) {
            error.InvalidSleepLevel => 400,
            error.SleepUnsupported => 501,
            else => 500,
        };
        sendErrorJson(allocator, writer, code, @errorName(err), if (code == 400) "invalid_request_error" else "server_error") catch {};
        return;
    };
    var out = std.ArrayList(u8).init(allocator);
    defer out.deinit();
    out.writer().print(
        "{{\"ok\":true,\"status\":\"sleeping\",\"sleeping\":{s},\"sleep_level\":{d},\"elapsed_ms\":{d:.2},\"sleep_count\":{d},\"already_sleeping\":{s}}}",
        .{
            if (res.sleeping) "true" else "false",
            res.sleep_level,
            res.elapsed_ms,
            res.sleep_count,
            if (res.already_in_state) "true" else "false",
        },
    ) catch return;
    sendJson(writer, 200, out.items, "") catch {};
}

pub fn handleWakeUpPost(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    writer: anytype,
) void {
    const res = ctx.engine.requestWakeUp() catch |err| {
        const code: u16 = if (err == error.SleepUnsupported) 501 else 500;
        sendErrorJson(allocator, writer, code, @errorName(err), "server_error") catch {};
        return;
    };
    var out = std.ArrayList(u8).init(allocator);
    defer out.deinit();
    out.writer().print(
        "{{\"ok\":true,\"status\":\"awake\",\"sleeping\":{s},\"sleep_level\":{d},\"elapsed_ms\":{d:.2},\"sleep_count\":{d},\"already_awake\":{s}}}",
        .{
            if (res.sleeping) "true" else "false",
            res.sleep_level,
            res.elapsed_ms,
            res.sleep_count,
            if (res.already_in_state) "true" else "false",
        },
    ) catch return;
    sendJson(writer, 200, out.items, "") catch {};
}

/// Per-pass Weitzman loop halting thresholds (`GET`/`POST /v1/admin/loop_halt_eps`).
/// Admin-authenticated, fail-closed, enforces 8 finite non-negative floats with eps[0] == 0.0.
pub fn tryHandleLoopHaltEpsRoute(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    method: []const u8,
    path: []const u8,
    auth_hdr: ?[]const u8,
    x_admin_key_hdr: ?[]const u8,
    content_len: usize,
    expect_continue: bool,
    body_pref: []const u8,
) bool {
    if (!std.mem.eql(u8, path, "/v1/admin/loop_halt_eps")) return false;

    const is_get = std.mem.eql(u8, method, "GET");
    const is_post = std.mem.eql(u8, method, "POST");
    if (!is_get and !is_post) {
        sendErrorJson(allocator, writer, 405, "Method not allowed: expected GET or POST /v1/admin/loop_halt_eps", "invalid_request_error") catch {};
        return true;
    }

    if (ctx.admin_keys.len == 0) {
        sendErrorJson(allocator, writer, 403, "Admin endpoints disabled: start server with --admin-key-file", "permission_error") catch {};
        return true;
    }
    if (!json_util.verifyAdminAuth(auth_hdr, x_admin_key_hdr, ctx.admin_keys)) {
        sendErrorJson(allocator, writer, 401, "Invalid or missing admin bearer API key", "authentication_error") catch {};
        return true;
    }

    if (is_get) {
        const st = ctx.engine.getLoopHaltEpsState();
        var out = std.ArrayList(u8).init(allocator);
        defer out.deinit();
        const w = out.writer();
        w.print(
            "{{\"ok\":true,\"enabled\":{s},\"loop_pack_loaded\":{s},\"eps_by_pass\":[",
            .{
                if (st.enabled) "true" else "false",
                if (st.loop_pack_loaded) "true" else "false",
            },
        ) catch return true;
        for (st.eps_by_pass, 0..) |v, idx| {
            if (idx > 0) w.writeByte(',') catch return true;
            w.print("{d:.6}", .{@as(f64, @floatCast(v))}) catch return true;
        }
        w.writeAll("]}") catch return true;
        sendJson(writer, 200, out.items, "") catch {};
        return true;
    }

    if (content_len == 0 or content_len > 64 * 1024) {
        sendErrorJson(allocator, writer, 400, "Request body empty or exceeds 64 KiB limit", "invalid_request_error") catch {};
        return true;
    }

    const body_buf = (if (body_pref.len >= content_len) blk_pref: {
        var empty_fbs = std.io.fixedBufferStream(@as([]const u8, ""));
        break :blk_pref http_common.readBoundedBody(allocator, empty_fbs.reader(), writer, content_len, expect_continue, body_pref, 64 * 1024);
    } else http_common.readBoundedBody(allocator, conn.stream.reader(), writer, content_len, expect_continue, body_pref, 64 * 1024)) catch {
        sendErrorJson(allocator, writer, 400, "Failed to read request body", "invalid_request_error") catch {};
        return true;
    };
    defer allocator.free(body_buf);

    if (!grammar_pda.validateJsonNestingDepth(body_buf, 32)) {
        sendErrorJson(allocator, writer, 400, "JSON nesting depth exceeds maximum allowed limit", "invalid_request_error") catch {};
        return true;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body_buf, .{}) catch {
        sendErrorJson(allocator, writer, 400, "Invalid JSON body", "invalid_request_error") catch {};
        return true;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendErrorJson(allocator, writer, 400, "JSON body must be an object", "invalid_request_error") catch {};
        return true;
    }
    const obj = parsed.value.object;

    var enabled = true;
    if (obj.get("enabled")) |ev| {
        if (ev != .bool) {
            sendErrorJson(allocator, writer, 400, "Invalid enabled: expected boolean", "invalid_request_error") catch {};
            return true;
        }
        enabled = ev.bool;
    }

    var eps: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    if (obj.get("eps_by_pass") orelse obj.get("halt_eps")) |arr_val| {
        if (arr_val != .array or arr_val.array.items.len != 8) {
            sendErrorJson(allocator, writer, 400, "eps_by_pass must be an array of exactly 8 finite non-negative floats", "invalid_request_error") catch {};
            return true;
        }
        for (arr_val.array.items, 0..) |item, idx| {
            const val_f64: f64 = switch (item) {
                .float => |fv| fv,
                .integer => |iv| @floatFromInt(iv),
                else => {
                    sendErrorJson(allocator, writer, 400, "eps_by_pass entries must be finite non-negative numbers", "invalid_request_error") catch {};
                    return true;
                },
            };
            if (!std.math.isFinite(val_f64) or val_f64 < 0.0 or val_f64 > 1.0e6) {
                sendErrorJson(allocator, writer, 400, "eps_by_pass entries must be finite non-negative numbers", "invalid_request_error") catch {};
                return true;
            }
            const val_f32: f32 = @floatCast(val_f64);
            if (!std.math.isFinite(val_f32) or val_f32 < 0.0) {
                sendErrorJson(allocator, writer, 400, "eps_by_pass entries must be finite non-negative numbers", "invalid_request_error") catch {};
                return true;
            }
            eps[idx] = val_f32;
        }
        if (eps[0] != 0.0) {
            sendErrorJson(allocator, writer, 400, "Invalid eps_by_pass[0]: Pass-1 must be strictly 0.0", "invalid_request_error") catch {};
            return true;
        }
    } else if (enabled) {
        sendErrorJson(allocator, writer, 400, "Missing required field eps_by_pass (array of 8 non-negative numbers)", "invalid_request_error") catch {};
        return true;
    }

    const res = ctx.engine.setLoopHaltEpsByPass(enabled, eps) catch |err| {
        const code: u16 = switch (err) {
            error.InvalidLoopHaltEps => 400,
            error.LoopPackNotLoaded => 400,
            error.LoopHaltEpsUnsupported => 501,
            error.BackendFailure => 500,
        };
        const msg = switch (err) {
            error.InvalidLoopHaltEps => "Invalid eps_by_pass schedule",
            error.LoopPackNotLoaded => "Loop pack is not loaded on this server",
            error.LoopHaltEpsUnsupported => "Backend library does not export strata_set_loop_halt_eps_by_pass",
            error.BackendFailure => "Failed applying per-pass loop halt schedule",
        };
        sendErrorJson(allocator, writer, code, msg, if (code == 400) "invalid_request_error" else "server_error") catch {};
        return true;
    };

    var out = std.ArrayList(u8).init(allocator);
    defer out.deinit();
    const w = out.writer();
    w.print(
        "{{\"ok\":true,\"enabled\":{s},\"loop_pack_loaded\":{s},\"eps_by_pass\":[",
        .{
            if (res.enabled) "true" else "false",
            if (res.loop_pack_loaded) "true" else "false",
        },
    ) catch return true;
    for (res.eps_by_pass, 0..) |v, idx| {
        if (idx > 0) w.writeByte(',') catch return true;
        w.print("{d:.6}", .{@as(f64, @floatCast(v))}) catch return true;
    }
    w.writeAll("]}") catch return true;
    sendJson(writer, 200, out.items, "") catch {};
    return true;
}

/// Agentic Zero-Decode Streaming Prefill (`POST /v1/prefill`) and Prefix Eviction (`DELETE /v1/prefill`).
pub fn tryHandlePrefillRoute(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    method: []const u8,
    path: []const u8,
    auth_hdr: ?[]const u8,
    x_admin_key_hdr: ?[]const u8,
    content_len: usize,
    expect_continue: bool,
    body_pref: []const u8,
) bool {
    if (tryHandleLoopHaltEpsRoute(
        allocator,
        ctx,
        conn,
        writer,
        method,
        path,
        auth_hdr,
        x_admin_key_hdr,
        content_len,
        expect_continue,
        body_pref,
    )) return true;

    if (!std.mem.eql(u8, path, "/v1/prefill")) return false;

    const is_post = std.mem.eql(u8, method, "POST");
    const is_delete = std.mem.eql(u8, method, "DELETE");
    if (!is_post and !is_delete) {
        sendErrorJson(allocator, writer, 405, "Method not allowed: expected POST or DELETE /v1/prefill", "invalid_request_error") catch {};
        return true;
    }

    if (!server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys) and
        !json_util.verifyAdminAuth(auth_hdr, x_admin_key_hdr, ctx.admin_keys))
    {
        sendErrorJson(allocator, writer, 401, "Invalid or missing bearer API key", "authentication_error") catch {};
        return true;
    }

    if (content_len == 0 or content_len > 64 * 1024 * 1024) {
        sendErrorJson(allocator, writer, 400, "Request body empty or too large", "invalid_request_error") catch {};
        return true;
    }

    const body_buf = (if (body_pref.len >= content_len) blk_pref: {
        var empty_fbs = std.io.fixedBufferStream(@as([]const u8, ""));
        break :blk_pref http_common.readBoundedBody(allocator, empty_fbs.reader(), writer, content_len, expect_continue, body_pref, 64 * 1024 * 1024);
    } else http_common.readBoundedBody(allocator, conn.stream.reader(), writer, content_len, expect_continue, body_pref, 64 * 1024 * 1024)) catch {
        sendErrorJson(allocator, writer, 400, "Failed to read request body", "invalid_request_error") catch {};
        return true;
    };
    defer allocator.free(body_buf);

    if (!grammar_pda.validateJsonNestingDepth(body_buf, 64)) {
        sendErrorJson(allocator, writer, 400, "JSON nesting depth exceeds maximum allowed limit", "invalid_request_error") catch {};
        return true;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body_buf, .{}) catch {
        sendErrorJson(allocator, writer, 400, "Invalid JSON body", "invalid_request_error") catch {};
        return true;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendErrorJson(allocator, writer, 400, "JSON body must be an object", "invalid_request_error") catch {};
        return true;
    }
    const obj = parsed.value.object;

    const prefix_id_opt = server_ctx.jsonNonEmptyStr(obj, "prefix_id");
    const tag_hash = hashPrefixId(prefix_id_opt);

    var owned_prompt: ?[]u8 = null;
    defer if (owned_prompt) |p| allocator.free(p);
    var prompt_text: ?[]const u8 = null;
    var owned_tokens: ?[]i32 = null;
    defer if (owned_tokens) |t| allocator.free(t);
    var media: vision_mod.ExtractedMedia = .{};
    defer media.deinit(allocator);

    if (obj.get("tokens")) |tv| {
        if (tv != .null) {
            if (tv != .array or tv.array.items.len == 0) {
                sendErrorJson(allocator, writer, 400, "tokens must be a non-empty array of integers", "invalid_request_error") catch {};
                return true;
            }
            const tbuf = allocator.alloc(i32, tv.array.items.len) catch {
                sendErrorJson(allocator, writer, 500, "OutOfMemory", "server_error") catch {};
                return true;
            };
            for (tv.array.items, 0..) |item, idx| {
                if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(i32)) {
                    allocator.free(tbuf);
                    sendErrorJson(allocator, writer, 400, "tokens entries must be non-negative 32-bit integers", "invalid_request_error") catch {};
                    return true;
                }
                tbuf[idx] = @intCast(item.integer);
            }
            owned_tokens = tbuf;
        }
    } else if (obj.get("messages")) |mv| {
        if (mv != .null) {
            if (mv != .array or mv.array.items.len == 0) {
                sendErrorJson(allocator, writer, 400, "messages must be a non-empty list", "invalid_request_error") catch {};
                return true;
            }
            var tools_slice: ?[]const std.json.Value = null;
            if (obj.get("tools")) |tlv| {
                if (tlv == .array and tlv.array.items.len > 0) tools_slice = tlv.array.items;
            }
            const reasoning_opts = server_ctx.resolveReasoningOptionsForStyle(
                obj,
                ctx.engine.cfg.default_enable_thinking,
                ctx.engine.cfg.default_reasoning_effort,
                ctx.chat_template,
            ) catch {
                sendErrorJson(allocator, writer, 400, "Invalid reasoning_effort", "invalid_request_error") catch {};
                return true;
            };
            var preserve_thinking = server_ctx.jsonBool(obj, "preserve_thinking", true);
            if (obj.get("chat_template_kwargs")) |ctv| {
                if (ctv == .object) preserve_thinking = server_ctx.jsonBool(ctv.object, "preserve_thinking", preserve_thinking);
            }
            const add_gen = server_ctx.jsonBool(obj, "add_generation_prompt", true);
            if (is_post) {
                media = vision_mod.extractMediaFromMessages(allocator, mv.array.items) catch {
                    sendErrorJson(allocator, writer, 400, "Failed to extract image/video items from messages", "invalid_request_error") catch {};
                    return true;
                };
            }
            var norm_msgs = vision_mod.normalizeMessagesForChatRender(allocator, mv.array.items, ctx.chat_template) catch {
                sendErrorJson(allocator, writer, 400, "Failed to normalize multimodal chat messages", "invalid_request_error") catch {};
                return true;
            };
            defer if (norm_msgs) |*nm| nm.deinit();
            const raw_render_msgs = if (norm_msgs) |nm| nm.messages else mv.array.items;

            var sanitized_msgs = server_ctx.sanitizeUntrustedMessages(allocator, ctx.engine.tokenizer, raw_render_msgs, null) catch {
                sendErrorJson(allocator, writer, 500, "Failed to sanitize untrusted messages", "server_error") catch {};
                return true;
            };
            defer if (sanitized_msgs) |*sm| sm.deinit();
            if (sanitized_msgs) |sm| ctx.engine.recordSpoofAttemptsBlocked(sm.neutralized_count);
            const render_msgs = if (sanitized_msgs) |sm| sm.messages else raw_render_msgs;

            owned_prompt = tok_mod.renderChat(
                allocator,
                ctx.chat_template,
                render_msgs,
                tools_slice,
                reasoning_opts.enable_thinking,
                reasoning_opts.reasoning_effort,
                add_gen,
                preserve_thinking,
            ) catch {
                sendErrorJson(allocator, writer, 400, "Failed to render chat messages", "invalid_request_error") catch {};
                return true;
            };
            prompt_text = owned_prompt.?;
        }
    } else if (obj.get("prompt")) |pv| {
        if (pv != .null) {
            if (pv != .string or pv.string.len == 0) {
                sendErrorJson(allocator, writer, 400, "prompt must be a non-empty string", "invalid_request_error") catch {};
                return true;
            }
            prompt_text = pv.string;
        }
    }

    if (is_delete) {
        const evict_children = server_ctx.jsonBool(obj, "evict_children", false);
        var encoded_del: ?[]i32 = null;
        defer if (encoded_del) |et| allocator.free(et);
        const toks_for_evict: ?[]const i32 = if (owned_tokens) |ot|
            ot
        else if (prompt_text) |pt| blk_enc: {
            encoded_del = ctx.engine.tokenizer.encode(allocator, pt) catch {
                sendErrorJson(allocator, writer, 500, "Tokenization failed", "server_error") catch {};
                return true;
            };
            break :blk_enc encoded_del.?;
        } else null;

        if (toks_for_evict == null and tag_hash == 0) {
            sendErrorJson(allocator, writer, 400, "DELETE /v1/prefill requires prefix_id, messages, prompt, or tokens", "invalid_request_error") catch {};
            return true;
        }
        const ev = ctx.engine.evictPrefixEntries(toks_for_evict, tag_hash, evict_children);
        var out = std.ArrayList(u8).init(allocator);
        defer out.deinit();
        out.writer().print("{{\"evicted\":{d},\"freed_bytes\":{d}}}", .{ ev.evicted, ev.freed_bytes }) catch return true;
        sendJson(writer, 200, out.items, "") catch {};
        return true;
    }

    // POST /v1/prefill
    if (owned_tokens == null and prompt_text == null) {
        sendErrorJson(allocator, writer, 400, "POST /v1/prefill requires messages, prompt, or tokens", "invalid_request_error") catch {};
        return true;
    }
    const extra_obj: ?std.json.ObjectMap = if (obj.get("extra_body")) |eb|
        (if (eb == .object) eb.object else null)
    else
        null;
    const exact_prefix_opts = http_common.parseExactPrefixOpts(obj, extra_obj, null) catch |err| {
        const emsg = switch (err) {
            error.InvalidRequireExactPrefix => "Invalid require_exact_prefix: expected boolean",
            error.InvalidParentPrefixId => "Invalid parent_prefix_id: expected non-empty string (<= 256 bytes)",
            error.InvalidRequireExactPrefixTokens => "Invalid require_exact_prefix_tokens: expected positive integer >= 1",
        };
        sendErrorJson(allocator, writer, 400, emsg, "invalid_request_error") catch {};
        return true;
    };
    const ephemeral = server_ctx.jsonBool(obj, "ephemeral", false);
    const t0_ns = std.time.nanoTimestamp();
    const submit_params = eng_mod.SamplingParams{
        .max_tokens = 0,
        .prefill_only = true,
        .force_prefix_save = true,
        .ephemeral_prefix = ephemeral,
        .prefix_tag_hash = tag_hash,
        .exact_prefix_opts = exact_prefix_opts,
        .media_items = media.items,
    };
    const req = (if (owned_tokens) |ot|
        ctx.engine.submitTokens(ot, submit_params)
    else
        ctx.engine.submit(prompt_text.?, submit_params)) catch |err| {
        const emsg = if (err == error.ExactPrefixTokensExceedPrompt)
            "require_exact_prefix_tokens exceeds prompt token count"
        else
            server_ctx.visionErrorMessage(err);
        sendErrorJson(allocator, writer, 400, emsg, "invalid_request_error") catch {};
        return true;
    };
    defer {
        req.cancelled.store(true, .release);
        req.release();
    }

    var done_stats: ?eng_mod.DoneStats = null;
    defer if (done_stats) |*ds| ds.deinit(allocator);
    while (true) {
        const ev = req.event_q.popTimeout(500 * std.time.ns_per_ms) orelse {
            if (http_common.isClientDisconnected(conn.stream.handle)) return true;
            continue;
        };
        switch (ev) {
            .admitted, .think_open, .think_close, .tool_call_open, .tool_call_close => {},
            .delta => |s| allocator.free(s),
            .prefix_miss => |miss| {
                var msg_buf: [256]u8 = undefined;
                const msg = http_common.formatPrefixMissMessage(&msg_buf, miss);
                server_ctx.sendErrorJsonWithCode(allocator, writer, 409, msg, "conflict_error", "prefix_cache_miss") catch {};
                return true;
            },
            .err => |msg| {
                defer allocator.free(msg);
                sendErrorJson(allocator, writer, 500, msg, "server_error") catch {};
                return true;
            },
            .done => |ds| {
                done_stats = ds;
                break;
            },
        }
    }
    const ds = done_stats.?;
    const elapsed_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0_ns)) / 1_000_000.0;
    const total_tokens = ds.prompt_tokens;
    const cached_tokens = ds.prefix_cached_tokens;
    const prefilled_tokens = if (total_tokens > cached_tokens) total_tokens - cached_tokens else 0;
    const prefix_cached = (req.saved_prefix_snap_id > 0) or (cached_tokens == total_tokens and total_tokens > 0);

    var out = std.ArrayList(u8).init(allocator);
    defer out.deinit();
    const w = out.writer();
    w.print(
        "{{\"object\":\"prefill\",\"prefilled_tokens\":{d},\"cached_tokens\":{d},\"total_tokens\":{d},\"prefix_cached\":{s},\"elapsed_ms\":{d:.2},\"ephemeral\":{s}",
        .{
            prefilled_tokens,
            cached_tokens,
            total_tokens,
            if (prefix_cached) "true" else "false",
            elapsed_ms,
            if (ephemeral) "true" else "false",
        },
    ) catch return true;
    if (prefix_id_opt) |pid| {
        w.writeAll(",\"prefix_id\":") catch return true;
        std.json.stringify(pid, .{}, w) catch return true;
    }
    w.writeByte('}') catch return true;
    sendJson(writer, 200, out.items, "") catch {};
    return true;
}

pub fn formatModelsJson(allocator: std.mem.Allocator, ctx: *ServerCtx) ![]u8 {
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    const w = buf.writer();
    const def_mode = ctx.engine.defaultMoeMode();
    try w.writeAll("{\"object\":\"list\",\"data\":[");
    for (ctx.engine.cfg.served_models, 0..) |m, i| {
        if (i > 0) try w.writeByte(',');
        const prec = ctx.resolveDesiredMoeMode(m) orelse def_mode;
        try w.writeAll("{\"id\":");
        try std.json.stringify(m, .{}, w);
        try w.print(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"neutr-strata\",\"max_model_len\":{d},\"moe_precision\":\"{s}\"", .{
            ctx.engine.created_ts,
            ctx.engine.model_cfg.max_context,
            prec.asStr(),
        });
        switch (prec) {
            .nvfp4 => try w.writeAll(",\"lossy_vs_nvfp4\":false,\"wikitext2_ppl_delta_pct\":0.0,\"mean_kl_vs_nvfp4\":0.0,\"precision_note\":\"Reference 4-bit NVFP4 routed experts\""),
            .q3_32 => try w.writeAll(",\"lossy_vs_nvfp4\":true,\"wikitext2_ppl_delta_pct\":3.2,\"mean_kl_vs_nvfp4\":0.196,\"precision_note\":\"Lossy 3-bit Q3_32 routed experts (+3.2% WikiText-2 PPL, mean KL 0.196 vs NVFP4)\""),
            .q3_32_pruned => try w.writeAll(",\"lossy_vs_nvfp4\":true,\"wikitext2_ppl_delta_pct\":null,\"mean_kl_vs_nvfp4\":null,\"precision_note\":\"Lossy 3-bit Q3_32 routed experts with dynamic top-K mass pruning (higher loss than q3_32)\""),
            .w3_qad => try w.writeAll(",\"lossy_vs_nvfp4\":false,\"wikitext2_ppl_delta_pct\":0.0,\"mean_kl_vs_nvfp4\":0.0,\"precision_note\":\"QAD-distilled 3-bit planar W3-QAD (sm_121a FP8 Tensor Core + Parseval renorm + distilled MTP)\""),
        }
        try w.writeByte('}');
    }
    try w.writeAll("]}");
    return buf.toOwnedSlice();
}

pub fn handleGetRoot(allocator: std.mem.Allocator, ctx: *ServerCtx, writer: anytype) void {
    var buf = std.ArrayList(u8).init(allocator);
    defer buf.deinit();
    const w = buf.writer();
    w.writeAll("{\"service\":\"neutr-strata-openai-server-zig\",\"models\":[") catch return;
    for (ctx.engine.cfg.served_models, 0..) |m, i| {
        if (i > 0) w.writeByte(',') catch return;
        std.json.stringify(m, .{}, w) catch return;
    }
    w.writeAll("]}") catch return;
    sendJson(writer, 200, buf.items, "") catch {};
}

pub fn handleGetAdminMoeMode(allocator: std.mem.Allocator, ctx: *ServerCtx, writer: anytype, auth_hdr: ?[]const u8) void {
    switch (server_ctx.verifyAdminAuth(auth_hdr, ctx.admin_keys)) {
        .ok => {},
        .disabled => {
            sendErrorJson(allocator, writer, 403, "Admin endpoints disabled: start server with --admin-key-file", "permission_error") catch {};
            return;
        },
        .unauthorized => {
            sendErrorJson(allocator, writer, 401, "Invalid or missing admin bearer API key", "authentication_error") catch {};
            return;
        },
    }
    const h = ctx.engine.healthSnapshot();
    const mem = server_ctx.readProcMemInfo();
    const mib_div: f64 = 1024.0 * 1024.0;
    const gib_div: f64 = 1024.0 * 1024.0 * 1024.0;
    var buf = std.ArrayList(u8).init(allocator);
    defer buf.deinit();
    buf.writer().print(
        "{{\"moe_mode\":\"{s}\",\"default_moe_mode\":\"{s}\",\"hotswap_supported\":{s},\"allow_request_hotswap\":{s}," ++
            "\"hotswap_cooldown_sec\":{d:.1},\"hotswap_cooldown_remaining_ms\":{d:.1},\"moe_hotswaps\":{d},\"last_hotswap_ms\":{d:.1},\"experts_vram_gib\":{d:.2}," ++
            "\"vmm_cap_mib\":{d:.1},\"vmm_warm_cap_mib\":{d:.1},\"prefix_max_mib\":{d:.1},\"mem_available_gib\":{d:.2}}}",
        .{
            h.moe_mode.asStr(),
            h.default_moe_mode.asStr(),
            if (h.hotswap_supported) "true" else "false",
            if (h.allow_request_hotswap) "true" else "false",
            @as(f64, @floatFromInt(h.hotswap_cooldown_ms)) / 1000.0,
            h.cooldown_remaining_ms,
            h.hotswap_count,
            h.last_hotswap_ms,
            @as(f64, @floatFromInt(h.runtime_stats.experts_vram_bytes)) / gib_div,
            @as(f64, @floatFromInt(h.vmm_kv.cap_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.vmm_kv.warm_cap_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.prefix_cache.max_bytes)) / mib_div,
            mem.mem_avail_gib,
        },
    ) catch return;
    sendJson(writer, 200, buf.items, "") catch {};
}

pub fn handlePostAdminMoeMode(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    writer: anytype,
    obj: std.json.ObjectMap,
) void {
    const mode_str = if (obj.get("mode")) |mv| (if (mv == .string) mv.string else "") else "";
    const target_mode = eng_mod.MoeMode.parse(mode_str) orelse {
        sendErrorJson(allocator, writer, 400, "Invalid mode: expected nvfp4, q3_32, or q3_32_pruned", "invalid_request_error") catch {};
        return;
    };
    eng_mod.validateMoeModeSwitchPolicy(ctx.engine.cfg.hyperdrive_cfg.tier, ctx.engine.cfg.server_port, target_mode) catch {
        sendErrorJson(
            allocator,
            writer,
            403,
            "FAIL-CLOSED LOSSLESS VIOLATION: switching moe_mode to 3-bit experts is forbidden on :8085 / --hyperdrive lossless; use --hyperdrive superluminal on :8086",
            "lossless_policy_error",
        ) catch {};
        return;
    };
    const pin_default = server_ctx.jsonBool(obj, "pin", false);
    const force_swap = server_ctx.jsonBool(obj, "force", false);
    const res = ctx.engine.requestHotswap(target_mode, pin_default, force_swap) catch |err| {
        if (err == error.LossyMoeModeInLosslessTier) {
            sendErrorJson(
                allocator,
                writer,
                403,
                "FAIL-CLOSED LOSSLESS VIOLATION: switching moe_mode to 3-bit experts is forbidden on :8085 / --hyperdrive lossless; use --hyperdrive superluminal on :8086",
                "lossless_policy_error",
            ) catch {};
            return;
        }
        if (err == error.HotswapCooldownActive) {
            const hs = ctx.engine.healthSnapshot();
            var mbuf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(
                &mbuf,
                "Hotswap cooldown active ({d:.1}s remaining); retry later or pass \"force\":true",
                .{hs.cooldown_remaining_ms / 1000.0},
            ) catch "Hotswap cooldown active; pass force:true to override";
            sendErrorJson(allocator, writer, 409, msg, "conflict_error") catch {};
            return;
        }
        const code: u16 = if (err == error.HotswapUnsupported) 400 else 500;
        sendErrorJson(allocator, writer, code, @errorName(err), "server_error") catch {};
        return;
    };
    const h = ctx.engine.healthSnapshot();
    const mem = server_ctx.readProcMemInfo();
    const mib_div: f64 = 1024.0 * 1024.0;
    const gib_div: f64 = 1024.0 * 1024.0 * 1024.0;
    var out = std.ArrayList(u8).init(allocator);
    defer out.deinit();
    out.writer().print(
        "{{\"ok\":true,\"prev_mode\":\"{s}\",\"moe_mode\":\"{s}\",\"default_moe_mode\":\"{s}\"," ++
            "\"pinned_default\":{s},\"forced\":{s},\"reloaded_weights\":{s},\"swap_ms\":{d:.1},\"moe_hotswaps\":{d}," ++
            "\"experts_vram_gib\":{d:.2},\"vmm_cap_mib\":{d:.1},\"vmm_warm_cap_mib\":{d:.1}," ++
            "\"prefix_max_mib\":{d:.1},\"mem_available_gib\":{d:.2}}}",
        .{
            res.prev_mode.asStr(),
            res.moe_mode.asStr(),
            res.default_moe_mode.asStr(),
            if (pin_default) "true" else "false",
            if (force_swap) "true" else "false",
            if (res.reloaded_weights) "true" else "false",
            res.swap_ms,
            res.hotswap_count,
            @as(f64, @floatFromInt(h.runtime_stats.experts_vram_bytes)) / gib_div,
            @as(f64, @floatFromInt(h.vmm_kv.cap_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.vmm_kv.warm_cap_bytes)) / mib_div,
            @as(f64, @floatFromInt(h.prefix_cache.max_bytes)) / mib_div,
            mem.mem_avail_gib,
        },
    ) catch return;
    sendJson(writer, 200, out.items, "") catch {};
}

pub fn tryHandleGcpuOsRoute(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    method: []const u8,
    path: []const u8,
    auth_hdr: ?[]const u8,
    content_len: usize,
    expect_continue: bool,
    body_pref: []const u8,
) bool {
    const Route = union(enum) {
        session_park,
        session_release,
        branch_create,
        branch_winner: []const u8,
        branch_delete: []const u8,
    };

    const route: Route = blk: {
        if (std.mem.eql(u8, path, "/v1/sessions/park")) break :blk .session_park;
        if (std.mem.eql(u8, path, "/v1/sessions/release")) break :blk .session_release;
        if (std.mem.eql(u8, path, "/v1/branches/create")) break :blk .branch_create;
        if (std.mem.startsWith(u8, path, "/v1/branches/")) {
            const rest = path["/v1/branches/".len..];
            if (rest.len == 0) return false;
            if (std.mem.endsWith(u8, rest, "/winner")) {
                const gid = rest[0 .. rest.len - "/winner".len];
                if (gid.len > 0 and std.mem.indexOfScalar(u8, gid, '/') == null) {
                    break :blk .{ .branch_winner = gid };
                }
                return false;
            }
            if (std.mem.endsWith(u8, rest, "/cancel-others")) {
                const gid = rest[0 .. rest.len - "/cancel-others".len];
                if (gid.len > 0 and std.mem.indexOfScalar(u8, gid, '/') == null) {
                    break :blk .{ .branch_winner = gid };
                }
                return false;
            }
            if (std.mem.indexOfScalar(u8, rest, '/') == null) {
                break :blk .{ .branch_delete = rest };
            }
        }
        return false;
    };

    if (!server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys)) {
        sendErrorJson(allocator, writer, 401, "Invalid or missing bearer API key", "authentication_error") catch {};
        return true;
    }

    switch (route) {
        .branch_delete => |gid| {
            if (!std.mem.eql(u8, method, "DELETE")) {
                sendErrorJson(allocator, writer, 405, "Method not allowed: expected DELETE /v1/branches/{group_id}", "invalid_request_error") catch {};
                return true;
            }
            const res = ctx.engine.branch_mgr.cancelGroup(gid) catch |err| {
                const st: u16 = if (err == agent_pb.BranchError.GroupNotFound) 404 else 400;
                const msg = if (err == agent_pb.BranchError.GroupNotFound) "Branch group not found" else @errorName(err);
                sendErrorJson(allocator, writer, st, msg, if (st == 404) "not_found_error" else "invalid_request_error") catch {};
                return true;
            };
            var out = std.ArrayList(u8).init(allocator);
            defer out.deinit();
            const w = out.writer();
            w.writeAll("{\"group_id\":") catch return true;
            std.json.stringify(gid, .{}, w) catch return true;
            w.print(",\"cancelled\":true,\"already_resolved\":{s},\"cancelled_count\":{d},\"cancelled_slots\":[", .{
                if (res.already_resolved) "true" else "false",
                res.count,
            }) catch return true;
            for (res.slice(), 0..) |sid, i| {
                if (i > 0) w.writeByte(',') catch return true;
                w.print("{d}", .{sid}) catch return true;
            }
            w.print("],\"decode_steps_saved_est\":{d}}}", .{res.decode_steps_saved_est}) catch return true;
            sendJson(writer, 200, out.items, "") catch {};
            return true;
        },
        else => {},
    }

    if (!std.mem.eql(u8, method, "POST")) {
        sendErrorJson(allocator, writer, 405, "Method not allowed: expected POST", "invalid_request_error") catch {};
        return true;
    }

    const body_buf = (if (body_pref.len >= content_len) blk_pref: {
        var empty_fbs = std.io.fixedBufferStream(@as([]const u8, ""));
        break :blk_pref http_common.readBoundedBody(allocator, empty_fbs.reader(), writer, content_len, expect_continue, body_pref, 64 * 1024);
    } else http_common.readBoundedBody(allocator, conn.stream.reader(), writer, content_len, expect_continue, body_pref, 64 * 1024)) catch |err| {
        const msg = if (err == error.BodyTooLarge)
            "Request body exceeds 64 KiB limit"
        else
            "Failed to read request body";
        sendErrorJson(allocator, writer, 400, msg, "invalid_request_error") catch {};
        return true;
    };
    defer allocator.free(body_buf);

    if (!grammar_pda.validateJsonNestingDepth(body_buf, 64)) {
        sendErrorJson(allocator, writer, 400, "JSON nesting depth exceeds maximum allowed limit", "invalid_request_error") catch {};
        return true;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body_buf, .{}) catch {
        sendErrorJson(allocator, writer, 400, "Invalid JSON body", "invalid_request_error") catch {};
        return true;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendErrorJson(allocator, writer, 400, "JSON body must be an object", "invalid_request_error") catch {};
        return true;
    }
    const obj = parsed.value.object;

    switch (route) {
        .session_park => {
            const sid = server_ctx.jsonNonEmptyStr(obj, "session_id") orelse {
                sendErrorJson(allocator, writer, 400, "session_id must be a non-empty string", "invalid_request_error") catch {};
                return true;
            };
            var explicit_idx: ?usize = null;
            if (obj.get("prefix_cache_idx")) |pv| {
                if (pv == .integer and pv.integer > 0) {
                    explicit_idx = @intCast(pv.integer);
                } else if (pv != .null) {
                    sendErrorJson(allocator, writer, 400, "prefix_cache_idx must be a positive integer", "invalid_request_error") catch {};
                    return true;
                }
            }
            var ttl_ms: u64 = 0;
            if (obj.get("ttl_ms")) |tv| {
                if (tv == .integer and tv.integer >= 0) {
                    ttl_ms = @intCast(tv.integer);
                } else if (tv != .null) {
                    sendErrorJson(allocator, writer, 400, "ttl_ms must be a non-negative integer", "invalid_request_error") catch {};
                    return true;
                }
            }
            const outcome = ctx.engine.parkSession(sid, explicit_idx, ttl_ms) catch |err| {
                const st: u16 = if (err == agent_pb.ParkError.EmptySessionId) 400 else 500;
                sendErrorJson(allocator, writer, st, @errorName(err), if (st == 400) "invalid_request_error" else "server_error") catch {};
                return true;
            };
            var out = std.ArrayList(u8).init(allocator);
            defer out.deinit();
            const w = out.writer();
            switch (outcome) {
                .parked => |pr| {
                    w.writeAll("{\"parked\":true,\"session_id\":") catch return true;
                    std.json.stringify(sid, .{}, w) catch return true;
                    w.print(",\"prefix_cache_idx\":{d},\"n_tokens\":{d},\"expires_at_ms\":{d},\"replaced_existing\":{s},\"preempted_count\":{d}}}", .{
                        pr.prefix_cache_idx,
                        pr.n_tokens,
                        pr.expires_at_ms,
                        if (pr.replaced_existing) "true" else "false",
                        pr.preempted_count,
                    }) catch return true;
                    sendJson(writer, 200, out.items, "") catch {};
                },
                .not_found => {
                    w.writeAll("{\"parked\":false,\"session_id\":") catch return true;
                    std.json.stringify(sid, .{}, w) catch return true;
                    w.writeAll(",\"prefix_cache_idx\":null,\"n_tokens\":0,\"error\":\"No cached prefix snapshot found for session_id\"}") catch return true;
                    sendJson(writer, 404, out.items, "") catch {};
                },
            }
            return true;
        },
        .session_release => {
            const sid = server_ctx.jsonNonEmptyStr(obj, "session_id") orelse {
                sendErrorJson(allocator, writer, 400, "session_id must be a non-empty string", "invalid_request_error") catch {};
                return true;
            };
            const released = ctx.engine.releaseParkedSession(sid);
            var out = std.ArrayList(u8).init(allocator);
            defer out.deinit();
            const w = out.writer();
            w.print("{{\"released\":{s},\"session_id\":", .{if (released) "true" else "false"}) catch return true;
            std.json.stringify(sid, .{}, w) catch return true;
            w.writeByte('}') catch return true;
            sendJson(writer, 200, out.items, "") catch {};
            return true;
        },
        .branch_create => {
            const gid = server_ctx.jsonNonEmptyStr(obj, "group_id") orelse {
                sendErrorJson(allocator, writer, 400, "group_id must be a non-empty string", "invalid_request_error") catch {};
                return true;
            };
            var shared_prefix_idx: usize = 0;
            if (obj.get("shared_prefix_idx")) |spv| {
                if (spv == .integer and spv.integer >= 0) {
                    shared_prefix_idx = @intCast(spv.integer);
                } else if (spv != .null) {
                    sendErrorJson(allocator, writer, 400, "shared_prefix_idx must be a non-negative integer", "invalid_request_error") catch {};
                    return true;
                }
            }
            const k_val = obj.get("k_branches") orelse {
                sendErrorJson(allocator, writer, 400, "k_branches is required", "invalid_request_error") catch {};
                return true;
            };
            if (k_val != .integer or k_val.integer <= 0 or k_val.integer > @as(i64, @intCast(agent_pb.MAX_BRANCHES_PER_GROUP))) {
                sendErrorJson(allocator, writer, 400, "k_branches must be an integer in [1, 64]", "invalid_request_error") catch {};
                return true;
            }
            const k_branches: usize = @intCast(k_val.integer);
            ctx.engine.branch_mgr.createGroup(gid, shared_prefix_idx, k_branches) catch |err| {
                const st: u16 = switch (err) {
                    agent_pb.BranchError.GroupAlreadyExists => 409,
                    agent_pb.BranchError.OutOfMemory => 500,
                    else => 400,
                };
                const etype = switch (st) {
                    409 => "conflict_error",
                    500 => "server_error",
                    else => "invalid_request_error",
                };
                sendErrorJson(allocator, writer, st, @errorName(err), etype) catch {};
                return true;
            };
            var out = std.ArrayList(u8).init(allocator);
            defer out.deinit();
            const w = out.writer();
            w.writeAll("{\"created\":true,\"group_id\":") catch return true;
            std.json.stringify(gid, .{}, w) catch return true;
            w.print(",\"shared_prefix_idx\":{d},\"k_branches\":{d}}}", .{ shared_prefix_idx, k_branches }) catch return true;
            sendJson(writer, 200, out.items, "") catch {};
            return true;
        },
        .branch_winner => |gid| {
            const wv = obj.get("winning_branch_idx") orelse obj.get("winner_branch_idx") orelse {
                sendErrorJson(allocator, writer, 400, "winning_branch_idx is required", "invalid_request_error") catch {};
                return true;
            };
            if (wv != .integer or wv.integer < 0) {
                sendErrorJson(allocator, writer, 400, "winning_branch_idx must be a non-negative integer", "invalid_request_error") catch {};
                return true;
            }
            const win_idx: usize = @intCast(wv.integer);
            const res = ctx.engine.branch_mgr.markWinnerAndCancelOthers(gid, win_idx) catch |err| {
                const st: u16 = if (err == agent_pb.BranchError.GroupNotFound) 404 else 400;
                const msg = switch (err) {
                    agent_pb.BranchError.GroupNotFound => "Branch group not found",
                    agent_pb.BranchError.BranchIndexOutOfRange => "winning_branch_idx out of range",
                    else => @errorName(err),
                };
                sendErrorJson(allocator, writer, st, msg, if (st == 404) "not_found_error" else "invalid_request_error") catch {};
                return true;
            };
            var out = std.ArrayList(u8).init(allocator);
            defer out.deinit();
            const w = out.writer();
            w.writeAll("{\"group_id\":") catch return true;
            std.json.stringify(gid, .{}, w) catch return true;
            w.print(",\"winning_branch_idx\":{d},\"winner_slot_id\":", .{win_idx}) catch return true;
            if (res.winner_slot_id) |ws| {
                w.print("{d}", .{ws}) catch return true;
            } else {
                w.writeAll("null") catch return true;
            }
            w.print(",\"already_resolved\":{s},\"cancelled_count\":{d},\"cancelled_slots\":[", .{
                if (res.already_resolved) "true" else "false",
                res.count,
            }) catch return true;
            for (res.slice(), 0..) |sid, i| {
                if (i > 0) w.writeByte(',') catch return true;
                w.print("{d}", .{sid}) catch return true;
            }
            w.print("],\"decode_steps_saved_est\":{d}}}", .{res.decode_steps_saved_est}) catch return true;
            sendJson(writer, 200, out.items, "") catch {};
            return true;
        },
        .branch_delete => unreachable,
    }
}

/// Fast CPU-only exact BPE tokenization route (`POST /v1/tokenize`).
pub fn handleTokenize(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    writer: anytype,
    obj: std.json.ObjectMap,
) void {
    var owned_prompt: ?[]u8 = null;
    defer if (owned_prompt) |p| allocator.free(p);
    var prompt_text: ?[]const u8 = null;

    if (obj.get("messages")) |mv| {
        if (mv != .array or mv.array.items.len == 0) {
            sendErrorJson(allocator, writer, 400, "messages must be a non-empty list", "invalid_request_error") catch {};
            return;
        }
        var tools_slice: ?[]const std.json.Value = null;
        if (obj.get("tools")) |tv| {
            if (tv == .array and tv.array.items.len > 0) tools_slice = tv.array.items;
        }
        const reasoning_opts = server_ctx.resolveReasoningOptionsForStyle(
            obj,
            ctx.engine.cfg.default_enable_thinking,
            ctx.engine.cfg.default_reasoning_effort,
            ctx.chat_template,
        ) catch {
            sendErrorJson(allocator, writer, 400, "Invalid reasoning_effort", "invalid_request_error") catch {};
            return;
        };
        var preserve_thinking = server_ctx.jsonBool(obj, "preserve_thinking", true);
        if (obj.get("chat_template_kwargs")) |ctv| {
            if (ctv == .object) preserve_thinking = server_ctx.jsonBool(ctv.object, "preserve_thinking", preserve_thinking);
        }
        const add_gen = server_ctx.jsonBool(obj, "add_generation_prompt", true);
        owned_prompt = tok_mod.renderChat(
            allocator,
            ctx.chat_template,
            mv.array.items,
            tools_slice,
            reasoning_opts.enable_thinking,
            reasoning_opts.reasoning_effort,
            add_gen,
            preserve_thinking,
        ) catch {
            sendErrorJson(allocator, writer, 400, "Failed to render chat messages", "invalid_request_error") catch {};
            return;
        };
        prompt_text = owned_prompt.?;
    } else if (obj.get("text")) |tv| {
        if (tv != .string) {
            sendErrorJson(allocator, writer, 400, "text must be a string", "invalid_request_error") catch {};
            return;
        }
        prompt_text = tv.string;
    } else if (obj.get("prompt")) |pv| {
        if (pv != .string) {
            sendErrorJson(allocator, writer, 400, "prompt must be a string", "invalid_request_error") catch {};
            return;
        }
        prompt_text = pv.string;
    } else {
        sendErrorJson(allocator, writer, 400, "Expected 'text', 'prompt', or 'messages'", "invalid_request_error") catch {};
        return;
    }

    const prompt_toks = ctx.engine.tokenizer.encode(allocator, prompt_text.?) catch {
        sendErrorJson(allocator, writer, 500, "Tokenization failed", "server_error") catch {};
        return;
    };
    defer allocator.free(prompt_toks);

    var comp_toks: ?[]i32 = null;
    defer if (comp_toks) |ct| allocator.free(ct);
    if (obj.get("completion")) |cv| {
        if (cv == .string and cv.string.len > 0) {
            comp_toks = ctx.engine.tokenizer.encode(allocator, cv.string) catch {
                sendErrorJson(allocator, writer, 500, "Completion tokenization failed", "server_error") catch {};
                return;
            };
        }
    }

    const comp_len: usize = if (comp_toks) |ct| ct.len else 0;
    const total_len: usize = prompt_toks.len + comp_len;

    var buf = std.ArrayList(u8).init(allocator);
    defer buf.deinit();
    const w = buf.writer();
    w.writeAll("{\"ok\":true,\"tokens\":[") catch return;
    var first = true;
    for (prompt_toks) |tid| {
        if (!first) w.writeByte(',') catch return;
        first = false;
        w.print("{d}", .{tid}) catch return;
    }
    if (comp_toks) |ct| {
        for (ct) |tid| {
            if (!first) w.writeByte(',') catch return;
            first = false;
            w.print("{d}", .{tid}) catch return;
        }
    }
    w.print("],\"count\":{d},\"prompt_len\":{d},\"completion_len\":{d}}}", .{
        total_len,
        prompt_toks.len,
        comp_len,
    }) catch return;
    sendJson(writer, 200, buf.items, "") catch {};
}

// =============================================================================
// Unit Tests
// =============================================================================

test "writeVisionHealthJson formats valid JSON with video capability and video_max_tokens" {
    const alloc = std.testing.allocator;
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try writeVisionHealthJson(buf.writer(), true, .dynamic, 0, vision_mod.DEFAULT_VIDEO_MAX_TOKENS);
        try std.testing.expectEqualStrings(
            "{\"loaded\":true,\"mode\":\"dynamic\",\"vram_mib\":0.0,\"video\":true,\"video_max_tokens\":12288}",
            buf.items,
        );
        var p = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer p.deinit();
        try std.testing.expect(p.value.object.get("loaded").?.bool);
        try std.testing.expectEqualStrings("dynamic", p.value.object.get("mode").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), p.value.object.get("vram_mib").?.float, 1e-6);
        try std.testing.expect(p.value.object.get("video").?.bool);
        try std.testing.expectEqual(@as(i64, 12288), p.value.object.get("video_max_tokens").?.integer);
    }
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        const bytes: i64 = @intFromFloat(@round(1703.5 * 1024.0 * 1024.0));
        try writeVisionHealthJson(buf.writer(), true, .resident, bytes, 32768);
        try std.testing.expectEqualStrings(
            "{\"loaded\":true,\"mode\":\"resident\",\"vram_mib\":1703.5,\"video\":true,\"video_max_tokens\":32768}",
            buf.items,
        );
    }
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try writeVisionHealthJson(buf.writer(), false, .off, 0, 12288);
        try std.testing.expectEqualStrings(
            "{\"loaded\":false,\"mode\":\"off\",\"vram_mib\":0.0,\"video\":true,\"video_max_tokens\":12288}",
            buf.items,
        );
    }
}

test "Wave 14: /health default_thinking_temperature field and HTTP statusText" {
    const alloc = std.testing.allocator;
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try buf.writer().writeByte('{');
        try writeDefaultThinkingTempHealthField(buf.writer(), null);
        try buf.writer().writeByte('}');
        try std.testing.expectEqualStrings("{\"default_thinking_temperature\":null}", buf.items);
        var p = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer p.deinit();
        try std.testing.expect(p.value.object.get("default_thinking_temperature").? == .null);
    }
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try buf.writer().writeByte('{');
        try writeDefaultThinkingTempHealthField(buf.writer(), PHASE_AWARE_DEFAULT_THINKING_TEMP);
        try buf.writer().writeByte('}');
        try std.testing.expectEqualStrings("{\"default_thinking_temperature\":0.9}", buf.items);
        var p = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer p.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, 0.9), p.value.object.get("default_thinking_temperature").?.float, 1e-9);
    }
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try buf.writer().writeByte('{');
        try writeDefaultThinkingTempHealthField(buf.writer(), std.math.nan(f64));
        try buf.writer().writeByte('}');
        try std.testing.expectEqualStrings("{\"default_thinking_temperature\":null}", buf.items);
    }
    try std.testing.expectEqualStrings("Conflict", http_common.statusText(409));
    try std.testing.expectEqualStrings("Payload Too Large", http_common.statusText(413));
    try std.testing.expectEqualStrings("Not Implemented", http_common.statusText(501));
}

test "Lane W1: HTTP routes /v1/sessions/{park,release}, /v1/branches/*, and /health gcpu_os JSON" {
    const alloc = std.testing.allocator;
    const MockFree = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
    };
    var dummy_state: u8 = 0;
    var mock_lib: cabi.StrataLib = undefined;
    mock_lib.strata_prefix_free = &MockFree.freeFn;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = eng_mod.NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&dummy_state),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"m"} },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = eng_mod.PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy_state), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*eng_mod.GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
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

    const prefix_toks = [_]i32{ 10, 20, 30, 40, 50 };
    try std.testing.expect(eng.prefix_cache.put(&prefix_toks, 77, false, 1, 1, 0));

    const valid_keys = [_][]const u8{"api-key-123"};
    var ctx = ServerCtx{
        .allocator = alloc,
        .engine = &eng,
        .valid_keys = &valid_keys,
        .admin_keys = &.{},
        .req_counter = std.atomic.Value(u64).init(1),
        .ple_io = "ram",
        .qsa_enabled = false,
        .kv_dtype = "fp16",
        .has_dflash2 = false,
        .chat_template = .qwen4,
    };
    const dummy_conn: std.net.Server.Connection = undefined;

    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"session_id\":\"s1\",\"prefix_cache_idx\":77}";
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/sessions/park", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 401 Unauthorized\r\n"));
    }
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"session_id\":\"agent-s1\",\"prefix_cache_idx\":77,\"ttl_ms\":60000}";
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/sessions/park", "Bearer api-key-123", body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"parked\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"prefix_cache_idx\":77") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"n_tokens\":5") != null);
        try std.testing.expect(eng.park_registry.isPinned(77));
    }
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"session_id\":\"agent-s1\"}";
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/sessions/release", "Bearer api-key-123", body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"released\":true") != null);
        try std.testing.expect(!eng.park_registry.isPinned(77));
    }
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"group_id\":\"grp-1\",\"shared_prefix_idx\":77,\"k_branches\":3}";
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/branches/create", "Bearer api-key-123", body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(eng.branch_mgr.isSharedPrefixActive(77));
    }
    try eng.branch_mgr.attachSlot("grp-1", 0, 1);
    try eng.branch_mgr.attachSlot("grp-1", 1, 2);
    try eng.branch_mgr.attachSlot("grp-1", 2, 3);
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"winning_branch_idx\":1}";
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/branches/grp-1/winner", "Bearer api-key-123", body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"cancelled_count\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"cancelled_slots\":[1,3]") != null);
        try std.testing.expect(eng.branch_mgr.isSlotCancelled(1));
        try std.testing.expect(!eng.branch_mgr.isSlotCancelled(2));
        try std.testing.expect(eng.branch_mgr.isSlotCancelled(3));
    }
    try eng.branch_mgr.createGroup("grp-2", 77, 2);
    try eng.branch_mgr.attachSlot("grp-2", 0, 4);
    try eng.branch_mgr.attachSlot("grp-2", 1, 5);
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"winning_branch_idx\":0}";
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/branches/grp-2/cancel-others", "Bearer api-key-123", body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"cancelled_count\":1") != null);
        try std.testing.expect(eng.branch_mgr.isSlotCancelled(5));
    }
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        try std.testing.expect(tryHandleGcpuOsRoute(alloc, &ctx, dummy_conn, resp.writer(), "DELETE", "/v1/branches/grp-2", "Bearer api-key-123", 0, false, ""));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"cancelled\":true") != null);
        try std.testing.expect(eng.branch_mgr.isSlotCancelled(4));
    }
    {
        eng.recordSpoofAttemptsBlocked(3);
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try buf.append('{');
        try writeGcpuOsHealthField(buf.writer(), .{
            .tool_shield_active = true,
            .tool_shield_spoofs_blocked = eng.spoof_attempts_blocked.load(.monotonic),
            .park = eng.park_registry.stats(),
            .branches = eng.branch_mgr.stats(),
            .cost_planner = eng.cost_planner.snapshotStats(),
        });
        try buf.append('}');
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer parsed.deinit();
        const go = parsed.value.object.get("gcpu_os").?.object;
        try std.testing.expect(go.get("tool_shield_active").?.bool);
        try std.testing.expectEqual(@as(i64, 3), go.get("tool_shield_spoofs_blocked").?.integer);
        try std.testing.expect(go.get("park").? == .object);
        try std.testing.expect(go.get("branches").? == .object);
        try std.testing.expect(go.get("cost_planner").? == .object);
    }
}

test "Wave-24: /health fern_dual_bank JSON serialization" {
    const alloc = std.testing.allocator;
    var buf = std.ArrayList(u8).init(alloc);
    defer buf.deinit();
    try buf.append('{');
    try writeFernDualBankHealthField(buf.writer(), .{
        .enabled = true,
        .window_w = 256,
        .halt_eps = 0.0125,
        .kv_bytes_saved = 534_773_760,
        .tokens_halted = 19,
        .passes_saved = 38,
    });
    try buf.append('}');
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
    defer parsed.deinit();
    const fb = parsed.value.object.get("fern_dual_bank").?.object;
    try std.testing.expect(fb.get("enabled").?.bool);
    try std.testing.expectEqual(@as(i64, 256), fb.get("window_w").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0125), fb.get("halt_eps").?.float, 1e-6);
    try std.testing.expectEqual(@as(i64, 534_773_760), fb.get("kv_bytes_saved").?.integer);
    try std.testing.expectEqual(@as(i64, 19), fb.get("tokens_halted").?.integer);
    try std.testing.expectEqual(@as(i64, 38), fb.get("passes_saved").?.integer);
}

test "admin_routes: formatHealthJsonEx minimal unauthenticated response, cached orbital stats, and no prefix_cache_disk.dir leak" {
    const alloc = std.testing.allocator;
    const Mock = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn forbiddenHdStats(_: *anyopaque, _: *hyperdrive.HyperdriveCStats) callconv(.c) i32 {
            @panic("formatHealthJson MUST read cached HealthSnapshot.hyperdrive, not call C ABI on HTTP threads");
        }
        fn forbiddenOrbStats(_: *anyopaque, _: *cabi.StrataQwenOrbitalStats) callconv(.c) i32 {
            @panic("formatHealthJson MUST read cached HealthSnapshot.orbital_stats, not call C ABI on HTTP threads");
        }
    };
    var dummy: u8 = 0;
    var lib: cabi.StrataLib = undefined;
    lib.strata_prefix_free = &Mock.freeFn;
    lib.strata_get_vision_info = null;
    lib.strata_get_vision_mode = null;
    lib.strata_get_hyperdrive_stats = &Mock.forbiddenHdStats;
    lib.strata_get_solospec_status = null;
    lib.strata_qwen_orbital_get_stats = &Mock.forbiddenOrbStats;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = eng_mod.NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 32768 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"secret-model"} },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = eng_mod.PrefixCache.init(alloc, &lib, @ptrCast(&dummy), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*eng_mod.GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
        .cached_orbital_stats = .{
            .orbital_blocks_injected_total = 99,
            .orbital_calls_total = 12,
            .orbital_evictions_total = 3,
            .orbital_rejects_total = 0,
        },
    };
    defer {
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(base_dir);
    const base_fd = try std.posix.open(base_dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0);
    defer std.posix.close(base_fd);
    try std.posix.fchmod(base_fd, 0o700);

    var mgr = try @import("glimmer_orbital_sessions.zig").SessionManager.init(alloc, base_dir);
    defer mgr.deinit();

    var ctx = ServerCtx{
        .allocator = alloc,
        .engine = &eng,
        .valid_keys = &.{"k1"},
        .admin_keys = &.{},
        .req_counter = std.atomic.Value(u64).init(1),
        .orbital_is_lossy_tier = true,
        .orbital_lazy_prefill = true,
        .orbital_session_mgr = mgr,
        .orbital_c2c = .{ .armed = true },
    };

    // 1. Unauthenticated minimal health JSON never leaks models, prefix_cache_disk, or orbital stats
    const min_res = try formatHealthJsonEx(alloc, &ctx, false);
    defer alloc.free(min_res.json);
    try std.testing.expect(min_res.ok);
    try std.testing.expectEqualStrings("{\"status\":\"ok\"}", min_res.json);

    // 2. Authenticated health JSON reads cached HealthSnapshot.orbital_stats (does not panic!) and omits raw dir path
    const full_res = try formatHealthJsonEx(alloc, &ctx, true);
    defer alloc.free(full_res.json);
    try std.testing.expect(full_res.ok);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"orbital_blocks_injected_total\":99") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"orbital_calls_total\":12") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"prefix_cache_disk\":{\"enabled\":false,\"entries\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"dir\":") == null);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"sleeping\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"sleep_level\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_res.json, "\"sleep_count\":0") != null);

    // 3. Prometheus /metrics exposes GPU sleep gauges & counters
    const prom = try formatMetricsPrometheus(alloc, &ctx);
    defer alloc.free(prom);
    try std.testing.expect(std.mem.indexOf(u8, prom, "neutr_gpu_sleeping 0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "neutr_gpu_sleep_total 0\n") != null);
}

test "admin_routes: parseSleepLevelFromRequest and hashPrefixId" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(i32, 1), try parseSleepLevelFromRequest(alloc, "/v1/sleep", ""));
    try std.testing.expectEqual(@as(i32, 2), try parseSleepLevelFromRequest(alloc, "/v1/sleep?level=2", ""));
    try std.testing.expectEqual(@as(i32, 1), try parseSleepLevelFromRequest(alloc, "/v1/sleep?foo=bar&level=1", ""));
    try std.testing.expectEqual(@as(i32, 2), try parseSleepLevelFromRequest(alloc, "/v1/sleep", "{\"level\":2}"));
    try std.testing.expectEqual(@as(i32, 2), try parseSleepLevelFromRequest(alloc, "/v1/sleep?level=2", "{\"level\":2}"));
    try std.testing.expectError(error.InvalidSleepLevel, parseSleepLevelFromRequest(alloc, "/v1/sleep?level=3", ""));
    try std.testing.expectError(error.InvalidSleepLevel, parseSleepLevelFromRequest(alloc, "/v1/sleep", "{\"level\":0}"));
    try std.testing.expectError(error.InvalidSleepLevel, parseSleepLevelFromRequest(alloc, "/v1/sleep?level=1", "{\"level\":2}"));
    try std.testing.expectEqual(@as(u64, 0), hashPrefixId(null));
    try std.testing.expectEqual(@as(u64, 0), hashPrefixId("   "));
    try std.testing.expect(hashPrefixId("sess-42") != 0);
    try std.testing.expectEqual(hashPrefixId("sess-42"), hashPrefixId(" sess-42 "));
    try std.testing.expectEqual(http_common.hashPrefixTag("sess-42"), hashPrefixId("sess-42"));
    try std.testing.expectEqual(http_common.hashPrefixTag("  sess-42 \n"), hashPrefixId("sess-42"));
}

test "admin_routes: kv_codec and async_grammar telemetry in authenticated health and metrics, and /v1/prefill exact-prefix 409" {
    const alloc = std.testing.allocator;
    const Mock = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn resetFn(_: *anyopaque) callconv(.c) void {}
        fn prefillFn(_: *anyopaque, _: [*]const i32, _: i32, _: i32, _: ?[*]f32) callconv(.c) i32 {
            return 0;
        }
        fn prefixSaveFn(_: *anyopaque, _: i32) callconv(.c) i32 {
            return 1;
        }
        fn prefixRestoreFn(_: *anyopaque, _: i32) callconv(.c) i32 {
            return 0;
        }
        fn telemFn(_: *anyopaque, ex: *[cabi.CH_COUNT]f32, tl: *[cabi.CH_COUNT]f32) callconv(.c) void {
            @memset(ex, 0.0);
            @memset(tl, 0.0);
        }
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var dummy: u8 = 0;
    var lib: cabi.StrataLib = undefined;
    lib.strata_prefix_free = &Mock.freeFn;
    lib.strata_reset = &Mock.resetFn;
    lib.strata_prefill = &Mock.prefillFn;
    lib.strata_prefix_save = &Mock.prefixSaveFn;
    lib.strata_prefix_restore = &Mock.prefixRestoreFn;
    lib.strata_get_telemetry = &Mock.telemFn;
    lib.strata_get_stats = &Mock.statsFn;
    lib.strata_get_vision_info = null;
    lib.strata_get_vision_mode = null;
    lib.strata_get_hyperdrive_stats = null;
    lib.strata_get_solospec_status = null;
    lib.strata_get_vmm_stats = null;
    lib.strata_get_vmm_warm_cap = null;
    lib.strata_get_fern_dual_bank_stats = null;
    lib.strata_slot_spec_step_batch_ex = null;
    lib.strata_resume_lm_head = null;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = eng_mod.NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .vocab = 16, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"qwen4"} },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = eng_mod.PrefixCache.init(alloc, &lib, @ptrCast(&dummy), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*eng_mod.GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
        .cached_kv_codec_stats = .{
            .mode = 2,
            .green_ctx_active = 1,
            .codec_sms = 4,
            .encode_calls = 10,
            .decode_calls = 8,
            .raw_bytes_total = 1_000_000,
            .compressed_bytes_total = 420_000,
            .crc_errors = 0,
        },
        .kv_codec_stats_valid = true,
        .cached_async_grammar_stats = .{
            .initialized = 1,
            .active_slots = 2,
            .last_fail_closed = 0,
            .gpu_wait_hits = 64,
            .gpu_wait_stalls = 3,
            .gpu_timeouts = 0,
        },
        .async_grammar_stats_valid = true,
    };
    defer {
        for (eng.waiting.items) |wr| wr.release();
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    var ctx = ServerCtx{
        .allocator = alloc,
        .engine = &eng,
        .valid_keys = &.{"k1"},
        .admin_keys = &.{},
        .req_counter = std.atomic.Value(u64).init(1),
    };

    // 1. Authenticated /health includes kv_codec and async_grammar; unauthenticated hides them
    const min_h = try formatHealthJsonEx(alloc, &ctx, false);
    defer alloc.free(min_h.json);
    try std.testing.expectEqualStrings("{\"status\":\"ok\"}", min_h.json);

    const full_h = try formatHealthJsonEx(alloc, &ctx, true);
    defer alloc.free(full_h.json);
    var hp = try std.json.parseFromSlice(std.json.Value, alloc, full_h.json, .{});
    defer hp.deinit();
    const kc = hp.value.object.get("kv_codec").?.object;
    try std.testing.expectEqualStrings("gpu", kc.get("mode").?.string);
    try std.testing.expect(kc.get("green_ctx_active").?.bool);
    try std.testing.expectEqual(@as(i64, 4), kc.get("codec_sms").?.integer);
    try std.testing.expectEqual(@as(i64, 420_000), kc.get("compressed_bytes_total").?.integer);
    const ag = hp.value.object.get("async_grammar").?.object;
    try std.testing.expect(ag.get("initialized").?.bool);
    try std.testing.expectEqual(@as(i64, 2), ag.get("active_slots").?.integer);
    try std.testing.expectEqual(@as(i64, 64), ag.get("gpu_wait_hits").?.integer);

    // 2. /metrics exposes kv_codec gauges and counters
    const prom = try formatMetricsPrometheus(alloc, &ctx);
    defer alloc.free(prom);
    try std.testing.expect(std.mem.indexOf(u8, prom, "neutr_kv_codec_mode 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "neutr_kv_codec_green_ctx_active 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "neutr_kv_codec_compressed_bytes_total 420000\n") != null);

    // 3. POST /v1/prefill validates require_exact_prefix types (400) and returns 409 prefix_cache_miss on miss
    const sock = try std.posix.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
    defer std.posix.close(sock);
    const conn = std.net.Server.Connection{
        .stream = .{ .handle = sock },
        .address = undefined,
    };
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const bad_body = "{\"tokens\":[1,2,3],\"require_exact_prefix\":\"true\"}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, conn, resp.writer(), "POST", "/v1/prefill", "Bearer k1", null, bad_body.len, false, bad_body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 400 Bad Request\r\n"));
    }
    {
        const DrainWorker = struct {
            fn run(e: *eng_mod.NeuTRServingEngine) void {
                var scratch: [16]f32 = [_]f32{0.0} ** 16;
                var tries: usize = 0;
                while (tries < 200) : (tries += 1) {
                    e.cond_mu.lock();
                    const req_opt: ?*eng_mod.GenRequest = if (e.waiting.items.len > 0) e.waiting.orderedRemove(0) else null;
                    e.cond_mu.unlock();
                    if (req_opt) |r| {
                        _ = e.admitRequest(r, false, &scratch);
                        r.release();
                        return;
                    }
                    std.time.sleep(1 * std.time.ns_per_ms);
                }
            }
        };
        const th = try std.Thread.spawn(.{}, DrainWorker.run, .{&eng});
        defer th.join();

        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"tokens\":[1,2,3,4],\"require_exact_prefix\":true}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, conn, resp.writer(), "POST", "/v1/prefill", "Bearer k1", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 409 Conflict\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"conflict_error\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"prefix_cache_miss\"") != null);
    }
}

test "admin_routes: GET/POST /v1/admin/loop_halt_eps auth, validation, and C ABI dispatch" {
    const alloc = std.testing.allocator;
    const State = struct {
        var calls: usize = 0;
        var last_enabled: i32 = -1;
        var last_eps: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn setHaltEpsFn(_: *anyopaque, en: i32, ptr: ?[*]const f32) callconv(.c) i32 {
            calls += 1;
            last_enabled = en;
            if (ptr) |p| {
                for (0..8) |i| last_eps[i] = p[i];
            }
            return 0;
        }
    };
    State.calls = 0;
    State.last_enabled = -1;
    State.last_eps = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    var dummy: u8 = 0;
    var lib: cabi.StrataLib = undefined;
    lib.strata_prefix_free = &State.freeFn;
    lib.strata_set_loop_halt_eps_by_pass = &State.setHaltEpsFn;

    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = eng_mod.NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"qwen4"} },
        .created_ts = 0,
        .max_slots = 4,
        .loop_pack_loaded = true,
        .default_loop_passes = 1,
        .max_loop_passes = 8,
        .prefix_cache = eng_mod.PrefixCache.init(alloc, &lib, @ptrCast(&dummy), 8, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 }),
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

    const dummy_conn: std.net.Server.Connection = undefined;

    // 1. Disabled admin keys -> 403 fail-closed
    {
        var ctx_no_admin = ServerCtx{
            .allocator = alloc,
            .engine = &eng,
            .valid_keys = &.{"user-key"},
            .admin_keys = &.{},
            .req_counter = std.atomic.Value(u64).init(1),
        };
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"enabled\":true,\"eps_by_pass\":[0,0,0,0.1416,0.3848,0.4553,0.342,0]}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx_no_admin, dummy_conn, resp.writer(), "POST", "/v1/admin/loop_halt_eps", "Bearer user-key", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 403 Forbidden\r\n"));
    }

    var ctx = ServerCtx{
        .allocator = alloc,
        .engine = &eng,
        .valid_keys = &.{"user-key"},
        .admin_keys = &.{"admin-secret"},
        .req_counter = std.atomic.Value(u64).init(1),
    };

    // 2. User key rejected -> 401
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"enabled\":true,\"eps_by_pass\":[0,0,0,0.1416,0.3848,0.4553,0.342,0]}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/admin/loop_halt_eps", "Bearer user-key", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 401 Unauthorized\r\n"));
    }

    // 3. Reject non-zero Pass-1 eps[0] -> 400
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"enabled\":true,\"eps_by_pass\":[0.05,0,0,0.1416,0.3848,0.4553,0.342,0]}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/admin/loop_halt_eps", "Bearer admin-secret", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expectEqual(@as(usize, 0), State.calls);
    }

    // 4. Reject negative entry and wrong length -> 400
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"enabled\":true,\"eps_by_pass\":[0,-0.1,0,0.1416,0.3848,0.4553,0.342,0]}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/admin/loop_halt_eps", "Bearer admin-secret", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 400 Bad Request\r\n"));
    }
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"enabled\":true,\"eps_by_pass\":[0,0,0]}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/admin/loop_halt_eps", "Bearer admin-secret", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 400 Bad Request\r\n"));
    }

    // 5. Valid POST succeeds -> 200 and dispatches exact schedule to C ABI
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        const body = "{\"enabled\":true,\"eps_by_pass\":[0.0,0.0,0.0,0.1416,0.3848,0.4553,0.3420,0.0]}";
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, dummy_conn, resp.writer(), "POST", "/v1/admin/loop_halt_eps", "Bearer admin-secret", null, body.len, false, body));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(usize, 1), State.calls);
        try std.testing.expectEqual(@as(i32, 1), State.last_enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), State.last_eps[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.1416), State.last_eps[3], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.4553), State.last_eps[5], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.3420), State.last_eps[6], 1e-5);
    }

    // 6. GET returns active schedule
    {
        var resp = std.ArrayList(u8).init(alloc);
        defer resp.deinit();
        try std.testing.expect(tryHandlePrefillRoute(alloc, &ctx, dummy_conn, resp.writer(), "GET", "/v1/admin/loop_halt_eps", null, "admin-secret", 0, false, ""));
        try std.testing.expect(std.mem.startsWith(u8, resp.items, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "\"enabled\":true") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp.items, "0.141600") != null);
    }
}
