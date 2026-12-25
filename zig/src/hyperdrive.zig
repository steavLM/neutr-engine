// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// hyperdrive.zig — Wave 11 NeuTR-Strata Hyperdrive Tier Presets, Non-Overwrite
// Environment Defaults & `/health` Telemetry Formatting (Zero External Deps)
// =============================================================================
// Coordinates beyond-lossless quality/speed Pareto presets for NVIDIA DGX Spark
// (GB10 sm_121a) while guaranteeing strict zero-touch isolation for production
// lossless serving (`:8085`, tier = `.lossless`):
//
//   - `.lossless`     : Sets ZERO env vars (0.0 KL production `:8085` invariant).
//   - `.warp`         : Mild lenient verification + soft router mass pruning +
//                       64K target shortlist (minimal KL, high safety margin).
//   - `.superluminal` : Production `:8086` speed tier (lenient eps=0.85,
//                       tau=0.84, min_k=4, 8 skipped MoE layers, 48K shortlist,
//                       FP4 activation prefill, recommended draft_k=11).
//   - `.singularity`  : Maximum throughput frontier (eps=1.60, tau=0.74,
//                       min_k=3, 12 skipped MoE layers, 32K shortlist,
//                       recommended draft_k=15).
//
// Env var names are 1:1 aligned with Wave 11 sibling CUDA headers:
//   - Lane H1 (`strata_hyperdrive_spec.cuh`):
//       `STRATA_HYPERDRIVE_PRESET`, `STRATA_NO_HYPERDRIVE`,
//       `STRATA_SPEC_LENIENT_EPS`, `STRATA_SPEC_LENIENT_PFLOOR`,
//       `STRATA_SPEC_LENIENT_STREAK`, `STRATA_TRUST_BURST_P`
//   - Lane H2 (`strata_hyperdrive_sparsity.cuh` + `strata_qwen38_flash.cu`):
//       `STRATA_MOE_MASS_TAU`, `STRATA_MOE_MASS_THRESH`, `STRATA_MOE_MIN_K`,
//       `STRATA_PREFILL_TOP_K`, `STRATA_MOE_UNION_BUDGET` (`STRATA_MOE_UNION_CAP`),
//       `STRATA_MOE_SKIP_COUNT` (`STRATA_MOE_SKIP_MASK`)
//   - Lane H3 (`strata_hyperdrive_lmhead.cuh`):
//       `STRATA_TARGET_SHORTLIST`
//   - Galaxy / Blackwell Prefill (`strata_galaxy_spec.cuh`, `ggml_quant_kernels.cuh`):
//       `STRATA_DYN_PMIN`, `STRATA_FP4_ACT_PREFILL`
//
// All env var mutations use POSIX `setenv(..., overwrite = 0)` so explicit user
// environment variables ALWAYS override preset defaults.
// =============================================================================

const std = @import("std");
const http_common = @import("server_http_common.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

pub const Tier = enum(u8) {
    lossless = 0,
    warp = 1,
    superluminal = 2,
    singularity = 3,

    pub fn asStr(self: Tier) []const u8 {
        return switch (self) {
            .lossless => "lossless",
            .warp => "warp",
            .superluminal => "superluminal",
            .singularity => "singularity",
        };
    }

    pub fn asStrZ(self: Tier) [:0]const u8 {
        return switch (self) {
            .lossless => "lossless",
            .warp => "warp",
            .superluminal => "superluminal",
            .singularity => "singularity",
        };
    }

    pub fn isLossy(self: Tier) bool {
        return self != .lossless;
    }

    pub fn parse(s: []const u8) ?Tier {
        return parseTier(s);
    }
};

pub const PresetConfig = struct {
    tier: Tier = .lossless,
    spec_lenient_eps: f32 = 0.0,
    spec_lenient_pfloor: f32 = 0.15,
    spec_lenient_streak: i32 = 0,
    trust_burst_p: f32 = 0.0,
    moe_mass_tau: f32 = 0.0,
    moe_min_k: i32 = 8,
    moe_prefill_k: i32 = 0,
    moe_union_cap_per_req: i32 = 0,
    moe_union_cap_max: i32 = 0,
    moe_skip_count: u8 = 0,
    target_shortlist_v: i32 = 0,
    dyn_pmin: bool = false,
    use_fp4_act_prefill: bool = false,
    recommended_draft_k: i32 = 7,
};

/// Canonical list of every `STRATA_*` environment variable that `applyEnvDefaults`
/// may populate for non-lossless tiers (all written with `overwrite = 0`).
pub const ENV_VAR_NAMES = [_][:0]const u8{
    "STRATA_HYPERDRIVE_PRESET",
    "STRATA_SPEC_LENIENT_EPS",
    "STRATA_SPEC_LENIENT_PFLOOR",
    "STRATA_SPEC_LENIENT_STREAK",
    "STRATA_TRUST_BURST_P",
    "STRATA_MOE_MASS_TAU",
    "STRATA_MOE_MASS_THRESH",
    "STRATA_MOE_MIN_K",
    "STRATA_PREFILL_TOP_K",
    "STRATA_MOE_UNION_BUDGET",
    "STRATA_MOE_SKIP_COUNT",
    "STRATA_TARGET_SHORTLIST",
    "STRATA_DYN_PMIN",
    "STRATA_FP4_ACT_PREFILL",
};

pub const DEFAULT_UNION_CAP_MAX: i32 = 64;

/// Parse a Hyperdrive tier name (case-insensitive, surrounding whitespace trimmed).
/// Accepts canonical tier names (`lossless`, `warp`, `superluminal`, `singularity`)
/// plus safe lossless aliases (`exact`, `off`, `none`).
pub fn parseTier(s: []const u8) ?Tier {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (std.ascii.eqlIgnoreCase(trimmed, "lossless") or
        std.ascii.eqlIgnoreCase(trimmed, "exact") or
        std.ascii.eqlIgnoreCase(trimmed, "off") or
        std.ascii.eqlIgnoreCase(trimmed, "none"))
    {
        return .lossless;
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "warp")) return .warp;
    if (std.ascii.eqlIgnoreCase(trimmed, "superluminal")) return .superluminal;
    if (std.ascii.eqlIgnoreCase(trimmed, "singularity")) return .singularity;
    return null;
}

/// Returns true if the global hard kill-switch `STRATA_NO_HYPERDRIVE=1` is active.
pub fn isKillSwitchActive() bool {
    return http_common.envI32("STRATA_NO_HYPERDRIVE", 0) != 0;
}

/// Resolve default startup tier from optional `STRATA_HYPERDRIVE_PRESET` /
/// `STRATA_HYPERDRIVE` env value (mirrors `resolveDefaultVisionMode` in `main.zig`;
/// defaults strictly to `.lossless` and honors `STRATA_NO_HYPERDRIVE=1`).
pub fn resolveDefaultTier(env_val: ?[]const u8) Tier {
    if (isKillSwitchActive()) return .lossless;
    if (env_val) |ev| {
        if (parseTier(ev)) |t| return t;
    }
    return .lossless;
}

/// Return the canonical Wave 11 Hyperdrive preset configuration for `t`.
pub fn forTier(t: Tier) PresetConfig {
    return switch (t) {
        .lossless => .{
            .tier = .lossless,
            .spec_lenient_eps = 0.0,
            .spec_lenient_pfloor = 0.15,
            .spec_lenient_streak = 0,
            .trust_burst_p = 0.0,
            .moe_mass_tau = 0.0,
            .moe_min_k = 8,
            .moe_prefill_k = 0,
            .moe_union_cap_per_req = 0,
            .moe_union_cap_max = 0,
            .moe_skip_count = 0,
            .target_shortlist_v = 0,
            .dyn_pmin = false,
            .use_fp4_act_prefill = false,
            .recommended_draft_k = 7,
        },
        .warp => .{
            .tier = .warp,
            .spec_lenient_eps = 0.35,
            .spec_lenient_pfloor = 0.22,
            .spec_lenient_streak = 2,
            .trust_burst_p = 0.95,
            .moe_mass_tau = 0.94,
            .moe_min_k = 4,
            .moe_prefill_k = 6,
            .moe_union_cap_per_req = 24,
            .moe_union_cap_max = 128,
            .moe_skip_count = 0,
            .target_shortlist_v = 65536,
            .dyn_pmin = false,
            .use_fp4_act_prefill = false,
            .recommended_draft_k = 7,
        },
        .superluminal => .{
            .tier = .superluminal,
            .spec_lenient_eps = 0.85,
            .spec_lenient_pfloor = 0.12,
            .spec_lenient_streak = 4,
            .trust_burst_p = 0.92,
            .moe_mass_tau = 0.88,
            .moe_min_k = 4,
            .moe_prefill_k = 5,
            .moe_union_cap_per_req = 20,
            .moe_union_cap_max = 128,
            .moe_skip_count = 4,
            .target_shortlist_v = 49152,
            .dyn_pmin = false,
            .use_fp4_act_prefill = true,
            .recommended_draft_k = 11,
        },
        .singularity => .{
            .tier = .singularity,
            .spec_lenient_eps = 1.60,
            .spec_lenient_pfloor = 0.05,
            .spec_lenient_streak = 0,
            .trust_burst_p = 0.84,
            .moe_mass_tau = 0.78,
            .moe_min_k = 3,
            .moe_prefill_k = 4,
            .moe_union_cap_per_req = 14,
            .moe_union_cap_max = 64,
            .moe_skip_count = 8,
            .target_shortlist_v = 32768,
            .dyn_pmin = false,
            .use_fp4_act_prefill = true,
            .recommended_draft_k = 15,
        },
    };
}

fn formatFloatZ(buf: *[32]u8, v: f32) [:0]const u8 {
    const raw = std.fmt.bufPrintZ(buf, "{d:.4}", .{@as(f64, v)}) catch return "0.00";
    // Trim trailing fractional zeros while preserving at least 2 decimal places (e.g. 0.35, 1.60, 0.125).
    if (std.mem.indexOfScalar(u8, raw, '.')) |dot_idx| {
        var end: usize = raw.len;
        const min_end = @min(raw.len, dot_idx + 3);
        while (end > min_end and buf[end - 1] == '0') {
            end -= 1;
        }
        buf[end] = 0;
        return buf[0..end :0];
    }
    return raw;
}

inline fn setEnvDefaultZ(name: [:0]const u8, value: [:0]const u8) void {
    _ = setenv(name.ptr, value.ptr, 0);
}

fn setEnvDefaultFloat(name: [:0]const u8, value: f32) void {
    var buf: [32]u8 = undefined;
    const z = formatFloatZ(&buf, value);
    setEnvDefaultZ(name, z);
}

fn setEnvDefaultInt(name: [:0]const u8, value: i64) void {
    var buf: [32]u8 = undefined;
    const z = std.fmt.bufPrintZ(&buf, "{d}", .{value}) catch return;
    setEnvDefaultZ(name, z);
}

/// Apply `STRATA_*` environment defaults for `cfg` using `setenv(..., overwrite = 0)`.
///
/// Guarantees:
/// 1. When `cfg.tier == .lossless` (or `STRATA_NO_HYPERDRIVE=1`), NO environment
///    variables are set (production `:8085` remains 100% bit-exact untouched).
/// 2. Any `STRATA_*` variable already present in the process environment is NEVER overwritten,
///    so explicit user overrides always win over tier presets.
pub fn applyEnvDefaults(cfg: PresetConfig) void {
    if (cfg.tier == .lossless or isKillSwitchActive()) return;

    setEnvDefaultZ("STRATA_HYPERDRIVE_PRESET", cfg.tier.asStrZ());

    if (cfg.spec_lenient_eps > 0.0) {
        setEnvDefaultFloat("STRATA_SPEC_LENIENT_EPS", cfg.spec_lenient_eps);
        setEnvDefaultFloat("STRATA_SPEC_LENIENT_PFLOOR", cfg.spec_lenient_pfloor);
        setEnvDefaultInt("STRATA_SPEC_LENIENT_STREAK", cfg.spec_lenient_streak);
    }
    if (cfg.trust_burst_p > 0.0) {
        setEnvDefaultFloat("STRATA_TRUST_BURST_P", cfg.trust_burst_p);
    }
    if (cfg.moe_mass_tau > 0.0) {
        const has_tau = (http_common.envStr("STRATA_MOE_MASS_TAU") != null);
        const has_thresh = (http_common.envStr("STRATA_MOE_MASS_THRESH") != null);
        if (!has_tau and !has_thresh) {
            setEnvDefaultFloat("STRATA_MOE_MASS_TAU", cfg.moe_mass_tau);
            setEnvDefaultFloat("STRATA_MOE_MASS_THRESH", cfg.moe_mass_tau);
        }
        setEnvDefaultInt("STRATA_MOE_MIN_K", cfg.moe_min_k);
    }
    if (cfg.moe_prefill_k > 0) {
        setEnvDefaultInt("STRATA_PREFILL_TOP_K", cfg.moe_prefill_k);
    }
    if (cfg.moe_union_cap_per_req > 0) {
        if (http_common.envStr("STRATA_MOE_UNION_CAP") == null) {
            const cap_max: i32 = if (cfg.moe_union_cap_max > 0) cfg.moe_union_cap_max else DEFAULT_UNION_CAP_MAX;
            var ubuf: [32]u8 = undefined;
            const uz = std.fmt.bufPrintZ(&ubuf, "{d}:{d}", .{
                cfg.moe_union_cap_per_req,
                cap_max,
            }) catch return;
            setEnvDefaultZ("STRATA_MOE_UNION_BUDGET", uz);
        }
    }
    if (cfg.moe_skip_count > 0) {
        if (http_common.envStr("STRATA_MOE_SKIP_MASK") == null) {
            setEnvDefaultInt("STRATA_MOE_SKIP_COUNT", cfg.moe_skip_count);
        }
    }
    if (cfg.target_shortlist_v > 0) {
        setEnvDefaultInt("STRATA_TARGET_SHORTLIST", cfg.target_shortlist_v);
    }
    if (cfg.dyn_pmin) {
        setEnvDefaultZ("STRATA_DYN_PMIN", "1");
    }
    if (cfg.use_fp4_act_prefill) {
        setEnvDefaultZ("STRATA_FP4_ACT_PREFILL", "1");
    }
}

/// Resolve `draft_k` when `--hyperdrive` is paired with optional explicit `--draft-k`.
/// Explicit `--draft-k` always wins; `.lossless` preserves `default_draft_k` untouched;
/// non-lossless tiers adopt `cfg.recommended_draft_k`.
pub fn resolveDraftK(cfg: PresetConfig, explicit_draft_k: ?i32, default_draft_k: i32) i32 {
    if (explicit_draft_k) |k| return k;
    if (cfg.tier == .lossless or isKillSwitchActive()) return default_draft_k;
    return cfg.recommended_draft_k;
}

fn parseEnvShortlist(name: [:0]const u8, fallback: i32) i32 {
    const t = http_common.envStr(name) orelse return fallback;
    if (std.ascii.eqlIgnoreCase(t, "0") or std.ascii.eqlIgnoreCase(t, "off") or
        std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "no")) return 0;
    if (std.ascii.eqlIgnoreCase(t, "32k")) return 32768;
    if (std.ascii.eqlIgnoreCase(t, "48k")) return 49152;
    if (std.ascii.eqlIgnoreCase(t, "64k")) return 65536;
    if (std.ascii.eqlIgnoreCase(t, "96k")) return 98304;
    return std.fmt.parseInt(i32, t, 10) catch fallback;
}

/// Reflect live process environment overrides on top of `base` (useful for startup
/// logging and `/health` reporting after `applyEnvDefaults`).
pub fn resolveEffectiveConfig(base: PresetConfig) PresetConfig {
    if (isKillSwitchActive()) return forTier(.lossless);
    var out = base;
    out.spec_lenient_eps = http_common.envF32("STRATA_SPEC_LENIENT_EPS", base.spec_lenient_eps);
    out.spec_lenient_pfloor = http_common.envF32("STRATA_SPEC_LENIENT_PFLOOR", base.spec_lenient_pfloor);
    out.spec_lenient_streak = http_common.envI32("STRATA_SPEC_LENIENT_STREAK", base.spec_lenient_streak);
    out.trust_burst_p = http_common.envF32("STRATA_TRUST_BURST_P", base.trust_burst_p);
    out.moe_mass_tau = if (http_common.envStr("STRATA_MOE_MASS_TAU") != null)
        http_common.envF32("STRATA_MOE_MASS_TAU", base.moe_mass_tau)
    else
        http_common.envF32("STRATA_MOE_MASS_THRESH", base.moe_mass_tau);
    out.moe_min_k = http_common.envI32("STRATA_MOE_MIN_K", base.moe_min_k);
    out.moe_prefill_k = http_common.envI32("STRATA_PREFILL_TOP_K", base.moe_prefill_k);
    if (http_common.envStr("STRATA_MOE_UNION_CAP") orelse http_common.envStr("STRATA_MOE_UNION_BUDGET")) |trimmed| {
        if (std.mem.indexOfScalar(u8, trimmed, ':')) |colon| {
            if (std.fmt.parseInt(i32, trimmed[0..colon], 10)) |v| {
                if (v >= 0) out.moe_union_cap_per_req = v;
            } else |_| {}
            if (std.fmt.parseInt(i32, trimmed[colon + 1 ..], 10)) |vmax| {
                if (vmax >= 0) out.moe_union_cap_max = vmax;
            } else |_| {}
        } else {
            if (std.fmt.parseInt(i32, trimmed, 10)) |v| {
                if (v >= 0) out.moe_union_cap_per_req = v;
            } else |_| {}
        }
    }
    const skip_i32 = http_common.envI32("STRATA_MOE_SKIP_COUNT", @as(i32, base.moe_skip_count));
    if (skip_i32 >= 0 and skip_i32 <= 255) {
        out.moe_skip_count = @intCast(skip_i32);
    }
    out.target_shortlist_v = parseEnvShortlist("STRATA_TARGET_SHORTLIST", base.target_shortlist_v);
    out.dyn_pmin = http_common.envBool("STRATA_DYN_PMIN", base.dyn_pmin);
    out.use_fp4_act_prefill = http_common.envBool("STRATA_FP4_ACT_PREFILL", base.use_fp4_act_prefill);
    return out;
}

// =============================================================================
// `/health` Hyperdrive Telemetry Struct & JSON Formatter
// =============================================================================

/// Optional C-ABI POD struct for future `strata_get_hyperdrive_stats` export.
pub const HyperdriveCStats = extern struct {
    lenient_accepts: u64 = 0,
    exact_accepts: u64 = 0,
    mean_lenient_nll: f64 = 0.0,
    avg_k_eff: f64 = 8.0,
    skipped_moe_layers: i32 = 0,
    shortlist_vocab: i32 = 0,
    shortlist_fallbacks: u64 = 0,
    lenient_eps: f32 = 0.0,
    pad0: u32 = 0,
};

pub const HyperdriveHealthStats = struct {
    tier: Tier = .lossless,
    lenient_eps: f32 = 0.0,
    lenient_accepts: u64 = 0,
    exact_accepts: u64 = 0,
    mean_lenient_nll: f64 = 0.0,
    avg_k_eff: f64 = 8.0,
    skipped_moe_layers: u8 = 0,
    shortlist_vocab: i32 = 0,
    shortlist_fallbacks: u64 = 0,

    pub fn fromPreset(cfg: PresetConfig) HyperdriveHealthStats {
        return .{
            .tier = cfg.tier,
            .lenient_eps = cfg.spec_lenient_eps,
            .lenient_accepts = 0,
            .exact_accepts = 0,
            .mean_lenient_nll = 0.0,
            .avg_k_eff = if (cfg.tier == .lossless) 8.0 else @as(f64, @floatFromInt(cfg.moe_min_k)),
            .skipped_moe_layers = cfg.moe_skip_count,
            .shortlist_vocab = cfg.target_shortlist_v,
            .shortlist_fallbacks = 0,
        };
    }

    pub fn fromCStats(cfg: PresetConfig, c: HyperdriveCStats) HyperdriveHealthStats {
        const clamped_skip: u8 = if (c.skipped_moe_layers <= 0)
            0
        else if (c.skipped_moe_layers >= 255)
            255
        else
            @intCast(c.skipped_moe_layers);
        return .{
            .tier = cfg.tier,
            .lenient_eps = if (c.lenient_eps > 0.0 or cfg.tier == .lossless) c.lenient_eps else cfg.spec_lenient_eps,
            .lenient_accepts = c.lenient_accepts,
            .exact_accepts = c.exact_accepts,
            .mean_lenient_nll = c.mean_lenient_nll,
            .avg_k_eff = if (c.avg_k_eff > 0.0) c.avg_k_eff else @as(f64, @floatFromInt(cfg.moe_min_k)),
            .skipped_moe_layers = clamped_skip,
            .shortlist_vocab = c.shortlist_vocab,
            .shortlist_fallbacks = c.shortlist_fallbacks,
        };
    }
};

inline fn finiteOrZero(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

/// Write the JSON object payload for `/health`'s `"hyperdrive"` section:
/// `{"tier":"...","lenient_eps":...,"lenient_accepts":...,"exact_accepts":...,`
/// `"mean_lenient_nll":...,"avg_k_eff":...,"skipped_moe_layers":...,`
/// `"shortlist_vocab":...,"shortlist_fallbacks":...}`
pub fn writeHealthJson(w: anytype, stats: HyperdriveHealthStats) !void {
    try w.print(
        "{{\"tier\":\"{s}\",\"lenient_eps\":{d:.3},\"lenient_accepts\":{d},\"exact_accepts\":{d}," ++
            "\"mean_lenient_nll\":{d:.4},\"avg_k_eff\":{d:.2},\"skipped_moe_layers\":{d}," ++
            "\"shortlist_vocab\":{d},\"shortlist_fallbacks\":{d}}}",
        .{
            stats.tier.asStr(),
            finiteOrZero(@as(f64, stats.lenient_eps)),
            stats.lenient_accepts,
            stats.exact_accepts,
            finiteOrZero(stats.mean_lenient_nll),
            finiteOrZero(stats.avg_k_eff),
            stats.skipped_moe_layers,
            stats.shortlist_vocab,
            stats.shortlist_fallbacks,
        },
    );
}

/// Convenience helper writing `"hyperdrive":{...}` for direct splicing into `/health`.
pub fn writeHealthFieldJson(w: anytype, stats: HyperdriveHealthStats) !void {
    try w.writeAll("\"hyperdrive\":");
    try writeHealthJson(w, stats);
}

// =============================================================================
// Unit Tests
// =============================================================================

fn clearHyperdriveEnv() void {
    for (ENV_VAR_NAMES) |name| {
        _ = unsetenv(name.ptr);
    }
    _ = unsetenv("STRATA_NO_HYPERDRIVE");
    _ = unsetenv("STRATA_HYPERDRIVE");
    _ = unsetenv("STRATA_MOE_UNION_CAP");
    _ = unsetenv("STRATA_MOE_SKIP_MASK");
}

test "forTier returns exact Wave 11 Hyperdrive preset values for all 4 tiers" {
    const loss = forTier(.lossless);
    try std.testing.expectEqual(Tier.lossless, loss.tier);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), loss.spec_lenient_eps, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), loss.spec_lenient_pfloor, 1e-6);
    try std.testing.expectEqual(@as(i32, 0), loss.spec_lenient_streak);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), loss.trust_burst_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), loss.moe_mass_tau, 1e-6);
    try std.testing.expectEqual(@as(i32, 8), loss.moe_min_k);
    try std.testing.expectEqual(@as(i32, 0), loss.moe_prefill_k);
    try std.testing.expectEqual(@as(i32, 0), loss.moe_union_cap_per_req);
    try std.testing.expectEqual(@as(i32, 0), loss.moe_union_cap_max);
    try std.testing.expectEqual(@as(u8, 0), loss.moe_skip_count);
    try std.testing.expectEqual(@as(i32, 0), loss.target_shortlist_v);
    try std.testing.expect(!loss.dyn_pmin);
    try std.testing.expect(!loss.use_fp4_act_prefill);
    try std.testing.expectEqual(@as(i32, 7), loss.recommended_draft_k);
    try std.testing.expect(!loss.tier.isLossy());

    const warp = forTier(.warp);
    try std.testing.expectEqual(Tier.warp, warp.tier);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), warp.spec_lenient_eps, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.22), warp.spec_lenient_pfloor, 1e-6);
    try std.testing.expectEqual(@as(i32, 2), warp.spec_lenient_streak);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), warp.trust_burst_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.94), warp.moe_mass_tau, 1e-6);
    try std.testing.expectEqual(@as(i32, 4), warp.moe_min_k);
    try std.testing.expectEqual(@as(i32, 6), warp.moe_prefill_k);
    try std.testing.expectEqual(@as(i32, 24), warp.moe_union_cap_per_req);
    try std.testing.expectEqual(@as(i32, 128), warp.moe_union_cap_max);
    try std.testing.expectEqual(@as(u8, 0), warp.moe_skip_count);
    try std.testing.expectEqual(@as(i32, 65536), warp.target_shortlist_v);
    try std.testing.expect(!warp.dyn_pmin);
    try std.testing.expect(!warp.use_fp4_act_prefill);
    try std.testing.expectEqual(@as(i32, 7), warp.recommended_draft_k);
    try std.testing.expect(warp.tier.isLossy());

    const sup = forTier(.superluminal);
    try std.testing.expectEqual(Tier.superluminal, sup.tier);
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), sup.spec_lenient_eps, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.12), sup.spec_lenient_pfloor, 1e-6);
    try std.testing.expectEqual(@as(i32, 4), sup.spec_lenient_streak);
    try std.testing.expectApproxEqAbs(@as(f32, 0.92), sup.trust_burst_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.88), sup.moe_mass_tau, 1e-6);
    try std.testing.expectEqual(@as(i32, 4), sup.moe_min_k);
    try std.testing.expectEqual(@as(i32, 5), sup.moe_prefill_k);
    try std.testing.expectEqual(@as(i32, 20), sup.moe_union_cap_per_req);
    try std.testing.expectEqual(@as(i32, 128), sup.moe_union_cap_max);
    try std.testing.expectEqual(@as(u8, 4), sup.moe_skip_count);
    try std.testing.expectEqual(@as(i32, 49152), sup.target_shortlist_v);
    try std.testing.expect(!sup.dyn_pmin);
    try std.testing.expect(sup.use_fp4_act_prefill);
    try std.testing.expectEqual(@as(i32, 11), sup.recommended_draft_k);

    const sing = forTier(.singularity);
    try std.testing.expectEqual(Tier.singularity, sing.tier);
    try std.testing.expectApproxEqAbs(@as(f32, 1.60), sing.spec_lenient_eps, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), sing.spec_lenient_pfloor, 1e-6);
    try std.testing.expectEqual(@as(i32, 0), sing.spec_lenient_streak);
    try std.testing.expectApproxEqAbs(@as(f32, 0.84), sing.trust_burst_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.78), sing.moe_mass_tau, 1e-6);
    try std.testing.expectEqual(@as(i32, 3), sing.moe_min_k);
    try std.testing.expectEqual(@as(i32, 4), sing.moe_prefill_k);
    try std.testing.expectEqual(@as(i32, 14), sing.moe_union_cap_per_req);
    try std.testing.expectEqual(@as(i32, 64), sing.moe_union_cap_max);
    try std.testing.expectEqual(@as(u8, 8), sing.moe_skip_count);
    try std.testing.expectEqual(@as(i32, 32768), sing.target_shortlist_v);
    try std.testing.expect(!sing.dyn_pmin);
    try std.testing.expect(sing.use_fp4_act_prefill);
    try std.testing.expectEqual(@as(i32, 15), sing.recommended_draft_k);
}

test "parseTier handles case-insensitivity, trimming, aliases, and invalid inputs" {
    try std.testing.expectEqual(@as(?Tier, .lossless), parseTier("lossless"));
    try std.testing.expectEqual(@as(?Tier, .lossless), parseTier("LOSSLESS"));
    try std.testing.expectEqual(@as(?Tier, .lossless), parseTier("  Exact\n"));
    try std.testing.expectEqual(@as(?Tier, .lossless), parseTier("off"));
    try std.testing.expectEqual(@as(?Tier, .lossless), parseTier("NONE"));
    try std.testing.expectEqual(@as(?Tier, .warp), parseTier("warp"));
    try std.testing.expectEqual(@as(?Tier, .warp), parseTier("WaRp"));
    try std.testing.expectEqual(@as(?Tier, .warp), parseTier("\tWARP "));
    try std.testing.expectEqual(@as(?Tier, .superluminal), parseTier("superluminal"));
    try std.testing.expectEqual(@as(?Tier, .superluminal), parseTier("SuperLuminal"));
    try std.testing.expectEqual(@as(?Tier, .singularity), parseTier("SINGULARITY"));
    try std.testing.expectEqual(@as(?Tier, .singularity), Tier.parse("singularity"));

    // Reject unknown / malformed values cleanly
    try std.testing.expectEqual(@as(?Tier, null), parseTier(""));
    try std.testing.expectEqual(@as(?Tier, null), parseTier("   \t\r\n"));
    try std.testing.expectEqual(@as(?Tier, null), parseTier("turbo"));
    try std.testing.expectEqual(@as(?Tier, null), parseTier("ludicrous"));
    try std.testing.expectEqual(@as(?Tier, null), parseTier("warp2"));
    try std.testing.expectEqual(@as(?Tier, null), parseTier("super"));
}

test "applyEnvDefaults sets NOTHING for lossless and honors STRATA_NO_HYPERDRIVE=1 kill-switch" {
    clearHyperdriveEnv();
    defer clearHyperdriveEnv();

    applyEnvDefaults(forTier(.lossless));
    for (ENV_VAR_NAMES) |name| {
        try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr(name));
    }

    // Hard kill-switch prevents even singularity from setting any env var
    _ = setenv("STRATA_NO_HYPERDRIVE", "1", 1);
    applyEnvDefaults(forTier(.singularity));
    for (ENV_VAR_NAMES) |name| {
        try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr(name));
    }
    try std.testing.expectEqual(Tier.lossless, resolveDefaultTier("superluminal"));
    try std.testing.expectEqual(Tier.lossless, resolveEffectiveConfig(forTier(.superluminal)).tier);
}

test "applyEnvDefaults populates exact Lane H1/H2/H3 STRATA_* env vars for warp, superluminal, and singularity" {
    // 1. Warp (note use_fp4_act_prefill == false -> STRATA_FP4_ACT_PREFILL stays unset)
    clearHyperdriveEnv();
    defer clearHyperdriveEnv();
    applyEnvDefaults(forTier(.warp));

    try std.testing.expectEqualStrings("warp", http_common.envStr("STRATA_HYPERDRIVE_PRESET").?);
    try std.testing.expectEqualStrings("0.35", http_common.envStr("STRATA_SPEC_LENIENT_EPS").?);
    try std.testing.expectEqualStrings("0.22", http_common.envStr("STRATA_SPEC_LENIENT_PFLOOR").?);
    try std.testing.expectEqualStrings("2", http_common.envStr("STRATA_SPEC_LENIENT_STREAK").?);
    try std.testing.expectEqualStrings("0.95", http_common.envStr("STRATA_TRUST_BURST_P").?);
    try std.testing.expectEqualStrings("0.94", http_common.envStr("STRATA_MOE_MASS_TAU").?);
    try std.testing.expectEqualStrings("0.94", http_common.envStr("STRATA_MOE_MASS_THRESH").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_MOE_MIN_K").?);
    try std.testing.expectEqualStrings("6", http_common.envStr("STRATA_PREFILL_TOP_K").?);
    try std.testing.expectEqualStrings("24:128", http_common.envStr("STRATA_MOE_UNION_BUDGET").?);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_MOE_SKIP_COUNT"));
    try std.testing.expectEqualStrings("65536", http_common.envStr("STRATA_TARGET_SHORTLIST").?);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_DYN_PMIN"));
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_FP4_ACT_PREFILL"));

    // 2. Superluminal
    clearHyperdriveEnv();
    applyEnvDefaults(forTier(.superluminal));

    try std.testing.expectEqualStrings("superluminal", http_common.envStr("STRATA_HYPERDRIVE_PRESET").?);
    try std.testing.expectEqualStrings("0.85", http_common.envStr("STRATA_SPEC_LENIENT_EPS").?);
    try std.testing.expectEqualStrings("0.12", http_common.envStr("STRATA_SPEC_LENIENT_PFLOOR").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_SPEC_LENIENT_STREAK").?);
    try std.testing.expectEqualStrings("0.92", http_common.envStr("STRATA_TRUST_BURST_P").?);
    try std.testing.expectEqualStrings("0.88", http_common.envStr("STRATA_MOE_MASS_TAU").?);
    try std.testing.expectEqualStrings("0.88", http_common.envStr("STRATA_MOE_MASS_THRESH").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_MOE_MIN_K").?);
    try std.testing.expectEqualStrings("5", http_common.envStr("STRATA_PREFILL_TOP_K").?);
    try std.testing.expectEqualStrings("20:128", http_common.envStr("STRATA_MOE_UNION_BUDGET").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_MOE_SKIP_COUNT").?);
    try std.testing.expectEqualStrings("49152", http_common.envStr("STRATA_TARGET_SHORTLIST").?);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_DYN_PMIN"));
    try std.testing.expectEqualStrings("1", http_common.envStr("STRATA_FP4_ACT_PREFILL").?);

    // 3. Singularity
    clearHyperdriveEnv();
    applyEnvDefaults(forTier(.singularity));

    try std.testing.expectEqualStrings("singularity", http_common.envStr("STRATA_HYPERDRIVE_PRESET").?);
    try std.testing.expectEqualStrings("1.60", http_common.envStr("STRATA_SPEC_LENIENT_EPS").?);
    try std.testing.expectEqualStrings("0.05", http_common.envStr("STRATA_SPEC_LENIENT_PFLOOR").?);
    try std.testing.expectEqualStrings("0", http_common.envStr("STRATA_SPEC_LENIENT_STREAK").?);
    try std.testing.expectEqualStrings("0.84", http_common.envStr("STRATA_TRUST_BURST_P").?);
    try std.testing.expectEqualStrings("0.78", http_common.envStr("STRATA_MOE_MASS_TAU").?);
    try std.testing.expectEqualStrings("0.78", http_common.envStr("STRATA_MOE_MASS_THRESH").?);
    try std.testing.expectEqualStrings("3", http_common.envStr("STRATA_MOE_MIN_K").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_PREFILL_TOP_K").?);
    try std.testing.expectEqualStrings("14:64", http_common.envStr("STRATA_MOE_UNION_BUDGET").?);
    try std.testing.expectEqualStrings("8", http_common.envStr("STRATA_MOE_SKIP_COUNT").?);
    try std.testing.expectEqualStrings("32768", http_common.envStr("STRATA_TARGET_SHORTLIST").?);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_DYN_PMIN"));
    try std.testing.expectEqualStrings("1", http_common.envStr("STRATA_FP4_ACT_PREFILL").?);
}

test "applyEnvDefaults strictly respects non-overwrite semantics (explicit user env always wins)" {
    clearHyperdriveEnv();
    defer clearHyperdriveEnv();

    // User explicitly overrides 5 knobs before server startup
    _ = setenv("STRATA_SPEC_LENIENT_EPS", "0.50", 1);
    _ = setenv("STRATA_MOE_MASS_TAU", "0.90", 1);
    _ = setenv("STRATA_MOE_UNION_BUDGET", "24:96", 1);
    _ = setenv("STRATA_TARGET_SHORTLIST", "64k", 1);
    _ = setenv("STRATA_FP4_ACT_PREFILL", "2", 1);

    const sup = forTier(.superluminal);
    applyEnvDefaults(sup);

    // Explicit user overrides MUST remain intact
    try std.testing.expectEqualStrings("0.50", http_common.envStr("STRATA_SPEC_LENIENT_EPS").?);
    try std.testing.expectEqualStrings("0.90", http_common.envStr("STRATA_MOE_MASS_TAU").?);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_MOE_MASS_THRESH"));
    try std.testing.expectEqualStrings("24:96", http_common.envStr("STRATA_MOE_UNION_BUDGET").?);
    try std.testing.expectEqualStrings("64k", http_common.envStr("STRATA_TARGET_SHORTLIST").?);
    try std.testing.expectEqualStrings("2", http_common.envStr("STRATA_FP4_ACT_PREFILL").?);

    // Non-overridden knobs MUST pick up superluminal preset defaults
    try std.testing.expectEqualStrings("superluminal", http_common.envStr("STRATA_HYPERDRIVE_PRESET").?);
    try std.testing.expectEqualStrings("0.12", http_common.envStr("STRATA_SPEC_LENIENT_PFLOOR").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_SPEC_LENIENT_STREAK").?);
    try std.testing.expectEqualStrings("0.92", http_common.envStr("STRATA_TRUST_BURST_P").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_MOE_MIN_K").?);
    try std.testing.expectEqualStrings("5", http_common.envStr("STRATA_PREFILL_TOP_K").?);
    try std.testing.expectEqualStrings("4", http_common.envStr("STRATA_MOE_SKIP_COUNT").?);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr("STRATA_DYN_PMIN"));

    // resolveEffectiveConfig reflects the merged active values accurately (including "64k" -> 65536)
    const eff = resolveEffectiveConfig(sup);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), eff.spec_lenient_eps, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.90), eff.moe_mass_tau, 1e-6);
    try std.testing.expectEqual(@as(i32, 24), eff.moe_union_cap_per_req);
    try std.testing.expectEqual(@as(i32, 96), eff.moe_union_cap_max);
    try std.testing.expectEqual(@as(i32, 65536), eff.target_shortlist_v);
    try std.testing.expect(eff.use_fp4_act_prefill);
}

test "resolveDraftK respects explicit CLI flag and keeps lossless default untouched" {
    clearHyperdriveEnv();
    defer clearHyperdriveEnv();
    try std.testing.expectEqual(@as(i32, 4), resolveDraftK(forTier(.lossless), null, 4));
    try std.testing.expectEqual(@as(i32, 9), resolveDraftK(forTier(.lossless), 9, 4));
    try std.testing.expectEqual(@as(i32, 7), resolveDraftK(forTier(.warp), null, 4));
    try std.testing.expectEqual(@as(i32, 11), resolveDraftK(forTier(.superluminal), null, 4));
    try std.testing.expectEqual(@as(i32, 15), resolveDraftK(forTier(.singularity), null, 4));
    try std.testing.expectEqual(@as(i32, 6), resolveDraftK(forTier(.superluminal), 6, 4));
}

test "writeHealthJson formats valid /health JSON with all 9 fields and sanitizes non-finite floats" {
    const alloc = std.testing.allocator;

    // 1. Default lossless preset
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        const st = HyperdriveHealthStats.fromPreset(forTier(.lossless));
        try writeHealthJson(buf.writer(), st);
        try std.testing.expectEqualStrings(
            "{\"tier\":\"lossless\",\"lenient_eps\":0.000,\"lenient_accepts\":0,\"exact_accepts\":0," ++
                "\"mean_lenient_nll\":0.0000,\"avg_k_eff\":8.00,\"skipped_moe_layers\":0," ++
                "\"shortlist_vocab\":0,\"shortlist_fallbacks\":0}",
            buf.items,
        );
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("lossless", obj.get("tier").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("lenient_eps").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 0), obj.get("lenient_accepts").?.integer);
        try std.testing.expectEqual(@as(i64, 0), obj.get("exact_accepts").?.integer);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("mean_lenient_nll").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 8.0), obj.get("avg_k_eff").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 0), obj.get("skipped_moe_layers").?.integer);
        try std.testing.expectEqual(@as(i64, 0), obj.get("shortlist_vocab").?.integer);
        try std.testing.expectEqual(@as(i64, 0), obj.get("shortlist_fallbacks").?.integer);
    }

    // 2. Active superluminal runtime counters via HyperdriveCStats + field wrapper
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        const c_st = HyperdriveCStats{
            .lenient_accepts = 1284,
            .exact_accepts = 4096,
            .mean_lenient_nll = 0.2417,
            .avg_k_eff = 4.63,
            .skipped_moe_layers = 8,
            .shortlist_vocab = 49152,
            .shortlist_fallbacks = 19,
            .lenient_eps = 0.85,
        };
        const st = HyperdriveHealthStats.fromCStats(forTier(.superluminal), c_st);
        try buf.writer().writeByte('{');
        try writeHealthFieldJson(buf.writer(), st);
        try buf.writer().writeByte('}');

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer parsed.deinit();
        const hd = parsed.value.object.get("hyperdrive").?.object;
        try std.testing.expectEqualStrings("superluminal", hd.get("tier").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, 0.85), hd.get("lenient_eps").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 1284), hd.get("lenient_accepts").?.integer);
        try std.testing.expectEqual(@as(i64, 4096), hd.get("exact_accepts").?.integer);
        try std.testing.expectApproxEqAbs(@as(f64, 0.2417), hd.get("mean_lenient_nll").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 4.63), hd.get("avg_k_eff").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 8), hd.get("skipped_moe_layers").?.integer);
        try std.testing.expectEqual(@as(i64, 49152), hd.get("shortlist_vocab").?.integer);
        try std.testing.expectEqual(@as(i64, 19), hd.get("shortlist_fallbacks").?.integer);
    }

    // 3. Non-finite float sanitization (NaN / Inf never emits invalid JSON)
    {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        const bad = HyperdriveHealthStats{
            .tier = .singularity,
            .lenient_eps = std.math.nan(f32),
            .mean_lenient_nll = std.math.inf(f64),
            .avg_k_eff = -std.math.inf(f64),
            .skipped_moe_layers = 12,
            .shortlist_vocab = 32768,
        };
        try writeHealthJson(buf.writer(), bad);
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("singularity", obj.get("tier").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("lenient_eps").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("mean_lenient_nll").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("avg_k_eff").?.float, 1e-6);
    }
}

test "resolveDefaultTier defaults to lossless and HyperdriveCStats C ABI layout is exact" {
    clearHyperdriveEnv();
    defer clearHyperdriveEnv();
    try std.testing.expectEqual(Tier.lossless, resolveDefaultTier(null));
    try std.testing.expectEqual(Tier.lossless, resolveDefaultTier(""));
    try std.testing.expectEqual(Tier.lossless, resolveDefaultTier("invalid"));
    try std.testing.expectEqual(Tier.superluminal, resolveDefaultTier("SuperLuminal"));
    try std.testing.expectEqual(Tier.warp, resolveDefaultTier(" warp "));

    try std.testing.expectEqual(@as(usize, 56), @sizeOf(HyperdriveCStats));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(HyperdriveCStats, "lenient_accepts"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(HyperdriveCStats, "exact_accepts"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(HyperdriveCStats, "mean_lenient_nll"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(HyperdriveCStats, "avg_k_eff"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(HyperdriveCStats, "skipped_moe_layers"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(HyperdriveCStats, "shortlist_vocab"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(HyperdriveCStats, "shortlist_fallbacks"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(HyperdriveCStats, "lenient_eps"));
}

test "shared http_common env helpers observe live setenv/unsetenv mutations" {
    const k_str = "STRATA_TEST_ZIG_ENV_STR";
    const k_bool = "STRATA_TEST_ZIG_ENV_BOOL";
    const k_i32 = "STRATA_TEST_ZIG_ENV_I32";
    const k_f32 = "STRATA_TEST_ZIG_ENV_F32";
    defer {
        _ = unsetenv(k_str);
        _ = unsetenv(k_bool);
        _ = unsetenv(k_i32);
        _ = unsetenv(k_f32);
    }

    _ = setenv(k_str, "  value  ", 1);
    try std.testing.expectEqualStrings("value", http_common.envStr(k_str).?);
    _ = setenv(k_str, "   \t\n ", 1);
    try std.testing.expectEqual(@as(?[]const u8, null), http_common.envStr(k_str));

    _ = setenv(k_bool, "YeS", 1);
    try std.testing.expectEqual(true, http_common.envBool(k_bool, false));
    try std.testing.expectEqual(true, http_common.envFlagTruthy(k_bool));
    _ = setenv(k_bool, "No", 1);
    try std.testing.expectEqual(false, http_common.envBool(k_bool, true));
    try std.testing.expectEqual(false, http_common.envFlagTruthy(k_bool));

    _ = setenv(k_i32, " -42 ", 1);
    try std.testing.expectEqual(@as(i32, -42), http_common.envI32(k_i32, 7));

    _ = setenv(k_f32, " 0.625 ", 1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.625), http_common.envF32(k_f32, 1.0), 1e-6);
    _ = setenv(k_f32, "nan", 1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), http_common.envF32(k_f32, 1.0), 1e-6);
}
