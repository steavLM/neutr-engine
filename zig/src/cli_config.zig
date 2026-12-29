// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// cli_config.zig -- CLI Flag Parsing, VRAM Auto-Sizing & Launch Resolver
// =============================================================================
// Delegates canonical shared server flags (`--host`, `--port`, `--lib-path`,
// `--cuda-lib`, `--prefill-chunk`, `--vmm-kv`/`--no-vmm-kv`, `--kv-mode`,
// `--max-context`/`--max-ctx`, `--max-slots`, `--max-queue-depth`) to
// `server_http_common.parseCommonFlag` so Qwen and Glimmer never drift.
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

const http_common = @import("server_http_common.zig");
const server_ctx = @import("server_ctx.zig");
const admin_routes = @import("admin_routes.zig");
const model_registry = @import("model_registry.zig");
const hyperdrive = @import("hyperdrive.zig");
const glimmer_srv = @import("glimmer_server.zig");
const glimmer_wave5 = @import("glimmer_wave5_bridge.zig");
const glimmer_wave8 = @import("glimmer_wave8_bridge.zig");
const grace_corpus = @import("grace_corpus_sam.zig");
const tok_mod = @import("tokenizer.zig");
const eng_mod = @import("engine.zig");
const vision_mod = @import("vision.zig");

// -----------------------------------------------------------------------------
// Policy & Auto-Sizing Helpers
// -----------------------------------------------------------------------------

pub const Wave5CliError = error{
    InvalidKvMode,
    InvalidQsaThreshold,
    InvalidMaxContext,
    LossyKvModeInLosslessTier,
    QsaThresholdInLosslessTier,
    LossyTierOnLosslessPort,
    HyperdriveEpsInLosslessTier,
};

pub const Wave5CliOptions = struct {
    kv_mode: glimmer_wave5.Wave5KvMode = .full_vmm,
    cascade_df2: bool = true,
    qsa_threshold: i32 = glimmer_wave5.DEFAULT_QSA_THRESHOLD,
    qsa_threshold_explicit: bool = false,
    port: u16 = 0, // 0 => unspecified; 8085 strictly forbids lossy tiers
    hyperdrive_lenient_eps: ?f32 = null,
};

pub fn validateWave5CliPolicy(
    hyperdrive_tier: hyperdrive.Tier,
    opts: Wave5CliOptions,
    max_context: i32,
) Wave5CliError!void {
    if (hyperdrive_tier.isLossy() and opts.port == 8085) {
        return error.LossyTierOnLosslessPort;
    }
    if (!hyperdrive_tier.isLossy()) {
        if (opts.kv_mode.isLossy()) return error.LossyKvModeInLosslessTier;
        if (opts.qsa_threshold_explicit) return error.QsaThresholdInLosslessTier;
        if (opts.hyperdrive_lenient_eps != null) return error.HyperdriveEpsInLosslessTier;
    }
    const max_ctx_limit: i32 = if (hyperdrive_tier.isLossy() and opts.kv_mode == .narmer_orbital)
        @intCast(glimmer_wave5.MAX_NARMER_ORBITAL_CONTEXT_TOKENS)
    else
        @intCast(glimmer_wave5.MAX_CONTEXT_TOKENS);
    if (max_context <= 0 or max_context > max_ctx_limit) return error.InvalidMaxContext;
    const qsa_lim: i32 = @intCast(glimmer_wave5.MAX_CONTEXT_TOKENS);
    if (opts.qsa_threshold <= 0 or opts.qsa_threshold > qsa_lim) return error.InvalidQsaThreshold;
}

pub fn resolveAdaptiveBatchDraftK(hd_tier: hyperdrive.Tier, cli_override: ?bool, env_val: ?[]const u8) bool {
    if (cli_override) |v| return v;
    if (server_ctx.parseBoolValue(env_val)) |ev| return ev;
    return hd_tier.isLossy();
}

pub const GLIMMER_WEIGHTS_MIB: u64 = 14_746;
pub const GLIMMER_RUNTIME_HEADROOM_MIB: u64 = 5_120;
pub const GLIMMER_KV_NVFP4_BYTES_PER_TOK: u64 = glimmer_wave5.DEFAULT_VMM_BYTES_PER_BLOCK / 32;
pub const GLIMMER_KV_KIVI2_BYTES_PER_TOK: u64 = 13 * 160;
pub const GLIMMER_KV_KEEPKV20_BYTES_PER_TOK: u64 = 2_371;
pub const GLIMMER_MAX_POS_EMBED: i32 = 1_048_576;

pub const AutoSizeResult = struct {
    max_context: i32,
    kv_mode: glimmer_wave5.Wave5KvMode,
    max_slots: ?usize = null,
};

pub fn resolveEffectiveVmmKv(explicit: ?bool, kv_mode: glimmer_wave5.Wave5KvMode) bool {
    return explicit orelse (kv_mode == .full_vmm);
}

pub fn resolveEffectiveMaxSlots(max_slots_set: bool, explicit_max_slots: usize, default_max_slots: usize, auto_max_slots: ?usize) usize {
    const base_slots: usize = if (max_slots_set) explicit_max_slots else (auto_max_slots orelse default_max_slots);
    return @max(@as(usize, 1), @min(default_max_slots, base_slots));
}

pub const ParsedMaxContext = union(enum) {
    auto,
    fixed: i32,
};

pub const ParsedKvMode = union(enum) {
    auto,
    fixed: glimmer_wave5.Wave5KvMode,
};

pub fn parseMaxContextArg(raw: []const u8) !ParsedMaxContext {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "auto")) return .auto;
    const mc_v = std.fmt.parseInt(i32, t, 10) catch return error.InvalidMaxContext;
    if (mc_v <= 0 or mc_v > @as(i32, @intCast(glimmer_wave5.MAX_NARMER_ORBITAL_CONTEXT_TOKENS))) {
        return error.InvalidMaxContext;
    }
    return .{ .fixed = mc_v };
}

pub fn parseKvModeArg(raw: []const u8) !ParsedKvMode {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "auto")) return .auto;
    return .{ .fixed = try glimmer_wave5.Wave5KvMode.parseCli(t) };
}

/// Pure deterministic VRAM auto-sizer for Glimmer 30B NVFP4 (~14.4 GiB weights + ~5 GiB headroom).
/// Strictly honors the `:8085` lossless gate: lossy KV modes are only selected when `tier_port == 8086`.
pub fn autoSizeForVramMiB(vram_mib: u64, tier_port: u16) AutoSizeResult {
    const is_superluminal = (tier_port == 8086);
    if (vram_mib == 0) {
        return .{ .max_context = 16_384, .kv_mode = .full_vmm };
    }
    if (vram_mib <= 26_000) {
        return if (is_superluminal)
            .{ .max_context = 65_536, .kv_mode = .keepkv20, .max_slots = 16 }
        else
            .{ .max_context = 32_768, .kv_mode = .full_vmm, .max_slots = 16 };
    }
    if (vram_mib <= 36_000) {
        return if (is_superluminal)
            .{ .max_context = 131_072, .kv_mode = .keepkv20 }
        else
            .{ .max_context = 131_072, .kv_mode = .full_vmm };
    }
    if (vram_mib <= 200_000) {
        return if (is_superluminal)
            .{ .max_context = 524_288, .kv_mode = .full_vmm }
        else
            .{ .max_context = 262_144, .kv_mode = .full_vmm };
    }
    return .{ .max_context = GLIMMER_MAX_POS_EMBED, .kv_mode = .full_vmm };
}

/// Queries GPU 0 total VRAM in MiB via dynamic `libcuda.so.1` lookup, falling back to `nvidia-smi`.
pub fn detectDeviceVramMiB(allocator: std.mem.Allocator) u64 {
    const CuInitFn = *const fn (u32) callconv(.c) i32;
    const CuDeviceGetFn = *const fn (*i32, i32) callconv(.c) i32;
    const CuDeviceTotalMemFn = *const fn (*usize, i32) callconv(.c) i32;

    if (std.DynLib.open("libcuda.so.1")) |lib_val| {
        var lib = lib_val;
        defer lib.close();
        if (lib.lookup(CuInitFn, "cuInit")) |cu_init| {
            if (lib.lookup(CuDeviceGetFn, "cuDeviceGet")) |cu_dev_get| {
                if (lib.lookup(CuDeviceTotalMemFn, "cuDeviceTotalMem_v2")) |cu_total_mem| {
                    if (cu_init(0) == 0) {
                        var dev: i32 = 0;
                        if (cu_dev_get(&dev, 0) == 0) {
                            var total_bytes: usize = 0;
                            if (cu_total_mem(&total_bytes, dev) == 0 and total_bytes > 0) {
                                return @intCast(total_bytes / (1024 * 1024));
                            }
                        }
                    }
                }
            }
        }
    } else |_| {}

    const argv = [_][]const u8{
        "nvidia-smi",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    };
    const res = std.process.Child.run(.{
        .allocator = allocator,
        .argv = &argv,
        .max_output_bytes = 4096,
    }) catch return 0;
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    switch (res.term) {
        .Exited => |code| if (code != 0) return 0,
        else => return 0,
    }
    var lines = std.mem.splitScalar(u8, res.stdout, '\n');
    const first = std.mem.trim(u8, lines.first(), " \t\r\n");
    if (first.len == 0) return 0;
    return std.fmt.parseInt(u64, first, 10) catch 0;
}

pub fn parseVideoMaxTokens(raw: []const u8) !usize {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return error.InvalidVideoMaxTokens;
    const v = std.fmt.parseInt(usize, t, 10) catch return error.InvalidVideoMaxTokens;
    if (v < vision_mod.MIN_VIDEO_MAX_TOKENS or v > vision_mod.MAX_VIDEO_MAX_TOKENS) {
        return error.InvalidVideoMaxTokens;
    }
    return v;
}

pub fn resolveDefaultVideoMaxTokens(env_val: ?[]const u8) usize {
    if (env_val) |ev| {
        if (parseVideoMaxTokens(ev)) |v| return v else |_| {}
    }
    return vision_mod.DEFAULT_VIDEO_MAX_TOKENS;
}

pub fn resolveDefaultVisionMode(env_mode: ?[]const u8, env_dynamic: ?[]const u8) eng_mod.VisionMode {
    if (env_mode) |em| {
        const t = std.mem.trim(u8, em, " \t\r\n");
        if (t.len > 0) {
            if (eng_mod.VisionMode.parse(t)) |parsed| return parsed;
        }
    }
    if (env_dynamic) |ed| {
        const t = std.mem.trim(u8, ed, " \t\r\n");
        if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true")) return .dynamic;
        if (std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false")) return .resident;
    }
    return .dynamic;
}

pub fn detectDirHasVisionWeights(allocator: std.mem.Allocator, vdir: []const u8) bool {
    if (std.fs.path.join(allocator, &.{ vdir, "model.safetensors.index.json" })) |idx_p| {
        defer allocator.free(idx_p);
        if (std.fs.cwd().openFile(idx_p, .{})) |f| {
            defer f.close();
            if (f.readToEndAlloc(allocator, 32 * 1024 * 1024)) |raw| {
                defer allocator.free(raw);
                return (std.mem.indexOf(u8, raw, "model.visual.") != null or
                    std.mem.indexOf(u8, raw, "\"visual.") != null);
            } else |_| return false;
        } else |_| {}
    } else |_| {}
    if (std.fs.path.join(allocator, &.{ vdir, "model.safetensors" })) |sf_p| {
        defer allocator.free(sf_p);
        if (std.fs.cwd().openFile(sf_p, .{})) |f| {
            defer f.close();
            var len_buf: [8]u8 = undefined;
            if ((f.readAll(&len_buf) catch 0) == 8) {
                const hdr_len = std.mem.readInt(u64, &len_buf, .little);
                if (hdr_len > 0 and hdr_len <= 32 * 1024 * 1024) {
                    if (allocator.alloc(u8, @intCast(hdr_len))) |hdr| {
                        defer allocator.free(hdr);
                        if ((f.readAll(hdr) catch 0) == hdr.len) {
                            return (std.mem.indexOf(u8, hdr, "model.visual.") != null or
                                std.mem.indexOf(u8, hdr, "\"visual.") != null);
                        }
                    } else |_| {}
                }
            }
        } else |_| {}
    } else |_| {}
    return false;
}

pub fn resolveDefaultThinkingTemperature(explicit_thinking_temp: ?f64, phase_aware_sampling: bool) ?f64 {
    if (explicit_thinking_temp) |t| return t;
    if (phase_aware_sampling) return admin_routes.PHASE_AWARE_DEFAULT_THINKING_TEMP;
    return null;
}

pub fn detectChatTemplateStyle(allocator: std.mem.Allocator, model_dir: []const u8) tok_mod.ChatTemplateStyle {
    if (std.fs.path.join(allocator, &.{ model_dir, "encoding_qwen4.py" })) |ep| {
        defer allocator.free(ep);
        if (std.fs.cwd().access(ep, .{})) |_| return .qwen4 else |_| {}
    } else |_| {}
    if (std.fs.path.join(allocator, &.{ model_dir, "config.json" })) |cp| {
        defer allocator.free(cp);
        if (std.fs.cwd().openFile(cp, .{})) |f| {
            defer f.close();
            if (f.readToEndAlloc(allocator, 512 * 1024)) |raw| {
                defer allocator.free(raw);
                if (std.mem.indexOf(u8, raw, "\"qwen4_moe\"") != null or
                    std.mem.indexOf(u8, raw, "\"Qwen4") != null)
                {
                    return .qwen4;
                }
            } else |_| {}
        } else |_| {}
    } else |_| {}
    return .qwen38;
}

/// Detects Meta Muse Glimmer 1.5 (`"model_type": "muse_glimmer"` or `"muse_glimmer_text"`).
pub fn detectGlimmerModelType(allocator: std.mem.Allocator, model_dir: []const u8) bool {
    const cfg_path = std.fs.path.join(allocator, &.{ model_dir, "config.json" }) catch return false;
    defer allocator.free(cfg_path);
    const file = std.fs.cwd().openFile(cfg_path, .{}) catch return false;
    defer file.close();
    const raw = file.readToEndAlloc(allocator, 2 * 1024 * 1024) catch return false;
    defer allocator.free(raw);

    if (std.json.parseFromSlice(std.json.Value, allocator, raw, .{})) |parsed| {
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("model_type")) |mt| {
                if (mt == .string) {
                    if (std.mem.eql(u8, mt.string, "muse_glimmer") or
                        std.mem.eql(u8, mt.string, "muse_glimmer_text"))
                    {
                        return true;
                    }
                }
            }
            if (parsed.value.object.get("text_config")) |tc| {
                if (tc == .object) {
                    if (tc.object.get("model_type")) |mt| {
                        if (mt == .string and std.mem.eql(u8, mt.string, "muse_glimmer_text")) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }
    } else |_| {}

    return std.mem.indexOf(u8, raw, "\"muse_glimmer\"") != null or
        std.mem.indexOf(u8, raw, "\"muse_glimmer_text\"") != null;
}

// -----------------------------------------------------------------------------
// Wave 9 Track 6: Zero-Config Model Registry & `--hf-repo` Launch Resolver
// -----------------------------------------------------------------------------

pub const CliLaunchInputs = struct {
    model_dir: []const u8 = "",
    hf_repo: []const u8 = "",
    arch_arg: []const u8 = "auto",
    tokenizer_json: []const u8 = "",
    dflash2_dir: []const u8 = "",
    dflash_dir_arg: []const u8 = "",
    no_dflash: bool = false,
    cpu_mode: bool = false,
    lib_path_arg: []const u8 = "",
    cuda_lib_arg: []const u8 = "",
    splines_dir_arg: []const u8 = "",
    served_model_name: []const u8 = "qwen3.8-flash-next-neutr",
    served_model_name_explicit: bool = false,
    allow_download: bool = false,
    discovery_opts: model_registry.DiscoveryOptions = .{},
    resolve_opts: model_registry.ResolveOptions = .{},
};

pub const ResolvedCliLaunch = struct {
    allocator: std.mem.Allocator,
    hf_res: ?model_registry.HfModelResolution = null,
    assets: ?model_registry.LaunchAssets = null,
    model_dir: []const u8 = "",
    arch_arg: []const u8 = "auto",
    detected_arch: model_registry.ArchKind = .unknown,
    tokenizer_json: []const u8 = "",
    dflash_dir: []const u8 = "",
    lib_path: []const u8 = "",
    cuda_lib_path: []const u8 = "",
    splines_dir: []const u8 = "",
    served_model_name: []const u8 = "qwen3.8-flash-next-neutr",
    served_model_name_from_registry: bool = false,
    registry_served_alias: []const u8 = "",

    pub fn deinit(self: *ResolvedCliLaunch) void {
        if (self.assets) |*a| a.deinit();
        if (self.hf_res) |*h| h.deinit();
        self.* = undefined;
    }
};

pub const CliResolveError = error{
    MissingModelSpec,
    ConflictingModelSpec,
    HfDownloadDisabled,
    HfDownloadFailed,
} || std.mem.Allocator.Error || model_registry.RegistryError;

pub fn validateLossyModelQuantPolicy(
    hyperdrive_tier: hyperdrive.Tier,
    deterministic: bool,
    is_lossy: bool,
) error{LossyQuantOnLosslessServer}!void {
    if (is_lossy and (hyperdrive_tier != .superluminal or deterministic)) {
        return error.LossyQuantOnLosslessServer;
    }
}

/// Fail-closed `:8085` lossless firewall for Qwen startup CLI flags that enable
/// lossy 3-bit MoE expert switching (`--allow-request-hotswap`, `--q3-alias`,
/// `--q3-pruned-alias`). Only permitted on non-lossless `:8086` Hyperdrive profiles.
pub fn validateQwenLosslessCliPolicy(
    hyperdrive_tier: hyperdrive.Tier,
    port: u16,
    allow_request_hotswap: bool,
    q3_alias: []const u8,
    q3_pruned_alias: []const u8,
) error{LossyMoeSwitchInLosslessTier}!void {
    const is_lossless_profile = (!hyperdrive_tier.isLossy()) or (port == 8085);
    if (is_lossless_profile and (allow_request_hotswap or q3_alias.len > 0 or q3_pruned_alias.len > 0)) {
        return error.LossyMoeSwitchInLosslessTier;
    }
}

fn isDownloadDisabledByEnv() bool {
    return http_common.envFlagTruthy("STRATA_NO_DOWNLOAD");
}

fn runArgvCommand(allocator: std.mem.Allocator, argv: []const []const u8) !bool {
    var child = std.process.Child.init(argv, allocator);
    child.stdin_behavior = .Inherit;
    child.stdout_behavior = .Inherit;
    child.stderr_behavior = .Inherit;
    const term = try child.spawnAndWait();
    return switch (term) {
        .Exited => |code| code == 0,
        else => false,
    };
}

pub fn resolveCliLaunchConfig(
    allocator: std.mem.Allocator,
    in: CliLaunchInputs,
) CliResolveError!ResolvedCliLaunch {
    if (in.model_dir.len > 0 and in.hf_repo.len > 0) return error.ConflictingModelSpec;
    const spec_from_hf_flag = (in.hf_repo.len > 0);
    const raw_spec: []const u8 = if (in.model_dir.len > 0)
        in.model_dir
    else if (in.hf_repo.len > 0)
        in.hf_repo
    else
        return error.MissingModelSpec;

    var out = ResolvedCliLaunch{
        .allocator = allocator,
        .arch_arg = in.arch_arg,
        .tokenizer_json = in.tokenizer_json,
        .dflash_dir = if (in.no_dflash) "" else if (in.dflash_dir_arg.len > 0) in.dflash_dir_arg else in.dflash2_dir,
        .lib_path = in.lib_path_arg,
        .cuda_lib_path = in.cuda_lib_arg,
        .splines_dir = in.splines_dir_arg,
        .served_model_name = in.served_model_name,
    };
    errdefer out.deinit();

    var ropts = in.resolve_opts;
    ropts.spec_from_hf_flag = spec_from_hf_flag;
    ropts.spec_from_model_dir_flag = !spec_from_hf_flag;
    var hf = try model_registry.resolveHfModelSpecWithOptions(allocator, raw_spec, ropts);
    if (hf.source == .hf_repo and in.allow_download) {
        if (hf.needs_download) {
            if (isDownloadDisabledByEnv()) {
                hf.deinit();
                return error.HfDownloadDisabled;
            }
            const dl_argv = hf.download_argv orelse {
                hf.deinit();
                return error.HfDownloadFailed;
            };
            std.log.info("[ZIG-STRATA] Downloading HuggingFace model '{s}' -> '{s}'...", .{
                hf.repo_id orelse raw_spec,
                hf.local_dir,
            });
            const ok = runArgvCommand(allocator, dl_argv) catch {
                hf.deinit();
                return error.HfDownloadFailed;
            };
            if (!ok) {
                hf.deinit();
                return error.HfDownloadFailed;
            }
            hf.exists_locally = true;
            hf.needs_download = false;
        }
        if (!in.no_dflash and out.dflash_dir.len == 0 and hf.drafter_download_argv != null and !hf.drafter_exists_locally and !isDownloadDisabledByEnv()) {
            if (runArgvCommand(allocator, hf.drafter_download_argv.?)) |d_ok| {
                if (d_ok) hf.drafter_exists_locally = true;
            } else |_| {}
        }
    }
    out.hf_res = hf;
    out.model_dir = out.hf_res.?.local_dir;

    if (!in.no_dflash and out.dflash_dir.len == 0) {
        if (out.hf_res.?.drafter_local_dir) |dld| {
            if (out.hf_res.?.drafter_exists_locally) out.dflash_dir = dld;
        }
    }

    const can_discover_on_disk = (out.hf_res.?.source == .local_path or !out.hf_res.?.needs_download);
    if (can_discover_on_disk) {
        out.assets = model_registry.discoverLaunchAssetsWithOptions(
            allocator,
            out.model_dir,
            in.discovery_opts,
        ) catch null;
    }

    if (out.assets) |*a| {
        out.detected_arch = a.spec.arch;
        if (std.ascii.eqlIgnoreCase(out.arch_arg, "auto")) {
            switch (a.spec.arch) {
                .muse_glimmer => out.arch_arg = "glimmer",
                .qwen4_moe, .deepseek_v4, .generic_gguf, .unknown => {},
            }
        }
        const eff_arch = model_registry.ArchKind.fromCliFlag(out.arch_arg) orelse a.spec.arch;
        if (out.tokenizer_json.len == 0) {
            if (a.tokenizer_json) |tj| out.tokenizer_json = tj;
        }
        if (!in.no_dflash and out.dflash_dir.len == 0 and eff_arch == a.spec.arch) {
            if (a.dflash_dir) |dd| out.dflash_dir = dd;
        }
        if (!in.cpu_mode and eff_arch == a.spec.arch) {
            switch (eff_arch) {
                .muse_glimmer => {
                    if (out.lib_path.len == 0 and out.cuda_lib_path.len == 0) {
                        if (a.engine_lib_path) |lp| out.lib_path = lp;
                    }
                },
                else => {
                    if (out.lib_path.len == 0) {
                        if (a.engine_lib_path) |lp| out.lib_path = lp;
                    }
                },
            }
        }
        if (out.splines_dir.len == 0) {
            if (a.splines_dir) |sd| out.splines_dir = sd;
        }
        if (!in.served_model_name_explicit and a.spec.served_model_name.len > 0) {
            if (out.hf_res != null and out.hf_res.?.source == .hf_repo) {
                out.served_model_name = a.spec.served_model_name;
                out.served_model_name_from_registry = true;
            } else {
                out.registry_served_alias = a.spec.served_model_name;
            }
        }
    }

    return out;
}

pub fn writeDryRunResolveJson(
    writer: anytype,
    res: *const ResolvedCliLaunch,
    eff_served_model_name: []const u8,
    wave8_flags: u64,
    max_slots: usize,
    prefill_chunk: usize,
) !void {
    const src_str: []const u8 = if (res.hf_res) |h| @tagName(h.source) else "local_path";
    const needs_dl: bool = if (res.hf_res) |h| h.needs_download else false;
    const quant_str: []const u8 = if (res.assets) |a| a.spec.quant_method.asStr() else "unknown";
    const is_lossy: bool = if (res.assets) |a| a.spec.is_lossy else false;
    const has_exl3: bool = if (res.assets) |a| a.spec.has_exl3_pack else false;
    const eff_lib: []const u8 = if (res.cuda_lib_path.len > 0) res.cuda_lib_path else res.lib_path;

    try writer.writeAll("{\"source\":");
    try std.json.stringify(src_str, .{}, writer);
    try writer.writeAll(",\"model_dir\":");
    try std.json.stringify(res.model_dir, .{}, writer);
    try writer.writeAll(",\"arch\":");
    try std.json.stringify(res.arch_arg, .{}, writer);
    try writer.writeAll(",\"detected_arch\":");
    try std.json.stringify(res.detected_arch.canonicalName(), .{}, writer);
    try writer.writeAll(",\"quant_method\":");
    try std.json.stringify(quant_str, .{}, writer);
    try writer.print(",\"is_lossy\":{s},\"has_exl3_pack\":{s}", .{
        if (is_lossy) "true" else "false",
        if (has_exl3) "true" else "false",
    });
    try writer.writeAll(",\"served_model_name\":");
    try std.json.stringify(eff_served_model_name, .{}, writer);
    if (res.registry_served_alias.len > 0) {
        try writer.writeAll(",\"registry_served_alias\":");
        try std.json.stringify(res.registry_served_alias, .{}, writer);
    }
    try writer.writeAll(",\"tokenizer_json\":");
    try std.json.stringify(res.tokenizer_json, .{}, writer);
    try writer.writeAll(",\"dflash_dir\":");
    try std.json.stringify(res.dflash_dir, .{}, writer);
    try writer.writeAll(",\"lib_path\":");
    try std.json.stringify(eff_lib, .{}, writer);
    try writer.writeAll(",\"splines_dir\":");
    try std.json.stringify(res.splines_dir, .{}, writer);
    try writer.print(",\"wave8_flags\":\"0x{x:0>16}\",\"max_slots\":{d},\"prefill_chunk\":{d},\"needs_download\":{s}", .{
        wave8_flags,
        max_slots,
        prefill_chunk,
        if (needs_dl) "true" else "false",
    });
    if (res.hf_res) |h| {
        if (h.repo_id) |rid| {
            try writer.writeAll(",\"hf_repo_id\":");
            try std.json.stringify(rid, .{}, writer);
        }
        if (h.drafter_repo_id) |drid| {
            try writer.writeAll(",\"drafter_repo_id\":");
            try std.json.stringify(drid, .{}, writer);
        }
    }
    try writer.writeAll("}\n");
}

// -----------------------------------------------------------------------------
// Full CLI Options & Parser (delegating canonical flags to server_http_common)
// -----------------------------------------------------------------------------

pub const CliOptions = struct {
    common: http_common.CommonFlags = .{
        .port = 8085,
        .max_context = 16384,
        .max_slots = 8,
        .prefill_chunk = 512,
        .max_queue_depth = glimmer_srv.DEFAULT_MAX_QUEUE_DEPTH,
    },
    model_dir: []const u8 = "",
    hf_repo_arg: []const u8 = "",
    dry_run_resolve: bool = false,
    tokenizer_json: []const u8 = "",
    splines_dir_arg: []const u8 = "",
    served_model_name: []const u8 = "qwen3.8-flash-next-neutr",
    served_model_name_explicit: bool = false,
    aliases: std.ArrayList([]const u8),
    api_key_file: []const u8 = "",
    admin_key_file: []const u8 = "",
    allow_request_hotswap: bool = false,
    hotswap_cooldown_sec: f64 = 30.0,
    hotswap_max_wait_sec: f64 = 30.0,
    mode: eng_mod.Mode = .neutr,
    exec_mode: i32 = 0,
    exec_mode_explicit: bool = false,
    vram_budget_gib: f64 = 24.0,
    vram_budget_explicit: bool = false,
    cache_policy: i32 = 1,
    max_chunk_arg: usize = 4096,
    max_chunk_set: bool = false,
    prefix_cache_slots: usize = 8,
    prefix_cache_slots_set: bool = false,
    prefix_cache_gpu_slots: usize = 16,
    prefix_cache_gpu_reserve_tokens: i32 = 2048,
    prefix_checkpoint_prompt_end: []const u8 = "every",
    prefix_checkpoint_turn_end: bool = true,
    prefix_cache_max_mb: usize = 0,
    prefix_cache_dir: []const u8 = "",
    prefix_cache_disk_gb: f64 = 24.0,
    prefix_cache_disk_min_tokens: usize = 4096,
    grace_corpus_dir: []const u8 = "",
    grace_corpus_max_mb: usize = grace_corpus.CORPUS_DEFAULT_MAX_MB,
    grace_corpus_mmap: []const u8 = "",
    default_max_tokens: usize = 16384,
    draft_k: i32 = 4,
    draft_k_explicit: ?i32 = null,
    hyperdrive_tier: hyperdrive.Tier = .lossless,
    hyperdrive_lenient_eps: ?f32 = null,
    wave5_cli: Wave5CliOptions = .{},
    orbital_lazy_prefill: bool = false,
    orbital_lazy_thresh: usize = 16_384,
    orbital_lazy_tail: usize = 2_048,
    orbital_lazy_budget: usize = 1_536,
    orbital_session_dir: []const u8 = "",
    orbital_embed_model: []const u8 = "",
    orbital_persist_dir: []const u8 = "",
    wave8_cli: glimmer_wave8.Wave8Config = .{},
    mflash_kv_cli: bool = false,
    mflash_pool_pages_4k: u32 = 4096,
    mflash_lookahead_weights: []const u8 = "",
    mflash_exl3_dir: []const u8 = "",
    mflash_tq2_storage: bool = false,
    selective_kv_cli: bool = false,
    selective_kv_kl_budget: f32 = 0.05,
    selective_kv_block_size: i32 = 64,
    selective_kv_top_p: i32 = 32,
    selective_kv_eta_summary: i32 = 1,
    devloop_rounds: i32 = 4,
    stream_rounds: i32 = 0,
    batch_draft_k: i32 = 3,
    batch_draft_k_explicit: ?i32 = null,
    adaptive_batch_draft_k_cli: ?bool = null,
    board_embed_url: []const u8 = "",
    board_embed_key_file: []const u8 = "",
    board_embed_model: []const u8 = "bge-small-en-v1.5",
    spec_min_p: f32 = 0.0,
    spec_greedy_max_temp: f64 = 0.0,
    spec_greedy_max_temp_set: bool = false,
    explicit_thinking_temp: ?f64 = null,
    phase_aware_sampling: bool = false,
    enable_somatic_telemetry: bool = false,
    default_thinking_cool_after: u32 = 0,
    default_think_converge: bool = true,
    mtp_draft_vocab: i32 = 0,
    tree_spec: i32 = 0,
    tree_spec_explicit: bool = false,
    use_cuda_graph: bool = true,
    suffix_lookup: bool = true,
    enable_thinking: bool = false,
    default_reasoning_effort: []const u8 = "xhigh",
    raw_reasoning_effort: ?[]const u8 = null,
    chat_template_arg: []const u8 = "auto",
    cpu_mode: bool = false,
    ple_io: []const u8 = "ram",
    ple_cache_mb: usize = 512,
    enable_qsa: bool = false,
    kv_dtype: []const u8 = "auto",
    batch_spec_min_p: []const u8 = "",
    dflash2_dir: []const u8 = "",
    dflash2_fc_override: []const u8 = "",
    solospec_dir: []const u8 = "",
    loop_pack_dir: []const u8 = "",
    photon_path: []const u8 = "",
    photon_c4_path: []const u8 = "",
    photon_mode: eng_mod.PhotonServerMode = .always,
    photon_mode_set: bool = false,
    photon_threshold: i32 = 8192,
    photon_lazy_spans: i32 = 32,
    photon_front: i32 = 1024,
    photon_tail: i32 = 1536,
    photon_tail_set: bool = false,
    photon_win: i32 = 0,
    photon_win_set: bool = false,
    photon_commit_hash: u64 = 0,
    photon_commit_hash_set: bool = false,
    photon_adaptive_r: f32 = 0.0,
    photon_adaptive_r_c4: f32 = 0.0,
    photon_adaptive_r_c4_set: bool = false,
    photon_decode_lazy: i32 = 1,
    photon_opts_set: bool = false,
    default_loop_passes: i32 = 1,
    default_loop_cd_omega: f32 = 0.0,
    fern_dual_bank_cfg: eng_mod.FernDualBankConfig = .{},
    q3_alias: []const u8 = "",
    q3_pruned_alias: []const u8 = "",
    nvfp4_alias: []const u8 = "",
    fast_vmm_cap_mib: i64 = 40960,
    fast_vmm_warm_mib: i64 = 28672,
    fast_prefix_max_mb: usize = 12288,
    cache_subdir: []const u8 = ".neutr_nvfp4_cache",
    spec_mode: eng_mod.SpecMode = .exact,
    adaptive_depth: bool = true,
    think_guard_enabled: bool = true,
    moe_union_budget_set: bool = false,
    moe_union_cap_per_req: i32 = 18,
    moe_union_cap_max: i32 = 64,
    vision_mode: eng_mod.VisionMode = .dynamic,
    vision_budget: vision_mod.VisionBudget = .full,
    vision_budget_set: bool = false,
    vision_cache_mb: i32 = 0,
    vision_required: bool = false,
    vision_dir_override: []const u8 = "",
    vision_max_pixels: usize = 4194304,
    video_max_tokens: usize = vision_mod.DEFAULT_VIDEO_MAX_TOKENS,
    vision_allow_file_uri: bool = false,
    deterministic_mode: bool = false,
    reserve_interactive_slots: usize = 1,
    sleep_on_idle_sec: u64 = 0,
    sleep_level: i32 = 1,
    lossless_kv_compression: http_common.KvCodecMode = .off,
    lossless_kv_compression_set: bool = false,
    kv_codec_sms: ?i32 = null,
    kv_codec_sms_set: bool = false,
    kv_codec_green_ctx: bool = false,
    kv_codec_green_ctx_set: bool = false,
    async_grammar: http_common.AsyncGrammarMode = .auto,
    async_grammar_set: bool = false,
    arch_arg: []const u8 = "auto",
    cuda_lib_arg: []const u8 = "",
    glimmer_tp_size: i32 = 1,
    glimmer_tp_devices: std.ArrayList(i32),
    dflash_dir_arg: []const u8 = "",
    no_dflash: bool = false,
    kv_fp4_explicit: bool = false,
    kv_bf16_explicit: bool = false,
    gl_fp8_kv: bool = false,
    gl_fp8_swa_kv: bool = false,
    gl_neutr_explicit: ?bool = null,
    segment_cache_mb: usize = 64,
    enable_thinking_explicit: ?bool = null,
    inline_api_keys: std.ArrayList([]const u8),
    inline_admin_keys: std.ArrayList([]const u8),

    pub fn init(allocator: std.mem.Allocator) CliOptions {
        return .{
            .aliases = std.ArrayList([]const u8).init(allocator),
            .glimmer_tp_devices = std.ArrayList(i32).init(allocator),
            .inline_api_keys = std.ArrayList([]const u8).init(allocator),
            .inline_admin_keys = std.ArrayList([]const u8).init(allocator),
        };
    }

    pub fn initFromEnv(allocator: std.mem.Allocator) CliOptions {
        var opts = init(allocator);
        const env_hd_val = http_common.envStr("STRATA_HYPERDRIVE_PRESET") orelse http_common.envStr("STRATA_HYPERDRIVE");
        opts.hyperdrive_tier = hyperdrive.resolveDefaultTier(env_hd_val);
        opts.board_embed_url = http_common.envStr("STRATA_BOARD_EMBED_URL") orelse "";
        opts.board_embed_key_file = http_common.envStr("STRATA_BOARD_EMBED_KEY_FILE") orelse "";
        if (http_common.envStr("STRATA_BOARD_EMBED_MODEL")) |ev| {
            opts.board_embed_model = ev;
        }
        opts.orbital_embed_model = http_common.envStr("STRATA_ORBITAL_EMBED_MODEL") orelse "";
        opts.orbital_persist_dir = http_common.envStr("STRATA_ORBITAL_PERSIST_DIR") orelse "";
        opts.vision_mode = resolveDefaultVisionMode(
            http_common.envStr("STRATA_VISION_MODE"),
            http_common.envStr("STRATA_VISION_DYNAMIC"),
        );
        if (http_common.envStr("NEUTR_VISION_BUDGET")) |raw_vb| {
            if (vision_mod.VisionBudget.parse(raw_vb)) |vb| {
                opts.vision_budget = vb;
            }
        }
        opts.video_max_tokens = resolveDefaultVideoMaxTokens(http_common.envStr("STRATA_VIDEO_MAX_TOKENS"));
        const env_vcache_mb = http_common.envI32("NEUTR_VISION_CACHE_MB", 0);
        if (env_vcache_mb >= 0 and env_vcache_mb <= 16384) {
            opts.vision_cache_mb = env_vcache_mb;
        }
        if (http_common.envFlagTruthy("STRATA_DETERMINISTIC")) {
            opts.deterministic_mode = true;
        }
        if (http_common.envStr("NEUTR_SLEEP_ON_IDLE_SEC")) |ev| {
            const trimmed = std.mem.trim(u8, ev, " \t\r\n");
            if (trimmed.len > 0) {
                if (std.fmt.parseInt(u64, trimmed, 10)) |sec| {
                    opts.sleep_on_idle_sec = sec;
                } else |_| {}
            }
        }
        const env_sleep_level = http_common.envI32("NEUTR_SLEEP_LEVEL", 1);
        if (env_sleep_level == 1 or env_sleep_level == 2) {
            opts.sleep_level = env_sleep_level;
        }
        applyCodecAndGrammarEnv(
            &opts,
            http_common.envStr("NEUTR_KV_CODEC"),
            http_common.envI32("NEUTR_KV_CODEC_SMS", 0),
            http_common.envBool("NEUTR_KV_CODEC_GREEN_CTX", false),
            http_common.envStr("NEUTR_ASYNC_GRAMMAR"),
        );
        return opts;
    }

    pub fn deinit(self: *CliOptions) void {
        self.aliases.deinit();
        self.glimmer_tp_devices.deinit();
        self.inline_api_keys.deinit();
        self.inline_admin_keys.deinit();
    }
};

pub fn resolveKvCodecSms(val: i32) ?i32 {
    return if (val >= 1 and val <= 256) val else null;
}

pub fn applyCodecAndGrammarEnv(
    opts: *CliOptions,
    raw_kv_codec: ?[]const u8,
    env_kv_codec_sms: i32,
    env_kv_codec_green_ctx: bool,
    raw_async_grammar: ?[]const u8,
) void {
    if (raw_kv_codec) |ev| {
        if (http_common.parseKvCodecMode(ev)) |mode| {
            opts.lossless_kv_compression = mode;
        }
    }
    if (resolveKvCodecSms(env_kv_codec_sms)) |sms| {
        opts.kv_codec_sms = sms;
    }
    opts.kv_codec_green_ctx = env_kv_codec_green_ctx;
    if (raw_async_grammar) |ev| {
        if (http_common.parseAsyncGrammarMode(ev)) |mode| {
            opts.async_grammar = mode;
        }
    }
}

fn nextArgVal(args: []const []const u8, idx: *usize) ![]const u8 {
    if (idx.* + 1 >= args.len) return error.MissingArgumentValue;
    idx.* += 1;
    return args[idx.*];
}

pub fn printHelp() void {
    std.debug.print(
        "NeuTR Strata Native Zig OpenAI/Anthropic HTTP/SSE Server\n" ++
            "Usage: strata-openai-server (--model-dir <dir|org/repo> | --hf-repo <org/repo>) [options]\n\n" ++
            "Core Model & Serving:\n" ++
            "  --model-dir, --model <dir|org/repo>   Local model directory or HF repo ID\n" ++
            "  --hf-repo <org/repo>                  HuggingFace repo to resolve\n" ++
            "  --dry-run-resolve                     Resolve paths/config and exit\n" ++
            "  --arch <glimmer|qwen|auto>            Model architecture override\n" ++
            "  --tokenizer-json <path>               Explicit tokenizer.json path\n" ++
            "  --chat-template <path>                Custom chat template override\n" ++
            "  --lib-path, --cuda-lib <so>           GPU backend shared library (.so)\n" ++
            "  --splines-dir <dir>                   Directory with frozen_splines*.npz tables\n" ++
            "  --neutr | --no-neutr | --no-neutr-splines | --neutr-splines <dir>\n" ++
            "  --cpu                                 Force CPU-only fallback mode\n" ++
            "  --served-model-name <name>            Primary served model name\n" ++
            "  --alias <name>                        Add model alias (repeatable)\n" ++
            "  --model-aliases <a,b,...>             Comma-separated model aliases\n" ++
            "  --host 127.0.0.1                      Bind address\n" ++
            "  --port 8085                           Listen port\n" ++
            "  --api-key-file <path> | --api-key <k> Client API bearer key\n" ++
            "  --admin-key-file <path> | --admin-key <k>  Admin endpoint bearer key\n" ++
            "  --mode neutr|reference                Execution mode\n" ++
            "  --exec-mode <auto|all_in_vram|strata_tiered_cache>\n" ++
            "                                        Qwen MoE expert placement (auto: all_in_vram when\n" ++
            "                                        experts fit in VRAM, else strata_tiered_cache)\n" ++
            "  --deterministic | --no-deterministic  Toggle deterministic execution\n" ++
            "  --hyperdrive lossless|warp|superluminal|singularity\n" ++
            "  --hyperdrive-eps <f64>                Hyperdrive tolerance epsilon\n" ++
            "  --allow-request-hotswap [--hotswap-cooldown-sec 30] [--hotswap-max-wait-sec 30]\n\n" ++
            "Context, KV Cache & Memory:\n" ++
            "  --max-context, --max-ctx 16384|auto   Maximum context length (up to 4M, or auto from VRAM)\n" ++
            "  --default-max-tokens <n>              Default completion token limit\n" ++
            "  --kv-dtype <dtype>                    KV dtype (e.g. bf16, fp8, nvfp4)\n" ++
            "  --kv-fp4 | --kv-bf16                  KV precision shortcuts\n" ++
            "  --fp8-kv | --fp8-swa-kv               FP8 KV / sliding-window KV toggles\n" ++
            "  --vmm-kv / --no-vmm-kv                Toggle VMM-backed paged KV cache (auto-ON for --kv-mode full-vmm)\n" ++
            "  --kv-mode auto|full-vmm|qsa|orbital-qsa|narmer-nope|kivi2|keepkv20|narmer-orbital|orbital-kivi2\n" ++
            "  --qsa | --qsa-threshold 65536         QSA sparse attention (superluminal-only)\n" ++
            "  --orbital-lazy-prefill [--orbital-lazy-thresh 16384] [--orbital-lazy-tail 2048] [--orbital-lazy-budget 1536] [--orbital-session-dir <dir>] [--orbital-embed-model <dir|auto|off>] [--orbital-persist-dir <dir>]  (:8086 superluminal-only)\n" ++
            "  --vram-budget-gib <gib>               VRAM budget cap for strata_tiered_cache\n" ++
            "                                        (default: 24 GiB explicit, auto-sized on fallback)\n" ++
            "  --cache-policy <policy> | --cache-dir <dir>\n" ++
            "  --prefix-cache-slots 8 | --prefix-cache-gpu-slots 16 | --prefix-cache-gpu-reserve 2048\n" ++
            "  --prefix-cache-max-mb 2048 | --prefix-cache-dir <dir>\n" ++
            "  --prefix-cache-disk-gb 24 | --prefix-cache-disk-min-tokens 4096\n" ++
            "  --prefix-checkpoint-prompt-end every|off\n" ++
            "  --prefix-checkpoint-turn-end | --no-prefix-checkpoint-turn-end\n" ++
            "  --lossless-kv-compression off|cpu|gpu Bit-exact 0.0 KL KV prefix codec (default: off, env: NEUTR_KV_CODEC)\n" ++
            "  --kv-codec-sms <1..256>               SM cap for GPU KV codec green context (env: NEUTR_KV_CODEC_SMS)\n" ++
            "  --kv-codec-green-ctx | --no-kv-codec-green-ctx  Use CUDA green context for GPU KV codec (env: NEUTR_KV_CODEC_GREEN_CTX)\n" ++
            "  --segment-cache-mb <mb>               Segment cache size\n" ++
            "  --grace-corpus-dir <dir> [--grace-corpus-max-mb <mb>] [--grace-corpus-mmap]\n" ++
            "  --ple-io <mode> | --ple-cache-mb <mb>\n\n" ++
            "Scheduling, Multi-GPU & Speculative Decoding:\n" ++
            "  --max-slots 8 | --reserve-interactive-slots <n> | --max-queue-depth <n>\n" ++
            "  --sleep-on-idle <sec>                 Auto-sleep GPU via VMM after <sec> idle (0=off, env: NEUTR_SLEEP_ON_IDLE_SEC)\n" ++
            "  --sleep-level <1|2>                   GPU sleep level: 1=CPU offload, 2=discard weights (default: 1, env: NEUTR_SLEEP_LEVEL)\n" ++
            "  --async-grammar off|auto|on           Async C2C grammar mask mailbox mode (default: auto, env: NEUTR_ASYNC_GRAMMAR)\n" ++
            "  --prefill-chunk 512 | --max-chunk 4096\n" ++
            "  --devloop-rounds <n> | --stream-rounds, --stream-devloop-rounds <n>\n" ++
            "  --tp <n> | --tp-devices <0,1,...>     Tensor parallelism config\n" ++
            "  --cluster-role master|worker --cluster-peer <ip:port> --cluster-split <0..47>\n" ++
            "  --prefix-mesh-peer <host:port>\n" ++
            "  --no-cuda-graph                       Disable CUDA graph capture\n" ++
            "  --dflash2-dir <dir> | --dflash-dir <dir>\n" ++
            "  --no-dflash                           Disable explicit and sibling DFlash drafter auto-load\n" ++
            "  --dflash2-fc-override <path.df2fc> | --solospec-dir <dir>\n" ++
            "  --cascade-df2 | --no-cascade-df2\n" ++
            "  --draft-k 4 | --batch-draft-k 3 | --adaptive-batch-draft-k | --no-adaptive-batch-draft-k\n" ++
            "  --draft-vocab 0 | --tree-spec 0 | --no-tree-spec | --spec-mode <mode>\n" ++
            "  --spec-min-p <f64> | --batch-spec-min-p <f64> | --spec-greedy-max-temp 0.05\n" ++
            "  --no-suffix-lookup | --no-sam | --conf-thresh 0.22\n" ++
            "  --moe-union-budget <n> | --sam-seed-dir <path>\n" ++
            "  --w3 | --w3-core | --w3-all | --fast-spec | --half-verify | --tree16 | --tree64\n" ++
            "  --wavefront | --no-wavefront | --q2-core | --online-lora | --temporal-pipe | --cascade\n" ++
            "  --wht-e8 | --dual-prec | --adaptive-depth | --no-adaptive-depth | --alpha-sam\n\n" ++
            "Thinking, Sampling, Vision & Embeddings:\n" ++
            "  --enable-thinking | --no-thinking | --no-think-guard\n" ++
            "  --enable-somatic-telemetry            Emit opt-in J3 somatic_signals (default: off)\n" ++
            "  --reasoning-effort <low|medium|high>  Default thinking effort\n" ++
            "  --thinking-temp, --thinking-temperature <f64> | --phase-aware-sampling\n" ++
            "  --thinking-cool-after <n> | --think-converge | --no-think-converge\n" ++
            "  --vision | --no-vision | --vision-mode dynamic|resident|off | --vision-dir <dir>\n" ++
            "  --vision-budget full|reflexive        Hyper-ViT post-adapter token budget (default: full = 0-bit diff, env: NEUTR_VISION_BUDGET)\n" ++
            "  --vision-cache-mb <0..16384>          Host-RAM SHA-256 VisionCache MiB (default: 0 = off, 0 B GPU VRAM)\n" ++
            "  --vision-max-pixels 4194304 | --video-max-tokens 12288 | --vision-allow-file-uri\n" ++
            "  --board-embed-url <url> [--board-embed-key-file <path>] [--board-embed-model bge-small-en-v1.5]\n\n" ++
            "Loop, Photon, Model Aliases & Experimental Tiers:\n" ++
            "  --loop-pack <dir> [--loop-passes 1] [--loop-cd-omega 0.0] [--loop-dual-bank-kv] [--loop-dual-bank-w 256] [--loop-fern-halt-eps 0.0]\n" ++
            "  --photon <path.hfp|path.ghf1> [--photon-mode auto|on_demand|always] [--photon-c4 <path.hfp>] [--photon-adaptive-r-c4 0.0]\n" ++
            "  [--photon-threshold 8192] [--photon-lazy-spans 32] [--photon-front 1024] [--photon-tail 1536] [--photon-adaptive-r 0.0] [--photon-decode-lazy 1]\n" ++
            "  [--photon-win 0] [--photon-commit-hash <hex>]  (Glimmer .ghf1: :8086 superluminal-only, non-TP, tail>=2048 or 0=header default)\n" ++
            "  --q3-alias, --fast-alias <name> | --q3-pruned-alias, --fast-pruned-alias <name> | --nvfp4-alias <name>\n" ++
            "  --q3-vmm-cap-mib, --fast-vmm-cap-mib <n> | --q3-vmm-warm-mib, --fast-vmm-warm-mib <n> | --q3-prefix-max-mb, --fast-prefix-max-mb <n>\n" ++
            "  --wave8-flags <hex|dec> | --no-wave8-streamk | --no-wave8-pdl | --no-wave8-adaptive-k\n" ++
            "  --wave8-tree64 | --no-wave8-tree64 | --wave8-chunked-b64 | --no-wave8-chunked-b64\n" ++
            "  --wave8-thought-gate | --wave8-turboquant | --wave8-lexhash  (superluminal-only)\n" ++
            "  --mflash-kv [--mflash-kv-pages 4096] [--mflash-lookahead-weights <path>] [--mflash-exl3-dir <dir>] [--mflash-tq2]  (:8086 superluminal-only)\n" ++
            "  --selective-kv [--selective-kv-kl-budget 0.05] [--selective-kv-block-size 64] [--selective-kv-top-p 32] [--selective-kv-eta 1]  (:8086 superluminal-only; GPU certified selective global-KV attention)\n" ++
            "  -h, --help                            Show this help and exit\n",
        .{},
    );
}

pub const ParsedExecMode = struct {
    exec_mode: i32,
    explicit: bool,
};

pub fn parseExecModeArg(raw: []const u8) !ParsedExecMode {
    if (std.mem.eql(u8, raw, "auto")) {
        return .{ .exec_mode = 0, .explicit = false };
    } else if (std.mem.eql(u8, raw, "all_in_vram") or std.mem.eql(u8, raw, "full_vram_experts")) {
        return .{ .exec_mode = 0, .explicit = true };
    } else if (std.mem.eql(u8, raw, "strata_tiered_cache")) {
        return .{ .exec_mode = 1, .explicit = true };
    }
    return error.InvalidArgument;
}

pub const MIN_VRAM_BUDGET_GIB: f64 = 0.25;
pub const MAX_VRAM_BUDGET_GIB: f64 = 65536.0;

pub fn parseVramBudgetGibArg(raw: []const u8) !f64 {
    const vb = std.fmt.parseFloat(f64, raw) catch return error.InvalidArgument;
    if (!std.math.isFinite(vb) or vb < MIN_VRAM_BUDGET_GIB or vb > MAX_VRAM_BUDGET_GIB) {
        return error.InvalidArgument;
    }
    return vb;
}

/// Parses CLI arguments starting at `args[1]`, delegating canonical server flags
/// to `server_http_common.parseCommonFlag`. Returns `false` if `--help`/`-h` ran.
pub fn parseCliArgs(allocator: std.mem.Allocator, args: []const []const u8, opts: *CliOptions) !bool {
    var warned_cuda_lib = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];

        // Preserve non-negative `--max-queue-depth 0` semantics (0 = unbounded) while
        // delegating positive values and all other canonical flags to server_http_common.
        if (std.mem.eql(u8, a, "--max-queue-depth") and i + 1 < args.len and std.mem.eql(u8, std.mem.trim(u8, args[i + 1], " \t\r\n"), "0")) {
            i += 1;
            opts.common.max_queue_depth = 0;
            continue;
        }

        const c_res = http_common.parseCommonFlag(args, &i, &opts.common) catch |err| {
            switch (err) {
                error.InvalidKvMode => std.log.err("Invalid --kv-mode: expected auto, full-vmm, qsa, orbital-qsa, narmer-nope, kivi2, keepkv20, narmer-orbital, or orbital-kivi2", .{}),
                error.InvalidMaxContext => std.log.err("Invalid --max-context: expected 'auto' or integer in 1..{d}", .{http_common.MAX_ALLOWED_ORBITAL_CONTEXT}),
                error.InvalidMaxSlots => std.log.err("Invalid --max-slots: expected integer in 1..{d}", .{eng_mod.MAX_SLOTS}),
                error.InvalidQueueDepth => std.log.err("Invalid --max-queue-depth: expected non-negative integer", .{}),
                else => std.log.err("Invalid argument for '{s}': {}", .{ a, err }),
            }
            return err;
        };
        if (c_res.consumed) {
            if (c_res.warning) |w| {
                if (!warned_cuda_lib) {
                    std.log.warn("[ZIG-STRATA] {s}", .{w});
                    warned_cuda_lib = true;
                }
                if (!opts.common.lib_path_canonical_set) {
                    opts.cuda_lib_arg = opts.common.lib_path;
                }
            } else if (std.mem.eql(u8, a, "--lib-path")) {
                opts.cuda_lib_arg = "";
            } else if (std.mem.eql(u8, a, "--kv-mode") and !opts.common.kv_mode_auto) {
                opts.wave5_cli.kv_mode = try glimmer_wave5.Wave5KvMode.parseCli(opts.common.kv_mode);
            }
            continue;
        }

        if (std.mem.eql(u8, a, "--model-dir") or std.mem.eql(u8, a, "--model")) {
            opts.model_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--hf-repo")) {
            opts.hf_repo_arg = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--dry-run-resolve")) {
            opts.dry_run_resolve = true;
        } else if (std.mem.eql(u8, a, "--tokenizer-json")) {
            opts.tokenizer_json = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--splines-dir")) {
            opts.splines_dir_arg = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--served-model-name")) {
            opts.served_model_name = try nextArgVal(args, &i);
            opts.served_model_name_explicit = true;
        } else if (std.mem.eql(u8, a, "--alias")) {
            try opts.aliases.append(try nextArgVal(args, &i));
        } else if (std.mem.eql(u8, a, "--model-aliases")) {
            const csv = try nextArgVal(args, &i);
            try glimmer_srv.parseModelAliasesCsv(allocator, csv, &opts.aliases);
        } else if (std.mem.eql(u8, a, "--api-key-file")) {
            opts.api_key_file = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--api-key")) {
            const k = try nextArgVal(args, &i);
            if (k.len > 0) try opts.inline_api_keys.append(k);
        } else if (std.mem.eql(u8, a, "--admin-key-file")) {
            opts.admin_key_file = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--admin-key")) {
            const k = try nextArgVal(args, &i);
            if (k.len > 0) try opts.inline_admin_keys.append(k);
        } else if (std.mem.eql(u8, a, "--allow-request-hotswap")) {
            opts.allow_request_hotswap = true;
        } else if (std.mem.eql(u8, a, "--hotswap-cooldown-sec")) {
            opts.hotswap_cooldown_sec = @max(0.0, try std.fmt.parseFloat(f64, try nextArgVal(args, &i)));
        } else if (std.mem.eql(u8, a, "--hotswap-max-wait-sec")) {
            opts.hotswap_max_wait_sec = @max(0.0, try std.fmt.parseFloat(f64, try nextArgVal(args, &i)));
        } else if (std.mem.eql(u8, a, "--mode")) {
            const m = try nextArgVal(args, &i);
            opts.mode = if (std.mem.eql(u8, m, "reference")) .reference else .neutr;
        } else if (std.mem.eql(u8, a, "--exec-mode")) {
            const em = try nextArgVal(args, &i);
            const parsed = parseExecModeArg(em) catch |err| {
                if (!builtin.is_test) {
                    std.log.err("Invalid --exec-mode '{s}': expected auto, all_in_vram, or strata_tiered_cache", .{em});
                }
                return err;
            };
            opts.exec_mode = parsed.exec_mode;
            opts.exec_mode_explicit = parsed.explicit;
        } else if (std.mem.eql(u8, a, "--vram-budget-gib")) {
            const vb_s = try nextArgVal(args, &i);
            const vb = parseVramBudgetGibArg(vb_s) catch |err| {
                if (!builtin.is_test) {
                    std.log.err("Invalid --vram-budget-gib '{s}': expected finite number in [{d}, {d}] GiB", .{ vb_s, MIN_VRAM_BUDGET_GIB, MAX_VRAM_BUDGET_GIB });
                }
                return err;
            };
            opts.vram_budget_gib = vb;
            opts.vram_budget_explicit = true;
        } else if (std.mem.eql(u8, a, "--cache-policy")) {
            const cp = try nextArgVal(args, &i);
            opts.cache_policy = if (std.mem.eql(u8, cp, "classic_lru")) 0 else 1;
        } else if (std.mem.eql(u8, a, "--max-chunk")) {
            opts.max_chunk_arg = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
            opts.max_chunk_set = true;
        } else if (std.mem.eql(u8, a, "--prefix-cache-slots")) {
            opts.prefix_cache_slots = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
            opts.prefix_cache_slots_set = true;
        } else if (std.mem.eql(u8, a, "--prefix-cache-gpu-slots")) {
            const raw_gs_s = try nextArgVal(args, &i);
            const raw_gpu_slots = std.fmt.parseInt(usize, raw_gs_s, 10) catch {
                std.log.err("Invalid --prefix-cache-gpu-slots '{s}': expected integer in 0..32", .{raw_gs_s});
                return error.InvalidArgument;
            };
            opts.prefix_cache_gpu_slots = @min(@as(usize, 32), raw_gpu_slots);
        } else if (std.mem.eql(u8, a, "--prefix-checkpoint-prompt-end")) {
            const raw_pe = try nextArgVal(args, &i);
            if (std.ascii.eqlIgnoreCase(raw_pe, "every") or std.ascii.eqlIgnoreCase(raw_pe, "on")) {
                opts.prefix_checkpoint_prompt_end = "every";
            } else if (std.ascii.eqlIgnoreCase(raw_pe, "off") or std.ascii.eqlIgnoreCase(raw_pe, "none")) {
                opts.prefix_checkpoint_prompt_end = "off";
            } else {
                std.log.err("Invalid --prefix-checkpoint-prompt-end '{s}': expected every or off", .{raw_pe});
                return error.InvalidArgument;
            }
        } else if (std.mem.eql(u8, a, "--prefix-checkpoint-turn-end")) {
            if (i + 1 < args.len and args[i + 1].len > 0 and args[i + 1][0] != '-') {
                const raw_te = try nextArgVal(args, &i);
                if (std.ascii.eqlIgnoreCase(raw_te, "on") or std.ascii.eqlIgnoreCase(raw_te, "true") or std.mem.eql(u8, raw_te, "1")) {
                    opts.prefix_checkpoint_turn_end = true;
                } else if (std.ascii.eqlIgnoreCase(raw_te, "off") or std.ascii.eqlIgnoreCase(raw_te, "false") or std.mem.eql(u8, raw_te, "0")) {
                    opts.prefix_checkpoint_turn_end = false;
                } else {
                    std.log.err("Invalid --prefix-checkpoint-turn-end '{s}': expected on, off, true, false, 1, or 0", .{raw_te});
                    return error.InvalidArgument;
                }
            } else {
                opts.prefix_checkpoint_turn_end = true;
            }
        } else if (std.mem.eql(u8, a, "--no-prefix-checkpoint-turn-end")) {
            opts.prefix_checkpoint_turn_end = false;
        } else if (std.mem.eql(u8, a, "--prefix-cache-gpu-reserve")) {
            const raw_reserve = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.prefix_cache_gpu_reserve_tokens = @max(@as(i32, 0), raw_reserve);
        } else if (std.mem.eql(u8, a, "--prefix-cache-max-mb")) {
            opts.prefix_cache_max_mb = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--prefix-cache-dir")) {
            opts.prefix_cache_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--prefix-cache-disk-gb")) {
            const gb = try std.fmt.parseFloat(f64, try nextArgVal(args, &i));
            if (!std.math.isFinite(gb) or gb < 0.0) {
                std.log.err("Invalid --prefix-cache-disk-gb '{d}': expected finite number >= 0.0", .{gb});
                return error.InvalidArgument;
            }
            opts.prefix_cache_disk_gb = gb;
        } else if (std.mem.eql(u8, a, "--prefix-cache-disk-min-tokens")) {
            opts.prefix_cache_disk_min_tokens = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--grace-corpus-dir")) {
            opts.grace_corpus_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--grace-corpus-max-mb")) {
            const cmb = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
            if (cmb == 0) {
                std.log.err("Invalid --grace-corpus-max-mb '0': expected integer >= 1", .{});
                return error.InvalidArgument;
            }
            opts.grace_corpus_max_mb = cmb;
        } else if (std.mem.eql(u8, a, "--grace-corpus-mmap")) {
            opts.grace_corpus_mmap = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--default-max-tokens")) {
            opts.default_max_tokens = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--draft-k")) {
            opts.draft_k = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.draft_k_explicit = opts.draft_k;
        } else if (std.mem.eql(u8, a, "--hyperdrive")) {
            if (i + 1 < args.len and args[i + 1].len > 0 and args[i + 1][0] != '-') {
                const raw_hd = try nextArgVal(args, &i);
                if (std.ascii.eqlIgnoreCase(raw_hd, "off") or std.ascii.eqlIgnoreCase(raw_hd, "none")) {
                    opts.hyperdrive_tier = .lossless;
                } else {
                    opts.hyperdrive_tier = hyperdrive.parseTier(raw_hd) orelse {
                        std.log.err("Invalid --hyperdrive '{s}': expected off, lossless, warp, superluminal, or singularity", .{raw_hd});
                        return error.InvalidArgument;
                    };
                }
            } else {
                opts.hyperdrive_tier = .superluminal;
            }
        } else if (std.mem.eql(u8, a, "--hyperdrive-eps")) {
            const raw_eps = try nextArgVal(args, &i);
            const eps_v = std.fmt.parseFloat(f32, raw_eps) catch {
                std.log.err("Invalid --hyperdrive-eps '{s}': expected finite float in [0.0, 0.25]", .{raw_eps});
                return error.InvalidArgument;
            };
            if (!std.math.isFinite(eps_v) or eps_v < 0.0 or eps_v > 0.25) {
                std.log.err("Invalid --hyperdrive-eps '{s}': expected finite float in [0.0, 0.25]", .{raw_eps});
                return error.InvalidArgument;
            }
            opts.hyperdrive_lenient_eps = eps_v;
        } else if (std.mem.eql(u8, a, "--orbital-lazy-prefill")) {
            opts.orbital_lazy_prefill = true;
        } else if (std.mem.eql(u8, a, "--orbital-lazy-thresh")) {
            const raw_lt = try nextArgVal(args, &i);
            opts.orbital_lazy_thresh = std.fmt.parseInt(usize, raw_lt, 10) catch {
                std.log.err("Invalid --orbital-lazy-thresh '{s}': expected positive integer", .{raw_lt});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--orbital-lazy-tail")) {
            const raw_tl = try nextArgVal(args, &i);
            opts.orbital_lazy_tail = std.fmt.parseInt(usize, raw_tl, 10) catch {
                std.log.err("Invalid --orbital-lazy-tail '{s}': expected positive integer", .{raw_tl});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--orbital-lazy-budget")) {
            const raw_lb = try nextArgVal(args, &i);
            opts.orbital_lazy_budget = std.fmt.parseInt(usize, raw_lb, 10) catch {
                std.log.err("Invalid --orbital-lazy-budget '{s}': expected positive integer", .{raw_lb});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--orbital-session-dir")) {
            opts.orbital_session_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--orbital-embed-model")) {
            opts.orbital_embed_model = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--orbital-persist-dir")) {
            opts.orbital_persist_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--cascade-df2")) {
            opts.wave5_cli.cascade_df2 = true;
        } else if (std.mem.eql(u8, a, "--no-cascade-df2")) {
            opts.wave5_cli.cascade_df2 = false;
        } else if (std.mem.eql(u8, a, "--qsa-threshold")) {
            const raw_qt = try nextArgVal(args, &i);
            const qt_v = std.fmt.parseInt(i32, raw_qt, 10) catch {
                std.log.err("Invalid --qsa-threshold '{s}': expected integer in 1..{d}", .{ raw_qt, glimmer_wave5.MAX_CONTEXT_TOKENS });
                return error.InvalidArgument;
            };
            if (qt_v <= 0 or qt_v > @as(i32, @intCast(glimmer_wave5.MAX_CONTEXT_TOKENS))) {
                std.log.err("Invalid --qsa-threshold '{d}': expected integer in 1..{d}", .{ qt_v, glimmer_wave5.MAX_CONTEXT_TOKENS });
                return error.InvalidArgument;
            }
            opts.wave5_cli.qsa_threshold = qt_v;
            opts.wave5_cli.qsa_threshold_explicit = true;
        } else if (std.mem.eql(u8, a, "--wave8-flags")) {
            const raw_w8 = try nextArgVal(args, &i);
            opts.wave8_cli.explicit_flags = glimmer_wave8.parseWave8FlagsValue(raw_w8) catch {
                std.log.err("Invalid --wave8-flags '{s}': expected hex (0x...) or decimal uint64 bitmask", .{raw_w8});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--no-wave8-streamk")) {
            opts.wave8_cli.no_streamk = true;
        } else if (std.mem.eql(u8, a, "--no-wave8-pdl")) {
            opts.wave8_cli.no_pdl = true;
        } else if (std.mem.eql(u8, a, "--no-wave8-adaptive-k")) {
            opts.wave8_cli.no_adaptive_k = true;
        } else if (std.mem.eql(u8, a, "--wave8-tree64")) {
            opts.wave8_cli.tree64 = true;
            opts.wave8_cli.no_tree64 = false;
        } else if (std.mem.eql(u8, a, "--no-wave8-tree64")) {
            opts.wave8_cli.no_tree64 = true;
            opts.wave8_cli.tree64 = false;
        } else if (std.mem.eql(u8, a, "--wave8-chunked-b64")) {
            opts.wave8_cli.chunked_b64 = true;
            opts.wave8_cli.no_chunked_b64 = false;
        } else if (std.mem.eql(u8, a, "--no-wave8-chunked-b64")) {
            opts.wave8_cli.no_chunked_b64 = true;
            opts.wave8_cli.chunked_b64 = false;
        } else if (std.mem.eql(u8, a, "--wave8-thought-gate")) {
            opts.wave8_cli.thought_gate = true;
        } else if (std.mem.eql(u8, a, "--wave8-turboquant")) {
            opts.wave8_cli.turboquant = true;
        } else if (std.mem.eql(u8, a, "--wave8-lexhash")) {
            opts.wave8_cli.lexhash = true;
        } else if (std.mem.eql(u8, a, "--mflash-kv")) {
            opts.mflash_kv_cli = true;
        } else if (std.mem.eql(u8, a, "--mflash-kv-pages")) {
            const raw_mp = try nextArgVal(args, &i);
            const mp_v = std.fmt.parseInt(u32, raw_mp, 10) catch {
                std.log.err("Invalid --mflash-kv-pages '{s}': expected integer >= 16", .{raw_mp});
                return error.InvalidArgument;
            };
            if (mp_v < 16) {
                std.log.err("Invalid --mflash-kv-pages {d}: expected >= 16", .{mp_v});
                return error.InvalidArgument;
            }
            opts.mflash_pool_pages_4k = mp_v;
        } else if (std.mem.eql(u8, a, "--mflash-lookahead-weights")) {
            opts.mflash_lookahead_weights = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--mflash-exl3-dir")) {
            opts.mflash_exl3_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--mflash-tq2")) {
            opts.mflash_tq2_storage = true;
        } else if (std.mem.eql(u8, a, "--selective-kv")) {
            opts.selective_kv_cli = true;
        } else if (std.mem.eql(u8, a, "--selective-kv-kl-budget")) {
            const raw_kb = try nextArgVal(args, &i);
            const kb = std.fmt.parseFloat(f32, raw_kb) catch {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-kl-budget '{s}': expected float in (0.0, 2.0]", .{raw_kb});
                return error.InvalidArgument;
            };
            if (!std.math.isFinite(kb) or kb <= 0.0 or kb > 2.0) {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-kl-budget {d}: expected finite value in (0.0, 2.0]", .{kb});
                return error.InvalidArgument;
            }
            opts.selective_kv_kl_budget = kb;
        } else if (std.mem.eql(u8, a, "--selective-kv-block-size")) {
            const raw_bs = try nextArgVal(args, &i);
            const bs = std.fmt.parseInt(i32, raw_bs, 10) catch {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-block-size '{s}': expected 16 or 64", .{raw_bs});
                return error.InvalidArgument;
            };
            if (bs != 16 and bs != 64) {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-block-size {d}: expected 16 or 64", .{bs});
                return error.InvalidArgument;
            }
            opts.selective_kv_block_size = bs;
        } else if (std.mem.eql(u8, a, "--selective-kv-top-p")) {
            const raw_tp = try nextArgVal(args, &i);
            const tp = std.fmt.parseInt(i32, raw_tp, 10) catch {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-top-p '{s}': expected integer >= 1", .{raw_tp});
                return error.InvalidArgument;
            };
            if (tp < 1 or tp > 65536) {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-top-p {d}: expected integer in 1..65536", .{tp});
                return error.InvalidArgument;
            }
            opts.selective_kv_top_p = tp;
        } else if (std.mem.eql(u8, a, "--selective-kv-eta")) {
            const raw_eta = try nextArgVal(args, &i);
            const eta = std.fmt.parseInt(i32, raw_eta, 10) catch {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-eta '{s}': expected 0 or 1", .{raw_eta});
                return error.InvalidArgument;
            };
            if (eta != 0 and eta != 1) {
                if (!@import("builtin").is_test) std.log.err("Invalid --selective-kv-eta {d}: expected 0 or 1", .{eta});
                return error.InvalidArgument;
            }
            opts.selective_kv_eta_summary = eta;
        } else if (std.mem.eql(u8, a, "--devloop-rounds")) {
            const raw_dr = try nextArgVal(args, &i);
            const dr_v = std.fmt.parseInt(i32, raw_dr, 10) catch {
                std.log.err("Invalid --devloop-rounds '{s}': expected integer in 1..16", .{raw_dr});
                return error.InvalidArgument;
            };
            if (dr_v < 1 or dr_v > 16) {
                std.log.err("Invalid --devloop-rounds '{d}': expected integer in 1..16", .{dr_v});
                return error.InvalidArgument;
            }
            opts.devloop_rounds = dr_v;
        } else if (std.mem.eql(u8, a, "--stream-rounds") or std.mem.eql(u8, a, "--stream-devloop-rounds")) {
            const raw_sr = try nextArgVal(args, &i);
            if (std.ascii.eqlIgnoreCase(raw_sr, "auto")) {
                opts.stream_rounds = 0;
            } else {
                const sr_v = std.fmt.parseInt(i32, raw_sr, 10) catch {
                    std.log.err("Invalid {s} '{s}': expected 'auto' or integer in 1..16", .{ a, raw_sr });
                    return error.InvalidArgument;
                };
                if (sr_v < 1 or sr_v > 16) {
                    std.log.err("Invalid {s} '{d}': expected 'auto' or integer in 1..16", .{ a, sr_v });
                    return error.InvalidArgument;
                }
                opts.stream_rounds = sr_v;
            }
        } else if (std.mem.eql(u8, a, "--batch-draft-k")) {
            opts.batch_draft_k = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.batch_draft_k_explicit = opts.batch_draft_k;
        } else if (std.mem.eql(u8, a, "--adaptive-batch-draft-k")) {
            opts.adaptive_batch_draft_k_cli = true;
        } else if (std.mem.eql(u8, a, "--no-adaptive-batch-draft-k")) {
            opts.adaptive_batch_draft_k_cli = false;
        } else if (std.mem.eql(u8, a, "--board-embed-url")) {
            opts.board_embed_url = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--board-embed-key-file")) {
            opts.board_embed_key_file = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--board-embed-model")) {
            opts.board_embed_model = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--spec-min-p")) {
            opts.spec_min_p = try std.fmt.parseFloat(f32, try nextArgVal(args, &i));
        } else if (std.mem.eql(u8, a, "--spec-greedy-max-temp")) {
            opts.spec_greedy_max_temp = try std.fmt.parseFloat(f64, try nextArgVal(args, &i));
            opts.spec_greedy_max_temp_set = true;
        } else if (std.mem.eql(u8, a, "--thinking-temp") or std.mem.eql(u8, a, "--thinking-temperature")) {
            const tt = try std.fmt.parseFloat(f64, try nextArgVal(args, &i));
            if (!std.math.isFinite(tt) or tt < 0.0) {
                std.log.err("Invalid {s} '{d}': expected finite number >= 0.0", .{ a, tt });
                return error.InvalidArgument;
            }
            opts.explicit_thinking_temp = tt;
        } else if (std.mem.eql(u8, a, "--phase-aware-sampling")) {
            opts.phase_aware_sampling = true;
        } else if (std.mem.eql(u8, a, "--thinking-cool-after")) {
            opts.default_thinking_cool_after = try std.fmt.parseInt(u32, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--think-converge")) {
            opts.default_think_converge = true;
        } else if (std.mem.eql(u8, a, "--no-think-converge")) {
            opts.default_think_converge = false;
        } else if (std.mem.eql(u8, a, "--draft-vocab")) {
            opts.mtp_draft_vocab = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--tree-spec")) {
            opts.tree_spec = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.tree_spec_explicit = true;
        } else if (std.mem.eql(u8, a, "--no-tree-spec")) {
            opts.tree_spec = 0;
            opts.tree_spec_explicit = true;
        } else if (std.mem.eql(u8, a, "--no-cuda-graph")) {
            opts.use_cuda_graph = false;
        } else if (std.mem.eql(u8, a, "--no-suffix-lookup")) {
            opts.suffix_lookup = false;
        } else if (std.mem.eql(u8, a, "--enable-thinking")) {
            opts.enable_thinking = true;
            opts.enable_thinking_explicit = true;
        } else if (std.mem.eql(u8, a, "--enable-somatic-telemetry")) {
            opts.enable_somatic_telemetry = true;
        } else if (std.mem.eql(u8, a, "--no-thinking")) {
            opts.enable_thinking = false;
            opts.enable_thinking_explicit = false;
        } else if (std.mem.eql(u8, a, "--reasoning-effort")) {
            opts.raw_reasoning_effort = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--chat-template")) {
            opts.chat_template_arg = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ple-io")) {
            opts.ple_io = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ple-cache-mb")) {
            opts.ple_cache_mb = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--qsa")) {
            opts.enable_qsa = true;
        } else if (std.mem.eql(u8, a, "--kv-dtype")) {
            opts.kv_dtype = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--batch-spec-min-p")) {
            opts.batch_spec_min_p = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--dflash2-dir")) {
            opts.dflash2_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--dflash-dir")) {
            opts.dflash_dir_arg = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--no-dflash")) {
            opts.no_dflash = true;
        } else if (std.mem.eql(u8, a, "--kv-fp4")) {
            opts.kv_fp4_explicit = true;
            opts.kv_bf16_explicit = false;
        } else if (std.mem.eql(u8, a, "--kv-bf16")) {
            opts.kv_bf16_explicit = true;
            opts.kv_fp4_explicit = false;
        } else if (std.mem.eql(u8, a, "--segment-cache-mb")) {
            opts.segment_cache_mb = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--dflash2-fc-override")) {
            opts.dflash2_fc_override = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--solospec-dir")) {
            opts.solospec_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--loop-pack")) {
            opts.loop_pack_dir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--photon")) {
            opts.photon_path = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--photon-mode")) {
            const raw_pm = try nextArgVal(args, &i);
            opts.photon_mode = eng_mod.PhotonServerMode.parse(raw_pm) orelse {
                std.log.err("Invalid --photon-mode '{s}': expected auto, on_demand, or always", .{raw_pm});
                return error.InvalidArgument;
            };
            opts.photon_mode_set = true;
        } else if (std.mem.eql(u8, a, "--photon-c4")) {
            opts.photon_c4_path = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--photon-adaptive-r-c4")) {
            const ar4 = try std.fmt.parseFloat(f32, try nextArgVal(args, &i));
            if (!std.math.isFinite(ar4) or ar4 < 0.0) {
                std.log.err("Invalid --photon-adaptive-r-c4 '{d}': expected finite number >= 0.0", .{ar4});
                return error.InvalidArgument;
            }
            opts.photon_adaptive_r_c4 = ar4;
            opts.photon_adaptive_r_c4_set = true;
        } else if (std.mem.eql(u8, a, "--photon-threshold")) {
            opts.photon_threshold = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.photon_opts_set = true;
        } else if (std.mem.eql(u8, a, "--photon-lazy-spans")) {
            opts.photon_lazy_spans = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.photon_opts_set = true;
        } else if (std.mem.eql(u8, a, "--photon-front")) {
            opts.photon_front = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.photon_opts_set = true;
        } else if (std.mem.eql(u8, a, "--photon-tail")) {
            opts.photon_tail = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.photon_tail_set = true;
            opts.photon_opts_set = true;
        } else if (std.mem.eql(u8, a, "--photon-win")) {
            const raw_pw = try nextArgVal(args, &i);
            const pw = std.fmt.parseInt(i32, raw_pw, 10) catch {
                std.log.err("Invalid --photon-win '{s}': expected 0 or multiple of 64 in [64, 8192]", .{raw_pw});
                return error.InvalidArgument;
            };
            if (pw != 0 and (pw < 64 or pw > 8192 or @mod(pw, 64) != 0)) {
                std.log.err("Invalid --photon-win '{d}': expected 0 or multiple of 64 in [64, 8192]", .{pw});
                return error.InvalidArgument;
            }
            opts.photon_win = pw;
            opts.photon_win_set = true;
        } else if (std.mem.eql(u8, a, "--photon-commit-hash")) {
            const raw_ph = std.mem.trim(u8, try nextArgVal(args, &i), " \t\r\n");
            const hex_body = if (raw_ph.len >= 2 and raw_ph[0] == '0' and (raw_ph[1] == 'x' or raw_ph[1] == 'X'))
                raw_ph[2..]
            else
                raw_ph;
            if (hex_body.len == 0) {
                std.log.err("Invalid --photon-commit-hash '{s}': expected non-zero 64-bit hex integer", .{raw_ph});
                return error.InvalidArgument;
            }
            const parsed_hash = std.fmt.parseInt(u64, hex_body, 16) catch {
                std.log.err("Invalid --photon-commit-hash '{s}': expected non-zero 64-bit hex integer", .{raw_ph});
                return error.InvalidArgument;
            };
            if (parsed_hash == 0) {
                std.log.err("Invalid --photon-commit-hash '{s}': commit hash must be non-zero", .{raw_ph});
                return error.InvalidArgument;
            }
            opts.photon_commit_hash = parsed_hash;
            opts.photon_commit_hash_set = true;
        } else if (std.mem.eql(u8, a, "--photon-adaptive-r")) {
            const ar = try std.fmt.parseFloat(f32, try nextArgVal(args, &i));
            if (!std.math.isFinite(ar) or ar < 0.0) {
                std.log.err("Invalid --photon-adaptive-r '{d}': expected finite number >= 0.0", .{ar});
                return error.InvalidArgument;
            }
            opts.photon_adaptive_r = ar;
            opts.photon_opts_set = true;
        } else if (std.mem.eql(u8, a, "--photon-decode-lazy")) {
            opts.photon_decode_lazy = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
            opts.photon_opts_set = true;
        } else if (std.mem.eql(u8, a, "--loop-passes")) {
            opts.default_loop_passes = try std.fmt.parseInt(i32, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--loop-cd-omega")) {
            const w = try std.fmt.parseFloat(f32, try nextArgVal(args, &i));
            if (!std.math.isFinite(w) or w < 0.0 or w > 1.0) {
                std.log.err("Invalid --loop-cd-omega '{d}': expected number in [0.0, 1.0]", .{w});
                return error.InvalidArgument;
            }
            opts.default_loop_cd_omega = w;
        } else if (std.mem.eql(u8, a, "--loop-dual-bank-kv")) {
            opts.fern_dual_bank_cfg.enabled = true;
        } else if (std.mem.eql(u8, a, "--loop-dual-bank-w")) {
            const raw_w = try nextArgVal(args, &i);
            opts.fern_dual_bank_cfg.window_w = eng_mod.parseFernDualBankWindowW(raw_w) catch {
                std.log.err("Invalid --loop-dual-bank-w '{s}': expected integer in [{d}, {d}]", .{
                    raw_w,
                    eng_mod.FERN_DUAL_BANK_MIN_W,
                    eng_mod.FERN_DUAL_BANK_MAX_W,
                });
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--loop-fern-halt-eps")) {
            const raw_eps = try nextArgVal(args, &i);
            opts.fern_dual_bank_cfg.halt_eps = eng_mod.parseFernHaltEps(raw_eps) catch {
                std.log.err("Invalid --loop-fern-halt-eps '{s}': expected finite number >= 0.0", .{raw_eps});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--q3-alias") or std.mem.eql(u8, a, "--fast-alias")) {
            opts.q3_alias = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--q3-pruned-alias") or std.mem.eql(u8, a, "--fast-pruned-alias")) {
            opts.q3_pruned_alias = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--nvfp4-alias")) {
            opts.nvfp4_alias = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--q3-vmm-cap-mib") or std.mem.eql(u8, a, "--fast-vmm-cap-mib")) {
            opts.fast_vmm_cap_mib = try std.fmt.parseInt(i64, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--q3-vmm-warm-mib") or std.mem.eql(u8, a, "--fast-vmm-warm-mib")) {
            opts.fast_vmm_warm_mib = try std.fmt.parseInt(i64, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--q3-prefix-max-mb") or std.mem.eql(u8, a, "--fast-prefix-max-mb")) {
            opts.fast_prefix_max_mb = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--w3")) {
            opts.cache_subdir = ".neutr_w3_cache";
        } else if (std.mem.eql(u8, a, "--cache-dir")) {
            opts.cache_subdir = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--spec-mode")) {
            const raw_sm = try nextArgVal(args, &i);
            opts.spec_mode = eng_mod.SpecMode.parse(raw_sm) orelse {
                std.log.err("Invalid --spec-mode '{s}': expected exact or fast", .{raw_sm});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--moe-union-budget")) {
            const raw_b = try nextArgVal(args, &i);
            if (std.mem.indexOfScalar(u8, raw_b, ':')) |colon| {
                opts.moe_union_cap_per_req = try std.fmt.parseInt(i32, raw_b[0..colon], 10);
                opts.moe_union_cap_max = try std.fmt.parseInt(i32, raw_b[colon + 1 ..], 10);
            } else {
                opts.moe_union_cap_per_req = try std.fmt.parseInt(i32, raw_b, 10);
                opts.moe_union_cap_max = @max(opts.moe_union_cap_per_req, 64);
            }
            opts.moe_union_budget_set = true;
        } else if (std.mem.eql(u8, a, "--adaptive-depth")) {
            opts.adaptive_depth = true;
        } else if (std.mem.eql(u8, a, "--no-adaptive-depth")) {
            opts.adaptive_depth = false;
        } else if (std.mem.eql(u8, a, "--no-think-guard")) {
            opts.think_guard_enabled = false;
        } else if (std.mem.eql(u8, a, "--vision-mode")) {
            const raw_vm = try nextArgVal(args, &i);
            opts.vision_mode = if (std.ascii.eqlIgnoreCase(raw_vm, "eager"))
                .resident
            else
                eng_mod.VisionMode.parse(raw_vm) orelse {
                    std.log.err("Invalid --vision-mode '{s}': expected dynamic, resident, eager, or off", .{raw_vm});
                    return error.InvalidArgument;
                };
            if (opts.vision_mode == .off) opts.vision_required = false;
        } else if (std.mem.eql(u8, a, "--vision-budget")) {
            const raw_vb = try nextArgVal(args, &i);
            opts.vision_budget = vision_mod.VisionBudget.parse(raw_vb) orelse {
                if (!builtin.is_test) std.log.err("Invalid --vision-budget '{s}': expected full or reflexive", .{raw_vb});
                return error.InvalidArgument;
            };
            opts.vision_budget_set = true;
        } else if (std.mem.eql(u8, a, "--vision")) {
            opts.vision_required = true;
            if (opts.vision_mode == .off) opts.vision_mode = .dynamic;
        } else if (std.mem.eql(u8, a, "--no-vision")) {
            opts.vision_mode = .off;
            opts.vision_required = false;
        } else if (std.mem.eql(u8, a, "--vision-dir")) {
            opts.vision_dir_override = try nextArgVal(args, &i);
            opts.vision_required = true;
            if (opts.vision_mode == .off) opts.vision_mode = .dynamic;
        } else if (std.mem.eql(u8, a, "--vision-max-pixels")) {
            opts.vision_max_pixels = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--vision-cache-mb")) {
            const raw_vcm = try nextArgVal(args, &i);
            const vcm = std.fmt.parseInt(i32, raw_vcm, 10) catch {
                if (!@import("builtin").is_test) std.log.err("Invalid --vision-cache-mb '{s}': expected integer in 0..16384", .{raw_vcm});
                return error.InvalidArgument;
            };
            if (vcm < 0 or vcm > 16384) {
                if (!@import("builtin").is_test) std.log.err("Invalid --vision-cache-mb {d}: expected integer in 0..16384", .{vcm});
                return error.InvalidArgument;
            }
            opts.vision_cache_mb = vcm;
        } else if (std.mem.eql(u8, a, "--video-max-tokens")) {
            const raw_vmt = try nextArgVal(args, &i);
            opts.video_max_tokens = parseVideoMaxTokens(raw_vmt) catch {
                std.log.err("Invalid --video-max-tokens '{s}': expected integer in {d}..{d}", .{
                    raw_vmt,
                    vision_mod.MIN_VIDEO_MAX_TOKENS,
                    vision_mod.MAX_VIDEO_MAX_TOKENS,
                });
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--vision-allow-file-uri")) {
            opts.vision_allow_file_uri = true;
        } else if (std.mem.eql(u8, a, "--reserve-interactive-slots")) {
            opts.reserve_interactive_slots = try std.fmt.parseInt(usize, try nextArgVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--sleep-on-idle")) {
            const raw_sec = try nextArgVal(args, &i);
            opts.sleep_on_idle_sec = std.fmt.parseInt(u64, std.mem.trim(u8, raw_sec, " \t\r\n"), 10) catch {
                if (!builtin.is_test) std.log.err("Invalid --sleep-on-idle '{s}': expected non-negative integer seconds", .{raw_sec});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--sleep-level")) {
            const raw_lvl = try nextArgVal(args, &i);
            const lvl = std.fmt.parseInt(i32, std.mem.trim(u8, raw_lvl, " \t\r\n"), 10) catch {
                if (!builtin.is_test) std.log.err("Invalid --sleep-level '{s}': expected 1 or 2", .{raw_lvl});
                return error.InvalidArgument;
            };
            if (lvl != 1 and lvl != 2) {
                if (!builtin.is_test) std.log.err("Invalid --sleep-level {d}: expected 1 or 2", .{lvl});
                return error.InvalidArgument;
            }
            opts.sleep_level = lvl;
        } else if (std.mem.eql(u8, a, "--lossless-kv-compression")) {
            const raw_kc = try nextArgVal(args, &i);
            opts.lossless_kv_compression = http_common.parseKvCodecMode(raw_kc) orelse {
                if (!builtin.is_test) std.log.err("Invalid --lossless-kv-compression '{s}': expected off, cpu, or gpu", .{raw_kc});
                return error.InvalidArgument;
            };
            opts.lossless_kv_compression_set = true;
        } else if (std.mem.eql(u8, a, "--kv-codec-sms")) {
            const raw_sms = try nextArgVal(args, &i);
            const sms_v = std.fmt.parseInt(i32, std.mem.trim(u8, raw_sms, " \t\r\n"), 10) catch {
                if (!builtin.is_test) std.log.err("Invalid --kv-codec-sms '{s}': expected integer in 1..256", .{raw_sms});
                return error.InvalidArgument;
            };
            if (sms_v < 1 or sms_v > 256) {
                if (!builtin.is_test) std.log.err("Invalid --kv-codec-sms {d}: expected integer in 1..256", .{sms_v});
                return error.InvalidArgument;
            }
            opts.kv_codec_sms = sms_v;
            opts.kv_codec_sms_set = true;
        } else if (std.mem.eql(u8, a, "--kv-codec-green-ctx")) {
            opts.kv_codec_green_ctx = true;
            opts.kv_codec_green_ctx_set = true;
        } else if (std.mem.eql(u8, a, "--no-kv-codec-green-ctx")) {
            opts.kv_codec_green_ctx = false;
            opts.kv_codec_green_ctx_set = true;
        } else if (std.mem.eql(u8, a, "--async-grammar")) {
            const raw_ag = try nextArgVal(args, &i);
            opts.async_grammar = http_common.parseAsyncGrammarMode(raw_ag) orelse {
                if (!builtin.is_test) std.log.err("Invalid --async-grammar '{s}': expected off, auto, or on", .{raw_ag});
                return error.InvalidArgument;
            };
            opts.async_grammar_set = true;
        } else if (std.mem.eql(u8, a, "--arch")) {
            opts.arch_arg = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--deterministic")) {
            opts.deterministic_mode = true;
        } else if (std.mem.eql(u8, a, "--no-deterministic")) {
            opts.deterministic_mode = false;
        } else if (std.mem.eql(u8, a, "--fp8-kv")) {
            opts.gl_fp8_kv = true;
        } else if (std.mem.eql(u8, a, "--fp8-swa-kv")) {
            opts.gl_fp8_swa_kv = true;
        } else if (std.mem.eql(u8, a, "--neutr")) {
            opts.gl_neutr_explicit = true;
        } else if (std.mem.eql(u8, a, "--no-neutr") or std.mem.eql(u8, a, "--no-neutr-splines")) {
            opts.gl_neutr_explicit = false;
        } else if (std.mem.eql(u8, a, "--neutr-splines")) {
            opts.gl_neutr_explicit = true;
        } else if (std.mem.eql(u8, a, "--tp")) {
            const raw_tp = try nextArgVal(args, &i);
            const parsed_tp = std.fmt.parseInt(i32, raw_tp, 10) catch {
                std.log.err("Invalid --tp '{s}': expected 1, 2, 4, or 8", .{raw_tp});
                return error.InvalidArgument;
            };
            if (parsed_tp != 1 and parsed_tp != 2 and parsed_tp != 4 and parsed_tp != 8) {
                std.log.err("Invalid --tp '{d}': supported values are 1, 2, 4, 8", .{parsed_tp});
                return error.InvalidArgument;
            }
            opts.glimmer_tp_size = parsed_tp;
        } else if (std.mem.eql(u8, a, "--tp-devices")) {
            const raw_devs = try nextArgVal(args, &i);
            opts.glimmer_tp_devices.clearRetainingCapacity();
            var it = std.mem.splitScalar(u8, raw_devs, ',');
            while (it.next()) |tok| {
                const trimmed = std.mem.trim(u8, tok, " \t");
                if (trimmed.len == 0) continue;
                const d = std.fmt.parseInt(i32, trimmed, 10) catch {
                    std.log.err("Invalid device ID '{s}' in --tp-devices '{s}'", .{ trimmed, raw_devs });
                    return error.InvalidArgument;
                };
                if (d < 0 or d >= 16) {
                    std.log.err("Out-of-range device ID {d} in --tp-devices", .{d});
                    return error.InvalidArgument;
                }
                try opts.glimmer_tp_devices.append(d);
            }
        } else if (std.mem.eql(u8, a, "--cpu")) {
            opts.cpu_mode = true;
        } else if (std.mem.eql(u8, a, "--no-q8x2") or std.mem.eql(u8, a, "--mtp-keep-q8")) {
            // accepted for CLI parity with strata_openai_server.py
        } else if (std.mem.eql(u8, a, "--mtp-gguf")) {
            _ = try nextArgVal(args, &i);
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            printHelp();
            return false;
        }
    }
    return true;
}

// =============================================================================
// Unit Tests
// =============================================================================

test "parseCliArgs delegates canonical flags to server_http_common while preserving defaults" {
    const alloc = std.testing.allocator;
    var opts = CliOptions.init(alloc);
    defer opts.deinit();

    // Verify Qwen server defaults preserved
    try std.testing.expectEqual(@as(u16, 8085), opts.common.port);
    try std.testing.expectEqual(@as(i32, 16384), opts.common.max_context);
    try std.testing.expectEqual(@as(usize, 8), opts.common.max_slots);
    try std.testing.expectEqual(@as(usize, 512), opts.common.prefill_chunk);

    const argv = [_][]const u8{
        "strata-openai-server",
        "--model-dir",
        "/tmp/m",
        "--host",
        "0.0.0.0",
        "--port",
        "8086",
        "--lib-path",
        "/opt/libstrata_qwen38_cuda.so",
        "--prefill-chunk",
        "1024",
        "--vmm-kv",
        "--kv-mode",
        "keepkv20",
        "--max-context",
        "auto",
        "--max-slots",
        "16",
        "--max-queue-depth",
        "0",
    };
    const cont = try parseCliArgs(alloc, &argv, &opts);
    try std.testing.expect(cont);
    try std.testing.expectEqualStrings("/tmp/m", opts.model_dir);
    try std.testing.expectEqualStrings("0.0.0.0", opts.common.host);
    try std.testing.expectEqual(@as(u16, 8086), opts.common.port);
    try std.testing.expectEqualStrings("/opt/libstrata_qwen38_cuda.so", opts.common.lib_path);
    try std.testing.expectEqual(@as(usize, 1024), opts.common.prefill_chunk);
    try std.testing.expect(opts.common.prefill_chunk_set);
    try std.testing.expectEqual(@as(?bool, true), opts.common.vmm_kv);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.keepkv20, opts.wave5_cli.kv_mode);
    try std.testing.expect(opts.common.max_context_auto);
    try std.testing.expectEqual(@as(usize, 16), opts.common.max_slots);
    try std.testing.expect(opts.common.max_slots_set);
    try std.testing.expectEqual(@as(usize, 0), opts.common.max_queue_depth);
}

test "resolveDefaultVisionMode defaults to dynamic and honors env overrides" {
    try std.testing.expectEqual(eng_mod.VisionMode.dynamic, resolveDefaultVisionMode(null, null));
    try std.testing.expectEqual(eng_mod.VisionMode.dynamic, resolveDefaultVisionMode("", ""));
    try std.testing.expectEqual(eng_mod.VisionMode.resident, resolveDefaultVisionMode("resident", "1"));
    try std.testing.expectEqual(eng_mod.VisionMode.off, resolveDefaultVisionMode("off", "1"));
    try std.testing.expectEqual(eng_mod.VisionMode.dynamic, resolveDefaultVisionMode("dynamic", "0"));
    try std.testing.expectEqual(eng_mod.VisionMode.dynamic, resolveDefaultVisionMode(null, "1"));
    try std.testing.expectEqual(eng_mod.VisionMode.resident, resolveDefaultVisionMode(null, "0"));
    try std.testing.expectEqual(eng_mod.VisionMode.resident, resolveDefaultVisionMode(null, "false"));
    try std.testing.expectEqual(eng_mod.VisionMode.dynamic, resolveDefaultVisionMode("invalid_value", "1"));
}

test "parseVideoMaxTokens, resolveDefaultVideoMaxTokens, and descriptive ffmpeg missing message" {
    try std.testing.expectEqual(@as(usize, 12288), resolveDefaultVideoMaxTokens(null));
    try std.testing.expectEqual(@as(usize, 12288), resolveDefaultVideoMaxTokens(""));
    try std.testing.expectEqual(@as(usize, 24576), resolveDefaultVideoMaxTokens("24576"));
    try std.testing.expectEqual(@as(usize, 64), try parseVideoMaxTokens("64"));
    try std.testing.expectEqual(@as(usize, 262144), try parseVideoMaxTokens("262144"));
    try std.testing.expectError(error.InvalidVideoMaxTokens, parseVideoMaxTokens("63"));
    try std.testing.expectError(error.InvalidVideoMaxTokens, parseVideoMaxTokens("262145"));
    try std.testing.expectError(error.InvalidVideoMaxTokens, parseVideoMaxTokens("not_a_number"));
    try std.testing.expectEqualStrings(
        "MP4/WebM video decoding requires ffmpeg on PATH; animated GIF (data:image/gif) and explicit frame arrays (type:'video') work natively without ffmpeg.",
        server_ctx.visionErrorMessage(error.FfmpegNotInstalled),
    );
}

test "Wave 12 (#3): resolveAdaptiveBatchDraftK" {
    try std.testing.expect(!resolveAdaptiveBatchDraftK(.lossless, null, null));
    try std.testing.expect(resolveAdaptiveBatchDraftK(.lossless, true, null));
    try std.testing.expect(resolveAdaptiveBatchDraftK(.lossless, null, "1"));
    try std.testing.expect(resolveAdaptiveBatchDraftK(.lossless, null, "true"));
    try std.testing.expect(!resolveAdaptiveBatchDraftK(.lossless, false, "1"));
    try std.testing.expect(resolveAdaptiveBatchDraftK(.warp, null, null));
    try std.testing.expect(resolveAdaptiveBatchDraftK(.superluminal, null, null));
    try std.testing.expect(resolveAdaptiveBatchDraftK(.singularity, null, null));
    try std.testing.expect(!resolveAdaptiveBatchDraftK(.superluminal, false, null));
    try std.testing.expect(!resolveAdaptiveBatchDraftK(.warp, null, "0"));
}

test "Wave 14: phase-aware sampling flag resolution" {
    try std.testing.expectEqual(@as(?f64, null), resolveDefaultThinkingTemperature(null, false));
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), resolveDefaultThinkingTemperature(null, true).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), resolveDefaultThinkingTemperature(0.75, false).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), resolveDefaultThinkingTemperature(0.8, true).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), resolveDefaultThinkingTemperature(0.0, true).?, 1e-9);
}

test "detectGlimmerModelType identifies muse_glimmer and muse_glimmer_text cleanly" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_path = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(base_path);

    try std.testing.expect(!detectGlimmerModelType(alloc, base_path));
    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"}" });
    try std.testing.expect(!detectGlimmerModelType(alloc, base_path));
    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = "{\"model_type\":\"muse_glimmer\",\"text_config\":{\"model_type\":\"muse_glimmer_text\"}}" });
    try std.testing.expect(detectGlimmerModelType(alloc, base_path));
    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = "{\"model_type\":\"muse_glimmer_text\"}" });
    try std.testing.expect(detectGlimmerModelType(alloc, base_path));
}

test "Wave 5 CLI policy: strict fail-closed :8085 lossless guard & 4M context acceptance" {
    try validateWave5CliPolicy(.lossless, .{
        .kv_mode = .full_vmm,
        .cascade_df2 = true,
        .qsa_threshold = glimmer_wave5.DEFAULT_QSA_THRESHOLD,
        .qsa_threshold_explicit = false,
    }, 4_194_304);

    inline for ([_]glimmer_wave5.Wave5KvMode{ .qsa, .orbital_qsa, .narmer_nope, .kivi2, .keepkv20, .narmer_orbital, .orbital_kivi2 }) |lossy_mode| {
        try std.testing.expectError(
            error.LossyKvModeInLosslessTier,
            validateWave5CliPolicy(.lossless, .{ .kv_mode = lossy_mode }, 65536),
        );
    }

    try std.testing.expectError(
        error.QsaThresholdInLosslessTier,
        validateWave5CliPolicy(.lossless, .{ .kv_mode = .full_vmm, .qsa_threshold = 65536, .qsa_threshold_explicit = true }, 65536),
    );

    inline for ([_]glimmer_wave5.Wave5KvMode{ .full_vmm, .qsa, .orbital_qsa, .narmer_nope, .kivi2, .keepkv20, .narmer_orbital, .orbital_kivi2 }) |mode| {
        try validateWave5CliPolicy(.superluminal, .{
            .kv_mode = mode,
            .cascade_df2 = true,
            .qsa_threshold = 65536,
            .qsa_threshold_explicit = true,
        }, 4_194_304);
    }

    try validateWave5CliPolicy(.superluminal, .{ .kv_mode = .narmer_orbital }, 100_000_000);
    try std.testing.expectError(error.InvalidMaxContext, validateWave5CliPolicy(.superluminal, .{ .kv_mode = .orbital_qsa }, 100_000_000));
    try std.testing.expectError(error.InvalidMaxContext, validateWave5CliPolicy(.superluminal, .{ .kv_mode = .narmer_orbital }, 100_000_001));
    try std.testing.expectError(error.InvalidMaxContext, validateWave5CliPolicy(.superluminal, .{}, 0));
    try std.testing.expectError(error.InvalidMaxContext, validateWave5CliPolicy(.superluminal, .{}, 4_194_305));
    try std.testing.expectError(error.InvalidQsaThreshold, validateWave5CliPolicy(.superluminal, .{ .qsa_threshold = 0 }, 65536));
    try std.testing.expectError(error.LossyTierOnLosslessPort, validateWave5CliPolicy(.warp, .{ .port = 8085 }, 65536));
    try std.testing.expectError(error.LossyTierOnLosslessPort, validateWave5CliPolicy(.superluminal, .{ .port = 8085 }, 65536));
    try std.testing.expectError(error.LossyTierOnLosslessPort, validateWave5CliPolicy(.singularity, .{ .port = 8085 }, 65536));
    try std.testing.expectError(error.HyperdriveEpsInLosslessTier, validateWave5CliPolicy(.lossless, .{ .hyperdrive_lenient_eps = 0.05 }, 65536));
    try std.testing.expectError(error.HyperdriveEpsInLosslessTier, validateWave5CliPolicy(.lossless, .{ .hyperdrive_lenient_eps = 0.0 }, 65536));
    try validateWave5CliPolicy(.superluminal, .{ .port = 8086, .hyperdrive_lenient_eps = 0.05 }, 65536);
}

test "Wave 9 Track 6: resolveCliLaunchConfig zero-config auto-discovery, explicit CLI precedence & --hf-repo resolution" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.makePath("Muse-Glimmer-1.5-30B-NVFP4");
    try tmp.dir.makePath("Muse-Glimmer-1.5-30B-NVFP4-assistant");
    try tmp.dir.makePath("repo_root/glimmer");
    try tmp.dir.makePath("repo_root/splines");

    try tmp.dir.writeFile(.{
        .sub_path = "Muse-Glimmer-1.5-30B-NVFP4/config.json",
        .data = "{\"model_type\":\"muse_glimmer\",\"architectures\":[\"MuseGlimmerForConditionalGeneration\"],\"quantization_config\":{\"quant_method\":\"nvfp4\"},\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"hidden_size\":6656,\"num_hidden_layers\":52,\"vocab_size\":202048,\"max_position_embeddings\":1048576}}",
    });
    try tmp.dir.writeFile(.{
        .sub_path = "Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json",
        .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{},\"merges\":[]}}",
    });
    try tmp.dir.writeFile(.{
        .sub_path = "Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json",
        .data = "{\"model_type\":\"muse_glimmer_dflash\",\"num_hidden_layers\":5,\"block_size\":16}",
    });
    const lib_name = model_registry.ArchKind.muse_glimmer.defaultLibFileName().?;
    const rel_lib = try std.fs.path.join(alloc, &.{ "repo_root", "glimmer", lib_name });
    defer alloc.free(rel_lib);
    try tmp.dir.writeFile(.{ .sub_path = rel_lib, .data = "ELF" });
    try tmp.dir.writeFile(.{ .sub_path = "repo_root/splines/frozen_splines-hybrid27.npz", .data = "PK" });

    const root_abs = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(root_abs);
    const model_abs = try std.fs.path.join(alloc, &.{ root_abs, "Muse-Glimmer-1.5-30B-NVFP4" });
    defer alloc.free(model_abs);
    const repo_abs = try std.fs.path.join(alloc, &.{ root_abs, "repo_root" });
    defer alloc.free(repo_abs);
    const search_roots = [_][]const u8{repo_abs};

    {
        var res = try resolveCliLaunchConfig(alloc, .{
            .model_dir = model_abs,
            .discovery_opts = .{ .search_roots = &search_roots, .only_search_roots = true },
        });
        defer res.deinit();

        try std.testing.expectEqualStrings("glimmer", res.arch_arg);
        try std.testing.expectEqual(model_registry.ArchKind.muse_glimmer, res.detected_arch);
        try std.testing.expect(std.mem.endsWith(u8, res.tokenizer_json, "/tokenizer.json"));
        try std.testing.expect(std.mem.endsWith(u8, res.dflash_dir, "Muse-Glimmer-1.5-30B-NVFP4-assistant"));
        try std.testing.expect(std.mem.endsWith(u8, res.lib_path, lib_name));
        try std.testing.expect(std.mem.endsWith(u8, res.splines_dir, "/splines"));
        try std.testing.expect(!res.served_model_name_from_registry);
        try std.testing.expectEqualStrings("Muse-Glimmer-1.5-30B-NVFP4", res.registry_served_alias);

        var jbuf = std.ArrayList(u8).init(alloc);
        defer jbuf.deinit();
        try writeDryRunResolveJson(jbuf.writer(), &res, glimmer_srv.DEFAULT_MODEL_NAME, glimmer_wave8.WAVE9_DEFAULT_LOSSLESS_FLAGS, 64, 512);
        var jp = try std.json.parseFromSlice(std.json.Value, alloc, jbuf.items, .{});
        defer jp.deinit();
        try std.testing.expectEqualStrings("glimmer", jp.value.object.get("arch").?.string);
        try std.testing.expectEqualStrings(glimmer_srv.DEFAULT_MODEL_NAME, jp.value.object.get("served_model_name").?.string);
        try std.testing.expectEqualStrings("Muse-Glimmer-1.5-30B-NVFP4", jp.value.object.get("registry_served_alias").?.string);
        try std.testing.expect(!jp.value.object.get("is_lossy").?.bool);
        try std.testing.expectEqual(@as(i64, 64), jp.value.object.get("max_slots").?.integer);
    }

    {
        var res = try resolveCliLaunchConfig(alloc, .{
            .model_dir = model_abs,
            .cpu_mode = true,
            .discovery_opts = .{ .search_roots = &search_roots, .only_search_roots = true },
        });
        defer res.deinit();
        try std.testing.expectEqualStrings("", res.lib_path);
    }

    {
        var res = try resolveCliLaunchConfig(alloc, .{
            .model_dir = model_abs,
            .arch_arg = "qwen4",
            .discovery_opts = .{ .search_roots = &search_roots, .only_search_roots = true },
        });
        defer res.deinit();
        try std.testing.expectEqualStrings("qwen4", res.arch_arg);
        try std.testing.expectEqualStrings("", res.lib_path);
        try std.testing.expectEqualStrings("", res.dflash_dir);
    }

    {
        var res = try resolveCliLaunchConfig(alloc, .{
            .model_dir = model_abs,
            .arch_arg = "qwen4",
            .tokenizer_json = "/explicit/tok.json",
            .dflash2_dir = "/explicit/df2",
            .lib_path_arg = "/explicit/lib.so",
            .splines_dir_arg = "/explicit/splines",
            .served_model_name = "custom-systemd-alias",
            .served_model_name_explicit = true,
            .discovery_opts = .{ .search_roots = &search_roots, .only_search_roots = true },
        });
        defer res.deinit();

        try std.testing.expectEqualStrings("qwen4", res.arch_arg);
        try std.testing.expectEqualStrings("/explicit/tok.json", res.tokenizer_json);
        try std.testing.expectEqualStrings("/explicit/df2", res.dflash_dir);
        try std.testing.expectEqualStrings("/explicit/lib.so", res.lib_path);
        try std.testing.expectEqualStrings("/explicit/splines", res.splines_dir);
        try std.testing.expectEqualStrings("custom-systemd-alias", res.served_model_name);
    }

    {
        var res = try resolveCliLaunchConfig(alloc, .{
            .hf_repo = "meta-llama/Muse-Glimmer-1.5-30B-NVFP4",
            .allow_download = false,
            .resolve_opts = .{ .cache_root_override = root_abs, .cli_bin_override = "hf" },
        });
        defer res.deinit();
        try std.testing.expect(res.hf_res != null);
        try std.testing.expectEqual(model_registry.ModelSourceKind.hf_repo, res.hf_res.?.source);
        try std.testing.expect(res.hf_res.?.needs_download);
        try std.testing.expect(std.mem.endsWith(u8, res.model_dir, "meta-llama/Muse-Glimmer-1.5-30B-NVFP4"));
    }
    {
        var res = try resolveCliLaunchConfig(alloc, .{
            .model_dir = "hf://meta-llama/Muse-Glimmer-1.5-30B-NVFP4",
            .allow_download = false,
            .resolve_opts = .{ .cache_root_override = root_abs, .cli_bin_override = "hf" },
        });
        defer res.deinit();
        try std.testing.expectEqual(model_registry.ModelSourceKind.hf_repo, res.hf_res.?.source);
    }
    try std.testing.expectError(error.ModelPathNotFound, resolveCliLaunchConfig(alloc, .{
        .model_dir = "nonexistent/typo_repo",
        .allow_download = false,
    }));
    try std.testing.expectError(error.InvalidHfRepoId, resolveCliLaunchConfig(alloc, .{
        .hf_repo = model_abs,
        .allow_download = false,
    }));
    try std.testing.expectError(error.ConflictingModelSpec, resolveCliLaunchConfig(alloc, .{
        .model_dir = model_abs,
        .hf_repo = "meta-llama/Muse-Glimmer-1.5-30B-NVFP4",
    }));
    try std.testing.expectError(error.MissingModelSpec, resolveCliLaunchConfig(alloc, .{}));

    try std.testing.expectError(error.LossyQuantOnLosslessServer, validateLossyModelQuantPolicy(.lossless, false, true));
    try std.testing.expectError(error.LossyQuantOnLosslessServer, validateLossyModelQuantPolicy(.warp, false, true));
    try std.testing.expectError(error.LossyQuantOnLosslessServer, validateLossyModelQuantPolicy(.superluminal, true, true));
    try validateLossyModelQuantPolicy(.superluminal, false, true);
    try validateLossyModelQuantPolicy(.lossless, false, false);

    // Qwen fail-closed :8085 lossless CLI firewall for 3-bit MoE switch flags
    try std.testing.expectError(error.LossyMoeSwitchInLosslessTier, validateQwenLosslessCliPolicy(.lossless, 8085, true, "", ""));
    try std.testing.expectError(error.LossyMoeSwitchInLosslessTier, validateQwenLosslessCliPolicy(.lossless, 8086, true, "", ""));
    try std.testing.expectError(error.LossyMoeSwitchInLosslessTier, validateQwenLosslessCliPolicy(.lossless, 8085, false, "qwen-q3", ""));
    try std.testing.expectError(error.LossyMoeSwitchInLosslessTier, validateQwenLosslessCliPolicy(.lossless, 8085, false, "", "qwen-q3p"));
    try std.testing.expectError(error.LossyMoeSwitchInLosslessTier, validateQwenLosslessCliPolicy(.superluminal, 8085, true, "", ""));
    try validateQwenLosslessCliPolicy(.lossless, 8085, false, "", "");
    try validateQwenLosslessCliPolicy(.superluminal, 8086, true, "qwen-q3", "qwen-q3p");
}

test "PR14: --no-dflash overrides sibling discovery and explicit dir; autoSizeForVramMiB honors :8085 lossless gate" {
    const alloc = std.testing.allocator;
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root_abs = try tmp.dir.realpathAlloc(alloc, ".");
        defer alloc.free(root_abs);

        try tmp.dir.makePath("Muse-Glimmer-1.5-30B-NVFP4");
        try tmp.dir.makePath("Muse-Glimmer-1.5-30B-NVFP4-assistant");
        try tmp.dir.writeFile(.{ .sub_path = "Muse-Glimmer-1.5-30B-NVFP4/config.json", .data = "{\"model_type\":\"muse_glimmer\"}" });
        try tmp.dir.writeFile(.{ .sub_path = "Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json", .data = "{}" });
        try tmp.dir.writeFile(.{ .sub_path = "Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json", .data = "{\"architectures\":[\"DFlash\"]}" });

        const model_abs = try std.fs.path.join(alloc, &.{ root_abs, "Muse-Glimmer-1.5-30B-NVFP4" });
        defer alloc.free(model_abs);
        const search_roots = [_][]const u8{root_abs};

        var r_sib = try resolveCliLaunchConfig(alloc, .{
            .model_dir = model_abs,
            .no_dflash = true,
            .discovery_opts = .{ .search_roots = &search_roots, .only_search_roots = true },
        });
        defer r_sib.deinit();
        try std.testing.expectEqualStrings("", r_sib.dflash_dir);

        var r_exp = try resolveCliLaunchConfig(alloc, .{
            .model_dir = model_abs,
            .dflash_dir_arg = "/explicit/df2",
            .no_dflash = true,
            .discovery_opts = .{ .search_roots = &search_roots, .only_search_roots = true },
        });
        defer r_exp.deinit();
        try std.testing.expectEqualStrings("", r_exp.dflash_dir);
    }

    try std.testing.expectEqual(ParsedMaxContext.auto, try parseMaxContextArg("auto"));
    try std.testing.expectEqual(ParsedMaxContext.auto, try parseMaxContextArg("AUTO"));
    try std.testing.expectEqual(@as(i32, 65_536), (try parseMaxContextArg("65536")).fixed);
    try std.testing.expectError(error.InvalidMaxContext, parseMaxContextArg("0"));
    try std.testing.expectError(error.InvalidMaxContext, parseMaxContextArg("bad"));

    try std.testing.expectEqual(ParsedKvMode.auto, try parseKvModeArg("auto"));
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.kivi2, (try parseKvModeArg("kivi2")).fixed);
    try std.testing.expectError(error.InvalidKvMode, parseKvModeArg("bogus"));

    const s0_8085 = autoSizeForVramMiB(0, 8085);
    try std.testing.expectEqual(@as(i32, 16_384), s0_8085.max_context);
    try std.testing.expect(!s0_8085.kv_mode.isLossy());
    try std.testing.expectEqual(@as(?usize, null), s0_8085.max_slots);

    const s23_8085 = autoSizeForVramMiB(23_028, 8085);
    try std.testing.expectEqual(@as(i32, 32_768), s23_8085.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s23_8085.kv_mode);
    try std.testing.expectEqual(@as(?usize, 16), s23_8085.max_slots);

    const s24_8085 = autoSizeForVramMiB(24_576, 8085);
    const s24_8086 = autoSizeForVramMiB(24_576, 8086);
    try std.testing.expectEqual(@as(i32, 32_768), s24_8085.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s24_8085.kv_mode);
    try std.testing.expect(!s24_8085.kv_mode.isLossy());
    try std.testing.expectEqual(@as(?usize, 16), s24_8085.max_slots);
    try std.testing.expectEqual(@as(i32, 65_536), s24_8086.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.keepkv20, s24_8086.kv_mode);
    try std.testing.expectEqual(@as(?usize, 16), s24_8086.max_slots);

    try std.testing.expectEqual(@as(usize, 16), resolveEffectiveMaxSlots(false, 8, glimmer_srv.MAX_SLOTS, s23_8085.max_slots));
    try std.testing.expectEqual(@as(usize, 32), resolveEffectiveMaxSlots(true, 32, glimmer_srv.MAX_SLOTS, s23_8085.max_slots));
    try std.testing.expectEqual(@as(usize, 64), resolveEffectiveMaxSlots(true, 64, glimmer_srv.MAX_SLOTS, s24_8085.max_slots));

    const s32_8085 = autoSizeForVramMiB(32_768, 8085);
    const s32_8086 = autoSizeForVramMiB(32_768, 8086);
    try std.testing.expectEqual(@as(i32, 131_072), s32_8085.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s32_8085.kv_mode);
    try std.testing.expectEqual(@as(?usize, null), s32_8085.max_slots);
    try std.testing.expectEqual(@as(i32, 131_072), s32_8086.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.keepkv20, s32_8086.kv_mode);
    try std.testing.expectEqual(@as(?usize, null), s32_8086.max_slots);
    try std.testing.expectEqual(glimmer_srv.MAX_SLOTS, resolveEffectiveMaxSlots(false, 8, glimmer_srv.MAX_SLOTS, s32_8085.max_slots));

    const s128_8085 = autoSizeForVramMiB(128_000, 8085);
    const s128_8086 = autoSizeForVramMiB(128_000, 8086);
    try std.testing.expectEqual(@as(i32, 262_144), s128_8085.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s128_8085.kv_mode);
    try std.testing.expectEqual(@as(?usize, null), s128_8085.max_slots);
    try std.testing.expectEqual(@as(i32, 524_288), s128_8086.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s128_8086.kv_mode);
    try std.testing.expectEqual(@as(?usize, null), s128_8086.max_slots);

    const s288_8085 = autoSizeForVramMiB(288_000, 8085);
    const s288_8086 = autoSizeForVramMiB(288_000, 8086);
    try std.testing.expectEqual(GLIMMER_MAX_POS_EMBED, s288_8085.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s288_8085.kv_mode);
    try std.testing.expectEqual(@as(?usize, null), s288_8085.max_slots);
    try std.testing.expectEqual(GLIMMER_MAX_POS_EMBED, s288_8086.max_context);
    try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.full_vmm, s288_8086.kv_mode);
    try std.testing.expectEqual(@as(?usize, null), s288_8086.max_slots);

    try std.testing.expect(resolveEffectiveVmmKv(null, .full_vmm));
    try std.testing.expect(!resolveEffectiveVmmKv(false, .full_vmm));
    try std.testing.expect(resolveEffectiveVmmKv(true, .keepkv20));
    try std.testing.expect(!resolveEffectiveVmmKv(null, .keepkv20));
}

test "README launch CLI invocations parse cleanly and satisfy :8085/:8086 policy" {
    const alloc = std.testing.allocator;

    // 1. :8085 Lossless auto-sized example from README.md
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{
            "strata-openai-server",
            "--arch",
            "glimmer",
            "--model-dir",
            "/models/Muse-Glimmer-1.5-30B-NVFP4",
            "--lib-path",
            "./engines/glimmer/libstrata_glimmer_cuda.so",
            "--splines-dir",
            "./splines",
            "--hyperdrive",
            "lossless",
            "--max-context",
            "auto",
            "--kv-mode",
            "auto",
            "--host",
            "0.0.0.0",
            "--port",
            "8085",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqualStrings("glimmer", opts.arch_arg);
        try std.testing.expectEqual(hyperdrive.Tier.lossless, opts.hyperdrive_tier);
        try std.testing.expect(opts.common.max_context_auto);
        try std.testing.expect(opts.common.kv_mode_auto);
        try std.testing.expect(!opts.common.prefill_chunk_set);
        try std.testing.expectEqual(@as(u16, 8085), opts.common.port);
        try validateWave5CliPolicy(opts.hyperdrive_tier, .{
            .port = opts.common.port,
            .kv_mode = .full_vmm,
        }, 131_072);
    }

    // 2. :8086 Superluminal keepkv20 524K example from README.md
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{
            "strata-openai-server",
            "--arch",
            "glimmer",
            "--model-dir",
            "/models/Muse-Glimmer-1.5-30B-NVFP4",
            "--lib-path",
            "./engines/glimmer/libstrata_glimmer_cuda.so",
            "--splines-dir",
            "./splines",
            "--hyperdrive",
            "superluminal",
            "--max-context",
            "524288",
            "--kv-mode",
            "keepkv20",
            "--host",
            "0.0.0.0",
            "--port",
            "8086",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(hyperdrive.Tier.superluminal, opts.hyperdrive_tier);
        try std.testing.expectEqual(@as(i32, 524_288), opts.common.max_context);
        try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.keepkv20, opts.wave5_cli.kv_mode);
        try validateWave5CliPolicy(opts.hyperdrive_tier, .{
            .port = opts.common.port,
            .kv_mode = opts.wave5_cli.kv_mode,
        }, opts.common.max_context);
    }

    // 3. :8086 Superluminal narmer-orbital 100M example from README.md
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{
            "strata-openai-server",
            "--arch",
            "glimmer",
            "--model-dir",
            "/models/Muse-Glimmer-1.5-30B-NVFP4",
            "--lib-path",
            "./engines/glimmer/libstrata_glimmer_cuda.so",
            "--splines-dir",
            "./splines",
            "--hyperdrive",
            "superluminal",
            "--max-context",
            "100000000",
            "--kv-mode",
            "narmer-orbital",
            "--host",
            "0.0.0.0",
            "--port",
            "8086",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 100_000_000), opts.common.max_context);
        try std.testing.expectEqual(glimmer_wave5.Wave5KvMode.narmer_orbital, opts.wave5_cli.kv_mode);
        try validateWave5CliPolicy(opts.hyperdrive_tier, .{
            .port = opts.common.port,
            .kv_mode = opts.wave5_cli.kv_mode,
        }, opts.common.max_context);
    }

    // 4. Launch Example #2 from README.md (:8085 Lossless Qwen 3.8 tiered expert cache)
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{
            "strata-openai-server",
            "--arch",
            "qwen",
            "--model-dir",
            "/models/Qwen3.8-Flash-Next-NVFP4",
            "--lib-path",
            "./engines/qwen/libstrata_qwen38_cuda.so",
            "--splines-dir",
            "./splines",
            "--exec-mode",
            "strata_tiered_cache",
            "--vram-budget-gib",
            "26",
            "--hyperdrive",
            "lossless",
            "--host",
            "0.0.0.0",
            "--port",
            "8085",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqualStrings("qwen", opts.arch_arg);
        try std.testing.expectEqualStrings("/models/Qwen3.8-Flash-Next-NVFP4", opts.model_dir);
        try std.testing.expectEqualStrings("./engines/qwen/libstrata_qwen38_cuda.so", opts.common.lib_path);
        try std.testing.expectEqualStrings("./splines", opts.splines_dir_arg);
        try std.testing.expectEqual(@as(i32, 1), opts.exec_mode);
        try std.testing.expect(opts.exec_mode_explicit);
        try std.testing.expect(opts.vram_budget_explicit);
        try std.testing.expectApproxEqAbs(@as(f64, 26.0), opts.vram_budget_gib, 1e-9);
        try std.testing.expectEqual(hyperdrive.Tier.lossless, opts.hyperdrive_tier);
        try std.testing.expectEqualStrings("0.0.0.0", opts.common.host);
        try std.testing.expectEqual(@as(u16, 8085), opts.common.port);
        try validateQwenLosslessCliPolicy(
            opts.hyperdrive_tier,
            opts.common.port,
            opts.allow_request_hotswap,
            opts.q3_alias,
            opts.q3_pruned_alias,
        );
        try validateWave5CliPolicy(opts.hyperdrive_tier, .{
            .port = opts.common.port,
            .kv_mode = opts.wave5_cli.kv_mode,
        }, opts.common.max_context);
    }

    // 5. Launch Example #3 from README.md (:8085 Lossless Qwen 4 with DFlash-2 draft model)
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{
            "strata-openai-server",
            "--arch",
            "qwen",
            "--model-dir",
            "/models/Qwen4-35B-A3B-NVFP4",
            "--dflash2-dir",
            "/models/Qwen4-35B-A3B-Dflash2",
            "--lib-path",
            "./engines/qwen/libstrata_qwen38_cuda.so",
            "--splines-dir",
            "./splines",
            "--max-slots",
            "1",
            "--max-context",
            "16384",
            "--hyperdrive",
            "lossless",
            "--host",
            "0.0.0.0",
            "--port",
            "8085",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqualStrings("qwen", opts.arch_arg);
        try std.testing.expectEqualStrings("/models/Qwen4-35B-A3B-NVFP4", opts.model_dir);
        try std.testing.expectEqualStrings("/models/Qwen4-35B-A3B-Dflash2", opts.dflash2_dir);
        try std.testing.expectEqualStrings("./engines/qwen/libstrata_qwen38_cuda.so", opts.common.lib_path);
        try std.testing.expectEqualStrings("./splines", opts.splines_dir_arg);
        try std.testing.expectEqual(@as(usize, 1), opts.common.max_slots);
        try std.testing.expectEqual(@as(i32, 16_384), opts.common.max_context);
        try std.testing.expectEqual(hyperdrive.Tier.lossless, opts.hyperdrive_tier);
        try std.testing.expectEqualStrings("0.0.0.0", opts.common.host);
        try std.testing.expectEqual(@as(u16, 8085), opts.common.port);
        try validateQwenLosslessCliPolicy(
            opts.hyperdrive_tier,
            opts.common.port,
            opts.allow_request_hotswap,
            opts.q3_alias,
            opts.q3_pruned_alias,
        );
        try validateWave5CliPolicy(opts.hyperdrive_tier, .{
            .port = opts.common.port,
            .kv_mode = opts.wave5_cli.kv_mode,
        }, opts.common.max_context);
    }
}

test "parseCliArgs validates --exec-mode and --vram-budget-gib" {
    const alloc = std.testing.allocator;

    // Default: auto (exec_mode=0, not explicitly forced)
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{"strata-openai-server"};
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 0), opts.exec_mode);
        try std.testing.expect(!opts.exec_mode_explicit);
        try std.testing.expect(!opts.vram_budget_explicit);
    }

    // Explicit --exec-mode auto
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--exec-mode", "auto" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 0), opts.exec_mode);
        try std.testing.expect(!opts.exec_mode_explicit);
    }

    // Explicit --exec-mode all_in_vram (and legacy alias full_vram_experts)
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--exec-mode", "all_in_vram" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 0), opts.exec_mode);
        try std.testing.expect(opts.exec_mode_explicit);
    }
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--exec-mode", "full_vram_experts" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 0), opts.exec_mode);
        try std.testing.expect(opts.exec_mode_explicit);
    }

    // Explicit --exec-mode strata_tiered_cache --vram-budget-gib 28 (Qwen 3.8 on 32 GiB RTX 5090)
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{
            "strata-openai-server",
            "--arch",
            "qwen",
            "--model-dir",
            "/models/Qwen3.8-Flash-Next-NVFP4",
            "--lib-path",
            "./engines/qwen/libstrata_qwen38_cuda.so",
            "--splines-dir",
            "./splines",
            "--exec-mode",
            "strata_tiered_cache",
            "--vram-budget-gib",
            "28",
            "--hyperdrive",
            "lossless",
            "--port",
            "8085",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 1), opts.exec_mode);
        try std.testing.expect(opts.exec_mode_explicit);
        try std.testing.expect(opts.vram_budget_explicit);
        try std.testing.expectApproxEqAbs(@as(f64, 28.0), opts.vram_budget_gib, 1e-9);
    }

    // Reject unknown --exec-mode and non-positive/non-finite --vram-budget-gib via pure validators
    try std.testing.expectError(error.InvalidArgument, parseExecModeArg("tiered"));
    try std.testing.expectError(error.InvalidArgument, parseExecModeArg("strata-tiered-cache"));
    try std.testing.expectError(error.InvalidArgument, parseExecModeArg(""));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("0"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("-4"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("nan"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("inf"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("abc"));
    try std.testing.expectApproxEqAbs(@as(f64, 28.5), try parseVramBudgetGibArg("28.5"), 1e-9);

    // Explicit finite bounds [0.25, 65536.0] GiB prevent i64 overflow and sub-byte truncation
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("1e10"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("1e300"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("1e-12"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("0.24"));
    try std.testing.expectError(error.InvalidArgument, parseVramBudgetGibArg("65537.0"));
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), try parseVramBudgetGibArg("0.25"), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 65536.0), try parseVramBudgetGibArg("65536.0"), 1e-9);

    for ([_][]const u8{ "0", "-4", "nan", "inf", "abc", "1e10", "1e300", "1e-12", "0.24", "65537.0" }) |bad_vb| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--vram-budget-gib", bad_vb };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    for ([_][]const u8{ "tiered", "strata-tiered-cache", "" }) |bad_em| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--exec-mode", bad_em };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--vram-budget-gib", "0.25" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expect(opts.vram_budget_explicit);
        try std.testing.expectApproxEqAbs(@as(f64, 0.25), opts.vram_budget_gib, 1e-9);
    }
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--vram-budget-gib", "65536.0" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expect(opts.vram_budget_explicit);
        try std.testing.expectApproxEqAbs(@as(f64, 65536.0), opts.vram_budget_gib, 1e-9);
    }
}

test "parseCliArgs parses and validates --vision-cache-mb and --selective-kv flags" {
    const alloc = std.testing.allocator;
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        // Default OFF for both new v1.4 features
        try std.testing.expectEqual(@as(i32, 0), opts.vision_cache_mb);
        try std.testing.expect(!opts.selective_kv_cli);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), opts.selective_kv_kl_budget, 1e-6);
        try std.testing.expectEqual(@as(i32, 64), opts.selective_kv_block_size);
        try std.testing.expectEqual(@as(i32, 32), opts.selective_kv_top_p);
        try std.testing.expectEqual(@as(i32, 1), opts.selective_kv_eta_summary);

        const argv = [_][]const u8{
            "strata-openai-server",
            "--vision-cache-mb",
            "256",
            "--selective-kv",
            "--selective-kv-kl-budget",
            "0.10",
            "--selective-kv-block-size",
            "16",
            "--selective-kv-top-p",
            "48",
            "--selective-kv-eta",
            "0",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(i32, 256), opts.vision_cache_mb);
        try std.testing.expect(opts.selective_kv_cli);
        try std.testing.expectApproxEqAbs(@as(f32, 0.10), opts.selective_kv_kl_budget, 1e-6);
        try std.testing.expectEqual(@as(i32, 16), opts.selective_kv_block_size);
        try std.testing.expectEqual(@as(i32, 48), opts.selective_kv_top_p);
        try std.testing.expectEqual(@as(i32, 0), opts.selective_kv_eta_summary);
    }
    for ([_][]const u8{ "-1", "16385", "abc" }) |bad_mb| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--vision-cache-mb", bad_mb };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    for ([_][]const u8{ "0", "-0.1", "2.5", "nan", "inf" }) |bad_kb| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--selective-kv-kl-budget", bad_kb };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    for ([_][]const u8{ "32", "128", "0" }) |bad_bs| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--selective-kv-block-size", bad_bs };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
}

test "parseCliArgs parses and validates --sleep-on-idle and --sleep-level" {
    const alloc = std.testing.allocator;
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        try std.testing.expectEqual(@as(u64, 0), opts.sleep_on_idle_sec);
        try std.testing.expectEqual(@as(i32, 1), opts.sleep_level);

        const argv = [_][]const u8{
            "strata-openai-server",
            "--sleep-on-idle",
            "300",
            "--sleep-level",
            "2",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(@as(u64, 300), opts.sleep_on_idle_sec);
        try std.testing.expectEqual(@as(i32, 2), opts.sleep_level);
    }
    for ([_][]const u8{ "-1", "abc", "12.5" }) |bad_sec| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--sleep-on-idle", bad_sec };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    for ([_][]const u8{ "0", "3", "-1", "deep" }) |bad_lvl| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--sleep-level", bad_lvl };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
}

test "parseCliArgs parses and validates lossless KV codec & async grammar flags, env fallbacks, and :8085 lossless policy" {
    const alloc = std.testing.allocator;

    // 1. Defaults match contract
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        try std.testing.expectEqual(http_common.KvCodecMode.off, opts.lossless_kv_compression);
        try std.testing.expect(!opts.lossless_kv_compression_set);
        try std.testing.expectEqual(@as(?i32, null), opts.kv_codec_sms);
        try std.testing.expect(!opts.kv_codec_sms_set);
        try std.testing.expect(!opts.kv_codec_green_ctx);
        try std.testing.expect(!opts.kv_codec_green_ctx_set);
        try std.testing.expectEqual(http_common.AsyncGrammarMode.auto, opts.async_grammar);
        try std.testing.expect(!opts.async_grammar_set);
    }

    // 2. Env fallbacks populate defaults without marking *_set = true, and CLI overrides them cleanly
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        applyCodecAndGrammarEnv(&opts, "gpu", 16, true, "on");
        try std.testing.expectEqual(http_common.KvCodecMode.gpu, opts.lossless_kv_compression);
        try std.testing.expect(!opts.lossless_kv_compression_set);
        try std.testing.expectEqual(@as(?i32, 16), opts.kv_codec_sms);
        try std.testing.expect(!opts.kv_codec_sms_set);
        try std.testing.expect(opts.kv_codec_green_ctx);
        try std.testing.expect(!opts.kv_codec_green_ctx_set);
        try std.testing.expectEqual(http_common.AsyncGrammarMode.on, opts.async_grammar);
        try std.testing.expect(!opts.async_grammar_set);

        // Out-of-range env values are ignored
        var opts_bad_env = CliOptions.init(alloc);
        defer opts_bad_env.deinit();
        applyCodecAndGrammarEnv(&opts_bad_env, "bogus", 512, false, "invalid");
        try std.testing.expectEqual(http_common.KvCodecMode.off, opts_bad_env.lossless_kv_compression);
        try std.testing.expectEqual(@as(?i32, null), opts_bad_env.kv_codec_sms);
        try std.testing.expect(!opts_bad_env.kv_codec_green_ctx);
        try std.testing.expectEqual(http_common.AsyncGrammarMode.auto, opts_bad_env.async_grammar);

        // Explicit CLI overrides env values and flips *_set = true
        const argv = [_][]const u8{
            "strata-openai-server",
            "--lossless-kv-compression",
            "cpu",
            "--kv-codec-sms",
            "8",
            "--no-kv-codec-green-ctx",
            "--async-grammar",
            "off",
        };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(http_common.KvCodecMode.cpu, opts.lossless_kv_compression);
        try std.testing.expect(opts.lossless_kv_compression_set);
        try std.testing.expectEqual(@as(?i32, 8), opts.kv_codec_sms);
        try std.testing.expect(opts.kv_codec_sms_set);
        try std.testing.expect(!opts.kv_codec_green_ctx);
        try std.testing.expect(opts.kv_codec_green_ctx_set);
        try std.testing.expectEqual(http_common.AsyncGrammarMode.off, opts.async_grammar);
        try std.testing.expect(opts.async_grammar_set);
    }

    // 3. All valid combinations pass strictly lossless :8085 firewall
    inline for ([_][]const u8{ "off", "cpu", "gpu" }) |codec_mode| {
        inline for ([_][]const u8{ "off", "auto", "on" }) |grammar_mode| {
            var opts = CliOptions.init(alloc);
            defer opts.deinit();
            const argv = [_][]const u8{
                "strata-openai-server",
                "--hyperdrive",
                "lossless",
                "--port",
                "8085",
                "--lossless-kv-compression",
                codec_mode,
                "--kv-codec-sms",
                "16",
                "--kv-codec-green-ctx",
                "--async-grammar",
                grammar_mode,
            };
            try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
            try std.testing.expect(opts.lossless_kv_compression_set);
            try std.testing.expect(opts.kv_codec_sms_set);
            try std.testing.expectEqual(@as(?i32, 16), opts.kv_codec_sms);
            try std.testing.expect(opts.kv_codec_green_ctx);
            try std.testing.expect(opts.kv_codec_green_ctx_set);
            try std.testing.expect(opts.async_grammar_set);
            try validateWave5CliPolicy(opts.hyperdrive_tier, .{
                .port = opts.common.port,
                .kv_mode = opts.wave5_cli.kv_mode,
            }, opts.common.max_context);
            try validateQwenLosslessCliPolicy(
                opts.hyperdrive_tier,
                opts.common.port,
                opts.allow_request_hotswap,
                opts.q3_alias,
                opts.q3_pruned_alias,
            );
        }
    }

    // 4. Boundary values for --kv-codec-sms (1 and 256 allowed)
    for ([_][]const u8{ "1", "256" }) |good_sms| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--kv-codec-sms", good_sms };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expect(opts.kv_codec_sms_set);
    }

    // 5. Invalid values fail cleanly
    for ([_][]const u8{ "", "auto", "lz4", "3", "-1" }) |bad_codec| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--lossless-kv-compression", bad_codec };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    for ([_][]const u8{ "0", "-1", "257", "abc", "16.5" }) |bad_sms| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--kv-codec-sms", bad_sms };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
    for ([_][]const u8{ "", "cpu", "gpu", "2", "never" }) |bad_ag| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--async-grammar", bad_ag };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
}

test "parseCliArgs parses and validates --vision-budget (Hyper-ViT full|reflexive)" {
    const alloc = std.testing.allocator;
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        // Default MUST be `.full` (0-bit diff baseline)
        try std.testing.expectEqual(vision_mod.VisionBudget.full, opts.vision_budget);
        try std.testing.expect(!opts.vision_budget_set);

        const argv = [_][]const u8{ "strata-openai-server", "--vision-budget", "reflexive" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(vision_mod.VisionBudget.reflexive, opts.vision_budget);
        try std.testing.expect(opts.vision_budget_set);
    }
    {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--vision-budget", "full" };
        try std.testing.expect(try parseCliArgs(alloc, &argv, &opts));
        try std.testing.expectEqual(vision_mod.VisionBudget.full, opts.vision_budget);
        try std.testing.expect(opts.vision_budget_set);
    }
    for ([_][]const u8{ "", "auto", "fast", "lossy", "1" }) |bad_vb| {
        var opts = CliOptions.init(alloc);
        defer opts.deinit();
        const argv = [_][]const u8{ "strata-openai-server", "--vision-budget", bad_vb };
        try std.testing.expectError(error.InvalidArgument, parseCliArgs(alloc, &argv, &opts));
    }
}
