// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Native Zig NVFP4 cache loader: parses <model_dir>/.neutr_nvfp4_cache/manifest.json directly
// into cabi.Qwen38Config + []cabi.LayerSpec + shard paths (ZERO Python!).
const std = @import("std");
const cabi = @import("cabi.zig");

pub const LoadOptions = struct {
    is_neutr: bool = true,
    use_cuda: bool = true,
    exec_mode: i32 = 0, // 0 = all_in_vram (auto-fallback unless exec_mode_explicit), 1 = strata_tiered_cache
    exec_mode_explicit: bool = false,
    use_cuda_graph: bool = true,
    vram_budget_gib: f64 = 24.0,
    vram_budget_explicit: bool = false,
    cache_policy: i32 = 1, // 0 = classic_lru, 1 = w_tinylfu
    use_pinned_cold_arena: bool = true,
    max_context: i32 = 16384,
    enable_mtp: bool = true,
    use_q8x2: i32 = 0,
    suffix_lookup: bool = false,
    mtp_draft_vocab: i32 = 0,
    tree_spec: i32 = 0,
    cache_subdir: []const u8 = ".neutr_nvfp4_cache",
};

pub const LoadedManifest = struct {
    allocator: std.mem.Allocator,
    cfg: cabi.Qwen38Config,
    layers: []cabi.LayerSpec,
    shard_paths: [][:0]u8,
    lm_head_w2_98k: ?cabi.TensorSpec = null,

    pub fn deinit(self: *LoadedManifest) void {
        self.allocator.free(self.layers);
        for (self.shard_paths) |p| self.allocator.free(p);
        self.allocator.free(self.shard_paths);
    }
};

fn jInt(obj: std.json.ObjectMap, key: []const u8) !i64 {
    const v = obj.get(key) orelse return error.MissingJsonField;
    return switch (v) {
        .integer => |n| n,
        .float => |f| @intFromFloat(f),
        else => error.InvalidJsonType,
    };
}

fn jU64(obj: std.json.ObjectMap, key: []const u8) !u64 {
    const v = obj.get(key) orelse return error.MissingJsonField;
    return switch (v) {
        .integer => |n| @bitCast(n),
        .number_string => |s| try std.fmt.parseInt(u64, s, 10),
        else => error.InvalidJsonType,
    };
}

fn jFloat(obj: std.json.ObjectMap, key: []const u8) !f64 {
    const v = obj.get(key) orelse return error.MissingJsonField;
    return switch (v) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => error.InvalidJsonType,
    };
}

fn parseTensorSpec(val: ?std.json.Value) !cabi.TensorSpec {
    const v = val orelse return .{};
    if (v == .null) return .{};
    const obj = switch (v) {
        .object => |o| o,
        else => return error.InvalidTensorSpec,
    };
    return .{
        .shard_idx = @intCast(try jInt(obj, "shard_idx")),
        .qtype = @intCast(try jInt(obj, "qtype")),
        .rows = @intCast(try jInt(obj, "rows")),
        .cols = @intCast(try jInt(obj, "cols")),
        .n_experts = @intCast(try jInt(obj, "n_experts")),
        .row_bytes = @intCast(try jInt(obj, "row_bytes")),
        .file_offset = try jInt(obj, "file_offset"),
        .nbytes = try jInt(obj, "nbytes"),
    };
}

fn parseLayerSpec(obj: std.json.ObjectMap) !cabi.LayerSpec {
    var ls: cabi.LayerSpec = .{};
    ls.is_full = @intCast(try jInt(obj, "is_full"));
    ls.is_ple = @intCast(try jInt(obj, "is_ple"));
    ls.state_index = @intCast(try jInt(obj, "state_index"));

    ls.hc_attn_norm = try parseTensorSpec(obj.get("hc_attn_norm"));
    ls.hc_attn_down = try parseTensorSpec(obj.get("hc_attn_down"));
    ls.hc_attn_up = try parseTensorSpec(obj.get("hc_attn_up"));
    ls.hc_attn_inject = try parseTensorSpec(obj.get("hc_attn_inject"));

    ls.hc_ffn_norm = try parseTensorSpec(obj.get("hc_ffn_norm"));
    ls.hc_ffn_down = try parseTensorSpec(obj.get("hc_ffn_down"));
    ls.hc_ffn_up = try parseTensorSpec(obj.get("hc_ffn_up"));
    ls.hc_ffn_inject = try parseTensorSpec(obj.get("hc_ffn_inject"));

    ls.ple_key = try parseTensorSpec(obj.get("ple_key"));
    ls.ple_value = try parseTensorSpec(obj.get("ple_value"));
    ls.ple_norm_key = try parseTensorSpec(obj.get("ple_norm_key"));
    ls.ple_norm_query = try parseTensorSpec(obj.get("ple_norm_query"));
    ls.ple_norm_conv = try parseTensorSpec(obj.get("ple_norm_conv"));
    ls.ple_conv1d = try parseTensorSpec(obj.get("ple_conv1d"));

    ls.ssm_qkv = try parseTensorSpec(obj.get("ssm_qkv"));
    ls.ssm_gate = try parseTensorSpec(obj.get("ssm_gate"));
    ls.ssm_beta = try parseTensorSpec(obj.get("ssm_beta"));
    ls.ssm_alpha = try parseTensorSpec(obj.get("ssm_alpha"));
    ls.ssm_conv1d = try parseTensorSpec(obj.get("ssm_conv1d"));
    ls.ssm_dt = try parseTensorSpec(obj.get("ssm_dt"));
    ls.ssm_a = try parseTensorSpec(obj.get("ssm_a"));
    ls.ssm_norm = try parseTensorSpec(obj.get("ssm_norm"));
    ls.ssm_out = try parseTensorSpec(obj.get("ssm_out"));

    ls.attn_q = try parseTensorSpec(obj.get("attn_q"));
    ls.attn_k = try parseTensorSpec(obj.get("attn_k"));
    ls.attn_v = try parseTensorSpec(obj.get("attn_v"));
    ls.attn_o = try parseTensorSpec(obj.get("attn_o"));
    ls.attn_q_norm = try parseTensorSpec(obj.get("attn_q_norm"));
    ls.attn_k_norm = try parseTensorSpec(obj.get("attn_k_norm"));

    ls.ffn_gate_inp = try parseTensorSpec(obj.get("ffn_gate_inp"));
    ls.ffn_gate_exps = try parseTensorSpec(obj.get("ffn_gate_exps"));
    ls.ffn_up_exps = try parseTensorSpec(obj.get("ffn_up_exps"));
    ls.ffn_down_exps = try parseTensorSpec(obj.get("ffn_down_exps"));
    ls.ffn_gate_inp_shexp = try parseTensorSpec(obj.get("ffn_gate_inp_shexp"));
    ls.ffn_gate_shexp = try parseTensorSpec(obj.get("ffn_gate_shexp"));
    ls.ffn_up_shexp = try parseTensorSpec(obj.get("ffn_up_shexp"));
    ls.ffn_down_shexp = try parseTensorSpec(obj.get("ffn_down_shexp"));

    return ls;
}

/// Validates a manifest shard filename as a single safe leaf component (non-empty,
/// not `.` or `..`, and free of NUL, `/`, and `\`).
pub fn validateShardFilename(fname: []const u8) !void {
    if (fname.len == 0) return error.InvalidShardFilename;
    if (std.mem.eql(u8, fname, ".") or std.mem.eql(u8, fname, "..")) {
        return error.InvalidShardFilename;
    }
    for (fname) |c| {
        if (c == 0 or c == '/' or c == '\\') return error.InvalidShardFilename;
    }
}

fn verifyRegularShardInDir(cache_dir_fd: std.posix.fd_t, fname: []const u8) !void {
    try validateShardFilename(fname);
    var flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .NONBLOCK = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;

    const fd = std.posix.openat(cache_dir_fd, fname, flags, 0) catch |err| switch (err) {
        error.SymLinkLoop => return error.InvalidShardFile,
        else => return err,
    };
    defer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    if (!std.posix.S.ISREG(st.mode)) return error.InvalidShardFile;
}

pub const MIN_VRAM_BUDGET_GIB: f64 = 0.25;
pub const MAX_VRAM_BUDGET_GIB: f64 = 65536.0;

fn resolveVramBudgetBytes(opts: LoadOptions) i64 {
    // ABI-compatible sentinel when exec_mode == 0:
    //   -1 -> strict all_in_vram (disable auto-fallback)
    //    0 -> auto-fallback allowed with auto-sized VRAM budget (or Mode 1 auto-size)
    //   >0 -> explicit VRAM budget cap (or Mode 1 default 24 GiB)
    if (opts.exec_mode == 0 and opts.exec_mode_explicit) return -1;
    if (opts.exec_mode == 0 and !opts.vram_budget_explicit) return 0;
    const vb = opts.vram_budget_gib;
    if (!std.math.isFinite(vb) or vb < MIN_VRAM_BUDGET_GIB) return 0;
    const clamped_gib = @min(vb, MAX_VRAM_BUDGET_GIB);
    return @intFromFloat(clamped_gib * 1024.0 * 1024.0 * 1024.0);
}

pub fn loadNvfp4CacheManifest(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    opts: LoadOptions,
) !LoadedManifest {
    const cache_dir = try std.fs.path.join(allocator, &.{ model_dir, opts.cache_subdir });
    defer allocator.free(cache_dir);

    var dir_flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) dir_flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) dir_flags.CLOEXEC = true;
    const cache_dir_fd = std.posix.open(cache_dir, dir_flags, 0) catch |err| switch (err) {
        error.SymLinkLoop, error.NotDir => return error.InvalidCacheDir,
        else => return err,
    };
    defer std.posix.close(cache_dir_fd);

    const man_path = try std.fs.path.join(allocator, &.{ cache_dir, "manifest.json" });
    defer allocator.free(man_path);

    const file = try std.fs.cwd().openFile(man_path, .{});
    defer file.close();
    const raw = try file.readToEndAlloc(allocator, 32 * 1024 * 1024);
    defer allocator.free(raw);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidManifest,
    };

    var cfg: cabi.Qwen38Config = .{};
    cfg.n_layers = @intCast(try jInt(root, "n_layers"));
    cfg.n_linear = @intCast(try jInt(root, "n_linear"));
    cfg.n_full = @intCast(try jInt(root, "n_full"));
    cfg.hidden = @intCast(try jInt(root, "hidden"));
    cfg.vocab = @intCast(try jInt(root, "vocab"));
    cfg.hc_count = @intCast(try jInt(root, "hc_count"));
    cfg.hc_lowrank = @intCast(try jInt(root, "hc_lowrank"));
    cfg.n_heads = @intCast(try jInt(root, "n_heads"));
    cfg.n_kv_heads = @intCast(try jInt(root, "n_kv_heads"));
    cfg.head_dim = @intCast(try jInt(root, "head_dim"));
    cfg.rotary_dim = @intCast(try jInt(root, "rotary_dim"));
    cfg.max_context = opts.max_context;
    cfg.rope_theta = @floatCast(try jFloat(root, "rope_theta"));
    cfg.rms_eps = @floatCast(try jFloat(root, "rms_eps"));
    cfg.gdn_key_heads = @intCast(try jInt(root, "gdn_key_heads"));
    cfg.gdn_value_heads = @intCast(try jInt(root, "gdn_value_heads"));
    cfg.gdn_key_dim = @intCast(try jInt(root, "gdn_key_dim"));
    cfg.gdn_value_dim = @intCast(try jInt(root, "gdn_value_dim"));
    cfg.gdn_conv_kernel = @intCast(try jInt(root, "gdn_conv_kernel"));
    cfg.n_experts = @intCast(try jInt(root, "n_experts"));
    cfg.n_experts_used = @intCast(try jInt(root, "n_experts_used"));
    cfg.moe_inter = @intCast(try jInt(root, "moe_inter"));
    cfg.shexp_inter = @intCast(try jInt(root, "shexp_inter"));
    cfg.ple_layer_id = @intCast(try jInt(root, "ple_layer_id"));

    var shards = std.ArrayList([:0]u8).init(allocator);
    errdefer {
        for (shards.items) |p| allocator.free(p);
        shards.deinit();
    }
    var has_explicit_shards = false;
    if (root.get("shards")) |sv| {
        if (sv == .array and sv.array.items.len > 0) {
            has_explicit_shards = true;
            for (sv.array.items) |item| {
                const fname = switch (item) {
                    .string => |s| s,
                    else => return error.InvalidManifest,
                };
                try verifyRegularShardInDir(cache_dir_fd, fname);
                const spath = try std.fs.path.joinZ(allocator, &.{ cache_dir, fname });
                try shards.append(spath);
            }
        }
    }
    if (!has_explicit_shards) {
        try verifyRegularShardInDir(cache_dir_fd, "body.bin");
        const body_path = try std.fs.path.joinZ(allocator, &.{ cache_dir, "body.bin" });
        try shards.append(body_path);
    }

    if (cfg.ple_layer_id >= 0) {
        cfg.ple_ngram_size = @intCast(try jInt(root, "ple_ngram_size"));
        cfg.ple_heads_per_ngram = @intCast(try jInt(root, "ple_heads_per_ngram"));
        cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        cfg.ple_head_dim = @intCast(try jInt(root, "ple_head_dim"));
        cfg.ple_conv_kernel = @intCast(try jInt(root, "ple_conv_kernel"));
        cfg.ple_eos_token_id = @intCast(try jInt(root, "ple_eos_token_id"));
        const pm = switch (root.get("ple_meta") orelse return error.MissingPleMeta) {
            .object => |o| o,
            else => return error.InvalidPleMeta,
        };
        if (pm.get("multipliers")) |mv| {
            for (mv.array.items, 0..) |item, i| {
                if (i < cfg.ple_multipliers.len) {
                    cfg.ple_multipliers[i] = switch (item) {
                        .integer => |n| @bitCast(n),
                        .number_string => |s| try std.fmt.parseInt(u64, s, 10),
                        else => return error.InvalidPleMeta,
                    };
                }
            }
        }
        if (pm.get("head_offsets")) |ov| {
            for (ov.array.items, 0..) |item, i| {
                if (i < cfg.ple_head_offsets.len) {
                    cfg.ple_head_offsets[i] = @intCast(item.integer);
                }
            }
        }
        if (pm.get("head_vocab_sizes")) |sv| {
            for (sv.array.items, 0..) |item, i| {
                if (i < cfg.ple_head_vocab_sizes.len) {
                    cfg.ple_head_vocab_sizes[i] = @intCast(item.integer);
                }
            }
        }
        cfg.ple_table = try parseTensorSpec(root.get("ple_table"));
        if (!has_explicit_shards) {
            try verifyRegularShardInDir(cache_dir_fd, "ple.bin");
            const ple_path = try std.fs.path.joinZ(allocator, &.{ cache_dir, "ple.bin" });
            try shards.append(ple_path);
        }
    }

    cfg.is_neutr = if (opts.is_neutr) 1 else 0;
    cfg.use_cuda = if (opts.use_cuda) 1 else 0;
    cfg.exec_mode = opts.exec_mode;
    cfg.use_cuda_graph = if (opts.use_cuda_graph) 1 else 0;
    cfg.vram_budget_bytes = resolveVramBudgetBytes(opts);
    cfg.cache_policy = opts.cache_policy;
    cfg.use_pinned_cold_arena = if (opts.use_pinned_cold_arena) 1 else 0;
    cfg.mtp_quant_q4 = 0;
    cfg.use_q8x2 = opts.use_q8x2;
    cfg.suffix_lookup = if (opts.suffix_lookup) 1 else 0;
    cfg.mtp_draft_vocab = opts.mtp_draft_vocab;
    cfg.tree_spec = opts.tree_spec;

    const gs = switch (root.get("globals") orelse return error.MissingGlobals) {
        .object => |o| o,
        else => return error.InvalidGlobals,
    };
    cfg.tok_embd = try parseTensorSpec(gs.get("tok_embd"));
    cfg.lm_head = try parseTensorSpec(gs.get("lm_head"));
    cfg.hc_head_norm = try parseTensorSpec(gs.get("hc_head_norm"));
    cfg.hc_head_down = try parseTensorSpec(gs.get("hc_head_down"));
    cfg.hc_head_up = try parseTensorSpec(gs.get("hc_head_up"));
    var lm_head_w2_98k: ?cabi.TensorSpec = null;
    if (gs.get("lm_head_w2_98k")) |w2v| {
        if (w2v != .null) {
            const spec = try parseTensorSpec(w2v);
            if (spec.shard_idx >= 0 and spec.rows > 0 and spec.nbytes > 0) {
                lm_head_w2_98k = spec;
            }
        }
    }

    const layers_arr = switch (root.get("layers") orelse return error.MissingLayers) {
        .array => |a| a,
        else => return error.InvalidLayers,
    };
    const layers = try allocator.alloc(cabi.LayerSpec, layers_arr.items.len);
    errdefer allocator.free(layers);
    for (layers_arr.items, 0..) |item, i| {
        const lobj = switch (item) {
            .object => |o| o,
            else => return error.InvalidLayer,
        };
        layers[i] = try parseLayerSpec(lobj);
    }

    if (opts.enable_mtp) {
        if (root.get("mtp")) |mv| {
            if (mv == .object) {
                const mo = mv.object;
                cfg.has_mtp = 1;
                cfg.mtp_enorm = try parseTensorSpec(mo.get("mtp_enorm"));
                cfg.mtp_hnorm = try parseTensorSpec(mo.get("mtp_hnorm"));
                cfg.mtp_eh_proj = try parseTensorSpec(mo.get("mtp_eh_proj"));
                cfg.mtp_hc_head_norm = try parseTensorSpec(mo.get("mtp_hc_head_norm"));
                cfg.mtp_hc_head_down = try parseTensorSpec(mo.get("mtp_hc_head_down"));
                cfg.mtp_hc_head_up = try parseTensorSpec(mo.get("mtp_hc_head_up"));
                const ml = switch (mo.get("mtp_layer") orelse return error.MissingMtpLayer) {
                    .object => |o| o,
                    else => return error.InvalidMtpLayer,
                };
                cfg.mtp_layer = try parseLayerSpec(ml);
            }
        }
    }

    return .{
        .allocator = allocator,
        .cfg = cfg,
        .layers = layers,
        .shard_paths = try shards.toOwnedSlice(),
        .lm_head_w2_98k = lm_head_w2_98k,
    };
}

fn writeTestManifestJson(dir: std.fs.Dir, shards_json: []const u8) !void {
    const body = try std.fmt.allocPrint(
        std.testing.allocator,
        "{{\"n_layers\":0,\"n_linear\":0,\"n_full\":0,\"hidden\":16,\"vocab\":32,\"hc_count\":1,\"hc_lowrank\":4," ++
            "\"n_heads\":1,\"n_kv_heads\":1,\"head_dim\":16,\"rotary_dim\":16,\"rope_theta\":10000.0,\"rms_eps\":1e-6," ++
            "\"gdn_key_heads\":1,\"gdn_value_heads\":1,\"gdn_key_dim\":16,\"gdn_value_dim\":16,\"gdn_conv_kernel\":4," ++
            "\"n_experts\":1,\"n_experts_used\":1,\"moe_inter\":16,\"shexp_inter\":16,\"ple_layer_id\":-1," ++
            "\"shards\":{s},\"globals\":{{}},\"layers\":[]}}",
        .{shards_json},
    );
    defer std.testing.allocator.free(body);
    try dir.writeFile(.{ .sub_path = ".neutr_nvfp4_cache/manifest.json", .data = body });
}

test "nvfp4_loader rejects path traversal, control chars, and symlink shards" {
    const alloc = std.testing.allocator;

    // Direct filename validation rejects traversal, separators, dots, empty, NUL
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename(""));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename("."));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename(".."));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename("../secret"));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename("/etc/passwd"));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename("sub/shard.bin"));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename("sub\\shard.bin"));
    try std.testing.expectError(error.InvalidShardFilename, validateShardFilename("bad\x00.bin"));
    try validateShardFilename("body_00.bin");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.makePath(".neutr_nvfp4_cache");
    try tmp.dir.writeFile(.{ .sub_path = "secret", .data = "top-secret" });
    try tmp.dir.writeFile(.{ .sub_path = ".neutr_nvfp4_cache/shard0.bin", .data = "ok-shard" });
    try tmp.dir.symLink("../secret", ".neutr_nvfp4_cache/sym_shard.bin", .{});

    const model_dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(model_dir);

    // Path traversal (`../secret`, `/etc/passwd`) rejected
    try writeTestManifestJson(tmp.dir, "[\"../secret\"]");
    try std.testing.expectError(error.InvalidShardFilename, loadNvfp4CacheManifest(alloc, model_dir, .{}));

    try writeTestManifestJson(tmp.dir, "[\"/etc/passwd\"]");
    try std.testing.expectError(error.InvalidShardFilename, loadNvfp4CacheManifest(alloc, model_dir, .{}));

    // Symlink shard inside cache dir rejected via O_NOFOLLOW
    try writeTestManifestJson(tmp.dir, "[\"sym_shard.bin\"]");
    try std.testing.expectError(error.InvalidShardFile, loadNvfp4CacheManifest(alloc, model_dir, .{}));

    // Legitimate regular shard inside cache dir loads cleanly
    try writeTestManifestJson(tmp.dir, "[\"shard0.bin\"]");
    var loaded = try loadNvfp4CacheManifest(alloc, model_dir, .{});
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 1), loaded.shard_paths.len);
    try std.testing.expect(std.mem.endsWith(u8, loaded.shard_paths[0], "/shard0.bin"));
    try std.testing.expectEqual(@as(i32, 0), loaded.cfg.exec_mode);
    try std.testing.expectEqual(@as(i64, 0), loaded.cfg.vram_budget_bytes);

    // Explicit all_in_vram sets -1 strict sentinel; strata_tiered_cache sets positive byte budget
    var strict_m0 = try loadNvfp4CacheManifest(alloc, model_dir, .{
        .exec_mode = 0,
        .exec_mode_explicit = true,
    });
    defer strict_m0.deinit();
    try std.testing.expectEqual(@as(i32, 0), strict_m0.cfg.exec_mode);
    try std.testing.expectEqual(@as(i64, -1), strict_m0.cfg.vram_budget_bytes);

    var tiered = try loadNvfp4CacheManifest(alloc, model_dir, .{
        .exec_mode = 1,
        .exec_mode_explicit = true,
        .vram_budget_gib = 28.0,
        .vram_budget_explicit = true,
    });
    defer tiered.deinit();
    try std.testing.expectEqual(@as(i32, 1), tiered.cfg.exec_mode);
    try std.testing.expectEqual(@as(i64, 28 * 1024 * 1024 * 1024), tiered.cfg.vram_budget_bytes);

    // Auto exec_mode with explicit VRAM budget preserves the cap (28 GiB)
    var auto_with_budget = try loadNvfp4CacheManifest(alloc, model_dir, .{
        .exec_mode = 0,
        .exec_mode_explicit = false,
        .vram_budget_explicit = true,
        .vram_budget_gib = 28.0,
    });
    defer auto_with_budget.deinit();
    try std.testing.expectEqual(@as(i32, 0), auto_with_budget.cfg.exec_mode);
    try std.testing.expectEqual(@as(i64, 28 * 1024 * 1024 * 1024), auto_with_budget.cfg.vram_budget_bytes);

    // Mode 1 without explicit VRAM budget defaults to 24 GiB
    var tiered_default = try loadNvfp4CacheManifest(alloc, model_dir, .{
        .exec_mode = 1,
        .vram_budget_explicit = false,
    });
    defer tiered_default.deinit();
    try std.testing.expectEqual(@as(i32, 1), tiered_default.cfg.exec_mode);
    try std.testing.expectEqual(@as(i64, 24 * 1024 * 1024 * 1024), tiered_default.cfg.vram_budget_bytes);

    // Direct Zig callers passing out-of-range or non-finite vram_budget_gib never panic/UB
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), -4.0, 0.0, 1e-12, 0.24 }) |bad_vb| {
        var m_bad = try loadNvfp4CacheManifest(alloc, model_dir, .{
            .exec_mode = 1,
            .vram_budget_explicit = true,
            .vram_budget_gib = bad_vb,
        });
        defer m_bad.deinit();
        try std.testing.expectEqual(@as(i64, 0), m_bad.cfg.vram_budget_bytes);
    }
    for ([_]f64{ 65537.0, 1e10, 1e300 }) |huge_vb| {
        var m_huge = try loadNvfp4CacheManifest(alloc, model_dir, .{
            .exec_mode = 1,
            .vram_budget_explicit = true,
            .vram_budget_gib = huge_vb,
        });
        defer m_huge.deinit();
        try std.testing.expectEqual(@as(i64, 65536 * 1024 * 1024 * 1024), m_huge.cfg.vram_budget_bytes);
    }
    var m_min = try loadNvfp4CacheManifest(alloc, model_dir, .{
        .exec_mode = 1,
        .vram_budget_explicit = true,
        .vram_budget_gib = 0.25,
    });
    defer m_min.deinit();
    try std.testing.expectEqual(@as(i64, 256 * 1024 * 1024), m_min.cfg.vram_budget_bytes);
}
