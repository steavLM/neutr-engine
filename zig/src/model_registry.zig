// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// model_registry.zig -- Zero-Setup Multi-Model Auto-Detection & HF Repo Resolver
// =============================================================================
// Closes the zero-setup UX gap vs llama.cpp / vLLM / SGLang with pure Zig:
//   1. Zero-config `config.json` (and GGUF fallback) architecture auto-detector
//      (`detectModelSpec`): bounded file read + JSON depth guard, identifying
//      `.muse_glimmer`, `.qwen4_moe`, `.deepseek_v4`,
//      `.generic_gguf`, and `.unknown` along with exact model dimensions,
//      quantization method, vision capability, and served model name.
//   2. Automatic companion asset discovery (`discoverLaunchAssets`): locates
//      `tokenizer.json`, paired DFlash-2 drafter (`-assistant`, `-dflash2`, or
//      prefix-matched sibling), matching CUDA/HIP engine shared library
//      (`libstrata_glimmer_cuda.so`, canonical `libstrata_qwen38_cuda.so`,
//      with legacy `libstrata_qwen4_cuda` kept only as a fallback probe),
//   3. 1-command HuggingFace repo resolver (`resolveHfModelSpec`): cleanly
//      distinguishes `--model org/repo` from local filesystem paths, resolves
//      `$NEUTR_MODEL_CACHE` or `~/.cache/neutr/models/<org>/<repo>`, strictly
//      validates repo IDs against traversal/flag/shell injection, and produces
//      safe argv-only download plans for base and `-assistant` drafter repos.
//
// Strict Invariants:
//   - CPU-only module: ZERO GPU calls, ZERO shell invocation, ZERO secrets I/O.
//   - Bounded reads (`MAX_CONFIG_JSON_BYTES`, `MAX_JSON_DEPTH`,
//     `MAX_GGUF_HEADER_READ_BYTES`) prevent OOM and recursion DoS.
//   - Every allocation is paired with `errdefer` / `deinit` for 0 leaks under
//     both normal execution and arbitrary OOM injection.
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

pub const MAX_CONFIG_JSON_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_QUANT_CONFIG_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_JSON_DEPTH: usize = 64;
pub const MAX_HF_REPO_ID_LEN: usize = 256;
pub const MAX_HF_SEGMENT_LEN: usize = 128;
pub const MAX_GGUF_HEADER_READ_BYTES: usize = 64 * 1024;
const MAX_QUANT_LAYERS_SCAN: usize = 4096;
const MAX_GGUF_KV_SCAN: u64 = 512;

pub const RegistryError = error{
    ModelPathNotFound,
    ConfigNotFound,
    ConfigTooLarge,
    JsonDepthExceeded,
    InvalidConfigJson,
    InvalidGgufHeader,
    InvalidModelSpec,
    InvalidHfRepoId,
    CacheDirUnavailable,
};

pub const ArchKind = enum {
    muse_glimmer,
    qwen4_moe,
    deepseek_v4,
    generic_gguf,
    unknown,

    /// CLI value matching `--arch <name>` in `strata-openai-server`.
    pub fn cliName(self: ArchKind) []const u8 {
        return switch (self) {
            .muse_glimmer => "glimmer",
            .qwen4_moe => "qwen4",
            .deepseek_v4 => "deepseek_v4",
            .generic_gguf => "gguf",
            .unknown => "unknown",
        };
    }

    pub fn canonicalName(self: ArchKind) []const u8 {
        return switch (self) {
            .muse_glimmer => "muse_glimmer",
            .qwen4_moe => "qwen4_moe",
            .deepseek_v4 => "deepseek_v4",
            .generic_gguf => "generic_gguf",
            .unknown => "unknown",
        };
    }

    /// Canonical primary shared library stem for each architecture.
    /// For `.qwen4_moe`, the canonical name is `libstrata_qwen38_cuda` (see
    /// `archLibConfig` for the explicitly labeled legacy `libstrata_qwen4_cuda` fallback).
    pub fn defaultLibStem(self: ArchKind) ?[]const u8 {
        return switch (self) {
            .muse_glimmer => "libstrata_glimmer_cuda",
            .qwen4_moe => "libstrata_qwen38_cuda",
            .deepseek_v4 => "libstrata_deepseek_v4_cuda",
            .generic_gguf, .unknown => null,
        };
    }

    pub fn defaultLibFileName(self: ArchKind) ?[]const u8 {
        const is_mac = builtin.os.tag == .macos;
        return switch (self) {
            .muse_glimmer => if (is_mac) "libstrata_glimmer_cuda.dylib" else "libstrata_glimmer_cuda.so",
            .qwen4_moe => if (is_mac) "libstrata_qwen38_cuda.dylib" else "libstrata_qwen38_cuda.so",
            .deepseek_v4 => if (is_mac) "libstrata_deepseek_v4_cuda.dylib" else "libstrata_deepseek_v4_cuda.so",
            .generic_gguf, .unknown => null,
        };
    }

    /// Parses explicit `--arch` values; returns `null` for `"auto"` or unknown strings.
    pub fn fromCliFlag(raw: []const u8) ?ArchKind {
        if (std.ascii.eqlIgnoreCase(raw, "auto")) return null;
        if (std.ascii.eqlIgnoreCase(raw, "glimmer") or
            std.ascii.eqlIgnoreCase(raw, "muse_glimmer") or
            std.ascii.eqlIgnoreCase(raw, "muse-glimmer"))
        {
            return .muse_glimmer;
        }
        if (std.ascii.eqlIgnoreCase(raw, "qwen4") or
            std.ascii.eqlIgnoreCase(raw, "qwen4_moe") or
            std.ascii.eqlIgnoreCase(raw, "qwen3_moe") or
            std.ascii.eqlIgnoreCase(raw, "qwen38") or
            std.ascii.eqlIgnoreCase(raw, "qwen3_5"))
        {
            return .qwen4_moe;
        }
        if (std.ascii.eqlIgnoreCase(raw, "deepseek_v4") or
            std.ascii.eqlIgnoreCase(raw, "deepseek_v41") or
            std.ascii.eqlIgnoreCase(raw, "deepseek-v4") or
            std.ascii.eqlIgnoreCase(raw, "deepseek"))
        {
            return .deepseek_v4;
        }
        if (std.ascii.eqlIgnoreCase(raw, "gguf") or
            std.ascii.eqlIgnoreCase(raw, "generic_gguf") or
            std.ascii.eqlIgnoreCase(raw, "llama") or
            std.ascii.eqlIgnoreCase(raw, "llama.cpp"))
        {
            return .generic_gguf;
        }
        return null;
    }
};

pub const QuantMethod = enum {
    nvfp4,
    fp8,
    bf16,
    fp16,
    fp32,
    gguf,
    exl3,
    int8,
    int4,
    unknown,

    pub fn asStr(self: QuantMethod) []const u8 {
        return switch (self) {
            .nvfp4 => "nvfp4",
            .fp8 => "fp8",
            .bf16 => "bf16",
            .fp16 => "fp16",
            .fp32 => "fp32",
            .gguf => "gguf",
            .exl3 => "exl3",
            .int8 => "int8",
            .int4 => "int4",
            .unknown => "unknown",
        };
    }

    /// True for lossy quantization formats that must never silently bypass
    /// lossless-serving firewalls (`.exl3`, `.int4`, `.gguf`).
    pub fn isLossy(self: QuantMethod) bool {
        return switch (self) {
            .exl3, .int4, .gguf => true,
            else => false,
        };
    }

    fn priority(self: QuantMethod) u8 {
        return switch (self) {
            .exl3 => 100, // sticky highest priority over NVFP4 for hybrid EXL3 checkpoints
            .nvfp4 => 90,
            .gguf => 85,
            .fp8 => 70,
            .int4 => 60,
            .int8 => 50,
            .bf16 => 30,
            .fp16 => 20,
            .fp32 => 10,
            .unknown => 0,
        };
    }
};

pub const ModelSpec = struct {
    allocator: std.mem.Allocator,
    arch: ArchKind,
    hidden_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    vocab_size: u32 = 0,
    max_position_embeddings: u32 = 0,
    quant_method: QuantMethod = .unknown,
    is_lossy: bool = false,
    has_exl3_pack: bool = false,
    has_vision: bool = false,
    is_dflash_drafter: bool = false,
    served_model_name: []u8,
    model_type: ?[]u8 = null,
    architecture: ?[]u8 = null,

    pub fn deinit(self: *ModelSpec) void {
        self.allocator.free(self.served_model_name);
        if (self.model_type) |mt| self.allocator.free(mt);
        if (self.architecture) |ar| self.allocator.free(ar);
        self.* = undefined;
    }
};

pub const DiscoveryOptions = struct {
    /// Additional roots checked first when searching for engine libraries and splines.
    search_roots: []const []const u8 = &.{},
    /// When true, restrict library and splines lookup strictly to `search_roots`
    /// (for deterministic tests and isolated deployments).
    only_search_roots: bool = false,
    /// Explicit dev opt-in to probe CWD for engine shared libraries.
    /// Defaults to `false` to block untrusted-CWD `.so` hijack.
    allow_cwd_search: bool = false,
};

pub const LaunchAssets = struct {
    allocator: std.mem.Allocator,
    spec: ModelSpec,
    model_dir: []u8,
    tokenizer_json: ?[]u8 = null,
    dflash_dir: ?[]u8 = null,
    engine_lib_path: ?[]u8 = null,
    splines_dir: ?[]u8 = null,
    chat_template_path: ?[]u8 = null,
    expected_engine_lib: ?[]const u8 = null,

    pub fn deinit(self: *LaunchAssets) void {
        self.spec.deinit();
        self.allocator.free(self.model_dir);
        if (self.tokenizer_json) |p| self.allocator.free(p);
        if (self.dflash_dir) |p| self.allocator.free(p);
        if (self.engine_lib_path) |p| self.allocator.free(p);
        if (self.splines_dir) |p| self.allocator.free(p);
        if (self.chat_template_path) |p| self.allocator.free(p);
        self.* = undefined;
    }
};

pub const HfRepoParts = struct {
    org: []const u8,
    repo: []const u8,
};

pub const ModelSourceKind = enum {
    local_path,
    hf_repo,
};

pub const ResolveOptions = struct {
    cache_root_override: ?[]const u8 = null,
    home_override: ?[]const u8 = null,
    cli_bin_override: ?[]const u8 = null,
    include_drafter_plan: bool = true,
    /// True when the spec came from `--hf-repo`: reject local filesystem paths and require `org/repo` (or `hf://org/repo`).
    spec_from_hf_flag: bool = false,
    /// True when the spec came from `--model-dir`: reject non-existent paths with `ModelPathNotFound` unless prefixed with `hf://`.
    spec_from_model_dir_flag: bool = false,
};

pub const HfModelResolution = struct {
    allocator: std.mem.Allocator,
    source: ModelSourceKind,
    repo_id: ?[]u8 = null,
    org: ?[]u8 = null,
    repo: ?[]u8 = null,
    local_dir: []u8,
    exists_locally: bool = false,
    needs_download: bool = false,
    download_argv: ?[][]u8 = null,
    drafter_repo_id: ?[]u8 = null,
    drafter_local_dir: ?[]u8 = null,
    drafter_exists_locally: bool = false,
    drafter_download_argv: ?[][]u8 = null,

    pub fn deinit(self: *HfModelResolution) void {
        if (self.repo_id) |s| self.allocator.free(s);
        if (self.org) |s| self.allocator.free(s);
        if (self.repo) |s| self.allocator.free(s);
        self.allocator.free(self.local_dir);
        freeArgv(self.allocator, self.download_argv);
        if (self.drafter_repo_id) |s| self.allocator.free(s);
        if (self.drafter_local_dir) |s| self.allocator.free(s);
        freeArgv(self.allocator, self.drafter_download_argv);
        self.* = undefined;
    }
};

fn freeArgv(allocator: std.mem.Allocator, argv_opt: ?[][]u8) void {
    const argv = argv_opt orelse return;
    for (argv) |arg| allocator.free(arg);
    allocator.free(argv);
}

// =============================================================================
// String & JSON Utility Helpers
// =============================================================================

fn startsWithIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (prefix.len > haystack.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..prefix.len], prefix);
}

fn endsWithIgnoreCase(haystack: []const u8, suffix: []const u8) bool {
    if (suffix.len > haystack.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[haystack.len - suffix.len ..], suffix);
}

fn indexOfIgnoreCase(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0) return 0;
    if (needle.len > haystack.len) return null;
    const limit = haystack.len - needle.len + 1;
    var i: usize = 0;
    while (i < limit) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) {
            return i;
        }
    }
    return null;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return indexOfIgnoreCase(haystack, needle) != null;
}

fn hasControlOrNul(s: []const u8) bool {
    for (s) |c| {
        if (c < 0x20 or c == 0x7f) return true;
    }
    return false;
}

/// Opens a regular file read-only with `O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC`
/// and verifies `st.kind == .file` via `fstat`, preventing FIFO hangs and symlink tricks.
fn openRegularFileNoFollow(path: []const u8) !std.fs.File {
    if (path.len == 0 or hasControlOrNul(path)) return error.InvalidPath;
    if (builtin.os.tag == .windows) {
        const f = try std.fs.cwd().openFile(path, .{});
        errdefer f.close();
        const st = try f.stat();
        if (st.kind != .file) return error.NotRegularFile;
        return f;
    }
    const flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .NONBLOCK = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    };
    const fd = try std.posix.open(path, flags, 0);
    const file: std.fs.File = .{ .handle = fd };
    errdefer file.close();
    const st = try file.stat();
    if (st.kind != .file) return error.NotRegularFile;
    return file;
}

fn isRegularFileWithMinSize(path: []const u8, min_size: u64) bool {
    var file = openRegularFileNoFollow(path) catch return false;
    defer file.close();
    const st = file.stat() catch return false;
    return st.kind == .file and st.size >= min_size;
}

fn isRegularFileNoFollow(path: []const u8) bool {
    return isRegularFileWithMinSize(path, 0);
}

/// Follows symlinks (required for HuggingFace snapshot caches where files in `snapshots/<rev>/`
/// are symlinks into `../../blobs/<sha256>`) while still requiring the target to be a regular file.
fn isRegularFileFollow(path: []const u8) bool {
    if (path.len == 0 or hasControlOrNul(path)) return false;
    const st = std.fs.cwd().statFile(path) catch return false;
    return st.kind == .file;
}

/// O(N) time, O(1) stack pre-parse JSON nesting depth guard.
/// Properly tracks string literals and escape sequences so braces/brackets inside
/// strings never trigger false depth rejections.
pub fn validateJsonDepth(raw: []const u8, max_depth: usize) error{JsonDepthExceeded}!void {
    var depth: usize = 0;
    var in_string = false;
    var escaped = false;

    for (raw) |c| {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '{', '[' => {
                depth += 1;
                if (depth > max_depth) return error.JsonDepthExceeded;
            },
            '}', ']' => {
                if (depth > 0) depth -= 1;
            },
            else => {},
        }
    }
}

fn readFileBounded(
    allocator: std.mem.Allocator,
    path: []const u8,
    max_bytes: usize,
) (std.mem.Allocator.Error || RegistryError)![]u8 {
    if (path.len == 0 or hasControlOrNul(path)) return error.ModelPathNotFound;
    var file = openRegularFileNoFollow(path) catch |err| switch (err) {
        error.FileNotFound, error.NotDir, error.SymLinkLoop, error.NotRegularFile => return error.ConfigNotFound,
        else => return error.ConfigNotFound,
    };
    defer file.close();

    if (file.stat()) |st| {
        if (st.kind != .file) return error.ConfigNotFound;
        if (st.size > max_bytes) return error.ConfigTooLarge;
    } else |_| {}

    return file.readToEndAlloc(allocator, max_bytes) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.FileTooBig => return error.ConfigTooLarge,
        else => return error.InvalidConfigJson,
    };
}

fn jsonValueToU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f < 0.0) break :blk null;
            const max_f: f64 = @floatFromInt(std.math.maxInt(u32));
            if (f > max_f or @floor(f) != f) break :blk null;
            break :blk @intFromFloat(f);
        },
        else => null,
    };
}

fn lookupU32(
    primary: ?std.json.ObjectMap,
    secondary: ?std.json.ObjectMap,
    keys: []const []const u8,
) u32 {
    if (primary) |obj| {
        for (keys) |k| {
            if (obj.get(k)) |v| {
                if (jsonValueToU32(v)) |n| {
                    if (n > 0) return n;
                }
            }
        }
    }
    if (secondary) |obj| {
        for (keys) |k| {
            if (obj.get(k)) |v| {
                if (jsonValueToU32(v)) |n| {
                    if (n > 0) return n;
                }
            }
        }
    }
    return 0;
}

fn lookupString(
    primary: ?std.json.ObjectMap,
    secondary: ?std.json.ObjectMap,
    keys: []const []const u8,
) ?[]const u8 {
    if (primary) |obj| {
        for (keys) |k| {
            if (obj.get(k)) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
        }
    }
    if (secondary) |obj| {
        for (keys) |k| {
            if (obj.get(k)) |v| {
                if (v == .string and v.string.len > 0) return v.string;
            }
        }
    }
    return null;
}

fn trimTrailingSlashes(path: []const u8) []const u8 {
    if (path.len == 0) return path;
    const trimmed = std.mem.trimRight(u8, path, "/");
    if (trimmed.len == 0) return "/";
    return trimmed;
}

/// Derives a clean served model identifier from a directory or `.gguf` file path.
pub fn deriveServedModelName(allocator: std.mem.Allocator, model_path: []const u8) ![]u8 {
    const trimmed = trimTrailingSlashes(model_path);
    var resolved_buf: ?[]u8 = null;
    defer if (resolved_buf) |b| allocator.free(b);

    var base = std.fs.path.basename(trimmed);
    if (base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) {
        if (std.fs.cwd().realpathAlloc(allocator, trimmed)) |rp| {
            resolved_buf = rp;
            base = std.fs.path.basename(trimTrailingSlashes(rp));
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
    }

    if (endsWithIgnoreCase(base, ".gguf") and base.len > 5) {
        base = base[0 .. base.len - 5];
    }
    if (base.len == 0 or std.mem.eql(u8, base, "/") or std.mem.eql(u8, base, ".")) {
        return allocator.dupe(u8, "model");
    }
    return allocator.dupe(u8, base);
}

// =============================================================================
// 1. Zero-Config `config.json` & GGUF Architecture Auto-Detector
// =============================================================================

fn classifyQuantToken(token: []const u8) QuantMethod {
    if (token.len == 0) return .unknown;
    if (containsIgnoreCase(token, "nvfp4") or
        containsIgnoreCase(token, "mxfp4") or
        std.ascii.eqlIgnoreCase(token, "fp4") or
        std.ascii.eqlIgnoreCase(token, "float4"))
    {
        return .nvfp4;
    }
    if (containsIgnoreCase(token, "exl3")) return .exl3;
    if (containsIgnoreCase(token, "gguf")) return .gguf;
    if (containsIgnoreCase(token, "fp8") or containsIgnoreCase(token, "float8")) return .fp8;
    if (containsIgnoreCase(token, "int4") or
        containsIgnoreCase(token, "awq") or
        containsIgnoreCase(token, "gptq") or
        containsIgnoreCase(token, "w4a"))
    {
        return .int4;
    }
    if (containsIgnoreCase(token, "int8") or
        containsIgnoreCase(token, "w8a8") or
        containsIgnoreCase(token, "smoothquant"))
    {
        return .int8;
    }
    if (containsIgnoreCase(token, "bfloat16") or std.ascii.eqlIgnoreCase(token, "bf16")) return .bf16;
    if (containsIgnoreCase(token, "float16") or
        std.ascii.eqlIgnoreCase(token, "fp16") or
        std.ascii.eqlIgnoreCase(token, "half"))
    {
        return .fp16;
    }
    if (containsIgnoreCase(token, "float32") or std.ascii.eqlIgnoreCase(token, "fp32")) return .fp32;
    return .unknown;
}

fn pickHigherQuant(a: QuantMethod, b: QuantMethod) QuantMethod {
    return if (b.priority() > a.priority()) b else a;
}

const QuantScanResult = struct {
    quant: QuantMethod = .unknown,
    any_lossy: bool = false,
    has_exl3: bool = false,
};

fn mergeQuantMethod(cur: QuantScanResult, q: QuantMethod) QuantScanResult {
    return .{
        .quant = pickHigherQuant(cur.quant, q),
        // Sticky OR: once ANY scanned quant config reports a lossy format (.exl3/.int4/.gguf),
        // a higher-priority non-lossy token (.nvfp4/.fp8) can NEVER clear `any_lossy`!
        .any_lossy = cur.any_lossy or q.isLossy(),
        .has_exl3 = cur.has_exl3 or (q == .exl3),
    };
}

fn mergeQuantScan(a: QuantScanResult, b: QuantScanResult) QuantScanResult {
    return .{
        .quant = pickHigherQuant(a.quant, b.quant),
        .any_lossy = a.any_lossy or b.any_lossy or a.quant.isLossy() or b.quant.isLossy(),
        .has_exl3 = a.has_exl3 or b.has_exl3,
    };
}

fn detectQuantScanFromQuantObj(qobj: std.json.ObjectMap) QuantScanResult {
    var scan: QuantScanResult = .{};

    // 1. High-specificity fields first (e.g. DeepSeek-V4.1 has moe_quant_algo="NVFP4"
    //    alongside quant_method="fp8" + quant_algo="MIXED_PRECISION").
    const primary_keys = [_][]const u8{
        "moe_quant_algo",
        "quant_algo",
        "format",
        "expert_dtype",
    };
    for (primary_keys) |k| {
        if (qobj.get(k)) |v| {
            if (v == .string) {
                scan = mergeQuantMethod(scan, classifyQuantToken(v.string));
            }
        }
    }
    if (scan.quant == .exl3) return scan;

    // 2. Per-layer mixed precision tables (ModelOpt MIXED_PRECISION checkpoints like
    //    Muse-Glimmer-1.5-30B-NVFP4 and Qwen4-35B-A3B-NVFP4-*).
    if (qobj.get("quantized_layers")) |ql_val| {
        if (ql_val == .object) {
            var it = ql_val.object.iterator();
            var scanned: usize = 0;
            while (it.next()) |entry| {
                if (scanned >= MAX_QUANT_LAYERS_SCAN) break;
                scanned += 1;
                switch (entry.value_ptr.*) {
                    .string => |s| scan = mergeQuantMethod(scan, classifyQuantToken(s)),
                    .object => |lo| {
                        if (lo.get("quant_algo")) |qa| {
                            if (qa == .string) scan = mergeQuantMethod(scan, classifyQuantToken(qa.string));
                        }
                        if (lo.get("format")) |fm| {
                            if (fm == .string) scan = mergeQuantMethod(scan, classifyQuantToken(fm.string));
                        }
                    },
                    else => {},
                }
                if (scan.quant == .exl3) return scan;
            }
        }
    }

    // 3. compressed-tensors / ModelOpt `config_groups` bit-width + type inspection.
    if (qobj.get("config_groups")) |cg_val| {
        if (cg_val == .object) {
            var it = cg_val.object.iterator();
            var scanned: usize = 0;
            while (it.next()) |entry| {
                if (scanned >= 64) break;
                scanned += 1;
                if (entry.value_ptr.* != .object) continue;
                const grp = entry.value_ptr.object;
                if (grp.get("format")) |fm| {
                    if (fm == .string) scan = mergeQuantMethod(scan, classifyQuantToken(fm.string));
                }
                if (grp.get("weights")) |w_val| {
                    if (w_val == .object) {
                        const wobj = w_val.object;
                        const bits = if (wobj.get("num_bits")) |b| jsonValueToU32(b) orelse 0 else 0;
                        const wtype = if (wobj.get("type")) |t| (if (t == .string) t.string else "") else "";
                        if (bits == 4 and std.ascii.eqlIgnoreCase(wtype, "float")) {
                            scan = mergeQuantMethod(scan, .nvfp4);
                        } else if (bits == 8 and std.ascii.eqlIgnoreCase(wtype, "float")) {
                            scan = mergeQuantMethod(scan, .fp8);
                        } else if (bits == 4 and std.ascii.eqlIgnoreCase(wtype, "int")) {
                            scan = mergeQuantMethod(scan, .int4);
                        } else if (bits == 8 and std.ascii.eqlIgnoreCase(wtype, "int")) {
                            scan = mergeQuantMethod(scan, .int8);
                        }
                    }
                }
                if (scan.quant == .exl3) return scan;
            }
        }
    }

    // 4. Fallback to `quant_method` and bitsandbytes flags (sticky OR preserves lossy!).
    if (qobj.get("quant_method")) |qm| {
        if (qm == .string) {
            scan = mergeQuantMethod(scan, classifyQuantToken(qm.string));
        }
    }
    if (qobj.get("load_in_4bit")) |v| {
        if (v == .bool and v.bool) scan = mergeQuantMethod(scan, .int4);
    }
    if (qobj.get("load_in_8bit")) |v| {
        if (v == .bool and v.bool) scan = mergeQuantMethod(scan, .int8);
    }
    if (scan.quant == .unknown) {
        if (qobj.get("bits")) |b_val| {
            const bits = jsonValueToU32(b_val) orelse 0;
            if (bits == 4) scan = mergeQuantMethod(scan, .int4);
            if (bits == 8) scan = mergeQuantMethod(scan, .int8);
        }
    }

    return scan;
}

fn classifyArchFromConfig(
    root: std.json.ObjectMap,
    text_cfg: ?std.json.ObjectMap,
    is_dflash_drafter: bool,
) ArchKind {
    const mt_candidates = [_]?[]const u8{
        if (root.get("model_type")) |v| (if (v == .string) v.string else null) else null,
        if (text_cfg) |tc| (if (tc.get("model_type")) |v| (if (v == .string) v.string else null) else null) else null,
    };

    for (mt_candidates) |mt_opt| {
        const mt = mt_opt orelse continue;
        if (startsWithIgnoreCase(mt, "muse_glimmer")) return .muse_glimmer;
        if (startsWithIgnoreCase(mt, "deepseek_v4") or std.ascii.eqlIgnoreCase(mt, "deepseekv4")) {
            return .deepseek_v4;
        }
        if (startsWithIgnoreCase(mt, "qwen4") or
            startsWithIgnoreCase(mt, "qwen3_moe") or
            startsWithIgnoreCase(mt, "qwen3_next") or
            startsWithIgnoreCase(mt, "qwen3_5") or
            startsWithIgnoreCase(mt, "qwen3_vl"))
        {
            return .qwen4_moe;
        }
        if (std.ascii.eqlIgnoreCase(mt, "gguf")) return .generic_gguf;
    }

    // Do not misclassify a 5-layer DFlash2 drafter as a primary serving architecture.
    if (is_dflash_drafter) return .unknown;

    if (root.get("architectures")) |arch_val| {
        if (arch_val == .array) {
            for (arch_val.array.items) |item| {
                if (item != .string) continue;
                const a = item.string;
                if (containsIgnoreCase(a, "MuseGlimmer")) return .muse_glimmer;
                if (containsIgnoreCase(a, "DeepseekV4")) return .deepseek_v4;
                if (containsIgnoreCase(a, "Qwen4") or
                    containsIgnoreCase(a, "Qwen3Moe") or
                    containsIgnoreCase(a, "Qwen3Next") or
                    containsIgnoreCase(a, "Qwen3_5") or
                    containsIgnoreCase(a, "Qwen3VL"))
                {
                    return .qwen4_moe;
                }
            }
        }
    }

    return .unknown;
}

fn detectHasVision(root: std.json.ObjectMap) bool {
    if (root.get("vision_config")) |v| {
        if (v == .object and v.object.count() > 0) return true;
    }
    if (root.get("visual")) |v| {
        if (v == .object and v.object.count() > 0) return true;
    }
    if (root.get("has_vision")) |v| {
        if (v == .bool and v.bool) return true;
    }
    if (root.get("mm_vision_tower")) |v| {
        if (v == .string and v.string.len > 0) return true;
    }
    return false;
}

fn detectIsDflashDrafter(root: std.json.ObjectMap) bool {
    if (root.get("dflash_config")) |v| {
        if (v == .object) return true;
    }
    if (root.get("architectures")) |arch_val| {
        if (arch_val == .array) {
            for (arch_val.array.items) |item| {
                if (item != .string) continue;
                if (containsIgnoreCase(item.string, "DFlash2DraftModel") or
                    containsIgnoreCase(item.string, "DFlashDraftModel"))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

/// Parses an in-memory HuggingFace `config.json` payload with depth enforcement
/// and zero filesystem dependencies.
pub fn parseConfigJson(
    allocator: std.mem.Allocator,
    raw: []const u8,
    served_name_hint: []const u8,
) (std.mem.Allocator.Error || RegistryError)!ModelSpec {
    if (raw.len > MAX_CONFIG_JSON_BYTES) return error.ConfigTooLarge;
    try validateJsonDepth(raw, MAX_JSON_DEPTH);

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidConfigJson,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidConfigJson;
    const root = parsed.value.object;
    const text_cfg: ?std.json.ObjectMap = if (root.get("text_config")) |tc|
        (if (tc == .object) tc.object else null)
    else
        null;
    const mtp_cfg: ?std.json.ObjectMap = if (root.get("mtp_config")) |mc|
        (if (mc == .object) mc.object else null)
    else
        null;

    const is_drafter = detectIsDflashDrafter(root);
    const arch = classifyArchFromConfig(root, text_cfg, is_drafter);

    const hidden_size = lookupU32(text_cfg, root, &.{ "hidden_size", "n_embd", "d_model" });
    const num_hidden_layers = lookupU32(text_cfg, root, &.{ "num_hidden_layers", "n_layer", "num_layers" });
    const vocab_size = lookupU32(text_cfg, root, &.{ "vocab_size", "padded_vocab_size" });
    var max_pos = lookupU32(text_cfg, root, &.{
        "max_position_embeddings",
        "model_max_length",
        "max_seq_len",
        "max_sequence_length",
        "n_positions",
        "seq_length",
    });
    if (max_pos == 0 and mtp_cfg != null) {
        max_pos = lookupU32(mtp_cfg, null, &.{ "max_position_embeddings", "model_max_length" });
    }

    var qscan: QuantScanResult = .{};
    if (root.get("quantization_config")) |qc| {
        if (qc == .object) qscan = mergeQuantScan(qscan, detectQuantScanFromQuantObj(qc.object));
    }
    if (text_cfg) |tc| {
        if (tc.get("quantization_config")) |qc| {
            if (qc == .object) qscan = mergeQuantScan(qscan, detectQuantScanFromQuantObj(qc.object));
        }
    }
    if (lookupString(root, text_cfg, &.{"quant_method"})) |qm| {
        qscan = mergeQuantMethod(qscan, classifyQuantToken(qm));
    }
    if (qscan.quant == .unknown) {
        if (lookupString(text_cfg, root, &.{ "dtype", "torch_dtype" })) |dt| {
            qscan = mergeQuantMethod(qscan, classifyQuantToken(dt));
        }
    }

    const served_name = try deriveServedModelName(allocator, served_name_hint);
    errdefer allocator.free(served_name);

    const raw_mt = lookupString(root, text_cfg, &.{"model_type"});
    const model_type: ?[]u8 = if (raw_mt) |mt| try allocator.dupe(u8, mt) else null;
    errdefer if (model_type) |mt| allocator.free(mt);

    var architecture: ?[]u8 = null;
    if (root.get("architectures")) |av| {
        if (av == .array and av.array.items.len > 0 and av.array.items[0] == .string) {
            architecture = try allocator.dupe(u8, av.array.items[0].string);
        }
    }
    errdefer if (architecture) |ar| allocator.free(ar);

    return .{
        .allocator = allocator,
        .arch = arch,
        .hidden_size = hidden_size,
        .num_hidden_layers = num_hidden_layers,
        .vocab_size = vocab_size,
        .max_position_embeddings = max_pos,
        .quant_method = qscan.quant,
        .is_lossy = qscan.any_lossy or qscan.quant.isLossy(),
        .has_exl3_pack = qscan.has_exl3,
        .has_vision = detectHasVision(root),
        .is_dflash_drafter = is_drafter,
        .served_model_name = served_name,
        .model_type = model_type,
        .architecture = architecture,
    };
}

fn hasNativeSafetensorsWeightsInDir(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) std.mem.Allocator.Error!bool {
    const idx_p = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors.index.json" });
    defer allocator.free(idx_p);
    if (isRegularFileFollow(idx_p)) return true;

    if (std.fs.cwd().openDir(model_dir, .{ .iterate = true })) |dir_handle| {
        var dir = dir_handle;
        defer dir.close();
        var it = dir.iterate();
        while (it.next() catch null) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!endsWithIgnoreCase(entry.name, ".safetensors")) continue;
            const full_p = try std.fs.path.join(allocator, &.{ model_dir, entry.name });
            defer allocator.free(full_p);
            if (isRegularFileFollow(full_p)) return true;
        }
    } else |_| {}
    return false;
}

fn hasExl3ArtifactsInDir(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) std.mem.Allocator.Error!bool {
    // A3Z-P0-1: Follow symlinks (`statFile` / `.sym_link`) so HuggingFace snapshot caches
    // where `exl3_52l_manifest.json` or `layers/*.exl3` are symlinks to `../../blobs/<hash>`
    // NEVER fail open on the `:8085` lossless firewall!
    // 1. Explicit EXL3 52-layer manifest (hybrid NVFP4-attn + EXL3-MLP checkpoints).
    const manifest_p = try std.fs.path.join(allocator, &.{ model_dir, "exl3_52l_manifest.json" });
    defer allocator.free(manifest_p);
    if (isRegularFileFollow(manifest_p)) return true;

    // 2. Per-layer EXL3 shard directory (`<model_dir>/layers/*.exl3`).
    const layers_dir_p = try std.fs.path.join(allocator, &.{ model_dir, "layers" });
    defer allocator.free(layers_dir_p);
    if (std.fs.cwd().openDir(layers_dir_p, .{ .iterate = true })) |dir_handle| {
        var dir = dir_handle;
        defer dir.close();
        var it = dir.iterate();
        while (it.next() catch null) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!endsWithIgnoreCase(entry.name, ".exl3")) continue;
            const full_p = try std.fs.path.join(allocator, &.{ layers_dir_p, entry.name });
            defer allocator.free(full_p);
            if (isRegularFileFollow(full_p) or entry.kind == .sym_link) return true;
        }
    } else |_| {}

    // 3. Direct top-level `*.exl3` shards inside `<model_dir>` (or symlinked manifest).
    if (std.fs.cwd().openDir(model_dir, .{ .iterate = true })) |dir_handle| {
        var dir = dir_handle;
        defer dir.close();
        var it = dir.iterate();
        while (it.next() catch null) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (std.ascii.eqlIgnoreCase(entry.name, "exl3_52l_manifest.json")) {
                if (entry.kind == .sym_link) return true;
            }
            if (!endsWithIgnoreCase(entry.name, ".exl3")) continue;
            const full_p = try std.fs.path.join(allocator, &.{ model_dir, entry.name });
            defer allocator.free(full_p);
            if (isRegularFileFollow(full_p) or entry.kind == .sym_link) return true;
        }
    } else |_| {}

    return false;
}

fn detectCompanionQuantFromDir(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) std.mem.Allocator.Error!QuantScanResult {
    var scan: QuantScanResult = .{};

    // 0. Sticky Lossless Firewall: EXL3 manifests or layer shards (including HF symlinks!) ALWAYS set `has_exl3` & `any_lossy`.
    if (try hasExl3ArtifactsInDir(allocator, model_dir)) {
        scan.has_exl3 = true;
        scan.any_lossy = true;
    }

    // 1. Check `<model_dir>/hf_quant_config.json` (used by ModelOpt checkpoints like Qwen3.8-Spark).
    const hq_path = try std.fs.path.join(allocator, &.{ model_dir, "hf_quant_config.json" });
    defer allocator.free(hq_path);

    if (readFileBounded(allocator, hq_path, MAX_QUANT_CONFIG_BYTES)) |raw| {
        defer allocator.free(raw);
        if (validateJsonDepth(raw, MAX_JSON_DEPTH)) |_| {
            if (std.json.parseFromSlice(std.json.Value, allocator, raw, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (parsed.value.object.get("quantization")) |qval| {
                        if (qval == .object) {
                            scan = mergeQuantScan(scan, detectQuantScanFromQuantObj(qval.object));
                        }
                    }
                    scan = mergeQuantScan(scan, detectQuantScanFromQuantObj(parsed.value.object));
                }
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
        } else |_| {}
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {},
    }

    // 2. Check NeuTR packed NVFP4 sidecar directory (`<model_dir>/.neutr_nvfp4_cache`).
    const cache_path = try std.fs.path.join(allocator, &.{ model_dir, ".neutr_nvfp4_cache" });
    defer allocator.free(cache_path);
    if (isDirectoryPath(cache_path)) {
        scan = mergeQuantMethod(scan, .nvfp4);
    }

    return scan;
}

fn ggufScalarSize(vtype: u32) ?usize {
    return switch (vtype) {
        0, 1, 7 => 1, // u8, i8, bool
        2, 3 => 2, // u16, i16
        4, 5, 6 => 4, // u32, i32, f32
        10, 11, 12 => 8, // u64, i64, f64
        else => null,
    };
}

fn readLeInt(comptime T: type, buf: []const u8, pos: *usize) ?T {
    const n = @sizeOf(T);
    if (pos.* + n > buf.len) return null;
    const val = std.mem.readInt(T, buf[pos.*..][0..n], .little);
    pos.* += n;
    return val;
}

fn skipGgufValue(buf: []const u8, pos: *usize, vtype: u32) bool {
    if (ggufScalarSize(vtype)) |sz| {
        if (pos.* + sz > buf.len) return false;
        pos.* += sz;
        return true;
    }
    if (vtype == 8) {
        const slen = readLeInt(u64, buf, pos) orelse return false;
        if (slen > buf.len - pos.*) return false;
        pos.* += @intCast(slen);
        return true;
    }
    if (vtype == 9) {
        const elem_type = readLeInt(u32, buf, pos) orelse return false;
        const count = readLeInt(u64, buf, pos) orelse return false;
        if (ggufScalarSize(elem_type)) |esz| {
            const total = std.math.mul(u64, count, esz) catch return false;
            if (total > buf.len - pos.*) return false;
            pos.* += @intCast(total);
            return true;
        }
        if (elem_type == 8) {
            if (count > 256) return false; // Large string arrays (e.g. vocab) sit beyond header preview.
            var j: u64 = 0;
            while (j < count) : (j += 1) {
                const slen = readLeInt(u64, buf, pos) orelse return false;
                if (slen > buf.len - pos.*) return false;
                pos.* += @intCast(slen);
            }
            return true;
        }
    }
    return false;
}

fn detectGgufFile(
    allocator: std.mem.Allocator,
    gguf_path: []const u8,
    served_name_hint: []const u8,
) (std.mem.Allocator.Error || RegistryError)!ModelSpec {
    var file = openRegularFileNoFollow(gguf_path) catch |err| switch (err) {
        error.SymLinkLoop, error.NotRegularFile => return error.InvalidGgufHeader,
        else => return error.ModelPathNotFound,
    };
    defer file.close();

    var header_buf: [MAX_GGUF_HEADER_READ_BYTES]u8 = undefined;
    const n = file.readAll(&header_buf) catch return error.InvalidGgufHeader;
    if (n < 4 or !std.mem.eql(u8, header_buf[0..4], "GGUF")) {
        return error.InvalidGgufHeader;
    }

    var hidden_size: u32 = 0;
    var num_layers: u32 = 0;
    var vocab_size: u32 = 0;
    var max_pos: u32 = 0;
    var has_vision = false;
    var gguf_arch: ?[]const u8 = null;

    if (n >= 24) {
        var pos: usize = 4;
        const version = readLeInt(u32, header_buf[0..n], &pos) orelse 0;
        _ = readLeInt(u64, header_buf[0..n], &pos); // tensor_count
        const kv_count = readLeInt(u64, header_buf[0..n], &pos) orelse 0;

        if (version >= 2 and version <= 3) {
            const limit = @min(kv_count, MAX_GGUF_KV_SCAN);
            var i: u64 = 0;
            while (i < limit) : (i += 1) {
                const klen = readLeInt(u64, header_buf[0..n], &pos) orelse break;
                if (klen == 0 or klen > 512 or klen > n - pos) break;
                const key = header_buf[pos .. pos + @as(usize, @intCast(klen))];
                pos += @intCast(klen);
                const vtype = readLeInt(u32, header_buf[0..n], &pos) orelse break;

                if (startsWithIgnoreCase(key, "clip.vision.")) {
                    has_vision = true;
                }

                if (vtype == 8) {
                    const slen = readLeInt(u64, header_buf[0..n], &pos) orelse break;
                    if (slen > n - pos) break;
                    const sval = header_buf[pos .. pos + @as(usize, @intCast(slen))];
                    pos += @intCast(slen);
                    if (std.mem.eql(u8, key, "general.architecture") and sval.len > 0 and sval.len <= 128) {
                        gguf_arch = sval;
                    }
                } else if (vtype == 4 or vtype == 5 or vtype == 10 or vtype == 11) {
                    const uval_opt: ?u32 = switch (vtype) {
                        4 => readLeInt(u32, header_buf[0..n], &pos),
                        5 => blk: {
                            const iv = readLeInt(i32, header_buf[0..n], &pos) orelse break :blk null;
                            break :blk if (iv >= 0) @intCast(iv) else null;
                        },
                        10 => blk: {
                            const uv = readLeInt(u64, header_buf[0..n], &pos) orelse break :blk null;
                            break :blk if (uv <= std.math.maxInt(u32)) @intCast(uv) else null;
                        },
                        11 => blk: {
                            const iv = readLeInt(i64, header_buf[0..n], &pos) orelse break :blk null;
                            break :blk if (iv >= 0 and iv <= std.math.maxInt(u32)) @intCast(iv) else null;
                        },
                        else => null,
                    };
                    if (uval_opt) |uval| {
                        if (std.mem.endsWith(u8, key, ".embedding_length")) {
                            hidden_size = uval;
                        } else if (std.mem.endsWith(u8, key, ".block_count")) {
                            num_layers = uval;
                        } else if (std.mem.endsWith(u8, key, ".context_length")) {
                            max_pos = uval;
                        } else if (std.mem.endsWith(u8, key, ".vocab_size")) {
                            vocab_size = uval;
                        }
                    }
                } else if (vtype == 9 and std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
                    const saved_pos = pos;
                    _ = readLeInt(u32, header_buf[0..n], &pos) orelse break;
                    const count = readLeInt(u64, header_buf[0..n], &pos) orelse break;
                    if (vocab_size == 0 and count <= std.math.maxInt(u32)) {
                        vocab_size = @intCast(count);
                    }
                    pos = saved_pos;
                    if (!skipGgufValue(header_buf[0..n], &pos, vtype)) break;
                } else {
                    if (!skipGgufValue(header_buf[0..n], &pos, vtype)) break;
                }
            }
        }
    }

    const served_name = try deriveServedModelName(allocator, served_name_hint);
    errdefer allocator.free(served_name);

    const model_type: ?[]u8 = if (gguf_arch) |ga| try allocator.dupe(u8, ga) else try allocator.dupe(u8, "gguf");
    errdefer if (model_type) |mt| allocator.free(mt);

    return .{
        .allocator = allocator,
        .arch = .generic_gguf,
        .hidden_size = hidden_size,
        .num_hidden_layers = num_layers,
        .vocab_size = vocab_size,
        .max_position_embeddings = max_pos,
        .quant_method = .gguf,
        .is_lossy = true,
        .has_vision = has_vision,
        .is_dflash_drafter = false,
        .served_model_name = served_name,
        .model_type = model_type,
        .architecture = null,
    };
}

fn findFirstGgufInDir(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    allow_mmproj: bool,
) std.mem.Allocator.Error!?[]u8 {
    var dir = std.fs.cwd().openDir(dir_path, .{ .iterate = true }) catch return null;
    defer dir.close();

    var best_primary: ?[]u8 = null;
    defer if (best_primary) |p| allocator.free(p);
    var best_mmproj: ?[]u8 = null;
    defer if (best_mmproj) |p| allocator.free(p);

    var it = dir.iterate();
    while (it.next() catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!endsWithIgnoreCase(entry.name, ".gguf")) continue;

        const is_mmproj = startsWithIgnoreCase(entry.name, "mmproj");
        const slot = if (is_mmproj) &best_mmproj else &best_primary;
        if (slot.* == null or std.mem.lessThan(u8, entry.name, slot.*.?)) {
            const copy = try allocator.dupe(u8, entry.name);
            if (slot.*) |old| allocator.free(old);
            slot.* = copy;
        }
    }

    // Do not mistake a lone vision projector (`mmproj-*.gguf`) for a serving LLM!
    const chosen = best_primary orelse (if (allow_mmproj) best_mmproj else null) orelse return null;
    return try std.fs.path.join(allocator, &.{ dir_path, chosen });
}

/// Auto-detects model architecture and metadata from a model directory (`config.json`,
/// companion quantization manifests, or GGUF fallback) or a direct `.gguf` file path.
pub fn detectModelSpec(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) (std.mem.Allocator.Error || RegistryError)!ModelSpec {
    if (model_dir.len == 0 or hasControlOrNul(model_dir)) return error.ModelPathNotFound;
    const trimmed = trimTrailingSlashes(model_dir);

    const st = std.fs.cwd().statFile(trimmed) catch return error.ModelPathNotFound;

    // 1. Direct `.gguf` file path (llama.cpp single-file workflow).
    if (st.kind == .file) {
        if (endsWithIgnoreCase(trimmed, ".gguf")) {
            return detectGgufFile(allocator, trimmed, trimmed);
        }
        return error.ConfigNotFound;
    }
    if (st.kind != .directory) return error.ModelPathNotFound;

    // 2. Standard HuggingFace `<model_dir>/config.json`.
    const cfg_path = try std.fs.path.join(allocator, &.{ trimmed, "config.json" });
    defer allocator.free(cfg_path);

    if (readFileBounded(allocator, cfg_path, MAX_CONFIG_JSON_BYTES)) |raw| {
        defer allocator.free(raw);
        var spec = try parseConfigJson(allocator, raw, trimmed);
        errdefer spec.deinit();

        // Companion quantization manifests (`exl3_52l_manifest.json`, `layers/*.exl3`,
        // `hf_quant_config.json`, `.neutr_nvfp4_cache`) refine quantization and enforce
        // sticky `is_lossy` across all scanned configs + symlinked EXL3 packs!
        const dir_scan = try detectCompanionQuantFromDir(allocator, trimmed);
        if (dir_scan.quant != .unknown) {
            spec.quant_method = pickHigherQuant(spec.quant_method, dir_scan.quant);
        }
        spec.has_exl3_pack = spec.has_exl3_pack or dir_scan.has_exl3;
        if (dir_scan.has_exl3) {
            // Keep primary quant `.nvfp4` if native NVFP4 `.safetensors` weights coexist with
            // an optional EXL3 sidecar (`has_exl3_pack = true`), while still setting `is_lossy = true`!
            const has_native_weights = try hasNativeSafetensorsWeightsInDir(allocator, trimmed);
            if (spec.quant_method != .nvfp4 or !has_native_weights) {
                spec.quant_method = .exl3;
            }
        }
        spec.is_lossy = spec.is_lossy or dir_scan.any_lossy or spec.has_exl3_pack or spec.quant_method.isLossy();
        return spec;
    } else |err| switch (err) {
        error.ConfigNotFound => {},
        else => return err,
    }

    // 3. Fallback: directory containing `.gguf` weights without HF `config.json` (exclude lone mmproj!).
    if (try findFirstGgufInDir(allocator, trimmed, false)) |gguf_path| {
        defer allocator.free(gguf_path);
        return detectGgufFile(allocator, gguf_path, trimmed);
    }

    return error.ConfigNotFound;
}

// =============================================================================
// 2. Automatic Companion Asset Discovery
// =============================================================================

fn isRegularFileOrSymlink(path: []const u8) bool {
    return isRegularFileNoFollow(path);
}

fn isDirectoryPath(path: []const u8) bool {
    const st = std.fs.cwd().statFile(path) catch return false;
    return st.kind == .directory;
}

fn isValidDrafterDir(allocator: std.mem.Allocator, dir_path: []const u8) std.mem.Allocator.Error!bool {
    if (!isDirectoryPath(dir_path)) return false;
    const markers = [_][]const u8{
        "config.json",
        "model.safetensors",
        "model.safetensors.index.json",
    };
    for (markers) |marker| {
        const p = try std.fs.path.join(allocator, &.{ dir_path, marker });
        defer allocator.free(p);
        if (isRegularFileOrSymlink(p)) return true;
    }
    return false;
}

fn isDelimiterBoundary(c: u8) bool {
    return c == '-' or c == '_' or c == '.';
}

const DrafterCandidateScore = struct {
    is_assistant: bool,
    prefix_len: usize,
    extra_suffix_len: usize,
};

fn scoreSiblingDrafter(model_base: []const u8, cand_name: []const u8) ?DrafterCandidateScore {
    if (std.ascii.eqlIgnoreCase(model_base, cand_name)) return null;

    var is_assistant = false;
    var prefix_end: usize = 0;
    var extra_suffix_len: usize = 0;

    if (endsWithIgnoreCase(cand_name, "-assistant")) {
        is_assistant = true;
        prefix_end = cand_name.len - "-assistant".len;
        extra_suffix_len = 0;
    } else if (indexOfIgnoreCase(cand_name, "-dflash2")) |idx| {
        is_assistant = false;
        prefix_end = idx;
        extra_suffix_len = cand_name.len - (idx + "-dflash2".len);
    } else {
        return null;
    }

    // Require a meaningful shared prefix (at least 3 chars) matching `model_base` on a delimiter boundary.
    if (prefix_end < 3 or prefix_end > model_base.len) return null;
    const prefix = cand_name[0..prefix_end];
    if (!startsWithIgnoreCase(model_base, prefix)) return null;
    if (model_base.len > prefix_end and !isDelimiterBoundary(model_base[prefix_end])) {
        return null;
    }

    return .{
        .is_assistant = is_assistant,
        .prefix_len = prefix_end,
        .extra_suffix_len = extra_suffix_len,
    };
}

fn isBetterDrafter(
    cand_score: DrafterCandidateScore,
    cand_name: []const u8,
    best_score: DrafterCandidateScore,
    best_name: []const u8,
) bool {
    if (cand_score.is_assistant != best_score.is_assistant) {
        return cand_score.is_assistant;
    }
    if (cand_score.prefix_len != best_score.prefix_len) {
        return cand_score.prefix_len > best_score.prefix_len;
    }
    if (cand_score.extra_suffix_len != best_score.extra_suffix_len) {
        return cand_score.extra_suffix_len < best_score.extra_suffix_len;
    }
    return std.mem.lessThan(u8, cand_name, best_name);
}

fn discoverDflashDrafterDir(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) std.mem.Allocator.Error!?[]u8 {
    const trimmed = trimTrailingSlashes(model_dir);
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "/")) return null;

    // Priority 1 & 2: exact sibling `<model_dir>-assistant` or `<model_dir>-dflash2` variants.
    const exact_suffixes = [_][]const u8{
        "-assistant",
        "-dflash2",
        "-DFlash2",
        "-Dflash2",
    };
    for (exact_suffixes) |suf| {
        const cand = try std.fmt.allocPrint(allocator, "{s}{s}", .{ trimmed, suf });
        const valid = isValidDrafterDir(allocator, cand) catch |err| {
            allocator.free(cand);
            return err;
        };
        if (valid) return cand;
        allocator.free(cand);
    }

    // Priority 3: scan parent directory for sibling `*-assistant` or `*-dflash2*`
    // sharing a delimiter-aligned prefix with `model_dir` basename.
    const base_name = std.fs.path.basename(trimmed);
    if (base_name.len < 3 or std.mem.eql(u8, base_name, ".") or std.mem.eql(u8, base_name, "..")) {
        return null;
    }
    const parent_dir = std.fs.path.dirname(trimmed) orelse ".";

    var dir = std.fs.cwd().openDir(parent_dir, .{ .iterate = true }) catch return null;
    defer dir.close();

    var best_name: ?[]u8 = null;
    defer if (best_name) |bn| allocator.free(bn);
    var best_score: DrafterCandidateScore = .{
        .is_assistant = false,
        .prefix_len = 0,
        .extra_suffix_len = std.math.maxInt(usize),
    };

    var it = dir.iterate();
    while (it.next() catch null) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        const score = scoreSiblingDrafter(base_name, entry.name) orelse continue;

        const full_cand = try std.fs.path.join(allocator, &.{ parent_dir, entry.name });
        defer allocator.free(full_cand);
        if (!try isValidDrafterDir(allocator, full_cand)) continue;

        if (best_name == null or isBetterDrafter(score, entry.name, best_score, best_name.?)) {
            const dup = try allocator.dupe(u8, entry.name);
            if (best_name) |old| allocator.free(old);
            best_name = dup;
            best_score = score;
        }
    }

    const winner = best_name orelse return null;
    return try std.fs.path.join(allocator, &.{ parent_dir, winner });
}

fn discoverTokenizerJson(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) std.mem.Allocator.Error!?[]u8 {
    const rels = [_][]const u8{
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
    };
    for (rels) |rel| {
        const p = try std.fs.path.join(allocator, &.{ model_dir, rel });
        if (isRegularFileOrSymlink(p)) return p;
        allocator.free(p);
    }
    return null;
}

fn discoverChatTemplate(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) std.mem.Allocator.Error!?[]u8 {
    const p = try std.fs.path.join(allocator, &.{ model_dir, "chat_template.jinja" });
    if (isRegularFileOrSymlink(p)) return p;
    allocator.free(p);
    return null;
}

const ArchLibConfig = struct {
    env_vars: []const []const u8,
    stems: []const []const u8,
    subdir: ?[]const u8,
    engine_subdir: ?[]const u8,
};

fn archLibConfig(arch: ArchKind) ?ArchLibConfig {
    return switch (arch) {
        .muse_glimmer => .{
            .env_vars = &.{"STRATA_GLIMMER_LIB"},
            .stems = &.{ "libstrata_glimmer_cuda", "libstrata_glimmer_hip" },
            .subdir = "glimmer",
            .engine_subdir = "engines/glimmer",
        },
        .qwen4_moe => .{
            .env_vars = &.{ "STRATA_QWEN4_LIB", "STRATA_LIB" },
            .stems = &.{
                "libstrata_qwen38_cuda", // canonical primary Qwen CUDA library
                "libstrata_qwen4_cuda", // legacy backward-compat fallback only
                "libstrata_qwen38_hip", // canonical primary Qwen HIP library
                "libstrata_qwen4_hip", // legacy backward-compat fallback only
            },
            .subdir = null,
            .engine_subdir = "engines/qwen",
        },
        .deepseek_v4 => .{
            .env_vars = &.{"STRATA_DEEPSEEK_LIB"},
            .stems = &.{
                "libstrata_deepseek_v4_cuda",
                "libstrata_deepseek_v4_hip",
                "libstrata_qwen38_cuda", // canonical shared Qwen CUDA fallback
                "libstrata_qwen4_cuda", // legacy backward-compat fallback only
            },
            .subdir = "deepseek",
            .engine_subdir = "engines/qwen",
        },
        .generic_gguf, .unknown => null,
    };
}

fn probeLibUnderRoot(
    allocator: std.mem.Allocator,
    root: []const u8,
    subdir: ?[]const u8,
    engine_subdir: ?[]const u8,
    filename: []const u8,
) std.mem.Allocator.Error!?[]u8 {
    {
        const inst_p = try std.fs.path.resolve(allocator, &.{ root, "lib", "neutr", filename });
        if (isRegularFileOrSymlink(inst_p)) return inst_p;
        allocator.free(inst_p);
    }
    if (engine_subdir) |esd| {
        const eng_p = try std.fs.path.resolve(allocator, &.{ root, esd, filename });
        if (isRegularFileOrSymlink(eng_p)) return eng_p;
        allocator.free(eng_p);
    }
    if (subdir) |sd| {
        const sub_p = try std.fs.path.resolve(allocator, &.{ root, sd, filename });
        if (isRegularFileOrSymlink(sub_p)) return sub_p;
        allocator.free(sub_p);
    }
    const direct_p = try std.fs.path.resolve(allocator, &.{ root, filename });
    if (isRegularFileOrSymlink(direct_p)) return direct_p;
    allocator.free(direct_p);
    return null;
}

fn discoverEngineLib(
    allocator: std.mem.Allocator,
    arch: ArchKind,
    opts: DiscoveryOptions,
) std.mem.Allocator.Error!?[]u8 {
    const cfg = archLibConfig(arch) orelse return null;
    const ext = if (builtin.os.tag == .macos) ".dylib" else ".so";

    // 1. Explicit search roots first (isolated test roots / custom install prefixes).
    for (cfg.stems) |stem| {
        const fname = try std.fmt.allocPrint(allocator, "{s}{s}", .{ stem, ext });
        defer allocator.free(fname);
        for (opts.search_roots) |root| {
            if (try probeLibUnderRoot(allocator, root, cfg.subdir, cfg.engine_subdir, fname)) |found| {
                return found;
            }
        }
    }
    if (opts.only_search_roots) return null;

    // 2. Architecture-specific environment overrides.
    for (cfg.env_vars) |ev| {
        if (std.posix.getenv(ev)) |val| {
            if (val.len > 0 and !hasControlOrNul(val) and isRegularFileOrSymlink(val)) {
                return try allocator.dupe(u8, val);
            }
        }
    }

    // 3. Relative to running executable ONLY (max 3 parent hops: exe_dir, zig-out,
    //    zig, repository root). Never probe untrusted CWD or arbitrary 4x `..` parent
    //    directories unless explicit `opts.allow_cwd_search` dev opt-in is set.
    const exe_dir_opt: ?[]u8 = std.fs.selfExeDirPathAlloc(allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    defer if (exe_dir_opt) |ed| allocator.free(ed);

    const cwd_path_opt: ?[]u8 = if (opts.allow_cwd_search)
        (std.fs.cwd().realpathAlloc(allocator, ".") catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        })
    else
        null;
    defer if (cwd_path_opt) |cw| allocator.free(cw);

    const exe_rel_levels = [_][]const u8{
        ".",
        "..",
        "../..",
        "../../..",
    };
    const cwd_rel_levels = [_][]const u8{
        ".",
        "..",
    };

    for (cfg.stems) |stem| {
        const fname = try std.fmt.allocPrint(allocator, "{s}{s}", .{ stem, ext });
        defer allocator.free(fname);

        if (exe_dir_opt) |exe_dir| {
            for (exe_rel_levels) |rel| {
                const base_root = try std.fs.path.resolve(allocator, &.{ exe_dir, rel });
                defer allocator.free(base_root);
                if (try probeLibUnderRoot(allocator, base_root, cfg.subdir, cfg.engine_subdir, fname)) |found| {
                    return found;
                }
            }
        }

        // System-wide installed library locations (e.g. /usr/local/lib/neutr/<lib>).
        for ([_][]const u8{ "/usr/local/lib/neutr", "/usr/lib/neutr" }) |sys_dir| {
            const sys_p = try std.fs.path.join(allocator, &.{ sys_dir, fname });
            if (isRegularFileOrSymlink(sys_p)) return sys_p;
            allocator.free(sys_p);
        }

        if (cwd_path_opt) |cwd_path| {
            for (cwd_rel_levels) |rel| {
                const base_root = try std.fs.path.resolve(allocator, &.{ cwd_path, rel });
                defer allocator.free(base_root);
                if (try probeLibUnderRoot(allocator, base_root, cfg.subdir, cfg.engine_subdir, fname)) |found| {
                    return found;
                }
            }
        }
    }

    return null;
}

fn isValidSplinesDir(allocator: std.mem.Allocator, dir_path: []const u8) std.mem.Allocator.Error!bool {
    if (!isDirectoryPath(dir_path)) return false;

    // Canonical NeuTR spline bundle probe (matches `splines.zig`).
    const canonical = try std.fs.path.join(allocator, &.{ dir_path, "frozen_splines-hybrid27.npz" });
    defer allocator.free(canonical);
    if (isRegularFileOrSymlink(canonical)) return true;

    // Dedicated `splines/` directory containing any `.npz` table.
    const base = std.fs.path.basename(trimTrailingSlashes(dir_path));
    if (std.ascii.eqlIgnoreCase(base, "splines")) {
        var dir = std.fs.cwd().openDir(dir_path, .{ .iterate = true }) catch return false;
        defer dir.close();
        var it = dir.iterate();
        while (it.next() catch null) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (endsWithIgnoreCase(entry.name, ".npz")) return true;
        }
    }
    return false;
}

fn probeSplinesUnderRoot(allocator: std.mem.Allocator, root: []const u8) std.mem.Allocator.Error!?[]u8 {
    {
        const share_sub = try std.fs.path.resolve(allocator, &.{ root, "share", "neutr", "splines" });
        const valid = isValidSplinesDir(allocator, share_sub) catch |err| {
            allocator.free(share_sub);
            return err;
        };
        if (valid) return share_sub;
        allocator.free(share_sub);
    }

    {
        const sub = try std.fs.path.resolve(allocator, &.{ root, "splines" });
        const valid = isValidSplinesDir(allocator, sub) catch |err| {
            allocator.free(sub);
            return err;
        };
        if (valid) return sub;
        allocator.free(sub);
    }

    {
        const direct = try std.fs.path.resolve(allocator, &.{root});
        const valid = isValidSplinesDir(allocator, direct) catch |err| {
            allocator.free(direct);
            return err;
        };
        if (valid) return direct;
        allocator.free(direct);
    }
    return null;
}

fn discoverSplinesDir(
    allocator: std.mem.Allocator,
    opts: DiscoveryOptions,
) std.mem.Allocator.Error!?[]u8 {
    for (opts.search_roots) |root| {
        if (try probeSplinesUnderRoot(allocator, root)) |found| return found;
    }
    if (opts.only_search_roots) return null;

    if (std.posix.getenv("NEUTR_SPLINES_DIR")) |env_dir| {
        if (env_dir.len > 0 and !hasControlOrNul(env_dir) and try isValidSplinesDir(allocator, env_dir)) {
            return try allocator.dupe(u8, trimTrailingSlashes(env_dir));
        }
    }

    const exe_dir_opt: ?[]u8 = std.fs.selfExeDirPathAlloc(allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    defer if (exe_dir_opt) |ed| allocator.free(ed);

    // Gate CWD splines probing on `opts.allow_cwd_search` (matching `discoverEngineLib`).
    const cwd_path_opt: ?[]u8 = if (opts.allow_cwd_search)
        (std.fs.cwd().realpathAlloc(allocator, ".") catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        })
    else
        null;
    defer if (cwd_path_opt) |cw| allocator.free(cw);

    const rel_cands = [_][]const u8{
        "../share/neutr/splines",
        ".",
        "splines",
        "..",
        "../splines",
        "../..",
        "../../splines",
        "../../..",
        "../../../splines",
        "../../../..",
    };

    if (exe_dir_opt) |exe_dir| {
        for (rel_cands) |rel| {
            const cand = try std.fs.path.resolve(allocator, &.{ exe_dir, rel });
            defer allocator.free(cand);
            if (try probeSplinesUnderRoot(allocator, cand)) |found| return found;
        }
    }

    // System-wide installed spline directories
    for ([_][]const u8{ "/usr/local/share/neutr/splines", "/usr/share/neutr/splines" }) |sys_dir| {
        if (try isValidSplinesDir(allocator, sys_dir)) {
            return try allocator.dupe(u8, sys_dir);
        }
    }

    if (cwd_path_opt) |cwd_path| {
        for (rel_cands) |rel| {
            const cand = try std.fs.path.resolve(allocator, &.{ cwd_path, rel });
            defer allocator.free(cand);
            if (try probeSplinesUnderRoot(allocator, cand)) |found| return found;
        }
    }

    if (std.posix.getenv("HOME")) |home| {
        if (home.len > 0 and !hasControlOrNul(home)) {
            const home_cand = try std.fs.path.join(allocator, &.{ home, ".local", "share", "neutr", "splines" });
            const valid = isValidSplinesDir(allocator, home_cand) catch |err| {
                allocator.free(home_cand);
                return err;
            };
            if (valid) return home_cand;
            allocator.free(home_cand);
        }
    }

    return null;
}

/// Discovers model spec and all companion launch assets (`tokenizer.json`,
/// paired DFlash-2 drafter, matching CUDA/HIP engine `.so`, `splines` directory,
/// and `chat_template.jinja`) with zero manual configuration.
pub fn discoverLaunchAssets(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
) (std.mem.Allocator.Error || RegistryError)!LaunchAssets {
    return discoverLaunchAssetsWithOptions(allocator, model_dir, .{});
}

pub fn discoverLaunchAssetsWithOptions(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    opts: DiscoveryOptions,
) (std.mem.Allocator.Error || RegistryError)!LaunchAssets {
    var spec = try detectModelSpec(allocator, model_dir);
    errdefer spec.deinit();

    const trimmed = trimTrailingSlashes(model_dir);
    const owned_model_dir = try allocator.dupe(u8, trimmed);
    errdefer allocator.free(owned_model_dir);

    const is_dir = isDirectoryPath(trimmed);

    const tokenizer_json: ?[]u8 = if (is_dir)
        try discoverTokenizerJson(allocator, trimmed)
    else
        null;
    errdefer if (tokenizer_json) |p| allocator.free(p);

    const chat_template_path: ?[]u8 = if (is_dir)
        try discoverChatTemplate(allocator, trimmed)
    else
        null;
    errdefer if (chat_template_path) |p| allocator.free(p);

    const dflash_dir: ?[]u8 = if (is_dir and !spec.is_dflash_drafter and spec.arch != .generic_gguf)
        try discoverDflashDrafterDir(allocator, trimmed)
    else
        null;
    errdefer if (dflash_dir) |p| allocator.free(p);

    const engine_lib_path = try discoverEngineLib(allocator, spec.arch, opts);
    errdefer if (engine_lib_path) |p| allocator.free(p);

    const splines_dir = try discoverSplinesDir(allocator, opts);
    errdefer if (splines_dir) |p| allocator.free(p);

    return .{
        .allocator = allocator,
        .spec = spec,
        .model_dir = owned_model_dir,
        .tokenizer_json = tokenizer_json,
        .dflash_dir = dflash_dir,
        .engine_lib_path = engine_lib_path,
        .splines_dir = splines_dir,
        .chat_template_path = chat_template_path,
        .expected_engine_lib = spec.arch.defaultLibFileName(),
    };
}

// =============================================================================
// 3. 1-Command HuggingFace Repo Resolver (Zero Shell Interpolation)
// =============================================================================

fn isValidHfSegment(seg: []const u8) bool {
    if (seg.len == 0 or seg.len > MAX_HF_SEGMENT_LEN) return false;
    // Reject leading '-' (CLI flag injection) and leading/trailing '.' (dotfile/traversal).
    if (seg[0] == '-' or seg[0] == '.' or seg[seg.len - 1] == '.') return false;
    if (std.mem.indexOf(u8, seg, "..") != null) return false;
    for (seg) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

/// Strictly validates a HuggingFace Hub repository ID (`[A-Za-z0-9._-]+/[A-Za-z0-9._-]+`).
/// Rejects `..`, leading `-`, leading/trailing `.`, extra slashes, whitespace,
/// control characters, non-ASCII bytes, and all shell metacharacters.
pub fn validateHfRepoId(raw: []const u8) error{InvalidHfRepoId}!HfRepoParts {
    if (raw.len == 0 or raw.len > MAX_HF_REPO_ID_LEN) return error.InvalidHfRepoId;
    const slash = std.mem.indexOfScalar(u8, raw, '/') orelse return error.InvalidHfRepoId;
    const org = raw[0..slash];
    const repo = raw[slash + 1 ..];
    // Reject extra slashes (e.g. `a/b/c` or `org/repo/`).
    if (std.mem.indexOfScalar(u8, repo, '/') != null) return error.InvalidHfRepoId;
    if (!isValidHfSegment(org) or !isValidHfSegment(repo)) return error.InvalidHfRepoId;
    return .{ .org = org, .repo = repo };
}

fn isExplicitLocalPath(spec: []const u8) bool {
    if (spec.len == 0) return false;
    if (spec[0] == '/') return true;
    if (std.mem.eql(u8, spec, ".") or std.mem.eql(u8, spec, "..") or std.mem.eql(u8, spec, "~")) {
        return true;
    }
    if (std.mem.startsWith(u8, spec, "./") or
        std.mem.startsWith(u8, spec, "../") or
        std.mem.startsWith(u8, spec, "~/"))
    {
        return true;
    }
    if (std.mem.indexOfScalar(u8, spec, '\\') != null) return true;
    if (endsWithIgnoreCase(spec, ".gguf") and std.mem.indexOfScalar(u8, spec, '/') == null) {
        return true;
    }
    return false;
}

fn pathExistsOnDisk(path: []const u8) bool {
    if (path.len == 0 or hasControlOrNul(path)) return false;
    _ = std.fs.cwd().statFile(path) catch return false;
    return true;
}

fn isPopulatedModelCacheDir(allocator: std.mem.Allocator, dir_path: []const u8) std.mem.Allocator.Error!bool {
    if (!isDirectoryPath(dir_path)) return false;

    // 1. Explicit completion marker written after verified download finishes.
    const complete_marker = try std.fs.path.join(allocator, &.{ dir_path, ".neutr_complete" });
    defer allocator.free(complete_marker);
    if (isRegularFileNoFollow(complete_marker)) return true;

    // 2. Otherwise require `config.json` AND >= 1 non-empty `.safetensors` or `.gguf`
    //    weight file (so interrupted downloads that stopped after config.json are rejected).
    const cfg = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
    defer allocator.free(cfg);
    if (!isRegularFileWithMinSize(cfg, 2)) return false;

    var dir = std.fs.cwd().openDir(dir_path, .{ .iterate = true }) catch return false;
    defer dir.close();
    var it = dir.iterate();
    while (it.next() catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!endsWithIgnoreCase(entry.name, ".safetensors") and !endsWithIgnoreCase(entry.name, ".gguf")) {
            continue;
        }
        const weight_path = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
        defer allocator.free(weight_path);
        if (isRegularFileWithMinSize(weight_path, 1)) return true;
    }
    return false;
}

fn isExecutableInPath(allocator: std.mem.Allocator, bin_name: []const u8) std.mem.Allocator.Error!bool {
    const path_env = std.posix.getenv("PATH") orelse return false;
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir_entry| {
        if (dir_entry.len == 0 or hasControlOrNul(dir_entry)) continue;
        const cand = try std.fs.path.join(allocator, &.{ dir_entry, bin_name });
        defer allocator.free(cand);
        const st = std.fs.cwd().statFile(cand) catch continue;
        if (st.kind == .file and (st.mode & 0o111) != 0) return true;
    }
    return false;
}

fn selectHfCliBin(
    allocator: std.mem.Allocator,
    override: ?[]const u8,
) (std.mem.Allocator.Error || RegistryError)![]const u8 {
    if (override) |bin| {
        if (bin.len == 0 or hasControlOrNul(bin)) return error.InvalidModelSpec;
        for (bin) |c| {
            if (std.ascii.isWhitespace(c)) return error.InvalidModelSpec;
        }
        return bin;
    }
    if (try isExecutableInPath(allocator, "hf")) return "hf";
    if (try isExecutableInPath(allocator, "huggingface-cli")) return "huggingface-cli";
    return "hf";
}

fn resolveCacheRoot(
    allocator: std.mem.Allocator,
    opts: ResolveOptions,
) (std.mem.Allocator.Error || RegistryError)![]u8 {
    if (opts.cache_root_override) |cr| {
        if (cr.len > 0) {
            if (hasControlOrNul(cr)) return error.CacheDirUnavailable;
            return try allocator.dupe(u8, trimTrailingSlashes(cr));
        }
    }
    if (std.posix.getenv("NEUTR_MODEL_CACHE")) |env_cache| {
        if (env_cache.len > 0) {
            if (hasControlOrNul(env_cache)) return error.CacheDirUnavailable;
            return try allocator.dupe(u8, trimTrailingSlashes(env_cache));
        }
    }
    const home = opts.home_override orelse std.posix.getenv("HOME") orelse return error.CacheDirUnavailable;
    if (home.len == 0 or hasControlOrNul(home)) return error.CacheDirUnavailable;
    return try std.fs.path.join(allocator, &.{ trimTrailingSlashes(home), ".cache", "neutr", "models" });
}

fn buildDownloadArgv(
    allocator: std.mem.Allocator,
    cli_bin: []const u8,
    repo_id: []const u8,
    local_dir: []const u8,
) std.mem.Allocator.Error![][]u8 {
    // Pure argv vector suitable for `std.process.Child.init(argv, allocator)` -- ZERO shell!
    const raw_args = [_][]const u8{
        cli_bin,
        "download",
        repo_id,
        "--repo-type",
        "model",
        "--local-dir",
        local_dir,
    };
    const out = try allocator.alloc([]u8, raw_args.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |s| allocator.free(s);
        allocator.free(out);
    }
    for (raw_args, 0..) |arg, idx| {
        out[idx] = try allocator.dupe(u8, arg);
        built += 1;
    }
    return out;
}

/// Resolves `--model <spec>` into either a local filesystem path or a strictly
/// validated HuggingFace Hub repository plan with cache path and argv-only
/// download commands (for both base repo and optional `-assistant` drafter).
pub fn resolveHfModelSpec(
    allocator: std.mem.Allocator,
    spec: []const u8,
) (std.mem.Allocator.Error || RegistryError)!HfModelResolution {
    return resolveHfModelSpecWithOptions(allocator, spec, .{});
}

pub fn resolveHfModelSpecWithOptions(
    allocator: std.mem.Allocator,
    spec: []const u8,
    opts: ResolveOptions,
) (std.mem.Allocator.Error || RegistryError)!HfModelResolution {
    if (spec.len == 0 or hasControlOrNul(spec)) return error.InvalidModelSpec;

    const has_hf_uri = std.mem.startsWith(u8, spec, "hf://");
    const hf_spec_raw: []const u8 = if (has_hf_uri) spec["hf://".len..] else spec;

    // A3Z-P1-5: Strict disambiguation when caller specifies `--hf-repo` vs `--model-dir`:
    //   - `--hf-repo`: reject local filesystem paths; ALWAYS resolve strictly as HF `org/repo`.
    //   - `--model-dir`: unless prefixed with `hf://`, ALWAYS treat as local path and fail with
    //     `error.ModelPathNotFound` if it does not exist (never silently download a typoed path!).
    if (opts.spec_from_hf_flag) {
        if (!has_hf_uri and isExplicitLocalPath(spec)) return error.InvalidHfRepoId;
    } else if (opts.spec_from_model_dir_flag and !has_hf_uri) {
        const local_path: []u8 = if (std.mem.startsWith(u8, spec, "~/")) blk: {
            const home = opts.home_override orelse std.posix.getenv("HOME") orelse return error.CacheDirUnavailable;
            if (home.len == 0 or hasControlOrNul(home)) return error.CacheDirUnavailable;
            break :blk try std.fs.path.join(allocator, &.{ trimTrailingSlashes(home), spec[2..] });
        } else if (std.mem.eql(u8, spec, "~")) blk: {
            const home = opts.home_override orelse std.posix.getenv("HOME") orelse return error.CacheDirUnavailable;
            if (home.len == 0 or hasControlOrNul(home)) return error.CacheDirUnavailable;
            break :blk try allocator.dupe(u8, trimTrailingSlashes(home));
        } else try allocator.dupe(u8, trimTrailingSlashes(spec));
        errdefer allocator.free(local_path);

        if (!pathExistsOnDisk(local_path)) {
            return error.ModelPathNotFound;
        }
        return .{
            .allocator = allocator,
            .source = .local_path,
            .local_dir = local_path,
            .exists_locally = true,
            .needs_download = false,
        };
    } else if (!has_hf_uri and (isExplicitLocalPath(spec) or pathExistsOnDisk(spec))) {
        // 1. Local filesystem path (explicit path prefix, `.gguf` file, or already on disk).
        const local_path: []u8 = if (std.mem.startsWith(u8, spec, "~/")) blk: {
            const home = opts.home_override orelse std.posix.getenv("HOME") orelse return error.CacheDirUnavailable;
            if (home.len == 0 or hasControlOrNul(home)) return error.CacheDirUnavailable;
            break :blk try std.fs.path.join(allocator, &.{ trimTrailingSlashes(home), spec[2..] });
        } else if (std.mem.eql(u8, spec, "~")) blk: {
            const home = opts.home_override orelse std.posix.getenv("HOME") orelse return error.CacheDirUnavailable;
            if (home.len == 0 or hasControlOrNul(home)) return error.CacheDirUnavailable;
            break :blk try allocator.dupe(u8, trimTrailingSlashes(home));
        } else try allocator.dupe(u8, trimTrailingSlashes(spec));
        errdefer allocator.free(local_path);

        const exists = pathExistsOnDisk(local_path);
        return .{
            .allocator = allocator,
            .source = .local_path,
            .local_dir = local_path,
            .exists_locally = exists,
            .needs_download = false,
        };
    }

    // 2. HuggingFace Hub `org/repo` specification (strict validation).
    const parts = try validateHfRepoId(hf_spec_raw);
    const cache_root = try resolveCacheRoot(allocator, opts);
    defer allocator.free(cache_root);

    const cli_bin = try selectHfCliBin(allocator, opts.cli_bin_override);

    const repo_id = try allocator.dupe(u8, hf_spec_raw);
    errdefer allocator.free(repo_id);
    const org_owned = try allocator.dupe(u8, parts.org);
    errdefer allocator.free(org_owned);
    const repo_owned = try allocator.dupe(u8, parts.repo);
    errdefer allocator.free(repo_owned);

    // Nested `<cache>/<org>/<repo>` eliminates flat `a/b__c` == `a__b/c` collisions.
    const local_dir = try std.fs.path.join(allocator, &.{ cache_root, parts.org, parts.repo });
    errdefer allocator.free(local_dir);

    const exists_locally = try isPopulatedModelCacheDir(allocator, local_dir);
    const download_argv = try buildDownloadArgv(allocator, cli_bin, repo_id, local_dir);
    errdefer freeArgv(allocator, download_argv);

    var drafter_repo_id: ?[]u8 = null;
    errdefer if (drafter_repo_id) |s| allocator.free(s);
    var drafter_local_dir: ?[]u8 = null;
    errdefer if (drafter_local_dir) |s| allocator.free(s);
    var drafter_exists_locally = false;
    var drafter_download_argv: ?[][]u8 = null;
    errdefer freeArgv(allocator, drafter_download_argv);

    const already_drafter = endsWithIgnoreCase(parts.repo, "-assistant") or
        endsWithIgnoreCase(parts.repo, "-dflash2");
    if (opts.include_drafter_plan and !already_drafter) {
        const cand_drafter_repo = try std.fmt.allocPrint(allocator, "{s}/{s}-assistant", .{ parts.org, parts.repo });
        if (validateHfRepoId(cand_drafter_repo)) |_| {
            drafter_repo_id = cand_drafter_repo;
            const d_repo_name = try std.fmt.allocPrint(allocator, "{s}-assistant", .{parts.repo});
            defer allocator.free(d_repo_name);
            drafter_local_dir = try std.fs.path.join(allocator, &.{ cache_root, parts.org, d_repo_name });
            drafter_exists_locally = try isPopulatedModelCacheDir(allocator, drafter_local_dir.?);
            drafter_download_argv = try buildDownloadArgv(allocator, cli_bin, drafter_repo_id.?, drafter_local_dir.?);
        } else |_| {
            allocator.free(cand_drafter_repo);
        }
    }

    return .{
        .allocator = allocator,
        .source = .hf_repo,
        .repo_id = repo_id,
        .org = org_owned,
        .repo = repo_owned,
        .local_dir = local_dir,
        .exists_locally = exists_locally,
        .needs_download = !exists_locally,
        .download_argv = download_argv,
        .drafter_repo_id = drafter_repo_id,
        .drafter_local_dir = drafter_local_dir,
        .drafter_exists_locally = drafter_exists_locally,
        .drafter_download_argv = drafter_download_argv,
    };
}

// =============================================================================
// Unit Tests (CPU-Only, Zero Leaks, Real Fleet + Synthetic + Security + OOM)
// =============================================================================

fn writeSyntheticFile(dir: std.fs.Dir, rel_path: []const u8, content: []const u8) !void {
    if (std.fs.path.dirname(rel_path)) |parent| {
        try dir.makePath(parent);
    }
    var f = try dir.createFile(rel_path, .{});
    defer f.close();
    try f.writeAll(content);
}

fn writeMinimalGgufHeader(
    dir: std.fs.Dir,
    rel_path: []const u8,
    arch_name: []const u8,
    hidden_size: u32,
    num_layers: u32,
    context_len: u32,
    vocab_size: u32,
) !void {
    if (std.fs.path.dirname(rel_path)) |parent| {
        try dir.makePath(parent);
    }
    var buf = std.ArrayList(u8).init(std.testing.allocator);
    defer buf.deinit();
    const w = buf.writer();

    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little); // version
    try w.writeInt(u64, 1, .little); // tensor_count
    try w.writeInt(u64, 5, .little); // kv_count

    const kv_str = struct {
        fn write(writer: anytype, k: []const u8, v: []const u8) !void {
            try writer.writeInt(u64, k.len, .little);
            try writer.writeAll(k);
            try writer.writeInt(u32, 8, .little); // string
            try writer.writeInt(u64, v.len, .little);
            try writer.writeAll(v);
        }
    }.write;
    const kv_u32 = struct {
        fn write(writer: anytype, k: []const u8, v: u32) !void {
            try writer.writeInt(u64, k.len, .little);
            try writer.writeAll(k);
            try writer.writeInt(u32, 4, .little); // u32
            try writer.writeInt(u32, v, .little);
        }
    }.write;

    try kv_str(w, "general.architecture", arch_name);

    var kbuf: [128]u8 = undefined;
    try kv_u32(w, try std.fmt.bufPrint(&kbuf, "{s}.embedding_length", .{arch_name}), hidden_size);
    try kv_u32(w, try std.fmt.bufPrint(&kbuf, "{s}.block_count", .{arch_name}), num_layers);
    try kv_u32(w, try std.fmt.bufPrint(&kbuf, "{s}.context_length", .{arch_name}), context_len);
    try kv_u32(w, try std.fmt.bufPrint(&kbuf, "{s}.vocab_size", .{arch_name}), vocab_size);

    var f = try dir.createFile(rel_path, .{});
    defer f.close();
    try f.writeAll(buf.items);
}

test "real Muse-Glimmer-1.5-30B-NVFP4 auto-detection and companion asset discovery" {
    const allocator = std.testing.allocator;
    const glimmer_dir = std.posix.getenv("NEUTR_GLIMMER_DIR") orelse return;
    std.fs.cwd().access(glimmer_dir, .{}) catch return;

    var spec = try detectModelSpec(allocator, glimmer_dir);
    defer spec.deinit();

    try std.testing.expectEqual(ArchKind.muse_glimmer, spec.arch);
    try std.testing.expectEqual(@as(u32, 6656), spec.hidden_size);
    try std.testing.expectEqual(@as(u32, 52), spec.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 202048), spec.vocab_size);
    try std.testing.expectEqual(@as(u32, 1048576), spec.max_position_embeddings);
    try std.testing.expectEqual(QuantMethod.nvfp4, spec.quant_method);
    try std.testing.expect(!spec.is_lossy);
    try std.testing.expect(spec.has_vision);
    try std.testing.expect(!spec.is_dflash_drafter);
    try std.testing.expectEqualStrings("Muse-Glimmer-1.5-30B-NVFP4", spec.served_model_name);
    try std.testing.expectEqualStrings("glimmer", spec.arch.cliName());

    // Trailing slash must yield identical served_model_name and companion discovery.
    var assets = try discoverLaunchAssets(allocator, glimmer_dir);
    defer assets.deinit();

    try std.testing.expectEqual(ArchKind.muse_glimmer, assets.spec.arch);
    try std.testing.expect(!assets.spec.is_lossy);
    try std.testing.expectEqualStrings("Muse-Glimmer-1.5-30B-NVFP4", assets.spec.served_model_name);
    try std.testing.expect(assets.tokenizer_json != null);
    try std.testing.expect(std.mem.endsWith(u8, assets.tokenizer_json.?, "/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json"));
    try std.testing.expect(assets.dflash_dir != null);
    try std.testing.expect(std.mem.endsWith(u8, assets.dflash_dir.?, "/Muse-Glimmer-1.5-30B-NVFP4-assistant"));
    try std.testing.expect(assets.chat_template_path != null);
    try std.testing.expect(std.mem.endsWith(u8, assets.chat_template_path.?, "/chat_template.jinja"));
    try std.testing.expect(assets.splines_dir != null);

    // Explicit dev opt-in (`allow_cwd_search = true`) locates `../glimmer/libstrata_glimmer_cuda.so`.
    var dev_assets = try discoverLaunchAssetsWithOptions(
        allocator,
        glimmer_dir,
        .{ .allow_cwd_search = true },
    );
    defer dev_assets.deinit();
    try std.testing.expect(dev_assets.engine_lib_path != null);
    try std.testing.expect(std.mem.endsWith(u8, dev_assets.engine_lib_path.?, "libstrata_glimmer_cuda.so"));
}

test "optional local model fleet auto-detection via NEUTR_MODELS_ROOT" {
    const allocator = std.testing.allocator;
    const root = std.posix.getenv("NEUTR_MODELS_ROOT") orelse return;
    const qwen_dir = try std.fmt.allocPrint(allocator, "{s}/Qwen4-35B-A3B-NVFP4", .{root});
    defer allocator.free(qwen_dir);
    if (std.fs.cwd().access(qwen_dir, .{})) |_| {
        var spec = try detectModelSpec(allocator, qwen_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.qwen4_moe, spec.arch);
    } else |_| {}
}

test "synthetic qwen4, qwen3_moe, deepseek_v4, unknown, and GGUF detection" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(root);

    // 1. Qwen4 MoE (FP8)
    try writeSyntheticFile(tmp.dir, "Qwen4-Next-FP8/config.json",
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "quantization_config": {"quant_method": "fp8"},
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "hidden_size": 4096,
        \\    "num_hidden_layers": 48,
        \\    "vocab_size": 248320,
        \\    "max_position_embeddings": 1048576
        \\  }
        \\}
    );
    const q4_dir = try std.fs.path.join(allocator, &.{ root, "Qwen4-Next-FP8" });
    defer allocator.free(q4_dir);
    {
        var spec = try detectModelSpec(allocator, q4_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.qwen4_moe, spec.arch);
        try std.testing.expectEqual(@as(u32, 4096), spec.hidden_size);
        try std.testing.expectEqual(@as(u32, 48), spec.num_hidden_layers);
        try std.testing.expectEqual(@as(u32, 248320), spec.vocab_size);
        try std.testing.expectEqual(@as(u32, 1048576), spec.max_position_embeddings);
        try std.testing.expectEqual(QuantMethod.fp8, spec.quant_method);
        try std.testing.expect(!spec.has_vision);
        try std.testing.expectEqualStrings("Qwen4-Next-FP8", spec.served_model_name);
    }

    // 2. Qwen3 MoE (BF16 text-only)
    try writeSyntheticFile(tmp.dir, "Qwen3-30B-A3B/config.json",
        \\{
        \\  "model_type": "qwen3_moe",
        \\  "architectures": ["Qwen3MoeForCausalLM"],
        \\  "hidden_size": 2048,
        \\  "num_hidden_layers": 48,
        \\  "vocab_size": 151936,
        \\  "max_position_embeddings": 131072,
        \\  "torch_dtype": "bfloat16"
        \\}
    );
    const q3_dir = try std.fs.path.join(allocator, &.{ root, "Qwen3-30B-A3B" });
    defer allocator.free(q3_dir);
    {
        var spec = try detectModelSpec(allocator, q3_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.qwen4_moe, spec.arch);
        try std.testing.expectEqual(QuantMethod.bf16, spec.quant_method);
        try std.testing.expectEqual(@as(u32, 131072), spec.max_position_embeddings);
    }

    // 3. DeepSeek-V4 (NVFP4 mixed precision)
    try writeSyntheticFile(tmp.dir, "DeepSeek-V4-NVFP4/config.json",
        \\{
        \\  "model_type": "deepseek_v4",
        \\  "architectures": ["DeepseekV4ForCausalLM"],
        \\  "hidden_size": 7168,
        \\  "num_hidden_layers": 61,
        \\  "vocab_size": 129280,
        \\  "max_position_embeddings": 163840,
        \\  "quantization_config": {
        \\    "quant_method": "fp8",
        \\    "quant_algo": "MIXED_PRECISION",
        \\    "moe_quant_algo": "NVFP4"
        \\  }
        \\}
    );
    const ds_dir = try std.fs.path.join(allocator, &.{ root, "DeepSeek-V4-NVFP4" });
    defer allocator.free(ds_dir);
    {
        var spec = try detectModelSpec(allocator, ds_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.deepseek_v4, spec.arch);
        try std.testing.expectEqual(@as(u32, 7168), spec.hidden_size);
        try std.testing.expectEqual(@as(u32, 61), spec.num_hidden_layers);
        try std.testing.expectEqual(@as(u32, 129280), spec.vocab_size);
        try std.testing.expectEqual(QuantMethod.nvfp4, spec.quant_method);
    }

    // 5. Generic GGUF (both direct file and directory without config.json)
    try writeMinimalGgufHeader(tmp.dir, "gguf-pack/Llama-3.3-8B-Q4_K_M.gguf", "llama", 4096, 32, 131072, 128256);
    const gguf_file = try std.fs.path.join(allocator, &.{ root, "gguf-pack", "Llama-3.3-8B-Q4_K_M.gguf" });
    defer allocator.free(gguf_file);
    {
        var spec = try detectModelSpec(allocator, gguf_file);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.generic_gguf, spec.arch);
        try std.testing.expectEqual(QuantMethod.gguf, spec.quant_method);
        try std.testing.expectEqual(@as(u32, 4096), spec.hidden_size);
        try std.testing.expectEqual(@as(u32, 32), spec.num_hidden_layers);
        try std.testing.expectEqual(@as(u32, 131072), spec.max_position_embeddings);
        try std.testing.expectEqual(@as(u32, 128256), spec.vocab_size);
        try std.testing.expectEqualStrings("Llama-3.3-8B-Q4_K_M", spec.served_model_name);
        try std.testing.expectEqualStrings("llama", spec.model_type.?);
    }
    const gguf_dir = try std.fs.path.join(allocator, &.{ root, "gguf-pack" });
    defer allocator.free(gguf_dir);
    {
        var spec = try detectModelSpec(allocator, gguf_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.generic_gguf, spec.arch);
        try std.testing.expectEqual(QuantMethod.gguf, spec.quant_method);
        try std.testing.expectEqualStrings("gguf-pack", spec.served_model_name);
    }

    // 6. Unknown architecture with valid config.json
    try writeSyntheticFile(tmp.dir, "Mystery-7B/config.json",
        \\{
        \\  "model_type": "mystery_transformer",
        \\  "hidden_size": 3072,
        \\  "num_hidden_layers": 28,
        \\  "vocab_size": 32000,
        \\  "max_position_embeddings": 8192,
        \\  "torch_dtype": "float16"
        \\}
    );
    const unk_dir = try std.fs.path.join(allocator, &.{ root, "Mystery-7B" });
    defer allocator.free(unk_dir);
    {
        var spec = try detectModelSpec(allocator, unk_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.unknown, spec.arch);
        try std.testing.expectEqual(QuantMethod.fp16, spec.quant_method);
        try std.testing.expectEqual(@as(u32, 3072), spec.hidden_size);
    }
}

test "synthetic companion asset discovery (prefix sibling drafter, libs, splines)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(root);

    const ext = if (builtin.os.tag == .macos) ".dylib" else ".so";

    // Build synthetic model + prefix-matched `-assistant` + unrelated `-assistant` + libs + splines.
    try writeSyntheticFile(tmp.dir, "models/Muse-Glimmer-2-70B-NVFP4/config.json",
        \\{"model_type":"muse_glimmer","text_config":{"hidden_size":8192,"num_hidden_layers":64,"vocab_size":202048,"max_position_embeddings":1048576}}
    );
    try writeSyntheticFile(tmp.dir, "models/Muse-Glimmer-2-70B-NVFP4/tokenizer.json", "{}");
    try writeSyntheticFile(tmp.dir, "models/Muse-Glimmer-2-70B-assistant/config.json",
        \\{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}
    );
    try writeSyntheticFile(tmp.dir, "models/OtherModel-assistant/config.json",
        \\{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}
    );

    const glimmer_lib_rel = try std.fmt.allocPrint(allocator, "repo/glimmer/libstrata_glimmer_cuda{s}", .{ext});
    defer allocator.free(glimmer_lib_rel);
    try writeSyntheticFile(tmp.dir, glimmer_lib_rel, "ELF-mock");
    try writeSyntheticFile(tmp.dir, "repo/splines/frozen_splines-hybrid27.npz", "PK\x03\x04");

    const q4_lib_rel = try std.fmt.allocPrint(allocator, "repo/libstrata_qwen38_cuda{s}", .{ext});
    defer allocator.free(q4_lib_rel);
    try writeSyntheticFile(tmp.dir, q4_lib_rel, "ELF-mock");


    try writeSyntheticFile(tmp.dir, "models/Qwen4-35B-NVFP4/config.json",
        \\{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"vocab_size":248320,"max_position_embeddings":1048576}
    );
    try writeSyntheticFile(tmp.dir, "models/Qwen4-35B-dflash2/config.json",
        \\{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}
    );

    const repo_root = try std.fs.path.join(allocator, &.{ root, "repo" });
    defer allocator.free(repo_root);
    const search_roots = [_][]const u8{repo_root};

    // Glimmer prefix-sibling `-assistant` + glimmer lib + splines
    const gl_dir = try std.fs.path.join(allocator, &.{ root, "models", "Muse-Glimmer-2-70B-NVFP4" });
    defer allocator.free(gl_dir);
    {
        var assets = try discoverLaunchAssetsWithOptions(allocator, gl_dir, .{
            .search_roots = &search_roots,
            .only_search_roots = true,
        });
        defer assets.deinit();
        try std.testing.expect(assets.tokenizer_json != null);
        try std.testing.expect(assets.dflash_dir != null);
        try std.testing.expect(std.mem.endsWith(u8, assets.dflash_dir.?, "Muse-Glimmer-2-70B-assistant"));
        try std.testing.expect(assets.engine_lib_path != null);
        try std.testing.expect(std.mem.endsWith(u8, assets.engine_lib_path.?, glimmer_lib_rel["repo/".len..]));
        try std.testing.expect(assets.splines_dir != null);
        try std.testing.expect(std.mem.endsWith(u8, assets.splines_dir.?, "/splines"));
    }

    // Qwen4 prefix-sibling `-dflash2` + qwen4 lib
    const q4_dir = try std.fs.path.join(allocator, &.{ root, "models", "Qwen4-35B-NVFP4" });
    defer allocator.free(q4_dir);
    {
        var assets = try discoverLaunchAssetsWithOptions(allocator, q4_dir, .{
            .search_roots = &search_roots,
            .only_search_roots = true,
        });
        defer assets.deinit();
        try std.testing.expect(assets.dflash_dir != null);
        try std.testing.expect(std.mem.endsWith(u8, assets.dflash_dir.?, "Qwen4-35B-dflash2"));
        try std.testing.expect(assets.engine_lib_path != null);
        try std.testing.expect(std.mem.indexOf(u8, assets.engine_lib_path.?, "libstrata_qwen38_cuda") != null);
    }

    // Legacy libstrata_qwen4_cuda name continues to resolve as fallback.
    var legacy_tmp = std.testing.tmpDir(.{});
    defer legacy_tmp.cleanup();
    const legacy_root = try legacy_tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(legacy_root);
    const legacy_lib_rel = try std.fmt.allocPrint(allocator, "repo/libstrata_qwen4_cuda{s}", .{ext});
    defer allocator.free(legacy_lib_rel);
    try writeSyntheticFile(legacy_tmp.dir, legacy_lib_rel, "ELF-mock");
    try writeSyntheticFile(legacy_tmp.dir, "models/Qwen4-35B-NVFP4/config.json",
        \\{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40,"vocab_size":248320,"max_position_embeddings":1048576}
    );
    const legacy_repo = try std.fs.path.join(allocator, &.{ legacy_root, "repo" });
    defer allocator.free(legacy_repo);
    const legacy_model = try std.fs.path.join(allocator, &.{ legacy_root, "models", "Qwen4-35B-NVFP4" });
    defer allocator.free(legacy_model);
    {
        const legacy_roots = [_][]const u8{legacy_repo};
        var legacy_assets = try discoverLaunchAssetsWithOptions(allocator, legacy_model, .{
            .search_roots = &legacy_roots,
            .only_search_roots = true,
        });
        defer legacy_assets.deinit();
        try std.testing.expect(legacy_assets.engine_lib_path != null);
        try std.testing.expect(std.mem.indexOf(u8, legacy_assets.engine_lib_path.?, "libstrata_qwen4_cuda") != null);
    }


}

test "HF repo ID strict validation and injection rejection" {
    // Valid IDs
    const good = [_]struct { id: []const u8, org: []const u8, repo: []const u8 }{
        .{ .id = "meta-models/Muse-Glimmer-1.5-30B-NVFP4", .org = "meta-models", .repo = "Muse-Glimmer-1.5-30B-NVFP4" },
        .{ .id = "Qwen/Qwen4-35B-A3B_Instruct", .org = "Qwen", .repo = "Qwen4-35B-A3B_Instruct" },
        .{ .id = "deepseek-ai/DeepSeek-V4.1", .org = "deepseek-ai", .repo = "DeepSeek-V4.1" },
        .{ .id = "a1/b2.3_4-5", .org = "a1", .repo = "b2.3_4-5" },
    };
    for (good) |tc| {
        const parts = try validateHfRepoId(tc.id);
        try std.testing.expectEqualStrings(tc.org, parts.org);
        try std.testing.expectEqualStrings(tc.repo, parts.repo);
    }

    // Malicious / invalid IDs MUST all be rejected
    const bad = [_][]const u8{
        "",
        "/",
        "org/",
        "/repo",
        "no-slash-at-all",
        "org/repo/extra",
        "../etc/passwd",
        "org/..",
        "../repo",
        "org/a..b",
        "a..b/repo",
        "org/.hidden",
        "org/trailing.",
        ".org/repo",
        "-org/repo",
        "org/-repo",
        "--help/repo",
        "org/--local-dir",
        "org/repo; rm -rf /",
        "org/repo && id",
        "org/repo | cat /etc/passwd",
        "org/repo$(whoami)",
        "org/repo`id`",
        "org/repo > /tmp/pwn",
        "org/repo with spaces",
        "org/repo\ttab",
        "org/repo\nnewline",
        "org/repo\x00nul",
        "org/repo'quote",
        "org/repo\"dquote",
        "org/repo\\backslash",
        "https://huggingface.co/org/repo",
        "org/repo:main",
        "org/repo$HOME",
        "org/repo*",
        "org/repo?",
    };
    for (bad) |id| {
        try std.testing.expectError(error.InvalidHfRepoId, validateHfRepoId(id));
    }

    // Overlong segment (> 128 bytes)
    var too_long: [140]u8 = undefined;
    @memset(&too_long, 'a');
    too_long[3] = '/';
    try std.testing.expectError(error.InvalidHfRepoId, validateHfRepoId(&too_long));
}

test "1-command HF resolver builds safe argv plans and respects cache & local paths" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(root);

    const cache_dir = try std.fs.path.join(allocator, &.{ root, "neutr_cache" });
    defer allocator.free(cache_dir);

    // 1. Remote HF repo with custom cache root + `hf` CLI
    {
        var res = try resolveHfModelSpecWithOptions(allocator, "meta-models/Muse-Glimmer-1.5-30B-NVFP4", .{
            .cache_root_override = cache_dir,
            .cli_bin_override = "hf",
        });
        defer res.deinit();

        try std.testing.expectEqual(ModelSourceKind.hf_repo, res.source);
        try std.testing.expectEqualStrings("meta-models/Muse-Glimmer-1.5-30B-NVFP4", res.repo_id.?);
        try std.testing.expectEqualStrings("meta-models", res.org.?);
        try std.testing.expectEqualStrings("Muse-Glimmer-1.5-30B-NVFP4", res.repo.?);
        try std.testing.expect(!res.exists_locally);
        try std.testing.expect(res.needs_download);

        const expected_local = try std.fs.path.join(allocator, &.{ cache_dir, "meta-models", "Muse-Glimmer-1.5-30B-NVFP4" });
        defer allocator.free(expected_local);
        try std.testing.expectEqualStrings(expected_local, res.local_dir);

        const argv = res.download_argv.?;
        try std.testing.expectEqual(@as(usize, 7), argv.len);
        try std.testing.expectEqualStrings("hf", argv[0]);
        try std.testing.expectEqualStrings("download", argv[1]);
        try std.testing.expectEqualStrings("meta-models/Muse-Glimmer-1.5-30B-NVFP4", argv[2]);
        try std.testing.expectEqualStrings("--repo-type", argv[3]);
        try std.testing.expectEqualStrings("model", argv[4]);
        try std.testing.expectEqualStrings("--local-dir", argv[5]);
        try std.testing.expectEqualStrings(expected_local, argv[6]);

        // Paired `-assistant` drafter download plan
        try std.testing.expectEqualStrings("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", res.drafter_repo_id.?);
        const expected_drafter_local = try std.fs.path.join(allocator, &.{ cache_dir, "meta-models", "Muse-Glimmer-1.5-30B-NVFP4-assistant" });
        defer allocator.free(expected_drafter_local);
        try std.testing.expectEqualStrings(expected_drafter_local, res.drafter_local_dir.?);
        const d_argv = res.drafter_download_argv.?;
        try std.testing.expectEqualStrings("hf", d_argv[0]);
        try std.testing.expectEqualStrings("download", d_argv[1]);
        try std.testing.expectEqualStrings("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", d_argv[2]);
        try std.testing.expectEqualStrings(expected_drafter_local, d_argv[6]);
    }

    // 2a. Interrupted cache (config.json ONLY, no weights, no `.neutr_complete`) MUST remain incomplete!
    try writeSyntheticFile(tmp.dir, "neutr_cache/meta-models/Muse-Glimmer-1.5-30B-NVFP4/config.json", "{\"model_type\":\"muse_glimmer\"}");
    {
        var res = try resolveHfModelSpecWithOptions(allocator, "meta-models/Muse-Glimmer-1.5-30B-NVFP4", .{
            .cache_root_override = cache_dir,
            .cli_bin_override = "huggingface-cli",
        });
        defer res.deinit();
        try std.testing.expect(!res.exists_locally);
        try std.testing.expect(res.needs_download);
        try std.testing.expectEqualStrings("huggingface-cli", res.download_argv.?[0]);
    }

    // 2b. Adding a non-empty `.safetensors` shard alongside `config.json` marks cache populated.
    try writeSyntheticFile(tmp.dir, "neutr_cache/meta-models/Muse-Glimmer-1.5-30B-NVFP4/model-00001-of-00005.safetensors", "ST_DATA");
    {
        var res = try resolveHfModelSpecWithOptions(allocator, "meta-models/Muse-Glimmer-1.5-30B-NVFP4", .{
            .cache_root_override = cache_dir,
            .cli_bin_override = "huggingface-cli",
        });
        defer res.deinit();
        try std.testing.expect(res.exists_locally);
        try std.testing.expect(!res.needs_download);
    }

    // 2c. Explicit `.neutr_complete` marker marks cache populated cleanly (even for GGUF-only repos).
    try writeSyntheticFile(tmp.dir, "neutr_cache/org-marker/gguf-only/.neutr_complete", "");
    {
        var res = try resolveHfModelSpecWithOptions(allocator, "org-marker/gguf-only", .{
            .cache_root_override = cache_dir,
            .cli_bin_override = "hf",
        });
        defer res.deinit();
        try std.testing.expect(res.exists_locally);
        try std.testing.expect(!res.needs_download);
    }

    // 2d. Nested `<cache>/<org>/<repo>` eliminates `a/b__c` == `a__b/c` cache collision!
    {
        var r1 = try resolveHfModelSpecWithOptions(allocator, "a/b__c", .{
            .cache_root_override = cache_dir,
            .cli_bin_override = "hf",
        });
        defer r1.deinit();
        var r2 = try resolveHfModelSpecWithOptions(allocator, "a__b/c", .{
            .cache_root_override = cache_dir,
            .cli_bin_override = "hf",
        });
        defer r2.deinit();
        try std.testing.expect(!std.mem.eql(u8, r1.local_dir, r2.local_dir));
    }

    // 3. Default `~/.cache/neutr/models/<org>/<repo>` when NEUTR_MODEL_CACHE is not overridden
    {
        var res = try resolveHfModelSpecWithOptions(allocator, "Qwen/Qwen4-35B-A3B", .{
            .cache_root_override = null,
            .home_override = root,
            .cli_bin_override = "hf",
        });
        defer res.deinit();
        if (std.posix.getenv("NEUTR_MODEL_CACHE") == null) {
            const expected_def = try std.fs.path.join(allocator, &.{ root, ".cache", "neutr", "models", "Qwen", "Qwen4-35B-A3B" });
            defer allocator.free(expected_def);
            try std.testing.expectEqualStrings(expected_def, res.local_dir);
        }
    }

    // 4. Local filesystem path recognition (does NOT build HF download argv)
    try writeSyntheticFile(tmp.dir, "local_model/config.json", "{\"model_type\":\"muse_glimmer\"}");
    const local_dir = try std.fs.path.join(allocator, &.{ root, "local_model" });
    defer allocator.free(local_dir);
    {
        var res = try resolveHfModelSpecWithOptions(allocator, local_dir, .{
            .cache_root_override = cache_dir,
        });
        defer res.deinit();
        try std.testing.expectEqual(ModelSourceKind.local_path, res.source);
        try std.testing.expect(res.exists_locally);
        try std.testing.expect(!res.needs_download);
        try std.testing.expect(res.download_argv == null);
        try std.testing.expect(res.drafter_download_argv == null);
    }

    // 5. Shell injection attempt via resolveHfModelSpec MUST fail
    try std.testing.expectError(
        error.InvalidHfRepoId,
        resolveHfModelSpecWithOptions(allocator, "meta-models/Muse; rm -rf /", .{ .cache_root_override = cache_dir }),
    );
    try std.testing.expectError(
        error.InvalidHfRepoId,
        resolveHfModelSpecWithOptions(allocator, "-evil/repo", .{ .cache_root_override = cache_dir }),
    );
    try std.testing.expectError(
        error.InvalidModelSpec,
        resolveHfModelSpecWithOptions(allocator, "", .{ .cache_root_override = cache_dir }),
    );
}

test "JSON depth guard, malformed/missing files, and ArchKind CLI mapping" {
    const allocator = std.testing.allocator;

    // 1. Brackets inside string literals must NOT trip depth guard.
    const string_brackets = "{\"model_type\":\"muse_glimmer\",\"note\":\"{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{}\"}";
    try validateJsonDepth(string_brackets, 16);
    {
        var spec = try parseConfigJson(allocator, string_brackets, "Glimmer-StringBrackets");
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.muse_glimmer, spec.arch);
    }

    // 2. Deeply nested JSON bomb MUST fail before parser recursion.
    var bomb = std.ArrayList(u8).init(allocator);
    defer bomb.deinit();
    for (0..MAX_JSON_DEPTH + 16) |_| try bomb.append('[');
    for (0..MAX_JSON_DEPTH + 16) |_| try bomb.append(']');
    try std.testing.expectError(error.JsonDepthExceeded, validateJsonDepth(bomb.items, MAX_JSON_DEPTH));
    try std.testing.expectError(error.JsonDepthExceeded, parseConfigJson(allocator, bomb.items, "bomb"));

    // 3. Malformed JSON and non-object JSON root
    try std.testing.expectError(error.InvalidConfigJson, parseConfigJson(allocator, "{not valid json", "bad"));
    try std.testing.expectError(error.InvalidConfigJson, parseConfigJson(allocator, "[1, 2, 3]", "array"));

    // 4. Missing path, empty directory, corrupted GGUF header
    try std.testing.expectError(error.ModelPathNotFound, detectModelSpec(allocator, ""));
    try std.testing.expectError(error.ModelPathNotFound, detectModelSpec(allocator, "/nonexistent/neutr/model/path"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(root);

    try tmp.dir.makePath("empty_dir");
    const empty_dir = try std.fs.path.join(allocator, &.{ root, "empty_dir" });
    defer allocator.free(empty_dir);
    try std.testing.expectError(error.ConfigNotFound, detectModelSpec(allocator, empty_dir));

    try writeSyntheticFile(tmp.dir, "corrupt.gguf", "NOTGGUF_GARBAGE");
    const corrupt_gguf = try std.fs.path.join(allocator, &.{ root, "corrupt.gguf" });
    defer allocator.free(corrupt_gguf);
    try std.testing.expectError(error.InvalidGgufHeader, detectModelSpec(allocator, corrupt_gguf));

    // 4b. Oversized config.json MUST be rejected by bounded size guard (`error.ConfigTooLarge`).
    {
        try tmp.dir.makePath("huge_cfg");
        var f = try tmp.dir.createFile("huge_cfg/config.json", .{});
        defer f.close();
        try f.seekTo(MAX_CONFIG_JSON_BYTES + 16);
        try f.writeAll("}");
    }
    const huge_dir = try std.fs.path.join(allocator, &.{ root, "huge_cfg" });
    defer allocator.free(huge_dir);
    try std.testing.expectError(error.ConfigTooLarge, detectModelSpec(allocator, huge_dir));

    // 5. ArchKind CLI flag round-trip
    try std.testing.expectEqual(@as(?ArchKind, null), ArchKind.fromCliFlag("auto"));
    try std.testing.expectEqual(@as(?ArchKind, .muse_glimmer), ArchKind.fromCliFlag("glimmer"));
    try std.testing.expectEqual(@as(?ArchKind, .qwen4_moe), ArchKind.fromCliFlag("qwen4"));
    try std.testing.expectEqual(@as(?ArchKind, .deepseek_v4), ArchKind.fromCliFlag("deepseek_v4"));
    try std.testing.expectEqual(@as(?ArchKind, .generic_gguf), ArchKind.fromCliFlag("gguf"));
}

test "OOM injection safety across detectModelSpec, discoverLaunchAssets, and resolveHfModelSpec" {
    const base_alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(base_alloc, ".");
    defer base_alloc.free(root);

    const ext = if (builtin.os.tag == .macos) ".dylib" else ".so";
    try writeSyntheticFile(tmp.dir, "models/Muse-OOM-NVFP4/config.json",
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "architectures": ["MuseGlimmerForConditionalGeneration"],
        \\  "vision_config": {"hidden_size": 1024},
        \\  "text_config": {"hidden_size": 6656, "num_hidden_layers": 52, "vocab_size": 202048, "max_position_embeddings": 1048576},
        \\  "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"l0": {"quant_algo": "NVFP4"}}}
        \\}
    );
    try writeSyntheticFile(tmp.dir, "models/Muse-OOM-NVFP4/tokenizer.json", "{}");
    try writeSyntheticFile(tmp.dir, "models/Muse-OOM-NVFP4/chat_template.jinja", "{{bos}}");
    try writeSyntheticFile(tmp.dir, "models/Muse-OOM-NVFP4-assistant/config.json",
        \\{"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]}
    );
    const lib_rel = try std.fmt.allocPrint(base_alloc, "repo/glimmer/libstrata_glimmer_cuda{s}", .{ext});
    defer base_alloc.free(lib_rel);
    try writeSyntheticFile(tmp.dir, lib_rel, "ELF");
    try writeSyntheticFile(tmp.dir, "repo/splines/frozen_splines-hybrid27.npz", "PK");

    try writeSyntheticFile(tmp.dir, "models/Muse-Prefix-70B-NVFP4/config.json",
        \\{"model_type": "muse_glimmer", "text_config": {"hidden_size": 8192, "num_hidden_layers": 64, "vocab_size": 202048, "max_position_embeddings": 1048576}}
    );
    try writeSyntheticFile(tmp.dir, "models/Muse-Prefix-70B-assistant/config.json",
        \\{"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]}
    );
    try writeMinimalGgufHeader(tmp.dir, "gguf_oom/Tiny-GGUF.gguf", "llama", 2048, 16, 32768, 32000);

    const model_dir = try std.fs.path.join(base_alloc, &.{ root, "models", "Muse-OOM-NVFP4" });
    defer base_alloc.free(model_dir);
    const prefix_model_dir = try std.fs.path.join(base_alloc, &.{ root, "models", "Muse-Prefix-70B-NVFP4" });
    defer base_alloc.free(prefix_model_dir);
    const gguf_oom_dir = try std.fs.path.join(base_alloc, &.{ root, "gguf_oom" });
    defer base_alloc.free(gguf_oom_dir);
    const repo_root = try std.fs.path.join(base_alloc, &.{ root, "repo" });
    defer base_alloc.free(repo_root);
    const cache_dir = try std.fs.path.join(base_alloc, &.{ root, "hf_cache" });
    defer base_alloc.free(cache_dir);

    const oomDetect = struct {
        fn run(alloc: std.mem.Allocator, mdir: []const u8) !void {
            var spec = try detectModelSpec(alloc, mdir);
            defer spec.deinit();
            try std.testing.expectEqual(ArchKind.muse_glimmer, spec.arch);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(base_alloc, oomDetect, .{model_dir});

    const oomGgufDir = struct {
        fn run(alloc: std.mem.Allocator, gdir: []const u8) !void {
            var spec = try detectModelSpec(alloc, gdir);
            defer spec.deinit();
            try std.testing.expectEqual(ArchKind.generic_gguf, spec.arch);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(base_alloc, oomGgufDir, .{gguf_oom_dir});

    const oomDiscover = struct {
        fn run(alloc: std.mem.Allocator, mdir: []const u8, rroot: []const u8) !void {
            const roots = [_][]const u8{rroot};
            var assets = try discoverLaunchAssetsWithOptions(alloc, mdir, .{
                .search_roots = &roots,
                .only_search_roots = true,
            });
            defer assets.deinit();
            try std.testing.expect(assets.dflash_dir != null);
            try std.testing.expect(assets.engine_lib_path != null);
            try std.testing.expect(assets.splines_dir != null);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(base_alloc, oomDiscover, .{ model_dir, repo_root });
    try std.testing.checkAllAllocationFailures(base_alloc, oomDiscover, .{ prefix_model_dir, repo_root });

    const oomResolve = struct {
        fn run(alloc: std.mem.Allocator, cdir: []const u8) !void {
            var res = try resolveHfModelSpecWithOptions(alloc, "meta-models/Muse-Glimmer-1.5-30B-NVFP4", .{
                .cache_root_override = cdir,
                .cli_bin_override = "hf",
            });
            defer res.deinit();
            try std.testing.expectEqual(ModelSourceKind.hf_repo, res.source);
            try std.testing.expect(res.download_argv != null);
            try std.testing.expect(res.drafter_download_argv != null);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(base_alloc, oomResolve, .{cache_dir});
}

test "A2B-6/A2B-7/A2B-8 security & lossless firewall hardening" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(root);

    // A2B-6(a): Hybrid NVFP4 config + exl3_52l_manifest.json MUST classify as sticky `.exl3` & `is_lossy = true`.
    try writeSyntheticFile(tmp.dir, "hybrid_exl3_manifest/config.json",
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "text_config": {"hidden_size": 6656, "num_hidden_layers": 52, "vocab_size": 202048, "max_position_embeddings": 1048576},
        \\  "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
        \\}
    );
    try writeSyntheticFile(tmp.dir, "hybrid_exl3_manifest/exl3_52l_manifest.json", "{\"bits\":3}");
    const exl3_man_dir = try std.fs.path.join(allocator, &.{ root, "hybrid_exl3_manifest" });
    defer allocator.free(exl3_man_dir);
    {
        var spec = try detectModelSpec(allocator, exl3_man_dir);
        defer spec.deinit();
        try std.testing.expectEqual(ArchKind.muse_glimmer, spec.arch);
        try std.testing.expectEqual(QuantMethod.exl3, spec.quant_method);
        try std.testing.expect(spec.is_lossy);
    }

    // A2B-6(b): Hybrid NVFP4 config + `layers/layer_00.exl3` MUST classify as sticky `.exl3` & `is_lossy = true`.
    try writeSyntheticFile(tmp.dir, "hybrid_exl3_layers/config.json",
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"l0": {"quant_algo": "NVFP4"}}}
        \\}
    );
    try writeSyntheticFile(tmp.dir, "hybrid_exl3_layers/layers/layer_00.exl3", "EXL3");
    const exl3_lay_dir = try std.fs.path.join(allocator, &.{ root, "hybrid_exl3_layers" });
    defer allocator.free(exl3_lay_dir);
    {
        var spec = try detectModelSpec(allocator, exl3_lay_dir);
        defer spec.deinit();
        try std.testing.expectEqual(QuantMethod.exl3, spec.quant_method);
        try std.testing.expect(spec.is_lossy);
    }

    // A2B-6(c): In-JSON mixed NVFP4 + EXL3 MUST keep `.exl3` sticky over `.nvfp4`.
    {
        var spec = try parseConfigJson(
            allocator,
            "{\"model_type\":\"muse_glimmer\",\"quantization_config\":{\"quant_algo\":\"NVFP4\",\"quant_method\":\"exl3\"}}",
            "hybrid-json",
        );
        defer spec.deinit();
        try std.testing.expectEqual(QuantMethod.exl3, spec.quant_method);
        try std.testing.expect(spec.is_lossy);
    }

    // A2B-6(d): `isLossy()` matrix verification.
    try std.testing.expect(QuantMethod.exl3.isLossy());
    try std.testing.expect(QuantMethod.int4.isLossy());
    try std.testing.expect(QuantMethod.gguf.isLossy());
    try std.testing.expect(!QuantMethod.nvfp4.isLossy());
    try std.testing.expect(!QuantMethod.fp8.isLossy());
    try std.testing.expect(!QuantMethod.bf16.isLossy());
    try std.testing.expect(!QuantMethod.fp16.isLossy());
    try std.testing.expect(!QuantMethod.int8.isLossy());

    // A2B-7: Default `discoverLaunchAssets` MUST NOT hijack a `.so` from untrusted CWD when
    // `allow_cwd_search` is false (default).
    try writeSyntheticFile(tmp.dir, "cwd_hijack_model/config.json", "{\"model_type\":\"muse_glimmer\"}");
    const hijack_dir = try std.fs.path.join(allocator, &.{ root, "cwd_hijack_model" });
    defer allocator.free(hijack_dir);
    {
        // `only_search_roots = false, allow_cwd_search = false` from zig test `.zig-cache/o/<hash>`
        // must NOT pull `../glimmer/libstrata_glimmer_cuda.so` from CWD unless STRATA_GLIMMER_LIB is set.
        if (std.posix.getenv("STRATA_GLIMMER_LIB") == null) {
            var assets = try discoverLaunchAssets(allocator, hijack_dir);
            defer assets.deinit();
            try std.testing.expect(assets.engine_lib_path == null);
        }
    }

    // A2B-8(a): Control characters `< 0x20` and `0x7f` (DEL) MUST be rejected.
    try std.testing.expect(hasControlOrNul("bad\x00path"));
    try std.testing.expect(hasControlOrNul("bad\x07bell"));
    try std.testing.expect(hasControlOrNul("bad\x1besc"));
    try std.testing.expect(hasControlOrNul("bad\ttab"));
    try std.testing.expect(hasControlOrNul("bad\x7fdel"));
    try std.testing.expect(!hasControlOrNul("/valid/path-1.0_ok"));
    try std.testing.expectError(error.ModelPathNotFound, detectModelSpec(allocator, "/tmp/bad\x1bpath"));
    try std.testing.expectError(error.InvalidModelSpec, resolveHfModelSpec(allocator, "/tmp/bad\x7fpath"));

    // A2B-8(b): `O_NOFOLLOW` rejects symlinked `config.json` and symlinked `.gguf` cleanly.
    if (builtin.os.tag != .windows) {
        try writeSyntheticFile(tmp.dir, "real_target.json", "{\"model_type\":\"muse_glimmer\"}");
        try tmp.dir.makePath("symlink_cfg_model");
        const target_abs = try std.fs.path.join(allocator, &.{ root, "real_target.json" });
        defer allocator.free(target_abs);
        try tmp.dir.symLink(target_abs, "symlink_cfg_model/config.json", .{});
        const sym_dir = try std.fs.path.join(allocator, &.{ root, "symlink_cfg_model" });
        defer allocator.free(sym_dir);
        try std.testing.expectError(error.ConfigNotFound, detectModelSpec(allocator, sym_dir));

        try writeMinimalGgufHeader(tmp.dir, "real.gguf", "llama", 2048, 8, 8192, 32000);
        const real_gguf_abs = try std.fs.path.join(allocator, &.{ root, "real.gguf" });
        defer allocator.free(real_gguf_abs);
        try tmp.dir.symLink(real_gguf_abs, "linked.gguf", .{});
        const sym_gguf = try std.fs.path.join(allocator, &.{ root, "linked.gguf" });
        defer allocator.free(sym_gguf);
        try std.testing.expectError(error.InvalidGgufHeader, detectModelSpec(allocator, sym_gguf));

        // A2B-8(c): `O_NONBLOCK` + regular-file `stat` rejects a FIFO `config.json` without blocking.
        try tmp.dir.makePath("fifo_model");
        const fifo_path = try std.fs.path.joinZ(allocator, &.{ root, "fifo_model", "config.json" });
        defer allocator.free(fifo_path);
        const c_posix = struct {
            extern "c" fn mkfifo(path: [*:0]const u8, mode: std.posix.mode_t) c_int;
        };
        if (c_posix.mkfifo(fifo_path.ptr, 0o600) == 0) {
            const fifo_dir = try std.fs.path.join(allocator, &.{ root, "fifo_model" });
            defer allocator.free(fifo_dir);
            try std.testing.expectError(error.ConfigNotFound, detectModelSpec(allocator, fifo_dir));
        }

        // A3Z-P0-1(a): Symlinked EXL3 manifest (HF snapshot cache layout) MUST set `has_exl3_pack = true` & `is_lossy = true`!
        try writeSyntheticFile(tmp.dir, "blobs/exl3_blob.json", "{\"bits\":3}");
        try writeSyntheticFile(tmp.dir, "sym_exl3_dir/config.json",
            \\{"model_type":"muse_glimmer","quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}
        );
        const blob_abs = try std.fs.path.join(allocator, &.{ root, "blobs", "exl3_blob.json" });
        defer allocator.free(blob_abs);
        try tmp.dir.symLink(blob_abs, "sym_exl3_dir/exl3_52l_manifest.json", .{});
        const sym_exl3_dir = try std.fs.path.join(allocator, &.{ root, "sym_exl3_dir" });
        defer allocator.free(sym_exl3_dir);
        {
            var spec = try detectModelSpec(allocator, sym_exl3_dir);
            defer spec.deinit();
            try std.testing.expect(spec.has_exl3_pack);
            try std.testing.expect(spec.is_lossy);
            try std.testing.expectEqual(QuantMethod.exl3, spec.quant_method);
        }

        // A3Z-P0-1(b): Coexisting native NVFP4 `.safetensors` + EXL3 sidecar keeps primary `.nvfp4` AND sets `has_exl3_pack = true` + `is_lossy = true`!
        try writeSyntheticFile(tmp.dir, "coexist_nvfp4_exl3/config.json",
            \\{"model_type":"muse_glimmer","quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}
        );
        try writeSyntheticFile(tmp.dir, "coexist_nvfp4_exl3/model-00001-of-00001.safetensors", "SAFETENSORS");
        try tmp.dir.symLink(blob_abs, "coexist_nvfp4_exl3/exl3_52l_manifest.json", .{});
        const coexist_dir = try std.fs.path.join(allocator, &.{ root, "coexist_nvfp4_exl3" });
        defer allocator.free(coexist_dir);
        {
            var spec = try detectModelSpec(allocator, coexist_dir);
            defer spec.deinit();
            try std.testing.expectEqual(QuantMethod.nvfp4, spec.quant_method);
            try std.testing.expect(spec.has_exl3_pack);
            try std.testing.expect(spec.is_lossy);
        }
    }

    // A3Z-P0-1(c): Sticky `is_lossy` across mixed NVFP4 + INT4 config_groups (NVFP4 NEVER clears `is_lossy`!)
    {
        var spec = try parseConfigJson(
            allocator,
            "{\"model_type\":\"muse_glimmer\",\"quantization_config\":{\"config_groups\":{\"g0\":{\"weights\":{\"num_bits\":4,\"type\":\"int\"}},\"g1\":{\"weights\":{\"num_bits\":4,\"type\":\"float\"}}}}}",
            "mixed-nvfp4-int4",
        );
        defer spec.deinit();
        try std.testing.expectEqual(QuantMethod.nvfp4, spec.quant_method);
        try std.testing.expect(spec.is_lossy);
    }

    // Directory containing ONLY `mmproj-*.gguf` MUST NOT be treated as a serving model!
    try writeMinimalGgufHeader(tmp.dir, "mmproj_only/mmproj-model-f16.gguf", "clip", 1024, 12, 512, 0);
    const mmproj_dir = try std.fs.path.join(allocator, &.{ root, "mmproj_only" });
    defer allocator.free(mmproj_dir);
    try std.testing.expectError(error.ConfigNotFound, detectModelSpec(allocator, mmproj_dir));

    // A3Z-P1-5: Strict `--hf-repo` vs `--model-dir` disambiguation
    try std.testing.expectError(error.InvalidHfRepoId, resolveHfModelSpecWithOptions(allocator, "/tmp/local_model", .{ .spec_from_hf_flag = true }));
    try std.testing.expectError(error.ModelPathNotFound, resolveHfModelSpecWithOptions(allocator, "nonexistent/typo_dir", .{ .spec_from_model_dir_flag = true }));
    {
        var hf_uri_res = try resolveHfModelSpecWithOptions(allocator, "hf://meta-llama/Muse-Glimmer-1.5-30B-NVFP4", .{
            .spec_from_model_dir_flag = true,
            .cache_root_override = root,
            .cli_bin_override = "hf",
        });
        defer hf_uri_res.deinit();
        try std.testing.expectEqual(ModelSourceKind.hf_repo, hf_uri_res.source);
        try std.testing.expectEqualStrings("meta-llama/Muse-Glimmer-1.5-30B-NVFP4", hf_uri_res.repo_id.?);
    }

    // Installed prefix layout (`<prefix>/lib/neutr/<lib>`, `<prefix>/share/neutr/splines`)
    // and repo layout (`engines/glimmer/<lib>`, `engines/qwen/<lib>`) discovery
    {
        const ext = if (builtin.os.tag == .macos) ".dylib" else ".so";
        const gl_inst_rel = try std.fmt.allocPrint(allocator, "inst_prefix/lib/neutr/libstrata_glimmer_cuda{s}", .{ext});
        defer allocator.free(gl_inst_rel);
        try writeSyntheticFile(tmp.dir, gl_inst_rel, "ELF");
        try writeSyntheticFile(tmp.dir, "inst_prefix/share/neutr/splines/frozen_splines-hybrid27.npz", "PK\x03\x04");
        try writeSyntheticFile(tmp.dir, "inst_model/config.json", "{\"model_type\":\"muse_glimmer\"}");

        const prefix_abs = try std.fs.path.join(allocator, &.{ root, "inst_prefix" });
        defer allocator.free(prefix_abs);
        const inst_model_abs = try std.fs.path.join(allocator, &.{ root, "inst_model" });
        defer allocator.free(inst_model_abs);
        const p_roots = [_][]const u8{prefix_abs};

        var inst_assets = try discoverLaunchAssetsWithOptions(allocator, inst_model_abs, .{
            .search_roots = &p_roots,
            .only_search_roots = true,
        });
        defer inst_assets.deinit();
        try std.testing.expect(inst_assets.engine_lib_path != null);
        try std.testing.expect(std.mem.indexOf(u8, inst_assets.engine_lib_path.?, "/lib/neutr/libstrata_glimmer_cuda") != null);
        try std.testing.expect(inst_assets.splines_dir != null);
        try std.testing.expect(std.mem.endsWith(u8, inst_assets.splines_dir.?, "/share/neutr/splines"));

        // `engines/qwen/<lib>` discovery
        const qw_eng_rel = try std.fmt.allocPrint(allocator, "eng_repo/engines/qwen/libstrata_qwen38_cuda{s}", .{ext});
        defer allocator.free(qw_eng_rel);
        try writeSyntheticFile(tmp.dir, qw_eng_rel, "ELF");
        try writeSyntheticFile(tmp.dir, "eng_qwen_model/config.json", "{\"model_type\":\"qwen4_moe\"}");
        const eng_repo_abs = try std.fs.path.join(allocator, &.{ root, "eng_repo" });
        defer allocator.free(eng_repo_abs);
        const eng_qwen_abs = try std.fs.path.join(allocator, &.{ root, "eng_qwen_model" });
        defer allocator.free(eng_qwen_abs);
        const e_roots = [_][]const u8{eng_repo_abs};

        var eng_assets = try discoverLaunchAssetsWithOptions(allocator, eng_qwen_abs, .{
            .search_roots = &e_roots,
            .only_search_roots = true,
        });
        defer eng_assets.deinit();
        try std.testing.expect(eng_assets.engine_lib_path != null);
        try std.testing.expect(std.mem.indexOf(u8, eng_assets.engine_lib_path.?, "/engines/qwen/libstrata_qwen38_cuda") != null);
    }
}
