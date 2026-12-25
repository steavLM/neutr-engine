// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Native Zig 177B Benchmark Harness for NeuTR Strata Qwen3.8-Flash-Next (Zero Python!).
// Exercises strata_devloop (1 CUDA Conditional Graph per request), strata_step,
// B=1 MTP, B=4 Ragged Confidence-Gated MTP + Per-Slot Suffix, B=8/16/32 concurrency,
// and 256K/512K/1M FP8 KV + QSA + YaRN Needle-in-a-Haystack retrieval directly through Zig.
const std = @import("std");
const builtin = @import("builtin");

const cabi = @import("cabi.zig");
const splines = @import("splines.zig");
const nvfp4 = @import("nvfp4_loader.zig");
const tok_mod = @import("tokenizer.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

const SystemMemInfo = struct {
    host_rss_gib: f64 = 0.0,
    mem_total_gib: f64 = 0.0,
    mem_avail_gib: f64 = 0.0,
};

fn readProcMemInfo() SystemMemInfo {
    var info: SystemMemInfo = .{};
    if (builtin.os.tag != .linux) return info;

    if (std.fs.openFileAbsolute("/proc/self/status", .{})) |f| {
        defer f.close();
        var buf: [8192]u8 = undefined;
        const n = f.readAll(&buf) catch 0;
        var it = std.mem.splitScalar(u8, buf[0..n], '\n');
        while (it.next()) |line| {
            if (std.mem.startsWith(u8, line, "VmRSS:")) {
                var tok = std.mem.tokenizeAny(u8, line[6..], " \t");
                if (tok.next()) |kb_str| {
                    info.host_rss_gib = (std.fmt.parseFloat(f64, kb_str) catch 0.0) / (1024.0 * 1024.0);
                }
                break;
            }
        }
    } else |_| {}

    if (std.fs.openFileAbsolute("/proc/meminfo", .{})) |f| {
        defer f.close();
        var buf: [8192]u8 = undefined;
        const n = f.readAll(&buf) catch 0;
        var it = std.mem.splitScalar(u8, buf[0..n], '\n');
        while (it.next()) |line| {
            if (std.mem.startsWith(u8, line, "MemTotal:")) {
                var tok = std.mem.tokenizeAny(u8, line[9..], " \t");
                if (tok.next()) |kb_str| info.mem_total_gib = (std.fmt.parseFloat(f64, kb_str) catch 0.0) / (1024.0 * 1024.0);
            } else if (std.mem.startsWith(u8, line, "MemAvailable:")) {
                var tok = std.mem.tokenizeAny(u8, line[13..], " \t");
                if (tok.next()) |kb_str| info.mem_avail_gib = (std.fmt.parseFloat(f64, kb_str) catch 0.0) / (1024.0 * 1024.0);
            }
        }
    } else |_| {}
    return info;
}

fn findStrataLibrary(allocator: std.mem.Allocator, explicit_path: ?[]const u8, cpu_mode: bool) ![]u8 {
    if (explicit_path) |p| {
        if (p.len > 0) return try allocator.dupe(u8, p);
    }
    const ext = if (builtin.os.tag == .macos) ".dylib" else ".so";
    const cand_stems: []const []const u8 = if (cpu_mode)
        &.{"libstrata_qwen38_cpu"}
    else
        &.{ "libstrata_qwen38_cuda", "libstrata_qwen4_cuda", "libstrata_qwen38_hip", "libstrata_qwen4_hip" };

    // Probe executable-relative installed/repo paths and system install dirs ONLY
    // (never probe untrusted CWD `./`), enforcing trusted-file checks (`O_NOFOLLOW`,
    // regular file, non-group/world-writable, owned by `euid` or `root`).
    const exe_dir_opt: ?[]u8 = std.fs.selfExeDirPathAlloc(allocator) catch null;
    defer if (exe_dir_opt) |ed| allocator.free(ed);

    for (cand_stems) |stem| {
        const base_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ stem, ext });
        defer allocator.free(base_name);
        if (exe_dir_opt) |exe_dir| {
            const rels = [_][]const u8{
                ".",
                "../lib/neutr",
                "../engines/qwen",
                "../../engines/qwen",
                "../../../engines/qwen",
                "..",
                "../..",
                "../../..",
            };
            for (rels) |rel| {
                const p = std.fs.path.resolve(allocator, &.{ exe_dir, rel, base_name }) catch continue;
                if (cabi.isTrustedLibraryFile(p)) return p;
                allocator.free(p);
            }
        }
        for ([_][]const u8{ "/usr/local/lib/neutr", "/usr/lib/neutr" }) |sys_dir| {
            const p = std.fs.path.join(allocator, &.{ sys_dir, base_name }) catch continue;
            if (cabi.isTrustedLibraryFile(p)) return p;
            allocator.free(p);
        }
    }
    return error.StrataLibNotFound;
}

fn readUnsafeExcess(lib: *const cabi.StrataLib, eng: *anyopaque) f64 {
    var ex: [cabi.CH_COUNT]f32 = undefined;
    var tl: [cabi.CH_COUNT]f32 = undefined;
    lib.strata_get_telemetry(eng, &ex, &tl);
    var sum: f64 = 0.0;
    for (ex) |v| sum += @floatCast(v);
    return sum;
}

fn wrapQwenPrompt(allocator: std.mem.Allocator, user_msg: []const u8) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        .{user_msg},
    );
}

const ProvenanceInfo = struct {
    gpu_name: []u8,
    git_commit: []u8,
    lib_sha256: []u8,
    manifest_sha256: []u8,
    tokenizer_sha256: []u8,
    weight_shards_count: usize,
    weight_shards_header_sha256: []u8,

    fn deinit(self: *ProvenanceInfo, allocator: std.mem.Allocator) void {
        allocator.free(self.gpu_name);
        allocator.free(self.git_commit);
        allocator.free(self.lib_sha256);
        allocator.free(self.manifest_sha256);
        allocator.free(self.tokenizer_sha256);
        allocator.free(self.weight_shards_header_sha256);
    }
};

fn sha256FileHex(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = std.fs.cwd().openFile(path, .{}) catch {
        return try allocator.dupe(u8, "missing");
    };
    defer file.close();
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = try file.read(&buf);
        if (n == 0) break;
        hasher.update(buf[0..n]);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    return try allocator.dupe(u8, &hex);
}

fn sha256ShardsHeaderHex(allocator: std.mem.Allocator, shard_paths: []const [:0]u8) ![]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [65536]u8 = undefined;
    for (shard_paths) |sp| {
        const path_slice: []const u8 = std.mem.sliceTo(sp, 0);
        const base = std.fs.path.basename(path_slice);
        hasher.update(base);
        hasher.update(&[_]u8{0});
        const file = std.fs.cwd().openFile(path_slice, .{}) catch {
            hasher.update("missing"); hasher.update(&[_]u8{0});
            continue;
        };
        defer file.close();
        const st = file.stat() catch continue;
        var sz_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &sz_le, st.size, .little);
        hasher.update(&sz_le);
        const head_n = file.read(&buf) catch 0;
        hasher.update(buf[0..head_n]);
        if (st.size > buf.len) {
            if (file.seekTo(st.size - buf.len)) |_| {
                const tail_n = file.read(&buf) catch 0;
                hasher.update(buf[0..tail_n]);
            } else |_| {}
        }
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    return try allocator.dupe(u8, &hex);
}

fn queryGitCommit(allocator: std.mem.Allocator) ![]u8 {
    const res = std.process.Child.run(.{
        .allocator = allocator,
        .argv = &.{ "git", "rev-parse", "HEAD" },
        .max_output_bytes = 4096,
    }) catch return try allocator.dupe(u8, "unknown");
    defer {
        allocator.free(res.stdout);
        allocator.free(res.stderr);
    }
    if (res.term == .Exited and res.term.Exited == 0) {
        const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    return try allocator.dupe(u8, "unknown");
}

fn queryGpuName(allocator: std.mem.Allocator, lib: *cabi.StrataLib, cpu_mode: bool) ![]u8 {
    if (cpu_mode) return try allocator.dupe(u8, "cpu");
    const FnDevName = *const fn ([*]u8, i32) callconv(.c) i32;
    if (lib.handle.lookup(FnDevName, "strata_cuda_device_name")) |fn_dn| {
        var name_buf: [256]u8 = [_]u8{0} ** 256;
        const rc = fn_dn(&name_buf, @intCast(name_buf.len));
        if (rc > 0) {
            const name_slice = std.mem.trim(u8, std.mem.sliceTo(&name_buf, 0), " \t\r\n");
            if (name_slice.len > 0) return try allocator.dupe(u8, name_slice);
        }
    }
    // Fallback to nvidia-smi if an older .so without strata_cuda_device_name is loaded
    const res = std.process.Child.run(.{
        .allocator = allocator,
        .argv = &.{ "nvidia-smi", "--query-gpu=name", "--format=csv,noheader" },
        .max_output_bytes = 4096,
    }) catch return try allocator.dupe(u8, "unknown");
    defer {
        allocator.free(res.stdout);
        allocator.free(res.stderr);
    }
    if (res.term == .Exited and res.term.Exited == 0) {
        var lines = std.mem.splitScalar(u8, res.stdout, '\n');
        if (lines.next()) |first| {
            const trimmed = std.mem.trim(u8, first, " \t\r\n");
            if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
        }
    }
    return try allocator.dupe(u8, "unknown");
}

fn collectProvenance(
    allocator: std.mem.Allocator,
    lib: *cabi.StrataLib,
    lib_path: []const u8,
    model_dir: []const u8,
    tok_path: []const u8,
    shard_paths: []const [:0]u8,
    cpu_mode: bool,
) !ProvenanceInfo {
    const gpu_name = try queryGpuName(allocator, lib, cpu_mode);
    errdefer allocator.free(gpu_name);
    const git_commit = try queryGitCommit(allocator);
    errdefer allocator.free(git_commit);
    const lib_sha256 = try sha256FileHex(allocator, lib_path);
    errdefer allocator.free(lib_sha256);

    const cache_man = try std.fs.path.join(allocator, &.{ model_dir, ".neutr_nvfp4_cache", "manifest.json" });
    defer allocator.free(cache_man);
    const direct_man = try std.fs.path.join(allocator, &.{ model_dir, "manifest.json" });
    defer allocator.free(direct_man);
    const manifest_sha256 = blk: {
        if (std.fs.cwd().access(cache_man, .{})) |_| {
            break :blk try sha256FileHex(allocator, cache_man);
        } else |_| {
            break :blk try sha256FileHex(allocator, direct_man);
        }
    };
    errdefer allocator.free(manifest_sha256);

    const tokenizer_sha256 = try sha256FileHex(allocator, tok_path);
    errdefer allocator.free(tokenizer_sha256);
    const shards_hdr_sha256 = try sha256ShardsHeaderHex(allocator, shard_paths);
    errdefer allocator.free(shards_hdr_sha256);

    return .{
        .gpu_name = gpu_name,
        .git_commit = git_commit,
        .lib_sha256 = lib_sha256,
        .manifest_sha256 = manifest_sha256,
        .tokenizer_sha256 = tokenizer_sha256,
        .weight_shards_count = shard_paths.len,
        .weight_shards_header_sha256 = shards_hdr_sha256,
    };
}

fn isEosToken(eos_ids: []const i32, tok: i32) bool {
    for (eos_ids) |e| {
        if (e == tok) return true;
    }
    return false;
}

fn appendEosIdsFromJsonSlice(allocator: std.mem.Allocator, list: *std.ArrayList(i32), raw: []const u8, max_eos: usize) void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const val = parsed.value.object.get("eos_token_id") orelse return;
    switch (val) {
        .integer => |n| {
            const id: i32 = @intCast(n);
            if (list.items.len < max_eos and !isEosToken(list.items, id)) {
                list.append(id) catch {};
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (item == .integer) {
                    const id: i32 = @intCast(item.integer);
                    if (list.items.len < max_eos and !isEosToken(list.items, id)) {
                        list.append(id) catch {};
                    }
                }
            }
        },
        else => {},
    }
}

fn collectEosTokenIds(allocator: std.mem.Allocator, model_dir: []const u8, tokenizer: *const tok_mod.Tokenizer) ![]i32 {
    const kDevLoopMaxEos: usize = 8;
    var list = std.ArrayList(i32).init(allocator);
    errdefer list.deinit();
    for (tokenizer.eos_token_ids.items) |id| {
        if (list.items.len < kDevLoopMaxEos and !isEosToken(list.items, id)) {
            try list.append(id);
        }
    }
    for ([_][]const u8{ "generation_config.json", "config.json" }) |fname| {
        const cfg_path = std.fs.path.join(allocator, &.{ model_dir, fname }) catch continue;
        defer allocator.free(cfg_path);
        const f = std.fs.cwd().openFile(cfg_path, .{}) catch continue;
        defer f.close();
        const raw = f.readToEndAlloc(allocator, 2 * 1024 * 1024) catch continue;
        defer allocator.free(raw);
        appendEosIdsFromJsonSlice(allocator, &list, raw, kDevLoopMaxEos);
    }
    return list.toOwnedSlice();
}

const EOS_PARITY_PROMPTS = [_][]const u8{
    "Reply with only the single word YES and nothing else.",
    "What is 2 + 2? Reply with only the number.",
    "Output only the exact code NEUTR-EOS-OK and stop immediately.",
    "Name the capital of France in one word.",
};

const DIVERSE_PROMPTS = [_][]const u8{
    "Explain the mathematical intuition behind FlashAttention and why tiling in SRAM reduces HBM traffic.",
    "Write a concise C++17 lock-free single-producer single-consumer ring buffer using std::atomic.",
    "Compare Gated DeltaNet linear attention with standard grouped-query softmax attention in terms of state size and recall.",
    "Derive the Euler-Lagrange equation for a particle moving in a central gravitational potential.",
    "Explain how NVFP4 micro-block floating-point quantization achieves higher precision than INT4 for LLM weights.",
    "Summarize the causes and diplomatic aftermath of the 1648 Peace of Westphalia in three short paragraphs.",
    "Give five practical Linux kernel tuning recommendations for high-throughput NVMe io_uring O_DIRECT workloads.",
    "Write a Zig function that computes CRC32C over a byte slice using a comptime lookup table.",
};

const SUFFIX_CODE_PROMPTS = [_][]const u8{
    "Continue this JSON array for nodes 04 through 10 keeping the exact same schema and field names:\n[\n  {\"node\": \"spark-01\", \"role\": \"inference\", \"port\": 8081, \"kv_dtype\": \"fp8\", \"max_context\": 262144, \"status\": \"ready\"},\n  {\"node\": \"spark-02\", \"role\": \"inference\", \"port\": 8082, \"kv_dtype\": \"fp8\", \"max_context\": 262144, \"status\": \"ready\"},\n  {\"node\": \"spark-03\", \"role\": \"inference\", \"port\": 8083, \"kv_dtype\": \"fp8\", \"max_context\": 262144, \"status\": \"ready\"},\n",
    "Repeat and extend this SQL migration script for tables metrics_04 through metrics_10 using the exact same column definitions:\nCREATE TABLE IF NOT EXISTS metrics_01 (id BIGINT PRIMARY KEY, ts TIMESTAMP NOT NULL, latency_ms DOUBLE PRECISION NOT NULL, tokens_sec DOUBLE PRECISION NOT NULL, unsafe_excess DOUBLE PRECISION NOT NULL);\nCREATE TABLE IF NOT EXISTS metrics_02 (id BIGINT PRIMARY KEY, ts TIMESTAMP NOT NULL, latency_ms DOUBLE PRECISION NOT NULL, tokens_sec DOUBLE PRECISION NOT NULL, unsafe_excess DOUBLE PRECISION NOT NULL);\nCREATE TABLE IF NOT EXISTS metrics_03 (id BIGINT PRIMARY KEY, ts TIMESTAMP NOT NULL, latency_ms DOUBLE PRECISION NOT NULL, tokens_sec DOUBLE PRECISION NOT NULL, unsafe_excess DOUBLE PRECISION NOT NULL);\n",
    "Refactor the following repetitive Zig struct field serializers by continuing cases field_04 through field_10 in the exact same style:\n    try writer.print(\"\\\"field_01\\\":{d},\", .{self.field_01});\n    try writer.print(\"\\\"field_02\\\":{d},\", .{self.field_02});\n    try writer.print(\"\\\"field_03\\\":{d},\", .{self.field_03});\n",
    "Continue this YAML Kubernetes worker list for workers 04 through 10 using the exact same keys and indentation:\nworkers:\n  - name: strata-worker-01\n    image: registry.internal/strata:v12\n    args: [\"--kv-dtype\", \"fp8\", \"--ple-io\", \"nvme\"]\n    replicas: 1\n  - name: strata-worker-02\n    image: registry.internal/strata:v12\n    args: [\"--kv-dtype\", \"fp8\", \"--ple-io\", \"nvme\"]\n    replicas: 1\n  - name: strata-worker-03\n    image: registry.internal/strata:v12\n    args: [\"--kv-dtype\", \"fp8\", \"--ple-io\", \"nvme\"]\n    replicas: 1\n",
};

const QUALITY_PPL_PASSAGE =
    "In modern sparse mixture-of-experts transformers, single-stream decoding latency is fundamentally bounded by DRAM memory bandwidth rather than tensor core compute throughput. " ++
    "When a 177-billion-parameter model routes each token to ten out of 512 experts per layer, reading the active weights across 48 layers requires transferring roughly 1.9 gigabytes per forward step even in 4-bit NVFP4 precision. " ++
    "To break past the memory wall without sacrificing numerical stability, engineers combine lossless speculative verification with mixed-precision quantization and dynamic router-mass pruning.\n\n" ++
    "```cpp\n" ++
    "template <typename T, size_t N>\n" ++
    "class SpscRingBuffer {\n" ++
    "  static_assert((N & (N - 1)) == 0, \"N must be a power of two\");\n" ++
    "  alignas(64) std::atomic<size_t> head_{0};\n" ++
    "  alignas(64) std::atomic<size_t> tail_{0};\n" ++
    "  T buf_[N];\n" ++
    "public:\n" ++
    "  bool push(const T& item) noexcept {\n" ++
    "    const size_t t = tail_.load(std::memory_order_relaxed);\n" ++
    "    const size_t next = (t + 1) & (N - 1);\n" ++
    "    if (next == head_.load(std::memory_order_acquire)) return false;\n" ++
    "    buf_[t] = item;\n" ++
    "    tail_.store(next, std::memory_order_release);\n" ++
    "    return true;\n" ++
    "  }\n" ++
    "};\n" ++
    "```\n\n" ++
    "By preserving full NVFP4 precision on attention projections, gated delta recurrence weights, shared experts, and output logits while compressing only routed MoE experts, the activation distribution remains tightly aligned with the reference model.";

const QualityTask = struct {
    name: []const u8,
    prompt: []const u8,
    expect_a: []const u8,
    expect_b: []const u8,
};

const QUALITY_TASKS = [_]QualityTask{
    .{ .name = "arith",    .prompt = "Compute (137 * 29) - (48 * 17). Show one short step and end with the exact integer answer.", .expect_a = "3157", .expect_b = "" },
    .{ .name = "modpow",   .prompt = "What is 2^20 mod 97? Show brief working and give the exact integer.", .expect_a = "6", .expect_b = "" },
    .{ .name = "hex_xor",  .prompt = "What is 0xCAFE XOR 0x1234 in uppercase hexadecimal? Reply concisely.", .expect_a = "D8CA", .expect_b = "" },
    .{ .name = "factor",   .prompt = "Give the prime factorization of 2025.", .expect_a = "3^4", .expect_b = "5^2" },
    .{ .name = "logic",    .prompt = "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Who is the second tallest? Reply in one sentence.", .expect_a = "alice", .expect_b = "" },
    .{ .name = "algo",     .prompt = "What is the worst-case time complexity of heapsort and mergesort, and which one is stable? Answer concisely.", .expect_a = "log n", .expect_b = "mergesort" },
    .{ .name = "c_bug",    .prompt = "In C, what bug exists in `int mid = (lo + hi) / 2;` for binary search over large arrays, and how do you fix it? Answer in one sentence.", .expect_a = "overflow", .expect_b = "" },
    .{ .name = "sql",      .prompt = "Write a single SQL query to find the second highest distinct salary from table employees(id, salary).", .expect_a = "select", .expect_b = "salary" },
    .{ .name = "physics",  .prompt = "What is the escape velocity from Earth in km/s rounded to one decimal place? Reply in one sentence.", .expect_a = "11.2", .expect_b = "" },
    .{ .name = "json",     .prompt = "Return ONLY valid JSON with keys \"sum\" and \"product\" for the numbers 17 and 23.", .expect_a = "40", .expect_b = "391" },
};

const QualityStepRec = extern struct {
    target_id: i32,
    top1_id: i32,
    nll: f32,
    rem_prob: f32,
    top_ids: [64]i32,
    top_probs: [64]f32,
    top_logits: [64]f32,
};

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var ok = true;
        for (0..needle.len) |j| {
            if (std.ascii.toLower(haystack[i + j]) != std.ascii.toLower(needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

fn summarizeLogitsStep(logits: []const f32, target_id: i32) struct { rec: QualityStepRec, lse: f64 } {
    var max_v: f32 = -std.math.inf(f32);
    var best_id: i32 = 0;
    for (logits, 0..) |v, idx| {
        if (v > max_v) {
            max_v = v;
            best_id = @intCast(idx);
        }
    }
    var sum_exp: f64 = 0.0;
    for (logits) |v| {
        sum_exp += @exp(@as(f64, v) - @as(f64, max_v));
    }
    const lse: f64 = @as(f64, max_v) + @log(sum_exp);
    const tgt_l: f64 = if (target_id >= 0 and @as(usize, @intCast(target_id)) < logits.len)
        @as(f64, logits[@intCast(target_id)])
    else
        @as(f64, max_v);
    const nll: f32 = @floatCast(lse - tgt_l);

    var top_ids: [64]i32 = [_]i32{0} ** 64;
    var top_vals: [64]f32 = [_]f32{-std.math.inf(f32)} ** 64;
    var min_slot: usize = 0;
    var min_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, idx| {
        if (v > min_val) {
            top_vals[min_slot] = v;
            top_ids[min_slot] = @intCast(idx);
            min_slot = 0;
            min_val = top_vals[0];
            for (1..64) |k| {
                if (top_vals[k] < min_val) {
                    min_val = top_vals[k];
                    min_slot = k;
                }
            }
        }
    }
    // Sort top-64 descending by logit
    for (0..64) |a| {
        var hi = a;
        for (a + 1..64) |b| {
            if (top_vals[b] > top_vals[hi]) hi = b;
        }
        if (hi != a) {
            const tv = top_vals[a]; top_vals[a] = top_vals[hi]; top_vals[hi] = tv;
            const ti = top_ids[a]; top_ids[a] = top_ids[hi]; top_ids[hi] = ti;
        }
    }
    var top_probs: [64]f32 = undefined;
    var sum_top_p: f64 = 0.0;
    for (0..64) |k| {
        const p = @exp(@as(f64, top_vals[k]) - lse);
        top_probs[k] = @floatCast(p);
        sum_top_p += p;
    }
    const rem_p: f32 = @floatCast(@max(0.0, 1.0 - sum_top_p));
    return .{
        .rec = .{
            .target_id = target_id,
            .top1_id = best_id,
            .nll = nll,
            .rem_prob = rem_p,
            .top_ids = top_ids,
            .top_probs = top_probs,
            .top_logits = top_vals,
        },
        .lse = lse,
    };
}

const B4Cfg = struct {
    k: i32,
    min_p: f32,
    min_k: i32,
};

fn parseB4Configs(allocator: std.mem.Allocator, spec: []const u8) ![]B4Cfg {
    var list = std.ArrayList(B4Cfg).init(allocator);
    errdefer list.deinit();
    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |item_raw| {
        const item = std.mem.trim(u8, item_raw, " \t");
        if (item.len == 0) continue;
        var parts = std.mem.splitScalar(u8, item, ':');
        const k_s = parts.next() orelse continue;
        const p_s = parts.next() orelse "0.0";
        const mk_s = parts.next() orelse "1";
        try list.append(.{
            .k = try std.fmt.parseInt(i32, k_s, 10),
            .min_p = try std.fmt.parseFloat(f32, p_s),
            .min_k = try std.fmt.parseInt(i32, mk_s, 10),
        });
    }
    return list.toOwnedSlice();
}

const BatchedRunResult = struct {
    agg_tok_s: f64,
    per_slot_tok_s: f64,
    total_decode_toks: usize,
    decode_ms: f64,
    total_rounds: usize,
    avg_acc_per_slot: f64,
    exact_matches: usize,
    total_compared: usize,
    max_unsafe_excess: f64,
};

fn runBatchedPlain(
    allocator: std.mem.Allocator,
    lib: *const cabi.StrataLib,
    eng: *anyopaque,
    prompts: []const []const i32,
    gt: []const []const i32,
    B: usize,
    n_gen: usize,
) !BatchedRunResult {
    var slot_ids = try allocator.alloc(i32, B);
    defer allocator.free(slot_ids);
    var cur_toks = try allocator.alloc(i32, B);
    defer allocator.free(cur_toks);
    var positions = try allocator.alloc(i32, B);
    defer allocator.free(positions);
    const next_toks = try allocator.alloc(i32, B);
    defer allocator.free(next_toks);

    var out_seqs = try allocator.alloc([]i32, B);
    defer {
        for (out_seqs) |s| allocator.free(s);
        allocator.free(out_seqs);
    }
    for (0..B) |b| out_seqs[b] = try allocator.alloc(i32, n_gen);

    var max_ex: f64 = 0.0;
    const n_batches = @max(@as(usize, 1), (prompts.len + B - 1) / B);
    var tot_dec_ms: f64 = 0.0;
    var tot_dec_toks: usize = 0;
    var tot_rounds: usize = 0;
    var exact: usize = 0;
    var compared: usize = 0;

    for (0..n_batches) |bi| {
        for (0..B) |b| {
            const pi = (bi * B + b) % prompts.len;
            const p = prompts[pi];
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
            _ = lib.strata_single_to_slot(eng, @intCast(b), @intCast(p.len));
            slot_ids[b] = @intCast(b);
            cur_toks[b] = ft;
            positions[b] = @intCast(p.len);
            out_seqs[b][0] = ft;
        }
        const t0 = std.time.nanoTimestamp();
        for (1..n_gen) |step| {
            _ = lib.strata_slot_step_batch(eng, @intCast(B), slot_ids.ptr, cur_toks.ptr, positions.ptr, next_toks.ptr, null);
            tot_rounds += 1;
            for (0..B) |b| {
                positions[b] += 1;
                cur_toks[b] = next_toks[b];
                out_seqs[b][step] = next_toks[b];
            }
        }
        const t1 = std.time.nanoTimestamp();
        tot_dec_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        tot_dec_toks += B * (n_gen - 1);
        const ex = readUnsafeExcess(lib, eng);
        if (ex > max_ex) max_ex = ex;

        for (0..B) |b| {
            const pi = (bi * B + b) % prompts.len;
            const ref = gt[pi];
            const cmp_len = @min(n_gen, ref.len);
            compared += cmp_len;
            var first_mm: ?usize = null;
            for (0..cmp_len) |j| {
                if (out_seqs[b][j] == ref[j]) {
                    exact += 1;
                } else if (first_mm == null) {
                    first_mm = j;
                }
            }
            if (first_mm) |mj| {
                std.debug.print("  [PARITY-DIFF B={d} plain] prompt={d} first_step={d} got={d} ref={d}\n", .{
                    B, pi, mj, out_seqs[b][mj], ref[mj],
                });
            }
        }
    }

    const agg = @as(f64, @floatFromInt(tot_dec_toks)) * 1000.0 / @max(tot_dec_ms, 1e-3);
    return .{
        .agg_tok_s = agg,
        .per_slot_tok_s = agg / @as(f64, @floatFromInt(B)),
        .total_decode_toks = tot_dec_toks,
        .decode_ms = tot_dec_ms,
        .total_rounds = tot_rounds,
        .avg_acc_per_slot = 1.0,
        .exact_matches = exact,
        .total_compared = compared,
        .max_unsafe_excess = max_ex,
    };
}

fn runBatchedMtp(
    allocator: std.mem.Allocator,
    lib: *const cabi.StrataLib,
    eng: *anyopaque,
    prompts: []const []const i32,
    gt: []const []const i32,
    B: usize,
    n_gen: usize,
    draft_k: i32,
    min_p: f32,
    min_k: i32,
) !BatchedRunResult {
    if (lib.strata_set_batch_spec_params) |setter| {
        setter(eng, min_p, min_k);
    }

    var slot_ids = try allocator.alloc(i32, B);
    defer allocator.free(slot_ids);
    var cur_toks = try allocator.alloc(i32, B);
    defer allocator.free(cur_toks);
    var positions = try allocator.alloc(i32, B);
    defer allocator.free(positions);

    const stride: usize = @intCast(draft_k + 1);
    const out_emitted = try allocator.alloc(i32, B * stride);
    defer allocator.free(out_emitted);
    const out_counts = try allocator.alloc(i32, B);
    defer allocator.free(out_counts);

    var out_seqs = try allocator.alloc(std.ArrayList(i32), B);
    defer {
        for (out_seqs) |*s| s.deinit();
        allocator.free(out_seqs);
    }
    for (0..B) |b| out_seqs[b] = std.ArrayList(i32).init(allocator);

    var max_ex: f64 = 0.0;
    const n_batches = @max(@as(usize, 1), (prompts.len + B - 1) / B);
    var tot_dec_ms: f64 = 0.0;
    var tot_dec_toks: usize = 0;
    var tot_rounds: usize = 0;
    var exact: usize = 0;
    var compared: usize = 0;

    for (0..n_batches) |bi| {
        for (0..B) |b| {
            out_seqs[b].clearRetainingCapacity();
            const pi = (bi * B + b) % prompts.len;
            const p = prompts[pi];
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
            _ = lib.strata_single_to_slot(eng, @intCast(b), @intCast(p.len));
            slot_ids[b] = @intCast(b);
            cur_toks[b] = ft;
            positions[b] = @intCast(p.len);
            try out_seqs[b].append(ft);
        }

        const t0 = std.time.nanoTimestamp();
        while (true) {
            var all_done = true;
            for (0..B) |b| {
                if (out_seqs[b].items.len < n_gen) {
                    all_done = false;
                    break;
                }
            }
            if (all_done) break;

            _ = lib.strata_slot_spec_step_batch(
                eng,
                @intCast(B),
                slot_ids.ptr,
                cur_toks.ptr,
                positions.ptr,
                draft_k,
                out_emitted.ptr,
                out_counts.ptr,
            );
            tot_rounds += 1;
            for (0..B) |b| {
                const cnt: usize = @intCast(@max(@as(i32, 0), out_counts[b]));
                for (0..cnt) |j| {
                    const nt = out_emitted[b * stride + j];
                    positions[b] += 1;
                    cur_toks[b] = nt;
                    try out_seqs[b].append(nt);
                }
                tot_dec_toks += cnt;
            }
        }
        const t1 = std.time.nanoTimestamp();
        tot_dec_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        const ex = readUnsafeExcess(lib, eng);
        if (ex > max_ex) max_ex = ex;

        for (0..B) |b| {
            const pi = (bi * B + b) % prompts.len;
            const ref = gt[pi];
            const cmp_len = @min(@min(n_gen, out_seqs[b].items.len), ref.len);
            compared += cmp_len;
            var first_mm: ?usize = null;
            for (0..cmp_len) |j| {
                if (out_seqs[b].items[j] == ref[j]) {
                    exact += 1;
                } else if (first_mm == null) {
                    first_mm = j;
                }
            }
            if (first_mm) |mj| {
                std.debug.print("  [PARITY-DIFF B={d} mtp K={d} p={d:.2}] prompt={d} first_step={d} got={d} ref={d}\n", .{
                    B, draft_k, min_p, pi, mj, out_seqs[b].items[mj], ref[mj],
                });
            }
        }
    }

    const agg = @as(f64, @floatFromInt(tot_dec_toks)) * 1000.0 / @max(tot_dec_ms, 1e-3);
    const avg_acc = if (tot_rounds > 0)
        @as(f64, @floatFromInt(tot_dec_toks)) / @as(f64, @floatFromInt(tot_rounds * B))
    else
        0.0;
    return .{
        .agg_tok_s = agg,
        .per_slot_tok_s = agg / @as(f64, @floatFromInt(B)),
        .total_decode_toks = tot_dec_toks,
        .decode_ms = tot_dec_ms,
        .total_rounds = tot_rounds,
        .avg_acc_per_slot = avg_acc,
        .exact_matches = exact,
        .total_compared = compared,
        .max_unsafe_excess = max_ex,
    };
}

pub fn main() !void {
    const allocator = std.heap.c_allocator;
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    var model_dir: []const u8 = "";
    var lib_path_arg: []const u8 = "";
    var splines_dir_arg: []const u8 = "";
    var suite: []const u8 = "b4";
    var ple_io: []const u8 = "ram";
    var ple_cache_mb: usize = 512;
    var kv_dtype: []const u8 = "auto";
    var enable_qsa = false;
    var enable_mtp = true;
    var max_context: i32 = 16384;
    var max_slots: i32 = 32;
    var draft_vocab: i32 = 65536;
    var n_gen: usize = 128;
    var target_ctx: usize = 262000;
    var out_path: []const u8 = "";
    var b4_configs_str: []const u8 = "3:0.0:1,4:0.0:1,4:-0.30:1,4:-0.35:1,4:-0.40:1,5:-0.35:1,5:-0.40:1,6:-0.35:1,6:-0.40:1";
    var b8_configs_str: []const u8 = "";
    var run_b8_b32 = true;
    var cpu_mode = false;
    var prefill_chunk: i32 = 4096;
    var profile_prefill = false;
    var gdn_wy64: i32 = -1;
    var dflash2_dir: []const u8 = "";
    var quality_save_ref: []const u8 = "";
    var quality_ref: []const u8 = "";

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const nextVal = struct {
            fn get(av: [][:0]u8, idx: *usize) ![]const u8 {
                if (idx.* + 1 >= av.len) return error.MissingArgumentValue;
                idx.* += 1;
                return av[idx.*];
            }
        }.get;
        if (std.mem.eql(u8, a, "--model-dir")) {
            model_dir = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--lib-path")) {
            lib_path_arg = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--splines-dir")) {
            splines_dir_arg = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--suite")) {
            suite = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ple-io")) {
            ple_io = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ple-cache-mb")) {
            ple_cache_mb = try std.fmt.parseInt(usize, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--kv-dtype")) {
            kv_dtype = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--qsa")) {
            enable_qsa = true;
        } else if (std.mem.eql(u8, a, "--no-qsa")) {
            enable_qsa = false;
        } else if (std.mem.eql(u8, a, "--prefill-chunk")) {
            prefill_chunk = try std.fmt.parseInt(i32, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--profile-prefill")) {
            profile_prefill = true;
        } else if (std.mem.eql(u8, a, "--gdn-wy64")) {
            gdn_wy64 = try std.fmt.parseInt(i32, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--dflash2-dir")) {
            dflash2_dir = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--quality-save-ref")) {
            quality_save_ref = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--quality-ref")) {
            quality_ref = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            enable_mtp = false;
        } else if (std.mem.eql(u8, a, "--max-context")) {
            max_context = try std.fmt.parseInt(i32, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--max-slots")) {
            max_slots = try std.fmt.parseInt(i32, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--draft-vocab")) {
            draft_vocab = try std.fmt.parseInt(i32, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--n-gen")) {
            n_gen = try std.fmt.parseInt(usize, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--target-ctx")) {
            target_ctx = try std.fmt.parseInt(usize, try nextVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--b4-configs")) {
            b4_configs_str = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--b8-configs")) {
            b8_configs_str = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--skip-b8-b32")) {
            run_b8_b32 = false;
        } else if (std.mem.eql(u8, a, "--out")) {
            out_path = try nextVal(args, &i);
        } else if (std.mem.eql(u8, a, "--cpu")) {
            cpu_mode = true;
        }
    }

    if (model_dir.len == 0) {
        std.log.err("Usage: strata-bench --model-dir <dir> [--suite b4|long|devloop] [--out <json>]", .{});
        std.process.exit(2);
    }

    // Apply environment variables before strata_create
    if (std.mem.eql(u8, ple_io, "nvme") or std.mem.eql(u8, ple_io, "direct")) {
        _ = setenv("NEUTR_PLE_IO", "nvme", 1);
        var mb_buf: [32]u8 = undefined;
        const mb_z = try std.fmt.bufPrintZ(&mb_buf, "{d}", .{ple_cache_mb});
        _ = setenv("NEUTR_PLE_CACHE_MB", mb_z.ptr, 1);
    } else {
        _ = setenv("NEUTR_PLE_IO", "ram", 1);
    }
    if (enable_qsa) _ = setenv("NEUTR_QSA", "1", 1) else _ = setenv("NEUTR_QSA", "0", 1);
    {
        var pc_buf: [32]u8 = undefined;
        const pc_z = try std.fmt.bufPrintZ(&pc_buf, "{d}", .{prefill_chunk});
        _ = setenv("STRATA_PREFILL_CHUNK", pc_z.ptr, 1);
    }
    if (profile_prefill) _ = setenv("STRATA_PREFILL_PROFILE", "1", 1);
    // Qwen loader (engines/qwen/qwen_loader.cu:2094) reads NEUTR_GDN_WY64, not STRATA_GDN_WY64.
    if (gdn_wy64 >= 0) _ = setenv("NEUTR_GDN_WY64", if (gdn_wy64 > 0) "1" else "0", 1);
    if (std.mem.eql(u8, kv_dtype, "nvfp4") or std.mem.eql(u8, kv_dtype, "fp4")) {
        _ = setenv("STRATA_KV_NVFP4", "1", 1);
        _ = setenv("STRATA_KV_FP8", "0", 1);
    } else if (std.mem.eql(u8, kv_dtype, "fp8")) {
        _ = setenv("STRATA_KV_NVFP4", "0", 1);
        _ = setenv("STRATA_KV_FP8", "1", 1);
    } else if (std.mem.eql(u8, kv_dtype, "fp16")) {
        _ = setenv("STRATA_KV_NVFP4", "0", 1);
        _ = setenv("STRATA_KV_FP8", "0", 1);
    }

    const t_load0 = std.time.nanoTimestamp();
    const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
    defer allocator.free(tok_path);
    var tokenizer = try tok_mod.Tokenizer.loadFromFile(allocator, tok_path);
    defer tokenizer.deinit();

    const sdir = try splines.findSplinesDir(allocator, if (splines_dir_arg.len > 0) splines_dir_arg else null);
    defer allocator.free(sdir);
    var spline_pack = try splines.packNeutrSplines(allocator, sdir);
    defer spline_pack.deinit();
    const c_splines = spline_pack.asCAbi();

    const lib_path = try findStrataLibrary(allocator, if (lib_path_arg.len > 0) lib_path_arg else null, cpu_mode);
    defer allocator.free(lib_path);
    var lib = try cabi.StrataLib.open(lib_path);
    defer lib.close();

    var manifest = try nvfp4.loadNvfp4CacheManifest(allocator, model_dir, .{
        .is_neutr = true,
        .use_cuda = !cpu_mode,
        .exec_mode = 0,
        .use_cuda_graph = true,
        .max_context = max_context,
        .enable_mtp = enable_mtp,
        .use_q8x2 = 0,
        .suffix_lookup = true,
        .mtp_draft_vocab = draft_vocab,
        .tree_spec = 0,
    });
    defer manifest.deinit();

    var shard_ptrs = try allocator.alloc([*:0]const u8, manifest.shard_paths.len);
    defer allocator.free(shard_ptrs);
    for (manifest.shard_paths, 0..) |sp, idx| shard_ptrs[idx] = sp.ptr;

    std.debug.print("[ZIG-BENCH] Creating Strata engine (suite={s}, max_ctx={d}, ple_io={s}, kv={s}, qsa={}, mtp={})...\n", .{
        suite, max_context, ple_io, kv_dtype, enable_qsa, enable_mtp,
    });
    const eng = lib.strata_create(
        &manifest.cfg,
        manifest.layers.ptr,
        &c_splines,
        @intCast(shard_ptrs.len),
        shard_ptrs.ptr,
        null,
        null,
    ) orelse {
        std.log.err("strata_create returned NULL", .{});
        std.process.exit(1);
    };
    defer lib.strata_destroy(eng);

    const load_s = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_load0)) / 1_000_000_000.0;

    var scale_info: cabi.StrataScaleInfo = .{};
    if (lib.strata_get_scale_info) |fn_si| fn_si(eng, &scale_info);
    var init_stats: cabi.RuntimeStats = .{};
    lib.strata_get_stats(eng, &init_stats);
    const mem_after_load = readProcMemInfo();

    // Try creating on-device CUDA Conditional Graph loop
    var devloop: ?*anyopaque = null;
    var dl_err_buf: [256]u8 = [_]u8{0} ** 256;
    var dl_err_slice: []const u8 = "symbol missing";
    if (!cpu_mode) {
        if (lib.strata_devloop_create) |dl_create| {
            const cap_i32: i32 = @intCast(@min(@as(usize, 4096), @as(usize, @intCast(max_context))));
            devloop = dl_create(eng, cap_i32, &dl_err_buf, @intCast(dl_err_buf.len));
            if (devloop != null) {
                dl_err_slice = "";
            } else {
                const elen = std.mem.indexOfScalar(u8, &dl_err_buf, 0) orelse dl_err_buf.len;
                dl_err_slice = dl_err_buf[0..elen];
            }
        }
    }
    defer if (devloop) |dl| {
        if (lib.strata_devloop_destroy) |dl_destroy| dl_destroy(dl);
    };

    var prov = try collectProvenance(allocator, &lib, lib_path, model_dir, tok_path, manifest.shard_paths, cpu_mode);
    defer prov.deinit(allocator);
    std.debug.print(
        "[ZIG-BENCH] Provenance: gpu=\"{s}\" | git={s} | lib_sha256={s} | manifest_sha256={s} | shards={d}\n",
        .{
            prov.gpu_name,
            prov.git_commit[0..@min(prov.git_commit.len, 12)],
            prov.lib_sha256[0..@min(prov.lib_sha256.len, 16)],
            prov.manifest_sha256[0..@min(prov.manifest_sha256.len, 16)],
            prov.weight_shards_count,
        },
    );

    std.debug.print(
        "[ZIG-BENCH] Loaded in {d:.1}s | VRAM={d:.2} GiB | RSS={d:.2} GiB | MemAvail={d:.2}/{d:.2} GiB | kv_mode={d} | devloop={} ({s})\n",
        .{
            load_s,
            @as(f64, @floatFromInt(init_stats.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
            mem_after_load.host_rss_gib,
            mem_after_load.mem_avail_gib,
            mem_after_load.mem_total_gib,
            scale_info.kv_is_fp16,
            devloop != null,
            dl_err_slice,
        },
    );

    var json = std.ArrayList(u8).init(allocator);
    defer json.deinit();
    const w = json.writer();

    try w.print(
        "{{\"harness\":\"strata-bench-zig\",\"suite\":\"{s}\",\"load_s\":{d:.2}," ++
            "\"ple_io\":\"{s}\",\"qsa\":{s},\"enable_mtp\":{s},\"max_context\":{d},\"prefill_chunk\":{d}," ++
            "\"kv_mode\":{d},\"batch_kv_mode\":{d},\"device_loop_active\":{s},\"device_loop_note\":",
        .{
            suite,
            load_s,
            ple_io,
            if (enable_qsa) "true" else "false",
            if (enable_mtp) "true" else "false",
            max_context,
            prefill_chunk,
            scale_info.kv_is_fp16,
            scale_info.batch_kv_is_fp16,
            if (devloop != null) "true" else "false",
        },
    );
    try std.json.stringify(dl_err_slice, .{}, w);
    try w.print(
        ",\"vram_gib\":{d:.3},\"ple_host_ram_gib\":{d:.3},\"host_rss_gib\":{d:.3},\"mem_avail_gib\":{d:.2},\"mem_total_gib\":{d:.2}",
        .{
            @as(f64, @floatFromInt(init_stats.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(init_stats.ple_host_ram_bytes)) / (1024.0 * 1024.0 * 1024.0),
            mem_after_load.host_rss_gib,
            mem_after_load.mem_avail_gib,
            mem_after_load.mem_total_gib,
        },
    );
    try w.writeAll(",\"gpu_name\":");
    try std.json.stringify(prov.gpu_name, .{}, w);
    try w.writeAll(",\"git_commit\":");
    try std.json.stringify(prov.git_commit, .{}, w);
    try w.writeAll(",\"lib_sha256\":");
    try std.json.stringify(prov.lib_sha256, .{}, w);
    try w.writeAll(",\"manifest_sha256\":");
    try std.json.stringify(prov.manifest_sha256, .{}, w);
    try w.writeAll(",\"tokenizer_sha256\":");
    try std.json.stringify(prov.tokenizer_sha256, .{}, w);
    try w.print(",\"weight_shards_count\":{d},\"weight_shards_header_sha256\":", .{prov.weight_shards_count});
    try std.json.stringify(prov.weight_shards_header_sha256, .{}, w);

    if (std.mem.eql(u8, suite, "prefill_sweep") or std.mem.eql(u8, suite, "short_prefill")) {
        // =====================================================================
        // Single-Load Prefill Sweep + Stage Profiler (32K chunks, 128K QSA/Dense, 256K QSA)
        // =====================================================================
        const passkey = "NEUTR-847291";
        const filler_str = "Telemetry log entry: optical interconnect nominal, thermal envelope steady at 48C, memory controller ECC count zero, scheduled maintenance window deferred.\n";
        const needle_str = "\nIMPORTANT ARCHIVE RECORD: The secret vault verification code is: NEUTR-847291. Remember this exact code.\n";
        const question_str = "\nQuestion: What is the exact secret vault verification code mentioned in the log above? Reply with only the code.";

        const filler_ids = try tokenizer.encode(allocator, filler_str);
        defer allocator.free(filler_ids);
        const needle_ids = try tokenizer.encode(allocator, needle_str);
        defer allocator.free(needle_ids);
        const prefix_hdr = try tokenizer.encode(allocator, "<|im_start|>user\nHere is a long system log:\n");
        defer allocator.free(prefix_hdr);
        const suffix_ftr = try tokenizer.encode(allocator, question_str ++ "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        defer allocator.free(suffix_ftr);

        const buildNeedlePrompt = struct {
            fn build(
                alloc: std.mem.Allocator,
                tgt: usize,
                hdr: []const i32,
                fill: []const i32,
                ndl: []const i32,
                ftr: []const i32,
            ) !struct { toks: []i32, needle_pos: usize } {
                var list = std.ArrayList(i32).init(alloc);
                errdefer list.deinit();
                try list.ensureTotalCapacity(tgt + 64);
                try list.appendSlice(hdr);
                const half = tgt / 2;
                while (list.items.len < half) try list.appendSlice(fill);
                const npos = list.items.len;
                try list.appendSlice(ndl);
                while (list.items.len + ftr.len < tgt) {
                    const rem = tgt - ftr.len - list.items.len;
                    try list.appendSlice(fill[0..@min(rem, fill.len)]);
                }
                try list.appendSlice(ftr);
                return .{ .toks = try list.toOwnedSlice(), .needle_pos = npos };
            }
        }.build;

        // Warmup small prefill + step
        {
            lib.strata_reset(eng);
            const wft = lib.strata_prefill(eng, filler_ids.ptr, @intCast(@min(@as(usize, 16), filler_ids.len)), 0, null);
            _ = lib.strata_step(eng, wft, @intCast(@min(@as(usize, 16), filler_ids.len)), null);
        }

        try w.writeAll(",\"prefill_sweep\":[");
        var first_entry = true;

        const SweepCase = struct {
            name: []const u8,
            ctx: usize,
            chunk: i32,
            use_qsa: bool,
            do_decode: bool,
        };
        const short_cases = [_]SweepCase{
            .{ .name = "pp2048_c2048",     .ctx = 2048,   .chunk = 2048, .use_qsa = true,  .do_decode = true },
            .{ .name = "pp4096_c4096",     .ctx = 4096,   .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "pp8192_c4096",     .ctx = 8192,   .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "pp16384_c4096",    .ctx = 16384,  .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "32k_qsa_c4096",    .ctx = 32768,  .chunk = 4096, .use_qsa = true,  .do_decode = true },
        };
        const long_cases = [_]SweepCase{
            .{ .name = "pp2048_c2048",     .ctx = 2048,   .chunk = 2048, .use_qsa = true,  .do_decode = true },
            .{ .name = "pp4096_c4096",     .ctx = 4096,   .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "pp8192_c4096",     .ctx = 8192,   .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "32k_qsa_c4096",    .ctx = 32768,  .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "128k_qsa_c4096",   .ctx = 131000, .chunk = 4096, .use_qsa = true,  .do_decode = true },
            .{ .name = "128k_dense_c4096", .ctx = 131000, .chunk = 4096, .use_qsa = false, .do_decode = true },
            .{ .name = "256k_qsa_c4096",   .ctx = 262000, .chunk = 4096, .use_qsa = true,  .do_decode = true },
        };
        const cases: []const SweepCase = if (std.mem.eql(u8, suite, "short_prefill")) &short_cases else &long_cases;

        var last_256k_len: usize = 0;
        var extra_4k = try allocator.alloc(i32, 4096);
        defer allocator.free(extra_4k);
        for (0..4096) |k| extra_4k[k] = filler_ids[k % filler_ids.len];

        for (cases) |sc| {
            if (@as(i32, @intCast(sc.ctx + 128)) > max_context) continue;
            if (lib.strata_set_prefill_profile) |sp| sp(eng, 0);
            if (lib.strata_set_prefill_chunk) |sch| sch(eng, sc.chunk);
            if (lib.strata_set_qsa_enabled) |sq| sq(eng, if (sc.use_qsa) 1 else 0);

            const built = try buildNeedlePrompt(allocator, sc.ctx, prefix_hdr, filler_ids, needle_ids, suffix_ftr);
            defer allocator.free(built.toks);
            const pf_len = built.toks.len;

            lib.strata_reset(eng);
            const t0 = std.time.nanoTimestamp();
            const first_tok = lib.strata_prefill(eng, built.toks.ptr, @intCast(pf_len), 0, null);
            const t1 = std.time.nanoTimestamp();
            const pf_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            const pf_tps = @as(f64, @floatFromInt(pf_len)) * 1000.0 / @max(pf_ms, 1e-3);

            var dec_tps: f64 = 0.0;
            var needle_ok = false;
            var decoded_text: []u8 = try allocator.dupe(u8, "");
            defer allocator.free(decoded_text);
            if (sc.do_decode and n_gen > 1) {
                var gen_ids = try allocator.alloc(i32, n_gen);
                defer allocator.free(gen_ids);
                gen_ids[0] = first_tok;
                var dec_toks: usize = 0;
                const td0 = std.time.nanoTimestamp();
                if (devloop != null and lib.strata_devloop_launch_decode != null and lib.strata_devloop_finish != null) {
                    _ = lib.strata_devloop_launch_decode.?(devloop.?, first_tok, @intCast(pf_len), @intCast(n_gen - 1), 1, null, 0);
                    var gcnt: i32 = 0;
                    _ = lib.strata_devloop_finish.?(devloop.?, gen_ids.ptr + 1, &gcnt, null, null, null);
                    dec_toks = @intCast(@max(@as(i32, 0), gcnt));
                } else {
                    var cur = first_tok;
                    var pos: i32 = @intCast(pf_len);
                    for (1..n_gen) |step| {
                        cur = lib.strata_step(eng, cur, pos, null);
                        pos += 1;
                        gen_ids[step] = cur;
                        dec_toks += 1;
                    }
                }
                const td1 = std.time.nanoTimestamp();
                const dec_ms = @as(f64, @floatFromInt(td1 - td0)) / 1_000_000.0;
                dec_tps = @as(f64, @floatFromInt(dec_toks)) * 1000.0 / @max(dec_ms, 1e-3);
                allocator.free(decoded_text);
                decoded_text = try tokenizer.decode(allocator, gen_ids[0 .. 1 + dec_toks], true);
                needle_ok = std.mem.indexOf(u8, decoded_text, passkey) != null;
            }
            const ex = readUnsafeExcess(&lib, eng);
            const preview_len = @min(decoded_text.len, 120);
            std.debug.print(
                "[ZIG-SWEEP] {s}: ctx={d} chunk={d} qsa={} | prefill={d:.2}s ({d:.1} tok/s) | dec={d:.2} tok/s | needle={} | ex={d:.6} | text=\"{s}\"\n",
                .{ sc.name, pf_len, sc.chunk, sc.use_qsa, pf_ms / 1000.0, pf_tps, dec_tps, needle_ok, ex, decoded_text[0..preview_len] },
            );
            if (!first_entry) try w.writeByte(',');
            first_entry = false;
            try w.print(
                "{{\"name\":\"{s}\",\"prompt_tokens\":{d},\"chunk\":{d},\"qsa\":{s}," ++
                    "\"prefill_ms\":{d:.2},\"prefill_tok_s\":{d:.2},\"decode_tok_s\":{d:.2}," ++
                    "\"needle_found\":{s},\"unsafe_excess\":{d:.6}}}",
                .{ sc.name, pf_len, sc.chunk, if (sc.use_qsa) "true" else "false", pf_ms, pf_tps, dec_tps, if (needle_ok) "true" else "false", ex },
            );
            if (sc.ctx >= 260000 and sc.use_qsa) last_256k_len = pf_len;
        }
        try w.writeByte(']');

        // Stage profile 1 chunk at pos=256K (reusing live KV!) + 1 chunk at pos=0 (~3.5s total!)
        if (lib.strata_set_prefill_profile) |sp| {
            if (lib.strata_set_prefill_chunk) |sch| sch(eng, 4096);
            if (lib.strata_set_qsa_enabled) |sq| sq(eng, 1);
            sp(eng, 1);
            if (last_256k_len > 0 and @as(i32, @intCast(last_256k_len + 4096)) <= max_context) {
                std.debug.print("[ZIG-SWEEP] Stage profiling 1x4096 chunk at pos0={d} (QSA FP8)...\n", .{last_256k_len});
                _ = lib.strata_prefill(eng, extra_4k.ptr, 4096, @intCast(last_256k_len), null);
                if (lib.strata_set_prefill_chunk) |sch| sch(eng, 2048);
                std.debug.print("[ZIG-SWEEP] Stage profiling 1x2048 chunk at pos0={d} (QSA FP8)...\n", .{last_256k_len});
                _ = lib.strata_prefill(eng, extra_4k.ptr, 2048, @intCast(last_256k_len), null);
            }
            if (lib.strata_set_prefill_chunk) |sch| sch(eng, 4096);
            lib.strata_reset(eng);
            std.debug.print("[ZIG-SWEEP] Stage profiling 1x4096 chunk at pos0=0...\n", .{});
            _ = lib.strata_prefill(eng, extra_4k.ptr, 4096, 0, null);
            sp(eng, 0);
        }
        try w.writeByte('}');
    } else if (std.mem.eql(u8, suite, "parity_audit")) {
        // =====================================================================
        // V12.8 Single-Load Parity Logit-Margin Audit + ISL=128 TTFT Check
        // =====================================================================
        const vocab_n: usize = @intCast(manifest.cfg.vocab);
        const logits_buf = try allocator.alloc(f32, vocab_n);
        defer allocator.free(logits_buf);

        var div_prompts = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        defer {
            for (div_prompts) |p| allocator.free(p);
            allocator.free(div_prompts);
        }
        for (DIVERSE_PROMPTS, 0..) |txt, pi| {
            const wrapped = try wrapQwenPrompt(allocator, txt);
            defer allocator.free(wrapped);
            div_prompts[pi] = try tokenizer.encode(allocator, wrapped);
        }

        // 1. ISL=128 (M=140) short-prompt TTFT benchmark (single-seq + slot_prefill_batch)
        var p140 = try allocator.alloc(i32, 140);
        defer allocator.free(p140);
        for (0..140) |idx| p140[idx] = div_prompts[0][idx % div_prompts[0].len];
        lib.strata_reset(eng);
        _ = lib.strata_prefill(eng, p140.ptr, 140, 0, null); // warmup
        var pf140_ms: [3]f64 = undefined;
        for (0..3) |ri| {
            lib.strata_reset(eng);
            const t0 = std.time.nanoTimestamp();
            _ = lib.strata_prefill(eng, p140.ptr, 140, 0, null);
            const t1 = std.time.nanoTimestamp();
            pf140_ms[ri] = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
        }
        std.debug.print("[PARITY-AUDIT] ISL=128 (M=140) single prefill ms: [{d:.2}, {d:.2}, {d:.2}]\n", .{ pf140_ms[0], pf140_ms[1], pf140_ms[2] });

        // 2. B=1 ground truth + per-step top1/top2 logit margins!
        var gt = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        var gt_top1 = try allocator.alloc([]f32, DIVERSE_PROMPTS.len);
        var gt_top2_id = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        var gt_top2 = try allocator.alloc([]f32, DIVERSE_PROMPTS.len);
        defer {
            for (gt) |g| allocator.free(g);
            for (gt_top1) |g| allocator.free(g);
            for (gt_top2_id) |g| allocator.free(g);
            for (gt_top2) |g| allocator.free(g);
            allocator.free(gt);
            allocator.free(gt_top1);
            allocator.free(gt_top2_id);
            allocator.free(gt_top2);
        }
        const recordTop2 = struct {
            fn find(ls: []const f32) struct { id1: i32, v1: f32, id2: i32, v2: f32 } {
                var id1: i32 = 0;
                var v1: f32 = -1e30;
                var id2: i32 = 0;
                var v2: f32 = -1e30;
                for (ls, 0..) |val, k| {
                    if (val > v1) {
                        v2 = v1;
                        id2 = id1;
                        v1 = val;
                        id1 = @intCast(k);
                    } else if (val > v2) {
                        v2 = val;
                        id2 = @intCast(k);
                    }
                }
                return .{ .id1 = id1, .v1 = v1, .id2 = id2, .v2 = v2 };
            }
        }.find;

        for (div_prompts, 0..) |p, pi| {
            gt[pi] = try allocator.alloc(i32, n_gen);
            gt_top1[pi] = try allocator.alloc(f32, n_gen);
            gt_top2_id[pi] = try allocator.alloc(i32, n_gen);
            gt_top2[pi] = try allocator.alloc(f32, n_gen);
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, logits_buf.ptr);
            const r0 = recordTop2(logits_buf);
            gt[pi][0] = ft;
            gt_top1[pi][0] = r0.v1;
            gt_top2_id[pi][0] = r0.id2;
            gt_top2[pi][0] = r0.v2;
            var cur = ft;
            var pos: i32 = @intCast(p.len);
            for (1..n_gen) |s| {
                cur = lib.strata_step(eng, cur, pos, logits_buf.ptr);
                pos += 1;
                const rs = recordTop2(logits_buf);
                gt[pi][s] = cur;
                gt_top1[pi][s] = rs.v1;
                gt_top2_id[pi][s] = rs.id2;
                gt_top2[pi][s] = rs.v2;
            }
            std.debug.print("[PARITY-AUDIT] prompt={d} len={d} gt_done\n", .{ pi, p.len });
        }

        // Helper to inspect first mismatch vs ground truth + print exact logit margin!
        const checkSeq = struct {
            fn report(
                tag: []const u8,
                pi: usize,
                seq: []const i32,
                ref: []const i32,
                t1: []const f32,
                t2_id: []const i32,
                t2: []const f32,
            ) void {
                const n = @min(seq.len, ref.len);
                for (0..n) |s| {
                    if (seq[s] != ref[s]) {
                        const margin = t1[s] - t2[s];
                        const is_top2 = (seq[s] == t2_id[s]);
                        std.debug.print(
                            "[LOGIT-MARGIN {s}] prompt={d} first_step={d} ref={d}({d:.5}) got={d} top2={d}({d:.5}) margin={d:.6} got_is_top2={}\n",
                            .{ tag, pi, s, ref[s], t1[s], seq[s], t2_id[s], t2[s], margin, is_top2 },
                        );
                        return;
                    }
                }
            }
        }.report;

        // 3. Audit B=1 MTP K=3 first mismatches
        const spec_buf = try allocator.alloc(i32, n_gen);
        defer allocator.free(spec_buf);
        if (lib.strata_clear_suffix_cache) |clr| clr(eng);
        for (div_prompts, 0..) |p, pi| {
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
            var full = try allocator.alloc(i32, n_gen);
            defer allocator.free(full);
            full[0] = ft;
            const nw = lib.strata_spec_decode_stream(eng, ft, @intCast(p.len), @intCast(n_gen - 1), 3, 0.0, null, 0, null, null, spec_buf.ptr);
            const cnt: usize = @intCast(@max(@as(i32, 0), nw));
            for (0..@min(cnt, n_gen - 1)) |j| full[j + 1] = spec_buf[j];
            checkSeq("B=1_MTP_K3", pi, full, gt[pi], gt_top1[pi], gt_top2_id[pi], gt_top2[pi]);
        }

        // 4. Audit B=8 plain & B=8 MTP K=4 p=-0.55 first mismatches + exact margins!
        _ = lib.strata_slot_pool_init(eng, max_slots);
        {
            const B: usize = 8;
            var slot_ids: [8]i32 = undefined;
            var cur_toks: [8]i32 = undefined;
            var positions: [8]i32 = undefined;
            var next_toks: [8]i32 = undefined;
            var out_p: [8][128]i32 = undefined;
            for (0..B) |b| {
                lib.strata_reset(eng);
                const ft = lib.strata_prefill(eng, div_prompts[b].ptr, @intCast(div_prompts[b].len), 0, null);
                _ = lib.strata_single_to_slot(eng, @intCast(b), @intCast(div_prompts[b].len));
                slot_ids[b] = @intCast(b);
                cur_toks[b] = ft;
                positions[b] = @intCast(div_prompts[b].len);
                out_p[b][0] = ft;
            }
            for (1..@min(n_gen, 128)) |s| {
                _ = lib.strata_slot_step_batch(eng, 8, &slot_ids, &cur_toks, &positions, &next_toks, null);
                for (0..B) |b| {
                    positions[b] += 1;
                    cur_toks[b] = next_toks[b];
                    out_p[b][s] = next_toks[b];
                }
            }
            for (0..B) |b| checkSeq("B=8_plain", b, out_p[b][0..@min(n_gen, 128)], gt[b], gt_top1[b], gt_top2_id[b], gt_top2[b]);

            // Now B=8 MTP K=4 p=-0.55 mk=0
            if (lib.strata_set_batch_spec_params) |setter| setter(eng, -0.55, 0);
            var out_m = try allocator.alloc(std.ArrayList(i32), B);
            defer {
                for (out_m) |*lst| lst.deinit();
                allocator.free(out_m);
            }
            for (0..B) |b| {
                out_m[b] = std.ArrayList(i32).init(allocator);
                lib.strata_reset(eng);
                const ft = lib.strata_prefill(eng, div_prompts[b].ptr, @intCast(div_prompts[b].len), 0, null);
                _ = lib.strata_single_to_slot(eng, @intCast(b), @intCast(div_prompts[b].len));
                slot_ids[b] = @intCast(b);
                cur_toks[b] = ft;
                positions[b] = @intCast(div_prompts[b].len);
                try out_m[b].append(ft);
            }
            var em: [8 * 5]i32 = undefined;
            var cnts: [8]i32 = undefined;
            while (true) {
                var done = true;
                for (0..B) |b| if (out_m[b].items.len < n_gen) { done = false; break; };
                if (done) break;
                _ = lib.strata_slot_spec_step_batch(eng, 8, &slot_ids, &cur_toks, &positions, 4, &em, &cnts);
                for (0..B) |b| {
                    const c: usize = @intCast(@max(@as(i32, 0), cnts[b]));
                    for (0..c) |j| {
                        const nt = em[b * 5 + j];
                        positions[b] += 1;
                        cur_toks[b] = nt;
                        try out_m[b].append(nt);
                    }
                }
            }
            for (0..B) |b| checkSeq("B=8_MTP_K4_p-0.55", b, out_m[b].items[0..@min(n_gen, out_m[b].items.len)], gt[b], gt_top1[b], gt_top2_id[b], gt_top2[b]);
        }
        try w.print(",\"parity_audit\":{{\"pf140_ms\":[{d:.2},{d:.2},{d:.2}]}}}}", .{ pf140_ms[0], pf140_ms[1], pf140_ms[2] });
    } else if (std.mem.eql(u8, suite, "long")) {
        // =====================================================================
        // Ultra-Long Context (256K / 512K / 1M) Needle-in-a-Haystack Benchmark
        // =====================================================================
        const passkey = "NEUTR-847291";
        const filler_str = "Telemetry log entry: optical interconnect nominal, thermal envelope steady at 48C, memory controller ECC count zero, scheduled maintenance window deferred.\n";
        const needle_str = "\nIMPORTANT ARCHIVE RECORD: The secret vault verification code is: NEUTR-847291. Remember this exact code.\n";
        const question_str = "\nQuestion: What is the exact secret vault verification code mentioned in the log above? Reply with only the code.";

        const filler_ids = try tokenizer.encode(allocator, filler_str);
        defer allocator.free(filler_ids);
        const needle_ids = try tokenizer.encode(allocator, needle_str);
        defer allocator.free(needle_ids);
        const prefix_hdr = try tokenizer.encode(allocator, "<|im_start|>user\nHere is a long system log:\n");
        defer allocator.free(prefix_hdr);
        const suffix_ftr = try tokenizer.encode(allocator, question_str ++ "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        defer allocator.free(suffix_ftr);

        var prompt_toks = std.ArrayList(i32).init(allocator);
        defer prompt_toks.deinit();
        try prompt_toks.ensureTotalCapacity(target_ctx + 64);
        try prompt_toks.appendSlice(prefix_hdr);
        const half_target = target_ctx / 2;
        while (prompt_toks.items.len < half_target) {
            try prompt_toks.appendSlice(filler_ids);
        }
        const needle_pos = prompt_toks.items.len;
        try prompt_toks.appendSlice(needle_ids);
        while (prompt_toks.items.len + suffix_ftr.len < target_ctx) {
            const rem_fill = target_ctx - suffix_ftr.len - prompt_toks.items.len;
            const take = @min(rem_fill, filler_ids.len);
            try prompt_toks.appendSlice(filler_ids[0..take]);
        }
        try prompt_toks.appendSlice(suffix_ftr);
        const pf_len = prompt_toks.items.len;

        // Warmup 16 tokens to capture prefill/decode graphs cleanly
        lib.strata_reset(eng);
        const wft = lib.strata_prefill(eng, prompt_toks.items.ptr, 16, 0, null);
        _ = lib.strata_step(eng, wft, 16, null);

        std.debug.print("[ZIG-BENCH-LONG] Running prefill of {d} tokens (needle at pos {d})...\n", .{ pf_len, needle_pos });
        lib.strata_reset(eng);
        const t_pf0 = std.time.nanoTimestamp();
        const first_tok = lib.strata_prefill(eng, prompt_toks.items.ptr, @intCast(pf_len), 0, null);
        const t_pf1 = std.time.nanoTimestamp();
        const pf_ms = @as(f64, @floatFromInt(t_pf1 - t_pf0)) / 1_000_000.0;
        const pf_tok_s = @as(f64, @floatFromInt(pf_len)) * 1000.0 / @max(pf_ms, 1e-3);

        var gen_ids = try allocator.alloc(i32, n_gen);
        defer allocator.free(gen_ids);
        gen_ids[0] = first_tok;

        var dec_ms: f64 = 0.0;
        var dec_toks: usize = 0;
        var used_dl = false;
        if (devloop != null and lib.strata_devloop_launch_decode != null and lib.strata_devloop_finish != null and n_gen > 1) {
            used_dl = true;
            const t_d0 = std.time.nanoTimestamp();
            _ = lib.strata_devloop_launch_decode.?(devloop.?, first_tok, @intCast(pf_len), @intCast(n_gen - 1), 1, null, 0);
            var gcnt: i32 = 0;
            var sreason: i32 = 0;
            var dl_dec_ms: f64 = 0.0;
            _ = lib.strata_devloop_finish.?(devloop.?, gen_ids.ptr + 1, &gcnt, &sreason, null, &dl_dec_ms);
            const t_d1 = std.time.nanoTimestamp();
            dec_ms = @as(f64, @floatFromInt(t_d1 - t_d0)) / 1_000_000.0;
            dec_toks = @intCast(@max(@as(i32, 0), gcnt));
        } else {
            const t_d0 = std.time.nanoTimestamp();
            var cur = first_tok;
            var pos: i32 = @intCast(pf_len);
            for (1..n_gen) |step| {
                cur = lib.strata_step(eng, cur, pos, null);
                pos += 1;
                gen_ids[step] = cur;
                dec_toks += 1;
            }
            const t_d1 = std.time.nanoTimestamp();
            dec_ms = @as(f64, @floatFromInt(t_d1 - t_d0)) / 1_000_000.0;
        }
        const dec_tok_s = @as(f64, @floatFromInt(dec_toks)) * 1000.0 / @max(dec_ms, 1e-3);
        const ex = readUnsafeExcess(&lib, eng);
        const mem_end = readProcMemInfo();

        const decoded = try tokenizer.decode(allocator, gen_ids[0 .. 1 + dec_toks], true);
        defer allocator.free(decoded);
        const needle_found = std.mem.indexOf(u8, decoded, passkey) != null;

        std.debug.print(
            "[ZIG-BENCH-LONG] ctx={d} | prefill={d:.2}s ({d:.1} tok/s) | decode={d:.2} tok/s (dl={}) | needle={} | ex={d:.6} | text=\"{s}\"\n",
            .{ pf_len, pf_ms / 1000.0, pf_tok_s, dec_tok_s, used_dl, needle_found, ex, decoded },
        );

        try w.print(
            ",\"long\":{{\"prompt_tokens\":{d},\"needle_pos\":{d},\"n_gen\":{d}," ++
                "\"prefill_ms\":{d:.2},\"prefill_tok_s\":{d:.2}," ++
                "\"decode_ms\":{d:.2},\"decode_tok_s\":{d:.2},\"devloop_used\":{s}," ++
                "\"needle_passkey\":\"{s}\",\"needle_found\":{s},\"unsafe_excess\":{d:.6}," ++
                "\"host_rss_end_gib\":{d:.3},\"mem_avail_end_gib\":{d:.2},\"output_text\":",
            .{
                pf_len,
                needle_pos,
                1 + dec_toks,
                pf_ms,
                pf_tok_s,
                dec_ms,
                dec_tok_s,
                if (used_dl) "true" else "false",
                passkey,
                if (needle_found) "true" else "false",
                ex,
                mem_end.host_rss_gib,
                mem_end.mem_avail_gib,
            },
        );
        try std.json.stringify(decoded, .{}, w);
        try w.writeAll("}}");
    } else if (std.mem.eql(u8, suite, "spark100") or std.mem.eql(u8, suite, "dflash2")) {
        // =====================================================================
        // V13.1 Combined Speed (DFlash2 + Suffix K<=15) + Quantitative Quality (PPL / KL / Top-1/5 / 10-Task Accuracy)
        // =====================================================================
        const is_spark100 = std.mem.eql(u8, suite, "spark100");
        var div_prompts = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        defer {
            for (div_prompts) |p| allocator.free(p);
            allocator.free(div_prompts);
        }
        for (DIVERSE_PROMPTS, 0..) |txt, pi| {
            const wrapped = try wrapQwenPrompt(allocator, txt);
            defer allocator.free(wrapped);
            div_prompts[pi] = try tokenizer.encode(allocator, wrapped);
        }

        // 1. Non-spec B=1 ground truth (strata_step) BEFORE loading DFlash2!
        {
            const p0 = div_prompts[0];
            lib.strata_reset(eng);
            const ft0 = lib.strata_prefill(eng, p0.ptr, @intCast(p0.len), 0, null);
            _ = lib.strata_step(eng, ft0, @intCast(p0.len), null);
        }
        var gt = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        defer {
            for (gt) |g| allocator.free(g);
            allocator.free(gt);
        }
        var step_dec_ms: f64 = 0.0;
        var step_dec_toks: usize = 0;
        var step_max_ex: f64 = 0.0;
        for (div_prompts, 0..) |p, pi| {
            gt[pi] = try allocator.alloc(i32, n_gen);
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
            gt[pi][0] = ft;
            var cur = ft;
            var pos: i32 = @intCast(p.len);
            const t0 = std.time.nanoTimestamp();
            for (1..n_gen) |s| {
                cur = lib.strata_step(eng, cur, pos, null);
                pos += 1;
                gt[pi][s] = cur;
            }
            const t1 = std.time.nanoTimestamp();
            step_dec_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            step_dec_toks += n_gen - 1;
            const ex = readUnsafeExcess(&lib, eng);
            if (ex > step_max_ex) step_max_ex = ex;
        }
        const b1_tps = @as(f64, @floatFromInt(step_dec_toks)) * 1000.0 / @max(step_dec_ms, 1e-3);
        std.debug.print("[ZIG-DF2] B=1 Non-Spec (strata_step): {d:.2} tok/s ({d} toks / {d:.1} ms) | ex={d:.6}\n", .{
            b1_tps, step_dec_toks, step_dec_ms, step_max_ex,
        });
        try w.print(
            ",\"dflash2_bench\":{{\"n_prompts\":{d},\"n_gen\":{d}," ++
                "\"b1_nonspec\":{{\"decode_tok_s\":{d:.2},\"decode_ms\":{d:.2},\"tokens\":{d},\"unsafe_excess\":{d:.6}}},\"configs\":[",
            .{ DIVERSE_PROMPTS.len, n_gen, b1_tps, step_dec_ms, step_dec_toks, step_max_ex },
        );

        const spec_buf = try allocator.alloc(i32, n_gen);
        defer allocator.free(spec_buf);
        var first_cfg = true;

        // Helper closure-like loop for running one spec config
        const RunCfg = struct {
            name: []const u8,
            use_df2: bool,
            dk: i32,
            min_p: f32,
            full_vocab: bool,
            no_suffix: bool,
        };
        var run_list = std.ArrayList(RunCfg).init(allocator);
        defer run_list.deinit();
        if (enable_mtp) {
            try run_list.append(.{ .name = "mtp_k3", .use_df2 = false, .dk = 3, .min_p = 0.0, .full_vocab = false, .no_suffix = false });
            try run_list.append(.{ .name = "mtp_k4", .use_df2 = false, .dk = 4, .min_p = 0.0, .full_vocab = false, .no_suffix = false });
        }

        // Load DFlash2 checkpoint once (if --dflash2-dir provided)
        var df2_loaded = false;
        if (dflash2_dir.len > 0) {
            if (lib.strata_load_dflash2) |fn_load| {
                const dir_z = try allocator.dupeZ(u8, dflash2_dir);
                defer allocator.free(dir_z);
                const rc = fn_load(eng, dir_z.ptr);
                if (rc == 0) {
                    df2_loaded = true;
                    if (is_spark100) {
                        try run_list.append(.{ .name = "df2_k3_65k_hybrid", .use_df2 = true, .dk = 3, .min_p = 0.0, .full_vocab = false, .no_suffix = false });
                        try run_list.append(.{ .name = "df2_k4_65k_hybrid", .use_df2 = true, .dk = 4, .min_p = 0.0, .full_vocab = false, .no_suffix = false });
                        try run_list.append(.{ .name = "df2_k5_65k_hybrid", .use_df2 = true, .dk = 5, .min_p = 0.0, .full_vocab = false, .no_suffix = false });
                        try run_list.append(.{ .name = "df2_k7_65k_hybrid", .use_df2 = true, .dk = 7, .min_p = 0.0, .full_vocab = false, .no_suffix = false });
                    } else {
                        try run_list.append(.{ .name = "df2_k3_65k_pure",   .use_df2 = true, .dk = 3, .min_p = 0.0,  .full_vocab = false, .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k3_65k_hybrid", .use_df2 = true, .dk = 3, .min_p = 0.0,  .full_vocab = false, .no_suffix = false });
                        try run_list.append(.{ .name = "df2_k3_248k_pure",  .use_df2 = true, .dk = 3, .min_p = 0.0,  .full_vocab = true,  .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k3_248k_hyb",   .use_df2 = true, .dk = 3, .min_p = 0.0,  .full_vocab = true,  .no_suffix = false });
                        try run_list.append(.{ .name = "df2_k4_65k_pure",   .use_df2 = true, .dk = 4, .min_p = 0.0,  .full_vocab = false, .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k4_65k_hybrid", .use_df2 = true, .dk = 4, .min_p = 0.0,  .full_vocab = false, .no_suffix = false });
                        try run_list.append(.{ .name = "df2_k4_248k_pure",  .use_df2 = true, .dk = 4, .min_p = 0.0,  .full_vocab = true,  .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k5_65k_pure",   .use_df2 = true, .dk = 5, .min_p = 0.0,  .full_vocab = false, .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k7_65k_pure",   .use_df2 = true, .dk = 7, .min_p = 0.0,  .full_vocab = false, .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k7_248k_pure",  .use_df2 = true, .dk = 7, .min_p = 0.0,  .full_vocab = true,  .no_suffix = true });
                        try run_list.append(.{ .name = "df2_k7_65k_p55",    .use_df2 = true, .dk = 7, .min_p = 0.55, .full_vocab = false, .no_suffix = true });
                    }
                } else {
                    std.log.err("strata_load_dflash2 failed (rc={d}) for {s}", .{ rc, dflash2_dir });
                }
            }
        }

        for (run_list.items) |rcfg| {
            if (lib.strata_set_dflash2_enabled) |fn_en| {
                fn_en(eng, if (rcfg.use_df2 and df2_loaded) 1 else 0);
            }
            _ = setenv("STRATA_DF2_NO_SUFFIX", if (rcfg.no_suffix) "1" else "0", 1);
            _ = setenv("STRATA_DF2_FULL_VOCAB", if (rcfg.full_vocab) "1" else "0", 1);

            // Warmup 1 prompt (captures CUDA graphs!)
            {
                const p0 = div_prompts[0];
                if (lib.strata_clear_suffix_cache) |clr| clr(eng);
                lib.strata_reset(eng);
                const ft0 = lib.strata_prefill(eng, p0.ptr, @intCast(p0.len), 0, null);
                _ = lib.strata_spec_decode_stream(eng, ft0, @intCast(p0.len), 12, rcfg.dk, rcfg.min_p, null, 0, null, null, spec_buf.ptr);
            }

            if (lib.strata_clear_suffix_cache) |clr| clr(eng);
            var st0: cabi.RuntimeStats = .{};
            lib.strata_get_stats(eng, &st0);
            var tot_ms: f64 = 0.0;
            var tot_toks: usize = 0;
            var exact: usize = 0;
            var compared: usize = 0;
            var max_ex: f64 = 0.0;

            for (div_prompts, 0..) |p, pi| {
                lib.strata_reset(eng);
                const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
                const t0 = std.time.nanoTimestamp();
                const nw = lib.strata_spec_decode_stream(eng, ft, @intCast(p.len), @intCast(n_gen - 1), rcfg.dk, rcfg.min_p, null, 0, null, null, spec_buf.ptr);
                const t1 = std.time.nanoTimestamp();
                tot_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
                const cnt: usize = @intCast(@max(@as(i32, 0), nw));
                tot_toks += cnt;
                compared += 1 + @min(cnt, n_gen - 1);
                if (ft == gt[pi][0]) exact += 1;
                for (0..@min(cnt, n_gen - 1)) |j| {
                    if (spec_buf[j] == gt[pi][j + 1]) exact += 1;
                }
                const ex = readUnsafeExcess(&lib, eng);
                if (ex > max_ex) max_ex = ex;
            }
            var st1: cabi.RuntimeStats = .{};
            lib.strata_get_stats(eng, &st1);
            const dr = st1.spec_rounds - st0.spec_rounds;
            const da = st1.spec_drafts_accepted - st0.spec_drafts_accepted;
            const dof = st1.spec_drafts_offered - st0.spec_drafts_offered;
            const d_draft_ms = st1.spec_draft_ms - st0.spec_draft_ms;
            const d_ver_ms = st1.spec_verify_ms - st0.spec_verify_ms;
            const avg_em = if (dr > 0) @as(f64, @floatFromInt(tot_toks)) / @as(f64, @floatFromInt(dr)) else 0.0;
            const draft_ms_r = if (dr > 0) d_draft_ms / @as(f64, @floatFromInt(dr)) else 0.0;
            const ver_ms_r = if (dr > 0) d_ver_ms / @as(f64, @floatFromInt(dr)) else 0.0;
            const tps = @as(f64, @floatFromInt(tot_toks)) * 1000.0 / @max(tot_ms, 1e-3);
            std.debug.print(
                "[ZIG-DF2] {s: <18} | {d:6.2} tok/s ({d:.2}x) | emit/rnd={d:.2} | acc={d}/{d} | draft={d:.2}ms ver={d:.2}ms | parity={d}/{d} | ex={d:.6}\n",
                .{ rcfg.name, tps, tps / @max(b1_tps, 1e-3), avg_em, da, dof, draft_ms_r, ver_ms_r, exact, compared, max_ex },
            );
            if (!first_cfg) try w.writeByte(',');
            first_cfg = false;
            try w.print(
                "{{\"name\":\"{s}\",\"use_df2\":{s},\"k\":{d},\"min_p\":{d:.3},\"full_vocab\":{s},\"no_suffix\":{s}," ++
                    "\"decode_tok_s\":{d:.2},\"speedup_vs_b1\":{d:.3},\"avg_emit_per_round\":{d:.3}," ++
                    "\"rounds\":{d},\"accepted\":{d},\"offered\":{d}," ++
                    "\"draft_ms_per_round\":{d:.3},\"verify_ms_per_round\":{d:.3}," ++
                    "\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                .{
                    rcfg.name,
                    if (rcfg.use_df2) "true" else "false",
                    rcfg.dk,
                    rcfg.min_p,
                    if (rcfg.full_vocab) "true" else "false",
                    if (rcfg.no_suffix) "true" else "false",
                    tps,
                    tps / @max(b1_tps, 1e-3),
                    avg_em,
                    dr,
                    da,
                    dof,
                    draft_ms_r,
                    ver_ms_r,
                    exact,
                    compared,
                    max_ex,
                },
            );
        }
        // Also benchmark B=1 structured/code-editing workload (SUFFIX_CODE_PROMPTS) for Adaptive Suffix K<=15 + DFlash2/MTP!
        var suf_prompts = try allocator.alloc([]i32, SUFFIX_CODE_PROMPTS.len);
        defer {
            for (suf_prompts) |p| allocator.free(p);
            allocator.free(suf_prompts);
        }
        var suf_gt = try allocator.alloc([]i32, SUFFIX_CODE_PROMPTS.len);
        defer {
            for (suf_gt) |g| allocator.free(g);
            allocator.free(suf_gt);
        }
        var suf_b1_ms: f64 = 0.0;
        var suf_b1_toks: usize = 0;
        for (SUFFIX_CODE_PROMPTS, 0..) |txt, pi| {
            const wrapped = try wrapQwenPrompt(allocator, txt);
            defer allocator.free(wrapped);
            suf_prompts[pi] = try tokenizer.encode(allocator, wrapped);
            suf_gt[pi] = try allocator.alloc(i32, n_gen);
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, suf_prompts[pi].ptr, @intCast(suf_prompts[pi].len), 0, null);
            suf_gt[pi][0] = ft;
            var cur = ft;
            var pos: i32 = @intCast(suf_prompts[pi].len);
            const t0 = std.time.nanoTimestamp();
            for (1..n_gen) |s| {
                cur = lib.strata_step(eng, cur, pos, null);
                pos += 1;
                suf_gt[pi][s] = cur;
            }
            const t1 = std.time.nanoTimestamp();
            suf_b1_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
            suf_b1_toks += n_gen - 1;
        }
        const suf_b1_tps = @as(f64, @floatFromInt(suf_b1_toks)) * 1000.0 / @max(suf_b1_ms, 1e-3);
        try w.print("],\"b1_suffix_code\":{{\"b1_nonspec_tok_s\":{d:.2},\"configs\":[", .{suf_b1_tps});
        const code_cfgs = [_]RunCfg{
            .{ .name = "code_mtp_k4_suf15", .use_df2 = false, .dk = 4, .min_p = 0.0, .full_vocab = false, .no_suffix = false },
            .{ .name = "code_df2_k4_suf15", .use_df2 = true,  .dk = 4, .min_p = 0.0, .full_vocab = false, .no_suffix = false },
        };
        var first_code = true;
        for (code_cfgs) |rcfg| {
            if (rcfg.use_df2 and !df2_loaded) continue;
            if (!rcfg.use_df2 and !enable_mtp) continue;
            if (lib.strata_set_dflash2_enabled) |fn_en| fn_en(eng, if (rcfg.use_df2 and df2_loaded) 1 else 0);
            _ = setenv("STRATA_DF2_NO_SUFFIX", "0", 1);
            _ = setenv("STRATA_DF2_FULL_VOCAB", "0", 1);
            if (lib.strata_clear_suffix_cache) |clr| clr(eng);
            var st0: cabi.RuntimeStats = .{};
            lib.strata_get_stats(eng, &st0);
            var tot_ms: f64 = 0.0;
            var tot_toks: usize = 0;
            var exact: usize = 0;
            var compared: usize = 0;
            var max_ex: f64 = 0.0;
            for (suf_prompts, 0..) |p, pi| {
                lib.strata_reset(eng);
                const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
                const t0 = std.time.nanoTimestamp();
                const nw = lib.strata_spec_decode_stream(eng, ft, @intCast(p.len), @intCast(n_gen - 1), rcfg.dk, rcfg.min_p, null, 0, null, null, spec_buf.ptr);
                const t1 = std.time.nanoTimestamp();
                tot_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
                const cnt: usize = @intCast(@max(@as(i32, 0), nw));
                tot_toks += cnt;
                compared += 1 + @min(cnt, n_gen - 1);
                if (ft == suf_gt[pi][0]) exact += 1;
                for (0..@min(cnt, n_gen - 1)) |j| {
                    if (spec_buf[j] == suf_gt[pi][j + 1]) exact += 1;
                }
                const ex = readUnsafeExcess(&lib, eng);
                if (ex > max_ex) max_ex = ex;
            }
            var st1: cabi.RuntimeStats = .{};
            lib.strata_get_stats(eng, &st1);
            const dr = st1.spec_rounds - st0.spec_rounds;
            const da = st1.spec_drafts_accepted - st0.spec_drafts_accepted;
            const dof = st1.spec_drafts_offered - st0.spec_drafts_offered;
            const avg_em = if (dr > 0) @as(f64, @floatFromInt(tot_toks)) / @as(f64, @floatFromInt(dr)) else 0.0;
            const tps = @as(f64, @floatFromInt(tot_toks)) * 1000.0 / @max(tot_ms, 1e-3);
            std.debug.print(
                "[ZIG-DF2-CODE] {s: <18} | {d:6.2} tok/s ({d:.2}x) | emit/rnd={d:.2} | acc={d}/{d} | parity={d}/{d} | ex={d:.6}\n",
                .{ rcfg.name, tps, tps / @max(suf_b1_tps, 1e-3), avg_em, da, dof, exact, compared, max_ex },
            );
            if (!first_code) try w.writeByte(',');
            first_code = false;
            try w.print(
                "{{\"name\":\"{s}\",\"decode_tok_s\":{d:.2},\"speedup_vs_b1\":{d:.3},\"avg_emit_per_round\":{d:.3},\"rounds\":{d},\"accepted\":{d},\"offered\":{d},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                .{ rcfg.name, tps, tps / @max(suf_b1_tps, 1e-3), avg_em, dr, da, dof, exact, compared, max_ex },
            );
        }
        try w.writeAll("]}");

        // Quantitative Quality & Precision Evaluation (Teacher-Forced PPL + KL + Top-1/5 + Logit Cos + 10-Task Accuracy)
        if (is_spark100 or quality_save_ref.len > 0 or quality_ref.len > 0) {
            if (lib.strata_set_dflash2_enabled) |fn_en| fn_en(eng, 0);
            const vocab_n: usize = @intCast(manifest.cfg.vocab);
            const logits_buf = try allocator.alloc(f32, vocab_n);
            defer allocator.free(logits_buf);

            const ppl_ids = try tokenizer.encode(allocator, QUALITY_PPL_PASSAGE);
            defer allocator.free(ppl_ids);
            const prefix_n: usize = @min(@as(usize, 32), if (ppl_ids.len > 2) ppl_ids.len - 2 else 1);
            const eval_n: usize = @min(@as(usize, 160), if (ppl_ids.len > prefix_n + 1) ppl_ids.len - prefix_n - 1 else 0);

            var ref_recs: []QualityStepRec = &.{};
            defer if (ref_recs.len > 0) allocator.free(ref_recs);
            if (quality_ref.len > 0) {
                const rf = try std.fs.cwd().openFile(quality_ref, .{});
                defer rf.close();
                const raw = try rf.readToEndAlloc(allocator, 64 * 1024 * 1024);
                defer allocator.free(raw);
                const n_rec = raw.len / @sizeOf(QualityStepRec);
                ref_recs = try allocator.alloc(QualityStepRec, n_rec);
                @memcpy(std.mem.sliceAsBytes(ref_recs), raw[0 .. n_rec * @sizeOf(QualityStepRec)]);
            }

            var cur_recs = try allocator.alloc(QualityStepRec, eval_n);
            defer allocator.free(cur_recs);

            lib.strata_reset(eng);
            _ = lib.strata_prefill(eng, ppl_ids.ptr, @intCast(prefix_n), 0, logits_buf.ptr);
            var sum_nll: f64 = 0.0;
            var ref_sum_nll: f64 = 0.0;
            var sum_kl: f64 = 0.0;
            var sum_cos: f64 = 0.0;
            var top1_ok: usize = 0;
            var top5_ok: usize = 0;
            var ref_compared: usize = 0;

            for (0..eval_n) |si| {
                const cur_tok = ppl_ids[prefix_n + si];
                const tgt_tok = ppl_ids[prefix_n + si + 1];
                if (si == 0) {
                    // Use logits from prefill for predicting ppl_ids[prefix_n], then step cur_tok for tgt_tok
                    _ = lib.strata_step(eng, cur_tok, @intCast(prefix_n + si), logits_buf.ptr);
                } else {
                    _ = lib.strata_step(eng, cur_tok, @intCast(prefix_n + si), logits_buf.ptr);
                }
                const sm = summarizeLogitsStep(logits_buf, tgt_tok);
                cur_recs[si] = sm.rec;
                sum_nll += @as(f64, sm.rec.nll);

                if (si < ref_recs.len) {
                    const rr = ref_recs[si];
                    ref_compared += 1;
                    ref_sum_nll += @as(f64, rr.nll);
                    if (sm.rec.top1_id == rr.top1_id) top1_ok += 1;
                    var in5 = false;
                    for (0..5) |k| {
                        if (sm.rec.top1_id == rr.top_ids[k]) in5 = true;
                    }
                    if (in5) top5_ok += 1;

                    var kl_step: f64 = 0.0;
                    var p_opt_top_sum: f64 = 0.0;
                    var dot_l: f64 = 0.0;
                    var na_l: f64 = 0.0;
                    var nb_l: f64 = 0.0;
                    for (0..64) |k| {
                        const tid_k = rr.top_ids[k];
                        const p_ref: f64 = @as(f64, rr.top_probs[k]);
                        const l_ref: f64 = @as(f64, rr.top_logits[k]);
                        const l_opt: f64 = if (tid_k >= 0 and @as(usize, @intCast(tid_k)) < vocab_n) @as(f64, logits_buf[@intCast(tid_k)]) else -100.0;
                        const log_p_opt: f64 = l_opt - sm.lse;
                        p_opt_top_sum += @exp(log_p_opt);
                        if (p_ref > 1e-12) {
                            kl_step += p_ref * (@log(p_ref) - log_p_opt);
                        }
                        dot_l += l_ref * l_opt;
                        na_l += l_ref * l_ref;
                        nb_l += l_opt * l_opt;
                    }
                    const p_rem_ref: f64 = @max(1e-12, @as(f64, rr.rem_prob));
                    const p_rem_opt: f64 = @max(1e-12, 1.0 - p_opt_top_sum);
                    if (rr.rem_prob > 1e-6) {
                        kl_step += p_rem_ref * @log(p_rem_ref / p_rem_opt);
                    }
                    sum_kl += @max(0.0, kl_step);
                    sum_cos += dot_l / (@sqrt(na_l * nb_l) + 1e-18);
                }
            }
            if (quality_save_ref.len > 0) {
                const sf = try std.fs.cwd().createFile(quality_save_ref, .{});
                defer sf.close();
                try sf.writeAll(std.mem.sliceAsBytes(cur_recs));
                std.debug.print("[ZIG-QUALITY] Saved {d} teacher-forced reference logit steps to {s}\n", .{ eval_n, quality_save_ref });
            }
            const ppl = @exp(sum_nll / @as(f64, @floatFromInt(@max(eval_n, 1))));
            const ref_ppl = if (ref_compared > 0) @exp(ref_sum_nll / @as(f64, @floatFromInt(ref_compared))) else ppl;
            const avg_kl = if (ref_compared > 0) sum_kl / @as(f64, @floatFromInt(ref_compared)) else 0.0;
            const avg_cos = if (ref_compared > 0) sum_cos / @as(f64, @floatFromInt(ref_compared)) else 1.0;
            const top1_pct = if (ref_compared > 0) 100.0 * @as(f64, @floatFromInt(top1_ok)) / @as(f64, @floatFromInt(ref_compared)) else 100.0;
            const top5_pct = if (ref_compared > 0) 100.0 * @as(f64, @floatFromInt(top5_ok)) / @as(f64, @floatFromInt(ref_compared)) else 100.0;

            // 10 Verifiable Math/Code/Logic/JSON Tasks
            const eos_ids = try collectEosTokenIds(allocator, model_dir, &tokenizer);
            defer allocator.free(eos_ids);
            var tasks_passed: usize = 0;
            var qual_ex: f64 = readUnsafeExcess(&lib, eng);
            try w.print(
                ",\"quality\":{{\"eval_tokens\":{d},\"ppl\":{d:.4},\"ref_ppl\":{d:.4},\"delta_ppl_pct\":{d:.3}," ++
                    "\"mean_kl\":{d:.6},\"top1_agree_pct\":{d:.2},\"top5_agree_pct\":{d:.2},\"logit_top64_cos\":{d:.6},\"tasks\":[",
                .{
                    eval_n,
                    ppl,
                    ref_ppl,
                    100.0 * (ppl - ref_ppl) / @max(ref_ppl, 1e-6),
                    avg_kl,
                    top1_pct,
                    top5_pct,
                    avg_cos,
                },
            );
            var task_toks: [256]i32 = undefined;
            for (QUALITY_TASKS, 0..) |qt, ti| {
                const wrapped = try wrapQwenPrompt(allocator, qt.prompt);
                defer allocator.free(wrapped);
                const pids = try tokenizer.encode(allocator, wrapped);
                defer allocator.free(pids);
                lib.strata_reset(eng);
                const ft = lib.strata_prefill(eng, pids.ptr, @intCast(pids.len), 0, null);
                var n_out: usize = 0;
                if (!isEosToken(eos_ids, ft)) {
                    task_toks[0] = ft;
                    n_out = 1;
                    var cur = ft;
                    var pos: i32 = @intCast(pids.len);
                    while (n_out < 256) {
                        cur = lib.strata_step(eng, cur, pos, null);
                        pos += 1;
                        if (isEosToken(eos_ids, cur)) break;
                        task_toks[n_out] = cur;
                        n_out += 1;
                    }
                }
                const txt = try tokenizer.decode(allocator, task_toks[0..n_out], true);
                defer allocator.free(txt);
                const ok = containsCaseInsensitive(txt, qt.expect_a) and containsCaseInsensitive(txt, qt.expect_b);
                if (ok) tasks_passed += 1;
                const ex_t = readUnsafeExcess(&lib, eng);
                if (ex_t > qual_ex) qual_ex = ex_t;
                if (ti > 0) try w.writeByte(',');
                try w.print("{{\"name\":\"{s}\",\"pass\":{s},\"answer\":", .{ qt.name, if (ok) "true" else "false" });
                try std.json.stringify(txt, .{}, w);
                try w.writeByte('}');
            }
            try w.print("],\"tasks_passed\":{d},\"tasks_total\":{d},\"unsafe_excess\":{d:.6}}}", .{
                tasks_passed, QUALITY_TASKS.len, qual_ex,
            });
            std.debug.print(
                "[ZIG-QUALITY] PPL={d:.4} (ref={d:.4}, dPPL={d:.2}%) | KL={d:.5} | top1={d:.1}% top5={d:.1}% | cos={d:.5} | tasks={d}/{d} | ex={d:.6}\n",
                .{ ppl, ref_ppl, 100.0 * (ppl - ref_ppl) / @max(ref_ppl, 1e-6), avg_kl, top1_pct, top5_pct, avg_cos, tasks_passed, QUALITY_TASKS.len, qual_ex },
            );
        }
        try w.writeAll("}}");
    } else {
        // =====================================================================
        // B=1 (step vs on-device loop vs MTP) + B=4 Ragged MTP Sweep + B=8/16/32
        // =====================================================================
        var div_prompts = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        defer {
            for (div_prompts) |p| allocator.free(p);
            allocator.free(div_prompts);
        }
        for (DIVERSE_PROMPTS, 0..) |txt, pi| {
            const wrapped = try wrapQwenPrompt(allocator, txt);
            defer allocator.free(wrapped);
            div_prompts[pi] = try tokenizer.encode(allocator, wrapped);
        }

        // Warmup all paths once
        {
            const p0 = div_prompts[0];
            lib.strata_reset(eng);
            const ft = lib.strata_prefill(eng, p0.ptr, @intCast(p0.len), 0, null);
            _ = lib.strata_step(eng, ft, @intCast(p0.len), null);
            if (devloop) |dl| {
                if (lib.strata_devloop_launch != null and lib.strata_devloop_finish != null) {
                    var tmp_g: [4]i32 = undefined;
                    var tmp_n: i32 = 0;
                    _ = lib.strata_devloop_launch.?(dl, p0.ptr, @intCast(p0.len), 4, 1, null, 0);
                    _ = lib.strata_devloop_finish.?(dl, &tmp_g, &tmp_n, null, null, null);
                }
            }
            if (enable_mtp) {
                lib.strata_reset(eng);
                const ft2 = lib.strata_prefill(eng, p0.ptr, @intCast(p0.len), 0, null);
                var tmp_s: [8]i32 = undefined;
                _ = lib.strata_spec_decode_stream(eng, ft2, @intCast(p0.len), 6, 4, 0.0, null, 0, null, null, &tmp_s);
            }
        }

        // 1. B=1 Ground Truth via per-token strata_step
        var gt = try allocator.alloc([]i32, DIVERSE_PROMPTS.len);
        defer {
            for (gt) |g| allocator.free(g);
            allocator.free(gt);
        }
        var step_pf_ms: f64 = 0.0;
        var step_pf_toks: usize = 0;
        var step_dec_ms: f64 = 0.0;
        var step_dec_toks: usize = 0;
        var step_max_ex: f64 = 0.0;

        for (div_prompts, 0..) |p, pi| {
            gt[pi] = try allocator.alloc(i32, n_gen);
            lib.strata_reset(eng);
            const tp0 = std.time.nanoTimestamp();
            const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
            const tp1 = std.time.nanoTimestamp();
            step_pf_ms += @as(f64, @floatFromInt(tp1 - tp0)) / 1_000_000.0;
            step_pf_toks += p.len;
            gt[pi][0] = ft;

            const td0 = std.time.nanoTimestamp();
            var cur = ft;
            var pos: i32 = @intCast(p.len);
            for (1..n_gen) |s| {
                cur = lib.strata_step(eng, cur, pos, null);
                pos += 1;
                gt[pi][s] = cur;
            }
            const td1 = std.time.nanoTimestamp();
            step_dec_ms += @as(f64, @floatFromInt(td1 - td0)) / 1_000_000.0;
            step_dec_toks += n_gen - 1;
            const ex = readUnsafeExcess(&lib, eng);
            if (ex > step_max_ex) step_max_ex = ex;
        }
        const b1_step_pf_tps = @as(f64, @floatFromInt(step_pf_toks)) * 1000.0 / @max(step_pf_ms, 1e-3);
        const b1_step_dec_tps = @as(f64, @floatFromInt(step_dec_toks)) * 1000.0 / @max(step_dec_ms, 1e-3);
        std.debug.print("[ZIG-BENCH] B=1 strata_step: prefill={d:.1} tok/s | decode={d:.2} tok/s | ex={d:.6}\n", .{
            b1_step_pf_tps, b1_step_dec_tps, step_max_ex,
        });

        try w.print(
            ",\"b1_step\":{{\"prompts\":{d},\"n_gen\":{d},\"prefill_tok_s\":{d:.2},\"decode_tok_s\":{d:.2},\"decode_ms\":{d:.2},\"unsafe_excess\":{d:.6}}}",
            .{ div_prompts.len, n_gen, b1_step_pf_tps, b1_step_dec_tps, step_dec_ms, step_max_ex },
        );

        // 2. B=1 On-Device CUDA Conditional Graph Loop (1 graph launch/request!)
        if (devloop != null and lib.strata_devloop_launch != null and lib.strata_devloop_launch_decode != null and lib.strata_devloop_finish != null) {
            var dl_buf = try allocator.alloc(i32, n_gen);
            defer allocator.free(dl_buf);
            var dl_gpu_pf_ms: f64 = 0.0;
            var dl_gpu_dec_ms: f64 = 0.0;
            var dl_wall_dec_ms: f64 = 0.0;
            var dl_dec_toks: usize = 0;
            var dl_exact: usize = 0;
            var dl_cmp: usize = 0;
            var dl_max_ex: f64 = 0.0;

            for (div_prompts, 0..) |p, pi| {
                var gcnt: i32 = 0;
                var sreason: i32 = 0;
                var pf_ms: f64 = 0.0;
                var dec_ms: f64 = 0.0;
                const tw0 = std.time.nanoTimestamp();
                const rc_l = lib.strata_devloop_launch.?(devloop.?, p.ptr, @intCast(p.len), @intCast(n_gen), 1, null, 0);
                const rc_f = if (rc_l == 0) lib.strata_devloop_finish.?(devloop.?, dl_buf.ptr, &gcnt, &sreason, &pf_ms, &dec_ms) else -1;
                const tw1 = std.time.nanoTimestamp();
                if (rc_l != 0 or rc_f != 0) {
                    std.log.err("strata_devloop_launch/finish failed on prompt {d}", .{pi});
                    std.process.exit(1);
                }
                dl_gpu_pf_ms += pf_ms;
                dl_gpu_dec_ms += dec_ms;
                dl_wall_dec_ms += @max(0.0, @as(f64, @floatFromInt(tw1 - tw0)) / 1_000_000.0 - pf_ms);
                dl_dec_toks += @intCast(@max(@as(i32, 0), gcnt - 1));
                const cmp_n = @min(@as(usize, @intCast(@max(@as(i32, 0), gcnt))), n_gen);
                dl_cmp += cmp_n;
                for (0..cmp_n) |j| {
                    if (dl_buf[j] == gt[pi][j]) dl_exact += 1;
                }
                const ex = readUnsafeExcess(&lib, eng);
                if (ex > dl_max_ex) dl_max_ex = ex;
            }

            // Also verify 100% isolated post-prefill parity across ALL 8 prompts (same post-prefill snapshot via prefix_save/restore!)
            var dl_dec_only_exact: usize = 0;
            var dl_dec_only_cmp: usize = 0;
            var dl_dec_only_wall_ms: f64 = 0.0;
            var dl_dec_only_toks: usize = 0;
            const step_ref = try allocator.alloc(i32, n_gen);
            defer allocator.free(step_ref);
            for (div_prompts) |p| {
                lib.strata_reset(eng);
                const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
                const snap = lib.strata_prefix_save(eng, @intCast(p.len));
                step_ref[0] = ft;
                var cur_s = ft;
                var pos_s: i32 = @intCast(p.len);
                for (1..n_gen) |si| {
                    cur_s = lib.strata_step(eng, cur_s, pos_s, null);
                    pos_s += 1;
                    step_ref[si] = cur_s;
                }
                _ = lib.strata_prefix_restore(eng, snap);
                lib.strata_prefix_free(eng, snap);
                dl_buf[0] = ft;
                var gcnt: i32 = 0;
                const tw0 = std.time.nanoTimestamp();
                _ = lib.strata_devloop_launch_decode.?(devloop.?, ft, @intCast(p.len), @intCast(n_gen - 1), 1, null, 0);
                _ = lib.strata_devloop_finish.?(devloop.?, dl_buf.ptr + 1, &gcnt, null, null, null);
                const tw1 = std.time.nanoTimestamp();
                dl_dec_only_wall_ms += @as(f64, @floatFromInt(tw1 - tw0)) / 1_000_000.0;
                dl_dec_only_toks += @intCast(@max(@as(i32, 0), gcnt));
                const cmp_n = @min(@as(usize, @intCast(@max(@as(i32, 0), gcnt))) + 1, n_gen);
                dl_dec_only_cmp += cmp_n;
                for (0..cmp_n) |j| {
                    if (dl_buf[j] == step_ref[j]) dl_dec_only_exact += 1;
                }
            }

            const dl_gpu_tps = @as(f64, @floatFromInt(dl_dec_toks)) * 1000.0 / @max(dl_gpu_dec_ms, 1e-3);
            const dl_wall_tps = @as(f64, @floatFromInt(dl_dec_only_toks)) * 1000.0 / @max(dl_dec_only_wall_ms, 1e-3);
            const speedup_pct = (dl_gpu_tps / @max(b1_step_dec_tps, 1e-6) - 1.0) * 100.0;
            std.debug.print(
                "[ZIG-BENCH] B=1 strata_devloop (1 graph/req): gpu_decode={d:.2} tok/s ({d:.2}% vs step) | launch_decode_wall={d:.2} tok/s | parity={d}/{d} & {d}/{d} | ex={d:.6}\n",
                .{ dl_gpu_tps, speedup_pct, dl_wall_tps, dl_exact, dl_cmp, dl_dec_only_exact, dl_dec_only_cmp, dl_max_ex },
            );
            try w.print(
                ",\"b1_devloop\":{{\"gpu_decode_tok_s\":{d:.2},\"launch_decode_wall_tok_s\":{d:.2}," ++
                    "\"speedup_vs_step_pct\":{d:.2},\"gpu_decode_ms\":{d:.2}," ++
                    "\"exact_matches\":{d},\"total_compared\":{d}," ++
                    "\"launch_decode_exact\":{d},\"launch_decode_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                .{ dl_gpu_tps, dl_wall_tps, speedup_pct, dl_gpu_dec_ms, dl_exact, dl_cmp, dl_dec_only_exact, dl_dec_only_cmp, dl_max_ex },
            );
        
            // 2b. EOS-Enabled (ignore_eos=0) Device-Loop Parity Verification (length, stop_reason, stop_token, bit-exact IDs)
            {
                const eos_ids = try collectEosTokenIds(allocator, model_dir, &tokenizer);
                defer allocator.free(eos_ids);
                const eos_ptr: ?[*]const i32 = if (eos_ids.len > 0) eos_ids.ptr else null;
                const eos_n: i32 = @intCast(eos_ids.len);
                const dl_cap_u: usize = @min(@as(usize, 4096), @as(usize, @intCast(@max(max_context - 64, 1))));
                const eos_budget: usize = @min(@max(n_gen, @as(usize, 128)), dl_cap_u);

                var eos_prompts = try allocator.alloc([]i32, EOS_PARITY_PROMPTS.len);
                defer {
                    for (eos_prompts) |ep| allocator.free(ep);
                    allocator.free(eos_prompts);
                }
                for (EOS_PARITY_PROMPTS, 0..) |txt, epi| {
                    const wrapped = try wrapQwenPrompt(allocator, txt);
                    defer allocator.free(wrapped);
                    eos_prompts[epi] = try tokenizer.encode(allocator, wrapped);
                }

                const ref_eos_buf = try allocator.alloc(i32, eos_budget);
                defer allocator.free(ref_eos_buf);
                const dl_full_eos_buf = try allocator.alloc(i32, eos_budget);
                defer allocator.free(dl_full_eos_buf);
                const dl_dec_eos_buf = try allocator.alloc(i32, eos_budget);
                defer allocator.free(dl_dec_eos_buf);

                const EosPromptRec = struct {
                    prompt_idx: usize,
                    ref_len: usize,
                    launch_len: usize,
                    launch_decode_len: usize,
                    ref_stop_reason: i32,
                    launch_stop_reason: i32,
                    launch_decode_stop_reason: i32,
                    ref_last_tok: i32,
                    launch_last_tok: i32,
                    launch_decode_last_tok: i32,
                    launch_exact: bool,
                    launch_decode_exact: bool,
                };
                var eos_recs = try allocator.alloc(EosPromptRec, eos_prompts.len);
                defer allocator.free(eos_recs);

                var eos_triggered_prompts: usize = 0;
                var l_len_ok: usize = 0;
                var l_stop_ok: usize = 0;
                var l_tok_stop_ok: usize = 0;
                var l_toks_exact: usize = 0;
                var l_toks_cmp: usize = 0;
                var ld_len_ok: usize = 0;
                var ld_stop_ok: usize = 0;
                var ld_tok_stop_ok: usize = 0;
                var ld_toks_exact: usize = 0;
                var ld_toks_cmp: usize = 0;
                var eos_all_exact = true;
                var eos_max_ex: f64 = 0.0;

                for (eos_prompts, 0..) |ep, epi| {
                    // Host reference (strata_step with ignore_eos=0)
                    lib.strata_reset(eng);
                    const ft = lib.strata_prefill(eng, ep.ptr, @intCast(ep.len), 0, null);
                    const snap = lib.strata_prefix_save(eng, @intCast(ep.len));

                    var ref_len: usize = 1;
                    var ref_stop: i32 = 2;
                    ref_eos_buf[0] = ft;
                    if (isEosToken(eos_ids, ft)) {
                        ref_stop = 1;
                    } else {
                        var cur_r = ft;
                        var pos_r: i32 = @intCast(ep.len);
                        while (ref_len < eos_budget) {
                            cur_r = lib.strata_step(eng, cur_r, pos_r, null);
                            pos_r += 1;
                            ref_eos_buf[ref_len] = cur_r;
                            ref_len += 1;
                            if (isEosToken(eos_ids, cur_r)) {
                                ref_stop = 1;
                                break;
                            }
                        }
                    }
                    if (ref_stop == 1) eos_triggered_prompts += 1;
                    const ref_last: i32 = ref_eos_buf[ref_len - 1];

                    // Device-loop launch_decode (ignore_eos=0, exact same post-prefill snapshot)
                    _ = lib.strata_prefix_restore(eng, snap);
                    lib.strata_prefix_free(eng, snap);
                    var ld_len: usize = 1;
                    var ld_stop: i32 = 2;
                    dl_dec_eos_buf[0] = ft;
                    if (isEosToken(eos_ids, ft)) {
                        ld_stop = 1;
                    } else if (eos_budget > 1) {
                        var gcnt_d: i32 = 0;
                        var sr_d: i32 = 0;
                        const rc_ld = lib.strata_devloop_launch_decode.?(devloop.?, ft, @intCast(ep.len), @intCast(eos_budget - 1), 0, eos_ptr, eos_n);
                        const rc_fd = if (rc_ld == 0) lib.strata_devloop_finish.?(devloop.?, dl_dec_eos_buf.ptr + 1, &gcnt_d, &sr_d, null, null) else -1;
                        if (rc_ld != 0 or rc_fd != 0) {
                            std.log.err("strata_devloop_launch_decode (ignore_eos=0) failed on prompt {d}", .{epi});
                            std.process.exit(1);
                        }
                        ld_len = 1 + @as(usize, @intCast(@max(@as(i32, 0), gcnt_d)));
                        ld_stop = sr_d;
                    }
                    const ld_last: i32 = dl_dec_eos_buf[ld_len - 1];

                    // Device-loop full launch (ignore_eos=0, reset + prefill + WHILE graph)
                    var gcnt_f: i32 = 0;
                    var sr_f: i32 = 0;
                    const rc_lf = lib.strata_devloop_launch.?(devloop.?, ep.ptr, @intCast(ep.len), @intCast(eos_budget), 0, eos_ptr, eos_n);
                    const rc_ff = if (rc_lf == 0) lib.strata_devloop_finish.?(devloop.?, dl_full_eos_buf.ptr, &gcnt_f, &sr_f, null, null) else -1;
                    if (rc_lf != 0 or rc_ff != 0) {
                        std.log.err("strata_devloop_launch (ignore_eos=0) failed on prompt {d}", .{epi});
                        std.process.exit(1);
                    }
                    const l_len: usize = @intCast(@max(@as(i32, 0), gcnt_f));
                    const l_stop: i32 = sr_f;
                    const l_last: i32 = if (l_len > 0) dl_full_eos_buf[l_len - 1] else -1;

                    const ex_e = readUnsafeExcess(&lib, eng);
                    if (ex_e > eos_max_ex) eos_max_ex = ex_e;

                    // Bit-for-bit token comparison
                    const l_cmp_max = @max(ref_len, l_len);
                    const l_cmp_min = @min(ref_len, l_len);
                    var l_eq_cnt: usize = 0;
                    for (0..l_cmp_min) |j| {
                        if (dl_full_eos_buf[j] == ref_eos_buf[j]) l_eq_cnt += 1;
                    }
                    l_toks_exact += l_eq_cnt;
                    l_toks_cmp += l_cmp_max;

                    const ld_cmp_max = @max(ref_len, ld_len);
                    const ld_cmp_min = @min(ref_len, ld_len);
                    var ld_eq_cnt: usize = 0;
                    for (0..ld_cmp_min) |j| {
                        if (dl_dec_eos_buf[j] == ref_eos_buf[j]) ld_eq_cnt += 1;
                    }
                    ld_toks_exact += ld_eq_cnt;
                    ld_toks_cmp += ld_cmp_max;

                    const l_len_match = (l_len == ref_len);
                    const l_stop_match = (l_stop == ref_stop);
                    const l_last_match = (l_last == ref_last);
                    const l_prompt_exact = l_len_match and l_stop_match and l_last_match and (l_eq_cnt == ref_len);
                    if (l_len_match) l_len_ok += 1;
                    if (l_stop_match) l_stop_ok += 1;
                    if (l_last_match) l_tok_stop_ok += 1;

                    const ld_len_match = (ld_len == ref_len);
                    const ld_stop_match = (ld_stop == ref_stop);
                    const ld_last_match = (ld_last == ref_last);
                    const ld_prompt_exact = ld_len_match and ld_stop_match and ld_last_match and (ld_eq_cnt == ref_len);
                    if (ld_len_match) ld_len_ok += 1;
                    if (ld_stop_match) ld_stop_ok += 1;
                    if (ld_last_match) ld_tok_stop_ok += 1;

                    if (!l_prompt_exact or !ld_prompt_exact) eos_all_exact = false;

                    eos_recs[epi] = .{
                        .prompt_idx = epi,
                        .ref_len = ref_len,
                        .launch_len = l_len,
                        .launch_decode_len = ld_len,
                        .ref_stop_reason = ref_stop,
                        .launch_stop_reason = l_stop,
                        .launch_decode_stop_reason = ld_stop,
                        .ref_last_tok = ref_last,
                        .launch_last_tok = l_last,
                        .launch_decode_last_tok = ld_last,
                        .launch_exact = l_prompt_exact,
                        .launch_decode_exact = ld_prompt_exact,
                    };
                }

                std.debug.print(
                    "[ZIG-BENCH] B=1 devloop EOS-on (ignore_eos=0, {d} eos IDs): eos_triggered={d}/{d} | launch={d}/{d} toks (len {d}/{d}, stop {d}/{d}) | launch_decode={d}/{d} toks (len {d}/{d}, stop {d}/{d}) | all_exact={} | ex={d:.6}\n",
                    .{
                        eos_ids.len,
                        eos_triggered_prompts,
                        eos_prompts.len,
                        l_toks_exact,
                        l_toks_cmp,
                        l_len_ok,
                        eos_prompts.len,
                        l_stop_ok,
                        eos_prompts.len,
                        ld_toks_exact,
                        ld_toks_cmp,
                        ld_len_ok,
                        eos_prompts.len,
                        ld_stop_ok,
                        eos_prompts.len,
                        eos_all_exact,
                        eos_max_ex,
                    },
                );

                try w.writeAll(",\"eos_parity\":{\"ignore_eos\":0,\"eos_token_ids\":[");
                for (eos_ids, 0..) |eid, ei| {
                    if (ei > 0) try w.writeByte(',');
                    try w.print("{d}", .{eid});
                }
                try w.print(
                    "],\"prompts\":{d},\"budget\":{d},\"eos_triggered_prompts\":{d}," ++
                        "\"launch_length_exact_prompts\":{d},\"launch_stop_reason_exact_prompts\":{d},\"launch_stop_token_exact_prompts\":{d}," ++
                        "\"launch_tokens_exact\":{d},\"launch_tokens_compared\":{d}," ++
                        "\"launch_decode_length_exact_prompts\":{d},\"launch_decode_stop_reason_exact_prompts\":{d},\"launch_decode_stop_token_exact_prompts\":{d}," ++
                        "\"launch_decode_tokens_exact\":{d},\"launch_decode_tokens_compared\":{d}," ++
                        "\"all_exact\":{s},\"unsafe_excess\":{d:.6},\"per_prompt\":[",
                    .{
                        eos_prompts.len,
                        eos_budget,
                        eos_triggered_prompts,
                        l_len_ok,
                        l_stop_ok,
                        l_tok_stop_ok,
                        l_toks_exact,
                        l_toks_cmp,
                        ld_len_ok,
                        ld_stop_ok,
                        ld_tok_stop_ok,
                        ld_toks_exact,
                        ld_toks_cmp,
                        if (eos_all_exact) "true" else "false",
                        eos_max_ex,
                    },
                );
                for (eos_recs, 0..) |er, eri| {
                    if (eri > 0) try w.writeByte(',');
                    try w.print(
                        "{{\"prompt_idx\":{d},\"ref_len\":{d},\"launch_len\":{d},\"launch_decode_len\":{d}," ++
                            "\"ref_stop_reason\":{d},\"launch_stop_reason\":{d},\"launch_decode_stop_reason\":{d}," ++
                            "\"ref_last_tok\":{d},\"launch_last_tok\":{d},\"launch_decode_last_tok\":{d}," ++
                            "\"launch_exact\":{s},\"launch_decode_exact\":{s}}}",
                        .{
                            er.prompt_idx,
                            er.ref_len,
                            er.launch_len,
                            er.launch_decode_len,
                            er.ref_stop_reason,
                            er.launch_stop_reason,
                            er.launch_decode_stop_reason,
                            er.ref_last_tok,
                            er.launch_last_tok,
                            er.launch_decode_last_tok,
                            if (er.launch_exact) "true" else "false",
                            if (er.launch_decode_exact) "true" else "false",
                        },
                    );
                }
                try w.writeAll("]}");
            }
        }

        if (!std.mem.eql(u8, suite, "devloop")) {
            // 3. B=1 MTP Speculative Decode (K=3 and K=4)
            if (enable_mtp) {
                try w.writeAll(",\"b1_mtp\":[");
                const ks = [_]i32{ 3, 4 };
                const spec_buf = try allocator.alloc(i32, n_gen);
                defer allocator.free(spec_buf);
                for (ks, 0..) |dk, ki| {
                    if (lib.strata_clear_suffix_cache) |clr| clr(eng);
                    var st0: cabi.RuntimeStats = .{};
                    lib.strata_get_stats(eng, &st0);
                    var tot_ms: f64 = 0.0;
                    var tot_toks: usize = 0;
                    var exact: usize = 0;
                    var compared: usize = 0;
                    var max_ex: f64 = 0.0;
                    for (div_prompts, 0..) |p, pi| {
                        lib.strata_reset(eng);
                        const ft = lib.strata_prefill(eng, p.ptr, @intCast(p.len), 0, null);
                        const t0 = std.time.nanoTimestamp();
                        const nw = lib.strata_spec_decode_stream(eng, ft, @intCast(p.len), @intCast(n_gen - 1), dk, 0.0, null, 0, null, null, spec_buf.ptr);
                        const t1 = std.time.nanoTimestamp();
                        tot_ms += @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
                        const cnt: usize = @intCast(@max(@as(i32, 0), nw));
                        tot_toks += cnt;
                        compared += 1 + @min(cnt, n_gen - 1);
                        if (ft == gt[pi][0]) exact += 1;
                        for (0..@min(cnt, n_gen - 1)) |j| {
                            if (spec_buf[j] == gt[pi][j + 1]) exact += 1;
                        }
                        const ex = readUnsafeExcess(&lib, eng);
                        if (ex > max_ex) max_ex = ex;
                    }
                    var st1: cabi.RuntimeStats = .{};
                    lib.strata_get_stats(eng, &st1);
                    const dr = st1.spec_rounds - st0.spec_rounds;
                    const da = st1.spec_drafts_accepted - st0.spec_drafts_accepted;
                    const dof = st1.spec_drafts_offered - st0.spec_drafts_offered;
                    const avg_em = if (dr > 0) @as(f64, @floatFromInt(tot_toks)) / @as(f64, @floatFromInt(dr)) else 0.0;
                    const tps = @as(f64, @floatFromInt(tot_toks)) * 1000.0 / @max(tot_ms, 1e-3);
                    std.debug.print("[ZIG-BENCH] B=1 MTP K={d}: {d:.2} tok/s | avg_emit/round={d:.2} | acc={d}/{d} | parity={d}/{d} | ex={d:.6}\n", .{
                        dk, tps, avg_em, da, dof, exact, compared, max_ex,
                    });
                    if (ki > 0) try w.writeByte(',');
                    try w.print(
                        "{{\"k\":{d},\"decode_tok_s\":{d:.2},\"avg_emit_per_round\":{d:.3},\"drafts_accepted\":{d},\"drafts_offered\":{d},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                        .{ dk, tps, avg_em, da, dof, exact, compared, max_ex },
                    );
                }
                try w.writeByte(']');
            }

            // Initialize batch slot pool
            const actual_slots = lib.strata_slot_pool_init(eng, max_slots);
            std.debug.print("[ZIG-BENCH] Slot pool initialized: {d} slots\n", .{actual_slots});

            // 4. B=4 Plain
            if (actual_slots >= 4) {
                const r4p = try runBatchedPlain(allocator, &lib, eng, div_prompts, gt, 4, n_gen);
                std.debug.print("[ZIG-BENCH] B=4 plain: {d:.2} tok/s ({d:.2}/slot) | parity={d}/{d} | ex={d:.6}\n", .{
                    r4p.agg_tok_s, r4p.per_slot_tok_s, r4p.exact_matches, r4p.total_compared, r4p.max_unsafe_excess,
                });
                try w.print(
                    ",\"b4_plain\":{{\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                    .{ r4p.agg_tok_s, r4p.per_slot_tok_s, r4p.exact_matches, r4p.total_compared, r4p.max_unsafe_excess },
                );

                // 5. B=4 Ragged Confidence-Gated MTP Sweep (8 diverse prompts in 2x4 batches)
                if (enable_mtp) {
                    const cfgs = try parseB4Configs(allocator, b4_configs_str);
                    defer allocator.free(cfgs);
                    try w.writeAll(",\"b4_mtp_diverse\":[");
                    var best_cfg: B4Cfg = .{ .k = 3, .min_p = 0.0, .min_k = 1 };
                    var best_tps: f64 = 0.0;
                    for (cfgs, 0..) |c, ci| {
                        const r = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 4, n_gen, c.k, c.min_p, c.min_k);
                        std.debug.print(
                            "[ZIG-BENCH] B=4 MTP (diverse) K={d} min_p={d:.2} min_k={d}: {d:.2} tok/s ({d:.2}/slot) | acc/slot={d:.2} | rounds={d} | parity={d}/{d} | ex={d:.6}\n",
                            .{ c.k, c.min_p, c.min_k, r.agg_tok_s, r.per_slot_tok_s, r.avg_acc_per_slot, r.total_rounds, r.exact_matches, r.total_compared, r.max_unsafe_excess },
                        );
                        if (r.agg_tok_s > best_tps and r.exact_matches == r.total_compared) {
                            best_tps = r.agg_tok_s;
                            best_cfg = c;
                        }
                        if (ci > 0) try w.writeByte(',');
                        try w.print(
                            "{{\"k\":{d},\"min_p\":{d:.3},\"min_k\":{d},\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2}," ++
                                "\"avg_acc_per_slot\":{d:.3},\"rounds\":{d},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ c.k, c.min_p, c.min_k, r.agg_tok_s, r.per_slot_tok_s, r.avg_acc_per_slot, r.total_rounds, r.exact_matches, r.total_compared, r.max_unsafe_excess },
                        );
                    }
                    try w.writeByte(']');

                    // 6. B=4 Structured/Code Suffix + MTP Hybrid (separate workload!)
                    var suf_prompts = try allocator.alloc([]i32, SUFFIX_CODE_PROMPTS.len);
                    defer {
                        for (suf_prompts) |p| allocator.free(p);
                        allocator.free(suf_prompts);
                    }
                    var suf_gt = try allocator.alloc([]i32, SUFFIX_CODE_PROMPTS.len);
                    defer {
                        for (suf_gt) |g| allocator.free(g);
                        allocator.free(suf_gt);
                    }
                    for (SUFFIX_CODE_PROMPTS, 0..) |txt, pi| {
                        const wrapped = try wrapQwenPrompt(allocator, txt);
                        defer allocator.free(wrapped);
                        suf_prompts[pi] = try tokenizer.encode(allocator, wrapped);
                        suf_gt[pi] = try allocator.alloc(i32, n_gen);
                        lib.strata_reset(eng);
                        const ft = lib.strata_prefill(eng, suf_prompts[pi].ptr, @intCast(suf_prompts[pi].len), 0, null);
                        suf_gt[pi][0] = ft;
                        var cur = ft;
                        var pos: i32 = @intCast(suf_prompts[pi].len);
                        for (1..n_gen) |s| {
                            cur = lib.strata_step(eng, cur, pos, null);
                            pos += 1;
                            suf_gt[pi][s] = cur;
                        }
                    }
                    const r_suf_k3 = try runBatchedMtp(allocator, &lib, eng, suf_prompts, suf_gt, 4, n_gen, 3, 0.0, 1);
                    const r_suf_best = try runBatchedMtp(allocator, &lib, eng, suf_prompts, suf_gt, 4, n_gen, best_cfg.k, best_cfg.min_p, best_cfg.min_k);
                    const r_suf_k6 = try runBatchedMtp(allocator, &lib, eng, suf_prompts, suf_gt, 4, n_gen, 6, best_cfg.min_p, best_cfg.min_k);
                    std.debug.print(
                        "[ZIG-BENCH] B=4 Suffix+MTP (structured code): K=3 -> {d:.2} tok/s (acc={d:.2}, parity={d}/{d}) | best(K={d},p={d:.2}) -> {d:.2} tok/s (acc={d:.2}, parity={d}/{d}) | K=6 -> {d:.2} tok/s (acc={d:.2}, parity={d}/{d})\n",
                        .{
                            r_suf_k3.agg_tok_s, r_suf_k3.avg_acc_per_slot, r_suf_k3.exact_matches, r_suf_k3.total_compared,
                            best_cfg.k, best_cfg.min_p, r_suf_best.agg_tok_s, r_suf_best.avg_acc_per_slot, r_suf_best.exact_matches, r_suf_best.total_compared,
                            r_suf_k6.agg_tok_s, r_suf_k6.avg_acc_per_slot, r_suf_k6.exact_matches, r_suf_k6.total_compared,
                        },
                    );
                    try w.print(
                        ",\"b4_suffix_code\":{{" ++
                            "\"k3_uniform\":{{\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}," ++
                            "\"best_cfg\":{{\"k\":{d},\"min_p\":{d:.3},\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}," ++
                            "\"k6_hybrid\":{{\"k\":6,\"min_p\":{d:.3},\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}}}",
                        .{
                            r_suf_k3.agg_tok_s, r_suf_k3.per_slot_tok_s, r_suf_k3.avg_acc_per_slot, r_suf_k3.exact_matches, r_suf_k3.total_compared, r_suf_k3.max_unsafe_excess,
                            best_cfg.k, best_cfg.min_p, r_suf_best.agg_tok_s, r_suf_best.per_slot_tok_s, r_suf_best.avg_acc_per_slot, r_suf_best.exact_matches, r_suf_best.total_compared, r_suf_best.max_unsafe_excess,
                            best_cfg.min_p, r_suf_k6.agg_tok_s, r_suf_k6.per_slot_tok_s, r_suf_k6.avg_acc_per_slot, r_suf_k6.exact_matches, r_suf_k6.total_compared, r_suf_k6.max_unsafe_excess,
                        },
                    );
                }
            }

            // 7. B=8, B=16, B=32, B=64 Batched Scaling
            if (run_b8_b32) {
                try w.writeAll(",\"batch_scaling\":[");
                var first_bs = true;
                const bs_list = [_]usize{ 8, 16, 32, 64 };
                for (bs_list) |B_cur| {
                    if (actual_slots < @as(i32, @intCast(B_cur))) continue;
                    const rp = try runBatchedPlain(allocator, &lib, eng, div_prompts, gt, B_cur, n_gen);
                    std.debug.print("[ZIG-BENCH] B={d} plain: {d:.2} tok/s ({d:.2}/slot) | parity={d}/{d} | ex={d:.6}\n", .{
                        B_cur, rp.agg_tok_s, rp.per_slot_tok_s, rp.exact_matches, rp.total_compared, rp.max_unsafe_excess,
                    });
                    if (!first_bs) try w.writeByte(',');
                    first_bs = false;
                    try w.print(
                        "{{\"B\":{d},\"mode\":\"plain\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                        .{ B_cur, rp.agg_tok_s, rp.per_slot_tok_s, rp.exact_matches, rp.total_compared, rp.max_unsafe_excess },
                    );
                    if (B_cur == 8 and enable_mtp) {
                        if (b8_configs_str.len > 0) {
                            var it8 = std.mem.splitScalar(u8, b8_configs_str, ',');
                            while (it8.next()) |tok8| {
                                if (tok8.len == 0) continue;
                                var pt8 = std.mem.splitScalar(u8, tok8, ':');
                                const ks8 = pt8.next() orelse continue;
                                const ps8 = pt8.next() orelse "0.0";
                                const mk8s = pt8.next() orelse "1";
                                const k8 = try std.fmt.parseInt(i32, ks8, 10);
                                const p8 = try std.fmt.parseFloat(f32, ps8);
                                const mk8 = try std.fmt.parseInt(i32, mk8s, 10);
                                const r8 = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 8, n_gen, k8, p8, mk8);
                                std.debug.print("[ZIG-BENCH] B=8 MTP K={d} p={d:.2} mk={d}: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                                    k8, p8, mk8, r8.agg_tok_s, r8.per_slot_tok_s, r8.avg_acc_per_slot, r8.exact_matches, r8.total_compared, r8.max_unsafe_excess,
                                });
                                try w.print(
                                    ",{{\"B\":8,\"mode\":\"mtp_k{d}_p{d:.2}_mk{d}\",\"k\":{d},\"min_p\":{d:.3},\"min_k\":{d},\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                                    .{ k8, p8, mk8, k8, p8, mk8, r8.agg_tok_s, r8.per_slot_tok_s, r8.avg_acc_per_slot, r8.exact_matches, r8.total_compared, r8.max_unsafe_excess },
                                );
                            }
                        } else {
                            const rmu = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 8, n_gen, 3, 0.0, 1);
                            std.debug.print("[ZIG-BENCH] B=8 MTP K=3 uniform: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                                rmu.agg_tok_s, rmu.per_slot_tok_s, rmu.avg_acc_per_slot, rmu.exact_matches, rmu.total_compared, rmu.max_unsafe_excess,
                            });
                            try w.print(
                                ",{{\"B\":8,\"mode\":\"mtp_k3_uniform\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                                .{ rmu.agg_tok_s, rmu.per_slot_tok_s, rmu.avg_acc_per_slot, rmu.exact_matches, rmu.total_compared, rmu.max_unsafe_excess },
                            );
                            const rm = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 8, n_gen, 3, -0.35, 1);
                            std.debug.print("[ZIG-BENCH] B=8 MTP K=3 p=-0.35: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                                rm.agg_tok_s, rm.per_slot_tok_s, rm.avg_acc_per_slot, rm.exact_matches, rm.total_compared, rm.max_unsafe_excess,
                            });
                            try w.print(
                                ",{{\"B\":8,\"mode\":\"mtp_k3_p-0.35\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                                .{ rm.agg_tok_s, rm.per_slot_tok_s, rm.avg_acc_per_slot, rm.exact_matches, rm.total_compared, rm.max_unsafe_excess },
                            );
                        }
                    }
                    if (B_cur == 16 and enable_mtp) {
                        const r16u = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 16, n_gen, 3, 0.0, 1);
                        std.debug.print("[ZIG-BENCH] B=16 MTP K=3 uniform: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                            r16u.agg_tok_s, r16u.per_slot_tok_s, r16u.avg_acc_per_slot, r16u.exact_matches, r16u.total_compared, r16u.max_unsafe_excess,
                        });
                        try w.print(
                            ",{{\"B\":16,\"mode\":\"mtp_k3_uniform\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ r16u.agg_tok_s, r16u.per_slot_tok_s, r16u.avg_acc_per_slot, r16u.exact_matches, r16u.total_compared, r16u.max_unsafe_excess },
                        );
                        const r16r = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 16, n_gen, 3, -0.35, 1);
                        std.debug.print("[ZIG-BENCH] B=16 MTP K=3 p=-0.35: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                            r16r.agg_tok_s, r16r.per_slot_tok_s, r16r.avg_acc_per_slot, r16r.exact_matches, r16r.total_compared, r16r.max_unsafe_excess,
                        });
                        try w.print(
                            ",{{\"B\":16,\"mode\":\"mtp_k3_p-0.35\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ r16r.agg_tok_s, r16r.per_slot_tok_s, r16r.avg_acc_per_slot, r16r.exact_matches, r16r.total_compared, r16r.max_unsafe_excess },
                        );
                    }
                    if (B_cur == 32 and enable_mtp) {
                        const r32u = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 32, n_gen, 3, 0.0, 1);
                        std.debug.print("[ZIG-BENCH] B=32 MTP K=3 uniform: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                            r32u.agg_tok_s, r32u.per_slot_tok_s, r32u.avg_acc_per_slot, r32u.exact_matches, r32u.total_compared, r32u.max_unsafe_excess,
                        });
                        try w.print(
                            ",{{\"B\":32,\"mode\":\"mtp_k3_uniform\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ r32u.agg_tok_s, r32u.per_slot_tok_s, r32u.avg_acc_per_slot, r32u.exact_matches, r32u.total_compared, r32u.max_unsafe_excess },
                        );
                        const r32k2 = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 32, n_gen, 2, 0.0, 1);
                        std.debug.print("[ZIG-BENCH] B=32 MTP K=2 uniform: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                            r32k2.agg_tok_s, r32k2.per_slot_tok_s, r32k2.avg_acc_per_slot, r32k2.exact_matches, r32k2.total_compared, r32k2.max_unsafe_excess,
                        });
                        try w.print(
                            ",{{\"B\":32,\"mode\":\"mtp_k2_uniform\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ r32k2.agg_tok_s, r32k2.per_slot_tok_s, r32k2.avg_acc_per_slot, r32k2.exact_matches, r32k2.total_compared, r32k2.max_unsafe_excess },
                        );
                    }
                    if (B_cur == 64 and enable_mtp) {
                        const r64u = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 64, n_gen, 3, 0.0, 1);
                        std.debug.print("[ZIG-BENCH] B=64 MTP K=3 uniform: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                            r64u.agg_tok_s, r64u.per_slot_tok_s, r64u.avg_acc_per_slot, r64u.exact_matches, r64u.total_compared, r64u.max_unsafe_excess,
                        });
                        try w.print(
                            ",{{\"B\":64,\"mode\":\"mtp_k3_uniform\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ r64u.agg_tok_s, r64u.per_slot_tok_s, r64u.avg_acc_per_slot, r64u.exact_matches, r64u.total_compared, r64u.max_unsafe_excess },
                        );
                        const r64k2 = try runBatchedMtp(allocator, &lib, eng, div_prompts, gt, 64, n_gen, 2, 0.0, 1);
                        std.debug.print("[ZIG-BENCH] B=64 MTP K=2 uniform: {d:.2} tok/s ({d:.2}/slot) | acc={d:.2} | parity={d}/{d} | ex={d:.6}\n", .{
                            r64k2.agg_tok_s, r64k2.per_slot_tok_s, r64k2.avg_acc_per_slot, r64k2.exact_matches, r64k2.total_compared, r64k2.max_unsafe_excess,
                        });
                        try w.print(
                            ",{{\"B\":64,\"mode\":\"mtp_k2_uniform\",\"agg_tok_s\":{d:.2},\"per_slot_tok_s\":{d:.2},\"avg_acc_per_slot\":{d:.3},\"exact_matches\":{d},\"total_compared\":{d},\"unsafe_excess\":{d:.6}}}",
                            .{ r64k2.agg_tok_s, r64k2.per_slot_tok_s, r64k2.avg_acc_per_slot, r64k2.exact_matches, r64k2.total_compared, r64k2.max_unsafe_excess },
                        );
                    }
                }
                try w.writeByte(']');
            }
        }
        try w.writeByte('}');
    }

    if (out_path.len > 0) {
        const f = try std.fs.cwd().createFile(out_path, .{});
        defer f.close();
        try f.writeAll(json.items);
        try f.writeAll("\n");
        std.debug.print("[ZIG-BENCH] Wrote JSON receipt to {s}\n", .{out_path});
    } else {
        try std.io.getStdOut().writeAll(json.items);
        try std.io.getStdOut().writeAll("\n");
    }
}


test "EOS token ID parsing from generation_config and config JSON" {
    const alloc = std.testing.allocator;
    var list = std.ArrayList(i32).init(alloc);
    defer list.deinit();

    appendEosIdsFromJsonSlice(alloc, &list, "{\"eos_token_id\":[248046,248044]}", 8);
    appendEosIdsFromJsonSlice(alloc, &list, "{\"eos_token_id\":248044}", 8);
    appendEosIdsFromJsonSlice(alloc, &list, "{\"eos_token_id\":151645}", 8);

    try std.testing.expectEqual(@as(usize, 3), list.items.len);
    try std.testing.expectEqual(@as(i32, 248046), list.items[0]);
    try std.testing.expectEqual(@as(i32, 248044), list.items[1]);
    try std.testing.expectEqual(@as(i32, 151645), list.items[2]);
    try std.testing.expect(isEosToken(list.items, 248046));
    try std.testing.expect(!isEosToken(list.items, 42));
}

test "SHA-256 provenance file hash matches known NIST vector" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "abc.txt", .data = "abc" });
    const full = try tmp.dir.realpathAlloc(alloc, "abc.txt");
    defer alloc.free(full);

    const got = try sha256FileHex(alloc, full);
    defer alloc.free(got);
    try std.testing.expectEqualStrings(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        got,
    );
}
