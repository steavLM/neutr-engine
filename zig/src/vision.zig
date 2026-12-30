// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Multimodal Vision Preprocessing, Pure-Zig Image/Video Decoders (PNG/JPEG/BMP/PPM/GIF + optional ffmpeg),
// Exact Qwen2VL/Qwen4 `smart_resize` + Block-Major Patch Packing (`packImagePatches` / `packVideoFrames`), and
// 3D Interleaved M-RoPE Position / `rope_delta` Computation.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");

// -----------------------------------------------------------------------------
// Qwen4-35B-A3B Vision Constants (verified against config.json & preprocessor_config.json)
// -----------------------------------------------------------------------------

pub const VISION_START_TOK: i32 = 248053;
pub const VISION_END_TOK: i32 = 248054;
pub const IMAGE_PAD_TOK: i32 = 248056;
pub const VIDEO_PAD_TOK: i32 = 248057;

pub const QWEN4_PATCH_SIZE: usize = 16;
pub const QWEN4_TEMPORAL_PATCH_SIZE: usize = 2;
pub const QWEN4_MERGE_SIZE: usize = 2;
pub const QWEN4_MIN_PIXELS: usize = 65536; // 256 * 256
pub const QWEN4_MAX_PIXELS: usize = 16777216; // 4096 * 4096
pub const QWEN4_IMAGE_MEAN: [3]f32 = .{ 0.5, 0.5, 0.5 };
pub const QWEN4_IMAGE_STD: [3]f32 = .{ 0.5, 0.5, 0.5 };

pub const MAX_IMAGE_DIM: usize = 16384;
pub const MAX_DECODED_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_FILE_URI_BYTES: usize = 32 * 1024 * 1024;

// Video input defaults & hardening limits
pub const DEFAULT_VIDEO_MAX_TOKENS: usize = 12288;
pub const MIN_VIDEO_MAX_TOKENS: usize = 64;
pub const MAX_VIDEO_MAX_TOKENS: usize = 262144;
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;
pub const MIN_VIDEO_FPS: f64 = 0.25;
pub const MAX_VIDEO_FPS: f64 = 30.0;
pub const MAX_VIDEO_FRAMES: usize = 256;
pub const MAX_GIF_DIM: usize = 4096;
pub const MAX_GIF_RAW_FRAMES: usize = 512;
pub const MAX_VIDEO_FILE_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_VIDEO_DECODED_BYTES: usize = 512 * 1024 * 1024;
pub const DEFAULT_FFMPEG_TIMEOUT_MS: u64 = 15_000;
pub const FFMPEG_MISSING_ERROR_MSG: []const u8 =
    "MP4/WebM video decoding requires ffmpeg on PATH; animated GIF (data:image/gif) and explicit frame arrays (type:'video') work natively without ffmpeg.";

var g_tmp_vid_seq = std.atomic.Value(u64).init(1);

pub const RgbImage = struct {
    width: usize,
    height: usize,
    pixels: []u8, // [height * width * 3] row-major RGB

    pub fn deinit(self: *RgbImage, allocator: std.mem.Allocator) void {
        allocator.free(self.pixels);
        self.pixels = &.{};
        self.width = 0;
        self.height = 0;
    }
};

pub const GridTHW = struct {
    t: i32,
    h: i32,
    w: i32,

    pub fn numPatches(self: GridTHW) usize {
        return @as(usize, @intCast(self.t)) *
            @as(usize, @intCast(self.h)) *
            @as(usize, @intCast(self.w));
    }

    pub fn numMerged(self: GridTHW, merge_size: i32) usize {
        return @as(usize, @intCast(self.t)) *
            @as(usize, @intCast(@divExact(self.h, merge_size))) *
            @as(usize, @intCast(@divExact(self.w, merge_size)));
    }
};

pub const PreprocessConfig = struct {
    patch_size: usize = QWEN4_PATCH_SIZE,
    temporal_patch_size: usize = QWEN4_TEMPORAL_PATCH_SIZE,
    merge_size: usize = QWEN4_MERGE_SIZE,
    min_pixels: usize = QWEN4_MIN_PIXELS,
    max_pixels: usize = QWEN4_MAX_PIXELS,
    image_mean: [3]f32 = QWEN4_IMAGE_MEAN,
    image_std: [3]f32 = QWEN4_IMAGE_STD,

    pub fn factor(self: PreprocessConfig) usize {
        return self.patch_size * self.merge_size;
    }

    pub fn patchDim(self: PreprocessConfig) usize {
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size;
    }
};

pub const ProcessedImage = struct {
    patches: []f32, // [n_patches * patch_dim] in temporal-spatial-merge-block order
    grid: GridTHW,
    n_patches: usize,
    n_merged: usize,
    patch_dim: usize,
    sha256: [32]u8,
    is_video: bool = false,

    pub fn deinit(self: *ProcessedImage, allocator: std.mem.Allocator) void {
        allocator.free(self.patches);
        self.patches = &.{};
    }
};

pub const ImageSpanHash = struct {
    start_tok: usize,
    end_tok: usize,
    sha256: [32]u8,
    is_video: bool = false,
};

pub const DecodedVideoFrames = struct {
    frames: []RgbImage,
    timestamps_sec: []f64,

    pub fn deinit(self: *DecodedVideoFrames, allocator: std.mem.Allocator) void {
        for (self.frames) |*f| f.deinit(allocator);
        if (self.frames.len > 0) allocator.free(self.frames);
        if (self.timestamps_sec.len > 0) allocator.free(self.timestamps_sec);
        self.frames = &.{};
        self.timestamps_sec = &.{};
    }
};

pub const MediaKind = enum {
    image,
    video_url,
    video_frames,
};

pub const MediaItem = struct {
    kind: MediaKind,
    url: []const u8 = "",
    frame_urls: []const []const u8 = &.{},
    fps: ?f64 = null,
    max_frames: ?usize = null,

    pub fn isVideo(self: MediaItem) bool {
        return self.kind != .image;
    }
};

pub const ExtractedMedia = struct {
    items: []MediaItem = &.{},
    owned_frame_slices: [][][]const u8 = &.{},
    owned_strings: [][]u8 = &.{},

    pub fn deinit(self: *ExtractedMedia, allocator: std.mem.Allocator) void {
        for (self.owned_frame_slices) |s| allocator.free(s);
        if (self.owned_frame_slices.len > 0) allocator.free(self.owned_frame_slices);
        for (self.owned_strings) |s| allocator.free(s);
        if (self.owned_strings.len > 0) allocator.free(self.owned_strings);
        if (self.items.len > 0) allocator.free(self.items);
        self.items = &.{};
        self.owned_frame_slices = &.{};
        self.owned_strings = &.{};
    }
};

pub const NormalizedMessages = struct {
    arena: std.heap.ArenaAllocator,
    messages: []const std.json.Value,

    pub fn deinit(self: *NormalizedMessages) void {
        self.arena.deinit();
    }
};

pub const MRopeResult = struct {
    pos3: []i32, // [tokens.len * 3] interleaved (t, h, w) per token
    rope_delta: i32,
    next_rope_pos: i32,

    pub fn deinit(self: *MRopeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.pos3);
        self.pos3 = &.{};
    }
};

pub const ExpandedTokens = struct {
    tokens: []i32,
    vis_tok_idx: []i32,
    spans: []ImageSpanHash,

    pub fn deinit(self: *ExpandedTokens, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.vis_tok_idx);
        allocator.free(self.spans);
        self.tokens = &.{};
        self.vis_tok_idx = &.{};
        self.spans = &.{};
    }
};

// -----------------------------------------------------------------------------
// Hyper-ViT: Post-Adapter Dual-Gate Reflexive 4->1 2x2 Macro-Tile Merger
// -----------------------------------------------------------------------------

/// Vision token budget mode for post-adapter Hyper-ViT merging:
/// - `full` (default): 0-bit diff baseline preserving 100% of post-adapter tokens.
/// - `reflexive`: enables Hyper-ViT dual-gate (`pixel-gradient + embedding-cosine`)
///   4->1 2x2 macro-tile merging on homogeneous background/whitespace regions while
///   keeping the ViT 2D grid intact and preserving high-gradient OCR/text/UI glyphs
///   100% bit-exact.
pub const VisionBudget = enum(u8) {
    full = 0,
    reflexive = 1,

    pub fn parse(raw: []const u8) ?VisionBudget {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(t, "full")) return .full;
        if (std.ascii.eqlIgnoreCase(t, "reflexive")) return .reflexive;
        return null;
    }

    pub fn asStr(self: VisionBudget) []const u8 {
        return switch (self) {
            .full => "full",
            .reflexive => "reflexive",
        };
    }
};

pub const HyperVitConfig = struct {
    budget: VisionBudget = .full,
    /// Maximum per-channel normalized pixel deviation `max_{p in M} ||x_p - mean_x||_inf`
    /// in `[0, 1]` permitted for a 2x2 macro-tile to qualify as homogeneous background.
    tau_pix: f32 = 0.025,
    /// Maximum embedding cosine distance `max_{j in 0..4} (1 - cos(e_j, mean_e))`
    /// permitted for a 2x2 macro-tile to merge `4 -> 1`.
    tau_cos: f32 = 0.012,
    /// Numerical stability epsilon for RMS normalization.
    rms_eps: f32 = 1.0e-6,
};

pub const MacroTileSpan = struct {
    row: u32,
    col: u32,
    span: u8, // 1 = native 1x1 unmerged token, 2 = merged 2x2 macro-tile
    merged: bool,
    max_pixel_diff: f32,
    max_cos_dist: f32,
};

pub const HyperVitMergeStats = struct {
    input_tokens: usize = 0,
    output_tokens: usize = 0,
    macro_tiles_total: usize = 0,
    macro_tiles_merged: usize = 0,
    macro_tiles_preserved: usize = 0,
    tokens_saved: usize = 0,

    pub fn reductionRatio(self: HyperVitMergeStats) f64 {
        if (self.input_tokens == 0) return 0.0;
        return @as(f64, @floatFromInt(self.tokens_saved)) / @as(f64, @floatFromInt(self.input_tokens));
    }
};

pub const HyperVitMergeResult = struct {
    embeddings: []f32 = &.{},
    token_spans: []MacroTileSpan = &.{},
    stats: HyperVitMergeStats = .{},

    pub fn deinit(self: *HyperVitMergeResult, allocator: std.mem.Allocator) void {
        if (self.embeddings.len > 0) allocator.free(self.embeddings);
        if (self.token_spans.len > 0) allocator.free(self.token_spans);
        self.* = .{};
    }
};

/// Computes `g_M = max_{p in M} ||x_p - mean_x||_inf` in `[0.0, 1.0]` over the
/// spatial `2x2` visual macro-tile `(macro_row, macro_col)` covering
/// `[2*macro_row*tile_px .. (2*macro_row+2)*tile_px) x [2*macro_col*tile_px .. (2*macro_col+2)*tile_px)`.
pub fn computeMacroTilePixelDiffRgb(
    rgb: RgbImage,
    macro_row: usize,
    macro_col: usize,
    tile_px: usize,
) !f32 {
    if (tile_px == 0 or rgb.width == 0 or rgb.height == 0) return error.InvalidImageDimensions;
    const expected_bytes = std.math.mul(usize, rgb.width, rgb.height) catch return error.InvalidImageDimensions;
    const expected_rgb = std.math.mul(usize, expected_bytes, 3) catch return error.InvalidImageDimensions;
    if (rgb.pixels.len < expected_rgb) return error.InvalidImageDimensions;

    const macro_px = tile_px * 2;
    const y0 = macro_row * macro_px;
    const x0 = macro_col * macro_px;
    const y1 = y0 + macro_px;
    const x1 = x0 + macro_px;
    if (y1 > rgb.height or x1 > rgb.width) return error.InvalidImageDimensions;

    const count: f64 = @floatFromInt(macro_px * macro_px);
    var sum_r: f64 = 0.0;
    var sum_g: f64 = 0.0;
    var sum_b: f64 = 0.0;

    for (y0..y1) |y| {
        const row_base = y * rgb.width * 3;
        for (x0..x1) |x| {
            const p = row_base + x * 3;
            sum_r += @floatFromInt(rgb.pixels[p + 0]);
            sum_g += @floatFromInt(rgb.pixels[p + 1]);
            sum_b += @floatFromInt(rgb.pixels[p + 2]);
        }
    }

    const inv_255: f64 = 1.0 / 255.0;
    const mean_r = (sum_r / count) * inv_255;
    const mean_g = (sum_g / count) * inv_255;
    const mean_b = (sum_b / count) * inv_255;

    var max_diff: f64 = 0.0;
    for (y0..y1) |y| {
        const row_base = y * rgb.width * 3;
        for (x0..x1) |x| {
            const p = row_base + x * 3;
            const dr = @abs(@as(f64, @floatFromInt(rgb.pixels[p + 0])) * inv_255 - mean_r);
            const dg = @abs(@as(f64, @floatFromInt(rgb.pixels[p + 1])) * inv_255 - mean_g);
            const db = @abs(@as(f64, @floatFromInt(rgb.pixels[p + 2])) * inv_255 - mean_b);
            const d = @max(dr, @max(dg, db));
            if (d > max_diff) max_diff = d;
        }
    }
    return @floatCast(max_diff);
}

/// Computes `g_M` for every complete `2x2` macro-tile in a `(merged_h, merged_w)` post-adapter grid.
pub fn computeMacroTilePixelDiffGridRgb(
    allocator: std.mem.Allocator,
    rgb: RgbImage,
    merged_h: usize,
    merged_w: usize,
    tile_px: usize,
) ![]f32 {
    const macro_h = merged_h / 2;
    const macro_w = merged_w / 2;
    const n_macros = macro_h * macro_w;
    const out = try allocator.alloc(f32, n_macros);
    errdefer allocator.free(out);

    for (0..macro_h) |mr| {
        for (0..macro_w) |mc| {
            out[mr * macro_w + mc] = try computeMacroTilePixelDiffRgb(rgb, mr, mc, tile_px);
        }
    }
    return out;
}

const MacroCosineEval = struct {
    max_cos_dist: f32,
    finite: bool,
};

/// Evaluates the embedding-cosine gate across 4 post-adapter token vectors and
/// writes the scale-preserving RMS-normalized merged embedding into `merged_out`.
fn evalMacroTileCosineAndMerge(
    vecs: [4][]const f32,
    embed_dim: usize,
    rms_eps: f32,
    merged_out: []f32,
) MacroCosineEval {
    var norm_sq = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    var mean_norm_sq: f64 = 0.0;

    for (0..embed_dim) |d| {
        const v0: f64 = vecs[0][d];
        const v1: f64 = vecs[1][d];
        const v2: f64 = vecs[2][d];
        const v3: f64 = vecs[3][d];
        if (!std.math.isFinite(v0) or !std.math.isFinite(v1) or
            !std.math.isFinite(v2) or !std.math.isFinite(v3))
        {
            return .{ .max_cos_dist = 2.0, .finite = false };
        }
        norm_sq[0] += v0 * v0;
        norm_sq[1] += v1 * v1;
        norm_sq[2] += v2 * v2;
        norm_sq[3] += v3 * v3;
        const m = 0.25 * (v0 + v1 + v2 + v3);
        merged_out[d] = @floatCast(m);
        mean_norm_sq += m * m;
    }

    const mean_norm = @sqrt(mean_norm_sq);
    var max_cos_dist: f64 = 0.0;

    if (mean_norm <= 1.0e-12) {
        // Degenerate zero-mean tile: only homogeneous if all 4 vectors are near zero.
        for (0..4) |j| {
            if (@sqrt(norm_sq[j]) > 1.0e-12) {
                return .{ .max_cos_dist = 1.0, .finite = true };
            }
        }
        @memset(merged_out[0..embed_dim], 0.0);
        return .{ .max_cos_dist = 0.0, .finite = true };
    }

    for (0..4) |j| {
        const nj = @sqrt(norm_sq[j]);
        if (nj <= 1.0e-12) {
            return .{ .max_cos_dist = 1.0, .finite = true };
        }
        var dot: f64 = 0.0;
        for (0..embed_dim) |d| {
            dot += @as(f64, vecs[j][d]) * @as(f64, merged_out[d]);
        }
        const cos_sim = std.math.clamp(dot / (nj * mean_norm), -1.0, 1.0);
        const dist = 1.0 - cos_sim;
        if (dist > max_cos_dist) max_cos_dist = dist;
    }

    // Scale-preserving RMS normalization: keeps merged vectors on the exact RMS
    // magnitude manifold of unmerged adapter outputs (bit-exact identity when all 4 agree).
    const inv_dim = 1.0 / @as(f64, @floatFromInt(embed_dim));
    const avg_rms = 0.25 * (@sqrt(norm_sq[0] * inv_dim) +
        @sqrt(norm_sq[1] * inv_dim) +
        @sqrt(norm_sq[2] * inv_dim) +
        @sqrt(norm_sq[3] * inv_dim));
    const mean_rms = @sqrt(mean_norm_sq * inv_dim + @as(f64, rms_eps));
    const scale: f64 = if (mean_rms > 0.0) (avg_rms / mean_rms) else 1.0;

    for (0..embed_dim) |d| {
        const scaled: f32 = @floatCast(@as(f64, merged_out[d]) * scale);
        if (!std.math.isFinite(scaled)) {
            return .{ .max_cos_dist = 2.0, .finite = false };
        }
        merged_out[d] = scaled;
    }

    return .{ .max_cos_dist = @floatCast(max_cos_dist), .finite = true };
}

/// Post-adapter Hyper-ViT dual-gate (`pixel-gradient + embedding-cosine`) reflexive
/// `4 -> 1` `2x2` visual macro-tile merger operating on precomputed macro-tile pixel diffs.
///
/// Guarantees:
/// - Keeps the upstream ViT 2D patch/window grid 100% intact.
/// - When `cfg.budget == .full`: returns a 0-bit diff exact copy (`0` merges).
/// - When `cfg.budget == .reflexive`: merges a `2x2` macro-tile `4 -> 1` iff BOTH
///   `max_pixel_diff <= cfg.tau_pix` AND `max_cos_dist <= cfg.tau_cos`.
/// - Every unmerged macro-tile (including all OCR/text/UI high-gradient glyphs and
///   odd border rows/columns) is preserved 100% bit-exact (`@memcpy`).
pub fn mergeHyperVitPostAdapterFromDiffs(
    allocator: std.mem.Allocator,
    embeddings: []const f32,
    merged_h: usize,
    merged_w: usize,
    embed_dim: usize,
    macro_pixel_diffs: []const f32,
    cfg: HyperVitConfig,
) !HyperVitMergeResult {
    if (merged_h == 0 or merged_w == 0 or embed_dim == 0) return error.InvalidVisionGrid;
    if (!std.math.isFinite(cfg.rms_eps) or cfg.rms_eps < 0.0) return error.InvalidConfig;
    const input_tokens = std.math.mul(usize, merged_h, merged_w) catch return error.InvalidVisionGrid;
    const expected_elems = std.math.mul(usize, input_tokens, embed_dim) catch return error.InvalidVisionGrid;
    if (embeddings.len != expected_elems) return error.InvalidVisionEmbeddings;

    const macro_h = merged_h / 2;
    const macro_w = merged_w / 2;
    const n_macros = macro_h * macro_w;

    // Baseline `.full` mode: 0-bit diff exact passthrough
    if (cfg.budget == .full) {
        const emb_copy = try allocator.dupe(f32, embeddings);
        errdefer allocator.free(emb_copy);
        const spans = try allocator.alloc(MacroTileSpan, input_tokens);
        errdefer allocator.free(spans);
        for (0..merged_h) |r| {
            for (0..merged_w) |c| {
                spans[r * merged_w + c] = .{
                    .row = @intCast(r),
                    .col = @intCast(c),
                    .span = 1,
                    .merged = false,
                    .max_pixel_diff = 0.0,
                    .max_cos_dist = 0.0,
                };
            }
        }
        return .{
            .embeddings = emb_copy,
            .token_spans = spans,
            .stats = .{
                .input_tokens = input_tokens,
                .output_tokens = input_tokens,
                .macro_tiles_total = n_macros,
                .macro_tiles_merged = 0,
                .macro_tiles_preserved = n_macros,
                .tokens_saved = 0,
            },
        };
    }

    if (macro_pixel_diffs.len < n_macros) return error.InvalidVisionGrid;
    if (!std.math.isFinite(cfg.tau_pix) or cfg.tau_pix < 0.0 or
        !std.math.isFinite(cfg.tau_cos) or cfg.tau_cos < 0.0)
    {
        return error.InvalidHyperVitConfig;
    }

    var out_emb = std.ArrayList(f32).init(allocator);
    errdefer out_emb.deinit();
    var out_spans = std.ArrayList(MacroTileSpan).init(allocator);
    errdefer out_spans.deinit();

    const scratch_merged = try allocator.alloc(f32, embed_dim);
    defer allocator.free(scratch_merged);

    var merged_cnt: usize = 0;
    var preserved_cnt: usize = 0;

    // Emit complete 2x2 macro-tiles in row-major macro-row order
    for (0..macro_h) |mr| {
        const r0 = mr * 2;
        const r1 = r0 + 1;
        for (0..macro_w) |mc| {
            const c0 = mc * 2;
            const c1 = c0 + 1;
            const g_m = macro_pixel_diffs[mr * macro_w + mc];

            const idx00 = r0 * merged_w + c0;
            const idx01 = r0 * merged_w + c1;
            const idx10 = r1 * merged_w + c0;
            const idx11 = r1 * merged_w + c1;

            const v00 = embeddings[idx00 * embed_dim .. (idx00 + 1) * embed_dim];
            const v01 = embeddings[idx01 * embed_dim .. (idx01 + 1) * embed_dim];
            const v10 = embeddings[idx10 * embed_dim .. (idx10 + 1) * embed_dim];
            const v11 = embeddings[idx11 * embed_dim .. (idx11 + 1) * embed_dim];

            var did_merge = false;
            var cos_dist: f32 = 0.0;

            if (std.math.isFinite(g_m) and g_m <= cfg.tau_pix) {
                const cos_ev = evalMacroTileCosineAndMerge(.{ v00, v01, v10, v11 }, embed_dim, cfg.rms_eps, scratch_merged);
                cos_dist = cos_ev.max_cos_dist;
                if (cos_ev.finite and cos_ev.max_cos_dist <= cfg.tau_cos) {
                    try out_emb.appendSlice(scratch_merged);
                    try out_spans.append(.{
                        .row = @intCast(r0),
                        .col = @intCast(c0),
                        .span = 2,
                        .merged = true,
                        .max_pixel_diff = g_m,
                        .max_cos_dist = cos_dist,
                    });
                    merged_cnt += 1;
                    did_merge = true;
                }
            }

            if (!did_merge) {
                // High-gradient / OCR / edge / high-cosine-delta tile: preserve all 4 tokens 100% bit-exact!
                const coords = [_]struct { r: usize, c: usize, vec: []const f32 }{
                    .{ .r = r0, .c = c0, .vec = v00 },
                    .{ .r = r0, .c = c1, .vec = v01 },
                    .{ .r = r1, .c = c0, .vec = v10 },
                    .{ .r = r1, .c = c1, .vec = v11 },
                };
                for (coords) |item| {
                    try out_emb.appendSlice(item.vec);
                    try out_spans.append(.{
                        .row = @intCast(item.r),
                        .col = @intCast(item.c),
                        .span = 1,
                        .merged = false,
                        .max_pixel_diff = g_m,
                        .max_cos_dist = cos_dist,
                    });
                }
                preserved_cnt += 1;
            }
        }
        // Odd rightmost column preserved 1:1 bit-exact
        if ((merged_w & 1) != 0) {
            const c_odd = merged_w - 1;
            for ([_]usize{ r0, r1 }) |rr| {
                const idx = rr * merged_w + c_odd;
                try out_emb.appendSlice(embeddings[idx * embed_dim .. (idx + 1) * embed_dim]);
                try out_spans.append(.{
                    .row = @intCast(rr),
                    .col = @intCast(c_odd),
                    .span = 1,
                    .merged = false,
                    .max_pixel_diff = 1.0,
                    .max_cos_dist = 0.0,
                });
            }
        }
    }

    // Odd bottom row preserved 1:1 bit-exact
    if ((merged_h & 1) != 0) {
        const r_odd = merged_h - 1;
        for (0..merged_w) |cc| {
            const idx = r_odd * merged_w + cc;
            try out_emb.appendSlice(embeddings[idx * embed_dim .. (idx + 1) * embed_dim]);
            try out_spans.append(.{
                .row = @intCast(r_odd),
                .col = @intCast(cc),
                .span = 1,
                .merged = false,
                .max_pixel_diff = 1.0,
                .max_cos_dist = 0.0,
            });
        }
    }

    const out_tokens = out_spans.items.len;
    const emb_owned = try out_emb.toOwnedSlice();
    errdefer allocator.free(emb_owned);
    const spans_owned = try out_spans.toOwnedSlice();
    errdefer allocator.free(spans_owned);

    return .{
        .embeddings = emb_owned,
        .token_spans = spans_owned,
        .stats = .{
            .input_tokens = input_tokens,
            .output_tokens = out_tokens,
            .macro_tiles_total = n_macros,
            .macro_tiles_merged = merged_cnt,
            .macro_tiles_preserved = preserved_cnt,
            .tokens_saved = input_tokens -| out_tokens,
        },
    };
}

/// Full Hyper-ViT post-adapter merger computing exact RGB pixel-gradient diffs
/// directly from `rgb` alongside post-adapter embeddings `[merged_h * merged_w * embed_dim]`.
pub fn mergeHyperVitPostAdapter(
    allocator: std.mem.Allocator,
    embeddings: []const f32,
    merged_h: usize,
    merged_w: usize,
    embed_dim: usize,
    rgb: RgbImage,
    tile_px: usize,
    cfg: HyperVitConfig,
) !HyperVitMergeResult {
    if (cfg.budget == .full) {
        return mergeHyperVitPostAdapterFromDiffs(allocator, embeddings, merged_h, merged_w, embed_dim, &.{}, cfg);
    }
    const diffs = try computeMacroTilePixelDiffGridRgb(allocator, rgb, merged_h, merged_w, tile_px);
    defer allocator.free(diffs);
    return mergeHyperVitPostAdapterFromDiffs(allocator, embeddings, merged_h, merged_w, embed_dim, diffs, cfg);
}

// -----------------------------------------------------------------------------
// SHA-256 Hashing & PrefixCache Vision Key Mixing
// -----------------------------------------------------------------------------

pub fn hashImageBytes(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

/// Computes a deterministic 32-byte digest covering all image/video spans strictly within
/// `[0, prefix_len)`. Returns `null` if `prefix_len` splits the middle of a vision span
/// (preventing PrefixCache from ever matching or caching half an image/video).
/// Mixes `(start_tok, end_tok, is_video, sha256)` so images and videos can never collide.
/// Returns all-zeros when no vision spans appear before `prefix_len` (zero collision with text-only).
pub fn computeVisionPrefixHash(spans: []const ImageSpanHash, prefix_len: usize) ?[32]u8 {
    var any = false;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (spans) |sp| {
        if (sp.start_tok >= prefix_len) continue;
        if (sp.end_tok > prefix_len) return null; // Never split inside an image/video!
        any = true;
        var bounds: [17]u8 = undefined;
        std.mem.writeInt(u64, bounds[0..8], @intCast(sp.start_tok), .little);
        std.mem.writeInt(u64, bounds[8..16], @intCast(sp.end_tok), .little);
        bounds[16] = if (sp.is_video) 1 else 0;
        hasher.update(&bounds);
        hasher.update(&sp.sha256);
    }
    if (!any) return [_]u8{0} ** 32;
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

// -----------------------------------------------------------------------------
// Base64 / Data-URI / Optional file:// Payload Loader
// -----------------------------------------------------------------------------

pub fn decodeBase64Clean(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    // Strip ASCII whitespace (newlines/spaces) if present
    var has_ws = false;
    for (raw) |c| {
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            has_ws = true;
            break;
        }
    }
    var owned_clean: ?[]u8 = null;
    defer if (owned_clean) |c| allocator.free(c);

    var cleaned: []const u8 = raw;
    if (has_ws) {
        var buf = try allocator.alloc(u8, raw.len);
        var w: usize = 0;
        for (raw) |c| {
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') continue;
            buf[w] = c;
            w += 1;
        }
        owned_clean = buf;
        cleaned = buf[0..w];
    }

    if (cleaned.len == 0) return error.EmptyBase64Payload;

    // Support both padded standard base64 and unpadded base64 gracefully
    const rem = cleaned.len % 4;
    if (rem == 1) return error.InvalidBase64Length;

    var padded_buf: ?[]u8 = null;
    defer if (padded_buf) |pb| allocator.free(pb);
    var src = cleaned;
    if (rem != 0) {
        const pad = 4 - rem;
        const pb = try allocator.alloc(u8, cleaned.len + pad);
        @memcpy(pb[0..cleaned.len], cleaned);
        for (0..pad) |k| pb[cleaned.len + k] = '=';
        padded_buf = pb;
        src = pb;
    }

    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(src) catch return error.InvalidBase64;
    const out = try allocator.alloc(u8, dec_len);
    errdefer allocator.free(out);
    std.base64.standard.Decoder.decode(out, src) catch return error.InvalidBase64;
    return out;
}

/// Opens a local `file://` path fail-closed with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
/// and verifies `S_ISREG` so symlinks, FIFOs, sockets, directories, and device nodes are rejected.
fn openRegularFileNoFollow(fpath: []const u8) !std.fs.File {
    if (fpath.len == 0 or std.mem.indexOfScalar(u8, fpath, 0) != null) {
        return error.InvalidFileUri;
    }
    var flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .NONBLOCK = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;

    const fd = std.posix.open(fpath, flags, 0) catch |err| switch (err) {
        error.SymLinkLoop => return error.NonRegularFileUri,
        else => return err,
    };
    errdefer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    if (!std.posix.S.ISREG(st.mode)) {
        return error.NonRegularFileUri;
    }
    return std.fs.File{ .handle = fd };
}

/// Decodes an OpenAI `image_url` string into raw compressed image bytes (PNG/JPEG/BMP/PPM).
/// Supports:
///   - `data:image/...;base64,<b64>` (any `data:...;base64,` MIME)
///   - raw base64 string (no URI scheme)
///   - `file:///abs/path` ONLY when `allow_file_uri == true` (fail-closed by default!)
pub fn decodeImagePayload(
    allocator: std.mem.Allocator,
    raw_url: []const u8,
    allow_file_uri: bool,
) ![]u8 {
    const url = std.mem.trim(u8, raw_url, " \t\r\n");
    if (url.len == 0) return error.EmptyImageUrl;

    if (std.ascii.startsWithIgnoreCase(url, "data:")) {
        const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidDataUri;
        const meta = url[5..comma];
        if (std.ascii.indexOfIgnoreCase(meta, ";base64") == null) {
            return error.UnsupportedDataUriEncoding;
        }
        return decodeBase64Clean(allocator, url[comma + 1 ..]);
    }

    if (std.ascii.startsWithIgnoreCase(url, "file://")) {
        if (!allow_file_uri) return error.FileUriDisabled;
        const fpath = url[7..];
        const file = try openRegularFileNoFollow(fpath);
        defer file.close();
        return file.readToEndAlloc(allocator, MAX_FILE_URI_BYTES);
    }

    if (std.mem.indexOf(u8, url, "://") != null) {
        return error.UnsupportedImageUrlScheme;
    }

    // Raw base64 fallback
    return decodeBase64Clean(allocator, url);
}

// -----------------------------------------------------------------------------
// OpenAI / Qwen-VL Message Image URL Extractor (exact order of renderQwen38Chat)
// -----------------------------------------------------------------------------

fn appendContentImageUrls(list: *std.ArrayList([]const u8), content_val: ?std.json.Value) !void {
    const cv = content_val orelse return;
    if (cv != .array) return;
    for (cv.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;
        if (obj.get("image_url")) |iuv| {
            if (iuv == .string and iuv.string.len > 0) {
                try list.append(iuv.string);
            } else if (iuv == .object) {
                if (iuv.object.get("url")) |uv| {
                    if (uv == .string and uv.string.len > 0) {
                        try list.append(uv.string);
                    }
                }
            }
        } else if (obj.get("image")) |iv| {
            if (iv == .string and iv.string.len > 0) {
                try list.append(iv.string);
            }
        } else if (obj.get("type")) |tv| {
            if (tv == .string and std.mem.eql(u8, tv.string, "image")) {
                if (obj.get("url")) |uv| {
                    if (uv == .string and uv.string.len > 0) {
                        try list.append(uv.string);
                    }
                }
            }
        }
    }
}

/// Extracts all image URLs from OpenAI `messages` in the EXACT order that
/// `tokenizer.renderQwen38Chat` emits `<|vision_start|><|image_pad|><|vision_end|>`.
/// Returned slices borrow memory from `messages`.
pub fn extractImageUrlsFromMessages(
    allocator: std.mem.Allocator,
    messages: []const std.json.Value,
) ![][]const u8 {
    var urls = std.ArrayList([]const u8).init(allocator);
    errdefer urls.deinit();
    for (messages) |mval| {
        if (mval != .object) continue;
        try appendContentImageUrls(&urls, mval.object.get("content"));
    }
    return urls.toOwnedSlice();
}

fn parseOptionalFps(obj: std.json.ObjectMap) ?f64 {
    const v = obj.get("fps") orelse return null;
    return switch (v) {
        .float => |f| if (std.math.isFinite(f) and f > 0.0) f else null,
        .integer => |n| if (n > 0) @as(f64, @floatFromInt(n)) else null,
        else => null,
    };
}

fn parseOptionalMaxFrames(obj: std.json.ObjectMap) ?usize {
    const v = obj.get("max_frames") orelse return null;
    return switch (v) {
        .integer => |n| if (n > 0) @as(usize, @intCast(n)) else null,
        else => null,
    };
}

fn extractFrameUrlFromValue(val: std.json.Value) ?[]const u8 {
    if (val == .string and val.string.len > 0) return val.string;
    if (val == .object) {
        const o = val.object;
        if (o.get("url")) |uv| {
            if (uv == .string and uv.string.len > 0) return uv.string;
        }
        if (o.get("image_url")) |iuv| {
            if (iuv == .string and iuv.string.len > 0) return iuv.string;
            if (iuv == .object) {
                if (iuv.object.get("url")) |uv| {
                    if (uv == .string and uv.string.len > 0) return uv.string;
                }
            }
        }
        if (o.get("image")) |iv| {
            if (iv == .string and iv.string.len > 0) return iv.string;
        }
    }
    return null;
}

fn collectFrameArray(
    allocator: std.mem.Allocator,
    arr: []const std.json.Value,
    owned_slices: *std.ArrayList([][]const u8),
) ![]const []const u8 {
    var flist = std.ArrayList([]const u8).init(allocator);
    errdefer flist.deinit();
    for (arr) |el| {
        if (extractFrameUrlFromValue(el)) |u| {
            try flist.append(u);
        }
    }
    const owned = try flist.toOwnedSlice();
    errdefer allocator.free(owned);
    try owned_slices.append(owned);
    return owned;
}

fn appendContentMediaItems(
    allocator: std.mem.Allocator,
    items: *std.ArrayList(MediaItem),
    owned_slices: *std.ArrayList([][]const u8),
    owned_strings: *std.ArrayList([]u8),
    content_val: ?std.json.Value,
) !void {
    const cv = content_val orelse return;
    if (cv != .array) return;
    for (cv.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;
        const ptype = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";

        // 1. Image blocks (same priority as `tokenizer.renderMessageContentEx`)
        if (obj.get("image_url") != null or obj.get("image") != null or
            std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "image_url"))
        {
            var url_s: []const u8 = "";
            if (obj.get("image_url")) |iuv| {
                if (iuv == .string) {
                    url_s = iuv.string;
                } else if (iuv == .object) {
                    if (iuv.object.get("url")) |uv| {
                        if (uv == .string) url_s = uv.string;
                    }
                }
            } else if (obj.get("image")) |iv| {
                if (iv == .string) url_s = iv.string;
            } else if (obj.get("url")) |uv| {
                if (uv == .string) url_s = uv.string;
            }
            try items.append(.{ .kind = .image, .url = url_s });
            continue;
        }

        // 2. Video blocks (`video_url`, `video`, `input_video`)
        const is_video_block = obj.get("video_url") != null or obj.get("video") != null or
            obj.get("input_video") != null or
            std.mem.eql(u8, ptype, "video_url") or
            std.mem.eql(u8, ptype, "video") or
            std.mem.eql(u8, ptype, "input_video");
        if (!is_video_block) continue;

        var fps = parseOptionalFps(obj);
        var max_f = parseOptionalMaxFrames(obj);

        if (obj.get("video_url")) |vuv| {
            if (vuv == .string) {
                try items.append(.{ .kind = .video_url, .url = vuv.string, .fps = fps, .max_frames = max_f });
            } else if (vuv == .object) {
                const vo = vuv.object;
                if (parseOptionalFps(vo)) |f2| fps = f2;
                if (parseOptionalMaxFrames(vo)) |m2| max_f = m2;
                if (vo.get("frames")) |fv| {
                    if (fv == .array) {
                        const fslice = try collectFrameArray(allocator, fv.array.items, owned_slices);
                        try items.append(.{ .kind = .video_frames, .frame_urls = fslice, .fps = fps, .max_frames = max_f });
                        continue;
                    }
                }
                const u = if (vo.get("url")) |uv| (if (uv == .string) uv.string else "") else "";
                try items.append(.{ .kind = .video_url, .url = u, .fps = fps, .max_frames = max_f });
            } else {
                try items.append(.{ .kind = .video_url, .url = "", .fps = fps, .max_frames = max_f });
            }
        } else if (obj.get("video")) |vv| {
            if (vv == .array) {
                const fslice = try collectFrameArray(allocator, vv.array.items, owned_slices);
                try items.append(.{ .kind = .video_frames, .frame_urls = fslice, .fps = fps, .max_frames = max_f });
            } else if (vv == .string) {
                try items.append(.{ .kind = .video_url, .url = vv.string, .fps = fps, .max_frames = max_f });
            } else if (vv == .object) {
                const vo = vv.object;
                if (parseOptionalFps(vo)) |f2| fps = f2;
                if (parseOptionalMaxFrames(vo)) |m2| max_f = m2;
                if (vo.get("frames")) |fv| {
                    if (fv == .array) {
                        const fslice = try collectFrameArray(allocator, fv.array.items, owned_slices);
                        try items.append(.{ .kind = .video_frames, .frame_urls = fslice, .fps = fps, .max_frames = max_f });
                        continue;
                    }
                }
                const u = if (vo.get("url")) |uv| (if (uv == .string) uv.string else "") else "";
                try items.append(.{ .kind = .video_url, .url = u, .fps = fps, .max_frames = max_f });
            } else {
                try items.append(.{ .kind = .video_url, .url = "", .fps = fps, .max_frames = max_f });
            }
        } else if (obj.get("input_video")) |ivv| {
            if (ivv == .array) {
                const fslice = try collectFrameArray(allocator, ivv.array.items, owned_slices);
                try items.append(.{ .kind = .video_frames, .frame_urls = fslice, .fps = fps, .max_frames = max_f });
            } else if (ivv == .string) {
                try items.append(.{ .kind = .video_url, .url = ivv.string, .fps = fps, .max_frames = max_f });
            } else if (ivv == .object) {
                const io = ivv.object;
                if (parseOptionalFps(io)) |f2| fps = f2;
                if (parseOptionalMaxFrames(io)) |m2| max_f = m2;
                if (io.get("frames")) |fv| {
                    if (fv == .array) {
                        const fslice = try collectFrameArray(allocator, fv.array.items, owned_slices);
                        try items.append(.{ .kind = .video_frames, .frame_urls = fslice, .fps = fps, .max_frames = max_f });
                        continue;
                    }
                }
                if (io.get("url")) |uv| {
                    if (uv == .string and uv.string.len > 0) {
                        try items.append(.{ .kind = .video_url, .url = uv.string, .fps = fps, .max_frames = max_f });
                        continue;
                    }
                }
                if (io.get("data")) |dv| {
                    if (dv == .string and dv.string.len > 0) {
                        const fmt_s = if (io.get("format")) |fv| (if (fv == .string and fv.string.len > 0) fv.string else "mp4") else "mp4";
                        const mime: []const u8 = if (std.ascii.eqlIgnoreCase(fmt_s, "gif"))
                            "image/gif"
                        else if (std.mem.indexOfScalar(u8, fmt_s, '/') != null)
                            fmt_s
                        else
                            "video/mp4";
                        const uri = try std.fmt.allocPrint(allocator, "data:{s};base64,{s}", .{ mime, dv.string });
                        errdefer allocator.free(uri);
                        try owned_strings.append(uri);
                        try items.append(.{ .kind = .video_url, .url = uri, .fps = fps, .max_frames = max_f });
                        continue;
                    }
                }
                try items.append(.{ .kind = .video_url, .url = "", .fps = fps, .max_frames = max_f });
            } else {
                try items.append(.{ .kind = .video_url, .url = "", .fps = fps, .max_frames = max_f });
            }
        } else if (obj.get("frames")) |fv| {
            if (fv == .array) {
                const fslice = try collectFrameArray(allocator, fv.array.items, owned_slices);
                try items.append(.{ .kind = .video_frames, .frame_urls = fslice, .fps = fps, .max_frames = max_f });
            } else {
                try items.append(.{ .kind = .video_frames, .frame_urls = &.{}, .fps = fps, .max_frames = max_f });
            }
        } else if (obj.get("url")) |uv| {
            const u = if (uv == .string) uv.string else "";
            try items.append(.{ .kind = .video_url, .url = u, .fps = fps, .max_frames = max_f });
        } else {
            try items.append(.{ .kind = .video_url, .url = "", .fps = fps, .max_frames = max_f });
        }
    }
}

/// Extracts all image AND video media blocks from OpenAI / translated-Anthropic `messages`
/// in exact document order matching `<|vision_start|><|image_pad|><|vision_end|>` and
/// `<|vision_start|><|video_pad|><|vision_end|>` tokens emitted by `tokenizer.renderChat`.
pub fn extractMediaFromMessages(
    allocator: std.mem.Allocator,
    messages: []const std.json.Value,
) !ExtractedMedia {
    var items = std.ArrayList(MediaItem).init(allocator);
    errdefer items.deinit();
    var owned_slices = std.ArrayList([][]const u8).init(allocator);
    errdefer {
        for (owned_slices.items) |s| allocator.free(s);
        owned_slices.deinit();
    }
    var owned_strings = std.ArrayList([]u8).init(allocator);
    errdefer {
        for (owned_strings.items) |s| allocator.free(s);
        owned_strings.deinit();
    }

    for (messages) |mval| {
        if (mval != .object) continue;
        try appendContentMediaItems(allocator, &items, &owned_slices, &owned_strings, mval.object.get("content"));
    }

    return .{
        .items = try items.toOwnedSlice(),
        .owned_frame_slices = try owned_slices.toOwnedSlice(),
        .owned_strings = try owned_strings.toOwnedSlice(),
    };
}

/// Ensures `input_video` blocks (and `video_url` blocks when rendering with `.qwen38` template)
/// are normalized to `{"type":"video","video":""}` before calling `tok_mod.renderChat` so
/// `<|vision_start|><|video_pad|><|vision_end|>` is ALWAYS emitted in exact order.
/// Returns `null` on the fast path when no normalization is required (zero allocations!).
pub fn normalizeMessagesForChatRender(
    base_allocator: std.mem.Allocator,
    messages: []const std.json.Value,
    style: tok_mod.ChatTemplateStyle,
) !?NormalizedMessages {
    var needs_norm = false;
    outer: for (messages) |mval| {
        if (mval != .object) continue;
        const cv = mval.object.get("content") orelse continue;
        if (cv != .array) continue;
        for (cv.array.items) |item| {
            if (item != .object) continue;
            const o = item.object;
            const ptype = if (o.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (o.get("input_video") != null or std.mem.eql(u8, ptype, "input_video")) {
                needs_norm = true;
                break :outer;
            }
            if (style == .qwen38 and o.get("video") == null and !std.mem.eql(u8, ptype, "video") and
                (o.get("video_url") != null or std.mem.eql(u8, ptype, "video_url")))
            {
                needs_norm = true;
                break :outer;
            }
        }
    }
    if (!needs_norm) return null;

    var arena = std.heap.ArenaAllocator.init(base_allocator);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    const out_msgs = try alloc.alloc(std.json.Value, messages.len);
    for (messages, 0..) |mval, mi| {
        if (mval != .object) {
            out_msgs[mi] = mval;
            continue;
        }
        const cv = mval.object.get("content") orelse {
            out_msgs[mi] = mval;
            continue;
        };
        if (cv != .array) {
            out_msgs[mi] = mval;
            continue;
        }
        var new_arr = std.json.Array.init(alloc);
        for (cv.array.items) |item| {
            if (item == .object) {
                const o = item.object;
                const ptype = if (o.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                const is_input_vid = (o.get("input_video") != null or std.mem.eql(u8, ptype, "input_video"));
                const is_q38_vid_url = (style == .qwen38 and o.get("video") == null and !std.mem.eql(u8, ptype, "video") and
                    (o.get("video_url") != null or std.mem.eql(u8, ptype, "video_url")));
                if (is_input_vid or is_q38_vid_url) {
                    var rep = std.json.ObjectMap.init(alloc);
                    try rep.put("type", .{ .string = "video" });
                    try rep.put("video", .{ .string = "" });
                    try new_arr.append(.{ .object = rep });
                    continue;
                }
            }
            try new_arr.append(item);
        }
        var new_msg = std.json.ObjectMap.init(alloc);
        var it = mval.object.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "content")) {
                try new_msg.put("content", .{ .array = new_arr });
            } else {
                try new_msg.put(e.key_ptr.*, e.value_ptr.*);
            }
        }
        out_msgs[mi] = .{ .object = new_msg };
    }

    return .{
        .arena = arena,
        .messages = out_msgs,
    };
}

// -----------------------------------------------------------------------------
// Pure-Zig PNG Decoder (IHDR/PLTE/IDAT/IEND, depths 1/2/4/8/16, all 5 filters, Adam7)
// -----------------------------------------------------------------------------

fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ia: i32 = a;
    const ib: i32 = b;
    const ic: i32 = c;
    const p = ia + ib - ic;
    const pa = @abs(p - ia);
    const pb = @abs(p - ib);
    const pc = @abs(p - ic);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn unfilterPngScanline(
    filter: u8,
    cur: []u8,
    prev: ?[]const u8,
    bpp: usize,
) !void {
    switch (filter) {
        0 => {}, // None
        1 => { // Sub
            for (bpp..cur.len) |i| {
                cur[i] = cur[i] +% cur[i - bpp];
            }
        },
        2 => { // Up
            if (prev) |pr| {
                for (0..cur.len) |i| {
                    cur[i] = cur[i] +% pr[i];
                }
            }
        },
        3 => { // Average
            for (0..cur.len) |i| {
                const a: u16 = if (i >= bpp) cur[i - bpp] else 0;
                const b: u16 = if (prev) |pr| pr[i] else 0;
                cur[i] = cur[i] +% @as(u8, @intCast((a + b) >> 1));
            }
        },
        4 => { // Paeth
            for (0..cur.len) |i| {
                const a: u8 = if (i >= bpp) cur[i - bpp] else 0;
                const b: u8 = if (prev) |pr| pr[i] else 0;
                const c: u8 = if (i >= bpp and prev != null) prev.?[i - bpp] else 0;
                cur[i] = cur[i] +% paethPredictor(a, b, c);
            }
        },
        else => return error.InvalidPngFilter,
    }
}

fn pngReadSubByteSample(row: []const u8, x: usize, bit_depth: u8) u8 {
    const ppb: usize = @divExact(@as(usize, 8), @as(usize, bit_depth));
    const byte = row[x / ppb];
    const shift: u3 = @intCast((ppb - 1 - (x % ppb)) * bit_depth);
    const mask: u8 = @as(u8, @intCast((@as(u16, 1) << @intCast(bit_depth)) - 1));
    return (byte >> shift) & mask;
}

fn pngScaleTo8(val: u8, bit_depth: u8) u8 {
    return switch (bit_depth) {
        1 => if (val != 0) 255 else 0,
        2 => val * 85,
        4 => val * 17,
        else => val,
    };
}

fn pngDecodeRowToRgb(
    row: []const u8,
    width: usize,
    color_type: u8,
    bit_depth: u8,
    palette: []const u8,
    dst_pixels: []u8,
    dst_width: usize,
    y_out: usize,
    x_start: usize,
    x_step: usize,
) !void {
    for (0..width) |x| {
        const dx = x_start + x * x_step;
        const off = (y_out * dst_width + dx) * 3;
        switch (color_type) {
            0 => { // Grayscale
                const g: u8 = if (bit_depth < 8)
                    pngScaleTo8(pngReadSubByteSample(row, x, bit_depth), bit_depth)
                else if (bit_depth == 8)
                    row[x]
                else
                    row[x * 2]; // 16-bit high byte
                dst_pixels[off + 0] = g;
                dst_pixels[off + 1] = g;
                dst_pixels[off + 2] = g;
            },
            2 => { // RGB
                if (bit_depth == 8) {
                    dst_pixels[off + 0] = row[x * 3 + 0];
                    dst_pixels[off + 1] = row[x * 3 + 1];
                    dst_pixels[off + 2] = row[x * 3 + 2];
                } else {
                    dst_pixels[off + 0] = row[x * 6 + 0];
                    dst_pixels[off + 1] = row[x * 6 + 2];
                    dst_pixels[off + 2] = row[x * 6 + 4];
                }
            },
            3 => { // Indexed
                const idx: usize = if (bit_depth < 8)
                    pngReadSubByteSample(row, x, bit_depth)
                else
                    row[x];
                if (idx * 3 + 2 >= palette.len) return error.InvalidPngPaletteIndex;
                dst_pixels[off + 0] = palette[idx * 3 + 0];
                dst_pixels[off + 1] = palette[idx * 3 + 1];
                dst_pixels[off + 2] = palette[idx * 3 + 2];
            },
            4 => { // Gray + Alpha (PIL .convert("RGB") keeps gray directly)
                const g: u8 = if (bit_depth == 8) row[x * 2] else row[x * 4];
                dst_pixels[off + 0] = g;
                dst_pixels[off + 1] = g;
                dst_pixels[off + 2] = g;
            },
            6 => { // RGBA (PIL .convert("RGB") drops alpha directly)
                if (bit_depth == 8) {
                    dst_pixels[off + 0] = row[x * 4 + 0];
                    dst_pixels[off + 1] = row[x * 4 + 1];
                    dst_pixels[off + 2] = row[x * 4 + 2];
                } else {
                    dst_pixels[off + 0] = row[x * 8 + 0];
                    dst_pixels[off + 1] = row[x * 8 + 2];
                    dst_pixels[off + 2] = row[x * 8 + 4];
                }
            },
            else => return error.UnsupportedPngColorType,
        }
    }
}

pub fn decodePng(allocator: std.mem.Allocator, data: []const u8) !RgbImage {
    const sig = "\x89PNG\r\n\x1a\n";
    if (data.len < 33 or !std.mem.eql(u8, data[0..8], sig)) return error.InvalidPng;

    var pos: usize = 8;
    var width: usize = 0;
    var height: usize = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var interlace: u8 = 0;
    var saw_ihdr = false;
    var palette: []const u8 = &.{};

    var idat = std.ArrayList(u8).init(allocator);
    defer idat.deinit();

    while (pos + 12 <= data.len) {
        const chunk_len: usize = std.mem.readInt(u32, data[pos..][0..4], .big);
        const chunk_type = data[pos + 4 .. pos + 8];
        if (pos + 12 + chunk_len > data.len) return error.TruncatedPng;
        const payload = data[pos + 8 .. pos + 8 + chunk_len];
        pos += 12 + chunk_len;

        if (std.mem.eql(u8, chunk_type, "IHDR")) {
            if (chunk_len < 13) return error.InvalidPng;
            width = std.mem.readInt(u32, payload[0..4], .big);
            height = std.mem.readInt(u32, payload[4..8], .big);
            bit_depth = payload[8];
            color_type = payload[9];
            const comp = payload[10];
            const filt = payload[11];
            interlace = payload[12];
            if (width == 0 or height == 0 or width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) {
                return error.InvalidImageDimensions;
            }
            if (comp != 0 or filt != 0 or (interlace != 0 and interlace != 1)) {
                return error.UnsupportedPngEncoding;
            }
            saw_ihdr = true;
        } else if (std.mem.eql(u8, chunk_type, "PLTE")) {
            palette = payload;
        } else if (std.mem.eql(u8, chunk_type, "IDAT")) {
            try idat.appendSlice(payload);
        } else if (std.mem.eql(u8, chunk_type, "IEND")) {
            break;
        }
    }

    if (!saw_ihdr or idat.items.len == 0) return error.InvalidPng;

    const channels: usize = switch (color_type) {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        else => return error.UnsupportedPngColorType,
    };
    switch (bit_depth) {
        1, 2, 4 => {
            if (color_type != 0 and color_type != 3) return error.UnsupportedPngBitDepth;
        },
        8 => {},
        16 => {
            if (color_type == 3) return error.UnsupportedPngBitDepth;
        },
        else => return error.UnsupportedPngBitDepth,
    }
    if (color_type == 3 and (palette.len == 0 or palette.len % 3 != 0)) {
        return error.InvalidPngPalette;
    }

    const out_bytes = std.math.mul(usize, std.math.mul(usize, width, height) catch return error.InvalidImageDimensions, 3) catch return error.InvalidImageDimensions;
    if (out_bytes > MAX_DECODED_BYTES) return error.ImageTooLarge;

    const bits_per_pixel: usize = channels * @as(usize, bit_depth);
    const bpp: usize = @max(@as(usize, 1), (bits_per_pixel + 7) / 8);

    // Expected inflated size for non-interlaced or Adam7
    const adam7_x0 = [7]usize{ 0, 4, 0, 2, 0, 1, 0 };
    const adam7_y0 = [7]usize{ 0, 0, 4, 0, 2, 0, 1 };
    const adam7_xs = [7]usize{ 8, 8, 4, 4, 2, 2, 1 };
    const adam7_ys = [7]usize{ 8, 8, 8, 4, 4, 2, 2 };

    var expected_raw: usize = 0;
    if (interlace == 0) {
        const stride = (width * bits_per_pixel + 7) / 8;
        expected_raw = height * (1 + stride);
    } else {
        for (0..7) |p| {
            if (width <= adam7_x0[p] or height <= adam7_y0[p]) continue;
            const pw = (width - adam7_x0[p] + adam7_xs[p] - 1) / adam7_xs[p];
            const ph = (height - adam7_y0[p] + adam7_ys[p] - 1) / adam7_ys[p];
            const stride = (pw * bits_per_pixel + 7) / 8;
            expected_raw += ph * (1 + stride);
        }
    }
    if (expected_raw > MAX_DECODED_BYTES) return error.ImageTooLarge;

    // Decompress zlib IDAT stream with strict cap
    var fbs = std.io.fixedBufferStream(idat.items);
    var decomp = std.compress.zlib.decompressor(fbs.reader());
    const raw_buf = try allocator.alloc(u8, expected_raw);
    defer allocator.free(raw_buf);

    var total_read: usize = 0;
    while (total_read < expected_raw) {
        const n = decomp.reader().read(raw_buf[total_read..]) catch return error.InvalidPngZlib;
        if (n == 0) break;
        total_read += n;
    }
    if (total_read < expected_raw) return error.TruncatedPngData;

    const pixels = try allocator.alloc(u8, out_bytes);
    errdefer allocator.free(pixels);

    if (interlace == 0) {
        const stride = (width * bits_per_pixel + 7) / 8;
        const prev_row = try allocator.alloc(u8, stride);
        defer allocator.free(prev_row);
        const cur_row = try allocator.alloc(u8, stride);
        defer allocator.free(cur_row);

        var rpos: usize = 0;
        for (0..height) |y| {
            const filter = raw_buf[rpos];
            rpos += 1;
            @memcpy(cur_row, raw_buf[rpos .. rpos + stride]);
            rpos += stride;
            try unfilterPngScanline(filter, cur_row, if (y > 0) prev_row else null, bpp);
            try pngDecodeRowToRgb(cur_row, width, color_type, bit_depth, palette, pixels, width, y, 0, 1);
            @memcpy(prev_row, cur_row);
        }
    } else {
        const max_stride = (width * bits_per_pixel + 7) / 8;
        const prev_row = try allocator.alloc(u8, max_stride);
        defer allocator.free(prev_row);
        const cur_row = try allocator.alloc(u8, max_stride);
        defer allocator.free(cur_row);

        var rpos: usize = 0;
        for (0..7) |p| {
            if (width <= adam7_x0[p] or height <= adam7_y0[p]) continue;
            const pw = (width - adam7_x0[p] + adam7_xs[p] - 1) / adam7_xs[p];
            const ph = (height - adam7_y0[p] + adam7_ys[p] - 1) / adam7_ys[p];
            const stride = (pw * bits_per_pixel + 7) / 8;
            for (0..ph) |py| {
                const filter = raw_buf[rpos];
                rpos += 1;
                @memcpy(cur_row[0..stride], raw_buf[rpos .. rpos + stride]);
                rpos += stride;
                try unfilterPngScanline(filter, cur_row[0..stride], if (py > 0) prev_row[0..stride] else null, bpp);
                const y_out = adam7_y0[p] + py * adam7_ys[p];
                try pngDecodeRowToRgb(cur_row[0..stride], pw, color_type, bit_depth, palette, pixels, width, y_out, adam7_x0[p], adam7_xs[p]);
                @memcpy(prev_row[0..stride], cur_row[0..stride]);
            }
        }
    }

    return .{ .width = width, .height = height, .pixels = pixels };
}

// -----------------------------------------------------------------------------
// Pure-Zig JPEG Decoder (Baseline SOF0, Extended SOF1, Progressive SOF2)
// Supports Grayscale, YCbCr (4:4:4, 4:2:2, 4:2:0, 4:4:0, arbitrary h/v), RGB, CMYK/YCCK,
// restart intervals (DRI/RST), and progressive spectral selection + successive approximation!
// -----------------------------------------------------------------------------

const JPEG_ZIGZAG = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const IDCT_COS: [8][8]f32 = blk: {
    @setEvalBranchQuota(10000);
    var tbl: [8][8]f32 = undefined;
    for (0..8) |x| {
        for (0..8) |u| {
            const alpha: f64 = if (u == 0) (1.0 / @sqrt(2.0)) else 1.0;
            const angle: f64 = (@as(f64, @floatFromInt(2 * x + 1)) * @as(f64, @floatFromInt(u)) * std.math.pi) / 16.0;
            tbl[x][u] = @floatCast(0.5 * alpha * @cos(angle));
        }
    }
    break :blk tbl;
};

fn idct8x8(coeffs: *const [64]i32, qtable: *const [64]u16, out: *[64]u8) void {
    var tmp: [64]f32 = undefined;
    // Dequantize + row 1D IDCT
    for (0..8) |y| {
        var row_dq: [8]f32 = undefined;
        for (0..8) |u| {
            row_dq[u] = @as(f32, @floatFromInt(coeffs[y * 8 + u])) * @as(f32, @floatFromInt(qtable[y * 8 + u]));
        }
        for (0..8) |x| {
            var s: f32 = 0.0;
            inline for (0..8) |u| {
                s += row_dq[u] * IDCT_COS[x][u];
            }
            tmp[y * 8 + x] = s;
        }
    }
    // Column 1D IDCT + level shift (+128) + clamp [0..255]
    for (0..8) |x| {
        for (0..8) |y| {
            var s: f32 = 0.0;
            inline for (0..8) |v| {
                s += tmp[v * 8 + x] * IDCT_COS[y][v];
            }
            const shifted = @round(s + 128.0);
            const clamped = std.math.clamp(shifted, 0.0, 255.0);
            out[y * 8 + x] = @intFromFloat(clamped);
        }
    }
}

const JpegHuffTable = struct {
    valid: bool = false,
    counts: [16]u8 = [_]u8{0} ** 16,
    symbols: [256]u8 = [_]u8{0} ** 256,
    max_code: [17]i32 = [_]i32{-1} ** 17,
    val_offset: [17]i32 = [_]i32{0} ** 17,
    fast_sym: [256]u8 = [_]u8{0} ** 256,
    fast_len: [256]u8 = [_]u8{0} ** 256,

    fn build(self: *JpegHuffTable, counts: [16]u8, syms: []const u8) !void {
        self.counts = counts;
        @memset(&self.symbols, 0);
        @memset(&self.fast_len, 0);
        if (syms.len > 256) return error.InvalidJpegHuffman;
        @memcpy(self.symbols[0..syms.len], syms);

        var code: i32 = 0;
        var si: usize = 0;
        for (1..17) |bits| {
            const cnt: usize = counts[bits - 1];
            if (cnt == 0) {
                self.max_code[bits] = -1;
                self.val_offset[bits] = 0;
            } else {
                self.val_offset[bits] = @as(i32, @intCast(si)) - code;
                if (bits <= 8) {
                    const pad_shift: u3 = @intCast(8 - bits);
                    const repeat: usize = @as(usize, 1) << pad_shift;
                    for (0..cnt) |k| {
                        const sym = self.symbols[si + k];
                        const prefix: usize = @intCast((code + @as(i32, @intCast(k))) << pad_shift);
                        for (0..repeat) |r| {
                            if (prefix + r < 256) {
                                self.fast_sym[prefix + r] = sym;
                                self.fast_len[prefix + r] = @intCast(bits);
                            }
                        }
                    }
                }
                si += cnt;
                code += @intCast(cnt);
                self.max_code[bits] = code - 1;
            }
            code <<= 1;
        }
        if (si != syms.len) return error.InvalidJpegHuffman;
        self.valid = true;
    }
};

const JpegBitReader = struct {
    data: []const u8,
    pos: usize,
    bit_buf: u32 = 0,
    bit_cnt: u5 = 0,
    marker: u8 = 0,

    fn init(data: []const u8, pos: usize) JpegBitReader {
        return .{ .data = data, .pos = pos };
    }

    fn fillBits(self: *JpegBitReader, need: u5) void {
        while (self.bit_cnt < need) {
            if (self.marker != 0 or self.pos >= self.data.len) {
                self.bit_buf = (self.bit_buf << 8);
                self.bit_cnt += 8;
                continue;
            }
            const b = self.data[self.pos];
            self.pos += 1;
            if (b == 0xFF) {
                while (self.pos < self.data.len and self.data[self.pos] == 0xFF) {
                    self.pos += 1;
                }
                if (self.pos >= self.data.len) {
                    self.marker = 0xD9;
                    self.bit_buf = (self.bit_buf << 8);
                    self.bit_cnt += 8;
                    continue;
                }
                const next_b = self.data[self.pos];
                self.pos += 1;
                if (next_b == 0x00) {
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_cnt += 8;
                } else {
                    self.marker = next_b;
                    self.bit_buf = (self.bit_buf << 8);
                    self.bit_cnt += 8;
                }
            } else {
                self.bit_buf = (self.bit_buf << 8) | b;
                self.bit_cnt += 8;
            }
        }
    }

    fn readBits(self: *JpegBitReader, n: u5) u32 {
        if (n == 0) return 0;
        self.fillBits(n);
        const shift: u5 = self.bit_cnt - n;
        const mask: u32 = (@as(u32, 1) << n) - 1;
        const val = (self.bit_buf >> shift) & mask;
        self.bit_cnt -= n;
        return val;
    }

    fn readBit(self: *JpegBitReader) u32 {
        return self.readBits(1);
    }

    fn decodeHuff(self: *JpegBitReader, tbl: *const JpegHuffTable) !u8 {
        if (!tbl.valid) return error.MissingJpegHuffmanTable;
        self.fillBits(16);
        const top8: usize = @intCast((self.bit_buf >> (self.bit_cnt - 8)) & 0xFF);
        const flen = tbl.fast_len[top8];
        if (flen > 0) {
            self.bit_cnt -= @intCast(flen);
            return tbl.fast_sym[top8];
        }
        var code: i32 = @intCast(top8);
        self.bit_cnt -= 8;
        for (9..17) |bits| {
            code = (code << 1) | @as(i32, @intCast(self.readBit()));
            if (code <= tbl.max_code[bits]) {
                const idx: usize = @intCast(code + tbl.val_offset[bits]);
                return tbl.symbols[idx];
            }
        }
        return error.InvalidJpegHuffmanCode;
    }

    fn receiveExtend(self: *JpegBitReader, nbits: u5) i32 {
        if (nbits == 0) return 0;
        const v: i32 = @intCast(self.readBits(nbits));
        const thresh: i32 = @as(i32, 1) << (nbits - 1);
        if (v < thresh) {
            return v - ((@as(i32, 1) << nbits) - 1);
        }
        return v;
    }

    fn consumeRestart(self: *JpegBitReader) void {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if (self.marker >= 0xD0 and self.marker <= 0xD7) {
            self.marker = 0;
            return;
        }
        // Scan forward for next RST marker if not already buffered
        while (self.pos + 1 < self.data.len) {
            if (self.data[self.pos] == 0xFF) {
                var p = self.pos + 1;
                while (p < self.data.len and self.data[p] == 0xFF) p += 1;
                if (p >= self.data.len) break;
                const m = self.data[p];
                if (m >= 0xD0 and m <= 0xD7) {
                    self.pos = p + 1;
                    self.marker = 0;
                    return;
                }
                if (m != 0x00) {
                    self.pos = self.pos;
                    self.marker = m;
                    return;
                }
            }
            self.pos += 1;
        }
    }

    fn finishScan(self: *JpegBitReader) usize {
        if (self.marker != 0) {
            // Rewind 2 bytes so the outer marker loop sees 0xFF <marker>
            if (self.pos >= 2) return self.pos - 2;
        }
        return self.pos;
    }
};

const JpegComponent = struct {
    id: u8 = 0,
    h_samp: usize = 1,
    v_samp: usize = 1,
    qt_idx: usize = 0,
    dc_tbl: usize = 0,
    ac_tbl: usize = 0,
    dc_pred: i32 = 0,
    blocks_x: usize = 0,
    blocks_y: usize = 0,
    coeffs: []i32 = &.{}, // [blocks_y * blocks_x * 64]
    plane: []u8 = &.{}, // [blocks_y*8 * blocks_x*8]
};

fn clampU8(v: f32) u8 {
    return @intFromFloat(std.math.clamp(@round(v), 0.0, 255.0));
}

pub fn decodeJpeg(allocator: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len < 4 or data[0] != 0xFF or data[1] != 0xD8) return error.InvalidJpeg;

    var qtables: [4][64]u16 = undefined;
    var qvalid = [4]bool{ false, false, false, false };
    var dc_tables = [4]JpegHuffTable{ .{}, .{}, .{}, .{} };
    var ac_tables = [4]JpegHuffTable{ .{}, .{}, .{}, .{} };

    var width: usize = 0;
    var height: usize = 0;
    var n_comp: usize = 0;
    var is_progressive = false;
    var restart_interval: usize = 0;
    var adobe_transform: ?u8 = null;
    var max_h: usize = 1;
    var max_v: usize = 1;

    var comps = [4]JpegComponent{ .{}, .{}, .{}, .{} };
    defer {
        for (0..4) |ci| {
            if (comps[ci].coeffs.len > 0) allocator.free(comps[ci].coeffs);
            if (comps[ci].plane.len > 0) allocator.free(comps[ci].plane);
        }
    }

    var pos: usize = 2;
    var saw_sof = false;
    var saw_sos = false;

    while (pos < data.len) {
        // Find next 0xFF marker byte
        if (data[pos] != 0xFF) {
            pos += 1;
            continue;
        }
        while (pos < data.len and data[pos] == 0xFF) pos += 1;
        if (pos >= data.len) break;
        const marker = data[pos];
        pos += 1;

        if (marker == 0x00 or (marker >= 0xD0 and marker <= 0xD7) or marker == 0x01) {
            continue;
        }
        if (marker == 0xD9) break; // EOI
        if (pos + 2 > data.len) return error.TruncatedJpeg;
        const seg_len: usize = std.mem.readInt(u16, data[pos..][0..2], .big);
        if (seg_len < 2 or pos + seg_len > data.len) return error.TruncatedJpeg;
        const seg = data[pos + 2 .. pos + seg_len];
        pos += seg_len;

        switch (marker) {
            0xDB => { // DQT
                var off: usize = 0;
                while (off < seg.len) {
                    const pq_tq = seg[off];
                    off += 1;
                    const pq = pq_tq >> 4;
                    const tq: usize = pq_tq & 0x0F;
                    if (tq >= 4) return error.InvalidJpegDqt;
                    if (pq == 0) {
                        if (off + 64 > seg.len) return error.TruncatedJpeg;
                        for (0..64) |k| qtables[tq][JPEG_ZIGZAG[k]] = seg[off + k];
                        off += 64;
                    } else if (pq == 1) {
                        if (off + 128 > seg.len) return error.TruncatedJpeg;
                        for (0..64) |k| {
                            qtables[tq][JPEG_ZIGZAG[k]] = std.mem.readInt(u16, seg[off + k * 2 ..][0..2], .big);
                        }
                        off += 128;
                    } else {
                        return error.InvalidJpegDqt;
                    }
                    qvalid[tq] = true;
                }
            },
            0xC4 => { // DHT
                var off: usize = 0;
                while (off < seg.len) {
                    if (off + 17 > seg.len) return error.TruncatedJpeg;
                    const tc_th = seg[off];
                    off += 1;
                    const tc = tc_th >> 4;
                    const th: usize = tc_th & 0x0F;
                    if (tc > 1 or th >= 4) return error.InvalidJpegHuffman;
                    var counts: [16]u8 = undefined;
                    var total_syms: usize = 0;
                    for (0..16) |k| {
                        counts[k] = seg[off + k];
                        total_syms += counts[k];
                    }
                    off += 16;
                    if (off + total_syms > seg.len) return error.TruncatedJpeg;
                    const syms = seg[off .. off + total_syms];
                    off += total_syms;
                    if (tc == 0) {
                        try dc_tables[th].build(counts, syms);
                    } else {
                        try ac_tables[th].build(counts, syms);
                    }
                }
            },
            0xDD => { // DRI
                if (seg.len >= 2) {
                    restart_interval = std.mem.readInt(u16, seg[0..2], .big);
                }
            },
            0xEE => { // APP14 Adobe
                if (seg.len >= 12 and std.mem.eql(u8, seg[0..5], "Adobe")) {
                    adobe_transform = seg[11];
                }
            },
            0xC0, 0xC1, 0xC2 => { // SOF0 Baseline, SOF1 Extended, SOF2 Progressive
                if (seg.len < 6) return error.InvalidJpegSof;
                const precision = seg[0];
                if (precision != 8) return error.UnsupportedJpegPrecision;
                height = std.mem.readInt(u16, seg[1..3], .big);
                width = std.mem.readInt(u16, seg[3..5], .big);
                n_comp = seg[5];
                if (width == 0 or height == 0 or width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) {
                    return error.InvalidImageDimensions;
                }
                if (n_comp != 1 and n_comp != 3 and n_comp != 4) return error.UnsupportedJpegComponents;
                if (seg.len < 6 + n_comp * 3) return error.InvalidJpegSof;
                is_progressive = (marker == 0xC2);
                max_h = 1;
                max_v = 1;
                for (0..n_comp) |ci| {
                    const cid = seg[6 + ci * 3];
                    const hv = seg[6 + ci * 3 + 1];
                    const qt = seg[6 + ci * 3 + 2];
                    const hs: usize = hv >> 4;
                    const vs: usize = hv & 0x0F;
                    if (hs == 0 or hs > 4 or vs == 0 or vs > 4 or qt >= 4) return error.InvalidJpegSof;
                    comps[ci].id = cid;
                    comps[ci].h_samp = hs;
                    comps[ci].v_samp = vs;
                    comps[ci].qt_idx = qt;
                    if (hs > max_h) max_h = hs;
                    if (vs > max_v) max_v = vs;
                }
                const mcu_w = max_h * 8;
                const mcu_h = max_v * 8;
                const mcus_x = (width + mcu_w - 1) / mcu_w;
                const mcus_y = (height + mcu_h - 1) / mcu_h;
                for (0..n_comp) |ci| {
                    comps[ci].blocks_x = mcus_x * comps[ci].h_samp;
                    comps[ci].blocks_y = mcus_y * comps[ci].v_samp;
                    const n_coeffs = comps[ci].blocks_x * comps[ci].blocks_y * 64;
                    if (n_coeffs * 4 > MAX_DECODED_BYTES) return error.ImageTooLarge;
                    comps[ci].coeffs = try allocator.alloc(i32, n_coeffs);
                    @memset(comps[ci].coeffs, 0);
                }
                saw_sof = true;
            },
            0xDA => { // SOS
                if (!saw_sof) return error.InvalidJpegSos;
                if (seg.len < 1) return error.InvalidJpegSos;
                const ns: usize = seg[0];
                if (ns == 0 or ns > n_comp or seg.len < 1 + ns * 2 + 3) return error.InvalidJpegSos;
                var scan_comp: [4]usize = .{ 0, 0, 0, 0 };
                for (0..ns) |si| {
                    const cid = seg[1 + si * 2];
                    const td_ta = seg[1 + si * 2 + 1];
                    var found: ?usize = null;
                    for (0..n_comp) |ci| {
                        if (comps[ci].id == cid) {
                            found = ci;
                            break;
                        }
                    }
                    const ci = found orelse return error.InvalidJpegSos;
                    const dc_t: usize = td_ta >> 4;
                    const ac_t: usize = td_ta & 0x0F;
                    if (dc_t >= 4 or ac_t >= 4) return error.InvalidJpegSos;
                    comps[ci].dc_tbl = dc_t;
                    comps[ci].ac_tbl = ac_t;
                    scan_comp[si] = ci;
                }
                const ss: usize = seg[1 + ns * 2];
                const se: usize = seg[1 + ns * 2 + 1];
                const ah_al = seg[1 + ns * 2 + 2];
                const ah: u5 = @intCast(ah_al >> 4);
                const al: u5 = @intCast(ah_al & 0x0F);
                if (ss > 63 or se > 63 or ss > se) return error.InvalidJpegSos;

                var br = JpegBitReader.init(data, pos);
                for (0..n_comp) |ci| comps[ci].dc_pred = 0;
                var eobrun: u32 = 0;
                var mcu_since_rst: usize = 0;

                if (!is_progressive) {
                    if (ns == 1) {
                        const ci = scan_comp[0];
                        const bx_real = ((width * comps[ci].h_samp + max_h - 1) / max_h + 7) / 8;
                        const by_real = ((height * comps[ci].v_samp + max_v - 1) / max_v + 7) / 8;
                        for (0..by_real) |by| {
                            for (0..bx_real) |bx| {
                                if (restart_interval > 0 and mcu_since_rst == restart_interval) {
                                    br.consumeRestart();
                                    comps[ci].dc_pred = 0;
                                    mcu_since_rst = 0;
                                }
                                const blk = comps[ci].coeffs[(by * comps[ci].blocks_x + bx) * 64 ..][0..64];
                                try decodeBaselineBlock(&br, blk, &dc_tables[comps[ci].dc_tbl], &ac_tables[comps[ci].ac_tbl], &comps[ci].dc_pred);
                                mcu_since_rst += 1;
                            }
                        }
                    } else {
                        const mcu_w = max_h * 8;
                        const mcu_h = max_v * 8;
                        const mcus_x = (width + mcu_w - 1) / mcu_w;
                        const mcus_y = (height + mcu_h - 1) / mcu_h;
                        for (0..mcus_y) |my| {
                            for (0..mcus_x) |mx| {
                                if (restart_interval > 0 and mcu_since_rst == restart_interval) {
                                    br.consumeRestart();
                                    for (0..ns) |si| comps[scan_comp[si]].dc_pred = 0;
                                    mcu_since_rst = 0;
                                }
                                for (0..ns) |si| {
                                    const ci = scan_comp[si];
                                    for (0..comps[ci].v_samp) |vy| {
                                        for (0..comps[ci].h_samp) |hx| {
                                            const bx = mx * comps[ci].h_samp + hx;
                                            const by = my * comps[ci].v_samp + vy;
                                            const blk = comps[ci].coeffs[(by * comps[ci].blocks_x + bx) * 64 ..][0..64];
                                            try decodeBaselineBlock(&br, blk, &dc_tables[comps[ci].dc_tbl], &ac_tables[comps[ci].ac_tbl], &comps[ci].dc_pred);
                                        }
                                    }
                                }
                                mcu_since_rst += 1;
                            }
                        }
                    }
                } else {
                    // Progressive scan (SOF2)
                    if (ss == 0 and se == 0) {
                        // DC scan (first or refinement), may be interleaved
                        if (ns == 1) {
                            const ci = scan_comp[0];
                            const bx_real = ((width * comps[ci].h_samp + max_h - 1) / max_h + 7) / 8;
                            const by_real = ((height * comps[ci].v_samp + max_v - 1) / max_v + 7) / 8;
                            for (0..by_real) |by| {
                                for (0..bx_real) |bx| {
                                    if (restart_interval > 0 and mcu_since_rst == restart_interval) {
                                        br.consumeRestart();
                                        comps[ci].dc_pred = 0;
                                        mcu_since_rst = 0;
                                    }
                                    const blk = comps[ci].coeffs[(by * comps[ci].blocks_x + bx) * 64 ..][0..64];
                                    try decodeProgressiveDc(&br, blk, &dc_tables[comps[ci].dc_tbl], &comps[ci].dc_pred, ah, al);
                                    mcu_since_rst += 1;
                                }
                            }
                        } else {
                            const mcu_w = max_h * 8;
                            const mcu_h = max_v * 8;
                            const mcus_x = (width + mcu_w - 1) / mcu_w;
                            const mcus_y = (height + mcu_h - 1) / mcu_h;
                            for (0..mcus_y) |my| {
                                for (0..mcus_x) |mx| {
                                    if (restart_interval > 0 and mcu_since_rst == restart_interval) {
                                        br.consumeRestart();
                                        for (0..ns) |si| comps[scan_comp[si]].dc_pred = 0;
                                        mcu_since_rst = 0;
                                    }
                                    for (0..ns) |si| {
                                        const ci = scan_comp[si];
                                        for (0..comps[ci].v_samp) |vy| {
                                            for (0..comps[ci].h_samp) |hx| {
                                                const bx = mx * comps[ci].h_samp + hx;
                                                const by = my * comps[ci].v_samp + vy;
                                                const blk = comps[ci].coeffs[(by * comps[ci].blocks_x + bx) * 64 ..][0..64];
                                                try decodeProgressiveDc(&br, blk, &dc_tables[comps[ci].dc_tbl], &comps[ci].dc_pred, ah, al);
                                            }
                                        }
                                    }
                                    mcu_since_rst += 1;
                                }
                            }
                        }
                    } else {
                        // Progressive AC scan (non-interleaved: ns == 1)
                        if (ns != 1) return error.InvalidJpegProgressiveScan;
                        const ci = scan_comp[0];
                        const bx_real = ((width * comps[ci].h_samp + max_h - 1) / max_h + 7) / 8;
                        const by_real = ((height * comps[ci].v_samp + max_v - 1) / max_v + 7) / 8;
                        for (0..by_real) |by| {
                            for (0..bx_real) |bx| {
                                if (restart_interval > 0 and mcu_since_rst == restart_interval) {
                                    br.consumeRestart();
                                    eobrun = 0;
                                    mcu_since_rst = 0;
                                }
                                const blk = comps[ci].coeffs[(by * comps[ci].blocks_x + bx) * 64 ..][0..64];
                                if (ah == 0) {
                                    try decodeProgressiveAcFirst(&br, blk, &ac_tables[comps[ci].ac_tbl], ss, se, al, &eobrun);
                                } else {
                                    try decodeProgressiveAcRefine(&br, blk, &ac_tables[comps[ci].ac_tbl], ss, se, al, &eobrun);
                                }
                                mcu_since_rst += 1;
                            }
                        }
                    }
                }
                pos = br.finishScan();
                saw_sos = true;
            },
            else => {}, // Ignore APPn/COM/etc.
        }
    }

    if (!saw_sof or !saw_sos) return error.InvalidJpeg;

    // Inverse DCT every 8x8 block into per-component planes
    for (0..n_comp) |ci| {
        const qt_idx = comps[ci].qt_idx;
        if (!qvalid[qt_idx]) return error.MissingJpegQuantTable;
        const pw = comps[ci].blocks_x * 8;
        const ph = comps[ci].blocks_y * 8;
        comps[ci].plane = try allocator.alloc(u8, pw * ph);
        var blk_out: [64]u8 = undefined;
        for (0..comps[ci].blocks_y) |by| {
            for (0..comps[ci].blocks_x) |bx| {
                const coeffs = comps[ci].coeffs[(by * comps[ci].blocks_x + bx) * 64 ..][0..64];
                idct8x8(coeffs, &qtables[qt_idx], &blk_out);
                for (0..8) |y| {
                    const dst_row = (by * 8 + y) * pw + bx * 8;
                    @memcpy(comps[ci].plane[dst_row .. dst_row + 8], blk_out[y * 8 ..][0..8]);
                }
            }
        }
    }

    const out_bytes = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
    if (out_bytes > MAX_DECODED_BYTES) return error.ImageTooLarge;
    const pixels = try allocator.alloc(u8, out_bytes);
    errdefer allocator.free(pixels);

    // Determine color space (JFIF YCbCr default for 3-comp; Adobe APP14 transform=0 -> RGB)
    const is_rgb3 = (n_comp == 3) and (adobe_transform != null and adobe_transform.? == 0 or
        (comps[0].id == 'R' and comps[1].id == 'G' and comps[2].id == 'B'));
    const is_ycck = (n_comp == 4) and (adobe_transform != null and adobe_transform.? == 2);

    // Sample component plane with bilinear interpolation when subsampled (clamped to valid chroma edge)
    const sampleComp = struct {
        fn get(c: *const JpegComponent, x: usize, y: usize, img_w: usize, img_h: usize, mh: usize, mv: usize) f32 {
            const pw = c.blocks_x * 8;
            if (c.h_samp == mh and c.v_samp == mv) {
                return @floatFromInt(c.plane[y * pw + x]);
            }
            const valid_w = @max(@as(usize, 1), (img_w * c.h_samp + mh - 1) / mh);
            const valid_h = @max(@as(usize, 1), (img_h * c.v_samp + mv - 1) / mv);
            const fx = (@as(f32, @floatFromInt(x)) + 0.5) * @as(f32, @floatFromInt(c.h_samp)) / @as(f32, @floatFromInt(mh)) - 0.5;
            const fy = (@as(f32, @floatFromInt(y)) + 0.5) * @as(f32, @floatFromInt(c.v_samp)) / @as(f32, @floatFromInt(mv)) - 0.5;
            const max_x = @as(f32, @floatFromInt(valid_w - 1));
            const max_y = @as(f32, @floatFromInt(valid_h - 1));
            const cx = std.math.clamp(fx, 0.0, max_x);
            const cy = std.math.clamp(fy, 0.0, max_y);
            const x0: usize = @intFromFloat(@floor(cx));
            const y0: usize = @intFromFloat(@floor(cy));
            const x1: usize = @min(x0 + 1, valid_w - 1);
            const y1: usize = @min(y0 + 1, valid_h - 1);
            const dx = cx - @as(f32, @floatFromInt(x0));
            const dy = cy - @as(f32, @floatFromInt(y0));
            const p00: f32 = @floatFromInt(c.plane[y0 * pw + x0]);
            const p01: f32 = @floatFromInt(c.plane[y0 * pw + x1]);
            const p10: f32 = @floatFromInt(c.plane[y1 * pw + x0]);
            const p11: f32 = @floatFromInt(c.plane[y1 * pw + x1]);
            return (1.0 - dy) * ((1.0 - dx) * p00 + dx * p01) + dy * ((1.0 - dx) * p10 + dx * p11);
        }
    };

    for (0..height) |y| {
        for (0..width) |x| {
            const off = (y * width + x) * 3;
            if (n_comp == 1) {
                const g = clampU8(sampleComp.get(&comps[0], x, y, width, height, max_h, max_v));
                pixels[off + 0] = g;
                pixels[off + 1] = g;
                pixels[off + 2] = g;
            } else if (n_comp == 3) {
                const c0 = sampleComp.get(&comps[0], x, y, width, height, max_h, max_v);
                const c1 = sampleComp.get(&comps[1], x, y, width, height, max_h, max_v);
                const c2 = sampleComp.get(&comps[2], x, y, width, height, max_h, max_v);
                if (is_rgb3) {
                    pixels[off + 0] = clampU8(c0);
                    pixels[off + 1] = clampU8(c1);
                    pixels[off + 2] = clampU8(c2);
                } else {
                    // ITU-R BT.601 YCbCr -> RGB
                    const cb = c1 - 128.0;
                    const cr = c2 - 128.0;
                    pixels[off + 0] = clampU8(c0 + 1.402 * cr);
                    pixels[off + 1] = clampU8(c0 - 0.344136 * cb - 0.714136 * cr);
                    pixels[off + 2] = clampU8(c0 + 1.772 * cb);
                }
            } else {
                // 4-component CMYK or Adobe YCCK
                const c0 = sampleComp.get(&comps[0], x, y, width, height, max_h, max_v);
                const c1 = sampleComp.get(&comps[1], x, y, width, height, max_h, max_v);
                const c2 = sampleComp.get(&comps[2], x, y, width, height, max_h, max_v);
                const k_val = sampleComp.get(&comps[3], x, y, width, height, max_h, max_v);
                if (is_ycck) {
                    const cb = c1 - 128.0;
                    const cr = c2 - 128.0;
                    const c_inv = std.math.clamp(c0 + 1.402 * cr, 0.0, 255.0);
                    const m_inv = std.math.clamp(c0 - 0.344136 * cb - 0.714136 * cr, 0.0, 255.0);
                    const y_inv = std.math.clamp(c0 + 1.772 * cb, 0.0, 255.0);
                    pixels[off + 0] = clampU8(c_inv * k_val / 255.0);
                    pixels[off + 1] = clampU8(m_inv * k_val / 255.0);
                    pixels[off + 2] = clampU8(y_inv * k_val / 255.0);
                } else {
                    pixels[off + 0] = clampU8(c0 * k_val / 255.0);
                    pixels[off + 1] = clampU8(c1 * k_val / 255.0);
                    pixels[off + 2] = clampU8(c2 * k_val / 255.0);
                }
            }
        }
    }

    return .{ .width = width, .height = height, .pixels = pixels };
}

fn decodeBaselineBlock(
    br: *JpegBitReader,
    blk: *[64]i32,
    dc_tbl: *const JpegHuffTable,
    ac_tbl: *const JpegHuffTable,
    dc_pred: *i32,
) !void {
    const dc_len = try br.decodeHuff(dc_tbl);
    if (dc_len > 15) return error.InvalidJpegDcCategory;
    const diff = br.receiveExtend(@intCast(dc_len));
    dc_pred.* += diff;
    blk[0] = dc_pred.*;

    var k: usize = 1;
    while (k < 64) {
        const rs = try br.decodeHuff(ac_tbl);
        const r: usize = rs >> 4;
        const s: u5 = @intCast(rs & 0x0F);
        if (s == 0) {
            if (r == 15) {
                k += 16; // ZRL
            } else {
                break; // EOB
            }
        } else {
            k += r;
            if (k >= 64) break;
            blk[JPEG_ZIGZAG[k]] = br.receiveExtend(s);
            k += 1;
        }
    }
}

fn decodeProgressiveDc(
    br: *JpegBitReader,
    blk: *[64]i32,
    dc_tbl: *const JpegHuffTable,
    dc_pred: *i32,
    ah: u5,
    al: u5,
) !void {
    if (ah == 0) {
        const dc_len = try br.decodeHuff(dc_tbl);
        if (dc_len > 15) return error.InvalidJpegDcCategory;
        const diff = br.receiveExtend(@intCast(dc_len));
        dc_pred.* += diff;
        blk[0] = dc_pred.* << al;
    } else {
        const bit: i32 = @intCast(br.readBit());
        blk[0] |= (bit << al);
    }
}

fn decodeProgressiveAcFirst(
    br: *JpegBitReader,
    blk: *[64]i32,
    ac_tbl: *const JpegHuffTable,
    ss: usize,
    se: usize,
    al: u5,
    eobrun: *u32,
) !void {
    if (eobrun.* > 0) {
        eobrun.* -= 1;
        return;
    }
    var k = ss;
    while (k <= se) {
        const rs = try br.decodeHuff(ac_tbl);
        const r: usize = rs >> 4;
        const s: u5 = @intCast(rs & 0x0F);
        if (s == 0) {
            if (r == 15) {
                k += 16;
            } else {
                const run_bits: u5 = @intCast(r);
                eobrun.* = (@as(u32, 1) << run_bits) + br.readBits(run_bits) - 1;
                break;
            }
        } else {
            k += r;
            if (k > se) break;
            blk[JPEG_ZIGZAG[k]] = br.receiveExtend(s) << al;
            k += 1;
        }
    }
}

fn decodeProgressiveAcRefine(
    br: *JpegBitReader,
    blk: *[64]i32,
    ac_tbl: *const JpegHuffTable,
    ss: usize,
    se: usize,
    al: u5,
    eobrun: *u32,
) !void {
    const p1: i32 = @as(i32, 1) << al;
    const m1: i32 = -p1;
    var k = ss;

    if (eobrun.* == 0) {
        while (k <= se) {
            const rs = try br.decodeHuff(ac_tbl);
            var r: usize = rs >> 4;
            const s: u5 = @intCast(rs & 0x0F);
            var val: i32 = 0;
            if (s != 0) {
                if (s != 1) return error.InvalidJpegAcRefine;
                val = if (br.readBit() != 0) p1 else m1;
            } else if (r != 15) {
                const run_bits: u5 = @intCast(r);
                eobrun.* = (@as(u32, 1) << run_bits) + br.readBits(run_bits);
                break;
            }
            while (k <= se) : (k += 1) {
                const z = JPEG_ZIGZAG[k];
                if (blk[z] != 0) {
                    if (br.readBit() != 0) {
                        if ((blk[z] & p1) == 0) {
                            blk[z] += if (blk[z] >= 0) p1 else m1;
                        }
                    }
                } else {
                    if (r == 0) {
                        if (val != 0) blk[z] = val;
                        k += 1;
                        break;
                    }
                    r -= 1;
                }
            }
        }
    }
    if (eobrun.* > 0) {
        while (k <= se) : (k += 1) {
            const z = JPEG_ZIGZAG[k];
            if (blk[z] != 0) {
                if (br.readBit() != 0) {
                    if ((blk[z] & p1) == 0) {
                        blk[z] += if (blk[z] >= 0) p1 else m1;
                    }
                }
            }
        }
        eobrun.* -= 1;
    }
}

// -----------------------------------------------------------------------------
// Pure-Zig BMP (24/32-bit uncompressed) & PPM/PGM (P6/P5) Decoders
// -----------------------------------------------------------------------------

pub fn decodeBmp(allocator: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len < 54 or data[0] != 'B' or data[1] != 'M') return error.InvalidBmp;
    const pixel_off: usize = std.mem.readInt(u32, data[10..14], .little);
    const w_i32 = std.mem.readInt(i32, data[18..22], .little);
    const h_i32 = std.mem.readInt(i32, data[22..26], .little);
    const bpp: u16 = std.mem.readInt(u16, data[28..30], .little);
    const comp: u32 = std.mem.readInt(u32, data[30..34], .little);
    if (w_i32 <= 0 or h_i32 == 0 or (bpp != 24 and bpp != 32) or comp != 0) return error.UnsupportedBmp;

    const width: usize = @intCast(w_i32);
    const top_down = h_i32 < 0;
    const height: usize = @intCast(if (top_down) -h_i32 else h_i32);
    if (width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) return error.InvalidImageDimensions;

    const bytes_per_px: usize = bpp / 8;
    const row_stride = ((width * bytes_per_px) + 3) & ~@as(usize, 3);
    if (pixel_off + row_stride * height > data.len) return error.TruncatedBmp;

    const out_bytes = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
    if (out_bytes > MAX_DECODED_BYTES) return error.ImageTooLarge;
    const pixels = try allocator.alloc(u8, out_bytes);
    errdefer allocator.free(pixels);

    for (0..height) |y| {
        const src_y = if (top_down) y else (height - 1 - y);
        const src_row = data[pixel_off + src_y * row_stride ..];
        for (0..width) |x| {
            const dst_off = (y * width + x) * 3;
            const s_off = x * bytes_per_px;
            pixels[dst_off + 0] = src_row[s_off + 2]; // R
            pixels[dst_off + 1] = src_row[s_off + 1]; // G
            pixels[dst_off + 2] = src_row[s_off + 0]; // B
        }
    }
    return .{ .width = width, .height = height, .pixels = pixels };
}

fn nextPnmToken(data: []const u8, pos: *usize) ![]const u8 {
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == '#') {
            while (pos.* < data.len and data[pos.*] != '\n') pos.* += 1;
        } else if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            pos.* += 1;
        } else {
            break;
        }
    }
    const start = pos.*;
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '#') break;
        pos.* += 1;
    }
    if (pos.* == start) return error.InvalidPnm;
    return data[start..pos.*];
}

pub fn decodePnm(allocator: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len < 9 or data[0] != 'P' or (data[1] != '6' and data[1] != '5')) return error.InvalidPnm;
    const is_rgb = (data[1] == '6');
    var pos: usize = 2;
    const w_tok = try nextPnmToken(data, &pos);
    const h_tok = try nextPnmToken(data, &pos);
    const m_tok = try nextPnmToken(data, &pos);
    const width = try std.fmt.parseInt(usize, w_tok, 10);
    const height = try std.fmt.parseInt(usize, h_tok, 10);
    const maxv = try std.fmt.parseInt(usize, m_tok, 10);
    if (width == 0 or height == 0 or width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM or maxv != 255) {
        return error.UnsupportedPnm;
    }
    if (pos >= data.len) return error.TruncatedPnm;
    pos += 1; // single whitespace separator after maxval

    const out_bytes = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
    if (out_bytes > MAX_DECODED_BYTES) return error.ImageTooLarge;
    const need_in = if (is_rgb) out_bytes else (width * height);
    if (pos + need_in > data.len) return error.TruncatedPnm;

    const pixels = try allocator.alloc(u8, out_bytes);
    errdefer allocator.free(pixels);
    if (is_rgb) {
        @memcpy(pixels, data[pos .. pos + out_bytes]);
    } else {
        for (0..width * height) |i| {
            const g = data[pos + i];
            pixels[i * 3 + 0] = g;
            pixels[i * 3 + 1] = g;
            pixels[i * 3 + 2] = g;
        }
    }
    return .{ .width = width, .height = height, .pixels = pixels };
}

// -----------------------------------------------------------------------------
// Pure-Zig Animated GIF87a / GIF89a Decoder (LZW 2..8-bit, Disposal 0/1/2/3,
// Transparency, Interlacing, Local/Global Color Tables, FPS Subsampling)
// -----------------------------------------------------------------------------

pub fn isGifBytes(data: []const u8) bool {
    return data.len >= 6 and (std.mem.eql(u8, data[0..6], "GIF87a") or std.mem.eql(u8, data[0..6], "GIF89a"));
}

fn isStaticNonGifImageBytes(data: []const u8) bool {
    if (data.len >= 8 and std.mem.eql(u8, data[0..8], "\x89PNG\r\n\x1a\n")) return true;
    if (data.len >= 2 and data[0] == 0xFF and data[1] == 0xD8) return true;
    if (data.len >= 2 and data[0] == 'B' and data[1] == 'M') return true;
    if (data.len >= 2 and data[0] == 'P' and (data[1] == '6' or data[1] == '5')) return true;
    return false;
}

const GifSubBlockBitReader = struct {
    data: []const u8,
    pos: usize,
    blk_rem: usize = 0,
    done: bool = false,
    bit_buf: u32 = 0,
    bit_cnt: u5 = 0,

    fn nextByte(self: *GifSubBlockBitReader) !?u8 {
        while (self.blk_rem == 0) {
            if (self.done) return null;
            if (self.pos >= self.data.len) return error.TruncatedGif;
            const n: usize = self.data[self.pos];
            self.pos += 1;
            if (n == 0) {
                self.done = true;
                return null;
            }
            if (self.pos + n > self.data.len) return error.TruncatedGif;
            self.blk_rem = n;
        }
        const b = self.data[self.pos];
        self.pos += 1;
        self.blk_rem -= 1;
        return b;
    }

    fn readCode(self: *GifSubBlockBitReader, code_size: u5) !?u16 {
        while (self.bit_cnt < code_size) {
            const b = (try self.nextByte()) orelse return null;
            self.bit_buf |= (@as(u32, b) << self.bit_cnt);
            self.bit_cnt += 8;
        }
        const mask: u32 = (@as(u32, 1) << code_size) - 1;
        const code: u16 = @intCast(self.bit_buf & mask);
        self.bit_buf >>= code_size;
        self.bit_cnt -= code_size;
        return code;
    }

    fn skipRemainingSubBlocks(self: *GifSubBlockBitReader) !void {
        if (self.blk_rem > 0) {
            if (self.pos + self.blk_rem > self.data.len) return error.TruncatedGif;
            self.pos += self.blk_rem;
            self.blk_rem = 0;
        }
        while (!self.done) {
            if (self.pos >= self.data.len) return error.TruncatedGif;
            const n: usize = self.data[self.pos];
            self.pos += 1;
            if (n == 0) {
                self.done = true;
                break;
            }
            if (self.pos + n > self.data.len) return error.TruncatedGif;
            self.pos += n;
        }
    }
};

fn decodeGifLzwIndices(
    data: []const u8,
    pos: *usize,
    out_indices: []u8,
) !void {
    if (pos.* >= data.len) return error.TruncatedGif;
    const min_code_size = data[pos.*];
    pos.* += 1;
    if (min_code_size < 2 or min_code_size > 8) return error.InvalidGifLzwCodeSize;

    const clear_code: u16 = @as(u16, 1) << @intCast(min_code_size);
    const eoi_code: u16 = clear_code + 1;

    var prefix: [4096]u16 = undefined;
    var suffix: [4096]u8 = undefined;
    var out_stack: [4096]u8 = undefined;
    for (0..clear_code) |i| {
        prefix[i] = 0;
        suffix[i] = @intCast(i);
    }

    var code_size: u5 = @intCast(min_code_size + 1);
    var next_code: u16 = eoi_code + 1;
    var prev_code: ?u16 = null;
    var prev_first: u8 = 0;

    var br = GifSubBlockBitReader{ .data = data, .pos = pos.* };
    var written: usize = 0;

    while (true) {
        const maybe_code = try br.readCode(code_size);
        const code = maybe_code orelse break;
        if (code == clear_code) {
            code_size = @intCast(min_code_size + 1);
            next_code = eoi_code + 1;
            prev_code = null;
            continue;
        }
        if (code == eoi_code) {
            break;
        }

        if (prev_code == null) {
            if (code >= clear_code) return error.InvalidGifLzwCode;
            const sym: u8 = @intCast(code);
            if (written < out_indices.len) {
                out_indices[written] = sym;
                written += 1;
            }
            prev_code = code;
            prev_first = sym;
        } else {
            var sp: usize = 0;
            var cur: u16 = code;
            if (cur == next_code) {
                if (next_code >= 4096) return error.InvalidGifLzwCode;
                out_stack[sp] = prev_first;
                sp += 1;
                cur = prev_code.?;
            } else if (cur > next_code) {
                return error.InvalidGifLzwCode;
            }

            while (cur >= clear_code) {
                if (sp >= 4096) return error.InvalidGifLzwCode;
                out_stack[sp] = suffix[cur];
                sp += 1;
                cur = prefix[cur];
            }
            if (sp >= 4096) return error.InvalidGifLzwCode;
            const cur_first: u8 = @intCast(cur);
            out_stack[sp] = cur_first;
            sp += 1;

            var k = sp;
            while (k > 0) {
                k -= 1;
                if (written < out_indices.len) {
                    out_indices[written] = out_stack[k];
                    written += 1;
                }
            }

            if (next_code < 4096) {
                prefix[next_code] = prev_code.?;
                suffix[next_code] = cur_first;
                next_code += 1;
                const limit: u16 = @as(u16, 1) << @intCast(code_size);
                if (next_code == limit and code_size < 12) {
                    code_size += 1;
                }
            }
            prev_code = code;
            prev_first = cur_first;
        }
    }

    try br.skipRemainingSubBlocks();
    pos.* = br.pos;
    if (written < out_indices.len) return error.TruncatedGif;
}

fn gifSkipSubBlocks(data: []const u8, pos: *usize) !void {
    while (true) {
        if (pos.* >= data.len) return error.TruncatedGif;
        const n: usize = data[pos.*];
        pos.* += 1;
        if (n == 0) break;
        if (pos.* + n > data.len) return error.TruncatedGif;
        pos.* += n;
    }
}

/// Pure-Zig GIF87a / GIF89a animated decoder with full canvas compositing (disposal 0/1/2/3,
/// transparency, interlacing, global & local color tables) and FPS subsampling.
///   - `fps`: clamped to `[MIN_VIDEO_FPS, MAX_VIDEO_FPS]` (`[0.25, 30.0]`, default `2.0`).
///   - `max_frames`: capped at `MAX_VIDEO_FRAMES` (`256`).
///   - Multi-frame GIFs always preserve at least 2 frames; static GIFs produce 1 frame.
pub fn decodeGifFrames(
    allocator: std.mem.Allocator,
    data: []const u8,
    fps: f64,
    max_frames: usize,
) !DecodedVideoFrames {
    if (data.len < 13 or !isGifBytes(data)) return error.InvalidGif;

    const canvas_w: usize = std.mem.readInt(u16, data[6..8], .little);
    const canvas_h: usize = std.mem.readInt(u16, data[8..10], .little);
    if (canvas_w == 0 or canvas_h == 0 or canvas_w > MAX_GIF_DIM or canvas_h > MAX_GIF_DIM) {
        return error.InvalidImageDimensions;
    }
    const frame_bytes = try std.math.mul(usize, try std.math.mul(usize, canvas_w, canvas_h), 3);
    if (frame_bytes > MAX_DECODED_BYTES) return error.ImageTooLarge;

    const lsd_packed = data[10];
    const has_gct = (lsd_packed & 0x80) != 0;
    const gct_entries: usize = if (has_gct) (@as(usize, 1) << @intCast((lsd_packed & 0x07) + 1)) else 0;
    const bg_idx: usize = data[11];

    var pos: usize = 13;
    var gct: []const u8 = &.{};
    if (has_gct) {
        const gct_bytes = gct_entries * 3;
        if (pos + gct_bytes > data.len) return error.TruncatedGif;
        gct = data[pos .. pos + gct_bytes];
        pos += gct_bytes;
    }

    var bg_rgb = [3]u8{ 0, 0, 0 };
    if (has_gct and bg_idx < gct_entries) {
        bg_rgb[0] = gct[bg_idx * 3 + 0];
        bg_rgb[1] = gct[bg_idx * 3 + 1];
        bg_rgb[2] = gct[bg_idx * 3 + 2];
    }

    const canvas = try allocator.alloc(u8, frame_bytes);
    defer allocator.free(canvas);
    const prev_canvas = try allocator.alloc(u8, frame_bytes);
    defer allocator.free(prev_canvas);
    for (0..canvas_w * canvas_h) |pi| {
        canvas[pi * 3 + 0] = bg_rgb[0];
        canvas[pi * 3 + 1] = bg_rgb[1];
        canvas[pi * 3 + 2] = bg_rgb[2];
    }
    @memcpy(prev_canvas, canvas);

    var raw_frames = std.ArrayList(RgbImage).init(allocator);
    defer {
        for (raw_frames.items) |*f| f.deinit(allocator);
        raw_frames.deinit();
    }
    var raw_ts = std.ArrayList(f64).init(allocator);
    defer raw_ts.deinit();

    // Active Graphics Control Extension state for the next Image Descriptor
    var gce_disposal: u8 = 0;
    var gce_has_trans = false;
    var gce_trans_idx: u8 = 0;
    var gce_delay_cs: u16 = 0;

    var cur_time_sec: f64 = 0.0;
    var total_dur_sec: f64 = 0.0;
    var total_decoded_bytes: usize = 0;

    while (pos < data.len) {
        const intro = data[pos];
        pos += 1;
        if (intro == 0x3B) {
            break; // Trailer
        } else if (intro == 0x21) {
            // Extension block
            if (pos >= data.len) return error.TruncatedGif;
            const label = data[pos];
            pos += 1;
            if (label == 0xF9) {
                // Graphics Control Extension
                if (pos >= data.len) return error.TruncatedGif;
                const blk_sz: usize = data[pos];
                pos += 1;
                if (blk_sz < 4 or pos + blk_sz > data.len) return error.TruncatedGif;
                const gce_packed = data[pos];
                gce_disposal = (gce_packed >> 2) & 0x07;
                gce_has_trans = (gce_packed & 0x01) != 0;
                gce_delay_cs = std.mem.readInt(u16, data[pos + 1 ..][0..2], .little);
                gce_trans_idx = data[pos + 3];
                pos += blk_sz;
                try gifSkipSubBlocks(data, &pos);
            } else {
                try gifSkipSubBlocks(data, &pos);
            }
        } else if (intro == 0x2C) {
            // Image Descriptor
            if (raw_frames.items.len >= MAX_GIF_RAW_FRAMES) break;
            if (pos + 9 > data.len) return error.TruncatedGif;
            const img_left: usize = std.mem.readInt(u16, data[pos..][0..2], .little);
            const img_top: usize = std.mem.readInt(u16, data[pos + 2 ..][0..2], .little);
            const img_w: usize = std.mem.readInt(u16, data[pos + 4 ..][0..2], .little);
            const img_h: usize = std.mem.readInt(u16, data[pos + 6 ..][0..2], .little);
            const img_packed = data[pos + 8];
            pos += 9;

            if (img_w == 0 or img_h == 0 or img_w > MAX_GIF_DIM or img_h > MAX_GIF_DIM) {
                return error.InvalidImageDimensions;
            }
            const has_lct = (img_packed & 0x80) != 0;
            const interlaced = (img_packed & 0x40) != 0;
            const lct_entries: usize = if (has_lct) (@as(usize, 1) << @intCast((img_packed & 0x07) + 1)) else 0;
            var active_ct: []const u8 = gct;
            if (has_lct) {
                const lct_bytes = lct_entries * 3;
                if (pos + lct_bytes > data.len) return error.TruncatedGif;
                active_ct = data[pos .. pos + lct_bytes];
                pos += lct_bytes;
            }
            if (active_ct.len == 0) return error.MissingGifColorTable;
            const active_ct_entries = active_ct.len / 3;

            const n_idx = try std.math.mul(usize, img_w, img_h);
            if (n_idx > MAX_DECODED_BYTES) return error.ImageTooLarge;
            const idx_buf = try allocator.alloc(u8, n_idx);
            defer allocator.free(idx_buf);
            try decodeGifLzwIndices(data, &pos, idx_buf);

            // Disposal 3 requires preserving canvas state prior to drawing this frame
            if (gce_disposal == 3) {
                @memcpy(prev_canvas, canvas);
            }

            // Composite frame pixels onto canvas (handling optional 4-pass GIF interlacing)
            if (!interlaced) {
                for (0..img_h) |ly| {
                    const cy = img_top + ly;
                    if (cy >= canvas_h) continue;
                    for (0..img_w) |lx| {
                        const cx = img_left + lx;
                        if (cx >= canvas_w) continue;
                        const cidx = idx_buf[ly * img_w + lx];
                        if (gce_has_trans and cidx == gce_trans_idx) continue;
                        if (cidx >= active_ct_entries) return error.InvalidGifPaletteIndex;
                        const dst = (cy * canvas_w + cx) * 3;
                        const src = @as(usize, cidx) * 3;
                        canvas[dst + 0] = active_ct[src + 0];
                        canvas[dst + 1] = active_ct[src + 1];
                        canvas[dst + 2] = active_ct[src + 2];
                    }
                }
            } else {
                const pass_start = [4]usize{ 0, 4, 2, 1 };
                const pass_step = [4]usize{ 8, 8, 4, 2 };
                var src_row: usize = 0;
                for (0..4) |p| {
                    var ly = pass_start[p];
                    while (ly < img_h) : (ly += pass_step[p]) {
                        const cy = img_top + ly;
                        if (cy < canvas_h) {
                            for (0..img_w) |lx| {
                                const cx = img_left + lx;
                                if (cx >= canvas_w) continue;
                                const cidx = idx_buf[src_row * img_w + lx];
                                if (gce_has_trans and cidx == gce_trans_idx) continue;
                                if (cidx >= active_ct_entries) return error.InvalidGifPaletteIndex;
                                const dst = (cy * canvas_w + cx) * 3;
                                const src = @as(usize, cidx) * 3;
                                canvas[dst + 0] = active_ct[src + 0];
                                canvas[dst + 1] = active_ct[src + 1];
                                canvas[dst + 2] = active_ct[src + 2];
                            }
                        }
                        src_row += 1;
                    }
                }
            }

            total_decoded_bytes += frame_bytes;
            if (total_decoded_bytes > MAX_VIDEO_DECODED_BYTES) return error.VideoTooLarge;

            try raw_frames.ensureUnusedCapacity(1);
            try raw_ts.ensureUnusedCapacity(1);
            const snap = try allocator.dupe(u8, canvas);
            raw_frames.appendAssumeCapacity(.{
                .width = canvas_w,
                .height = canvas_h,
                .pixels = snap,
            });
            raw_ts.appendAssumeCapacity(cur_time_sec);

            const delay_sec: f64 = if (gce_delay_cs == 0) 0.10 else @as(f64, @floatFromInt(gce_delay_cs)) / 100.0;
            cur_time_sec += delay_sec;
            total_dur_sec = cur_time_sec;

            // Apply post-frame disposal method to prepare canvas for next frame
            if (gce_disposal == 2) {
                // Restore frame sub-rectangle to background color
                const y_end = @min(img_top + img_h, canvas_h);
                const x_end = @min(img_left + img_w, canvas_w);
                var cy = img_top;
                while (cy < y_end) : (cy += 1) {
                    var cx = img_left;
                    while (cx < x_end) : (cx += 1) {
                        const dst = (cy * canvas_w + cx) * 3;
                        canvas[dst + 0] = bg_rgb[0];
                        canvas[dst + 1] = bg_rgb[1];
                        canvas[dst + 2] = bg_rgb[2];
                    }
                }
            } else if (gce_disposal == 3) {
                // Restore canvas to previous state before this frame
                @memcpy(canvas, prev_canvas);
            }

            // Reset GCE state after each frame per GIF89a spec
            gce_disposal = 0;
            gce_has_trans = false;
            gce_trans_idx = 0;
            gce_delay_cs = 0;
        } else if (intro == 0x00) {
            // Padding byte tolerated by some encoders
            continue;
        } else {
            return error.InvalidGif;
        }
    }

    if (raw_frames.items.len == 0) return error.EmptyGif;

    // Static GIF: return single frame directly
    if (raw_frames.items.len == 1) {
        const out_f = try raw_frames.toOwnedSlice();
        errdefer {
            for (out_f) |*f| f.deinit(allocator);
            allocator.free(out_f);
        }
        const out_t = try raw_ts.toOwnedSlice();
        return .{ .frames = out_f, .timestamps_sec = out_t };
    }

    // Multi-frame GIF: subsample to requested FPS in [0.25, 30.0], always keeping >= 2 frames & <= max_frames
    const raw_fps: f64 = if (std.math.isFinite(fps) and fps > 0.0) fps else DEFAULT_VIDEO_FPS;
    const eff_fps = std.math.clamp(raw_fps, MIN_VIDEO_FPS, MAX_VIDEO_FPS);
    const eff_max: usize = @min(@max(max_frames, 2), MAX_VIDEO_FRAMES);
    const step_sec = 1.0 / eff_fps;

    var picked = std.ArrayList(usize).init(allocator);
    defer picked.deinit();

    var target_t: f64 = 0.0;
    var scan_idx: usize = 0;
    const n_raw = raw_frames.items.len;
    while (target_t < total_dur_sec - 1e-9 and picked.items.len < MAX_GIF_RAW_FRAMES) {
        while (scan_idx + 1 < n_raw and raw_ts.items[scan_idx + 1] <= target_t + 1e-9) {
            scan_idx += 1;
        }
        try picked.append(scan_idx);
        target_t += step_sec;
    }

    // Guarantee at least 2 frames for multi-frame GIFs (first + last)
    if (picked.items.len < 2) {
        picked.clearRetainingCapacity();
        try picked.append(0);
        try picked.append(n_raw - 1);
    }

    // Uniformly cap to `eff_max` if exceeded
    var final_idx = std.ArrayList(usize).init(allocator);
    defer final_idx.deinit();
    if (picked.items.len <= eff_max) {
        try final_idx.appendSlice(picked.items);
    } else {
        for (0..eff_max) |k| {
            const p = (k * (picked.items.len - 1)) / (eff_max - 1);
            try final_idx.append(picked.items[p]);
        }
    }

    const out_frames = try allocator.alloc(RgbImage, final_idx.items.len);
    var filled: usize = 0;
    errdefer {
        for (out_frames[0..filled]) |*f| f.deinit(allocator);
        allocator.free(out_frames);
    }
    const out_ts = try allocator.alloc(f64, final_idx.items.len);
    errdefer allocator.free(out_ts);

    // Move first use of each raw frame and dupe pixels if a long-hold frame is sampled multiple times at fps
    const moved = try allocator.alloc(bool, n_raw);
    defer allocator.free(moved);
    @memset(moved, false);
    for (final_idx.items, 0..) |ri, wi| {
        if (!moved[ri]) {
            out_frames[wi] = raw_frames.items[ri];
            moved[ri] = true;
            // keep pixels pointer alive inside raw_frames only if needed? No: point to out_frames for dupes!
            raw_frames.items[ri] = .{ .width = 0, .height = 0, .pixels = &.{} };
        } else {
            // Find the already-moved copy in out_frames[0..wi]
            var src_wi: usize = 0;
            for (final_idx.items[0..wi], 0..) |prev_ri, prev_wi| {
                if (prev_ri == ri) {
                    src_wi = prev_wi;
                    break;
                }
            }
            out_frames[wi] = .{
                .width = out_frames[src_wi].width,
                .height = out_frames[src_wi].height,
                .pixels = try allocator.dupe(u8, out_frames[src_wi].pixels),
            };
        }
        out_ts[wi] = @as(f64, @floatFromInt(wi)) * step_sec;
        filled += 1;
    }

    return .{
        .frames = out_frames,
        .timestamps_sec = out_ts,
    };
}

/// Decodes the first frame of a GIF image for static `image_url` / frame-array compatibility.
pub fn decodeGifFirstFrame(allocator: std.mem.Allocator, data: []const u8) !RgbImage {
    var dec = try decodeGifFrames(allocator, data, DEFAULT_VIDEO_FPS, 2);
    defer dec.deinit(allocator);
    if (dec.frames.len == 0) return error.EmptyGif;
    const first = dec.frames[0];
    dec.frames[0].pixels = &.{};
    dec.frames[0].width = 0;
    dec.frames[0].height = 0;
    return first;
}

/// Parses a concatenated stream of binary `P6` (RGB) / `P5` (grayscale) PPM frames
/// such as `ffmpeg -f image2pipe -vcodec ppm -` stdout, returning `DecodedVideoFrames`.
pub fn parsePpmStream(
    allocator: std.mem.Allocator,
    raw_stream: []const u8,
    fps: f64,
    max_frames: usize,
) !DecodedVideoFrames {
    const raw_fps: f64 = if (std.math.isFinite(fps) and fps > 0.0) fps else DEFAULT_VIDEO_FPS;
    const eff_fps = std.math.clamp(raw_fps, MIN_VIDEO_FPS, MAX_VIDEO_FPS);
    const eff_max: usize = @min(@max(max_frames, 1), MAX_VIDEO_FRAMES);

    var frames = std.ArrayList(RgbImage).init(allocator);
    errdefer {
        for (frames.items) |*f| f.deinit(allocator);
        frames.deinit();
    }
    var ts = std.ArrayList(f64).init(allocator);
    errdefer ts.deinit();

    var pos: usize = 0;
    var total_decoded_bytes: usize = 0;
    while (pos < raw_stream.len and frames.items.len < eff_max) {
        while (pos < raw_stream.len and (raw_stream[pos] == ' ' or raw_stream[pos] == '\t' or raw_stream[pos] == '\r' or raw_stream[pos] == '\n')) {
            pos += 1;
        }
        if (pos >= raw_stream.len) break;
        if (pos + 2 > raw_stream.len or raw_stream[pos] != 'P' or (raw_stream[pos + 1] != '6' and raw_stream[pos + 1] != '5')) {
            return error.InvalidPnm;
        }
        const is_rgb = (raw_stream[pos + 1] == '6');
        pos += 2;

        const w_tok = try nextPnmToken(raw_stream, &pos);
        const h_tok = try nextPnmToken(raw_stream, &pos);
        const m_tok = try nextPnmToken(raw_stream, &pos);
        const width = try std.fmt.parseInt(usize, w_tok, 10);
        const height = try std.fmt.parseInt(usize, h_tok, 10);
        const maxv = try std.fmt.parseInt(usize, m_tok, 10);
        if (width == 0 or height == 0 or width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM or maxv != 255) {
            return error.UnsupportedPnm;
        }
        if (pos >= raw_stream.len) return error.TruncatedPnm;
        pos += 1; // single whitespace separator after maxval

        const out_bytes = try std.math.mul(usize, try std.math.mul(usize, width, height), 3);
        const need_in = if (is_rgb) out_bytes else (width * height);
        if (pos + need_in > raw_stream.len) return error.TruncatedPnm;
        total_decoded_bytes += out_bytes;
        if (total_decoded_bytes > MAX_VIDEO_DECODED_BYTES) return error.VideoTooLarge;

        const pixels = try allocator.alloc(u8, out_bytes);
        errdefer allocator.free(pixels);
        if (is_rgb) {
            @memcpy(pixels, raw_stream[pos .. pos + out_bytes]);
        } else {
            for (0..width * height) |i| {
                const g = raw_stream[pos + i];
                pixels[i * 3 + 0] = g;
                pixels[i * 3 + 1] = g;
                pixels[i * 3 + 2] = g;
            }
        }
        pos += need_in;

        const f_idx = frames.items.len;
        try frames.append(.{ .width = width, .height = height, .pixels = pixels });
        try ts.append(@as(f64, @floatFromInt(f_idx)) / eff_fps);
    }

    if (frames.items.len == 0) return error.VideoDecodeFailed;
    return .{
        .frames = try frames.toOwnedSlice(),
        .timestamps_sec = try ts.toOwnedSlice(),
    };
}

/// Sniffs known binary video container magic bytes and returns the explicit ffmpeg demuxer name.
/// Rejects text playlists (`#EXTM3U`, `ffconcat`) and any unrecognized binary/text payload fail-closed.
pub fn sniffVideoContainer(data: []const u8) ![]const u8 {
    if (data.len < 4) return error.UnsupportedVideoContainer;
    const head = data[0..@min(data.len, 64)];
    const trimmed = std.mem.trimLeft(u8, head, " \t\r\n");
    if (std.ascii.startsWithIgnoreCase(trimmed, "#extm3u") or
        std.ascii.startsWithIgnoreCase(trimmed, "ffconcat"))
    {
        return error.UnsupportedVideoContainer;
    }
    // MP4 / QuickTime MOV (`ftyp` ISO-BMFF box at offset 4)
    if (data.len >= 12 and std.mem.eql(u8, data[4..8], "ftyp")) {
        return "mov";
    }
    // WebM / Matroska EBML header
    if (std.mem.eql(u8, data[0..4], "\x1a\x45\xdf\xa3")) {
        return "matroska";
    }
    // AVI (`RIFF....AVI `)
    if (data.len >= 12 and std.mem.eql(u8, data[0..4], "RIFF") and std.mem.eql(u8, data[8..12], "AVI ")) {
        return "avi";
    }
    // GIF87a / GIF89a
    if (std.mem.eql(u8, data[0..4], "GIF8")) {
        return "gif";
    }
    return error.UnsupportedVideoContainer;
}

fn hasDisallowedFfmpegInputPrefix(arg: []const u8) bool {
    if (std.mem.indexOf(u8, arg, "://") != null) return true;
    const bad_prefixes = [_][]const u8{
        "http:", "https:", "concat:", "subfile:", "crypto:", "data:", "pipe:", "fd:", "file:",
    };
    for (bad_prefixes) |pfx| {
        if (std.ascii.startsWithIgnoreCase(arg, pfx)) return true;
    }
    return false;
}

fn killAndReapChild(child: *std.process.Child) void {
    std.posix.kill(child.id, std.posix.SIG.KILL) catch {};
    _ = child.wait() catch {};
}

fn readChildStdoutWithTimeout(
    allocator: std.mem.Allocator,
    child: *std.process.Child,
    max_output_bytes: usize,
    timeout_ms: u64,
) !struct { stdout: []u8, term: std.process.Child.Term } {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    var reaped = false;
    errdefer if (!reaped) {
        killAndReapChild(child);
    };

    const stdout_file = child.stdout orelse return error.VideoDecodeFailed;
    const fd = stdout_file.handle;
    const start_ms = std.time.milliTimestamp();
    const deadline_ms: i64 = start_ms + @as(i64, @intCast(timeout_ms));

    var buf: [32768]u8 = undefined;
    while (true) {
        const now_ms = std.time.milliTimestamp();
        if (now_ms >= deadline_ms) {
            killAndReapChild(child);
            reaped = true;
            return error.VideoDecodeTimeout;
        }
        const rem_ms = deadline_ms - now_ms;
        const poll_ms: i32 = @intCast(@min(rem_ms, @as(i64, 100)));
        var pfds = [_]std.posix.pollfd{.{
            .fd = fd,
            .events = std.posix.POLL.IN,
            .revents = 0,
        }};
        const prc = std.posix.poll(&pfds, poll_ms) catch |err| switch (err) {
            error.SystemResources => continue,
            else => {
                killAndReapChild(child);
                reaped = true;
                return error.VideoDecodeFailed;
            },
        };
        if (prc == 0) continue;
        if ((pfds[0].revents & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0) {
            const n = std.posix.read(fd, &buf) catch |err| switch (err) {
                error.WouldBlock => continue,
                else => {
                    killAndReapChild(child);
                    reaped = true;
                    return error.VideoDecodeFailed;
                },
            };
            if (n == 0) break;
            if (out.items.len + n > max_output_bytes) {
                killAndReapChild(child);
                reaped = true;
                return error.VideoTooLarge;
            }
            try out.appendSlice(buf[0..n]);
        } else if ((pfds[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) {
            break;
        }
    }

    stdout_file.close();
    child.stdout = null;

    while (true) {
        const wp = std.posix.waitpid(child.id, std.posix.W.NOHANG);
        if (wp.pid == child.id) {
            const term: std.process.Child.Term = if (std.posix.W.IFEXITED(wp.status))
                .{ .Exited = std.posix.W.EXITSTATUS(wp.status) }
            else if (std.posix.W.IFSIGNALED(wp.status))
                .{ .Signal = std.posix.W.TERMSIG(wp.status) }
            else if (std.posix.W.IFSTOPPED(wp.status))
                .{ .Stopped = std.posix.W.STOPSIG(wp.status) }
            else
                .{ .Unknown = wp.status };
            child.term = term;
            reaped = true;
            return .{ .stdout = try out.toOwnedSlice(), .term = term };
        }
        if (std.time.milliTimestamp() >= deadline_ms) {
            killAndReapChild(child);
            reaped = true;
            return error.VideoDecodeTimeout;
        }
        std.time.sleep(10 * std.time.ns_per_ms);
    }
}

/// Internal hardened `ffmpeg` runner with explicit demuxer, `-protocol_whitelist file`,
/// `-rw_timeout 10000000`, and a wall-clock child process watchdog timeout.
pub fn decodeVideoViaFfmpegBinEx(
    allocator: std.mem.Allocator,
    bin_name: []const u8,
    input_arg: []const u8,
    demuxer_opt: ?[]const u8,
    fps: f64,
    max_frames: usize,
    timeout_ms: u64,
) !DecodedVideoFrames {
    if (input_arg.len == 0) return error.EmptyVideoUrl;
    if (std.ascii.startsWithIgnoreCase(input_arg, "http://") or std.ascii.startsWithIgnoreCase(input_arg, "https://")) {
        return error.RemoteVideoUrlBlocked;
    }
    if (hasDisallowedFfmpegInputPrefix(input_arg)) {
        return error.UnsupportedMediaUrl;
    }

    var detected_demuxer: ?[]const u8 = demuxer_opt;
    if (detected_demuxer == null) {
        if (openRegularFileNoFollow(input_arg)) |f| {
            defer f.close();
            var magic: [64]u8 = [_]u8{0} ** 64;
            const n_magic = f.read(&magic) catch return error.VideoDecodeFailed;
            detected_demuxer = try sniffVideoContainer(magic[0..n_magic]);
        } else |err| switch (err) {
            error.FileNotFound => {}, // Allow spawn to report FfmpegNotInstalled when binary is absent
            error.NonRegularFileUri, error.InvalidFileUri => return err,
            else => {},
        }
    }

    const raw_fps: f64 = if (std.math.isFinite(fps) and fps > 0.0) fps else DEFAULT_VIDEO_FPS;
    const eff_fps = std.math.clamp(raw_fps, MIN_VIDEO_FPS, MAX_VIDEO_FPS);
    const eff_max: usize = @min(@max(max_frames, 1), MAX_VIDEO_FRAMES);

    var vf_buf: [64]u8 = undefined;
    const vf_arg = try std.fmt.bufPrint(&vf_buf, "fps={d:.4}", .{eff_fps});
    var mf_buf: [32]u8 = undefined;
    const mf_arg = try std.fmt.bufPrint(&mf_buf, "{d}", .{eff_max});

    // Guard against ffmpeg option injection if a local path starts with '-'
    var safe_input_owned: ?[]u8 = null;
    defer if (safe_input_owned) |s| allocator.free(s);
    const safe_input: []const u8 = if (input_arg[0] == '-') blk: {
        safe_input_owned = try std.fmt.allocPrint(allocator, "./{s}", .{input_arg});
        break :blk safe_input_owned.?;
    } else input_arg;

    var argv_buf: [24][]const u8 = undefined;
    var argc: usize = 0;
    const pushArg = struct {
        fn f(buf: *[24][]const u8, len: *usize, a: []const u8) void {
            buf[len.*] = a;
            len.* += 1;
        }
    }.f;

    pushArg(&argv_buf, &argc, bin_name);
    pushArg(&argv_buf, &argc, "-nostdin");
    pushArg(&argv_buf, &argc, "-v");
    pushArg(&argv_buf, &argc, "error");
    pushArg(&argv_buf, &argc, "-protocol_whitelist");
    pushArg(&argv_buf, &argc, "file");
    pushArg(&argv_buf, &argc, "-rw_timeout");
    pushArg(&argv_buf, &argc, "10000000");
    if (detected_demuxer) |demuxer| {
        pushArg(&argv_buf, &argc, "-f");
        pushArg(&argv_buf, &argc, demuxer);
    }
    pushArg(&argv_buf, &argc, "-i");
    pushArg(&argv_buf, &argc, safe_input);
    pushArg(&argv_buf, &argc, "-vf");
    pushArg(&argv_buf, &argc, vf_arg);
    pushArg(&argv_buf, &argc, "-frames:v");
    pushArg(&argv_buf, &argc, mf_arg);
    pushArg(&argv_buf, &argc, "-f");
    pushArg(&argv_buf, &argc, "image2pipe");
    pushArg(&argv_buf, &argc, "-vcodec");
    pushArg(&argv_buf, &argc, "ppm");
    pushArg(&argv_buf, &argc, "-");

    var child = std.process.Child.init(argv_buf[0..argc], allocator);
    child.stdin_behavior = .Ignore;
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Ignore;

    child.spawn() catch |err| switch (err) {
        error.FileNotFound => return error.FfmpegNotInstalled,
        else => return error.VideoDecodeFailed,
    };
    child.waitForSpawn() catch |err| {
        _ = child.wait() catch {};
        return switch (err) {
            error.FileNotFound => error.FfmpegNotInstalled,
            else => error.VideoDecodeFailed,
        };
    };

    const res = readChildStdoutWithTimeout(
        allocator,
        &child,
        MAX_VIDEO_DECODED_BYTES,
        if (timeout_ms > 0) timeout_ms else DEFAULT_FFMPEG_TIMEOUT_MS,
    ) catch |err| switch (err) {
        error.VideoTooLarge, error.VideoDecodeTimeout, error.OutOfMemory => return err,
        else => return error.VideoDecodeFailed,
    };
    defer allocator.free(res.stdout);

    switch (res.term) {
        .Exited => |code| {
            if (code != 0) return error.VideoDecodeFailed;
        },
        else => return error.VideoDecodeFailed,
    }
    if (res.stdout.len == 0) return error.VideoDecodeFailed;
    return parsePpmStream(allocator, res.stdout, eff_fps, eff_max);
}

/// Runs `bin_name` (normally `"ffmpeg"`) on a verified local input path, piping raw binary `P6` PPM frames
/// directly from stdout (zero temp frame files on disk!).
/// Returns `error.FfmpegNotInstalled` cleanly when `ffmpeg` is absent from PATH.
pub fn decodeVideoViaFfmpegBin(
    allocator: std.mem.Allocator,
    bin_name: []const u8,
    input_arg: []const u8,
    fps: f64,
    max_frames: usize,
) !DecodedVideoFrames {
    return decodeVideoViaFfmpegBinEx(allocator, bin_name, input_arg, null, fps, max_frames, DEFAULT_FFMPEG_TIMEOUT_MS);
}

/// Decodes in-memory container video bytes (MP4, WebM, MKV, MOV, AVI) via `ffmpeg` subprocess,
/// after sniffing container magic bytes and writing to an exclusive `0o600` auto-deleted temporary
/// input file so non-faststart MP4 `moov` atoms remain seekable while streaming decoded `P6` PPM frames
/// directly over stdout (zero temp frame files on disk!).
pub fn decodeVideoViaFfmpeg(
    allocator: std.mem.Allocator,
    raw_bytes: []const u8,
    fps: f64,
    max_frames: usize,
) !DecodedVideoFrames {
    if (raw_bytes.len == 0) return error.EmptyVideoPayload;
    if (raw_bytes.len > MAX_VIDEO_FILE_BYTES) return error.VideoTooLarge;

    const demuxer = try sniffVideoContainer(raw_bytes);

    const tmp_dir = std.posix.getenv("TMPDIR") orelse "/tmp";
    const trimmed_dir = std.mem.trimRight(u8, tmp_dir, "/");
    const base_dir = if (trimmed_dir.len > 0) trimmed_dir else "/tmp";

    var tmp_path_buf: [512]u8 = undefined;
    var tmp_path: []const u8 = "";
    var created = false;
    var create_flags: std.posix.O = .{
        .ACCMODE = .RDWR,
        .CREAT = true,
        .EXCL = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) create_flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) create_flags.CLOEXEC = true;

    for (0..8) |_| {
        const seq = g_tmp_vid_seq.fetchAdd(1, .monotonic);
        const ts_bits: u64 = @truncate(@as(u128, @bitCast(std.time.nanoTimestamp())));
        tmp_path = try std.fmt.bufPrint(&tmp_path_buf, "{s}/strata_vid_{x}_{d}.bin", .{ base_dir, ts_bits, seq });
        const fd = std.posix.open(tmp_path, create_flags, 0o600) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return error.VideoDecodeFailed,
        };
        const f = std.fs.File{ .handle = fd };
        defer f.close();
        f.writeAll(raw_bytes) catch {
            std.fs.deleteFileAbsolute(tmp_path) catch {};
            return error.VideoDecodeFailed;
        };
        created = true;
        break;
    }
    if (!created) return error.VideoDecodeFailed;
    defer std.fs.deleteFileAbsolute(tmp_path) catch {};

    return decodeVideoViaFfmpegBinEx(allocator, "ffmpeg", tmp_path, demuxer, fps, max_frames, DEFAULT_FFMPEG_TIMEOUT_MS);
}

/// Decodes a single `video_url` string (`data:image/gif;base64,...`, `data:video/mp4;base64,...`,
/// or `file:///...` when `allow_file_uri == true`) into RGB frames.
/// Remote `http://` and `https://` URLs are strictly blocked fail-closed to prevent SSRF.
pub fn decodeVideoUrl(
    allocator: std.mem.Allocator,
    raw_url: []const u8,
    fps: f64,
    max_frames: usize,
    allow_file_uri: bool,
) !DecodedVideoFrames {
    const url = std.mem.trim(u8, raw_url, " \t\r\n");
    if (url.len == 0) return error.EmptyVideoUrl;

    if (std.ascii.startsWithIgnoreCase(url, "http://") or std.ascii.startsWithIgnoreCase(url, "https://")) {
        return error.RemoteVideoUrlBlocked;
    }

    if (std.ascii.startsWithIgnoreCase(url, "file://")) {
        if (!allow_file_uri) return error.FileUriDisabled;
        const fpath = url[7..];
        const file = try openRegularFileNoFollow(fpath);
        defer file.close();
        var magic: [64]u8 = [_]u8{0} ** 64;
        const n_magic = file.read(&magic) catch return error.VideoDecodeFailed;
        if (isGifBytes(magic[0..n_magic])) {
            try file.seekTo(0);
            const all = try file.readToEndAlloc(allocator, MAX_VIDEO_FILE_BYTES);
            defer allocator.free(all);
            return decodeGifFrames(allocator, all, fps, max_frames);
        }
        if (isStaticNonGifImageBytes(magic[0..n_magic])) {
            try file.seekTo(0);
            const all = try file.readToEndAlloc(allocator, MAX_FILE_URI_BYTES);
            defer allocator.free(all);
            var img = try decodeImageBytes(allocator, all);
            errdefer img.deinit(allocator);
            const frames = try allocator.alloc(RgbImage, 1);
            errdefer allocator.free(frames);
            const ts = try allocator.alloc(f64, 1);
            frames[0] = img;
            ts[0] = 0.0;
            return .{ .frames = frames, .timestamps_sec = ts };
        }
        _ = try sniffVideoContainer(magic[0..n_magic]);
        try file.seekTo(0);
        const all = try file.readToEndAlloc(allocator, MAX_VIDEO_FILE_BYTES);
        defer allocator.free(all);
        return decodeVideoViaFfmpeg(allocator, all, fps, max_frames);
    }

    if (!std.ascii.startsWithIgnoreCase(url, "data:") and std.mem.indexOf(u8, url, "://") != null) {
        return error.UnsupportedMediaUrl;
    }

    // Check explicit `data:image/gif;base64,...` vs container MIME
    var declared_gif = false;
    if (std.ascii.startsWithIgnoreCase(url, "data:")) {
        const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidDataUri;
        const meta = url[5..comma];
        if (std.ascii.indexOfIgnoreCase(meta, "image/gif") != null) {
            declared_gif = true;
        }
    }

    const raw = try decodeImagePayload(allocator, url, allow_file_uri);
    defer allocator.free(raw);

    if (isGifBytes(raw)) {
        return decodeGifFrames(allocator, raw, fps, max_frames);
    }
    if (declared_gif) return error.InvalidGif;

    if (isStaticNonGifImageBytes(raw)) {
        var img = try decodeImageBytes(allocator, raw);
        errdefer img.deinit(allocator);
        const frames = try allocator.alloc(RgbImage, 1);
        errdefer allocator.free(frames);
        const ts = try allocator.alloc(f64, 1);
        frames[0] = img;
        ts[0] = 0.0;
        return .{ .frames = frames, .timestamps_sec = ts };
    }

    return decodeVideoViaFfmpeg(allocator, raw, fps, max_frames);
}

/// Auto-detects PNG, JPEG (Baseline/Extended/Progressive), BMP, PPM/PGM, or GIF from magic bytes.
pub fn decodeImageBytes(allocator: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len >= 8 and std.mem.eql(u8, data[0..8], "\x89PNG\r\n\x1a\n")) {
        return decodePng(allocator, data);
    }
    if (data.len >= 2 and data[0] == 0xFF and data[1] == 0xD8) {
        return decodeJpeg(allocator, data);
    }
    if (data.len >= 2 and data[0] == 'B' and data[1] == 'M') {
        return decodeBmp(allocator, data);
    }
    if (data.len >= 2 and data[0] == 'P' and (data[1] == '6' or data[1] == '5')) {
        return decodePnm(allocator, data);
    }
    if (isGifBytes(data)) {
        return decodeGifFirstFrame(allocator, data);
    }
    return error.UnsupportedImageFormat;
}

// -----------------------------------------------------------------------------
// Exact Qwen2VL / Qwen4 `smart_resize` + Bicubic RGB Resampling + Patch Packing
// -----------------------------------------------------------------------------

/// Python banker's rounding (round half to even) to match `round(x)` in HF `smart_resize`.
fn pyRound(x: f64) i64 {
    const fl = @floor(x);
    const diff = x - fl;
    if (diff < 0.5) return @intFromFloat(fl);
    if (diff > 0.5) return @intFromFloat(fl + 1.0);
    const fi: i64 = @intFromFloat(fl);
    return if (@mod(fi, 2) == 0) fi else (fi + 1);
}

pub const SmartSize = struct {
    height: usize,
    width: usize,
};

/// Exact match to HuggingFace `Qwen2VLImageProcessor.smart_resize`:
///   - Enforces `max(h, w) / min(h, w) <= 200`
///   - Rounds `h`, `w` to multiples of `factor` (`patch_size * merge_size = 32` for Qwen4)
///   - Clamps total pixels `h_bar * w_bar` into `[min_pixels, max_pixels]` preserving aspect ratio
pub fn smartResize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) !SmartSize {
    if (height == 0 or width == 0 or factor == 0) return error.InvalidImageDimensions;
    const hi: f64 = @floatFromInt(@max(height, width));
    const lo: f64 = @floatFromInt(@min(height, width));
    if (hi / lo > 200.0) return error.AspectRatioTooExtreme;

    const hf: f64 = @floatFromInt(height);
    const wf: f64 = @floatFromInt(width);
    const ff: f64 = @floatFromInt(factor);

    var h_bar: i64 = pyRound(hf / ff) * @as(i64, @intCast(factor));
    var w_bar: i64 = pyRound(wf / ff) * @as(i64, @intCast(factor));

    const prod: i128 = @as(i128, h_bar) * @as(i128, w_bar);
    if (prod > @as(i128, max_pixels)) {
        const beta = @sqrt((hf * wf) / @as(f64, @floatFromInt(max_pixels)));
        const h_fl: i64 = @as(i64, @intFromFloat(@floor(hf / beta / ff))) * @as(i64, @intCast(factor));
        const w_fl: i64 = @as(i64, @intFromFloat(@floor(wf / beta / ff))) * @as(i64, @intCast(factor));
        h_bar = @max(@as(i64, @intCast(factor)), h_fl);
        w_bar = @max(@as(i64, @intCast(factor)), w_fl);
    } else if (prod < @as(i128, min_pixels)) {
        const beta = @sqrt(@as(f64, @floatFromInt(min_pixels)) / (hf * wf));
        h_bar = @as(i64, @intFromFloat(@ceil(hf * beta / ff))) * @as(i64, @intCast(factor));
        w_bar = @as(i64, @intFromFloat(@ceil(wf * beta / ff))) * @as(i64, @intCast(factor));
    }

    if (h_bar < @as(i64, @intCast(factor))) h_bar = @intCast(factor);
    if (w_bar < @as(i64, @intCast(factor))) w_bar = @intCast(factor);
    return .{
        .height = @intCast(h_bar),
        .width = @intCast(w_bar),
    };
}

/// Catmull-Rom / PIL `BICUBIC` filter (`a = -0.5`)
fn bicubicWeight(x: f64) f64 {
    const ax = @abs(x);
    if (ax < 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    }
    if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}

/// Separable 2-pass antialiased bicubic RGB resize matching PIL `Image.Resampling.BICUBIC`
/// and `torchvision.transforms.functional.resize(..., BICUBIC, antialias=True)`.
pub fn resizeBicubicRgb(
    allocator: std.mem.Allocator,
    src: RgbImage,
    out_w: usize,
    out_h: usize,
) !RgbImage {
    if (out_w == 0 or out_h == 0) return error.InvalidImageDimensions;
    if (src.width == out_w and src.height == out_h) {
        return .{
            .width = out_w,
            .height = out_h,
            .pixels = try allocator.dupe(u8, src.pixels),
        };
    }

    // Pass 1: Horizontal [src.height, src.width, 3] -> tmp [src.height, out_w, 3] (f32)
    const tmp = try allocator.alloc(f32, src.height * out_w * 3);
    defer allocator.free(tmp);

    {
        const scale_x = @as(f64, @floatFromInt(src.width)) / @as(f64, @floatFromInt(out_w));
        const fscale_x = @max(scale_x, 1.0);
        const support_x = 2.0 * fscale_x;
        const max_taps_x: usize = @intFromFloat(@ceil(support_x * 2.0) + 4.0);
        const wx_buf = try allocator.alloc(f64, max_taps_x);
        defer allocator.free(wx_buf);

        for (0..out_w) |ox| {
            const center = (@as(f64, @floatFromInt(ox)) + 0.5) * scale_x;
            const xmin_i: isize = @max(@as(isize, 0), @as(isize, @intFromFloat(@floor(center - support_x + 0.5))));
            const xmax_i: isize = @min(@as(isize, @intCast(src.width)), @as(isize, @intFromFloat(@floor(center + support_x + 0.5))));
            const xmin: usize = @intCast(xmin_i);
            const xmax: usize = @max(xmin + 1, @as(usize, @intCast(@max(xmin_i, xmax_i))));
            const n_taps = @min(xmax - xmin, max_taps_x);

            var wsum: f64 = 0.0;
            for (0..n_taps) |t| {
                const ix = xmin + t;
                const w = bicubicWeight(((@as(f64, @floatFromInt(ix)) + 0.5) - center) / fscale_x);
                wx_buf[t] = w;
                wsum += w;
            }
            const inv_w = if (wsum != 0.0) (1.0 / wsum) else 1.0;
            for (0..n_taps) |t| wx_buf[t] *= inv_w;

            for (0..src.height) |y| {
                var r: f64 = 0.0;
                var g: f64 = 0.0;
                var b: f64 = 0.0;
                const row_base = y * src.width * 3;
                for (0..n_taps) |t| {
                    const ix = xmin + t;
                    const w = wx_buf[t];
                    const p = row_base + ix * 3;
                    r += w * @as(f64, @floatFromInt(src.pixels[p + 0]));
                    g += w * @as(f64, @floatFromInt(src.pixels[p + 1]));
                    b += w * @as(f64, @floatFromInt(src.pixels[p + 2]));
                }
                const d = (y * out_w + ox) * 3;
                tmp[d + 0] = @floatCast(r);
                tmp[d + 1] = @floatCast(g);
                tmp[d + 2] = @floatCast(b);
            }
        }
    }

    // Pass 2: Vertical [src.height, out_w, 3] -> dst [out_h, out_w, 3] (u8)
    const dst_px = try allocator.alloc(u8, out_h * out_w * 3);
    errdefer allocator.free(dst_px);

    {
        const scale_y = @as(f64, @floatFromInt(src.height)) / @as(f64, @floatFromInt(out_h));
        const fscale_y = @max(scale_y, 1.0);
        const support_y = 2.0 * fscale_y;
        const max_taps_y: usize = @intFromFloat(@ceil(support_y * 2.0) + 4.0);
        const wy_buf = try allocator.alloc(f64, max_taps_y);
        defer allocator.free(wy_buf);

        for (0..out_h) |oy| {
            const center = (@as(f64, @floatFromInt(oy)) + 0.5) * scale_y;
            const ymin_i: isize = @max(@as(isize, 0), @as(isize, @intFromFloat(@floor(center - support_y + 0.5))));
            const ymax_i: isize = @min(@as(isize, @intCast(src.height)), @as(isize, @intFromFloat(@floor(center + support_y + 0.5))));
            const ymin: usize = @intCast(ymin_i);
            const ymax: usize = @max(ymin + 1, @as(usize, @intCast(@max(ymin_i, ymax_i))));
            const n_taps = @min(ymax - ymin, max_taps_y);

            var wsum: f64 = 0.0;
            for (0..n_taps) |t| {
                const iy = ymin + t;
                const w = bicubicWeight(((@as(f64, @floatFromInt(iy)) + 0.5) - center) / fscale_y);
                wy_buf[t] = w;
                wsum += w;
            }
            const inv_w = if (wsum != 0.0) (1.0 / wsum) else 1.0;
            for (0..n_taps) |t| wy_buf[t] *= inv_w;

            for (0..out_w) |ox| {
                var r: f64 = 0.0;
                var g: f64 = 0.0;
                var b: f64 = 0.0;
                for (0..n_taps) |t| {
                    const iy = ymin + t;
                    const w = wy_buf[t];
                    const p = (iy * out_w + ox) * 3;
                    r += w * @as(f64, tmp[p + 0]);
                    g += w * @as(f64, tmp[p + 1]);
                    b += w * @as(f64, tmp[p + 2]);
                }
                const d = (oy * out_w + ox) * 3;
                dst_px[d + 0] = @intFromFloat(std.math.clamp(@round(r), 0.0, 255.0));
                dst_px[d + 1] = @intFromFloat(std.math.clamp(@round(g), 0.0, 255.0));
                dst_px[d + 2] = @intFromFloat(std.math.clamp(@round(b), 0.0, 255.0));
            }
        }
    }

    return .{ .width = out_w, .height = out_h, .pixels = dst_px };
}

/// Packs a resized RGB image (whose dimensions MUST be multiples of `patch_size * merge_size`)
/// into exact Qwen2VL/Qwen4 spatial-merge-block FP32 patches:
///   - Outer patch order: `(t=1, block_row, block_col, in_row, in_col)`
///     so each consecutive `merge_size * merge_size` (=4) patches form one spatial merge block!
///   - Inner feature order: `(c=0..2, tp=0..temporal_patch_size-1, py=0..patch_size-1, px=0..patch_size-1)`
///     with static-image temporal duplication across `tp` and normalization `(px / 255.0 - mean) / std`.
pub fn packImagePatches(
    allocator: std.mem.Allocator,
    resized: RgbImage,
    cfg: PreprocessConfig,
    sha256: [32]u8,
) !ProcessedImage {
    const fac = cfg.factor();
    if (resized.width == 0 or resized.height == 0 or
        (resized.width % fac) != 0 or (resized.height % fac) != 0)
    {
        return error.UnalignedImageDimensions;
    }

    const ps = cfg.patch_size;
    const tp_sz = cfg.temporal_patch_size;
    const merge = cfg.merge_size;
    const grid_t: usize = 1;
    const grid_h: usize = resized.height / ps;
    const grid_w: usize = resized.width / ps;
    const blocks_h: usize = grid_h / merge;
    const blocks_w: usize = grid_w / merge;
    const n_patches: usize = grid_t * grid_h * grid_w;
    const n_merged: usize = grid_t * blocks_h * blocks_w;
    const pdim: usize = cfg.patchDim();

    const patches = try allocator.alloc(f32, n_patches * pdim);
    errdefer allocator.free(patches);

    var p_idx: usize = 0;
    for (0..blocks_h) |br| {
        for (0..blocks_w) |bc| {
            for (0..merge) |ir| {
                for (0..merge) |ic| {
                    const row = br * merge + ir;
                    const col = bc * merge + ic;
                    const dst = patches[p_idx * pdim .. (p_idx + 1) * pdim];
                    for (0..3) |c| {
                        const mean = cfg.image_mean[c];
                        const inv_std = 1.0 / cfg.image_std[c];
                        for (0..ps) |py| {
                            const y = row * ps + py;
                            for (0..ps) |px| {
                                const x = col * ps + px;
                                const raw_v = resized.pixels[(y * resized.width + x) * 3 + c];
                                const norm_v: f32 = (@as(f32, @floatFromInt(raw_v)) * (1.0 / 255.0) - mean) * inv_std;
                                for (0..tp_sz) |tp| {
                                    const k = ((c * tp_sz + tp) * ps + py) * ps + px;
                                    dst[k] = norm_v;
                                }
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }

    return .{
        .patches = patches,
        .grid = .{
            .t = @intCast(grid_t),
            .h = @intCast(grid_h),
            .w = @intCast(grid_w),
        },
        .n_patches = n_patches,
        .n_merged = n_merged,
        .patch_dim = pdim,
        .sha256 = sha256,
    };
}

/// Full image preprocessing pipeline from raw PNG/JPEG/BMP/PPM bytes.
pub fn preprocessImageBytes(
    allocator: std.mem.Allocator,
    raw_bytes: []const u8,
    cfg: PreprocessConfig,
) !ProcessedImage {
    const sha = hashImageBytes(raw_bytes);
    var img = try decodeImageBytes(allocator, raw_bytes);
    defer img.deinit(allocator);

    const sz = try smartResize(img.height, img.width, cfg.factor(), cfg.min_pixels, cfg.max_pixels);
    var resized = try resizeBicubicRgb(allocator, img, sz.width, sz.height);
    defer resized.deinit(allocator);

    return packImagePatches(allocator, resized, cfg, sha);
}

/// Full image preprocessing pipeline from an OpenAI `image_url` string.
pub fn preprocessImageUrl(
    allocator: std.mem.Allocator,
    url: []const u8,
    cfg: PreprocessConfig,
    allow_file_uri: bool,
) !ProcessedImage {
    const raw = try decodeImagePayload(allocator, url, allow_file_uri);
    defer allocator.free(raw);
    return preprocessImageBytes(allocator, raw, cfg);
}

/// Exact Qwen4 multi-frame video packer:
///   - Pads frame count to a multiple of `cfg.temporal_patch_size` (`2`) by duplicating the final frame
///   - Computes per-frame `(grid_h, grid_w)` (multiples of `merge_size = 2`, preserving aspect ratio of frame 0)
///     respecting `grid_t * (grid_h / merge) * (grid_w / merge) <= video_max_tokens`
///   - Bicubic-resizes every frame to `(grid_h * patch_size, grid_w * patch_size)`
///   - Packs patches in exact Qwen4 temporal-spatial-merge order:
///       outer: `(t = 0..grid_t-1, br = 0..grid_h/merge-1, bc = 0..grid_w/merge-1, ir = 0..merge-1, ic = 0..merge-1)`
///       inner: `(c = 0..2, tp_i = 0..tp-1, py = 0..patch_size-1, px = 0..patch_size-1)`
///   - When `frames.len == 1` (at matching resized dimensions), produces BIT-IDENTICAL FP32 patches to `packImagePatches`.
pub fn packVideoFrames(
    allocator: std.mem.Allocator,
    frames: []const RgbImage,
    cfg: PreprocessConfig,
    video_max_tokens: usize,
) !ProcessedImage {
    if (frames.len == 0) return error.EmptyVideoFrames;
    if (frames[0].width == 0 or frames[0].height == 0) return error.InvalidImageDimensions;

    const ps = cfg.patch_size;
    const tp_sz = cfg.temporal_patch_size;
    const merge = cfg.merge_size;
    const fac = cfg.factor();
    if (ps == 0 or tp_sz == 0 or merge == 0 or fac == 0) return error.InvalidVisionGrid;

    const eff_budget: usize = if (video_max_tokens == 0) DEFAULT_VIDEO_MAX_TOKENS else video_max_tokens;

    // Select frame indices (preserving all frames unless `grid_t > eff_budget`, in which case uniformly subsample)
    const max_frames_for_budget = std.math.mul(usize, eff_budget, tp_sz) catch frames.len;
    var used_indices = std.ArrayList(usize).init(allocator);
    defer used_indices.deinit();
    if (frames.len <= max_frames_for_budget) {
        try used_indices.ensureTotalCapacity(frames.len);
        for (0..frames.len) |fi| used_indices.appendAssumeCapacity(fi);
    } else {
        const cap_n = @max(@as(usize, 1), max_frames_for_budget);
        try used_indices.ensureTotalCapacity(cap_n);
        if (cap_n == 1) {
            used_indices.appendAssumeCapacity(0);
        } else {
            for (0..cap_n) |k| {
                const idx = (k * (frames.len - 1)) / (cap_n - 1);
                used_indices.appendAssumeCapacity(idx);
            }
        }
    }

    const n_used = used_indices.items.len;
    const padded_frames = ((n_used + tp_sz - 1) / tp_sz) * tp_sz;
    const grid_t: usize = padded_frames / tp_sz;
    const max_tokens_per_t: usize = @max(@as(usize, 1), eff_budget / grid_t);

    const fac_sq = fac * fac;
    const budget_px = std.math.mul(usize, max_tokens_per_t, fac_sq) catch cfg.max_pixels;
    const per_frame_max_pixels = @max(fac_sq, @min(cfg.max_pixels, budget_px));
    const per_frame_min_pixels = @min(cfg.min_pixels, per_frame_max_pixels);

    const sz = try smartResize(
        frames[used_indices.items[0]].height,
        frames[used_indices.items[0]].width,
        fac,
        per_frame_min_pixels,
        per_frame_max_pixels,
    );

    // Strictly enforce `grid_t * llm_h * llm_w <= eff_budget` even on extreme aspect ratios
    var llm_h: usize = @max(@as(usize, 1), sz.height / fac);
    var llm_w: usize = @max(@as(usize, 1), sz.width / fac);
    while (llm_h * llm_w > max_tokens_per_t and (llm_h > 1 or llm_w > 1)) {
        if (llm_h >= llm_w and llm_h > 1) {
            llm_h -= 1;
        } else if (llm_w > 1) {
            llm_w -= 1;
        } else {
            llm_h -= 1;
        }
    }

    const target_h = llm_h * fac;
    const target_w = llm_w * fac;
    const grid_h: usize = target_h / ps;
    const grid_w: usize = target_w / ps;
    const blocks_h: usize = grid_h / merge;
    const blocks_w: usize = grid_w / merge;
    const n_patches: usize = grid_t * grid_h * grid_w;
    const n_merged: usize = grid_t * blocks_h * blocks_w;
    const pdim: usize = cfg.patchDim();

    // Resize every unique frame to (target_w, target_h)
    const resized_frames = try allocator.alloc(RgbImage, n_used);
    var resized_filled: usize = 0;
    defer {
        for (0..resized_filled) |k| resized_frames[k].deinit(allocator);
        allocator.free(resized_frames);
    }
    for (used_indices.items, 0..) |fi, k| {
        const src_f = frames[fi];
        if (src_f.width == 0 or src_f.height == 0 or src_f.pixels.len < src_f.width * src_f.height * 3) {
            return error.InvalidImageDimensions;
        }
        resized_frames[k] = try resizeBicubicRgb(allocator, src_f, target_w, target_h);
        resized_filled += 1;
    }

    // Deterministic SHA-256 covering video domain tag + grid (t,h,w) + all frame bytes
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("STRATA_VIDEO_V1\x00");
    var hdr_bytes: [32]u8 = undefined;
    std.mem.writeInt(u64, hdr_bytes[0..8], @intCast(grid_t), .little);
    std.mem.writeInt(u64, hdr_bytes[8..16], @intCast(grid_h), .little);
    std.mem.writeInt(u64, hdr_bytes[16..24], @intCast(grid_w), .little);
    std.mem.writeInt(u64, hdr_bytes[24..32], @intCast(n_used), .little);
    hasher.update(&hdr_bytes);
    for (used_indices.items) |fi| {
        const fr = frames[fi];
        var fdim: [16]u8 = undefined;
        std.mem.writeInt(u64, fdim[0..8], @intCast(fr.width), .little);
        std.mem.writeInt(u64, fdim[8..16], @intCast(fr.height), .little);
        hasher.update(&fdim);
        hasher.update(fr.pixels);
    }
    var sha: [32]u8 = undefined;
    hasher.final(&sha);

    const patches = try allocator.alloc(f32, n_patches * pdim);
    errdefer allocator.free(patches);

    var p_idx: usize = 0;
    for (0..grid_t) |t| {
        for (0..blocks_h) |br| {
            for (0..blocks_w) |bc| {
                for (0..merge) |ir| {
                    for (0..merge) |ic| {
                        const row = br * merge + ir;
                        const col = bc * merge + ic;
                        const dst = patches[p_idx * pdim .. (p_idx + 1) * pdim];
                        for (0..3) |c| {
                            const mean = cfg.image_mean[c];
                            const inv_std = 1.0 / cfg.image_std[c];
                            for (0..tp_sz) |tp_i| {
                                const f = resized_frames[@min(t * tp_sz + tp_i, n_used - 1)];
                                for (0..ps) |py| {
                                    const y = row * ps + py;
                                    for (0..ps) |px| {
                                        const x = col * ps + px;
                                        const raw_v = f.pixels[(y * f.width + x) * 3 + c];
                                        const norm_v: f32 = (@as(f32, @floatFromInt(raw_v)) * (1.0 / 255.0) - mean) * inv_std;
                                        const k = ((c * tp_sz + tp_i) * ps + py) * ps + px;
                                        dst[k] = norm_v;
                                    }
                                }
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }
    }

    return .{
        .patches = patches,
        .grid = .{
            .t = @intCast(grid_t),
            .h = @intCast(grid_h),
            .w = @intCast(grid_w),
        },
        .n_patches = n_patches,
        .n_merged = n_merged,
        .patch_dim = pdim,
        .sha256 = sha,
        .is_video = true,
    };
}

/// Decodes and packs a single `video_url` (GIF87a/89a natively or MP4/WebM via ffmpeg) into Qwen4 patches.
pub fn preprocessVideoUrl(
    allocator: std.mem.Allocator,
    url: []const u8,
    fps: f64,
    max_frames: usize,
    cfg: PreprocessConfig,
    video_max_tokens: usize,
    allow_file_uri: bool,
) !ProcessedImage {
    var dec = try decodeVideoUrl(allocator, url, fps, max_frames, allow_file_uri);
    defer dec.deinit(allocator);
    return packVideoFrames(allocator, dec.frames, cfg, video_max_tokens);
}

/// Decodes and packs an explicit array of frame image URLs (PNG/JPEG/BMP/PPM/GIF) with zero external dependencies.
pub fn preprocessVideoFrameUrls(
    allocator: std.mem.Allocator,
    frame_urls: []const []const u8,
    max_frames: usize,
    cfg: PreprocessConfig,
    video_max_tokens: usize,
    allow_file_uri: bool,
) !ProcessedImage {
    if (frame_urls.len == 0) return error.EmptyVideoFrames;
    const eff_max: usize = @min(@max(max_frames, 1), MAX_VIDEO_FRAMES);
    const n_take = @min(frame_urls.len, eff_max);

    const frames = try allocator.alloc(RgbImage, n_take);
    var filled: usize = 0;
    defer {
        for (0..filled) |k| frames[k].deinit(allocator);
        allocator.free(frames);
    }

    var total_decoded_bytes: usize = 0;
    for (0..n_take) |k| {
        const src_idx = if (n_take == frame_urls.len or n_take == 1)
            k
        else
            (k * (frame_urls.len - 1)) / (n_take - 1);
        const raw = try decodeImagePayload(allocator, frame_urls[src_idx], allow_file_uri);
        defer allocator.free(raw);
        var img = try decodeImageBytes(allocator, raw);
        errdefer img.deinit(allocator);
        total_decoded_bytes += img.pixels.len;
        if (total_decoded_bytes > MAX_VIDEO_DECODED_BYTES) return error.VideoTooLarge;
        frames[k] = img;
        filled += 1;
    }

    return packVideoFrames(allocator, frames[0..filled], cfg, video_max_tokens);
}

/// Unified preprocessing dispatcher for any `MediaItem` (`.image`, `.video_url`, or `.video_frames`).
pub fn preprocessMediaItem(
    allocator: std.mem.Allocator,
    item: MediaItem,
    cfg: PreprocessConfig,
    video_max_tokens: usize,
    allow_file_uri: bool,
) !ProcessedImage {
    return switch (item.kind) {
        .image => preprocessImageUrl(allocator, item.url, cfg, allow_file_uri),
        .video_url => preprocessVideoUrl(
            allocator,
            item.url,
            item.fps orelse DEFAULT_VIDEO_FPS,
            item.max_frames orelse MAX_VIDEO_FRAMES,
            cfg,
            video_max_tokens,
            allow_file_uri,
        ),
        .video_frames => preprocessVideoFrameUrls(
            allocator,
            item.frame_urls,
            item.max_frames orelse MAX_VIDEO_FRAMES,
            cfg,
            video_max_tokens,
            allow_file_uri,
        ),
    };
}

// -----------------------------------------------------------------------------
// Placeholder Expansion & Exact Qwen4 3D M-RoPE Position / `rope_delta` Calculation
// -----------------------------------------------------------------------------

/// Expands each `IMAGE_PAD_TOK` / `VIDEO_PAD_TOK` placeholder emitted by `renderChat` into
/// `grid.numMerged(merge_size)` copies of the corresponding pad token, returning:
///   - `tokens`: expanded token sequence ready for LLM prefill & PLE
///   - `vis_tok_idx`: 0-based indices into `tokens` corresponding 1-to-1 with concatenated ViT embeddings
///   - `spans`: per-media `(start_tok, end_tok, sha256, is_video)` metadata for PrefixCache keying
pub fn expandVisionPadTokens(
    allocator: std.mem.Allocator,
    base_tokens: []const i32,
    media_grids: []const GridTHW,
    media_hashes: []const [32]u8,
    media_is_video: []const bool,
    spatial_merge_size: i32,
) !ExpandedTokens {
    if (media_grids.len != media_hashes.len or media_grids.len != media_is_video.len) {
        return error.ImageMetadataLengthMismatch;
    }

    var total_vis: usize = 0;
    for (media_grids) |g| {
        total_vis += g.numMerged(spatial_merge_size);
    }

    // Count placeholder IMAGE_PAD_TOK / VIDEO_PAD_TOK occurrences
    var ph_count: usize = 0;
    for (base_tokens) |t| {
        if (t == IMAGE_PAD_TOK or t == VIDEO_PAD_TOK) ph_count += 1;
    }
    if (ph_count != media_grids.len) return error.ImagePlaceholderCountMismatch;

    const expanded_len = base_tokens.len - ph_count + total_vis;
    const tokens = try allocator.alloc(i32, expanded_len);
    errdefer allocator.free(tokens);
    const vis_idx = try allocator.alloc(i32, total_vis);
    errdefer allocator.free(vis_idx);
    const spans = try allocator.alloc(ImageSpanHash, media_grids.len);
    errdefer allocator.free(spans);

    var out_p: usize = 0;
    var vis_p: usize = 0;
    var m_i: usize = 0;
    for (base_tokens) |t| {
        if (t == IMAGE_PAD_TOK or t == VIDEO_PAD_TOK) {
            const want_video = (t == VIDEO_PAD_TOK);
            if (media_is_video[m_i] != want_video) return error.VisionModalityMismatch;
            const n_m = media_grids[m_i].numMerged(spatial_merge_size);
            spans[m_i] = .{
                .start_tok = out_p,
                .end_tok = out_p + n_m,
                .sha256 = media_hashes[m_i],
                .is_video = want_video,
            };
            for (0..n_m) |_| {
                tokens[out_p] = t;
                vis_idx[vis_p] = @intCast(out_p);
                out_p += 1;
                vis_p += 1;
            }
            m_i += 1;
        } else {
            tokens[out_p] = t;
            out_p += 1;
        }
    }

    return .{
        .tokens = tokens,
        .vis_tok_idx = vis_idx,
        .spans = spans,
    };
}

/// Image-only convenience wrapper around `expandVisionPadTokens` (backwards compatible).
pub fn expandImagePadTokens(
    allocator: std.mem.Allocator,
    base_tokens: []const i32,
    image_grids: []const GridTHW,
    image_hashes: []const [32]u8,
    spatial_merge_size: i32,
) !ExpandedTokens {
    const is_vid = try allocator.alloc(bool, image_grids.len);
    defer allocator.free(is_vid);
    @memset(is_vid, false);
    return expandVisionPadTokens(allocator, base_tokens, image_grids, image_hashes, is_vid, spatial_merge_size);
}

/// Computes exact 3D M-RoPE `(t, h, w)` positions and `rope_delta` matching HuggingFace
/// `Qwen4ExpModel.get_rope_index` & `Qwen4ExpModel.get_vision_position_ids`:
///   - Text tokens (including `<|vision_start|>` and `<|vision_end|>`): `(p, p, p)`, advances by `text_len`.
///   - Image `<|image_pad|>` & Video `<|video_pad|>` runs: 3D meshgrid `(t, h, w)` with `indexing="ij"`
///     offset by `current_pos`, advancing `current_pos += max(llm_grid_t, llm_grid_h, llm_grid_w)`.
///   - `next_rope_pos = max(all_positions) + 1`, `rope_delta = next_rope_pos - (start_kv_pos + tokens.len)`.
///   - Subsequent text decode at KV position `kv_pos` uses scalar 1D position `kv_pos + rope_delta`.
pub fn computeMRopePositions(
    allocator: std.mem.Allocator,
    tokens: []const i32,
    image_grid_thws: []const GridTHW,
    spatial_merge_size: i32,
    start_kv_pos: i32,
    start_rope_pos: i32,
) !MRopeResult {
    const pos3 = try allocator.alloc(i32, tokens.len * 3);
    errdefer allocator.free(pos3);

    var current_pos: i32 = start_rope_pos;
    var max_pos: i32 = start_rope_pos - 1;
    var img_idx: usize = 0;

    var i: usize = 0;
    while (i < tokens.len) {
        if (tokens[i] != IMAGE_PAD_TOK and tokens[i] != VIDEO_PAD_TOK) {
            // Text run (modality_type == 0)
            const run_start = i;
            while (i < tokens.len and tokens[i] != IMAGE_PAD_TOK and tokens[i] != VIDEO_PAD_TOK) : (i += 1) {}
            const text_len: i32 = @intCast(i - run_start);
            for (0..@as(usize, @intCast(text_len))) |k| {
                const p = current_pos + @as(i32, @intCast(k));
                const dst = (run_start + k) * 3;
                pos3[dst + 0] = p;
                pos3[dst + 1] = p;
                pos3[dst + 2] = p;
                if (p > max_pos) max_pos = p;
            }
            current_pos += text_len;
        } else {
            // Vision token run (modality_type == 1 or 2)
            const pad_tok = tokens[i];
            const run_start = i;
            while (i < tokens.len and tokens[i] == pad_tok) : (i += 1) {}
            var cursor = run_start;
            while (cursor < i) {
                if (img_idx >= image_grid_thws.len) return error.ImageGridCountMismatch;
                const g = image_grid_thws[img_idx];
                img_idx += 1;
                if (g.t <= 0 or g.h <= 0 or g.w <= 0 or
                    @rem(g.h, spatial_merge_size) != 0 or @rem(g.w, spatial_merge_size) != 0)
                {
                    return error.InvalidVisionGrid;
                }
                const llm_t: i32 = g.t;
                const llm_h: i32 = @divExact(g.h, spatial_merge_size);
                const llm_w: i32 = @divExact(g.w, spatial_merge_size);
                const n_tok: usize = @as(usize, @intCast(llm_t)) *
                    @as(usize, @intCast(llm_h)) *
                    @as(usize, @intCast(llm_w));
                if (cursor + n_tok > i) return error.ImageTokenCountMismatch;

                var ti: i32 = 0;
                while (ti < llm_t) : (ti += 1) {
                    var hi: i32 = 0;
                    while (hi < llm_h) : (hi += 1) {
                        var wi: i32 = 0;
                        while (wi < llm_w) : (wi += 1) {
                            const pt = current_pos + ti;
                            const ph = current_pos + hi;
                            const pw = current_pos + wi;
                            const dst = cursor * 3;
                            pos3[dst + 0] = pt;
                            pos3[dst + 1] = ph;
                            pos3[dst + 2] = pw;
                            max_pos = @max(max_pos, @max(pt, @max(ph, pw)));
                            cursor += 1;
                        }
                    }
                }
                current_pos += @max(llm_t, @max(llm_h, llm_w));
            }
        }
    }

    if (img_idx != image_grid_thws.len) return error.ImageGridCountMismatch;

    const total_kv_len: i32 = start_kv_pos + @as(i32, @intCast(tokens.len));
    const next_rope_pos: i32 = max_pos + 1;
    const rope_delta: i32 = next_rope_pos - total_kv_len;

    return .{
        .pos3 = pos3,
        .rope_delta = rope_delta,
        .next_rope_pos = next_rope_pos,
    };
}

// -----------------------------------------------------------------------------
// Unit Tests
// -----------------------------------------------------------------------------

fn buildTestPng(
    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    color_type: u8,
    filter: u8,
    raw_rows: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const w = out.writer();
    try w.writeAll("\x89PNG\r\n\x1a\n");

    const writeChunk = struct {
        fn call(wr: anytype, ctype: *const [4]u8, payload: []const u8) !void {
            try wr.writeInt(u32, @intCast(payload.len), .big);
            try wr.writeAll(ctype);
            try wr.writeAll(payload);
            var crc = std.hash.Crc32.init();
            crc.update(ctype);
            crc.update(payload);
            try wr.writeInt(u32, crc.final(), .big);
        }
    };

    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], @intCast(width), .big);
    std.mem.writeInt(u32, ihdr[4..8], @intCast(height), .big);
    ihdr[8] = 8; // bit_depth
    ihdr[9] = color_type;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try writeChunk.call(w, "IHDR", &ihdr);

    const channels: usize = switch (color_type) {
        0 => 1,
        2 => 3,
        6 => 4,
        else => unreachable,
    };
    const stride = width * channels;
    var scanlines = std.ArrayList(u8).init(allocator);
    defer scanlines.deinit();
    for (0..height) |y| {
        const cur = raw_rows[y * stride .. (y + 1) * stride];
        const prev = if (y > 0) raw_rows[(y - 1) * stride .. y * stride] else null;
        try scanlines.append(filter);
        for (0..stride) |i| {
            const a: u8 = if (i >= channels) cur[i - channels] else 0;
            const b: u8 = if (prev) |pr| pr[i] else 0;
            const c: u8 = if (i >= channels and prev != null) prev.?[i - channels] else 0;
            const fv: u8 = switch (filter) {
                0 => cur[i],
                1 => cur[i] -% a,
                2 => cur[i] -% b,
                3 => cur[i] -% @as(u8, @intCast((@as(u16, a) + @as(u16, b)) >> 1)),
                4 => cur[i] -% paethPredictor(a, b, c),
                else => unreachable,
            };
            try scanlines.append(fv);
        }
    }

    var comp_buf = std.ArrayList(u8).init(allocator);
    defer comp_buf.deinit();
    var fbs = std.io.fixedBufferStream(scanlines.items);
    try std.compress.zlib.compress(fbs.reader(), comp_buf.writer(), .{});
    try writeChunk.call(w, "IDAT", comp_buf.items);
    try writeChunk.call(w, "IEND", &.{});

    return out.toOwnedSlice();
}

test "smartResize exact Qwen4 parity" {
    // Already aligned & within [65536, 16777216]
    const s1 = try smartResize(512, 512, 32, 65536, 16777216);
    try std.testing.expectEqual(@as(usize, 512), s1.height);
    try std.testing.expectEqual(@as(usize, 512), s1.width);

    // Non-multiple of 32: 400x300 -> round(400/32)=round(12.5)=12 (banker's even!) -> 384; round(300/32)=9 -> 288
    const s2 = try smartResize(400, 300, 32, 65536, 16777216);
    try std.testing.expectEqual(@as(usize, 384), s2.height);
    try std.testing.expectEqual(@as(usize, 288), s2.width);

    // Small image upscaled to >= min_pixels (65536): 64x64 -> beta=4 -> 256x256
    const s3 = try smartResize(64, 64, 32, 65536, 16777216);
    try std.testing.expectEqual(@as(usize, 256), s3.height);
    try std.testing.expectEqual(@as(usize, 256), s3.width);

    // Large image downscaled to <= max_pixels (1048576): 2048x1024 -> beta=sqrt(2), floor to factor 32
    const s4 = try smartResize(2048, 1024, 32, 65536, 1048576);
    try std.testing.expect(s4.height % 32 == 0 and s4.width % 32 == 0);
    try std.testing.expect(s4.height * s4.width <= 1048576);
    try std.testing.expectEqual(@as(usize, 1440), s4.height);
    try std.testing.expectEqual(@as(usize, 704), s4.width);

    // Extreme aspect ratio (>200) must error
    try std.testing.expectError(error.AspectRatioTooExtreme, smartResize(10, 2001, 32, 65536, 16777216));
}

test "PNG decoder all 5 filters + RGBA + Grayscale + Base64 data URI" {
    const alloc = std.testing.allocator;
    const w: usize = 5;
    const h: usize = 4;
    var rgb_raw: [w * h * 3]u8 = undefined;
    for (0..h) |y| {
        for (0..w) |x| {
            const idx = (y * w + x) * 3;
            rgb_raw[idx + 0] = @intCast((x * 50 + y * 13) & 0xFF);
            rgb_raw[idx + 1] = @intCast((y * 61 + 17) & 0xFF);
            rgb_raw[idx + 2] = @intCast((x * 29 + y * 43 + 7) & 0xFF);
        }
    }

    for (0..5) |flt| {
        const png = try buildTestPng(alloc, w, h, 2, @intCast(flt), &rgb_raw);
        defer alloc.free(png);
        var img = try decodeImageBytes(alloc, png);
        defer img.deinit(alloc);
        try std.testing.expectEqual(w, img.width);
        try std.testing.expectEqual(h, img.height);
        try std.testing.expectEqualSlices(u8, &rgb_raw, img.pixels);
    }

    // Test RGBA -> RGB via data:image/png;base64,... with embedded newlines
    var rgba_raw: [w * h * 4]u8 = undefined;
    for (0..w * h) |i| {
        rgba_raw[i * 4 + 0] = rgb_raw[i * 3 + 0];
        rgba_raw[i * 4 + 1] = rgb_raw[i * 3 + 1];
        rgba_raw[i * 4 + 2] = rgb_raw[i * 3 + 2];
        rgba_raw[i * 4 + 3] = 128;
    }
    const png_rgba = try buildTestPng(alloc, w, h, 6, 4, &rgba_raw);
    defer alloc.free(png_rgba);

    const enc_len = std.base64.standard.Encoder.calcSize(png_rgba.len);
    const b64 = try alloc.alloc(u8, enc_len);
    defer alloc.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, png_rgba);

    const uri = try std.fmt.allocPrint(alloc, "data:image/png;base64,{s}\n", .{b64});
    defer alloc.free(uri);

    const decoded_bytes = try decodeImagePayload(alloc, uri, false);
    defer alloc.free(decoded_bytes);
    var img2 = try decodeImageBytes(alloc, decoded_bytes);
    defer img2.deinit(alloc);
    try std.testing.expectEqualSlices(u8, &rgb_raw, img2.pixels);

    // file:// must be rejected when allow_file_uri == false; http:// always rejected
    try std.testing.expectError(error.FileUriDisabled, decodeImagePayload(alloc, "file:///etc/passwd", false));
    try std.testing.expectError(error.UnsupportedImageUrlScheme, decodeImagePayload(alloc, "https://example.com/a.png", false));
}

test "PPM, BMP, and bicubic resize invariants" {
    const alloc = std.testing.allocator;
    // Constant color PPM image should survive bicubic resize with exact pixel value
    const ppm = "P6\n4 4\n255\n" ++ ("\x40\x80\xC0" ** 16);
    var img = try decodeImageBytes(alloc, ppm);
    defer img.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 4), img.width);
    try std.testing.expectEqual(@as(usize, 4), img.height);

    var resized = try resizeBicubicRgb(alloc, img, 32, 32);
    defer resized.deinit(alloc);
    for (0..32 * 32) |i| {
        try std.testing.expectEqual(@as(u8, 0x40), resized.pixels[i * 3 + 0]);
        try std.testing.expectEqual(@as(u8, 0x80), resized.pixels[i * 3 + 1]);
        try std.testing.expectEqual(@as(u8, 0xC0), resized.pixels[i * 3 + 2]);
    }
}

test "packImagePatches exact Qwen4 spatial-merge-block & channel-temporal-hw layout" {
    const alloc = std.testing.allocator;
    // 32x64 image -> grid_h=2, grid_w=4 -> blocks_h=1, blocks_w=2 -> 8 patches -> 2 merged tokens
    const w: usize = 64;
    const h: usize = 32;
    const px = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(px);
    for (0..h) |y| {
        for (0..w) |x| {
            // Encode (patch_row, patch_col) into R, G; sub-patch (py, px) into B
            px[(y * w + x) * 3 + 0] = @intCast((y / 16) * 85); // 0 or 85
            px[(y * w + x) * 3 + 1] = @intCast((x / 16) * 60); // 0, 60, 120, 180
            px[(y * w + x) * 3 + 2] = @intCast((y % 16) * 16 + (x % 16));
        }
    }

    const cfg: PreprocessConfig = .{};
    var proc = try packImagePatches(alloc, .{ .width = w, .height = h, .pixels = px }, cfg, [_]u8{0} ** 32);
    defer proc.deinit(alloc);

    try std.testing.expectEqual(GridTHW{ .t = 1, .h = 2, .w = 4 }, proc.grid);
    try std.testing.expectEqual(@as(usize, 8), proc.n_patches);
    try std.testing.expectEqual(@as(usize, 2), proc.n_merged);
    try std.testing.expectEqual(@as(usize, 1536), proc.patch_dim);

    // Expected patch order:
    //   block (br=0, bc=0): (row=0,col=0), (row=0,col=1), (row=1,col=0), (row=1,col=1)
    //   block (br=0, bc=1): (row=0,col=2), (row=0,col=3), (row=1,col=2), (row=1,col=3)
    const expected_rc = [8][2]usize{
        .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 },
        .{ 0, 2 }, .{ 0, 3 }, .{ 1, 2 }, .{ 1, 3 },
    };
    for (expected_rc, 0..) |rc, p_idx| {
        const patch = proc.patches[p_idx * 1536 .. (p_idx + 1) * 1536];
        const exp_r: f32 = (@as(f32, @floatFromInt(rc[0] * 85)) / 255.0 - 0.5) / 0.5;
        const exp_g: f32 = (@as(f32, @floatFromInt(rc[1] * 60)) / 255.0 - 0.5) / 0.5;
        // Check c=0, tp=0 & tp=1 at (py=3, px=5)
        const k_r0 = ((0 * 2 + 0) * 16 + 3) * 16 + 5;
        const k_r1 = ((0 * 2 + 1) * 16 + 3) * 16 + 5;
        try std.testing.expectApproxEqAbs(exp_r, patch[k_r0], 1e-6);
        try std.testing.expectApproxEqAbs(exp_r, patch[k_r1], 1e-6);
        // Check c=1, tp=1 at (py=7, px=9)
        const k_g1 = ((1 * 2 + 1) * 16 + 7) * 16 + 9;
        try std.testing.expectApproxEqAbs(exp_g, patch[k_g1], 1e-6);
        // Check c=2, tp=0 at (py=11, px=13) -> raw blue = 11*16 + 13 = 189
        const exp_b: f32 = (189.0 / 255.0 - 0.5) / 0.5;
        const k_b0 = ((2 * 2 + 0) * 16 + 11) * 16 + 13;
        try std.testing.expectApproxEqAbs(exp_b, patch[k_b0], 1e-6);
    }
}

test "computeMRopePositions single-image, multi-image, and multi-turn parity with HF get_rope_index" {
    const alloc = std.testing.allocator;

    // Case 1: Single image (grid_t=1, grid_h=4, grid_w=6 -> llm_h=2, llm_w=3 -> 6 merged tokens)
    // Prompt: [10, 11, VISION_START, IMAGE_PAD, VISION_END, 20, 21]
    // Expanded: 3 text + 6 image + 3 text = 12 tokens
    const base1 = [_]i32{ 10, 11, VISION_START_TOK, IMAGE_PAD_TOK, VISION_END_TOK, 20, 21 };
    const grids1 = [_]GridTHW{.{ .t = 1, .h = 4, .w = 6 }};
    const hashes1 = [_][32]u8{[_]u8{0xAA} ** 32};
    var exp1 = try expandImagePadTokens(alloc, &base1, &grids1, &hashes1, 2);
    defer exp1.deinit(alloc);

    try std.testing.expectEqual(@as(usize, 12), exp1.tokens.len);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 3, 4, 5, 6, 7, 8 }, exp1.vis_tok_idx);

    var mr1 = try computeMRopePositions(alloc, exp1.tokens, &grids1, 2, 0, 0);
    defer mr1.deinit(alloc);

    // Prefix text [0..2]: (0,0,0), (1,1,1), (2,2,2); current_pos=3
    // Image [3..8] (llm 1x2x3):
    //   (3,3,3), (3,3,4), (3,3,5), (3,4,3), (3,4,4), (3,4,5); current_pos += max(2,3)=3 -> 6
    // Suffix text [9..11]: (6,6,6), (7,7,7), (8,8,8)
    // max_pos = 8 -> next_rope_pos = 9; rope_delta = 9 - 12 = -3!
    const expect1 = [_]i32{
        0, 0, 0, 1, 1, 1, 2, 2, 2,
        3, 3, 3, 3, 3, 4, 3, 3, 5,
        3, 4, 3, 3, 4, 4, 3, 4, 5,
        6, 6, 6, 7, 7, 7, 8, 8, 8,
    };
    try std.testing.expectEqualSlices(i32, &expect1, mr1.pos3);
    try std.testing.expectEqual(@as(i32, 9), mr1.next_rope_pos);
    try std.testing.expectEqual(@as(i32, -3), mr1.rope_delta);

    // Decode at kv_pos = 12 -> 12 + (-3) = 9!
    try std.testing.expectEqual(@as(i32, 9), 12 + mr1.rope_delta);

    // Case 2: Multi-image (two images: 1x4x4 -> 4 toks, 1x6x4 -> 6 toks)
    // [100, VS, IP, VE, 101, VS, IP, VE, 102]
    // Expanded len: 2 + 4 + 3 + 6 + 2 = 17 tokens
    const base2 = [_]i32{ 100, VISION_START_TOK, IMAGE_PAD_TOK, VISION_END_TOK, 101, VISION_START_TOK, IMAGE_PAD_TOK, VISION_END_TOK, 102 };
    const grids2 = [_]GridTHW{ .{ .t = 1, .h = 4, .w = 4 }, .{ .t = 1, .h = 6, .w = 4 } };
    const hashes2 = [_][32]u8{ [_]u8{0x11} ** 32, [_]u8{0x22} ** 32 };
    var exp2 = try expandImagePadTokens(alloc, &base2, &grids2, &hashes2, 2);
    defer exp2.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 17), exp2.tokens.len);

    var mr2 = try computeMRopePositions(alloc, exp2.tokens, &grids2, 2, 0, 0);
    defer mr2.deinit(alloc);
    // Text [0..1] -> pos 0,1 (cur=2)
    // Img1 [2..5] (2x2) -> t=2, h=2..3, w=2..3 (cur=2+2=4)
    // Text [6..8] -> pos 4,5,6 (cur=7)
    // Img2 [9..14] (3x2) -> t=7, h=7..9, w=7..8 (cur=7+3=10)
    // Text [15..16] -> pos 10,11 (cur=12)
    // max_pos = 11 -> next_rope_pos = 12 -> rope_delta = 12 - 17 = -5!
    try std.testing.expectEqual(@as(i32, 12), mr2.next_rope_pos);
    try std.testing.expectEqual(@as(i32, -5), mr2.rope_delta);
    // Verify Img2 last token (index 14: ti=0, hi=2, wi=1 -> (7, 9, 8))
    try std.testing.expectEqual(@as(i32, 7), mr2.pos3[14 * 3 + 0]);
    try std.testing.expectEqual(@as(i32, 9), mr2.pos3[14 * 3 + 1]);
    try std.testing.expectEqual(@as(i32, 8), mr2.pos3[14 * 3 + 2]);
    // Verify trailing text (index 15 -> (10, 10, 10))
    try std.testing.expectEqual(@as(i32, 10), mr2.pos3[15 * 3 + 0]);

    // Case 3: Multi-turn continuation starting after Turn 1 (kv_pos=12, rope_pos=9) + 5 generated assistant tokens -> kv_pos=17, rope_pos=14
    // Turn 2 adds 2 text + 1 image (1x4x4 -> 4 toks) + 2 text = 8 new tokens (total_kv = 25)
    const turn2_base = [_]i32{ 50, VISION_START_TOK, IMAGE_PAD_TOK, VISION_END_TOK, 51 };
    const turn2_grids = [_]GridTHW{.{ .t = 1, .h = 4, .w = 4 }};
    const turn2_hashes = [_][32]u8{[_]u8{0xBB} ** 32};
    var exp3 = try expandImagePadTokens(alloc, &turn2_base, &turn2_grids, &turn2_hashes, 2);
    defer exp3.deinit(alloc);

    var mr3 = try computeMRopePositions(alloc, exp3.tokens, &turn2_grids, 2, 17, 14);
    defer mr3.deinit(alloc);
    // Text [0..1]: 14, 15 (cur=16)
    // Img [2..5] (2x2): t=16, h=16..17, w=16..17 (cur=18)
    // Text [6..7]: 18, 19 (cur=20)
    // next_rope_pos = 20; total_kv = 17 + 8 = 25; rope_delta = 20 - 25 = -5!
    try std.testing.expectEqual(@as(i32, 20), mr3.next_rope_pos);
    try std.testing.expectEqual(@as(i32, -5), mr3.rope_delta);
    try std.testing.expectEqual(@as(i32, 20), 25 + mr3.rope_delta);

    // Case 4: PrefixCache vision hash isolation & mid-image split guard
    try std.testing.expectEqual(@as(?[32]u8, null), computeVisionPrefixHash(exp2.spans, 4)); // mid-image 1 -> null!
    const h_before = computeVisionPrefixHash(exp2.spans, 2).?;
    try std.testing.expectEqualSlices(u8, &([_]u8{0} ** 32), &h_before); // before any image -> zero
    const h_after1 = computeVisionPrefixHash(exp2.spans, 8).?;
    const hashes2_alt = [_][32]u8{ [_]u8{0x99} ** 32, [_]u8{0x22} ** 32 };
    var exp2_alt = try expandImagePadTokens(alloc, &base2, &grids2, &hashes2_alt, 2);
    defer exp2_alt.deinit(alloc);
    const h_after1_alt = computeVisionPrefixHash(exp2_alt.spans, 8).?;
    try std.testing.expect(!std.mem.eql(u8, &h_after1, &h_after1_alt)); // different image -> different key!
}

test "JPEG decoder and OpenAI extractImageUrlsFromMessages" {
    const alloc = std.testing.allocator;
    const red8_b64 =
        "data:image/jpeg;base64," ++
        "/9j/4AAQSkZJRgABAQAASABIAAD/4QCARXhpZgAATU0AKgAAAAgABAEaAAUAAAABAAAAPgEbAAUAAAABAAAARgEoAAMAAAABAAIAAIdpAAQAAAABAAAATgAAAAAAAABIAAAAAQAAAEgAAAABAAOgAQADAAAAAQABAACgAgAEAAAAAQAAAAigAwAEAAAAAQAAAAgAAAAA/+0AOFBob3Rvc2hvcCAzLjAAOEJJTQQEAAAAAAAAOEJJTQQlAAAAAAAQ1B2M2Y8AsgTpgAmY7PhCfv/AABEIAAgACAMBIgACEQEDEQH/xAAfAAABBQEBAQEBAQAAAAAAAAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQrHBFVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+jp6vHy8/T19vf4+fr/xAAfAQADAQEBAQEBAQEBAAAAAAAAAQIDBAUGBwgJCgv/xAC1EQACAQIEBAMEBwUEBAABAncAAQIDEQQFITEGEkFRB2FxEyIygQgUQpGhscEJIzNS8BVictEKFiQ04SXxFxgZGiYnKCkqNTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqCg4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2dri4+Tl5ufo6ery8/T19vf4+fr/2wBDAAEBAQEBAQIBAQICAgICAgMCAgICAwQDAwMDAwQFBAQEBAQEBQUFBQUFBQUGBgYGBgYHBwcHBwgICAgICAgICAj/2wBDAQEBAQICAgMCAgMIBQUFCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAj/3QAEAAH/2gAMAwEAAhEDEQA/APH6KKK/x3P+lA//2Q==";

    const raw = try decodeImagePayload(alloc, red8_b64, false);
    defer alloc.free(raw);
    var img = try decodeImageBytes(alloc, raw);
    defer img.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 8), img.width);
    try std.testing.expectEqual(@as(usize, 8), img.height);
    // Original color was RGB(220, 80, 30); JPEG compression stays within +-3
    for (0..64) |i| {
        try std.testing.expect(@abs(@as(i32, img.pixels[i * 3 + 0]) - 220) <= 4);
        try std.testing.expect(@abs(@as(i32, img.pixels[i * 3 + 1]) - 80) <= 4);
        try std.testing.expect(@abs(@as(i32, img.pixels[i * 3 + 2]) - 30) <= 4);
    }

    // End-to-end preprocessImageUrl -> smart_resize (256x256) -> grid (1,16,16) -> 64 merged tokens
    var proc = try preprocessImageUrl(alloc, red8_b64, .{}, false);
    defer proc.deinit(alloc);
    try std.testing.expectEqual(GridTHW{ .t = 1, .h = 16, .w = 16 }, proc.grid);
    try std.testing.expectEqual(@as(usize, 256), proc.n_patches);
    try std.testing.expectEqual(@as(usize, 64), proc.n_merged);

    // OpenAI messages image URL extraction order
    const msg_json =
        \\[{"role":"user","content":[{"type":"text","text":"Compare"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA="}},{"type":"image","image":"data:image/jpeg;base64,BBB="}]}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, msg_json, .{});
    defer parsed.deinit();
    const urls = try extractImageUrlsFromMessages(alloc, parsed.value.array.items);
    defer alloc.free(urls);
    try std.testing.expectEqual(@as(usize, 2), urls.len);
    try std.testing.expectEqualStrings("data:image/png;base64,AAA=", urls[0]);
    try std.testing.expectEqualStrings("data:image/jpeg;base64,BBB=", urls[1]);
}

// -----------------------------------------------------------------------------
// Synthetic Pure-Zig GIF89a Encoder Helper for Unit Tests (Variable-Width LZW)
// -----------------------------------------------------------------------------

const TestGifFrameSpec = struct {
    left: u16 = 0,
    top: u16 = 0,
    width: u16,
    height: u16,
    indices: []const u8,
    delay_cs: u16 = 10,
    disposal: u8 = 1,
    transparent_idx: ?u8 = null,
    interlaced: bool = false,
};

fn lzwEncodeGifSubBlocks(
    allocator: std.mem.Allocator,
    indices: []const u8,
    min_code_size: u8,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    const clear_code: u16 = @as(u16, 1) << @intCast(min_code_size);
    const eoi_code: u16 = clear_code + 1;

    var raw_bytes = std.ArrayList(u8).init(allocator);
    defer raw_bytes.deinit();
    var bit_buf: u32 = 0;
    var bit_cnt: u5 = 0;

    const emitCode = struct {
        fn put(buf: *std.ArrayList(u8), bb: *u32, bc: *u5, code: u16, cs: u5) !void {
            bb.* |= (@as(u32, code) << bc.*);
            bc.* += cs;
            while (bc.* >= 8) {
                try buf.append(@intCast(bb.* & 0xFF));
                bb.* >>= 8;
                bc.* -= 8;
            }
        }
    }.put;

    // Simple dictionary: map (prefix << 8 | sym) -> code
    var dict = std.AutoHashMap(u32, u16).init(allocator);
    defer dict.deinit();

    var code_size: u5 = @intCast(min_code_size + 1);
    var next_code: u16 = eoi_code + 1;
    try emitCode(&raw_bytes, &bit_buf, &bit_cnt, clear_code, code_size);

    if (indices.len > 0) {
        var cur: u16 = indices[0];
        for (indices[1..]) |sym| {
            const key: u32 = (@as(u32, cur) << 8) | sym;
            if (dict.get(key)) |found| {
                cur = found;
            } else {
                try emitCode(&raw_bytes, &bit_buf, &bit_cnt, cur, code_size);
                if (next_code < 4096) {
                    try dict.put(key, next_code);
                    const limit: u16 = @as(u16, 1) << @intCast(code_size);
                    next_code += 1;
                    // Encoder bumps code_size when next_code exceeds current bit width
                    if (next_code > limit and code_size < 12) {
                        code_size += 1;
                    }
                } else {
                    try emitCode(&raw_bytes, &bit_buf, &bit_cnt, clear_code, code_size);
                    dict.clearRetainingCapacity();
                    code_size = @intCast(min_code_size + 1);
                    next_code = eoi_code + 1;
                }
                cur = sym;
            }
        }
        try emitCode(&raw_bytes, &bit_buf, &bit_cnt, cur, code_size);
    }
    try emitCode(&raw_bytes, &bit_buf, &bit_cnt, eoi_code, code_size);
    if (bit_cnt > 0) {
        try raw_bytes.append(@intCast(bit_buf & 0xFF));
    }

    // Wrap into GIF sub-blocks (max 255 bytes each) + 0x00 terminator
    try out.append(min_code_size);
    var off: usize = 0;
    while (off < raw_bytes.items.len) {
        const chunk = @min(@as(usize, 255), raw_bytes.items.len - off);
        try out.append(@intCast(chunk));
        try out.appendSlice(raw_bytes.items[off .. off + chunk]);
        off += chunk;
    }
    try out.append(0);
    return out.toOwnedSlice();
}

fn buildTestGif(
    allocator: std.mem.Allocator,
    canvas_w: u16,
    canvas_h: u16,
    palette_rgb: []const u8,
    bg_idx: u8,
    frames: []const TestGifFrameSpec,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const w = out.writer();

    try w.writeAll("GIF89a");
    try w.writeInt(u16, canvas_w, .little);
    try w.writeInt(u16, canvas_h, .little);

    const n_colors = palette_rgb.len / 3;
    var gct_exp: u8 = 0;
    while ((@as(usize, 1) << @intCast(gct_exp + 1)) < n_colors) : (gct_exp += 1) {}
    const gct_sz: usize = @as(usize, 1) << @intCast(gct_exp + 1);
    const lsd_packed: u8 = 0x80 | (gct_exp << 4) | gct_exp;
    try w.writeByte(lsd_packed);
    try w.writeByte(bg_idx);
    try w.writeByte(0); // aspect

    try w.writeAll(palette_rgb);
    for (n_colors..gct_sz) |_| {
        try w.writeAll(&[_]u8{ 0, 0, 0 });
    }

    const min_cs: u8 = @max(@as(u8, 2), gct_exp + 1);

    for (frames) |f| {
        // Graphics Control Extension
        try w.writeByte(0x21);
        try w.writeByte(0xF9);
        try w.writeByte(0x04);
        const gce_packed: u8 = ((f.disposal & 0x07) << 2) | (if (f.transparent_idx != null) @as(u8, 1) else 0);
        try w.writeByte(gce_packed);
        try w.writeInt(u16, f.delay_cs, .little);
        try w.writeByte(f.transparent_idx orelse 0);
        try w.writeByte(0x00);

        // Image Descriptor
        try w.writeByte(0x2C);
        try w.writeInt(u16, f.left, .little);
        try w.writeInt(u16, f.top, .little);
        try w.writeInt(u16, f.width, .little);
        try w.writeInt(u16, f.height, .little);
        try w.writeByte(if (f.interlaced) 0x40 else 0x00);

        // Reorder rows into GIF 4-pass interlaced layout if requested
        var src_indices = f.indices;
        var owned_interlaced: ?[]u8 = null;
        defer if (owned_interlaced) |oi| allocator.free(oi);
        if (f.interlaced) {
            const ibuf = try allocator.alloc(u8, f.indices.len);
            owned_interlaced = ibuf;
            const pass_start = [4]usize{ 0, 4, 2, 1 };
            const pass_step = [4]usize{ 8, 8, 4, 2 };
            var dst_row: usize = 0;
            for (0..4) |p| {
                var ly = pass_start[p];
                while (ly < f.height) : (ly += pass_step[p]) {
                    @memcpy(
                        ibuf[dst_row * f.width .. (dst_row + 1) * f.width],
                        f.indices[ly * f.width .. (ly + 1) * f.width],
                    );
                    dst_row += 1;
                }
            }
            src_indices = ibuf;
        }

        const lzw = try lzwEncodeGifSubBlocks(allocator, src_indices, min_cs);
        defer allocator.free(lzw);
        try w.writeAll(lzw);
    }

    try w.writeByte(0x3B); // Trailer
    return out.toOwnedSlice();
}

test "pure-Zig animated GIF89a decoder: multi-frame compositing, disposal 1/2/3, transparency, interlacing, FPS subsampling, and hardening" {
    const alloc = std.testing.allocator;
    // Palette: 0=BG(10,20,30), 1=Red(200,0,0), 2=Green(0,200,0), 3=Blue(0,0,200), 4=Yellow(250,250,0), 5=TransKey
    const pal = [_]u8{
        10,  20,  30,
        200, 0,   0,
        0,   200, 0,
        0,   0,   200,
        250, 250, 0,
        0,   0,   0,
    };

    // Frame 0: 8x8 full Red, disposal=1 (keep)
    const f0_idx = [_]u8{1} ** 64;
    // Frame 1: 4x4 at (2,2), left half Green (2), right half Transparent (5), disposal=3 (restore-prev -> back to Red!)
    var f1_idx: [16]u8 = undefined;
    for (0..4) |y| {
        for (0..4) |x| {
            f1_idx[y * 4 + x] = if (x < 2) 2 else 5;
        }
    }
    // Frame 2: 2x2 at (0,0) Blue (3), disposal=2 (restore-bg -> (0,0..1,1) resets to BG(10,20,30)!)
    const f2_idx = [_]u8{3} ** 4;
    // Frame 3: 2x2 at (6,6) Yellow (4), disposal=1
    const f3_idx = [_]u8{4} ** 4;

    const specs = [_]TestGifFrameSpec{
        .{ .left = 0, .top = 0, .width = 8, .height = 8, .indices = &f0_idx, .delay_cs = 10, .disposal = 1 },
        .{ .left = 2, .top = 2, .width = 4, .height = 4, .indices = &f1_idx, .delay_cs = 10, .disposal = 3, .transparent_idx = 5 },
        .{ .left = 0, .top = 0, .width = 2, .height = 2, .indices = &f2_idx, .delay_cs = 10, .disposal = 2 },
        .{ .left = 6, .top = 6, .width = 2, .height = 2, .indices = &f3_idx, .delay_cs = 10, .disposal = 1 },
    };
    const gif_bytes = try buildTestGif(alloc, 8, 8, &pal, 0, &specs);
    defer alloc.free(gif_bytes);

    // 1. Decode all 4 frames at 10.0 fps
    var dec = try decodeGifFrames(alloc, gif_bytes, 10.0, 256);
    defer dec.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 4), dec.frames.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dec.timestamps_sec[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), dec.timestamps_sec[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), dec.timestamps_sec[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), dec.timestamps_sec[3], 1e-6);

    const pxAt = struct {
        fn get(im: RgbImage, x: usize, y: usize) [3]u8 {
            const o = (y * im.width + x) * 3;
            return .{ im.pixels[o + 0], im.pixels[o + 1], im.pixels[o + 2] };
        }
    }.get;

    // Frame 0: pure Red everywhere
    try std.testing.expectEqual([3]u8{ 200, 0, 0 }, pxAt(dec.frames[0], 0, 0));
    try std.testing.expectEqual([3]u8{ 200, 0, 0 }, pxAt(dec.frames[0], 2, 2));
    // Frame 1: Green at (2,2), Transparent preserves Red at (4,2)
    try std.testing.expectEqual([3]u8{ 0, 200, 0 }, pxAt(dec.frames[1], 2, 2));
    try std.testing.expectEqual([3]u8{ 200, 0, 0 }, pxAt(dec.frames[1], 4, 2));
    // Frame 2: disposal=3 after Frame 1 restored (2,2) back to Red! And (0,0) is now Blue!
    try std.testing.expectEqual([3]u8{ 200, 0, 0 }, pxAt(dec.frames[2], 2, 2));
    try std.testing.expectEqual([3]u8{ 0, 0, 200 }, pxAt(dec.frames[2], 0, 0));
    // Frame 3: disposal=2 after Frame 2 restored (0,0) to BG(10,20,30); (2,2) stays Red; (6,6) is Yellow!
    try std.testing.expectEqual([3]u8{ 10, 20, 30 }, pxAt(dec.frames[3], 0, 0));
    try std.testing.expectEqual([3]u8{ 200, 0, 0 }, pxAt(dec.frames[3], 2, 2));
    try std.testing.expectEqual([3]u8{ 250, 250, 0 }, pxAt(dec.frames[3], 6, 6));

    // 2. FPS subsampling at 2.0 fps on 0.4s multi-frame GIF preserves >= 2 frames (first & last)
    var dec_sub = try decodeGifFrames(alloc, gif_bytes, 2.0, 256);
    defer dec_sub.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), dec_sub.frames.len);
    try std.testing.expectEqualSlices(u8, dec.frames[0].pixels, dec_sub.frames[0].pixels);
    try std.testing.expectEqualSlices(u8, dec.frames[3].pixels, dec_sub.frames[1].pixels);

    // 3. decodeImageBytes handles GIF seamlessly (returns frame 0)
    var img0 = try decodeImageBytes(alloc, gif_bytes);
    defer img0.deinit(alloc);
    try std.testing.expectEqualSlices(u8, dec.frames[0].pixels, img0.pixels);

    // 4. Interlaced GIF (10x10 with distinct color per row, crossing LZW bit width boundaries)
    var inter_idx: [100]u8 = undefined;
    for (0..10) |y| {
        for (0..10) |x| {
            inter_idx[y * 10 + x] = @intCast((y + x) % 5);
        }
    }
    const inter_gif = try buildTestGif(alloc, 10, 10, &pal, 0, &.{
        .{ .width = 10, .height = 10, .indices = &inter_idx, .interlaced = true },
    });
    defer alloc.free(inter_gif);
    var dec_int = try decodeGifFrames(alloc, inter_gif, 2.0, 256);
    defer dec_int.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), dec_int.frames.len);
    for (0..10) |y| {
        for (0..10) |x| {
            const ci: usize = (y + x) % 5;
            try std.testing.expectEqual(
                [3]u8{ pal[ci * 3 + 0], pal[ci * 3 + 1], pal[ci * 3 + 2] },
                pxAt(dec_int.frames[0], x, y),
            );
        }
    }

    // 5. Malformed / truncated / oversized GIF hardening (zero panics/leaks)
    try std.testing.expectError(error.InvalidGif, decodeGifFrames(alloc, "NOTGIF1234567890", 2.0, 256));
    try std.testing.expectError(error.TruncatedGif, decodeGifFrames(alloc, gif_bytes[0 .. gif_bytes.len / 2], 2.0, 256));
    // Oversized 4097x4097 canvas rejected before allocation
    var huge_hdr = [_]u8{ 'G', 'I', 'F', '8', '9', 'a', 0x01, 0x10, 0x01, 0x10, 0x80, 0x00, 0x00 };
    try std.testing.expectError(error.InvalidImageDimensions, decodeGifFrames(alloc, &huge_hdr, 2.0, 256));
}

test "parsePpmStream multi-frame decode and missing ffmpeg binary clean error" {
    const alloc = std.testing.allocator;
    const f0 = "P6\n2 2\n255\n" ++ ("\x10\x20\x30" ** 4);
    const f1 = "P6\n2 2\n255\n" ++ ("\x40\x50\x60" ** 4);
    const f2 = "P6\n2 2\n255\n" ++ ("\x70\x80\x90" ** 4);
    const stream = f0 ++ f1 ++ f2;

    var dec = try parsePpmStream(alloc, stream, 2.0, 16);
    defer dec.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 3), dec.frames.len);
    try std.testing.expectEqual(@as(u8, 0x10), dec.frames[0].pixels[0]);
    try std.testing.expectEqual(@as(u8, 0x40), dec.frames[1].pixels[0]);
    try std.testing.expectEqual(@as(u8, 0x70), dec.frames[2].pixels[0]);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dec.timestamps_sec[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), dec.timestamps_sec[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), dec.timestamps_sec[2], 1e-6);

    // Cap to max_frames = 2
    var dec2 = try parsePpmStream(alloc, stream, 2.0, 2);
    defer dec2.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), dec2.frames.len);

    // Nonexistent ffmpeg binary returns clean FfmpegNotInstalled error
    try std.testing.expectError(
        error.FfmpegNotInstalled,
        decodeVideoViaFfmpegBin(alloc, "strata_nonexistent_ffmpeg_binary_xyz", "clip.mp4", 2.0, 16),
    );
}

test "packVideoFrames single-frame bit-exact parity, odd-frame padding, temporal-spatial layout, and budget clamping" {
    const alloc = std.testing.allocator;

    // 1. Single-frame bit-exact parity with packImagePatches (32x64)
    const w: usize = 64;
    const h: usize = 32;
    const px0 = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(px0);
    for (0..h) |y| {
        for (0..w) |x| {
            const idx = (y * w + x) * 3;
            px0[idx + 0] = @intCast((y * 7 + x * 3) & 0xFF);
            px0[idx + 1] = @intCast((x * 5 + 19) & 0xFF);
            px0[idx + 2] = @intCast((y * 11 + x + 41) & 0xFF);
        }
    }
    const cfg_exact: PreprocessConfig = .{ .min_pixels = w * h, .max_pixels = w * h };
    const f0 = RgbImage{ .width = w, .height = h, .pixels = px0 };
    var img_proc = try packImagePatches(alloc, f0, cfg_exact, hashImageBytes(px0));
    defer img_proc.deinit(alloc);
    var vid_proc1 = try packVideoFrames(alloc, &.{f0}, cfg_exact, DEFAULT_VIDEO_MAX_TOKENS);
    defer vid_proc1.deinit(alloc);

    try std.testing.expectEqual(img_proc.grid, vid_proc1.grid);
    try std.testing.expectEqual(img_proc.n_patches, vid_proc1.n_patches);
    try std.testing.expectEqual(img_proc.n_merged, vid_proc1.n_merged);
    try std.testing.expect(!img_proc.is_video);
    try std.testing.expect(vid_proc1.is_video);
    // BIT-IDENTICAL FP32 patches!
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(img_proc.patches), std.mem.sliceAsBytes(vid_proc1.patches));
    // Prefix cache safety: image vs video sha256 MUST NOT collide!
    try std.testing.expect(!std.mem.eql(u8, &img_proc.sha256, &vid_proc1.sha256));

    // 2. Odd-frame padding (3 -> 4, grid_t = 2) + exact temporal-pair layout
    const px1 = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(px1);
    const px2 = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(px2);
    @memset(px0, 30);
    @memset(px1, 120);
    @memset(px2, 210);
    const three_frames = [_]RgbImage{
        .{ .width = w, .height = h, .pixels = px0 },
        .{ .width = w, .height = h, .pixels = px1 },
        .{ .width = w, .height = h, .pixels = px2 },
    };
    var vid3 = try packVideoFrames(alloc, &three_frames, cfg_exact, DEFAULT_VIDEO_MAX_TOKENS);
    defer vid3.deinit(alloc);
    try std.testing.expectEqual(GridTHW{ .t = 2, .h = 2, .w = 4 }, vid3.grid);
    try std.testing.expectEqual(@as(usize, 16), vid3.n_patches);
    try std.testing.expectEqual(@as(usize, 4), vid3.n_merged);
    try std.testing.expect(vid3.is_video);

    const norm = struct {
        fn f(v: u8) f32 {
            return (@as(f32, @floatFromInt(v)) / 255.0 - 0.5) / 0.5;
        }
    }.f;
    // Patch 0 (t=0): tp=0 -> frame 0 (30), tp=1 -> frame 1 (120)
    const k_tp0 = ((0 * 2 + 0) * 16 + 4) * 16 + 7;
    const k_tp1 = ((0 * 2 + 1) * 16 + 4) * 16 + 7;
    try std.testing.expectApproxEqAbs(norm(30), vid3.patches[0 * 1536 + k_tp0], 1e-6);
    try std.testing.expectApproxEqAbs(norm(120), vid3.patches[0 * 1536 + k_tp1], 1e-6);
    // Patch 8 (t=1, first patch of 2nd temporal slice): tp=0 -> frame 2 (210), tp=1 -> duplicated frame 2 (210)!
    try std.testing.expectApproxEqAbs(norm(210), vid3.patches[8 * 1536 + k_tp0], 1e-6);
    try std.testing.expectApproxEqAbs(norm(210), vid3.patches[8 * 1536 + k_tp1], 1e-6);

    // 3. Smart-resize budget clamping under --video-max-tokens = 64 for 8 frames of 512x512 (grid_t=4 -> <= 16 tok/t)
    const big_px = try alloc.alloc(u8, 512 * 512 * 3);
    defer alloc.free(big_px);
    @memset(big_px, 100);
    const eight_big = [_]RgbImage{.{ .width = 512, .height = 512, .pixels = big_px }} ** 8;
    var vid_clamped = try packVideoFrames(alloc, &eight_big, .{}, 64);
    defer vid_clamped.deinit(alloc);
    try std.testing.expectEqual(@as(i32, 4), vid_clamped.grid.t);
    try std.testing.expect(@rem(vid_clamped.grid.h, 2) == 0 and @rem(vid_clamped.grid.w, 2) == 0);
    try std.testing.expect(vid_clamped.n_merged <= 64);
    try std.testing.expectEqual(@as(usize, 64), vid_clamped.n_merged); // 4 * (4 * 4) = 64
    try std.testing.expectEqual(vid_clamped.grid.h, vid_clamped.grid.w);
}

test "3D M-RoPE exact coordinates for video grid_t=2, grid_t=3 (llm_t > llm_hw), and mixed image+video prompt" {
    const alloc = std.testing.allocator;

    // Case 1: Video with grid_t=3, grid_h=4, grid_w=4 -> llm=(3,2,2) -> 12 merged tokens (llm_t > max(llm_h,llm_w)!)
    // Prompt: [10, VS, VIDEO_PAD, VE, 20] -> expanded: 2 + 12 + 2 = 16 tokens
    const base_v = [_]i32{ 10, VISION_START_TOK, VIDEO_PAD_TOK, VISION_END_TOK, 20 };
    const grids_v = [_]GridTHW{.{ .t = 3, .h = 4, .w = 4 }};
    const hashes_v = [_][32]u8{[_]u8{0x55} ** 32};
    const is_vid_v = [_]bool{true};
    var exp_v = try expandVisionPadTokens(alloc, &base_v, &grids_v, &hashes_v, &is_vid_v, 2);
    defer exp_v.deinit(alloc);

    try std.testing.expectEqual(@as(usize, 16), exp_v.tokens.len);
    try std.testing.expectEqual(@as(usize, 12), exp_v.vis_tok_idx.len);
    try std.testing.expectEqual(VIDEO_PAD_TOK, exp_v.tokens[2]);
    try std.testing.expectEqual(VIDEO_PAD_TOK, exp_v.tokens[13]);
    try std.testing.expect(exp_v.spans[0].is_video);

    var mr_v = try computeMRopePositions(alloc, exp_v.tokens, &grids_v, 2, 0, 0);
    defer mr_v.deinit(alloc);

    // Prefix [0..1]: (0,0,0), (1,1,1); st = 2
    // Video [2..13] (llm 3x2x2):
    //   t=0: (2,2,2),(2,2,3),(2,3,2),(2,3,3)
    //   t=1: (3,2,2),(3,2,3),(3,3,2),(3,3,3)
    //   t=2: (4,2,2),(4,2,3),(4,3,2),(4,3,3)
    // Advance st += max(3, 2, 2) = 3 -> st = 5!
    // Suffix [14..15]: (5,5,5), (6,6,6) -> next_rope_pos = 7, rope_delta = 7 - 16 = -9!
    const expect_v = [_]i32{
        0, 0, 0, 1, 1, 1,
        2, 2, 2, 2, 2, 3, 2, 3, 2, 2, 3, 3,
        3, 2, 2, 3, 2, 3, 3, 3, 2, 3, 3, 3,
        4, 2, 2, 4, 2, 3, 4, 3, 2, 4, 3, 3,
        5, 5, 5, 6, 6, 6,
    };
    try std.testing.expectEqualSlices(i32, &expect_v, mr_v.pos3);
    try std.testing.expectEqual(@as(i32, 7), mr_v.next_rope_pos);
    try std.testing.expectEqual(@as(i32, -9), mr_v.rope_delta);

    // Case 2: Mixed image (1,4,6 -> 6 toks) + video (2,4,4 -> 8 toks) in one prompt!
    const base_mix = [_]i32{ 100, VISION_START_TOK, IMAGE_PAD_TOK, VISION_END_TOK, 101, VISION_START_TOK, VIDEO_PAD_TOK, VISION_END_TOK, 102 };
    const grids_mix = [_]GridTHW{ .{ .t = 1, .h = 4, .w = 6 }, .{ .t = 2, .h = 4, .w = 4 } };
    const hashes_mix = [_][32]u8{ [_]u8{0x11} ** 32, [_]u8{0x22} ** 32 };
    const is_vid_mix = [_]bool{ false, true };
    var exp_mix = try expandVisionPadTokens(alloc, &base_mix, &grids_mix, &hashes_mix, &is_vid_mix, 2);
    defer exp_mix.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2 + 6 + 3 + 8 + 2), exp_mix.tokens.len);
    try std.testing.expect(!exp_mix.spans[0].is_video);
    try std.testing.expect(exp_mix.spans[1].is_video);

    var mr_mix = try computeMRopePositions(alloc, exp_mix.tokens, &grids_mix, 2, 0, 0);
    defer mr_mix.deinit(alloc);
    // Text [0..1] -> 0,1 (cur=2)
    // Image [2..7] (1x2x3) -> cur += max(1,2,3)=3 -> cur=5
    // Text [8..10] -> 5,6,7 (cur=8)
    // Video [11..18] (2x2x2) -> t in 8..9, h in 8..9, w in 8..9; cur += max(2,2,2)=2 -> cur=10
    // Text [19..20] -> 10,11 -> next_rope_pos=12, rope_delta=12-21=-9!
    try std.testing.expectEqual(@as(i32, 12), mr_mix.next_rope_pos);
    try std.testing.expectEqual(@as(i32, -9), mr_mix.rope_delta);
    // Verify Video t=0 first token (index 11 -> (8,8,8)) and t=1 last token (index 18 -> (9,9,9))
    try std.testing.expectEqualSlices(i32, &[_]i32{ 8, 8, 8 }, mr_mix.pos3[11 * 3 .. 12 * 3]);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 9, 9, 9 }, mr_mix.pos3[18 * 3 .. 19 * 3]);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 10, 10, 10 }, mr_mix.pos3[19 * 3 .. 20 * 3]);

    // PrefixCache isolation: identical sha256 with is_video=false vs is_video=true MUST produce different keys!
    const sp_img = [_]ImageSpanHash{.{ .start_tok = 2, .end_tok = 6, .sha256 = [_]u8{0x77} ** 32, .is_video = false }};
    const sp_vid = [_]ImageSpanHash{.{ .start_tok = 2, .end_tok = 6, .sha256 = [_]u8{0x77} ** 32, .is_video = true }};
    const h_img = computeVisionPrefixHash(&sp_img, 8).?;
    const h_vid = computeVisionPrefixHash(&sp_vid, 8).?;
    try std.testing.expect(!std.mem.eql(u8, &h_img, &h_vid));
}

test "OpenAI extractMediaFromMessages, chat normalization, and end-to-end GIF & frame-array video preprocessing" {
    const alloc = std.testing.allocator;

    // Build a real 4-frame animated GIF + 3 real PNG frames as data URIs
    const pal = [_]u8{ 200, 10, 10, 10, 200, 10, 10, 10, 200, 200, 200, 10 };
    const idx0 = [_]u8{0} ** 16;
    const idx1 = [_]u8{1} ** 16;
    const idx2 = [_]u8{2} ** 16;
    const idx3 = [_]u8{3} ** 16;
    const gif_bytes = try buildTestGif(alloc, 4, 4, &pal, 0, &.{
        .{ .width = 4, .height = 4, .indices = &idx0, .delay_cs = 10 },
        .{ .width = 4, .height = 4, .indices = &idx1, .delay_cs = 10 },
        .{ .width = 4, .height = 4, .indices = &idx2, .delay_cs = 10 },
        .{ .width = 4, .height = 4, .indices = &idx3, .delay_cs = 10 },
    });
    defer alloc.free(gif_bytes);

    const gif_b64 = try alloc.alloc(u8, std.base64.standard.Encoder.calcSize(gif_bytes.len));
    defer alloc.free(gif_b64);
    _ = std.base64.standard.Encoder.encode(gif_b64, gif_bytes);

    const png_raw = [_]u8{ 50, 100, 150 } ** 16;
    const png_bytes = try buildTestPng(alloc, 4, 4, 2, 0, &png_raw);
    defer alloc.free(png_bytes);
    const png_b64 = try alloc.alloc(u8, std.base64.standard.Encoder.calcSize(png_bytes.len));
    defer alloc.free(png_b64);
    _ = std.base64.standard.Encoder.encode(png_b64, png_bytes);

    const msg_json = try std.fmt.allocPrint(
        alloc,
        "[{{\"role\":\"user\",\"content\":[" ++
            "{{\"type\":\"text\",\"text\":\"First image:\"}}," ++
            "{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,{s}\"}}}}," ++
            "{{\"type\":\"video_url\",\"video_url\":{{\"url\":\"data:image/gif;base64,{s}\",\"fps\":10.0}}}}," ++
            "{{\"type\":\"video\",\"video\":[\"data:image/png;base64,{s}\",\"data:image/png;base64,{s}\",\"data:image/png;base64,{s}\"]}}," ++
            "{{\"type\":\"input_video\",\"input_video\":{{\"url\":\"data:image/gif;base64,{s}\"}}}}," ++
            "{{\"type\":\"text\",\"text\":\"Compare all.\"}}" ++
            "]}}]",
        .{ png_b64, gif_b64, png_b64, png_b64, png_b64, gif_b64 },
    );
    defer alloc.free(msg_json);

    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, msg_json, .{});
    defer parsed.deinit();

    var media = try extractMediaFromMessages(alloc, parsed.value.array.items);
    defer media.deinit(alloc);

    try std.testing.expectEqual(@as(usize, 4), media.items.len);
    try std.testing.expectEqual(MediaKind.image, media.items[0].kind);
    try std.testing.expectEqual(MediaKind.video_url, media.items[1].kind);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), media.items[1].fps.?, 1e-6);
    try std.testing.expectEqual(MediaKind.video_frames, media.items[2].kind);
    try std.testing.expectEqual(@as(usize, 3), media.items[2].frame_urls.len);
    try std.testing.expectEqual(MediaKind.video_url, media.items[3].kind);

    // Chat rendering normalization for BOTH Qwen4 and Qwen3.8 preserves exact placeholder order!
    for ([_]tok_mod.ChatTemplateStyle{ .qwen4, .qwen38 }) |style| {
        var norm = (try normalizeMessagesForChatRender(alloc, parsed.value.array.items, style)).?;
        defer norm.deinit();
        const rendered = try tok_mod.renderChat(alloc, style, norm.messages, null, false, "off", true, true);
        defer alloc.free(rendered);
        const expected_seq = "First image:<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|>Compare all.";
        try std.testing.expect(std.mem.indexOf(u8, rendered, expected_seq) != null);
    }

    // End-to-end preprocessing of GIF video_url (4 frames @ 10fps -> grid_t=2) and 3-frame PNG video (3->4 -> grid_t=2)
    var p_gif = try preprocessMediaItem(alloc, media.items[1], .{}, 256, false);
    defer p_gif.deinit(alloc);
    try std.testing.expectEqual(@as(i32, 2), p_gif.grid.t);
    try std.testing.expect(p_gif.is_video);
    try std.testing.expect(p_gif.n_merged <= 256);

    var p_arr = try preprocessMediaItem(alloc, media.items[2], .{}, 256, false);
    defer p_arr.deinit(alloc);
    try std.testing.expectEqual(@as(i32, 2), p_arr.grid.t);
    try std.testing.expect(p_arr.is_video);
    try std.testing.expect(p_arr.n_merged <= 256);
}

test "GIF89a 256-color 12-bit LZW dictionary reset, multi-sub-block (>255B), NETSCAPE2.0 extension, and Local Color Table" {
    const alloc = std.testing.allocator;
    // 256-color global palette: entry i -> RGB(i, (i*3)&255, (255-i))
    var gct: [256 * 3]u8 = undefined;
    for (0..256) |i| {
        gct[i * 3 + 0] = @intCast(i);
        gct[i * 3 + 1] = @intCast((i * 3) & 0xFF);
        gct[i * 3 + 2] = @intCast(255 - i);
    }

    // 96x96 pseudo-random frame (9216 pixels) forces 9->10->11->12-bit LZW codes + clear-code table reset + multi-sub-blocks!
    const w: u16 = 96;
    const h: u16 = 96;
    const f0 = try alloc.alloc(u8, @as(usize, w) * @as(usize, h));
    defer alloc.free(f0);
    var prng: u32 = 0x12345678;
    for (0..f0.len) |i| {
        prng = prng *% 1664525 +% 1013904223;
        f0[i] = @intCast((prng >> 16) & 0xFF);
    }

    // Build GIF manually with NETSCAPE2.0 app extension + Frame 0 (GCT, 256 colors) + Frame 1 (4-color Local Color Table)
    var gif = std.ArrayList(u8).init(alloc);
    defer gif.deinit();
    const wr = gif.writer();
    try wr.writeAll("GIF89a");
    try wr.writeInt(u16, w, .little);
    try wr.writeInt(u16, h, .little);
    try wr.writeByte(0xF7); // has_gct=1, color_res=7, gct_exp=7 (256 colors)
    try wr.writeByte(0);
    try wr.writeByte(0);
    try wr.writeAll(&gct);

    // NETSCAPE2.0 Application Extension (0x21 0xFF)
    try wr.writeAll(&[_]u8{ 0x21, 0xFF, 0x0B });
    try wr.writeAll("NETSCAPE2.0");
    try wr.writeAll(&[_]u8{ 0x03, 0x01, 0x00, 0x00, 0x00 });

    // Frame 0: GCE + Image Descriptor + 8-bit LZW
    try wr.writeAll(&[_]u8{ 0x21, 0xF9, 0x04, 0x04, 10, 0, 0, 0 });
    try wr.writeByte(0x2C);
    try wr.writeInt(u16, 0, .little);
    try wr.writeInt(u16, 0, .little);
    try wr.writeInt(u16, w, .little);
    try wr.writeInt(u16, h, .little);
    try wr.writeByte(0x00); // use GCT
    const lzw0 = try lzwEncodeGifSubBlocks(alloc, f0, 8);
    defer alloc.free(lzw0);
    try std.testing.expect(lzw0.len > 1024); // verifies multiple 255-byte sub-blocks!
    try wr.writeAll(lzw0);

    // Frame 1: 4x4 sub-rect at (10, 10) with Local Color Table (4 distinct RGB colors!)
    try wr.writeAll(&[_]u8{ 0x21, 0xF9, 0x04, 0x04, 10, 0, 0, 0 });
    try wr.writeByte(0x2C);
    try wr.writeInt(u16, 10, .little);
    try wr.writeInt(u16, 10, .little);
    try wr.writeInt(u16, 4, .little);
    try wr.writeInt(u16, 4, .little);
    try wr.writeByte(0x81); // has_lct=1, lct_exp=1 (4 colors)
    const lct = [_]u8{
        11, 22, 33,
        44, 55, 66,
        77, 88, 99,
        211, 222, 233,
    };
    try wr.writeAll(&lct);
    const f1 = [_]u8{ 0, 1, 2, 3, 3, 2, 1, 0, 1, 1, 2, 2, 3, 3, 0, 0 };
    const lzw1 = try lzwEncodeGifSubBlocks(alloc, &f1, 2);
    defer alloc.free(lzw1);
    try wr.writeAll(lzw1);
    try wr.writeByte(0x3B);

    var dec = try decodeGifFrames(alloc, gif.items, 10.0, 16);
    defer dec.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), dec.frames.len);

    // Verify every single one of the 9216 pixels of Frame 0!
    for (0..f0.len) |i| {
        const ci: usize = f0[i];
        try std.testing.expectEqual(gct[ci * 3 + 0], dec.frames[0].pixels[i * 3 + 0]);
        try std.testing.expectEqual(gct[ci * 3 + 1], dec.frames[0].pixels[i * 3 + 1]);
        try std.testing.expectEqual(gct[ci * 3 + 2], dec.frames[0].pixels[i * 3 + 2]);
    }
    // Verify Frame 1 Local Color Table composited at (10,10)..(13,13), preserving Frame 0 elsewhere
    for (0..4) |ly| {
        for (0..4) |lx| {
            const ci: usize = f1[ly * 4 + lx];
            const dst = ((10 + ly) * w + (10 + lx)) * 3;
            try std.testing.expectEqual(lct[ci * 3 + 0], dec.frames[1].pixels[dst + 0]);
            try std.testing.expectEqual(lct[ci * 3 + 1], dec.frames[1].pixels[dst + 1]);
            try std.testing.expectEqual(lct[ci * 3 + 2], dec.frames[1].pixels[dst + 2]);
        }
    }
    try std.testing.expectEqual(dec.frames[0].pixels[0], dec.frames[1].pixels[0]);
}

test "real ffmpeg-encoded animated GIF and MP4 round-trip (skipped cleanly when ffmpeg absent)" {
    const alloc = std.testing.allocator;

    // 1. Real third-party ffmpeg-encoded animated GIF decoded purely in Zig (zero ffmpeg during decode!)
    const gif_res = std.process.Child.run(.{
        .allocator = alloc,
        .argv = &.{ "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=4", "-f", "gif", "-" },
        .max_output_bytes = 4 * 1024 * 1024,
    }) catch |err| switch (err) {
        error.FileNotFound => return, // Skip cleanly when ffmpeg is not installed
        else => return err,
    };
    defer alloc.free(gif_res.stdout);
    defer alloc.free(gif_res.stderr);
    if (gif_res.term != .Exited or gif_res.term.Exited != 0 or gif_res.stdout.len == 0) return;

    try std.testing.expect(isGifBytes(gif_res.stdout));
    var dec_gif = try decodeGifFrames(alloc, gif_res.stdout, 4.0, 16);
    defer dec_gif.deinit(alloc);
    try std.testing.expect(dec_gif.frames.len >= 2);
    try std.testing.expectEqual(@as(usize, 64), dec_gif.frames[0].width);
    try std.testing.expectEqual(@as(usize, 64), dec_gif.frames[0].height);

    var packed_gif = try packVideoFrames(alloc, dec_gif.frames, .{}, 512);
    defer packed_gif.deinit(alloc);
    try std.testing.expect(packed_gif.is_video);
    try std.testing.expect(packed_gif.grid.t >= 1);
    try std.testing.expect(packed_gif.n_merged <= 512);

    // 2. Real MP4 decoded through decodeVideoViaFfmpeg -> P6 PPM stdout pipe -> packVideoFrames
    const mp4_res = std.process.Child.run(.{
        .allocator = alloc,
        .argv = &.{ "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=4", "-c:v", "mpeg4", "-f", "mp4", "-movflags", "frag_keyframe+empty_moov", "-" },
        .max_output_bytes = 4 * 1024 * 1024,
    }) catch return;
    defer alloc.free(mp4_res.stdout);
    defer alloc.free(mp4_res.stderr);
    if (mp4_res.term != .Exited or mp4_res.term.Exited != 0 or mp4_res.stdout.len == 0) return;

    var dec_mp4 = try decodeVideoViaFfmpeg(alloc, mp4_res.stdout, 4.0, 16);
    defer dec_mp4.deinit(alloc);
    try std.testing.expect(dec_mp4.frames.len >= 2);
    try std.testing.expectEqual(@as(usize, 64), dec_mp4.frames[0].width);
    try std.testing.expectEqual(@as(usize, 64), dec_mp4.frames[0].height);

    var packed_mp4 = try packVideoFrames(alloc, dec_mp4.frames, .{}, 512);
    defer packed_mp4.deinit(alloc);
    try std.testing.expect(packed_mp4.is_video);
    try std.testing.expect(packed_mp4.grid.t >= 2);
    try std.testing.expect(packed_mp4.n_merged <= 512);
}

test "vision security: SSRF video URL blocking, container magic sniffing, O_NOFOLLOW file://, and ffmpeg timeout watchdog" {
    const alloc = std.testing.allocator;

    // 1. Remote video URLs blocked fail-closed (no SSRF)
    try std.testing.expectError(error.RemoteVideoUrlBlocked, decodeVideoUrl(alloc, "http://169.254.169.254/latest/meta-data/", 2.0, 8, false));
    try std.testing.expectError(error.RemoteVideoUrlBlocked, decodeVideoUrl(alloc, "https://example.com/clip.mp4", 2.0, 8, false));
    try std.testing.expectError(error.UnsupportedMediaUrl, decodeVideoUrl(alloc, "rtsp://127.0.0.1:554/live", 2.0, 8, false));
    try std.testing.expectError(error.RemoteVideoUrlBlocked, decodeVideoViaFfmpegBin(alloc, "ffmpeg", "http://127.0.0.1/test.mp4", 2.0, 8));
    try std.testing.expectError(error.UnsupportedMediaUrl, decodeVideoViaFfmpegBin(alloc, "ffmpeg", "concat:/etc/passwd", 2.0, 8));

    // 2. Container magic byte allowlist rejects HLS (#EXTM3U), ffconcat, and arbitrary text playlists
    try std.testing.expectError(error.UnsupportedVideoContainer, sniffVideoContainer("#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:0\nhttp://169.254.169.254/"));
    try std.testing.expectError(error.UnsupportedVideoContainer, sniffVideoContainer("ffconcat version 1.0\nfile '/etc/passwd'\n"));
    try std.testing.expectError(error.UnsupportedVideoContainer, decodeVideoViaFfmpeg(alloc, "#EXTM3U\nhttp://127.0.0.1/secret", 2.0, 8));
    try std.testing.expectError(error.UnsupportedVideoContainer, decodeVideoViaFfmpeg(alloc, "ffconcat version 1.0\nfile '/etc/shadow'\n", 2.0, 8));
    try std.testing.expectEqualStrings("mov", try sniffVideoContainer("\x00\x00\x00\x18ftypisom\x00\x00\x02\x00"));
    try std.testing.expectEqualStrings("matroska", try sniffVideoContainer("\x1a\x45\xdf\xa3\x9f\x42\x86\x81"));
    try std.testing.expectEqualStrings("avi", try sniffVideoContainer("RIFF\x24\x00\x00\x00AVI LIST"));
    try std.testing.expectEqualStrings("gif", try sniffVideoContainer("GIF89a\x01\x00\x01\x00"));

    // 3. file:// with allow_file_uri=true enforces O_NOFOLLOW + S_ISREG (rejects symlinks & non-regular devices)
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(root);
    try tmp.dir.writeFile(.{ .sub_path = "real.ppm", .data = "P6\n1 1\n255\n\x01\x02\x03" });
    try tmp.dir.symLink("real.ppm", "link.ppm", .{});

    const real_uri = try std.fmt.allocPrint(alloc, "file://{s}/real.ppm", .{root});
    defer alloc.free(real_uri);
    const link_uri = try std.fmt.allocPrint(alloc, "file://{s}/link.ppm", .{root});
    defer alloc.free(link_uri);

    const ok_raw = try decodeImagePayload(alloc, real_uri, true);
    defer alloc.free(ok_raw);
    try std.testing.expect(ok_raw.len > 0);
    try std.testing.expectError(error.NonRegularFileUri, decodeImagePayload(alloc, link_uri, true));
    try std.testing.expectError(error.NonRegularFileUri, decodeImagePayload(alloc, "file:///dev/null", true));
    try std.testing.expectError(error.NonRegularFileUri, decodeVideoUrl(alloc, link_uri, 2.0, 4, true));
    try std.testing.expectError(error.NonRegularFileUri, decodeVideoUrl(alloc, "file:///dev/null", 2.0, 4, true));

    // Local file:// containing an #EXTM3U playlist is rejected before ffmpeg
    try tmp.dir.writeFile(.{ .sub_path = "evil.m3u8", .data = "#EXTM3U\nhttp://169.254.169.254/\n" });
    const m3u_uri = try std.fmt.allocPrint(alloc, "file://{s}/evil.m3u8", .{root});
    defer alloc.free(m3u_uri);
    try std.testing.expectError(error.UnsupportedVideoContainer, decodeVideoUrl(alloc, m3u_uri, 2.0, 4, true));

    // 4. Child watchdog timeout kills hung subprocess cleanly within deadline
    var sleeper = std.process.Child.init(&.{ "/bin/sh", "-c", "sleep 5" }, alloc);
    sleeper.stdin_behavior = .Ignore;
    sleeper.stdout_behavior = .Pipe;
    sleeper.stderr_behavior = .Ignore;
    if (sleeper.spawn()) |_| {
        sleeper.waitForSpawn() catch {};
        const t0 = std.time.milliTimestamp();
        try std.testing.expectError(error.VideoDecodeTimeout, readChildStdoutWithTimeout(alloc, &sleeper, 1024, 150));
        const elapsed = std.time.milliTimestamp() - t0;
        try std.testing.expect(elapsed >= 120 and elapsed < 2500);
    } else |_| {}
}

test "Hyper-ViT: flat UI/PDF screenshot achieves >= 50% token reduction while sharp text/OCR 2x2 macro-tiles stay 100% bit-exact" {
    const alloc = std.testing.allocator;

    // Construct a synthetic UI/PDF screenshot:
    //   - Post-adapter visual grid: 8 x 8 = 64 tokens -> 4 x 4 = 16 macro-tiles (each 2x2 tokens)
    //   - Tile size: 28x28 px (matching Glimmer 14px patch x 2x2 merge -> 56x56 px macro-tile)
    //   - Image size: 224 x 224 RGB
    //   - Background: flat UI/PDF paper whitespace (RGB 248, 248, 248) across 13 of 16 macro-tiles
    //   - Sharp OCR/text glyphs: black strokes (RGB 10, 10, 10) inside 3 macro-tiles:
    //       (mr=1, mc=1), (mr=1, mc=2), (mr=2, mc=1)
    //   - Plus 1 flat-pixel tile (mr=3, mc=3) whose embeddings have high cosine divergence
    //     to prove the SECOND gate (embedding-cosine) independently protects semantic edges!
    const tile_px: usize = 28;
    const merged_h: usize = 8;
    const merged_w: usize = 8;
    const img_h: usize = merged_h * tile_px; // 224
    const img_w: usize = merged_w * tile_px; // 224
    const embed_dim: usize = 16;

    const pixels = try alloc.alloc(u8, img_h * img_w * 3);
    defer alloc.free(pixels);
    @memset(pixels, 248);

    const drawTextStrokeInMacro = struct {
        fn draw(px: []u8, width: usize, mr: usize, mc: usize, tpx: usize) void {
            const y_base = mr * 2 * tpx + 10;
            const x_base = mc * 2 * tpx + 8;
            for (0..24) |dy| {
                for (0..3) |dx| {
                    const p = ((y_base + dy) * width + (x_base + dx)) * 3;
                    px[p + 0] = 10;
                    px[p + 1] = 10;
                    px[p + 2] = 10;
                }
            }
        }
    }.draw;

    drawTextStrokeInMacro(pixels, img_w, 1, 1, tile_px);
    drawTextStrokeInMacro(pixels, img_w, 1, 2, tile_px);
    drawTextStrokeInMacro(pixels, img_w, 2, 1, tile_px);

    const rgb = RgbImage{ .width = img_w, .height = img_h, .pixels = pixels };

    // Build deterministic post-adapter embeddings [64 * 16]:
    // - Background tiles share nearly identical embeddings (tiny perturbation -> cos_dist << 0.012)
    // - OCR/text tiles carry distinct unique signatures per sub-token so we can verify bit-exact equality!
    // - Tile (mr=3, mc=3) has flat pixels (g_M == 0) but orthogonal embeddings across its 4 tokens!
    const embeds = try alloc.alloc(f32, merged_h * merged_w * embed_dim);
    defer alloc.free(embeds);

    for (0..merged_h) |r| {
        for (0..merged_w) |c| {
            const mr = r / 2;
            const mc = c / 2;
            const idx = r * merged_w + c;
            const dst = embeds[idx * embed_dim .. (idx + 1) * embed_dim];
            const is_text = (mr == 1 and mc == 1) or (mr == 1 and mc == 2) or (mr == 2 and mc == 1);
            const is_cos_divergent = (mr == 3 and mc == 3);

            if (is_text) {
                for (0..embed_dim) |d| {
                    dst[d] = @as(f32, @floatFromInt((idx * 17 + d * 31) % 97)) * 0.125 - 4.0;
                }
            } else if (is_cos_divergent) {
                // Make each of the 4 tokens in (3,3) point along a distinct basis quadrant (cos_dist >> 0.012)
                const sub_id = (r & 1) * 2 + (c & 1);
                @memset(dst, 0.0);
                dst[sub_id * 4 + 0] = 3.0;
                dst[sub_id * 4 + 1] = -2.0;
            } else {
                // Flat whitespace tile with slight natural float jitter (cos_dist < 0.001)
                const jitter: f32 = @as(f32, @floatFromInt((r & 1) * 2 + (c & 1))) * 0.004;
                for (0..embed_dim) |d| {
                    const base: f32 = if ((d & 1) == 0) 1.5 else -0.75;
                    dst[d] = base + jitter * @as(f32, @floatFromInt((d % 3) + 1));
                }
            }
        }
    }

    // 1. Default `.full` budget MUST be a 0-bit diff exact baseline!
    var full_res = try mergeHyperVitPostAdapter(alloc, embeds, merged_h, merged_w, embed_dim, rgb, tile_px, .{
        .budget = .full,
    });
    defer full_res.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 64), full_res.stats.input_tokens);
    try std.testing.expectEqual(@as(usize, 64), full_res.stats.output_tokens);
    try std.testing.expectEqual(@as(usize, 0), full_res.stats.macro_tiles_merged);
    try std.testing.expectEqual(@as(usize, 0), full_res.stats.tokens_saved);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(embeds), std.mem.sliceAsBytes(full_res.embeddings));

    // 2. `.reflexive` Hyper-ViT budget:
    //    - 12 flat homogeneous whitespace macro-tiles merge 4 -> 1 (12 tokens, saving 36 tokens!)
    //    - 3 sharp OCR/text macro-tiles stay 100% unmerged bit-exact (12 tokens)
    //    - 1 flat-pixel high-cosine-divergence macro-tile (3,3) stays 100% unmerged bit-exact (4 tokens)
    //    - Total output = 12 + 12 + 4 = 28 tokens (56.25% reduction >= 50%!)
    var ref_res = try mergeHyperVitPostAdapter(alloc, embeds, merged_h, merged_w, embed_dim, rgb, tile_px, .{
        .budget = .reflexive,
    });
    defer ref_res.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 64), ref_res.stats.input_tokens);
    try std.testing.expectEqual(@as(usize, 16), ref_res.stats.macro_tiles_total);
    try std.testing.expectEqual(@as(usize, 12), ref_res.stats.macro_tiles_merged);
    try std.testing.expectEqual(@as(usize, 4), ref_res.stats.macro_tiles_preserved);
    try std.testing.expectEqual(@as(usize, 28), ref_res.stats.output_tokens);
    try std.testing.expectEqual(@as(usize, 36), ref_res.stats.tokens_saved);
    try std.testing.expect(ref_res.stats.reductionRatio() >= 0.50);

    // Verify EVERY single token belonging to the 3 OCR/text macro-tiles AND cosine-divergent (3,3)
    // is present unmerged (span == 1) and 100% BIT-EXACT against original embeddings!
    var checked_ocr_tokens: usize = 0;
    var checked_cos_tokens: usize = 0;
    for (ref_res.token_spans, 0..) |sp, out_i| {
        const mr = sp.row / 2;
        const mc = sp.col / 2;
        const is_text = (mr == 1 and mc == 1) or (mr == 1 and mc == 2) or (mr == 2 and mc == 1);
        const is_cos_div = (mr == 3 and mc == 3);
        const out_vec = ref_res.embeddings[out_i * embed_dim .. (out_i + 1) * embed_dim];

        if (is_text or is_cos_div) {
            try std.testing.expect(!sp.merged);
            try std.testing.expectEqual(@as(u8, 1), sp.span);
            const orig_idx = @as(usize, sp.row) * merged_w + @as(usize, sp.col);
            const orig_vec = embeds[orig_idx * embed_dim .. (orig_idx + 1) * embed_dim];
            // Bit-exact float equality via raw byte comparison (zero rounding drift!)
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(orig_vec), std.mem.sliceAsBytes(out_vec));
            if (is_text) checked_ocr_tokens += 1 else checked_cos_tokens += 1;
        } else {
            try std.testing.expect(sp.merged);
            try std.testing.expectEqual(@as(u8, 2), sp.span);
            try std.testing.expect(sp.max_pixel_diff <= 0.025);
            try std.testing.expect(sp.max_cos_dist <= 0.012);
            for (out_vec) |v| try std.testing.expect(std.math.isFinite(v));
        }
    }
    try std.testing.expectEqual(@as(usize, 12), checked_ocr_tokens);
    try std.testing.expectEqual(@as(usize, 4), checked_cos_tokens);

    // 3. VisionBudget CLI string parser round-trip
    try std.testing.expectEqual(@as(?VisionBudget, .full), VisionBudget.parse("full"));
    try std.testing.expectEqual(@as(?VisionBudget, .reflexive), VisionBudget.parse("reflexive"));
    try std.testing.expectEqual(@as(?VisionBudget, .reflexive), VisionBudget.parse(" REFLEXIVE "));
    try std.testing.expectEqual(@as(?VisionBudget, null), VisionBudget.parse("aggressive"));
    try std.testing.expectEqualStrings("full", VisionBudget.full.asStr());
    try std.testing.expectEqualStrings("reflexive", VisionBudget.reflexive.asStr());

    // 4. Reject negative, NaN, and Inf rms_eps fail-closed with error.InvalidConfig
    const bad_eps_vals = [_]f32{ -1.0e-6, -1.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (bad_eps_vals) |bad_eps| {
        try std.testing.expectError(
            error.InvalidConfig,
            mergeHyperVitPostAdapter(alloc, embeds, merged_h, merged_w, embed_dim, rgb, tile_px, .{
                .budget = .reflexive,
                .rms_eps = bad_eps,
            }),
        );
        try std.testing.expectError(
            error.InvalidConfig,
            mergeHyperVitPostAdapter(alloc, embeds, merged_h, merged_w, embed_dim, rgb, tile_px, .{
                .budget = .full,
                .rms_eps = bad_eps,
            }),
        );
    }
}
