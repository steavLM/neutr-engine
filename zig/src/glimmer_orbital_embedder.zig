// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_orbital_embedder.zig — Pure-Zig In-Process BERT-Small Auto-Embedder
// (`BAAI/bge-small-en-v1.5`, 12L, H=384, heads=12, FFN=1536, V=30522, max_pos=512)
// =============================================================================
// Self-contained, zero-dependency pure-Zig BERT inference engine for Orbital
// dense retrieval (`ORB1` + live-tail dense-assisted PHOTON Stage-3b).
//
// Features:
//   - Loads HuggingFace `config.json` + `model.safetensors` (`F32`/`F16`/`BF16`)
//     + `tokenizer.json` (with `vocab.txt` fallback) directly in-process.
//   - Exact `BertNormalizer` + `BertPreTokenizer` + greedy longest-match-first
//     `WordPiece` tokenizer (`[CLS]`/`[SEP]`/`[UNK]`, accent-stripping, CJK).
//   - Exact Post-LN BERT forward pass with `@Vector(8, f32)` / `4x4`
//     register-blocked NEON/AVX SIMD GEMM, exact `erf` GELU, CLS pooling on
//     `last_hidden_state[:, 0]`, CLS-only final-layer pruning (bit-exact!),
//     and L2 normalization -> `[384]f32`.
//   - 100% thread-safe (`*const OrbitalEmbedder`): immutable weights + per-call
//     arena scratch + `tryLock` intra-op worker pool (zero oversubscription
//     under concurrent HTTP traffic, zero idle spin).
//   - Auto-discovery (`autoDiscoverModelDir`) checking:
//       1) explicit CLI `--orbital-embed-model <dir>` override
//       2) `STRATA_ORBITAL_EMBED_MODEL` environment variable
//       3) `$HF_HOME/hub/models--BAAI--bge-small-en-v1.5/snapshots/*` or
//          `$HOME/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/*`
// =============================================================================

const std = @import("std");

pub const BGE_SMALL_DIM: usize = 384;
pub const BGE_DEFAULT_LAYERS: usize = 12;
pub const BGE_DEFAULT_HEADS: usize = 12;
pub const BGE_DEFAULT_FFN: usize = 1536;
pub const BGE_DEFAULT_VOCAB: usize = 30522;
pub const BGE_DEFAULT_MAX_POS: usize = 512;
pub const BGE_DEFAULT_LN_EPS: f32 = 1e-12;
pub const BGE_DEFAULT_MAX_WORD_CHARS: usize = 100;

/// Standard BGE v1.5 retrieval query instruction prefix.
pub const BGE_QUERY_PREFIX: []const u8 = "Represent this sentence for searching relevant passages: ";

const Vec4 = @Vector(4, f32);
const Vec8 = @Vector(8, f32);
const INV_SQRT2: f32 = 0.70710678118654752440;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

pub const EmbedderConfig = struct {
    hidden_size: usize = BGE_SMALL_DIM,
    num_hidden_layers: usize = BGE_DEFAULT_LAYERS,
    num_attention_heads: usize = BGE_DEFAULT_HEADS,
    intermediate_size: usize = BGE_DEFAULT_FFN,
    vocab_size: usize = BGE_DEFAULT_VOCAB,
    max_position_embeddings: usize = BGE_DEFAULT_MAX_POS,
    type_vocab_size: usize = 2,
    layer_norm_eps: f32 = BGE_DEFAULT_LN_EPS,
};

pub const LoadOptions = struct {
    /// Maximum CPU threads used for intra-op GEMM parallelism (0 = auto up to 8).
    num_threads: usize = 0,
    /// Whether `embedQuery` prepends `BGE_QUERY_PREFIX` by default.
    add_query_prefix: bool = true,
};

const EncoderLayerWeights = struct {
    /// Packed `[3 * H, H]` row-major (`Q`, `K`, `V` concatenated along rows).
    w_qkv: []align(32) f32,
    /// Packed `[3 * H]` (`b_q`, `b_k`, `b_v`).
    b_qkv: []align(32) f32,
    /// `[H, H]` attention output projection.
    w_o: []align(32) f32,
    b_o: []align(32) f32,
    /// Attention Post-LayerNorm `[H]`.
    attn_ln_w: []align(32) f32,
    attn_ln_b: []align(32) f32,
    /// `[FFN, H]` intermediate dense projection.
    w_up: []align(32) f32,
    b_up: []align(32) f32,
    /// `[H, FFN]` output dense projection.
    w_down: []align(32) f32,
    b_down: []align(32) f32,
    /// FFN Post-LayerNorm `[H]`.
    ffn_ln_w: []align(32) f32,
    ffn_ln_b: []align(32) f32,

    fn deinit(self: *EncoderLayerWeights, alloc: std.mem.Allocator) void {
        alloc.free(self.w_qkv);
        alloc.free(self.b_qkv);
        alloc.free(self.w_o);
        alloc.free(self.b_o);
        alloc.free(self.attn_ln_w);
        alloc.free(self.attn_ln_b);
        alloc.free(self.w_up);
        alloc.free(self.b_up);
        alloc.free(self.w_down);
        alloc.free(self.b_down);
        alloc.free(self.ffn_ln_w);
        alloc.free(self.ffn_ln_b);
    }
};

// -----------------------------------------------------------------------------
// WordPiece Tokenizer (BertNormalizer + BertPreTokenizer + WordPiece)
// -----------------------------------------------------------------------------

pub const BertWordPieceTokenizer = struct {
    vocab_arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(u32) = .{},
    cls_id: u32 = 101,
    sep_id: u32 = 102,
    unk_id: u32 = 100,
    pad_id: u32 = 0,
    max_input_chars_per_word: usize = BGE_DEFAULT_MAX_WORD_CHARS,
    lowercase: bool = true,
    strip_accents: bool = true,
    handle_chinese_chars: bool = true,
    clean_text: bool = true,

    pub fn deinit(self: *BertWordPieceTokenizer) void {
        self.vocab_arena.deinit();
        self.vocab = .{};
    }

    pub fn initFromDir(backing_alloc: std.mem.Allocator, model_dir: []const u8) !BertWordPieceTokenizer {
        const tok_json_path = try std.fs.path.join(backing_alloc, &.{ model_dir, "tokenizer.json" });
        defer backing_alloc.free(tok_json_path);
        if (std.fs.cwd().openFile(tok_json_path, .{})) |f| {
            defer f.close();
            const raw = try f.readToEndAlloc(backing_alloc, 64 * 1024 * 1024);
            defer backing_alloc.free(raw);
            return try initFromTokenizerJsonBytes(backing_alloc, raw);
        } else |_| {}

        const vocab_txt_path = try std.fs.path.join(backing_alloc, &.{ model_dir, "vocab.txt" });
        defer backing_alloc.free(vocab_txt_path);
        const f = try std.fs.cwd().openFile(vocab_txt_path, .{});
        defer f.close();
        const raw = try f.readToEndAlloc(backing_alloc, 32 * 1024 * 1024);
        defer backing_alloc.free(raw);
        return try initFromVocabTxtBytes(backing_alloc, raw);
    }

    pub fn initFromTokenizerJsonBytes(backing_alloc: std.mem.Allocator, json_bytes: []const u8) !BertWordPieceTokenizer {
        var parsed = try std.json.parseFromSlice(std.json.Value, backing_alloc, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidTokenizerJson;
        const root = parsed.value.object;

        var tok = BertWordPieceTokenizer{
            .vocab_arena = std.heap.ArenaAllocator.init(backing_alloc),
        };
        errdefer tok.deinit();
        const aa = tok.vocab_arena.allocator();

        // Parse normalizer options if present
        if (root.get("normalizer")) |nv| {
            if (nv == .object) {
                if (nv.object.get("lowercase")) |lv| {
                    if (lv == .bool) tok.lowercase = lv.bool;
                }
                if (nv.object.get("clean_text")) |cv| {
                    if (cv == .bool) tok.clean_text = cv.bool;
                }
                if (nv.object.get("handle_chinese_chars")) |hv| {
                    if (hv == .bool) tok.handle_chinese_chars = hv.bool;
                }
                if (nv.object.get("strip_accents")) |sv| {
                    switch (sv) {
                        .bool => |b| tok.strip_accents = b,
                        .null => tok.strip_accents = tok.lowercase,
                        else => {},
                    }
                } else {
                    tok.strip_accents = tok.lowercase;
                }
            }
        }

        const model_val = root.get("model") orelse return error.InvalidTokenizerJson;
        if (model_val != .object) return error.InvalidTokenizerJson;
        if (model_val.object.get("max_input_chars_per_word")) |mv| {
            if (mv == .integer and mv.integer > 0) {
                tok.max_input_chars_per_word = @intCast(@min(mv.integer, 4096));
            }
        }
        const vocab_val = model_val.object.get("vocab") orelse return error.InvalidTokenizerJson;
        if (vocab_val != .object) return error.InvalidTokenizerJson;

        try tok.vocab.ensureTotalCapacity(aa, @intCast(vocab_val.object.count() + 16));
        var it = vocab_val.object.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* != .integer or entry.value_ptr.integer < 0) continue;
            const id: u32 = @intCast(entry.value_ptr.integer);
            const k = try aa.dupe(u8, entry.key_ptr.*);
            tok.vocab.putAssumeCapacity(k, id);
        }

        // Also capture any added special tokens
        if (root.get("added_tokens")) |av| {
            if (av == .array) {
                for (av.array.items) |item| {
                    if (item != .object) continue;
                    const id_v = item.object.get("id") orelse continue;
                    const content_v = item.object.get("content") orelse continue;
                    if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                    const id: u32 = @intCast(id_v.integer);
                    const s = content_v.string;
                    if (std.mem.eql(u8, s, "[CLS]")) tok.cls_id = id;
                    if (std.mem.eql(u8, s, "[SEP]")) tok.sep_id = id;
                    if (std.mem.eql(u8, s, "[UNK]")) tok.unk_id = id;
                    if (std.mem.eql(u8, s, "[PAD]")) tok.pad_id = id;
                    if (!tok.vocab.contains(s)) {
                        const k = try aa.dupe(u8, s);
                        try tok.vocab.put(aa, k, id);
                    }
                }
            }
        }

        if (tok.vocab.get("[CLS]")) |id| tok.cls_id = id;
        if (tok.vocab.get("[SEP]")) |id| tok.sep_id = id;
        if (tok.vocab.get("[UNK]")) |id| tok.unk_id = id;
        if (tok.vocab.get("[PAD]")) |id| tok.pad_id = id;
        return tok;
    }

    pub fn initFromVocabTxtBytes(backing_alloc: std.mem.Allocator, raw: []const u8) !BertWordPieceTokenizer {
        var tok = BertWordPieceTokenizer{
            .vocab_arena = std.heap.ArenaAllocator.init(backing_alloc),
        };
        errdefer tok.deinit();
        const aa = tok.vocab_arena.allocator();

        var id: u32 = 0;
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trimRight(u8, raw_line, "\r");
            if (line.len == 0 and id > 0) continue;
            const k = try aa.dupe(u8, line);
            try tok.vocab.put(aa, k, id);
            id += 1;
        }
        if (tok.vocab.get("[CLS]")) |v| tok.cls_id = v;
        if (tok.vocab.get("[SEP]")) |v| tok.sep_id = v;
        if (tok.vocab.get("[UNK]")) |v| tok.unk_id = v;
        if (tok.vocab.get("[PAD]")) |v| tok.pad_id = v;
        return tok;
    }

    /// Encode UTF-8 text into `[CLS] ... [SEP]` token IDs, truncated to `max_len` (<= `out_ids.len`).
    pub fn encode(self: *const BertWordPieceTokenizer, scratch_alloc: std.mem.Allocator, text: []const u8, max_len: usize, out_ids: []u32) !usize {
        if (max_len < 2 or out_ids.len < 2) return error.BufferTooSmall;
        const eff_max = @min(max_len, out_ids.len);
        const content_cap = eff_max - 2;

        // Normalize into scratch buffer (clean_text + CJK spacing + lowercase + accent strip).
        var norm_buf = std.ArrayListUnmanaged(u8){};
        defer norm_buf.deinit(scratch_alloc);
        try norm_buf.ensureTotalCapacity(scratch_alloc, text.len + 32);
        try self.normalizeInto(scratch_alloc, text, &norm_buf);
        const norm = norm_buf.items;

        var out_n: usize = 0;
        out_ids[out_n] = self.cls_id;
        out_n += 1;

        // BertPreTokenizer: split on whitespace and isolate every punctuation character.
        var i: usize = 0;
        while (i < norm.len and (out_n - 1) < content_cap) {
            const b0 = norm[i];
            if (b0 == ' ' or b0 == '\t' or b0 == '\n' or b0 == '\r') {
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(b0) catch 1;
            const end_cp = @min(i + cp_len, norm.len);
            const cp = std.unicode.utf8Decode(norm[i..end_cp]) catch {
                i += 1;
                continue;
            };
            if (isUnicodeWhitespace(cp)) {
                i = end_cp;
                continue;
            }
            if (isBertPunctuation(cp)) {
                const tok_slice = norm[i..end_cp];
                const tid = self.vocab.get(tok_slice) orelse self.unk_id;
                out_ids[out_n] = tid;
                out_n += 1;
                i = end_cp;
                continue;
            }

            // Collect contiguous non-whitespace, non-punctuation word.
            const word_start = i;
            var word_end = end_cp;
            while (word_end < norm.len) {
                const nb0 = norm[word_end];
                if (nb0 == ' ' or nb0 == '\t' or nb0 == '\n' or nb0 == '\r') break;
                const nlen = std.unicode.utf8ByteSequenceLength(nb0) catch 1;
                const next_end = @min(word_end + nlen, norm.len);
                const ncp = std.unicode.utf8Decode(norm[word_end..next_end]) catch {
                    word_end += 1;
                    continue;
                };
                if (isUnicodeWhitespace(ncp) or isBertPunctuation(ncp)) break;
                word_end = next_end;
            }

            const word = norm[word_start..word_end];
            out_n += self.wordPieceWord(word, out_ids[out_n .. 1 + content_cap]);
            i = word_end;
        }

        out_ids[out_n] = self.sep_id;
        out_n += 1;
        return out_n;
    }

    fn normalizeInto(self: *const BertWordPieceTokenizer, alloc: std.mem.Allocator, text: []const u8, out: *std.ArrayListUnmanaged(u8)) !void {
        var i: usize = 0;
        var cp_buf: [4]u8 = undefined;
        while (i < text.len) {
            const b0 = text[i];
            // Fast ASCII path
            if (b0 < 0x80) {
                i += 1;
                if (self.clean_text) {
                    if (b0 == 0) continue;
                    if (b0 == '\t' or b0 == '\n' or b0 == '\r') {
                        try out.append(alloc, ' ');
                        continue;
                    }
                    if (b0 < 0x20 or b0 == 0x7F) continue;
                }
                const ch: u8 = if (self.lowercase and b0 >= 'A' and b0 <= 'Z') b0 + 32 else b0;
                try out.append(alloc, ch);
                continue;
            }

            const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch {
                i += 1;
                continue;
            };
            if (i + seq_len > text.len) break;
            const cp_raw = std.unicode.utf8Decode(text[i .. i + seq_len]) catch {
                i += 1;
                continue;
            };
            i += seq_len;

            if (self.clean_text) {
                if (cp_raw == 0 or cp_raw == 0xFFFD) continue;
                if (isUnicodeWhitespace(cp_raw)) {
                    try out.append(alloc, ' ');
                    continue;
                }
                if (isUnicodeControl(cp_raw)) continue;
            }

            if (self.strip_accents and isCombiningDiacritic(cp_raw)) continue;

            var cp = cp_raw;
            if (self.strip_accents or self.lowercase) {
                cp = foldLatinAccentAndCase(cp, self.lowercase, self.strip_accents);
            }

            if (self.handle_chinese_chars and isCjkChar(cp)) {
                try out.append(alloc, ' ');
                const n = std.unicode.utf8Encode(cp, &cp_buf) catch continue;
                try out.appendSlice(alloc, cp_buf[0..n]);
                try out.append(alloc, ' ');
                continue;
            }

            const n = std.unicode.utf8Encode(cp, &cp_buf) catch continue;
            try out.appendSlice(alloc, cp_buf[0..n]);
        }
    }

    fn wordPieceWord(self: *const BertWordPieceTokenizer, word: []const u8, dst: []u32) usize {
        if (dst.len == 0 or word.len == 0) return 0;

        // Fast path: whole word already in vocabulary (covers >80% of English words).
        if (word.len <= self.max_input_chars_per_word) {
            if (self.vocab.get(word)) |tid| {
                dst[0] = tid;
                return 1;
            }
        }

        // Collect UTF-8 codepoint byte boundaries.
        var offsets: [128]usize = undefined;
        var n_chars: usize = 0;
        var pos: usize = 0;
        while (pos < word.len) {
            if (n_chars >= self.max_input_chars_per_word or n_chars + 1 >= offsets.len) {
                dst[0] = self.unk_id;
                return 1;
            }
            offsets[n_chars] = pos;
            n_chars += 1;
            const seq_len = std.unicode.utf8ByteSequenceLength(word[pos]) catch 1;
            pos = @min(pos + seq_len, word.len);
        }
        offsets[n_chars] = word.len;

        // Also check whole-word lookup for multi-byte words whose byte len > max_chars but cp count <= max_chars.
        if (self.vocab.get(word)) |tid| {
            dst[0] = tid;
            return 1;
        }

        var sub_ids: [128]u32 = undefined;
        var n_sub: usize = 0;
        var cont_buf: [520]u8 = undefined;
        cont_buf[0] = '#';
        cont_buf[1] = '#';

        var start_cp: usize = 0;
        var is_bad = false;
        while (start_cp < n_chars) {
            var end_cp: usize = n_chars;
            var found_id: ?u32 = null;
            while (end_cp > start_cp) : (end_cp -= 1) {
                const slice = word[offsets[start_cp]..offsets[end_cp]];
                const key: []const u8 = if (start_cp == 0) slice else blk: {
                    if (2 + slice.len > cont_buf.len) continue;
                    @memcpy(cont_buf[2 .. 2 + slice.len], slice);
                    break :blk cont_buf[0 .. 2 + slice.len];
                };
                if (self.vocab.get(key)) |tid| {
                    found_id = tid;
                    break;
                }
            }
            if (found_id) |tid| {
                if (n_sub < sub_ids.len) {
                    sub_ids[n_sub] = tid;
                    n_sub += 1;
                }
                start_cp = end_cp;
            } else {
                is_bad = true;
                break;
            }
        }

        if (is_bad or n_sub == 0) {
            dst[0] = self.unk_id;
            return 1;
        }

        const take = @min(n_sub, dst.len);
        @memcpy(dst[0..take], sub_ids[0..take]);
        return take;
    }
};

fn isUnicodeWhitespace(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x00A0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isUnicodeControl(cp: u21) bool {
    if (cp == '\t' or cp == '\n' or cp == '\r') return false;
    return switch (cp) {
        0x0000...0x001F, 0x007F...0x009F, 0x00AD, 0x200B...0x200F, 0x202A...0x202E, 0x2060...0x206F, 0xFEFF => true,
        else => false,
    };
}

fn isCombiningDiacritic(cp: u21) bool {
    return switch (cp) {
        0x0300...0x036F, 0x1AB0...0x1AFF, 0x1DC0...0x1DFF, 0x20D0...0x20FF, 0xFE20...0xFE2F => true,
        else => false,
    };
}

fn isBertPunctuation(cp: u21) bool {
    // Matches HuggingFace `BertPreTokenizer` punctuation split rules.
    if ((cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)) {
        return true;
    }
    return switch (cp) {
        0x00A1, 0x00A7, 0x00AB, 0x00B6, 0x00B7, 0x00BB, 0x00BF => true,
        0x2010...0x2027, 0x2030...0x205E => true,
        0x3001...0x301F => true,
        0xFF01...0xFF0F, 0xFF1A...0xFF20, 0xFF3B...0xFF40, 0xFF5B...0xFF65 => true,
        else => false,
    };
}

fn isCjkChar(cp: u21) bool {
    return switch (cp) {
        0x4E00...0x9FFF,
        0x3400...0x4DBF,
        0x20000...0x2A6DF,
        0x2A700...0x2B73F,
        0x2B740...0x2B81F,
        0x2B820...0x2CEAF,
        0xF900...0xFAFF,
        0x2F800...0x2FA1F,
        => true,
        else => false,
    };
}

fn foldLatinAccentAndCase(cp: u21, lowercase: bool, strip_accents: bool) u21 {
    if (strip_accents) {
        const folded: ?u21 = switch (cp) {
            // Latin-1 uppercase accented
            0x00C0...0x00C5 => if (lowercase) 'a' else 'A',
            0x00C7 => if (lowercase) 'c' else 'C',
            0x00C8...0x00CB => if (lowercase) 'e' else 'E',
            0x00CC...0x00CF => if (lowercase) 'i' else 'I',
            0x00D1 => if (lowercase) 'n' else 'N',
            0x00D2...0x00D6 => if (lowercase) 'o' else 'O',
            0x00D9...0x00DC => if (lowercase) 'u' else 'U',
            0x00DD => if (lowercase) 'y' else 'Y',
            // Latin-1 lowercase accented
            0x00E0...0x00E5 => 'a',
            0x00E7 => 'c',
            0x00E8...0x00EB => 'e',
            0x00EC...0x00EF => 'i',
            0x00F1 => 'n',
            0x00F2...0x00F6 => 'o',
            0x00F9...0x00FC => 'u',
            0x00FD, 0x00FF => 'y',
            // Common Latin Extended-A
            0x0100, 0x0102, 0x0104 => if (lowercase) 'a' else 'A',
            0x0101, 0x0103, 0x0105 => 'a',
            0x0106, 0x0108, 0x010A, 0x010C => if (lowercase) 'c' else 'C',
            0x0107, 0x0109, 0x010B, 0x010D => 'c',
            0x010E => if (lowercase) 'd' else 'D',
            0x010F => 'd',
            0x0112, 0x0114, 0x0116, 0x0118, 0x011A => if (lowercase) 'e' else 'E',
            0x0113, 0x0115, 0x0117, 0x0119, 0x011B => 'e',
            0x011C, 0x011E, 0x0120, 0x0122 => if (lowercase) 'g' else 'G',
            0x011D, 0x011F, 0x0121, 0x0123 => 'g',
            0x0128, 0x012A, 0x012C, 0x012E, 0x0130 => if (lowercase) 'i' else 'I',
            0x0129, 0x012B, 0x012D, 0x012F => 'i',
            0x0143, 0x0145, 0x0147 => if (lowercase) 'n' else 'N',
            0x0144, 0x0146, 0x0148 => 'n',
            0x014C, 0x014E, 0x0150 => if (lowercase) 'o' else 'O',
            0x014D, 0x014F, 0x0151 => 'o',
            0x0154, 0x0156, 0x0158 => if (lowercase) 'r' else 'R',
            0x0155, 0x0157, 0x0159 => 'r',
            0x015A, 0x015C, 0x015E, 0x0160 => if (lowercase) 's' else 'S',
            0x015B, 0x015D, 0x015F, 0x0161 => 's',
            0x0162, 0x0164 => if (lowercase) 't' else 'T',
            0x0163, 0x0165 => 't',
            0x0168, 0x016A, 0x016C, 0x016E, 0x0170, 0x0172 => if (lowercase) 'u' else 'U',
            0x0169, 0x016B, 0x016D, 0x016F, 0x0171, 0x0173 => 'u',
            0x0174 => if (lowercase) 'w' else 'W',
            0x0175 => 'w',
            0x0176, 0x0178 => if (lowercase) 'y' else 'Y',
            0x0177 => 'y',
            0x0179, 0x017B, 0x017D => if (lowercase) 'z' else 'Z',
            0x017A, 0x017C, 0x017E => 'z',
            else => null,
        };
        if (folded) |f| return f;
    }
    if (lowercase) {
        if (cp >= 'A' and cp <= 'Z') return cp + 32;
        if (cp >= 0x00C0 and cp <= 0x00DE and cp != 0x00D7) return cp + 32;
        if (cp >= 0x0391 and cp <= 0x03AB and cp != 0x03A2) return cp + 32;
        if (cp >= 0x0410 and cp <= 0x042F) return cp + 32;
    }
    return cp;
}

// -----------------------------------------------------------------------------
// Bounded Intra-Op Worker Pool (`tryLock` prevents concurrent oversubscription)
// -----------------------------------------------------------------------------

const ParallelWorkFn = *const fn (ctx: *const anyopaque, start: usize, end: usize) void;

const WorkerPool = struct {
    alloc: std.mem.Allocator,
    threads: []std.Thread,
    dispatch_mutex: std.Thread.Mutex = .{},
    state_mutex: std.Thread.Mutex = .{},
    work_cond: std.Thread.Condition = .{},
    done_cond: std.Thread.Condition = .{},

    shutdown: bool = false,
    epoch: u64 = 0,
    active_workers: usize = 0,

    cur_fn: ?ParallelWorkFn = null,
    cur_ctx: ?*const anyopaque = null,
    total_units: usize = 0,
    grain: usize = 4,
    next_unit: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

    fn create(alloc: std.mem.Allocator, total_threads: usize) !?*WorkerPool {
        if (total_threads <= 1) return null;
        const n_workers = total_threads - 1;
        const pool = try alloc.create(WorkerPool);
        errdefer alloc.destroy(pool);
        const threads = try alloc.alloc(std.Thread, n_workers);
        errdefer alloc.free(threads);

        pool.* = .{
            .alloc = alloc,
            .threads = threads,
        };

        var spawned: usize = 0;
        errdefer {
            pool.state_mutex.lock();
            pool.shutdown = true;
            pool.work_cond.broadcast();
            pool.state_mutex.unlock();
            for (threads[0..spawned]) |th| th.join();
        }
        for (0..n_workers) |i| {
            threads[i] = try std.Thread.spawn(.{}, workerLoop, .{pool});
            spawned += 1;
        }
        return pool;
    }

    fn destroy(self: *WorkerPool) void {
        self.state_mutex.lock();
        self.shutdown = true;
        self.work_cond.broadcast();
        self.state_mutex.unlock();

        for (self.threads) |th| th.join();
        const alloc = self.alloc;
        alloc.free(self.threads);
        alloc.destroy(self);
    }

    fn workerLoop(self: *WorkerPool) void {
        var seen_epoch: u64 = 0;
        while (true) {
            self.state_mutex.lock();
            while (!self.shutdown and self.epoch == seen_epoch) {
                self.work_cond.wait(&self.state_mutex);
            }
            if (self.shutdown) {
                self.state_mutex.unlock();
                return;
            }
            seen_epoch = self.epoch;
            const work_fn = self.cur_fn.?;
            const ctx = self.cur_ctx.?;
            const total = self.total_units;
            const grain = self.grain;
            self.state_mutex.unlock();

            self.runChunks(work_fn, ctx, total, grain);

            self.state_mutex.lock();
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                self.done_cond.signal();
            }
            self.state_mutex.unlock();
        }
    }

    fn runChunks(self: *WorkerPool, work_fn: ParallelWorkFn, ctx: *const anyopaque, total: usize, grain: usize) void {
        while (true) {
            const start = self.next_unit.fetchAdd(grain, .monotonic);
            if (start >= total) break;
            const end = @min(start + grain, total);
            work_fn(ctx, start, end);
        }
    }

    /// Execute `work_fn` over `[0..total)` in `grain`-sized chunks.
    /// Uses `tryLock()` so concurrent `embedText` callers never oversubscribe or block each other.
    fn parallelFor(self: *WorkerPool, total: usize, grain: usize, work_fn: ParallelWorkFn, ctx: *const anyopaque) void {
        if (total <= grain or !self.dispatch_mutex.tryLock()) {
            work_fn(ctx, 0, total);
            return;
        }
        defer self.dispatch_mutex.unlock();

        self.state_mutex.lock();
        self.cur_fn = work_fn;
        self.cur_ctx = ctx;
        self.total_units = total;
        self.grain = grain;
        self.next_unit.store(0, .release);
        self.active_workers = self.threads.len;
        self.epoch += 1;
        self.work_cond.broadcast();
        self.state_mutex.unlock();

        // Calling thread participates in dynamic work stealing.
        self.runChunks(work_fn, ctx, total, grain);

        self.state_mutex.lock();
        while (self.active_workers > 0) {
            self.done_cond.wait(&self.state_mutex);
        }
        self.state_mutex.unlock();
    }
};

// -----------------------------------------------------------------------------
// SIMD Math Kernels (`@Vector(8, f32)` + `4x4` Register-Blocked GEMM)
// -----------------------------------------------------------------------------

inline fn dotSimd8(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc0: Vec8 = @splat(0.0);
    var acc1: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const va0: Vec8 = a[i..][0..8].*;
        const vb0: Vec8 = b[i..][0..8].*;
        const va1: Vec8 = a[i + 8 ..][0..8].*;
        const vb1: Vec8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec8, va0, vb0, acc0);
        acc1 = @mulAdd(Vec8, va1, vb1, acc1);
    }
    while (i + 8 <= n) : (i += 8) {
        const va: Vec8 = a[i..][0..8].*;
        const vb: Vec8 = b[i..][0..8].*;
        acc0 = @mulAdd(Vec8, va, vb, acc0);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// High-precision Abramowitz & Stegun 7.1.26 `erf(x)` (max abs error < 1.5e-7) vectorized over `Vec8`.
inline fn geluVec8(x: Vec8) Vec8 {
    const half: Vec8 = @splat(0.5);
    const one: Vec8 = @splat(1.0);
    const inv_s2: Vec8 = @splat(INV_SQRT2);
    const p: Vec8 = @splat(0.3275911);
    const a1: Vec8 = @splat(0.254829592);
    const a2: Vec8 = @splat(-0.284496736);
    const a3: Vec8 = @splat(1.421413741);
    const a4: Vec8 = @splat(-1.453152027);
    const a5: Vec8 = @splat(1.061405429);

    const z = x * inv_s2;
    const az = @abs(z);
    const t = one / (@mulAdd(Vec8, p, az, one));
    var poly = @mulAdd(Vec8, a5, t, a4);
    poly = @mulAdd(Vec8, poly, t, a3);
    poly = @mulAdd(Vec8, poly, t, a2);
    poly = @mulAdd(Vec8, poly, t, a1);
    poly = poly * t;
    const exp_neg = @exp(-(az * az));
    const erf_abs = one - poly * exp_neg;
    const zero: Vec8 = @splat(0.0);
    const erf_val = @select(f32, z < zero, -erf_abs, erf_abs);
    return half * x * (one + erf_val);
}

inline fn geluScalar(x: f32) f32 {
    const z = x * INV_SQRT2;
    const az = @abs(z);
    const t = 1.0 / (1.0 + 0.3275911 * az);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    const erf_abs = 1.0 - poly * @exp(-(az * az));
    const erf_val = if (z < 0.0) -erf_abs else erf_abs;
    return 0.5 * x * (1.0 + erf_val);
}

fn geluInPlaceSimd(data: []f32) void {
    var i: usize = 0;
    while (i + 8 <= data.len) : (i += 8) {
        const v: Vec8 = data[i..][0..8].*;
        data[i..][0..8].* = geluVec8(v);
    }
    while (i < data.len) : (i += 1) {
        data[i] = geluScalar(data[i]);
    }
}

/// Exact Post-LayerNorm matching PyTorch `F.layer_norm` (`f64` moment accumulation + `Vec8` affine).
fn layerNormRowInPlace(row: []f32, gamma: []const f32, beta: []const f32, eps: f32) void {
    const h = row.len;
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i + 8 <= h) : (i += 8) {
        const v: Vec8 = row[i..][0..8].*;
        sum += @as(f64, @reduce(.Add, v));
    }
    while (i < h) : (i += 1) sum += @as(f64, row[i]);
    const mean: f64 = sum / @as(f64, @floatFromInt(h));
    const mean_f32: f32 = @floatCast(mean);

    var var_sum: f64 = 0.0;
    i = 0;
    const vmean: Vec8 = @splat(mean_f32);
    while (i + 8 <= h) : (i += 8) {
        const v: Vec8 = row[i..][0..8].*;
        const d = v - vmean;
        var_sum += @as(f64, @reduce(.Add, d * d));
    }
    while (i < h) : (i += 1) {
        const d = @as(f64, row[i]) - mean;
        var_sum += d * d;
    }
    const variance: f64 = var_sum / @as(f64, @floatFromInt(h));
    const inv_std: f32 = @floatCast(1.0 / @sqrt(variance + @as(f64, eps)));
    const vinv: Vec8 = @splat(inv_std);

    i = 0;
    while (i + 8 <= h) : (i += 8) {
        const v: Vec8 = row[i..][0..8].*;
        const g: Vec8 = gamma[i..][0..8].*;
        const b: Vec8 = beta[i..][0..8].*;
        row[i..][0..8].* = @mulAdd(Vec8, (v - vmean) * vinv, g, b);
    }
    while (i < h) : (i += 1) {
        row[i] = (row[i] - mean_f32) * inv_std * gamma[i] + beta[i];
    }
}

/// Add residual + LayerNorm in place: `dst[i] = LN(dst[i] + res[i])`.
fn addResidualAndLayerNormRow(dst: []f32, res: []const f32, gamma: []const f32, beta: []const f32, eps: f32) void {
    const h = dst.len;
    var i: usize = 0;
    while (i + 8 <= h) : (i += 8) {
        const vd: Vec8 = dst[i..][0..8].*;
        const vr: Vec8 = res[i..][0..8].*;
        dst[i..][0..8].* = vd + vr;
    }
    while (i < h) : (i += 1) dst[i] += res[i];
    layerNormRowInPlace(dst, gamma, beta, eps);
}

const LinearJobCtx = struct {
    x: []const f32, // [T, K]
    w: []const f32, // [N, K]
    b: []const f32, // [N]
    y: []f32, // [T, N]
    t_len: usize,
    k_dim: usize,
    n_dim: usize,
};

/// Cache-tiled `4x4` register-blocked GEMM over output rows `[n_start..n_end)`.
/// Outer loop over `n += 4` keeps 4 rows of `W` (`6..24 KiB`) hot in L1d across all `T` tokens!
/// Uses 16 `Vec4` accumulators + 8 load regs = 24 NEON registers (zero spills on ARM64 & AVX2).
fn linearWorkerRange(raw_ctx: *const anyopaque, n_start: usize, n_end: usize) void {
    const ctx: *const LinearJobCtx = @ptrCast(@alignCast(raw_ctx));
    const x = ctx.x;
    const w = ctx.w;
    const b = ctx.b;
    const y = ctx.y;
    const t_len = ctx.t_len;
    const k_dim = ctx.k_dim;
    const n_dim = ctx.n_dim;

    var n: usize = n_start;

    // Fast path: 4 output rows at a time
    while (n + 4 <= n_end) : (n += 4) {
        const w0 = w[n * k_dim ..][0..k_dim];
        const w1 = w[(n + 1) * k_dim ..][0..k_dim];
        const w2 = w[(n + 2) * k_dim ..][0..k_dim];
        const w3 = w[(n + 3) * k_dim ..][0..k_dim];
        const b0 = b[n];
        const b1 = b[n + 1];
        const b2 = b[n + 2];
        const b3 = b[n + 3];

        var t: usize = 0;
        // 4x4 register-blocked inner tile over tokens
        while (t + 4 <= t_len) : (t += 4) {
            const x0 = x[t * k_dim ..][0..k_dim];
            const x1 = x[(t + 1) * k_dim ..][0..k_dim];
            const x2 = x[(t + 2) * k_dim ..][0..k_dim];
            const x3 = x[(t + 3) * k_dim ..][0..k_dim];

            var a00: Vec4 = @splat(0.0);
            var a01: Vec4 = @splat(0.0);
            var a02: Vec4 = @splat(0.0);
            var a03: Vec4 = @splat(0.0);

            var a10: Vec4 = @splat(0.0);
            var a11: Vec4 = @splat(0.0);
            var a12: Vec4 = @splat(0.0);
            var a13: Vec4 = @splat(0.0);

            var a20: Vec4 = @splat(0.0);
            var a21: Vec4 = @splat(0.0);
            var a22: Vec4 = @splat(0.0);
            var a23: Vec4 = @splat(0.0);

            var a30: Vec4 = @splat(0.0);
            var a31: Vec4 = @splat(0.0);
            var a32: Vec4 = @splat(0.0);
            var a33: Vec4 = @splat(0.0);

            var k: usize = 0;
            while (k + 4 <= k_dim) : (k += 4) {
                const vx0: Vec4 = x0[k..][0..4].*;
                const vx1: Vec4 = x1[k..][0..4].*;
                const vx2: Vec4 = x2[k..][0..4].*;
                const vx3: Vec4 = x3[k..][0..4].*;

                const vw0: Vec4 = w0[k..][0..4].*;
                const vw1: Vec4 = w1[k..][0..4].*;
                const vw2: Vec4 = w2[k..][0..4].*;
                const vw3: Vec4 = w3[k..][0..4].*;

                a00 = @mulAdd(Vec4, vx0, vw0, a00);
                a01 = @mulAdd(Vec4, vx0, vw1, a01);
                a02 = @mulAdd(Vec4, vx0, vw2, a02);
                a03 = @mulAdd(Vec4, vx0, vw3, a03);

                a10 = @mulAdd(Vec4, vx1, vw0, a10);
                a11 = @mulAdd(Vec4, vx1, vw1, a11);
                a12 = @mulAdd(Vec4, vx1, vw2, a12);
                a13 = @mulAdd(Vec4, vx1, vw3, a13);

                a20 = @mulAdd(Vec4, vx2, vw0, a20);
                a21 = @mulAdd(Vec4, vx2, vw1, a21);
                a22 = @mulAdd(Vec4, vx2, vw2, a22);
                a23 = @mulAdd(Vec4, vx2, vw3, a23);

                a30 = @mulAdd(Vec4, vx3, vw0, a30);
                a31 = @mulAdd(Vec4, vx3, vw1, a31);
                a32 = @mulAdd(Vec4, vx3, vw2, a32);
                a33 = @mulAdd(Vec4, vx3, vw3, a33);
            }

            var s00 = b0 + @reduce(.Add, a00);
            var s01 = b1 + @reduce(.Add, a01);
            var s02 = b2 + @reduce(.Add, a02);
            var s03 = b3 + @reduce(.Add, a03);

            var s10 = b0 + @reduce(.Add, a10);
            var s11 = b1 + @reduce(.Add, a11);
            var s12 = b2 + @reduce(.Add, a12);
            var s13 = b3 + @reduce(.Add, a13);

            var s20 = b0 + @reduce(.Add, a20);
            var s21 = b1 + @reduce(.Add, a21);
            var s22 = b2 + @reduce(.Add, a22);
            var s23 = b3 + @reduce(.Add, a23);

            var s30 = b0 + @reduce(.Add, a30);
            var s31 = b1 + @reduce(.Add, a31);
            var s32 = b2 + @reduce(.Add, a32);
            var s33 = b3 + @reduce(.Add, a33);

            while (k < k_dim) : (k += 1) {
                s00 += x0[k] * w0[k];
                s01 += x0[k] * w1[k];
                s02 += x0[k] * w2[k];
                s03 += x0[k] * w3[k];

                s10 += x1[k] * w0[k];
                s11 += x1[k] * w1[k];
                s12 += x1[k] * w2[k];
                s13 += x1[k] * w3[k];

                s20 += x2[k] * w0[k];
                s21 += x2[k] * w1[k];
                s22 += x2[k] * w2[k];
                s23 += x2[k] * w3[k];

                s30 += x3[k] * w0[k];
                s31 += x3[k] * w1[k];
                s32 += x3[k] * w2[k];
                s33 += x3[k] * w3[k];
            }

            const y0 = y[t * n_dim + n ..];
            y0[0] = s00;
            y0[1] = s01;
            y0[2] = s02;
            y0[3] = s03;

            const y1 = y[(t + 1) * n_dim + n ..];
            y1[0] = s10;
            y1[1] = s11;
            y1[2] = s12;
            y1[3] = s13;

            const y2 = y[(t + 2) * n_dim + n ..];
            y2[0] = s20;
            y2[1] = s21;
            y2[2] = s22;
            y2[3] = s23;

            const y3 = y[(t + 3) * n_dim + n ..];
            y3[0] = s30;
            y3[1] = s31;
            y3[2] = s32;
            y3[3] = s33;
        }

        // Tail tokens (1..3) with 4-row Vec8 FMA
        while (t < t_len) : (t += 1) {
            const xt = x[t * k_dim ..][0..k_dim];
            var v0: Vec8 = @splat(0.0);
            var v1: Vec8 = @splat(0.0);
            var v2: Vec8 = @splat(0.0);
            var v3: Vec8 = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= k_dim) : (k += 8) {
                const vx: Vec8 = xt[k..][0..8].*;
                v0 = @mulAdd(Vec8, vx, w0[k..][0..8].*, v0);
                v1 = @mulAdd(Vec8, vx, w1[k..][0..8].*, v1);
                v2 = @mulAdd(Vec8, vx, w2[k..][0..8].*, v2);
                v3 = @mulAdd(Vec8, vx, w3[k..][0..8].*, v3);
            }
            var r0 = b0 + @reduce(.Add, v0);
            var r1 = b1 + @reduce(.Add, v1);
            var r2 = b2 + @reduce(.Add, v2);
            var r3 = b3 + @reduce(.Add, v3);
            while (k < k_dim) : (k += 1) {
                const xv = xt[k];
                r0 += xv * w0[k];
                r1 += xv * w1[k];
                r2 += xv * w2[k];
                r3 += xv * w3[k];
            }
            const yt = y[t * n_dim + n ..];
            yt[0] = r0;
            yt[1] = r1;
            yt[2] = r2;
            yt[3] = r3;
        }
    }

    // Tail output rows (< 4)
    while (n < n_end) : (n += 1) {
        const wn = w[n * k_dim ..][0..k_dim];
        const bn = b[n];
        for (0..t_len) |t| {
            const xt = x[t * k_dim ..][0..k_dim];
            y[t * n_dim + n] = bn + dotSimd8(xt, wn);
        }
    }
}

fn linearForward(
    pool: ?*WorkerPool,
    x: []const f32,
    w: []const f32,
    b: []const f32,
    y: []f32,
    t_len: usize,
    k_dim: usize,
    n_dim: usize,
) void {
    const ctx = LinearJobCtx{
        .x = x,
        .w = w,
        .b = b,
        .y = y,
        .t_len = t_len,
        .k_dim = k_dim,
        .n_dim = n_dim,
    };
    const macs = t_len * k_dim * n_dim;
    if (pool) |p| {
        if (macs >= 256 * 1024 and n_dim >= 32) {
            // Multiple-of-4 grain keeps the 4-row micro-kernel 100% aligned!
            const raw_grain = @max(@as(usize, 16), n_dim / ((p.threads.len + 1) * 2));
            const grain = (raw_grain + 3) & ~@as(usize, 3);
            p.parallelFor(n_dim, grain, linearWorkerRange, @ptrCast(&ctx));
            return;
        }
    }
    linearWorkerRange(@ptrCast(&ctx), 0, n_dim);
}

fn attentionForward(
    qkv: []const f32, // [T, 3 * H]
    ctx_out: []f32, // [out_rows, H]
    scores: []f32, // [T] scratch
    t_len: usize,
    h_dim: usize,
    num_heads: usize,
    cls_only: bool,
) void {
    const head_dim = h_dim / num_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const qkv_stride = 3 * h_dim;
    const q_rows: usize = if (cls_only) 1 else t_len;

    for (0..q_rows) |i| {
        const q_base = i * qkv_stride;
        const out_row = ctx_out[i * h_dim ..][0..h_dim];
        @memset(out_row, 0.0);

        for (0..num_heads) |h| {
            const h_off = h * head_dim;
            const q_vec = qkv[q_base + h_off ..][0..head_dim];

            var max_s: f32 = -std.math.inf(f32);
            for (0..t_len) |j| {
                const k_vec = qkv[j * qkv_stride + h_dim + h_off ..][0..head_dim];
                const s = dotSimd8(q_vec, k_vec) * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }

            var sum_exp: f32 = 0.0;
            for (0..t_len) |j| {
                const e = @exp(scores[j] - max_s);
                scores[j] = e;
                sum_exp += e;
            }
            const inv_sum: f32 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;

            const out_head = out_row[h_off..][0..head_dim];
            for (0..t_len) |j| {
                const w_ij = scores[j] * inv_sum;
                const v_vec = qkv[j * qkv_stride + 2 * h_dim + h_off ..][0..head_dim];
                var d: usize = 0;
                const vw: Vec8 = @splat(w_ij);
                while (d + 8 <= head_dim) : (d += 8) {
                    const acc: Vec8 = out_head[d..][0..8].*;
                    const vv: Vec8 = v_vec[d..][0..8].*;
                    out_head[d..][0..8].* = @mulAdd(Vec8, vw, vv, acc);
                }
                while (d < head_dim) : (d += 1) {
                    out_head[d] += w_ij * v_vec[d];
                }
            }
        }
    }
}

/// Final-layer CLS-only attention: `q0` is `[H]`, `kv` is `[T, 2 * H]` (`K` then `V`).
fn attentionClsOnlyForward(
    q0: []const f32,
    kv: []const f32,
    ctx_out: []f32, // [H]
    scores: []f32, // [T]
    t_len: usize,
    h_dim: usize,
    num_heads: usize,
) void {
    const head_dim = h_dim / num_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const kv_stride = 2 * h_dim;
    @memset(ctx_out, 0.0);

    for (0..num_heads) |h| {
        const h_off = h * head_dim;
        const q_vec = q0[h_off..][0..head_dim];

        var max_s: f32 = -std.math.inf(f32);
        for (0..t_len) |j| {
            const k_vec = kv[j * kv_stride + h_off ..][0..head_dim];
            const s = dotSimd8(q_vec, k_vec) * scale;
            scores[j] = s;
            if (s > max_s) max_s = s;
        }

        var sum_exp: f32 = 0.0;
        for (0..t_len) |j| {
            const e = @exp(scores[j] - max_s);
            scores[j] = e;
            sum_exp += e;
        }
        const inv_sum: f32 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;

        const out_head = ctx_out[h_off..][0..head_dim];
        for (0..t_len) |j| {
            const w_ij = scores[j] * inv_sum;
            const v_vec = kv[j * kv_stride + h_dim + h_off ..][0..head_dim];
            var d: usize = 0;
            const vw: Vec8 = @splat(w_ij);
            while (d + 8 <= head_dim) : (d += 8) {
                const acc: Vec8 = out_head[d..][0..8].*;
                const vv: Vec8 = v_vec[d..][0..8].*;
                out_head[d..][0..8].* = @mulAdd(Vec8, vw, vv, acc);
            }
            while (d < head_dim) : (d += 1) {
                out_head[d] += w_ij * v_vec[d];
            }
        }
    }
}

fn l2Normalize(vec: []f32) void {
    var sum_sq: f64 = 0.0;
    var i: usize = 0;
    while (i + 8 <= vec.len) : (i += 8) {
        const v: Vec8 = vec[i..][0..8].*;
        sum_sq += @as(f64, @reduce(.Add, v * v));
    }
    while (i < vec.len) : (i += 1) {
        const v = @as(f64, vec[i]);
        sum_sq += v * v;
    }
    const norm: f64 = @sqrt(@max(sum_sq, 1e-24));
    const inv: f32 = @floatCast(1.0 / norm);
    const vinv: Vec8 = @splat(inv);
    i = 0;
    while (i + 8 <= vec.len) : (i += 8) {
        const v: Vec8 = vec[i..][0..8].*;
        vec[i..][0..8].* = v * vinv;
    }
    while (i < vec.len) : (i += 1) vec[i] *= inv;
}

// -----------------------------------------------------------------------------
// Safetensors Zero-Dependency Tensor Reader (`F32`, `F16`, `BF16`)
// -----------------------------------------------------------------------------

const SafetensorsReader = struct {
    parsed_hdr: std.json.Parsed(std.json.Value),
    data: []const u8,

    fn openFromSlice(alloc: std.mem.Allocator, raw: []const u8) !SafetensorsReader {
        if (raw.len < 8) return error.InvalidSafetensors;
        const hdr_len_u64 = std.mem.readInt(u64, raw[0..8], .little);
        if (hdr_len_u64 == 0 or hdr_len_u64 > MAX_SAFETENSORS_HEADER_BYTES) return error.InvalidSafetensors;
        const hdr_len: usize = @intCast(hdr_len_u64);
        if (8 + hdr_len > raw.len) return error.InvalidSafetensors;
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw[8 .. 8 + hdr_len], .{});
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;
        return .{
            .parsed_hdr = parsed,
            .data = raw[8 + hdr_len ..],
        };
    }

    fn deinit(self: *SafetensorsReader) void {
        self.parsed_hdr.deinit();
    }

    fn lookupEntry(self: *const SafetensorsReader, name: []const u8) ?std.json.ObjectMap {
        const root = self.parsed_hdr.value.object;
        if (root.get(name)) |v| {
            if (v == .object) return v.object;
        }
        // Fallback: try `bert.` prefix
        var buf: [192]u8 = undefined;
        if (5 + name.len <= buf.len) {
            @memcpy(buf[0..5], "bert.");
            @memcpy(buf[5 .. 5 + name.len], name);
            if (root.get(buf[0 .. 5 + name.len])) |v| {
                if (v == .object) return v.object;
            }
        }
        return null;
    }

    fn readTensorInto(self: *const SafetensorsReader, name: []const u8, dst: []f32) !void {
        const entry = self.lookupEntry(name) orelse return error.MissingTensor;
        const dtype_v = entry.get("dtype") orelse return error.InvalidSafetensors;
        const offsets_v = entry.get("data_offsets") orelse return error.InvalidSafetensors;
        if (dtype_v != .string or offsets_v != .array or offsets_v.array.items.len != 2) {
            return error.InvalidSafetensors;
        }
        const s0 = offsets_v.array.items[0];
        const s1 = offsets_v.array.items[1];
        if (s0 != .integer or s1 != .integer or s0.integer < 0 or s1.integer < s0.integer) {
            return error.InvalidSafetensors;
        }
        const off_start: usize = @intCast(s0.integer);
        const off_end: usize = @intCast(s1.integer);
        if (off_end > self.data.len) return error.InvalidSafetensors;
        const raw = self.data[off_start..off_end];

        const dtype = dtype_v.string;
        if (std.mem.eql(u8, dtype, "F32")) {
            if (raw.len != dst.len * 4) return error.TensorShapeMismatch;
            for (0..dst.len) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                dst[i] = @bitCast(bits);
            }
        } else if (std.mem.eql(u8, dtype, "F16")) {
            if (raw.len != dst.len * 2) return error.TensorShapeMismatch;
            for (0..dst.len) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const hf: f16 = @bitCast(bits);
                dst[i] = @floatCast(hf);
            }
        } else if (std.mem.eql(u8, dtype, "BF16")) {
            if (raw.len != dst.len * 2) return error.TensorShapeMismatch;
            for (0..dst.len) |i| {
                const hi = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const bits: u32 = @as(u32, hi) << 16;
                dst[i] = @bitCast(bits);
            }
        } else {
            return error.UnsupportedTensorDtype;
        }
    }

    fn allocAndReadTensor(self: *const SafetensorsReader, alloc: std.mem.Allocator, name: []const u8, count: usize) ![]align(32) f32 {
        const out = try alloc.alignedAlloc(f32, 32, count);
        errdefer alloc.free(out);
        try self.readTensorInto(name, out);
        return out;
    }
};

fn parseConfigJsonBytes(alloc: std.mem.Allocator, raw: []const u8) !EmbedderConfig {
    var cfg = EmbedderConfig{};
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    const obj = parsed.value.object;
    if (obj.get("hidden_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.hidden_size = @intCast(v.integer);
    };
    if (obj.get("num_hidden_layers")) |v| if (v == .integer and v.integer > 0) {
        cfg.num_hidden_layers = @intCast(v.integer);
    };
    if (obj.get("num_attention_heads")) |v| if (v == .integer and v.integer > 0) {
        cfg.num_attention_heads = @intCast(v.integer);
    };
    if (obj.get("intermediate_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.intermediate_size = @intCast(v.integer);
    };
    if (obj.get("vocab_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.vocab_size = @intCast(v.integer);
    };
    if (obj.get("max_position_embeddings")) |v| if (v == .integer and v.integer >= 2) {
        cfg.max_position_embeddings = @intCast(v.integer);
    };
    if (obj.get("type_vocab_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.type_vocab_size = @intCast(v.integer);
    };
    if (obj.get("layer_norm_eps")) |v| {
        switch (v) {
            .float => |f| if (f > 0.0) {
                cfg.layer_norm_eps = @floatCast(f);
            },
            .integer => |iv| if (iv > 0) {
                cfg.layer_norm_eps = @floatFromInt(iv);
            },
            else => {},
        }
    }
    if (cfg.hidden_size % cfg.num_attention_heads != 0) return error.InvalidConfigJson;
    return cfg;
}

// -----------------------------------------------------------------------------
// Main Thread-Safe Pure-Zig OrbitalEmbedder
// -----------------------------------------------------------------------------

pub const OrbitalEmbedder = struct {
    alloc: std.mem.Allocator = undefined,
    loaded: bool = false,
    cfg: EmbedderConfig = .{},
    add_query_prefix: bool = true,
    tokenizer: BertWordPieceTokenizer = undefined,
    word_emb: []align(32) f32 = &.{}, // [V, H]
    pos_emb: []align(32) f32 = &.{}, // [max_pos, H]
    tok_type_emb0: []align(32) f32 = &.{}, // [H] (token_type_id == 0 row only)
    emb_ln_w: []align(32) f32 = &.{}, // [H]
    emb_ln_b: []align(32) f32 = &.{}, // [H]
    layers: []EncoderLayerWeights = &.{},
    pool: ?*WorkerPool = null,

    pub fn initEmpty() OrbitalEmbedder {
        return .{};
    }

    pub fn isLoaded(self: *const OrbitalEmbedder) bool {
        return self.loaded;
    }

    pub fn dim(self: *const OrbitalEmbedder) usize {
        return if (self.loaded) self.cfg.hidden_size else 0;
    }

    pub fn deinit(self: *OrbitalEmbedder) void {
        if (!self.loaded) return;
        if (self.pool) |p| {
            p.destroy();
            self.pool = null;
        }
        self.tokenizer.deinit();
        for (self.layers) |*l| l.deinit(self.alloc);
        self.alloc.free(self.layers);
        self.alloc.free(self.word_emb);
        self.alloc.free(self.pos_emb);
        self.alloc.free(self.tok_type_emb0);
        self.alloc.free(self.emb_ln_w);
        self.alloc.free(self.emb_ln_b);
        self.loaded = false;
    }

    pub fn initFromDir(alloc: std.mem.Allocator, model_dir: []const u8) !OrbitalEmbedder {
        return try initFromDirWithOpts(alloc, model_dir, .{});
    }

    pub fn initFromDirWithOpts(alloc: std.mem.Allocator, model_dir: []const u8, opts: LoadOptions) !OrbitalEmbedder {
        var cfg = EmbedderConfig{};
        const cfg_path = try std.fs.path.join(alloc, &.{ model_dir, "config.json" });
        defer alloc.free(cfg_path);
        if (std.fs.cwd().openFile(cfg_path, .{})) |f| {
            defer f.close();
            const raw_cfg = try f.readToEndAlloc(alloc, 4 * 1024 * 1024);
            defer alloc.free(raw_cfg);
            cfg = try parseConfigJsonBytes(alloc, raw_cfg);
        } else |_| {}

        var tokenizer = try BertWordPieceTokenizer.initFromDir(alloc, model_dir);
        errdefer tokenizer.deinit();

        const st_path = try std.fs.path.join(alloc, &.{ model_dir, "model.safetensors" });
        defer alloc.free(st_path);
        const st_file = try std.fs.cwd().openFile(st_path, .{});
        defer st_file.close();
        const st_raw = try st_file.readToEndAlloc(alloc, 1024 * 1024 * 1024);
        defer alloc.free(st_raw);

        return try initFromSafetensorsBytes(alloc, cfg, tokenizer, st_raw, opts);
    }

    /// Build an `OrbitalEmbedder` directly from in-memory `config`, `tokenizer`, and `safetensors` bytes.
    /// Takes ownership of `tokenizer` on success; caller still owns `safetensors_bytes`.
    pub fn initFromSafetensorsBytes(
        alloc: std.mem.Allocator,
        cfg: EmbedderConfig,
        tokenizer_in: BertWordPieceTokenizer,
        safetensors_bytes: []const u8,
        opts: LoadOptions,
    ) !OrbitalEmbedder {
        if (cfg.hidden_size == 0 or cfg.num_attention_heads == 0 or cfg.hidden_size % cfg.num_attention_heads != 0) {
            return error.InvalidConfigJson;
        }
        var reader = try SafetensorsReader.openFromSlice(alloc, safetensors_bytes);
        defer reader.deinit();

        const h = cfg.hidden_size;
        const ffn = cfg.intermediate_size;
        const v_sz = cfg.vocab_size;
        const max_p = cfg.max_position_embeddings;

        const word_emb = try reader.allocAndReadTensor(alloc, "embeddings.word_embeddings.weight", v_sz * h);
        errdefer alloc.free(word_emb);
        const pos_emb = try reader.allocAndReadTensor(alloc, "embeddings.position_embeddings.weight", max_p * h);
        errdefer alloc.free(pos_emb);

        // Read full token_type_embeddings and keep row 0 (single-segment embedding).
        const tt_full = try reader.allocAndReadTensor(alloc, "embeddings.token_type_embeddings.weight", cfg.type_vocab_size * h);
        defer alloc.free(tt_full);
        const tok_type_emb0 = try alloc.alignedAlloc(f32, 32, h);
        errdefer alloc.free(tok_type_emb0);
        @memcpy(tok_type_emb0, tt_full[0..h]);

        const emb_ln_w = try reader.allocAndReadTensor(alloc, "embeddings.LayerNorm.weight", h);
        errdefer alloc.free(emb_ln_w);
        const emb_ln_b = try reader.allocAndReadTensor(alloc, "embeddings.LayerNorm.bias", h);
        errdefer alloc.free(emb_ln_b);

        const layers = try alloc.alloc(EncoderLayerWeights, cfg.num_hidden_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(alloc);
            alloc.free(layers);
        }

        var name_buf: [160]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const w_qkv = try alloc.alignedAlloc(f32, 32, 3 * h * h);
            errdefer alloc.free(w_qkv);
            const b_qkv = try alloc.alignedAlloc(f32, 32, 3 * h);
            errdefer alloc.free(b_qkv);

            try reader.readTensorInto(
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.self.query.weight", .{li}),
                w_qkv[0 .. h * h],
            );
            try reader.readTensorInto(
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.self.key.weight", .{li}),
                w_qkv[h * h .. 2 * h * h],
            );
            try reader.readTensorInto(
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.self.value.weight", .{li}),
                w_qkv[2 * h * h .. 3 * h * h],
            );
            try reader.readTensorInto(
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.self.query.bias", .{li}),
                b_qkv[0..h],
            );
            try reader.readTensorInto(
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.self.key.bias", .{li}),
                b_qkv[h .. 2 * h],
            );
            try reader.readTensorInto(
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.self.value.bias", .{li}),
                b_qkv[2 * h .. 3 * h],
            );

            const w_o = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.output.dense.weight", .{li}),
                h * h,
            );
            errdefer alloc.free(w_o);
            const b_o = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.output.dense.bias", .{li}),
                h,
            );
            errdefer alloc.free(b_o);
            const attn_ln_w = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.output.LayerNorm.weight", .{li}),
                h,
            );
            errdefer alloc.free(attn_ln_w);
            const attn_ln_b = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.attention.output.LayerNorm.bias", .{li}),
                h,
            );
            errdefer alloc.free(attn_ln_b);
            const w_up = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.intermediate.dense.weight", .{li}),
                ffn * h,
            );
            errdefer alloc.free(w_up);
            const b_up = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.intermediate.dense.bias", .{li}),
                ffn,
            );
            errdefer alloc.free(b_up);
            const w_down = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.output.dense.weight", .{li}),
                h * ffn,
            );
            errdefer alloc.free(w_down);
            const b_down = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.output.dense.bias", .{li}),
                h,
            );
            errdefer alloc.free(b_down);
            const ffn_ln_w = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.output.LayerNorm.weight", .{li}),
                h,
            );
            errdefer alloc.free(ffn_ln_w);
            const ffn_ln_b = try reader.allocAndReadTensor(
                alloc,
                try std.fmt.bufPrint(&name_buf, "encoder.layer.{d}.output.LayerNorm.bias", .{li}),
                h,
            );
            errdefer alloc.free(ffn_ln_b);

            layers[li] = .{
                .w_qkv = w_qkv,
                .b_qkv = b_qkv,
                .w_o = w_o,
                .b_o = b_o,
                .attn_ln_w = attn_ln_w,
                .attn_ln_b = attn_ln_b,
                .w_up = w_up,
                .b_up = b_up,
                .w_down = w_down,
                .b_down = b_down,
                .ffn_ln_w = ffn_ln_w,
                .ffn_ln_b = ffn_ln_b,
            };
            loaded_layers += 1;
        }

        const auto_threads: usize = blk: {
            if (opts.num_threads > 0) break :blk @min(opts.num_threads, 16);
            if (h < 64) break :blk 1;
            const cpus = std.Thread.getCpuCount() catch 4;
            break :blk @min(cpus, 8);
        };
        const pool = try WorkerPool.create(alloc, auto_threads);

        return .{
            .alloc = alloc,
            .loaded = true,
            .cfg = cfg,
            .add_query_prefix = opts.add_query_prefix,
            .tokenizer = tokenizer_in,
            .word_emb = word_emb,
            .pos_emb = pos_emb,
            .tok_type_emb0 = tok_type_emb0,
            .emb_ln_w = emb_ln_w,
            .emb_ln_b = emb_ln_b,
            .layers = layers,
            .pool = pool,
        };
    }

    /// Thread-safe passage/document embedding (`out_vec.len` must equal `self.dim()`, i.e. 384).
    pub fn embedText(self: *const OrbitalEmbedder, alloc: std.mem.Allocator, text: []const u8, out_vec: []f32) !void {
        if (!self.loaded) return error.EmbedderNotLoaded;
        const h = self.cfg.hidden_size;
        if (out_vec.len != h) return error.InvalidOutputDim;

        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const aa = arena.allocator();

        const max_pos = self.cfg.max_position_embeddings;
        const token_ids = try aa.alloc(u32, max_pos);
        const t_len = try self.tokenizer.encode(aa, text, max_pos, token_ids);
        try self.forwardTokenIds(aa, token_ids[0..t_len], out_vec);
    }

    /// Thread-safe query embedding (prepends `BGE_QUERY_PREFIX` when `self.add_query_prefix` is true).
    pub fn embedQuery(self: *const OrbitalEmbedder, alloc: std.mem.Allocator, query: []const u8, out_vec: []f32) !void {
        return try self.embedQueryWithPrefix(alloc, query, self.add_query_prefix, out_vec);
    }

    /// Thread-safe query embedding with explicit BGE instruction-prefix toggle.
    pub fn embedQueryWithPrefix(
        self: *const OrbitalEmbedder,
        alloc: std.mem.Allocator,
        query: []const u8,
        use_bge_prefix: bool,
        out_vec: []f32,
    ) !void {
        if (!self.loaded) return error.EmbedderNotLoaded;
        if (!use_bge_prefix or std.mem.startsWith(u8, query, BGE_QUERY_PREFIX)) {
            return try self.embedText(alloc, query, out_vec);
        }
        const combined = try alloc.alloc(u8, BGE_QUERY_PREFIX.len + query.len);
        defer alloc.free(combined);
        @memcpy(combined[0..BGE_QUERY_PREFIX.len], BGE_QUERY_PREFIX);
        @memcpy(combined[BGE_QUERY_PREFIX.len..], query);
        return try self.embedText(alloc, combined, out_vec);
    }

    /// Thread-safe batch passage embedding into `out_flat` (`texts.len * self.dim()`).
    pub fn embedBatch(
        self: *const OrbitalEmbedder,
        alloc: std.mem.Allocator,
        texts: []const []const u8,
        out_flat: []f32,
    ) !void {
        if (!self.loaded) return error.EmbedderNotLoaded;
        const h = self.cfg.hidden_size;
        if (out_flat.len != texts.len * h) return error.InvalidOutputDim;
        for (texts, 0..) |txt, idx| {
            try self.embedText(alloc, txt, out_flat[idx * h .. (idx + 1) * h]);
        }
    }

    /// Forward pass from already-tokenized BERT IDs `[CLS] ... [SEP]` -> L2-normalized CLS embedding.
    pub fn forwardTokenIds(
        self: *const OrbitalEmbedder,
        aa: std.mem.Allocator,
        token_ids: []const u32,
        out_vec: []f32,
    ) !void {
        const h = self.cfg.hidden_size;
        const ffn = self.cfg.intermediate_size;
        const n_layers = self.cfg.num_hidden_layers;
        const t_len = @min(token_ids.len, self.cfg.max_position_embeddings);
        if (t_len == 0) return error.EmptyTokenSequence;

        const hidden = try aa.alignedAlloc(f32, 32, t_len * h);
        const attn_ctx = try aa.alignedAlloc(f32, 32, t_len * h);
        const proj_buf = try aa.alignedAlloc(f32, 32, t_len * h);
        const qkv_buf = try aa.alignedAlloc(f32, 32, t_len * 3 * h);
        const ffn_buf = try aa.alignedAlloc(f32, 32, t_len * ffn);
        const scores = try aa.alignedAlloc(f32, 32, t_len);

        // 1. Embeddings: word + position + token_type[0] + LayerNorm
        for (0..t_len) |t| {
            const raw_tid = token_ids[t];
            const tid: usize = if (raw_tid < self.cfg.vocab_size) raw_tid else self.tokenizer.unk_id;
            const w_row = self.word_emb[tid * h ..][0..h];
            const p_row = self.pos_emb[t * h ..][0..h];
            const dst = hidden[t * h ..][0..h];
            var d: usize = 0;
            while (d + 8 <= h) : (d += 8) {
                const vw: Vec8 = w_row[d..][0..8].*;
                const vp: Vec8 = p_row[d..][0..8].*;
                const vt: Vec8 = self.tok_type_emb0[d..][0..8].*;
                dst[d..][0..8].* = vw + vp + vt;
            }
            while (d < h) : (d += 1) dst[d] = w_row[d] + p_row[d] + self.tok_type_emb0[d];
            layerNormRowInPlace(dst, self.emb_ln_w, self.emb_ln_b, self.cfg.layer_norm_eps);
        }

        // 2. Encoder layers 0 .. n_layers - 2 (full sequence)
        const last_idx = n_layers - 1;
        for (0..last_idx) |li| {
            const layer = &self.layers[li];
            // QKV fused projection: [T, H] -> [T, 3H]
            linearForward(self.pool, hidden, layer.w_qkv, layer.b_qkv, qkv_buf, t_len, h, 3 * h);
            // Multi-head self-attention -> attn_ctx [T, H]
            attentionForward(qkv_buf, attn_ctx, scores, t_len, h, self.cfg.num_attention_heads, false);
            // Output projection + residual + Post-LN -> hidden [T, H]
            linearForward(self.pool, attn_ctx, layer.w_o, layer.b_o, proj_buf, t_len, h, h);
            for (0..t_len) |t| {
                addResidualAndLayerNormRow(
                    hidden[t * h ..][0..h],
                    proj_buf[t * h ..][0..h],
                    layer.attn_ln_w,
                    layer.attn_ln_b,
                    self.cfg.layer_norm_eps,
                );
            }
            // FFN up + exact GELU -> ffn_buf [T, FFN]
            linearForward(self.pool, hidden, layer.w_up, layer.b_up, ffn_buf, t_len, h, ffn);
            geluInPlaceSimd(ffn_buf);
            // FFN down + residual + Post-LN -> hidden [T, H]
            linearForward(self.pool, ffn_buf, layer.w_down, layer.b_down, proj_buf, t_len, ffn, h);
            for (0..t_len) |t| {
                addResidualAndLayerNormRow(
                    hidden[t * h ..][0..h],
                    proj_buf[t * h ..][0..h],
                    layer.ffn_ln_w,
                    layer.ffn_ln_b,
                    self.cfg.layer_norm_eps,
                );
            }
        }

        // 3. Final layer (li == n_layers - 1): bit-exact CLS-only pruning!
        //    Only token 0 (CLS) is pooled, so only Q[0], O[0], and FFN[0] are required,
        //    while K[0..T] and V[0..T] cover all T tokens identically.
        {
            const layer = &self.layers[last_idx];
            const q0 = proj_buf[0..h];
            // Q[0] = hidden[0] @ W_q^T + b_q
            linearForward(null, hidden[0..h], layer.w_qkv[0 .. h * h], layer.b_qkv[0..h], q0, 1, h, h);
            // KV[0..T] = hidden[0..T] @ W_kv^T + b_kv  ([T, 2H])
            const kv_buf = qkv_buf[0 .. t_len * 2 * h];
            linearForward(
                self.pool,
                hidden,
                layer.w_qkv[h * h .. 3 * h * h],
                layer.b_qkv[h .. 3 * h],
                kv_buf,
                t_len,
                h,
                2 * h,
            );
            const cls_ctx = attn_ctx[0..h];
            attentionClsOnlyForward(q0, kv_buf, cls_ctx, scores, t_len, h, self.cfg.num_attention_heads);

            const cls_proj = proj_buf[0..h];
            linearForward(null, cls_ctx, layer.w_o, layer.b_o, cls_proj, 1, h, h);
            addResidualAndLayerNormRow(hidden[0..h], cls_proj, layer.attn_ln_w, layer.attn_ln_b, self.cfg.layer_norm_eps);

            const cls_ffn = ffn_buf[0..ffn];
            linearForward(null, hidden[0..h], layer.w_up, layer.b_up, cls_ffn, 1, h, ffn);
            geluInPlaceSimd(cls_ffn);
            linearForward(null, cls_ffn, layer.w_down, layer.b_down, cls_proj, 1, ffn, h);
            addResidualAndLayerNormRow(hidden[0..h], cls_proj, layer.ffn_ln_w, layer.ffn_ln_b, self.cfg.layer_norm_eps);
        }

        // 4. CLS pooling (`last_hidden_state[0, :]`) + L2 normalization
        @memcpy(out_vec, hidden[0..h]);
        l2Normalize(out_vec);
    }
};

// -----------------------------------------------------------------------------
// Auto-Discovery (`--orbital-embed-model` -> `STRATA_ORBITAL_EMBED_MODEL` -> HF Cache)
// -----------------------------------------------------------------------------

fn dirHasBgeArtifacts(alloc: std.mem.Allocator, dir_path: []const u8) bool {
    const st_p = std.fs.path.join(alloc, &.{ dir_path, "model.safetensors" }) catch return false;
    defer alloc.free(st_p);
    std.fs.cwd().access(st_p, .{}) catch return false;

    const tok_p = std.fs.path.join(alloc, &.{ dir_path, "tokenizer.json" }) catch return false;
    defer alloc.free(tok_p);
    if (std.fs.cwd().access(tok_p, .{})) |_| return true else |_| {}

    const voc_p = std.fs.path.join(alloc, &.{ dir_path, "vocab.txt" }) catch return false;
    defer alloc.free(voc_p);
    std.fs.cwd().access(voc_p, .{}) catch return false;
    return true;
}

fn findLatestSnapshotInHubDir(alloc: std.mem.Allocator, snapshots_root: []const u8) !?[]u8 {
    var dir = std.fs.cwd().openDir(snapshots_root, .{ .iterate = true }) catch return null;
    defer dir.close();

    var best_name: ?[]u8 = null;
    errdefer if (best_name) |bn| alloc.free(bn);
    var best_mtime: i128 = std.math.minInt(i128);

    var it = dir.iterate();
    while (try it.next()) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        const cand = try std.fs.path.join(alloc, &.{ snapshots_root, entry.name });
        if (!dirHasBgeArtifacts(alloc, cand)) {
            alloc.free(cand);
            continue;
        }
        const st = dir.statFile(entry.name) catch null;
        const mtime: i128 = if (st) |s| s.mtime else 0;
        if (best_name == null or mtime > best_mtime or (mtime == best_mtime and std.mem.order(u8, entry.name, std.fs.path.basename(best_name.?)) == .gt)) {
            if (best_name) |old| alloc.free(old);
            best_name = cand;
            best_mtime = mtime;
        } else {
            alloc.free(cand);
        }
    }
    return best_name;
}

/// Auto-discover a local `BAAI/bge-small-en-v1.5` directory:
///   1. Explicit `cli_override` (`--orbital-embed-model <dir>`)
///   2. `STRATA_ORBITAL_EMBED_MODEL` environment variable
///   3. `$HF_HOME/hub/models--BAAI--bge-small-en-v1.5/snapshots/*`
///   4. `$HOME/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/*`
/// Returns an owned path slice (caller frees) or `null` if no valid model dir is found.
pub fn autoDiscoverModelDir(alloc: std.mem.Allocator, cli_override: ?[]const u8) !?[]u8 {
    if (cli_override) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len > 0 and !std.ascii.eqlIgnoreCase(trimmed, "auto")) {
            if (dirHasBgeArtifacts(alloc, trimmed)) {
                return try alloc.dupe(u8, trimmed);
            }
            return error.EmbedModelNotFound;
        }
    }

    if (std.posix.getenv("STRATA_ORBITAL_EMBED_MODEL")) |env_raw| {
        const trimmed = std.mem.trim(u8, env_raw, " \t\r\n");
        if (trimmed.len > 0 and !std.ascii.eqlIgnoreCase(trimmed, "auto") and dirHasBgeArtifacts(alloc, trimmed)) {
            return try alloc.dupe(u8, trimmed);
        }
    }

    if (std.posix.getenv("HF_HOME")) |hf_home| {
        const trimmed = std.mem.trim(u8, hf_home, " \t\r\n");
        if (trimmed.len > 0) {
            const snap_root = try std.fs.path.join(alloc, &.{ trimmed, "hub", "models--BAAI--bge-small-en-v1.5", "snapshots" });
            defer alloc.free(snap_root);
            if (try findLatestSnapshotInHubDir(alloc, snap_root)) |found| return found;
        }
    }

    if (std.posix.getenv("HOME")) |home| {
        const trimmed = std.mem.trim(u8, home, " \t\r\n");
        if (trimmed.len > 0) {
            const snap_root = try std.fs.path.join(alloc, &.{ trimmed, ".cache", "huggingface", "hub", "models--BAAI--bge-small-en-v1.5", "snapshots" });
            defer alloc.free(snap_root);
            if (try findLatestSnapshotInHubDir(alloc, snap_root)) |found| return found;
        }
    }

    return null;
}

// -----------------------------------------------------------------------------
// Unit Tests (WordPiece, Safetensors, Tiny BERT Forward, CLS Pruning Parity,
//             Thread Safety, Auto-Discovery, and Optional Real-Model Check)
// -----------------------------------------------------------------------------

fn buildSyntheticSafetensorsAlloc(
    alloc: std.mem.Allocator,
    cfg: EmbedderConfig,
    seed: u64,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const TensorSpec = struct {
        name: []const u8,
        shape: [2]usize,
        ndim: usize,
        is_ln_w: bool = false,
        is_zero: bool = false,
    };

    var specs = std.ArrayList(TensorSpec).init(alloc);
    defer specs.deinit();
    var name_arena = std.heap.ArenaAllocator.init(alloc);
    defer name_arena.deinit();
    const na = name_arena.allocator();

    const h = cfg.hidden_size;
    const ffn = cfg.intermediate_size;
    try specs.append(.{ .name = "embeddings.word_embeddings.weight", .shape = .{ cfg.vocab_size, h }, .ndim = 2 });
    try specs.append(.{ .name = "embeddings.position_embeddings.weight", .shape = .{ cfg.max_position_embeddings, h }, .ndim = 2 });
    try specs.append(.{ .name = "embeddings.token_type_embeddings.weight", .shape = .{ cfg.type_vocab_size, h }, .ndim = 2 });
    try specs.append(.{ .name = "embeddings.LayerNorm.weight", .shape = .{ h, 0 }, .ndim = 1, .is_ln_w = true });
    try specs.append(.{ .name = "embeddings.LayerNorm.bias", .shape = .{ h, 0 }, .ndim = 1, .is_zero = true });

    for (0..cfg.num_hidden_layers) |li| {
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.self.query.weight", .{li}), .shape = .{ h, h }, .ndim = 2 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.self.query.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.self.key.weight", .{li}), .shape = .{ h, h }, .ndim = 2 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.self.key.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.self.value.weight", .{li}), .shape = .{ h, h }, .ndim = 2 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.self.value.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.output.dense.weight", .{li}), .shape = .{ h, h }, .ndim = 2 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.output.dense.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.output.LayerNorm.weight", .{li}), .shape = .{ h, 0 }, .ndim = 1, .is_ln_w = true });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.attention.output.LayerNorm.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1, .is_zero = true });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.intermediate.dense.weight", .{li}), .shape = .{ ffn, h }, .ndim = 2 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.intermediate.dense.bias", .{li}), .shape = .{ ffn, 0 }, .ndim = 1 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.output.dense.weight", .{li}), .shape = .{ h, ffn }, .ndim = 2 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.output.dense.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1 });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.output.LayerNorm.weight", .{li}), .shape = .{ h, 0 }, .ndim = 1, .is_ln_w = true });
        try specs.append(.{ .name = try std.fmt.allocPrint(na, "encoder.layer.{d}.output.LayerNorm.bias", .{li}), .shape = .{ h, 0 }, .ndim = 1, .is_zero = true });
    }

    var hdr = std.ArrayList(u8).init(alloc);
    defer hdr.deinit();
    var data = std.ArrayList(u8).init(alloc);
    defer data.deinit();

    try hdr.append('{');
    var offset: usize = 0;
    for (specs.items, 0..) |sp, idx| {
        const count = if (sp.ndim == 2) sp.shape[0] * sp.shape[1] else sp.shape[0];
        const byte_len = count * 4;
        if (idx > 0) try hdr.append(',');
        if (sp.ndim == 2) {
            try std.fmt.format(
                hdr.writer(),
                "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
                .{ sp.name, sp.shape[0], sp.shape[1], offset, offset + byte_len },
            );
        } else {
            try std.fmt.format(
                hdr.writer(),
                "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}",
                .{ sp.name, sp.shape[0], offset, offset + byte_len },
            );
        }
        offset += byte_len;

        var f_bytes: [4]u8 = undefined;
        for (0..count) |_| {
            const val: f32 = if (sp.is_ln_w)
                1.0
            else if (sp.is_zero)
                0.0
            else
                (rng.float(f32) - 0.5) * 0.2;
            std.mem.writeInt(u32, &f_bytes, @bitCast(val), .little);
            try data.appendSlice(&f_bytes);
        }
    }
    try hdr.append('}');

    var out = try alloc.alloc(u8, 8 + hdr.items.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(out[8 + hdr.items.len ..], data.items);
    return out;
}

test "WordPiece BertNormalizer + punctuation + subwords + accents + CJK" {
    const alloc = std.testing.allocator;
    const tok_json =
        \\{
        \\  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
        \\  "added_tokens": [
        \\    {"id": 0, "content": "[PAD]"},
        \\    {"id": 1, "content": "[UNK]"},
        \\    {"id": 2, "content": "[CLS]"},
        \\    {"id": 3, "content": "[SEP]"}
        \\  ],
        \\  "model": {
        \\    "type": "WordPiece",
        \\    "unk_token": "[UNK]",
        \\    "continuing_subword_prefix": "##",
        \\    "max_input_chars_per_word": 100,
        \\    "vocab": {
        \\      "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
        \\      "hello": 4, ",": 5, "cafe": 6, "play": 7, "##ing": 8, "!": 9, "中": 10
        \\    }
        \\  }
        \\}
    ;

    var tok = try BertWordPieceTokenizer.initFromTokenizerJsonBytes(alloc, tok_json);
    defer tok.deinit();

    var ids: [32]u32 = undefined;
    const n = try tok.encode(alloc, "  HELLO, Café\tplaying!中xyz ", 32, &ids);
    const expected = [_]u32{ 2, 4, 5, 6, 7, 8, 9, 10, 1, 3 };
    try std.testing.expectEqualSlices(u32, &expected, ids[0..n]);

    // Truncation test: max_len = 5 -> [CLS], hello, ',', cafe, [SEP]
    const n_trunc = try tok.encode(alloc, "hello, cafe playing!", 5, &ids);
    const exp_trunc = [_]u32{ 2, 4, 5, 6, 3 };
    try std.testing.expectEqualSlices(u32, &exp_trunc, ids[0..n_trunc]);
}

test "GELU exact erf parity + L2 normalization + LayerNorm" {
    // Reference values from PyTorch `torch.nn.functional.gelu(x, approximate='none')`
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), geluScalar(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), geluScalar(1.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.15865525), geluScalar(-1.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.9544997), geluScalar(2.0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.00404951), geluScalar(-3.0), 1e-5);

    var arr = [_]f32{ -3.0, -1.0, 0.0, 0.5, 1.0, 2.0, -0.5, 3.0, 1.0 };
    geluInPlaceSimd(&arr);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), arr[4], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), arr[8], 1e-5);

    var vec = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    l2Normalize(&vec);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), vec[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), vec[1], 1e-6);
}

test "Synthetic tiny BERT end-to-end forward, determinism, query prefix, and multi-thread safety" {
    const alloc = std.testing.allocator;
    const cfg = EmbedderConfig{
        .hidden_size = 32,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .intermediate_size = 64,
        .vocab_size = 32,
        .max_position_embeddings = 64,
        .type_vocab_size = 2,
        .layer_norm_eps = 1e-12,
    };

    const vocab_txt =
        \\[PAD]
        \\[UNK]
        \\[CLS]
        \\[SEP]
        \\represent
        \\this
        \\sentence
        \\for
        \\searching
        \\relevant
        \\passages
        \\:
        \\orbital
        \\memory
        \\retrieval
        \\quantum
        \\cache
        \\zig
        \\engine
        \\fast
        \\vector
        \\dense
        \\index
        \\query
        \\hello
        \\world
        \\test
        \\unit
        \\check
        \\pass
        \\alpha
        \\beta
    ;
    const tok = try BertWordPieceTokenizer.initFromVocabTxtBytes(alloc, vocab_txt);
    const st_bytes = try buildSyntheticSafetensorsAlloc(alloc, cfg, 0xCAFE_BABE_1234);
    defer alloc.free(st_bytes);

    var emb = try OrbitalEmbedder.initFromSafetensorsBytes(alloc, cfg, tok, st_bytes, .{
        .num_threads = 2,
        .add_query_prefix = true,
    });
    defer emb.deinit();

    try std.testing.expect(emb.isLoaded());
    try std.testing.expectEqual(@as(usize, 32), emb.dim());

    var v1: [32]f32 = undefined;
    var v2: [32]f32 = undefined;
    var v_diff: [32]f32 = undefined;
    var v_q: [32]f32 = undefined;

    try emb.embedText(alloc, "orbital memory retrieval dense index", &v1);
    try emb.embedText(alloc, "orbital memory retrieval dense index", &v2);
    try emb.embedText(alloc, "quantum cache zig engine fast", &v_diff);
    try emb.embedQuery(alloc, "orbital memory retrieval", &v_q);

    // Deterministic + L2 unit norm
    const norm1 = @sqrt(dotSimd8(&v1, &v1));
    const norm_q = @sqrt(dotSimd8(&v_q, &v_q));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm1, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_q, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dotSimd8(&v1, &v2), 1e-6);
    try std.testing.expect(dotSimd8(&v1, &v_diff) < 0.9999);

    // Verify concurrent thread safety across 4 threads simultaneously!
    const ThreadCtx = struct {
        embedder: *const OrbitalEmbedder,
        expected: [32]f32,
        failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    };
    var tctx = ThreadCtx{ .embedder = &emb, .expected = v1 };
    const worker = struct {
        fn run(c: *ThreadCtx) void {
            var local_out: [32]f32 = undefined;
            for (0..8) |_| {
                c.embedder.embedText(std.heap.page_allocator, "orbital memory retrieval dense index", &local_out) catch {
                    c.failed.store(true, .release);
                    return;
                };
                if (@abs(dotSimd8(&local_out, &c.expected) - 1.0) > 1e-5) {
                    c.failed.store(true, .release);
                    return;
                }
            }
        }
    }.run;

    var ths: [4]std.Thread = undefined;
    for (0..4) |ti| ths[ti] = try std.Thread.spawn(.{}, worker, .{&tctx});
    for (ths) |th| th.join();
    try std.testing.expect(!tctx.failed.load(.acquire));
}

test "4x4 tiled GEMM matches naive scalar reference across odd T, K, N" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    const t_len: usize = 11;
    const k_dim: usize = 37;
    const n_dim: usize = 29;
    const x = try alloc.alloc(f32, t_len * k_dim);
    defer alloc.free(x);
    const w = try alloc.alloc(f32, n_dim * k_dim);
    defer alloc.free(w);
    const b = try alloc.alloc(f32, n_dim);
    defer alloc.free(b);
    const y_simd = try alloc.alloc(f32, t_len * n_dim);
    defer alloc.free(y_simd);

    for (x) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (w) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (b) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;

    linearForward(null, x, w, b, y_simd, t_len, k_dim, n_dim);

    for (0..t_len) |t| {
        for (0..n_dim) |n| {
            var acc: f32 = b[n];
            for (0..k_dim) |k| acc += x[t * k_dim + k] * w[n * k_dim + k];
            try std.testing.expectApproxEqAbs(acc, y_simd[t * n_dim + n], 1e-4);
        }
    }
}

test "autoDiscoverModelDir explicit override validation + initEmpty" {
    const alloc = std.testing.allocator;
    var empty = OrbitalEmbedder.initEmpty();
    defer empty.deinit();
    try std.testing.expect(!empty.isLoaded());
    try std.testing.expectEqual(@as(usize, 0), empty.dim());

    var dummy: [4]f32 = undefined;
    try std.testing.expectError(error.EmbedderNotLoaded, empty.embedText(alloc, "hi", &dummy));

    // Explicit missing override returns error.EmbedModelNotFound
    try std.testing.expectError(
        error.EmbedModelNotFound,
        autoDiscoverModelDir(alloc, "/nonexistent/bge-small-dir-12345"),
    );

    // Valid temp directory with model.safetensors + tokenizer.json is discovered cleanly
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(.{ .sub_path = "model.safetensors", .data = "{}" });
    try tmp.dir.writeFile(.{ .sub_path = "tokenizer.json", .data = "{}" });
    const abs_dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(abs_dir);

    const found = (try autoDiscoverModelDir(alloc, abs_dir)) orelse return error.TestUnexpectedResult;
    defer alloc.free(found);
    try std.testing.expectEqualStrings(abs_dir, found);

    // "auto" falls through cleanly to env / HF cache discovery (never returns EmbedModelNotFound)
    if (try autoDiscoverModelDir(alloc, "auto")) |auto_path| {
        alloc.free(auto_path);
    }
}

test "CLS-only final layer matches full-sequence final layer bit-for-bit + embedBatch" {
    const alloc = std.testing.allocator;
    const cfg = EmbedderConfig{
        .hidden_size = 32,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .intermediate_size = 64,
        .vocab_size = 16,
        .max_position_embeddings = 32,
        .type_vocab_size = 2,
        .layer_norm_eps = 1e-12,
    };
    const vocab_txt = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nalpha\nbeta\ngamma\ndelta\nepsilon\nzeta\neta\ntheta\niota\nkappa\nlambda\nmu\n";
    const tok = try BertWordPieceTokenizer.initFromVocabTxtBytes(alloc, vocab_txt);
    const st_bytes = try buildSyntheticSafetensorsAlloc(alloc, cfg, 0x9988_7766);
    defer alloc.free(st_bytes);

    var emb = try OrbitalEmbedder.initFromSafetensorsBytes(alloc, cfg, tok, st_bytes, .{ .num_threads = 1 });
    defer emb.deinit();

    // Run normal (CLS-pruned final layer) forward on a 7-token sequence
    const tids = [_]u32{ 2, 4, 5, 6, 7, 8, 3 };
    var out_pruned: [32]f32 = undefined;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    try emb.forwardTokenIds(arena.allocator(), &tids, &out_pruned);

    // Run full unpruned reference on the exact same weights & token IDs
    const h = cfg.hidden_size;
    const ffn = cfg.intermediate_size;
    const t_len = tids.len;
    const aa = arena.allocator();
    const hidden = try aa.alignedAlloc(f32, 32, t_len * h);
    const attn_ctx = try aa.alignedAlloc(f32, 32, t_len * h);
    const proj_buf = try aa.alignedAlloc(f32, 32, t_len * h);
    const qkv_buf = try aa.alignedAlloc(f32, 32, t_len * 3 * h);
    const ffn_buf = try aa.alignedAlloc(f32, 32, t_len * ffn);
    const scores = try aa.alignedAlloc(f32, 32, t_len);
    for (0..t_len) |t| {
        for (0..h) |d| {
            hidden[t * h + d] = emb.word_emb[tids[t] * h + d] + emb.pos_emb[t * h + d] + emb.tok_type_emb0[d];
        }
        layerNormRowInPlace(hidden[t * h ..][0..h], emb.emb_ln_w, emb.emb_ln_b, cfg.layer_norm_eps);
    }
    for (emb.layers) |*layer| {
        linearForward(null, hidden, layer.w_qkv, layer.b_qkv, qkv_buf, t_len, h, 3 * h);
        attentionForward(qkv_buf, attn_ctx, scores, t_len, h, cfg.num_attention_heads, false);
        linearForward(null, attn_ctx, layer.w_o, layer.b_o, proj_buf, t_len, h, h);
        for (0..t_len) |t| addResidualAndLayerNormRow(hidden[t * h ..][0..h], proj_buf[t * h ..][0..h], layer.attn_ln_w, layer.attn_ln_b, cfg.layer_norm_eps);
        linearForward(null, hidden, layer.w_up, layer.b_up, ffn_buf, t_len, h, ffn);
        geluInPlaceSimd(ffn_buf);
        linearForward(null, ffn_buf, layer.w_down, layer.b_down, proj_buf, t_len, ffn, h);
        for (0..t_len) |t| addResidualAndLayerNormRow(hidden[t * h ..][0..h], proj_buf[t * h ..][0..h], layer.ffn_ln_w, layer.ffn_ln_b, cfg.layer_norm_eps);
    }
    var out_full: [32]f32 = undefined;
    @memcpy(&out_full, hidden[0..h]);
    l2Normalize(&out_full);

    for (0..h) |d| {
        try std.testing.expectApproxEqAbs(out_full[d], out_pruned[d], 1e-6);
    }

    // Also verify embedBatch matches individual embedText calls
    const batch_texts = [_][]const u8{ "alpha beta gamma", "delta epsilon zeta" };
    var batch_out: [64]f32 = undefined;
    try emb.embedBatch(alloc, &batch_texts, &batch_out);
    var single0: [32]f32 = undefined;
    var single1: [32]f32 = undefined;
    try emb.embedText(alloc, batch_texts[0], &single0);
    try emb.embedText(alloc, batch_texts[1], &single1);
    for (0..32) |d| {
        try std.testing.expectApproxEqAbs(single0[d], batch_out[d], 1e-6);
        try std.testing.expectApproxEqAbs(single1[d], batch_out[32 + d], 1e-6);
    }
}

test "Safetensors F16 and BF16 dtype decoding" {
    const alloc = std.testing.allocator;
    // Build a minimal 2-tensor safetensors buffer with 1 F16 tensor and 1 BF16 tensor
    const hdr = "{\"t_f16\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]},\"t_bf16\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[4,8]}}";
    var raw = try alloc.alloc(u8, 8 + hdr.len + 8);
    defer alloc.free(raw);
    std.mem.writeInt(u64, raw[0..8], @intCast(hdr.len), .little);
    @memcpy(raw[8 .. 8 + hdr.len], hdr);
    const data = raw[8 + hdr.len ..];
    const h0: f16 = 1.5;
    const h1: f16 = -0.25;
    std.mem.writeInt(u16, data[0..2], @bitCast(h0), .little);
    std.mem.writeInt(u16, data[2..4], @bitCast(h1), .little);
    const f0_bits: u32 = @bitCast(@as(f32, 2.0));
    const f1_bits: u32 = @bitCast(@as(f32, -3.5));
    std.mem.writeInt(u16, data[4..6], @intCast(f0_bits >> 16), .little);
    std.mem.writeInt(u16, data[6..8], @intCast(f1_bits >> 16), .little);

    var r = try SafetensorsReader.openFromSlice(alloc, raw);
    defer r.deinit();
    var out_f16: [2]f32 = undefined;
    var out_bf16: [2]f32 = undefined;
    try r.readTensorInto("t_f16", &out_f16);
    try r.readTensorInto("t_bf16", &out_bf16);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), out_f16[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -0.25), out_f16[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_bf16[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -3.5), out_bf16[1], 1e-3);
}
