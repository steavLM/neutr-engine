// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Helper CLI to cross-verify Zig Tokenizer encode/decode against HuggingFace `tokenizers`.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    if (args.len < 2) {
        std.debug.print("Usage: strata-tok-check <tokenizer.json>\n", .{});
        std.process.exit(2);
    }

    var tok = try tok_mod.Tokenizer.loadFromFile(allocator, args[1]);
    defer tok.deinit();

    // Read JSON array of strings from stdin, output JSON array of {ids, decoded}
    const stdin_raw = try std.io.getStdIn().readToEndAlloc(allocator, 16 * 1024 * 1024);
    defer allocator.free(stdin_raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, stdin_raw, .{});
    defer parsed.deinit();

    const out_w = std.io.getStdOut().writer();
    try out_w.writeByte('[');
    for (parsed.value.array.items, 0..) |item, i| {
        if (i > 0) try out_w.writeByte(',');
        const ids = try tok.encode(allocator, item.string);
        defer allocator.free(ids);
        const dec = try tok.decode(allocator, ids, true);
        defer allocator.free(dec);
        const dec_all = try tok.decode(allocator, ids, false);
        defer allocator.free(dec_all);
        try out_w.writeAll("{\"ids\":[");
        for (ids, 0..) |id, j| {
            if (j > 0) try out_w.writeByte(',');
            try out_w.print("{d}", .{id});
        }
        try out_w.writeAll("],\"decoded\":");
        try std.json.stringify(dec, .{}, out_w);
        try out_w.writeAll(",\"decoded_all\":");
        try std.json.stringify(dec_all, .{}, out_w);
        try out_w.writeByte('}');
    }
    try out_w.writeAll("]\n");
}
