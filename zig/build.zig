// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe = b.addExecutable(.{
        .name = "strata-openai-server",
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe.linkLibC();
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }
    const run_step = b.step("run", "Run strata-openai-server");
    run_step.dependOn(&run_cmd.step);

    // Standalone tokenizer parity CLI helper (reads JSON test strings on stdin, prints token IDs)
    const tok_cli = b.addExecutable(.{
        .name = "strata-tok-check",
        .root_source_file = b.path("src/tok_check.zig"),
        .target = target,
        .optimize = optimize,
    });
    tok_cli.linkLibC();
    b.installArtifact(tok_cli);

    // Native Zig inference benchmark harness
    const bench_exe = b.addExecutable(.{
        .name = "strata-bench",
        .root_source_file = b.path("src/bench.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_exe.linkLibC();
    b.installArtifact(bench_exe);

    const unit_tests = b.addTest(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    unit_tests.linkLibC();
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const http_common_tests = b.addTest(.{
        .root_source_file = b.path("src/server_http_common.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_http_common_tests = b.addRunArtifact(http_common_tests);

    const engine_vtable_tests = b.addTest(.{
        .root_source_file = b.path("src/engine_vtable.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_engine_vtable_tests = b.addRunArtifact(engine_vtable_tests);

    // Smart HTTP Router executable + CLI unit tests
    const router_exe = b.addExecutable(.{
        .name = "strata-orbital-router",
        .root_source_file = b.path("src/orbital_router_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    router_exe.linkLibC();
    b.installArtifact(router_exe);

    const orbital_router_main_tests = b.addTest(.{
        .root_source_file = b.path("src/orbital_router_main.zig"),
        .target = target,
        .optimize = optimize,
    });
    orbital_router_main_tests.linkLibC();
    const run_orbital_router_main_tests = b.addRunArtifact(orbital_router_main_tests);

    const shadow_suffix_tests = b.addTest(.{
        .root_source_file = b.path("src/shadow_suffix.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_shadow_suffix_tests = b.addRunArtifact(shadow_suffix_tests);

    const grammar_regex_tests = b.addTest(.{
        .root_source_file = b.path("src/grammar_regex.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_grammar_regex_tests = b.addRunArtifact(grammar_regex_tests);

    const grammar_cfg_tests = b.addTest(.{
        .root_source_file = b.path("src/grammar_cfg.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_grammar_cfg_tests = b.addRunArtifact(grammar_cfg_tests);

    const grammar_json_schema_tests = b.addTest(.{
        .root_source_file = b.path("src/grammar_json_schema.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_grammar_json_schema_tests = b.addRunArtifact(grammar_json_schema_tests);

    const grammar_request_tests = b.addTest(.{
        .root_source_file = b.path("src/grammar_request.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_grammar_request_tests = b.addRunArtifact(grammar_request_tests);

    const grammar_mailbox_worker_tests = b.addTest(.{
        .root_source_file = b.path("src/grammar_mailbox_worker.zig"),
        .target = target,
        .optimize = optimize,
    });
    grammar_mailbox_worker_tests.linkLibC();
    const run_grammar_mailbox_worker_tests = b.addRunArtifact(grammar_mailbox_worker_tests);

    const ir_boundary_cut_tests = b.addTest(.{
        .root_source_file = b.path("src/ir_boundary_cut.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_ir_boundary_cut_tests = b.addRunArtifact(ir_boundary_cut_tests);

    const test_step = b.step("test", "Run Zig unit tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_http_common_tests.step);
    test_step.dependOn(&run_engine_vtable_tests.step);
    test_step.dependOn(&run_orbital_router_main_tests.step);
    test_step.dependOn(&run_shadow_suffix_tests.step);
    test_step.dependOn(&run_grammar_regex_tests.step);
    test_step.dependOn(&run_grammar_cfg_tests.step);
    test_step.dependOn(&run_grammar_json_schema_tests.step);
    test_step.dependOn(&run_grammar_request_tests.step);
    test_step.dependOn(&run_grammar_mailbox_worker_tests.step);
    test_step.dependOn(&run_ir_boundary_cut_tests.step);
}
