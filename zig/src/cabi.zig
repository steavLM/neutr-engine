// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Exact C ABI bindings matching strata_qwen38_flash.cu (Wave-13 V8).
const std = @import("std");
const builtin = @import("builtin");
const hyperdrive = @import("hyperdrive.zig");

pub const TELEMETRY_CHANNELS = [_][]const u8{
    "rms_hc",
    "hc_silu",
    "hc_sig_gate",
    "hc_sig_inject",
    "ple_rms",
    "ple_sqrt",
    "ple_sig_gate",
    "ple_silu_conv",
    "gdn_l2_rsqrt",
    "gdn_silu_conv",
    "gdn_sig_beta_z",
    "gdn_softplus_exp",
    "attn_rms_qk",
    "attn_softmax_gate",
    "moe_router",
    "moe_mlp",
};

pub const CH_COUNT: usize = 16;
pub const TBL_COUNT: usize = 7;

pub const TensorSpec = extern struct {
    shard_idx: i32 = -1,
    qtype: i32 = 0,
    rows: i32 = 0,
    cols: i32 = 0,
    n_experts: i32 = 0,
    row_bytes: i32 = 0,
    file_offset: i64 = 0,
    nbytes: i64 = 0,
};

pub const LayerSpec = extern struct {
    is_full: i32 = 0,
    is_ple: i32 = 0,
    state_index: i32 = 0,
    pad0: i32 = 0,

    hc_attn_norm: TensorSpec = .{},
    hc_attn_down: TensorSpec = .{},
    hc_attn_up: TensorSpec = .{},
    hc_attn_inject: TensorSpec = .{},

    hc_ffn_norm: TensorSpec = .{},
    hc_ffn_down: TensorSpec = .{},
    hc_ffn_up: TensorSpec = .{},
    hc_ffn_inject: TensorSpec = .{},

    ple_key: TensorSpec = .{},
    ple_value: TensorSpec = .{},
    ple_norm_key: TensorSpec = .{},
    ple_norm_query: TensorSpec = .{},
    ple_norm_conv: TensorSpec = .{},
    ple_conv1d: TensorSpec = .{},

    ssm_qkv: TensorSpec = .{},
    ssm_gate: TensorSpec = .{},
    ssm_beta: TensorSpec = .{},
    ssm_alpha: TensorSpec = .{},
    ssm_conv1d: TensorSpec = .{},
    ssm_dt: TensorSpec = .{},
    ssm_a: TensorSpec = .{},
    ssm_norm: TensorSpec = .{},
    ssm_out: TensorSpec = .{},

    attn_q: TensorSpec = .{},
    attn_k: TensorSpec = .{},
    attn_v: TensorSpec = .{},
    attn_o: TensorSpec = .{},
    attn_q_norm: TensorSpec = .{},
    attn_k_norm: TensorSpec = .{},

    ffn_gate_inp: TensorSpec = .{},
    ffn_gate_exps: TensorSpec = .{},
    ffn_up_exps: TensorSpec = .{},
    ffn_down_exps: TensorSpec = .{},
    ffn_gate_inp_shexp: TensorSpec = .{},
    ffn_gate_shexp: TensorSpec = .{},
    ffn_up_shexp: TensorSpec = .{},
    ffn_down_shexp: TensorSpec = .{},
};

pub const Qwen38Config = extern struct {
    n_layers: i32 = 0,
    n_linear: i32 = 0,
    n_full: i32 = 0,
    hidden: i32 = 0,
    vocab: i32 = 0,
    hc_count: i32 = 0,
    hc_lowrank: i32 = 0,

    n_heads: i32 = 0,
    n_kv_heads: i32 = 0,
    head_dim: i32 = 0,
    rotary_dim: i32 = 0,
    max_context: i32 = 0,
    rope_theta: f32 = 0.0,
    rms_eps: f32 = 0.0,

    gdn_key_heads: i32 = 0,
    gdn_value_heads: i32 = 0,
    gdn_key_dim: i32 = 0,
    gdn_value_dim: i32 = 0,
    gdn_conv_kernel: i32 = 0,

    n_experts: i32 = 0,
    n_experts_used: i32 = 0,
    moe_inter: i32 = 0,
    shexp_inter: i32 = 0,

    ple_layer_id: i32 = -1,
    ple_ngram_size: i32 = 0,
    ple_heads_per_ngram: i32 = 0,
    ple_n_heads: i32 = 0,
    ple_head_dim: i32 = 0,
    ple_conv_kernel: i32 = 0,
    ple_eos_token_id: i32 = 0,
    pad0: i32 = 0,
    ple_multipliers: [8]u64 = [_]u64{0} ** 8,
    ple_head_offsets: [32]u32 = [_]u32{0} ** 32,
    ple_head_vocab_sizes: [32]u32 = [_]u32{0} ** 32,

    is_neutr: i32 = 1,
    use_cuda: i32 = 1,
    exec_mode: i32 = 0,
    use_cuda_graph: i32 = 1,
    vram_budget_bytes: i64 = 0,

    tok_embd: TensorSpec = .{},
    lm_head: TensorSpec = .{},
    hc_head_norm: TensorSpec = .{},
    hc_head_down: TensorSpec = .{},
    hc_head_up: TensorSpec = .{},
    ple_table: TensorSpec = .{},

    cache_policy: i32 = 1,
    use_pinned_cold_arena: i32 = 1,
    has_mtp: i32 = 0,
    mtp_quant_q4: i32 = 0,
    mtp_enorm: TensorSpec = .{},
    mtp_hnorm: TensorSpec = .{},
    mtp_eh_proj: TensorSpec = .{},
    mtp_hc_head_norm: TensorSpec = .{},
    mtp_hc_head_down: TensorSpec = .{},
    mtp_hc_head_up: TensorSpec = .{},
    mtp_layer: LayerSpec = .{},

    use_q8x2: i32 = 0,
    suffix_lookup: i32 = 0,

    // Wave-13 V8 appended fields
    mtp_draft_vocab: i32 = 0,
    tree_spec: i32 = 0,
};

pub const SplinePack = extern struct {
    data: [*]const f32,
    offsets: [*]const i64,
    guards: [*]const f32,
    total_M: i64,
};

pub const RuntimeStats = extern struct {
    backbone_vram_bytes: i64 = 0,
    experts_vram_bytes: i64 = 0,
    state_vram_bytes: i64 = 0,
    total_vram_bytes: i64 = 0,
    ple_host_ram_bytes: i64 = 0,
    cold_experts_host_ram_bytes: i64 = 0,
    strata_total_slots: i64 = 0,
    strata_hits: i64 = 0,
    strata_misses: i64 = 0,
    strata_pcie_bytes: i64 = 0,
    strata_miss_copy_ms: f64 = 0.0,
    ple_lookups: i64 = 0,
    ple_lookup_us_sum: f64 = 0.0,
    cuda_graph_captured: i32 = 0,
    pad0: i32 = 0,

    mtp_vram_bytes: i64 = 0,
    strata_bypass_misses: i64 = 0,
    strata_admitted_misses: i64 = 0,
    spec_rounds: i64 = 0,
    spec_drafts_offered: i64 = 0,
    spec_drafts_accepted: i64 = 0,
    spec_draft_ms: f64 = 0.0,
    spec_verify_ms: f64 = 0.0,
    pinned_arena_active: i32 = 0,
    mtp_graph_captured: i32 = 0,

    spec_suffix_drafts_offered: i64 = 0,
    spec_suffix_drafts_accepted: i64 = 0,
};

pub const StrataScaleInfo = extern struct {
    ep_rank: i32 = 0,
    ep_size: i32 = 0,
    ep_e_beg: i32 = 0,
    ep_e_local: i32 = 0,
    dist_device_id: i32 = 0,
    dist_backend: i32 = 0,
    kv_is_fp16: i32 = 0,
    batch_kv_is_fp16: i32 = 0,
    splitk_enabled: i32 = 0,
    max_batch_slots: i32 = 0,
    max_batch_ver_m: i32 = 0,
    max_context: i32 = 0,
    local_experts_bytes: i64 = 0,
    total_experts_bytes: i64 = 0,
};

pub const SlotSpecParams = extern struct {
    temp: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: i32 = 0,
    min_p: f32 = 0.0,
    rng_seed: u64 = 0,
    accept_top_k: i32 = 1,
    accept_margin: f32 = 0.0,
    accept_soft: f32 = 0.0,
    think_mask_flags: i32 = 0,
    think_close_bias: f32 = 0.0,
    mtp_sample: i32 = 1,
    ban_tok_id: i32 = -1,
    grammar_row_base: i32 = -1,
    slot_max_k: i32 = 0,
};

pub const TokenCb = *const fn ([*]const i32, i32, ?*anyopaque) callconv(.c) i32;
pub const GrammarDraftCb = *const fn (
    ?*anyopaque,
    i32,
    ?[*]const i32,
    ?[*]const i32,
    ?[*]i32,
    ?[*]const i32,
    ?[*]i32,
    i32,
    ?*?[*]const u32,
) callconv(.c) i32;

pub const StrataLib = struct {
    handle: std.DynLib,

    strata_create: *const fn (
        *const Qwen38Config,
        [*]const LayerSpec,
        *const SplinePack,
        i32,
        ?[*]const [*:0]const u8,
        ?[*]const [*]const u8,
        ?[*]const i64,
    ) callconv(.c) ?*anyopaque,
    strata_destroy: *const fn (*anyopaque) callconv(.c) void,
    strata_reset: *const fn (*anyopaque) callconv(.c) void,
    strata_reset_cache_stats: *const fn (*anyopaque, i32) callconv(.c) void,
    strata_step: *const fn (*anyopaque, i32, i32, ?[*]f32) callconv(.c) i32,
    strata_prefill: *const fn (*anyopaque, [*]const i32, i32, i32, ?[*]f32) callconv(.c) i32,
    strata_spec_decode_stream: *const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        i32,
        f32,
        ?[*]const i32,
        i32,
        ?TokenCb,
        ?*anyopaque,
        [*]i32,
    ) callconv(.c) i32,
    strata_slot_pool_init: *const fn (*anyopaque, i32) callconv(.c) i32,
    strata_single_to_slot: *const fn (*anyopaque, i32, i32) callconv(.c) i32,
    strata_slot_to_single: *const fn (*anyopaque, i32, i32) callconv(.c) i32,
    strata_slot_step_batch: *const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        [*]const i32,
        [*]i32,
        ?[*]f32,
    ) callconv(.c) i32,
    strata_slot_spec_step_batch: *const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        [*]const i32,
        i32,
        [*]i32,
        [*]i32,
    ) callconv(.c) i32,
    strata_prefix_save: *const fn (*anyopaque, i32) callconv(.c) i32,
    strata_prefix_restore: *const fn (*anyopaque, i32) callconv(.c) i32,
    strata_prefix_free: *const fn (*anyopaque, i32) callconv(.c) void,
    strata_slot_prefix_save: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    strata_get_telemetry: *const fn (*anyopaque, *[CH_COUNT]f32, *[CH_COUNT]f32) callconv(.c) void,
    strata_get_stats: *const fn (*anyopaque, *RuntimeStats) callconv(.c) void,

    // Optional V12 / V12.6 / Device-Loop / Scale / Bench symbols
    strata_get_scale_info: ?*const fn (*anyopaque, *StrataScaleInfo) callconv(.c) void = null,
    strata_slot_prefill_batch: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        [*]const i32,
        [*]const i32,
        ?[*]i32,
        ?[*]f32,
    ) callconv(.c) i32 = null,
    strata_warmup_batch_graphs: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    strata_generate_batch: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        i32,
        [*]i32,
        ?*f64,
        ?*f64,
    ) callconv(.c) i32 = null,
    strata_set_batch_spec_params: ?*const fn (*anyopaque, f32, i32) callconv(.c) void = null,
    strata_clear_suffix_cache: ?*const fn (*anyopaque) callconv(.c) void = null,
    strata_set_prefill_chunk: ?*const fn (*anyopaque, i32) callconv(.c) void = null,
    strata_prefill_interruptible: ?*const fn (*anyopaque, [*]const i32, i32, i32, ?[*]f32, ?*const u8, ?*i32) callconv(.c) i32 = null,
    strata_set_prefill_profile: ?*const fn (*anyopaque, i32) callconv(.c) void = null,
    strata_set_qsa_enabled: ?*const fn (*anyopaque, i32) callconv(.c) void = null,
    strata_load_dflash2: ?*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32 = null,
    strata_set_dflash2_enabled: ?*const fn (*anyopaque, i32) callconv(.c) void = null,
    strata_load_loop_pack: ?*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32 = null,
    strata_load_solospec_adapter: ?*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32 = null,
    strata_get_solospec_status: ?*const fn (*anyopaque, [*]u8, i32) callconv(.c) i32 = null,
    strata_set_default_loop_passes: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_set_single_loop_passes: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_set_slot_loop_passes: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    strata_set_default_loop_cd_omega: ?*const fn (*anyopaque, f32) callconv(.c) f32 = null,
    strata_set_single_loop_cd_omega: ?*const fn (*anyopaque, f32) callconv(.c) f32 = null,
    strata_set_slot_loop_cd_omega: ?*const fn (*anyopaque, i32, f32) callconv(.c) f32 = null,
    strata_get_loop_info: ?*const fn (*anyopaque, ?*i32, ?*i32, ?*i32, ?*i32, ?*i32) callconv(.c) i32 = null,
    strata_set_loop_halt_eps: ?*const fn (*anyopaque, f32) callconv(.c) i32 = null,
    strata_set_loop_halt_eps_by_pass: ?*const fn (*anyopaque, i32, ?[*]const f32) callconv(.c) i32 = null,
    strata_slot_release: ?*const fn (*anyopaque, i32) callconv(.c) void = null,
    strata_get_vmm_stats: ?*const fn (*anyopaque, ?*i64, ?*i64, ?*i64, ?*i64) callconv(.c) i32 = null,
    strata_get_vmm_warm_cap: ?*const fn (*anyopaque) callconv(.c) i64 = null,
    strata_set_single_yarn: ?*const fn (*anyopaque, i32) callconv(.c) f32 = null,
    strata_set_slot_yarn: ?*const fn (*anyopaque, i32, i32) callconv(.c) f32 = null,
    strata_get_yarn_info: ?*const fn (*anyopaque, ?*f32, ?*f32, ?*i32) callconv(.c) i32 = null,
    strata_get_moe_info: ?*const fn (*anyopaque, ?*i32, ?*f32, ?*i32, ?*i32, ?*i64) callconv(.c) i32 = null,
    strata_hotswap_moe: ?*const fn (*anyopaque, i32, f32, i32, i32, i64, i64) callconv(.c) i32 = null,
    strata_sleep: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_wake_up: ?*const fn (*anyopaque) callconv(.c) i32 = null,
    strata_is_sleeping: ?*const fn (*anyopaque) callconv(.c) i32 = null,
    strata_resume_lm_head: ?*const fn (*anyopaque, ?[*]f32) callconv(.c) i32 = null,
    strata_get_cached_argmax: ?*const fn (*anyopaque) callconv(.c) i32 = null,
    strata_slot_set_cpu_suffix_hints_ex: ?*const fn (*anyopaque, i32, ?[*]const i32, i32, i32, i32, i32, i32) callconv(.c) i32 = null,
    strata_devloop_create: ?*const fn (*anyopaque, i32, ?[*]u8, i32) callconv(.c) ?*anyopaque = null,
    strata_devloop_destroy: ?*const fn (*anyopaque) callconv(.c) void = null,
    strata_devloop_last_error: ?*const fn (*anyopaque) callconv(.c) [*:0]const u8 = null,
    strata_devloop_buffers: ?*const fn (*anyopaque, ?*?*anyopaque, ?*?*anyopaque) callconv(.c) i32 = null,
    strata_devloop_launch: ?*const fn (
        *anyopaque,
        [*]const i32,
        i32,
        i32,
        i32,
        ?[*]const i32,
        i32,
    ) callconv(.c) i32 = null,
    strata_devloop_launch_decode: ?*const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        i32,
        ?[*]const i32,
        i32,
    ) callconv(.c) i32 = null,
    strata_devloop_finish: ?*const fn (
        *anyopaque,
        ?[*]i32,
        ?*i32,
        ?*i32,
        ?*f64,
        ?*f64,
    ) callconv(.c) i32 = null,

    // Optional V14 Ultrafast symbols (W3-QAD, W2 98K shortlist, Parseval union cap, sampled/fast verify)
    strata_set_w2_draft_lm_head: ?*const fn (
        *anyopaque,
        [*]const u8,
        i32,
        i32,
        i64,
        ?[*]const i32,
    ) callconv(.c) i32 = null,
    strata_load_w2_draft_lm_head_file: ?*const fn (
        *anyopaque,
        [*:0]const u8,
        i64,
        i32,
        i32,
        i64,
    ) callconv(.c) i32 = null,
    strata_set_moe_union_budget: ?*const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        f32,
    ) callconv(.c) void = null,
    strata_set_spec_verify_params: ?*const fn (
        *anyopaque,
        i32,
        f32,
        f32,
        i32,
    ) callconv(.c) void = null,
    strata_slot_spec_step_batch_ex: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        [*]const i32,
        i32,
        ?[*]const SlotSpecParams,
        [*]i32,
        [*]i32,
    ) callconv(.c) i32 = null,
    strata_slot_spec_last_noeos: ?*const fn (
        *anyopaque,
        i32,
        [*]i32,
    ) callconv(.c) i32 = null,
    strata_slot_spec_devloop: ?*const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const SlotSpecParams,
        ?[*]const i32,
        i32,
        i32,
        i32,
        [*]i32,
        ?*i32,
    ) callconv(.c) i32 = null,
    strata_slot_spec_devloop_batch: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        [*]const i32,
        i32,
        i32,
        [*]const i32,
        [*]const SlotSpecParams,
        ?[*]const i32,
        i32,
        [*]const i32,
        [*]const i32,
        i32,
        [*]i32,
        [*]i32,
        ?[*]i32,
    ) callconv(.c) i32 = null,
    strata_slot_ponder_on_fork: ?*const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const SlotSpecParams,
        ?[*]const i32,
        i32,
        i32,
        i32,
        f32,
        f32,
        [*]i32,
        ?*i32,
    ) callconv(.c) i32 = null,
    strata_slot_set_grammar_bitmaps: ?*const fn (
        *anyopaque,
        [*]const u32,
        i32,
        i32,
    ) callconv(.c) i32 = null,
    strata_slot_set_grammar_draft_cb: ?*const fn (
        *anyopaque,
        ?GrammarDraftCb,
        ?*anyopaque,
    ) callconv(.c) i32 = null,
    strata_seed_shared_sam: ?*const fn (
        *anyopaque,
        [*]const i32,
        i32,
    ) callconv(.c) i32 = null,

    // Optional Lane V Multimodal Vision + 3D M-RoPE symbols
    strata_load_vision: ?*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32 = null,
    strata_load_vision_ex: ?*const fn (*anyopaque, [*:0]const u8, i32) callconv(.c) i32 = null,
    strata_get_vision_mode: ?*const fn (*anyopaque) callconv(.c) i32 = null,
    strata_get_vision_info: ?*const fn (*anyopaque, ?*i32, ?*i32, ?*i32, ?*i32, ?*i64) callconv(.c) i32 = null,
    strata_vision_encode_image: ?*const fn (*anyopaque, [*]const f32, i32, i32, i32, [*]f32) callconv(.c) i32 = null,
    strata_prefill_vision: ?*const fn (
        *anyopaque,
        [*]const i32,
        i32,
        i32,
        ?[*]const i32,
        i32,
        ?[*]const f32,
        ?[*]const i32,
        i32,
        i32,
        ?[*]f32,
    ) callconv(.c) i32 = null,
    strata_slot_prefill_vision: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        i32,
        i32,
        ?[*]const i32,
        i32,
        ?[*]const f32,
        ?[*]const i32,
        i32,
        i32,
        ?[*]f32,
    ) callconv(.c) i32 = null,
    strata_set_rope_delta: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    // Strictly Opt-In Post-L2 PHOTON v5 (C=4/C=8 Prefill Turbo + Skip-KV NVFP4 + Tri-Criterion Selection + Batched Refresh + Sub-Window Adaptive-R + Multi-Rate C=8/C=4/C=1 + Decode LazyPHOTON)
    strata_load_photon: ?*const fn (*anyopaque, ?[*:0]const u8, i32, i32) callconv(.c) i32 = null,
    strata_load_photon_ex: ?*const fn (*anyopaque, ?[*:0]const u8, i32, i32, i32, i32, f32, i32) callconv(.c) i32 = null,
    strata_load_photon_c4: ?*const fn (*anyopaque, ?[*:0]const u8, f32) callconv(.c) i32 = null,
    strata_slot_prefill_photon: ?*const fn (*anyopaque, i32, [*]const i32, i32, i32, ?*i32, ?[*]f32) callconv(.c) i32 = null,
    strata_slot_prefill_photon_ex: ?*const fn (*anyopaque, i32, [*]const i32, i32, i32, f32, i32, ?*i32, ?[*]f32) callconv(.c) i32 = null,
    strata_slot_photon_lazy_tick: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_get_photon_info: ?*const fn (*anyopaque, ?*i32, ?*i32, ?*i32, ?*i32, ?*i64) callconv(.c) i32 = null,
    strata_get_photon_info_ex: ?*const fn (*anyopaque, ?*i32, ?*i32, ?*f32, ?*i32) callconv(.c) i32 = null,
    strata_get_photon_c4_info: ?*const fn (*anyopaque, ?*i32, ?*f32, ?*i64) callconv(.c) i32 = null,

    // Optional Tier 5B (NVMe Persistent Prefix-Cache Checkpoints) & Tier 2 (Grace 20-Core SoC) symbols
    strata_slot_prefix_state_bytes: ?*const fn (*anyopaque, i32, i32) callconv(.c) i64 = null,
    strata_slot_export_prefix_state: ?*const fn (*anyopaque, i32, i32, [*]u8, i64) callconv(.c) i64 = null,
    strata_slot_import_prefix_state: ?*const fn (*anyopaque, i32, [*]const u8, i64) callconv(.c) i32 = null,
    strata_slot_set_cpu_suffix_hints: ?*const fn (*anyopaque, i32, ?[*]const i32, i32) callconv(.c) i32 = null,
    strata_get_ple_host_ptr: ?*const fn (*anyopaque, ?*i64, ?*i32) callconv(.c) ?[*]const u8 = null,

    // Optional Wave 11 Hyperdrive telemetry symbol
    strata_get_hyperdrive_stats: ?*const fn (*anyopaque, *hyperdrive.HyperdriveCStats) callconv(.c) i32 = null,

    // Optional Qwen 4 Tier 2 Orbital C2C forced-block injection symbols (:8086 superluminal-only, non-TP)
    strata_qwen_orbital_init: ?*const fn (*anyopaque, u64, i32, i32, i32, i32) callconv(.c) i32 = null,
    strata_qwen_orbital_get_ring_ptr: ?*const fn (*anyopaque, ?*i32) callconv(.c) ?*anyopaque = null,
    strata_qwen_orbital_set_forced_blocks: ?*const fn (*anyopaque, i32, u64, ?[*]const u32, i32, i32, u32, u32) callconv(.c) i32 = null,
    strata_qwen_orbital_clear_slot: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_qwen_orbital_get_stats: ?*const fn (*anyopaque, *StrataQwenOrbitalStats) callconv(.c) i32 = null,
    strata_qwen_orbital_disable: ?*const fn (*anyopaque) callconv(.c) i32 = null,

    // Optional lossless KV prefix codec & async grammar mailbox symbols
    strata_set_kv_codec_mode: ?*const fn (?*anyopaque, i32, i32) callconv(.c) i32 = null,
    strata_get_kv_codec_stats: ?*const fn (?*anyopaque, *StrataKvCodecStats) callconv(.c) i32 = null,
    strata_get_grammar_mailbox_ptr: ?*const fn (?*anyopaque, *u64) callconv(.c) ?*anyopaque = null,
    strata_slot_set_async_grammar: ?*const fn (?*anyopaque, i32, u64, i32) callconv(.c) i32 = null,
    strata_slot_clear_async_grammar_carryover: ?*const fn (?*anyopaque, i32) callconv(.c) i32 = null,
    strata_get_grammar_mailbox_stats: ?*const fn (?*anyopaque, *StrataAsyncGrammarStats) callconv(.c) i32 = null,

    // Optional Wave 16-E Core-JEPA (INTACT + SADL + FlexiWorld) symbols

    // Optional Wave 23 Core-JEPA / SADL v2 + Cross-View INTACT symbols

    // Optional Wave 24 FERN O(d)-invariant Core-JEPA (polar_dir_only + spec_c1) symbols

    // Optional Wave 24 FERN Measure-Balanced Dual-Bank KV (-ln 2) + Hole-Free Adaptive Halting symbols
    strata_configure_fern_dual_bank: ?*const fn (
        *anyopaque,
        i32,
        i32,
        f32,
    ) callconv(.c) i32 = null,
    strata_get_fern_dual_bank_stats: ?*const fn (
        *anyopaque,
        ?*i64,
        ?*i64,
        ?*i64,
    ) callconv(.c) i32 = null,

    // Optional Wave 25A+25B Pass-Decoupled Expanded Targets & QAD Scale symbols

    pub fn open(path: []const u8) !StrataLib {
        // On Linux, pre-load cuBLAS or ROCm hipBLAS/hipBLASLt globally if present so GPU .so resolves smoothly
        if (builtin.os.tag == .linux) {
            const c = @cImport({
                @cInclude("dlfcn.h");
            });
            const cuda_cands = [_][:0]const u8{
                "/usr/local/cuda/lib64/libcublas.so",
                "/usr/local/cuda/lib64/libcublas.so.12",
                "/usr/local/cuda/lib64/libcublas.so.13",
            };
            for (cuda_cands) |cand| {
                if (c.dlopen(cand.ptr, c.RTLD_NOW | c.RTLD_GLOBAL) != null) break;
            }
            const rocm_cands = [_][]const [:0]const u8{
                &.{ "libhsa-runtime64.so", "libhsa-runtime64.so.1" },
                &.{ "libhipblas.so", "libhipblas.so.2", "libhipblas.so.3" },
                &.{ "libhipblaslt.so", "libhipblaslt.so.0", "libhipblaslt.so.1" },
            };
            var rocm_roots: [2][]const u8 = undefined;
            var n_rocm_roots: usize = 0;
            if (std.posix.getenv("ROCM_PATH")) |rp_raw| {
                const rp = std.mem.trimRight(u8, rp_raw, "/");
                if (rp.len > 0) {
                    rocm_roots[n_rocm_roots] = rp;
                    n_rocm_roots += 1;
                }
            }
            const default_rocm_root = "/opt/rocm";
            if (n_rocm_roots == 0 or !std.mem.eql(u8, rocm_roots[0], default_rocm_root)) {
                rocm_roots[n_rocm_roots] = default_rocm_root;
                n_rocm_roots += 1;
            }
            var rocm_path_buf: [std.fs.max_path_bytes]u8 = undefined;
            for (rocm_cands) |sonames| {
                var loaded = false;
                for (rocm_roots[0..n_rocm_roots]) |rocm_root| {
                    for (sonames) |soname| {
                        const cand = std.fmt.bufPrintZ(&rocm_path_buf, "{s}/lib/{s}", .{ rocm_root, soname }) catch continue;
                        if (c.dlopen(cand.ptr, c.RTLD_NOW | c.RTLD_GLOBAL) != null) {
                            loaded = true;
                            break;
                        }
                    }
                    if (loaded) break;
                }
            }
        }

        var lib = try std.DynLib.open(path);
        errdefer lib.close();

        return .{
            .handle = lib,
            .strata_create = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_create), "strata_create") orelse return error.MissingSymbol,
            .strata_destroy = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_destroy), "strata_destroy") orelse return error.MissingSymbol,
            .strata_reset = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_reset), "strata_reset") orelse return error.MissingSymbol,
            .strata_reset_cache_stats = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_reset_cache_stats), "strata_reset_cache_stats") orelse return error.MissingSymbol,
            .strata_step = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_step), "strata_step") orelse return error.MissingSymbol,
            .strata_prefill = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_prefill), "strata_prefill") orelse return error.MissingSymbol,
            .strata_spec_decode_stream = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_spec_decode_stream), "strata_spec_decode_stream") orelse return error.MissingSymbol,
            .strata_slot_pool_init = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_slot_pool_init), "strata_slot_pool_init") orelse return error.MissingSymbol,
            .strata_single_to_slot = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_single_to_slot), "strata_single_to_slot") orelse return error.MissingSymbol,
            .strata_slot_to_single = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_slot_to_single), "strata_slot_to_single") orelse return error.MissingSymbol,
            .strata_slot_step_batch = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_slot_step_batch), "strata_slot_step_batch") orelse return error.MissingSymbol,
            .strata_slot_spec_step_batch = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_slot_spec_step_batch), "strata_slot_spec_step_batch") orelse return error.MissingSymbol,
            .strata_prefix_save = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_prefix_save), "strata_prefix_save") orelse return error.MissingSymbol,
            .strata_prefix_restore = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_prefix_restore), "strata_prefix_restore") orelse return error.MissingSymbol,
            .strata_prefix_free = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_prefix_free), "strata_prefix_free") orelse return error.MissingSymbol,
            .strata_slot_prefix_save = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "strata_slot_prefix_save"),
            .strata_get_telemetry = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_get_telemetry), "strata_get_telemetry") orelse return error.MissingSymbol,
            .strata_get_stats = lib.lookup(@TypeOf(@as(StrataLib, undefined).strata_get_stats), "strata_get_stats") orelse return error.MissingSymbol,
            .strata_get_scale_info = lib.lookup(*const fn (*anyopaque, *StrataScaleInfo) callconv(.c) void, "strata_get_scale_info"),
            .strata_slot_prefill_batch = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, [*]const i32, [*]const i32, [*]const i32, ?[*]i32, ?[*]f32) callconv(.c) i32, "strata_slot_prefill_batch"),
            .strata_warmup_batch_graphs = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "strata_warmup_batch_graphs"),
            .strata_generate_batch = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, [*]const i32, i32, [*]i32, ?*f64, ?*f64) callconv(.c) i32, "strata_generate_batch"),
            .strata_set_batch_spec_params = lib.lookup(*const fn (*anyopaque, f32, i32) callconv(.c) void, "strata_set_batch_spec_params"),
            .strata_clear_suffix_cache = lib.lookup(*const fn (*anyopaque) callconv(.c) void, "strata_clear_suffix_cache"),
            .strata_set_prefill_chunk = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "strata_set_prefill_chunk"),
            .strata_prefill_interruptible = lib.lookup(*const fn (*anyopaque, [*]const i32, i32, i32, ?[*]f32, ?*const u8, ?*i32) callconv(.c) i32, "strata_prefill_interruptible"),
            .strata_set_prefill_profile = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "strata_set_prefill_profile"),
            .strata_set_qsa_enabled = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "strata_set_qsa_enabled"),
            .strata_load_dflash2 = lib.lookup(*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32, "strata_load_dflash2"),
            .strata_set_dflash2_enabled = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "strata_set_dflash2_enabled"),
            .strata_load_loop_pack = lib.lookup(*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32, "strata_load_loop_pack"),
            .strata_load_solospec_adapter = lib.lookup(*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32, "strata_load_solospec_adapter"),
            .strata_get_solospec_status = lib.lookup(*const fn (*anyopaque, [*]u8, i32) callconv(.c) i32, "strata_get_solospec_status"),
            .strata_set_default_loop_passes = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_set_default_loop_passes"),
            .strata_set_single_loop_passes = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_set_single_loop_passes"),
            .strata_set_slot_loop_passes = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "strata_set_slot_loop_passes"),
            .strata_set_default_loop_cd_omega = lib.lookup(*const fn (*anyopaque, f32) callconv(.c) f32, "strata_set_default_loop_cd_omega"),
            .strata_set_single_loop_cd_omega = lib.lookup(*const fn (*anyopaque, f32) callconv(.c) f32, "strata_set_single_loop_cd_omega"),
            .strata_set_slot_loop_cd_omega = lib.lookup(*const fn (*anyopaque, i32, f32) callconv(.c) f32, "strata_set_slot_loop_cd_omega"),
            .strata_get_loop_info = lib.lookup(*const fn (*anyopaque, ?*i32, ?*i32, ?*i32, ?*i32, ?*i32) callconv(.c) i32, "strata_get_loop_info"),
            .strata_set_loop_halt_eps = lib.lookup(*const fn (*anyopaque, f32) callconv(.c) i32, "strata_set_loop_halt_eps"),
            .strata_set_loop_halt_eps_by_pass = lib.lookup(*const fn (*anyopaque, i32, ?[*]const f32) callconv(.c) i32, "strata_set_loop_halt_eps_by_pass"),
            .strata_slot_release = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "strata_slot_release"),
            .strata_get_vmm_stats = lib.lookup(*const fn (*anyopaque, ?*i64, ?*i64, ?*i64, ?*i64) callconv(.c) i32, "strata_get_vmm_stats"),
            .strata_get_vmm_warm_cap = lib.lookup(*const fn (*anyopaque) callconv(.c) i64, "strata_get_vmm_warm_cap"),
            .strata_set_single_yarn = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) f32, "strata_set_single_yarn"),
            .strata_set_slot_yarn = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) f32, "strata_set_slot_yarn"),
            .strata_get_yarn_info = lib.lookup(*const fn (*anyopaque, ?*f32, ?*f32, ?*i32) callconv(.c) i32, "strata_get_yarn_info"),
            .strata_get_moe_info = lib.lookup(*const fn (*anyopaque, ?*i32, ?*f32, ?*i32, ?*i32, ?*i64) callconv(.c) i32, "strata_get_moe_info"),
            .strata_hotswap_moe = lib.lookup(*const fn (*anyopaque, i32, f32, i32, i32, i64, i64) callconv(.c) i32, "strata_hotswap_moe"),
            .strata_sleep = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_sleep"),
            .strata_wake_up = lib.lookup(*const fn (*anyopaque) callconv(.c) i32, "strata_wake_up"),
            .strata_is_sleeping = lib.lookup(*const fn (*anyopaque) callconv(.c) i32, "strata_is_sleeping"),
            .strata_resume_lm_head = lib.lookup(*const fn (*anyopaque, ?[*]f32) callconv(.c) i32, "strata_resume_lm_head"),
            .strata_get_cached_argmax = lib.lookup(*const fn (*anyopaque) callconv(.c) i32, "strata_get_cached_argmax"),
            .strata_slot_set_cpu_suffix_hints_ex = lib.lookup(*const fn (*anyopaque, i32, ?[*]const i32, i32, i32, i32, i32, i32) callconv(.c) i32, "strata_slot_set_cpu_suffix_hints_ex"),
            .strata_devloop_create = lib.lookup(*const fn (*anyopaque, i32, ?[*]u8, i32) callconv(.c) ?*anyopaque, "strata_devloop_create"),
            .strata_devloop_destroy = lib.lookup(*const fn (*anyopaque) callconv(.c) void, "strata_devloop_destroy"),
            .strata_devloop_last_error = lib.lookup(*const fn (*anyopaque) callconv(.c) [*:0]const u8, "strata_devloop_last_error"),
            .strata_devloop_buffers = lib.lookup(*const fn (*anyopaque, ?*?*anyopaque, ?*?*anyopaque) callconv(.c) i32, "strata_devloop_buffers"),
            .strata_devloop_launch = lib.lookup(*const fn (*anyopaque, [*]const i32, i32, i32, i32, ?[*]const i32, i32) callconv(.c) i32, "strata_devloop_launch"),
            .strata_devloop_launch_decode = lib.lookup(*const fn (*anyopaque, i32, i32, i32, i32, ?[*]const i32, i32) callconv(.c) i32, "strata_devloop_launch_decode"),
            .strata_devloop_finish = lib.lookup(*const fn (*anyopaque, ?[*]i32, ?*i32, ?*i32, ?*f64, ?*f64) callconv(.c) i32, "strata_devloop_finish"),
            .strata_set_w2_draft_lm_head = lib.lookup(*const fn (*anyopaque, [*]const u8, i32, i32, i64, ?[*]const i32) callconv(.c) i32, "strata_set_w2_draft_lm_head"),
            .strata_load_w2_draft_lm_head_file = lib.lookup(*const fn (*anyopaque, [*:0]const u8, i64, i32, i32, i64) callconv(.c) i32, "strata_load_w2_draft_lm_head_file"),
            .strata_set_moe_union_budget = lib.lookup(*const fn (*anyopaque, i32, i32, i32, f32) callconv(.c) void, "strata_set_moe_union_budget"),
            .strata_set_spec_verify_params = lib.lookup(*const fn (*anyopaque, i32, f32, f32, i32) callconv(.c) void, "strata_set_spec_verify_params"),
            .strata_slot_spec_step_batch_ex = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, [*]const i32, [*]const i32, i32, ?[*]const SlotSpecParams, [*]i32, [*]i32) callconv(.c) i32, "strata_slot_spec_step_batch_ex"),
            .strata_slot_spec_last_noeos = lib.lookup(*const fn (*anyopaque, i32, [*]i32) callconv(.c) i32, "strata_slot_spec_last_noeos"),
            .strata_slot_spec_devloop = lib.lookup(*const fn (*anyopaque, i32, i32, i32, i32, i32, i32, *const SlotSpecParams, ?[*]const i32, i32, i32, i32, [*]i32, ?*i32) callconv(.c) i32, "strata_slot_spec_devloop"),
            .strata_slot_spec_devloop_batch = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, [*]const i32, [*]const i32, i32, i32, [*]const i32, [*]const SlotSpecParams, ?[*]const i32, i32, [*]const i32, [*]const i32, i32, [*]i32, [*]i32, ?[*]i32) callconv(.c) i32, "strata_slot_spec_devloop_batch"),
            .strata_slot_ponder_on_fork = lib.lookup(*const fn (*anyopaque, i32, i32, i32, i32, i32, i32, *const SlotSpecParams, ?[*]const i32, i32, i32, i32, f32, f32, [*]i32, ?*i32) callconv(.c) i32, "strata_slot_ponder_on_fork"),
            .strata_slot_set_grammar_bitmaps = lib.lookup(*const fn (*anyopaque, [*]const u32, i32, i32) callconv(.c) i32, "strata_slot_set_grammar_bitmaps"),
            .strata_slot_set_grammar_draft_cb = lib.lookup(*const fn (*anyopaque, ?GrammarDraftCb, ?*anyopaque) callconv(.c) i32, "strata_slot_set_grammar_draft_cb"),
            .strata_seed_shared_sam = lib.lookup(*const fn (*anyopaque, [*]const i32, i32) callconv(.c) i32, "strata_seed_shared_sam"),
            .strata_load_vision = lib.lookup(*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32, "strata_load_vision"),
            .strata_load_vision_ex = lib.lookup(*const fn (*anyopaque, [*:0]const u8, i32) callconv(.c) i32, "strata_load_vision_ex"),
            .strata_get_vision_mode = lib.lookup(*const fn (*anyopaque) callconv(.c) i32, "strata_get_vision_mode"),
            .strata_get_vision_info = lib.lookup(*const fn (*anyopaque, ?*i32, ?*i32, ?*i32, ?*i32, ?*i64) callconv(.c) i32, "strata_get_vision_info"),
            .strata_vision_encode_image = lib.lookup(*const fn (*anyopaque, [*]const f32, i32, i32, i32, [*]f32) callconv(.c) i32, "strata_vision_encode_image"),
            .strata_prefill_vision = lib.lookup(*const fn (*anyopaque, [*]const i32, i32, i32, ?[*]const i32, i32, ?[*]const f32, ?[*]const i32, i32, i32, ?[*]f32) callconv(.c) i32, "strata_prefill_vision"),
            .strata_slot_prefill_vision = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, i32, ?[*]const i32, i32, ?[*]const f32, ?[*]const i32, i32, i32, ?[*]f32) callconv(.c) i32, "strata_slot_prefill_vision"),
            .strata_set_rope_delta = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "strata_set_rope_delta"),
            .strata_load_photon = lib.lookup(*const fn (*anyopaque, ?[*:0]const u8, i32, i32) callconv(.c) i32, "strata_load_photon"),
            .strata_load_photon_ex = lib.lookup(*const fn (*anyopaque, ?[*:0]const u8, i32, i32, i32, i32, f32, i32) callconv(.c) i32, "strata_load_photon_ex"),
            .strata_load_photon_c4 = lib.lookup(*const fn (*anyopaque, ?[*:0]const u8, f32) callconv(.c) i32, "strata_load_photon_c4"),
            .strata_slot_prefill_photon = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, i32, ?*i32, ?[*]f32) callconv(.c) i32, "strata_slot_prefill_photon"),
            .strata_slot_prefill_photon_ex = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, i32, f32, i32, ?*i32, ?[*]f32) callconv(.c) i32, "strata_slot_prefill_photon_ex"),
            .strata_slot_photon_lazy_tick = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_slot_photon_lazy_tick"),
            .strata_get_photon_info = lib.lookup(*const fn (*anyopaque, ?*i32, ?*i32, ?*i32, ?*i32, ?*i64) callconv(.c) i32, "strata_get_photon_info"),
            .strata_get_photon_info_ex = lib.lookup(*const fn (*anyopaque, ?*i32, ?*i32, ?*f32, ?*i32) callconv(.c) i32, "strata_get_photon_info_ex"),
            .strata_get_photon_c4_info = lib.lookup(*const fn (*anyopaque, ?*i32, ?*f32, ?*i64) callconv(.c) i32, "strata_get_photon_c4_info"),
            .strata_slot_prefix_state_bytes = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i64, "strata_slot_prefix_state_bytes"),
            .strata_slot_export_prefix_state = lib.lookup(*const fn (*anyopaque, i32, i32, [*]u8, i64) callconv(.c) i64, "strata_slot_export_prefix_state"),
            .strata_slot_import_prefix_state = lib.lookup(*const fn (*anyopaque, i32, [*]const u8, i64) callconv(.c) i32, "strata_slot_import_prefix_state"),
            .strata_slot_set_cpu_suffix_hints = lib.lookup(*const fn (*anyopaque, i32, ?[*]const i32, i32) callconv(.c) i32, "strata_slot_set_cpu_suffix_hints"),
            .strata_get_ple_host_ptr = lib.lookup(*const fn (*anyopaque, ?*i64, ?*i32) callconv(.c) ?[*]const u8, "strata_get_ple_host_ptr"),
            .strata_get_hyperdrive_stats = lib.lookup(*const fn (*anyopaque, *hyperdrive.HyperdriveCStats) callconv(.c) i32, "strata_get_hyperdrive_stats"),
            .strata_configure_fern_dual_bank = lib.lookup(*const fn (*anyopaque, i32, i32, f32) callconv(.c) i32, "strata_configure_fern_dual_bank"),
            .strata_get_fern_dual_bank_stats = lib.lookup(*const fn (*anyopaque, ?*i64, ?*i64, ?*i64) callconv(.c) i32, "strata_get_fern_dual_bank_stats"),
            .strata_qwen_orbital_init = lib.lookup(*const fn (*anyopaque, u64, i32, i32, i32, i32) callconv(.c) i32, "strata_qwen_orbital_init"),
            .strata_qwen_orbital_get_ring_ptr = lib.lookup(*const fn (*anyopaque, ?*i32) callconv(.c) ?*anyopaque, "strata_qwen_orbital_get_ring_ptr"),
            .strata_qwen_orbital_set_forced_blocks = lib.lookup(*const fn (*anyopaque, i32, u64, ?[*]const u32, i32, i32, u32, u32) callconv(.c) i32, "strata_qwen_orbital_set_forced_blocks"),
            .strata_qwen_orbital_clear_slot = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_qwen_orbital_clear_slot"),
            .strata_qwen_orbital_get_stats = lib.lookup(*const fn (*anyopaque, *StrataQwenOrbitalStats) callconv(.c) i32, "strata_qwen_orbital_get_stats"),
            .strata_qwen_orbital_disable = lib.lookup(*const fn (*anyopaque) callconv(.c) i32, "strata_qwen_orbital_disable"),
            .strata_set_kv_codec_mode = lib.lookup(*const fn (?*anyopaque, i32, i32) callconv(.c) i32, "strata_set_kv_codec_mode"),
            .strata_get_kv_codec_stats = lib.lookup(*const fn (?*anyopaque, *StrataKvCodecStats) callconv(.c) i32, "strata_get_kv_codec_stats"),
            .strata_get_grammar_mailbox_ptr = lib.lookup(*const fn (?*anyopaque, *u64) callconv(.c) ?*anyopaque, "strata_get_grammar_mailbox_ptr"),
            .strata_slot_set_async_grammar = lib.lookup(*const fn (?*anyopaque, i32, u64, i32) callconv(.c) i32, "strata_slot_set_async_grammar"),
            .strata_slot_clear_async_grammar_carryover = lib.lookup(*const fn (?*anyopaque, i32) callconv(.c) i32, "strata_slot_clear_async_grammar_carryover"),
            .strata_get_grammar_mailbox_stats = lib.lookup(*const fn (?*anyopaque, *StrataAsyncGrammarStats) callconv(.c) i32, "strata_get_grammar_mailbox_stats"),
        };
    }

    pub fn close(self: *StrataLib) void {
        self.handle.close();
    }
};

/// 80 B, align 8 — lossless KV prefix codec telemetry matching `engines/qwen/qwen_cabi.h`
/// and `engines/glimmer/glimmer_cabi.h`.
pub const StrataKvCodecStats = extern struct {
    mode: i32 align(8) = 0,
    green_ctx_active: i32 = 0,
    codec_sms: i32 = 0,
    reserved0: i32 = 0,
    encode_calls: u64 = 0,
    decode_calls: u64 = 0,
    raw_bytes_total: u64 = 0,
    compressed_bytes_total: u64 = 0,
    literal_fallbacks: u64 = 0,
    crc_errors: u64 = 0,
    encode_ms_total: f64 = 0.0,
    decode_ms_total: f64 = 0.0,
};

pub const GlimmerKvCodecStats = StrataKvCodecStats;

/// 64 B, align 8 — async C2C grammar mask mailbox telemetry matching
/// `engines/qwen/qwen_cabi.h` and `engines/glimmer/glimmer_wave8_cabi.h`.
pub const StrataAsyncGrammarStats = extern struct {
    initialized: i32 align(8) = 0,
    active_slots: i32 = 0,
    last_fail_closed: i32 = 0,
    max_compact_rows: i32 = 0,
    req_epoch: u64 = 0,
    resp_epoch: u64 = 0,
    gpu_wait_hits: u64 = 0,
    gpu_wait_stalls: u64 = 0,
    gpu_timeouts: u64 = 0,
    gpu_wait_ns_total: u64 = 0,
};

pub const GlimmerAsyncGrammarStats = StrataAsyncGrammarStats;

comptime {
    if (@sizeOf(StrataKvCodecStats) != 80 or
        @alignOf(StrataKvCodecStats) != 8 or
        @offsetOf(StrataKvCodecStats, "mode") != 0 or
        @offsetOf(StrataKvCodecStats, "green_ctx_active") != 4 or
        @offsetOf(StrataKvCodecStats, "codec_sms") != 8 or
        @offsetOf(StrataKvCodecStats, "reserved0") != 12 or
        @offsetOf(StrataKvCodecStats, "encode_calls") != 16 or
        @offsetOf(StrataKvCodecStats, "decode_calls") != 24 or
        @offsetOf(StrataKvCodecStats, "raw_bytes_total") != 32 or
        @offsetOf(StrataKvCodecStats, "compressed_bytes_total") != 40 or
        @offsetOf(StrataKvCodecStats, "literal_fallbacks") != 48 or
        @offsetOf(StrataKvCodecStats, "crc_errors") != 56 or
        @offsetOf(StrataKvCodecStats, "encode_ms_total") != 64 or
        @offsetOf(StrataKvCodecStats, "decode_ms_total") != 72)
    {
        @compileError("StrataKvCodecStats ABI layout mismatch vs engines/qwen/qwen_cabi.h");
    }
    if (@sizeOf(StrataAsyncGrammarStats) != 64 or
        @alignOf(StrataAsyncGrammarStats) != 8 or
        @offsetOf(StrataAsyncGrammarStats, "initialized") != 0 or
        @offsetOf(StrataAsyncGrammarStats, "active_slots") != 4 or
        @offsetOf(StrataAsyncGrammarStats, "last_fail_closed") != 8 or
        @offsetOf(StrataAsyncGrammarStats, "max_compact_rows") != 12 or
        @offsetOf(StrataAsyncGrammarStats, "req_epoch") != 16 or
        @offsetOf(StrataAsyncGrammarStats, "resp_epoch") != 24 or
        @offsetOf(StrataAsyncGrammarStats, "gpu_wait_hits") != 32 or
        @offsetOf(StrataAsyncGrammarStats, "gpu_wait_stalls") != 40 or
        @offsetOf(StrataAsyncGrammarStats, "gpu_timeouts") != 48 or
        @offsetOf(StrataAsyncGrammarStats, "gpu_wait_ns_total") != 56)
    {
        @compileError("StrataAsyncGrammarStats ABI layout mismatch vs engines/qwen/qwen_cabi.h");
    }
}

test "C ABI struct layout assertions" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(TensorSpec));
    try std.testing.expectEqual(@as(usize, 1496), @sizeOf(LayerSpec));
    try std.testing.expectEqual(@as(usize, 2480), @sizeOf(Qwen38Config));
    try std.testing.expectEqual(@as(usize, 128), @offsetOf(Qwen38Config, "ple_multipliers"));
    try std.testing.expectEqual(@as(usize, 448), @offsetOf(Qwen38Config, "is_neutr"));
    try std.testing.expectEqual(@as(usize, 472), @offsetOf(Qwen38Config, "tok_embd"));
    try std.testing.expectEqual(@as(usize, 712), @offsetOf(Qwen38Config, "cache_policy"));
    try std.testing.expectEqual(@as(usize, 968), @offsetOf(Qwen38Config, "mtp_layer"));
    try std.testing.expectEqual(@as(usize, 2464), @offsetOf(Qwen38Config, "use_q8x2"));
    try std.testing.expectEqual(@as(usize, 2472), @offsetOf(Qwen38Config, "mtp_draft_vocab"));
    try std.testing.expectEqual(@as(usize, 2476), @offsetOf(Qwen38Config, "tree_spec"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(SplinePack));
    try std.testing.expectEqual(@as(usize, 200), @sizeOf(RuntimeStats));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(StrataScaleInfo));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(SlotSpecParams));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(SlotSpecParams, "rng_seed"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(SlotSpecParams, "accept_top_k"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(SlotSpecParams, "think_mask_flags"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(SlotSpecParams, "mtp_sample"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(SlotSpecParams, "ban_tok_id"));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(SlotSpecParams, "grammar_row_base"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(SlotSpecParams, "slot_max_k"));
}

// =============================================================================
// Muse Glimmer 1.5 C ABI (libstrata_glimmer_cuda.so / glimmer/glimmer_cabi.h)
// =============================================================================

pub const GLIMMER_OK: i32 = 0;
pub const GLIMMER_ERR_INVALID_ARG: i32 = -1;
pub const GLIMMER_ERR_OOM: i32 = -2;
pub const GLIMMER_ERR_IO: i32 = -3;
pub const GLIMMER_ERR_BAD_FORMAT: i32 = -4;
pub const GLIMMER_ERR_CUDA: i32 = -5;
pub const GLIMMER_ERR_UNSUPPORTED: i32 = -6;
pub const GLIMMER_ERR_BUFFER_SMALL: i32 = -7;
pub const GLIMMER_ERR_STATE: i32 = -8;

pub const GLIMMER_FLAG_NVFP4_W4A4_MLP: u32 = 1 << 0;
pub const GLIMMER_FLAG_NVFP4_GLOBAL_KV: u32 = 1 << 1;
pub const GLIMMER_FLAG_FP8_GLOBAL_KV: u32 = 1 << 2;
pub const GLIMMER_FLAG_FP8_SWA_KV: u32 = 1 << 3;
pub const GLIMMER_FLAG_NEUTR_SPLINES: u32 = 1 << 4;
pub const GLIMMER_FLAG_NO_DFLASH: u32 = 1 << 5;
pub const GLIMMER_FLAG_NO_VIT: u32 = 1 << 6;
pub const GLIMMER_FLAG_VMM_KV: u32 = 1 << 7;
pub const GLIMMER_FLAG_ODIRECT_LOAD: u32 = 1 << 8;
pub const GLIMMER_FLAG_NO_SAM: u32 = 1 << 9;
pub const GLIMMER_FLAG_NO_GRAPHS: u32 = 1 << 10;
pub const GLIMMER_FLAG_NO_LM_SHORTLIST: u32 = 1 << 11;
pub const GLIMMER_FLAG_DETERMINISTIC: u32 = 1 << 12;
pub const GLIMMER_FLAG_DYNAMIC_A4_MLP: u32 = 1 << 13;
pub const GLIMMER_FLAG_EAGER_VIT: u32 = 1 << 14;

pub const GLIMMER_HYPERDRIVE_OFF: i32 = 0;
pub const GLIMMER_HYPERDRIVE_SAFE: i32 = 1;
pub const GLIMMER_HYPERDRIVE_TURBO: i32 = 2;
pub const GLIMMER_HYPERDRIVE_EXTREME: i32 = 3;

pub const GLIMMER_MAX_TEXT_LAYERS: usize = 64;
pub const GLIMMER_MAX_VISION_LAYERS: usize = 64;
pub const GLIMMER_MAX_DFLASH_LAYERS: usize = 8;
pub const GLIMMER_MAX_DFLASH_TAPS: usize = 8;
pub const GLIMMER_MAX_EOS_TOKENS: usize = 8;

// Binary-identical aliases matching compile-time static_asserts in glimmer_cabi.h
pub const GlimmerSplinePack = SplinePack;

pub const GlimmerVisionConfig = extern struct {
    num_hidden_layers: i32 = 50,
    hidden_size: i32 = 1536,
    intermediate_size: i32 = 8960,
    num_attention_heads: i32 = 16,
    head_dim: i32 = 96,
    patch_size: i32 = 14,
    patch_temporal: i32 = 2,
    merge_size: i32 = 2,
    pos_emb_height: i32 = 32,
    pos_emb_width: i32 = 32,
    max_position_embeddings: i32 = 1024,
    use_ij_pos_encoding: i32 = 1,
    video_compression_ratio: i32 = 4,
    out_hidden_size: i32 = 6144,
    projector_hidden_size: i32 = 4096,
    layer_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    layer_types: [GLIMMER_MAX_VISION_LAYERS]i32 = [_]i32{0} ** GLIMMER_MAX_VISION_LAYERS,
};

pub const GlimmerDFlashConfig = extern struct {
    enabled: i32 = 0,
    num_hidden_layers: i32 = 5,
    hidden_size: i32 = 6656,
    intermediate_size: i32 = 19968,
    num_attention_heads: i32 = 32,
    num_key_value_heads: i32 = 8,
    head_dim: i32 = 128,
    sliding_window: i32 = 2048,
    block_size: i32 = 16,
    mask_token_id: i32 = 201818,
    n_taps: i32 = 5,
    target_layer_ids: [GLIMMER_MAX_DFLASH_TAPS]i32 = .{ 1, 13, 25, 37, 49, 0, 0, 0 },
    conv_kernel_size: i32 = 2,
    conv_group_size: i32 = 16,
    selector_rank: i32 = 256,
    selector_top_k: i32 = 16,
    is_causal: i32 = 0,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500000.0,
};

pub const GlimmerConfig = extern struct {
    hidden_size: i32 = 6656,
    num_hidden_layers: i32 = 52,
    intermediate_size: i32 = 19968,
    num_attention_heads: i32 = 32,
    num_key_value_heads: i32 = 2,
    head_dim: i32 = 128,
    vocab_size: i32 = 202048,
    sliding_window: i32 = 2048,
    max_position_embeddings: i32 = 1048576,
    tie_word_embeddings: i32 = 0,

    layer_types: [GLIMMER_MAX_TEXT_LAYERS]i32 = [_]i32{0} ** GLIMMER_MAX_TEXT_LAYERS,
    layer_rope_theta: [GLIMMER_MAX_TEXT_LAYERS]f32 = [_]f32{0.0} ** GLIMMER_MAX_TEXT_LAYERS,

    rope_theta: f32 = 500000.0,
    qk_scale_factor: f32 = 3.87,
    attn_scale: f32 = 0.3420629032064132,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    output_multiplier: f64 = 0.19611613513818404,
    final_logit_softcapping: f32 = 20.0,

    bos_token_id: i32 = 200000,
    n_eos_tokens: i32 = 2,
    eos_token_ids: [GLIMMER_MAX_EOS_TOKENS]i32 = .{ 200001, 200008, 0, 0, 0, 0, 0, 0 },
    pad_token_id: i32 = 200018,
    image_token_id: i32 = 200092,
    video_token_id: i32 = 200091,

    mlp_is_w4a4_nvfp4: i32 = 1,
    attn_is_w4a16_nvfp4: i32 = 1,
    has_vision_tower: i32 = 1,

    vision: GlimmerVisionConfig = .{},
    dflash: GlimmerDFlashConfig = .{},
};

pub const GlimmerSamplingParams = extern struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: i32 = 0,
    min_p: f32 = 0.0,
    repeat_penalty: f32 = 1.0,
    reserved0: i32 = 0,
    seed: u64 = 0,
};

pub const GlimmerTelemetry = extern struct {
    prefill_tok_s: f64 = 0.0,
    decode_tok_s: f64 = 0.0,
    prefill_ms_total: f64 = 0.0,
    decode_ms_total: f64 = 0.0,
    prefill_tokens_total: u64 = 0,
    decode_tokens_total: u64 = 0,

    spec_rounds: u64 = 0,
    drafts_offered: u64 = 0,
    drafts_accepted: u64 = 0,
    ngram_hits: u64 = 0,
    sam_hits: u64 = 0,
    mean_accept_len: f64 = 0.0,

    unsafe_excess_total: f64 = 0.0,
    unsafe_excess_16: [16]f32 = [_]f32{0.0} ** 16,
    tail_excess_16: [16]f32 = [_]f32{0.0} ** 16,

    vram_bytes: u64 = 0,
    kv_mib: f64 = 0.0,
    graph_captured: i32 = 0,
    hyperdrive_mode: i32 = 0,
    reserved_pad0: i32 = 0,
    active_slots: i32 = 0,
    seq_len: i32 = 0,
    has_dflash: i32 = 0,
    has_vit: i32 = 0,
    reserved0: i32 = 0,
};

pub const GLIMMER_KV_MODE_FULL_VMM: i32 = 0;
pub const GLIMMER_KV_MODE_QSA: i32 = 1;
pub const GLIMMER_KV_MODE_ORBITAL_QSA: i32 = 2;
pub const GLIMMER_KV_MODE_NARMER_NOPE: i32 = 3;
pub const GLIMMER_KV_MODE_KIVI2: i32 = 4;
pub const GLIMMER_KV_MODE_KEEPKV_20_80: i32 = 5;
pub const GLIMMER_KV_MODE_NARMER_ORBITAL: i32 = 6;
pub const GLIMMER_KV_MODE_ORBITAL_KIVI2: i32 = 7;

pub const GlimmerWave5Telemetry = extern struct {
    kv_mode: i32 = 0,
    qsa_enabled: i32 = 0,
    cascade_df2_enabled: i32 = 0,
    max_context: i32 = 0,
    vmm_used_mib: f64 = 0.0,
    nvme_spilled_mib: f64 = 0.0,
    cascade_m16_steps: u64 = 0,
    cascade_m32_df2_steps: u64 = 0,
    cascade_m32_sam_steps: u64 = 0,
    orbital_blocks_injected_total: u64 = 0,
    nope_gist_compactions_total: u64 = 0,
};

comptime {
    if (@sizeOf(GlimmerWave5Telemetry) != 72 or
        @offsetOf(GlimmerWave5Telemetry, "kv_mode") != 0 or
        @offsetOf(GlimmerWave5Telemetry, "qsa_enabled") != 4 or
        @offsetOf(GlimmerWave5Telemetry, "cascade_df2_enabled") != 8 or
        @offsetOf(GlimmerWave5Telemetry, "max_context") != 12 or
        @offsetOf(GlimmerWave5Telemetry, "vmm_used_mib") != 16 or
        @offsetOf(GlimmerWave5Telemetry, "nvme_spilled_mib") != 24 or
        @offsetOf(GlimmerWave5Telemetry, "cascade_m16_steps") != 32 or
        @offsetOf(GlimmerWave5Telemetry, "cascade_m32_df2_steps") != 40 or
        @offsetOf(GlimmerWave5Telemetry, "cascade_m32_sam_steps") != 48 or
        @offsetOf(GlimmerWave5Telemetry, "orbital_blocks_injected_total") != 56 or
        @offsetOf(GlimmerWave5Telemetry, "nope_gist_compactions_total") != 64)
    {
        @compileError("GlimmerWave5Telemetry ABI layout mismatch vs glimmer_cabi.h");
    }
}

pub const GlimmerHyperFlashStats = extern struct {
    enabled: i32 = 0,
    max_hops: i32 = 0,
    hyperflash_hop1_steps: u64 = 0,
    hyperflash_hop2_steps: u64 = 0,
    hyperflash_hop3_steps: u64 = 0,
    hyperflash_hop4_steps: u64 = 0,
    hyperflash_sam32_steps: u64 = 0,
    hyperflash_sam64_steps: u64 = 0,
    hyperflash_mean_hops: f64 = 0.0,
};

comptime {
    if (@sizeOf(GlimmerHyperFlashStats) != 64 or
        @offsetOf(GlimmerHyperFlashStats, "enabled") != 0 or
        @offsetOf(GlimmerHyperFlashStats, "max_hops") != 4 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_hop1_steps") != 8 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_hop2_steps") != 16 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_hop3_steps") != 24 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_hop4_steps") != 32 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_sam32_steps") != 40 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_sam64_steps") != 48 or
        @offsetOf(GlimmerHyperFlashStats, "hyperflash_mean_hops") != 56)
    {
        @compileError("GlimmerHyperFlashStats ABI layout mismatch vs glimmer_cabi.h");
    }
}

// =============================================================================
// Wave 8 Unified C-ABI Constants & POD Structs (`glimmer/glimmer_wave8_cabi.h`)
// =============================================================================

/// Bits  0..15 : Strictly LOSSLESS (0.000000 KL / 0 ULP) — permitted on :8085 & :8086
pub const GLIMMER_W8_FLAG_STREAMK_GEMM: u64 = 1 << 0;
pub const GLIMMER_W8_FLAG_PDL_ATTN: u64 = 1 << 1;
pub const GLIMMER_W8_FLAG_LM_UNIFIED: u64 = 1 << 2;
pub const GLIMMER_W8_FLAG_ADAPTIVE_K_STAR: u64 = 1 << 3;
pub const GLIMMER_W8_FLAG_TREE64_OMNITRIE: u64 = 1 << 4;
pub const GLIMMER_W8_FLAG_CHUNKED_BATCH_B64: u64 = 1 << 5;
pub const GLIMMER_W8_FLAG_WARP_PDA_SPLICE: u64 = 1 << 6;
pub const GLIMMER_W8_FLAG_GPU_PENALTIES: u64 = 1 << 7;
pub const GLIMMER_W8_FLAG_ASYNC_GRAMMAR: u64 = 1 << 8;

pub const GLIMMER_W8_LOSSLESS_MASK: u64 = 0x0000_0000_0000_FFFF;
pub const GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS: u64 =
    GLIMMER_W8_FLAG_STREAMK_GEMM |
    GLIMMER_W8_FLAG_PDL_ATTN |
    GLIMMER_W8_FLAG_LM_UNIFIED |
    GLIMMER_W8_FLAG_ADAPTIVE_K_STAR |
    GLIMMER_W8_FLAG_WARP_PDA_SPLICE |
    GLIMMER_W8_FLAG_GPU_PENALTIES;

/// Bits 16..23 : Strictly SUPERLUMINAL (KL > 0) — HARD-REJECTED on :8085 (rc = -2)
pub const GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV: u64 = 1 << 16;
pub const GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA: u64 = 1 << 17;
pub const GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE: u64 = 1 << 18;
/// Wave 11 :8086-ONLY Superluminal flags (strictly inside bits 19..23 of GLIMMER_W8_SUPERLUMINAL_MASK)
pub const GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K: u64 = 1 << 19;
pub const GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L: u64 = 1 << 20;
pub const GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO: u64 = 1 << 21;
pub const GLIMMER_W11_FLAG_SUPER_EXL3_MLP: u64 = 1 << 22;
pub const GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE: u64 = 1 << 23;
pub const GLIMMER_W11_ALL_SUPER_FLAGS: u64 =
    GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K |
    GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L |
    GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO |
    GLIMMER_W11_FLAG_SUPER_EXL3_MLP |
    GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE;
pub const GLIMMER_W8_SUPERLUMINAL_MASK: u64 = 0x0000_0000_00FF_0000;
pub const GLIMMER_W11_MFLASH_TIER_MAGIC: u32 = 0x4F52_4253; // "ORBS" (:8086 ONLY)
pub const GLIMMER_W11_EXL3_TIER_MAGIC: u32 = 0x5355_5052; // "SUPR" (:8086 ONLY)

/// Wave 8 C-ABI error codes
pub const GLIMMER_W8_OK: i32 = 0;
pub const GLIMMER_W8_ERR_INVALID: i32 = -1;
pub const GLIMMER_W8_ERR_SUPER_DENIED: i32 = -2;
pub const GLIMMER_W8_ERR_UNSUPPORTED: i32 = -3;
pub const GLIMMER_W8_ERR_IO: i32 = -4;
pub const GLIMMER_W8_ERR_CUDA: i32 = -5;

/// Effort levels passed to `glimmer_wave8_set_slot_draft_k_hint`
pub const GLIMMER_EFFORT_NONE: i32 = 0;
pub const GLIMMER_EFFORT_LOW: i32 = 1;
pub const GLIMMER_EFFORT_MEDIUM: i32 = 2;
pub const GLIMMER_EFFORT_HIGH: i32 = 3;
pub const GLIMMER_EFFORT_XHIGH: i32 = 4;

/// Exact byte-size constants locked across CUDA and Zig
pub const GLIMMER_W8_MAX_TOP_LOGPROBS: usize = 20;
pub const GLIMMER_W8_WARP_PDA_TABLE_BYTES: u32 = 144_256;
pub const GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES: u32 = 202_048;
pub const GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES: u32 = GLIMMER_W8_WARP_PDA_TABLE_BYTES + GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES;

comptime {
    const pda = @import("glimmer_grammar_pda.zig");
    if (GLIMMER_W8_WARP_PDA_TABLE_BYTES != @sizeOf(pda.WarpPdaTable)) {
        @compileError("GLIMMER_W8_WARP_PDA_TABLE_BYTES must equal @sizeOf(WarpPdaTable) (144,256 B)");
    }
    if (GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES != 202_048) {
        @compileError("GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES must equal 202,048 B");
    }
    if (GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES != @sizeOf(pda.WarpPdaTable) + 202_048) {
        @compileError("GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES must equal @sizeOf(WarpPdaTable) + 202,048 (346,304 B)");
    }
    if (GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES != @sizeOf(pda.WarpPdaWirePayload)) {
        @compileError("GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES must equal @sizeOf(WarpPdaWirePayload) (346,304 B)");
    }
}

/// 168 B, align 8 — exact mirror of `GlimmerWave8TopLogprobsResult` in `glimmer_wave8_cabi.h`
pub const GlimmerWave8TopLogprobsResult = extern struct {
    chosen_token_id: i32 align(8) = -1,
    chosen_logprob: f32 = 0.0,
    top_token_ids: [GLIMMER_W8_MAX_TOP_LOGPROBS]i32 = [_]i32{-1} ** GLIMMER_W8_MAX_TOP_LOGPROBS,
    top_logprobs: [GLIMMER_W8_MAX_TOP_LOGPROBS]f32 = [_]f32{0.0} ** GLIMMER_W8_MAX_TOP_LOGPROBS,
};

/// 32 B, align 16 — exact mirror of `GlimmerWave8SlotPenaltyConfig` in `glimmer_wave8_cabi.h`
pub const GlimmerWave8SlotPenaltyConfig = extern struct {
    repeat_penalty: f32 align(16) = 1.0,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    n_hist_unique: i32 = 0,
    n_bias: i32 = 0,
    hist_offset: i32 = 0,
    bias_offset: i32 = 0,
    max_hist_capacity: i32 = 0,
};

/// 128 B, align 8 — exact mirror of `GlimmerWave8Telemetry` in `glimmer_wave8_cabi.h`
pub const GlimmerWave8Telemetry = extern struct {
    active_flags: u64 = 0,
    streamk_gemm_dispatches: u64 = 0,
    pdl_attn_dispatches: u64 = 0,
    lm_unified_dispatches: u64 = 0,
    warp_pda_spliced_tokens: u64 = 0,
    warp_pda_masked_steps: u64 = 0,
    adaptive_k_star_overrides: u64 = 0,
    tree64_omnitrie_steps: u64 = 0,
    chunked_batch_steps: u64 = 0,
    gpu_penalty_steps: u64 = 0,
    top_logprobs_tokens: u64 = 0,
    mmap_brain_loads: u64 = 0,
    super_thought_gate_triggers: u64 = 0,
    super_turboquant_certified: u64 = 0,
    unsafe_excess_total: f64 = 0.0,
    sm_count: i32 = 0,
    active_k_star_slot0: i32 = 0,
};

/// 40 B, align 8 — exact mirror of `GlimmerWave11MFlashConfig` in `glimmer_wave8_cabi.h` / `strata_mflash_kv.cuh`
pub const GlimmerWave11MFlashConfig = extern struct {
    tier_magic: u32 align(8) = 0,
    hbm_pool_pages_4k: u32 = 0,
    tier_commit_hash: u64 = 0,
    max_nvme_bytes: u64 = 0,
    prefetch_lookahead: i32 = 2,
    use_gds_if_avail: i32 = 0,
    pin_scales_in_hbm: i32 = 1,
    reserved0: i32 = 0,
};

/// 128 B, align 8 — exact mirror of `GlimmerWave11Telemetry` in `glimmer_wave8_cabi.h` / `strata_mflash_kv.cuh`
pub const GlimmerWave11Telemetry = extern struct {
    mflash_hbm_hits: u64 align(8) = 0,
    mflash_hbm_misses: u64 = 0,
    mflash_prefetch_issued: u64 = 0,
    mflash_prefetch_useful: u64 = 0,
    mflash_late_miss_stalls: u64 = 0,
    ssd_4k_reads: u64 = 0,
    ssd_4k_writes: u64 = 0,
    tq2_pass2_fallbacks: u64 = 0,
    io_crc_errors: u64 = 0,
    ssd_read_amp_ratio: f64 = 0.0,
    avg_nvme_read_us: f64 = 0.0,
    unsafe_excess_total: f64 = 0.0,
    exl3_layers_active: i32 = 0,
    tq2_storage_active: i32 = 0,
    io_backend_mode: i32 = 0,
    pool_resident_pages: i32 = 0,
    reserved: [2]u64 = .{ 0, 0 },
};

/// 64 B, align 64 — exact mirror of `GlimmerKvIoSqEntry` in `strata_mflash_kv.cuh`
pub const GlimmerKvIoSqEntry = extern struct {
    page_key: u64 align(64) = 0,
    nvme_lba_4k: u64 = 0,
    tier_commit_hash: u64 = 0,
    gpu_epoch: u64 = 0,
    tier_magic: u32 = 0,
    frame_idx: u32 = 0,
    op_flags: u32 = 0,
    expected_crc32c: u32 = 0,
    seq_id: u32 = 0,
    reserved: [3]u32 = .{ 0, 0, 0 },
};

/// 64 B, align 64 — exact mirror of `GlimmerKvIoCqEntry` in `strata_mflash_kv.cuh`
pub const GlimmerKvIoCqEntry = extern struct {
    page_key: u64 align(64) = 0,
    tier_commit_hash: u64 = 0,
    frame_idx: u32 = 0,
    seq_id: u32 = 0,
    status: i32 = 0,
    actual_crc32c: u32 = 0,
    io_latency_ns: u64 = 0,
    reserved: [6]u32 = .{ 0, 0, 0, 0, 0, 0 },
};

/// 64 B, align 64 — exact mirror of `GlimmerKvIoRingHeader` in `strata_mflash_kv.cuh`
pub const GlimmerKvIoRingHeader = extern struct {
    sq_head: u32 align(64) = 0,
    sq_tail: u32 = 0,
    cq_head: u32 = 0,
    cq_tail: u32 = 0,
    ring_capacity: u32 = 0,
    ring_mask: u32 = 0,
    next_seq_id: u32 = 0,
    tier_magic: u32 = 0,
    tier_commit_hash: u64 = 0,
    reserved: [6]u32 = .{ 0, 0, 0, 0, 0, 0 },
};

/// Magic tag & limits for Qwen 4 Tier 2 Orbital C2C forced-block injection (`qwen_cabi.h`).
pub const STRATA_QWEN_ORBITAL_TIER_MAGIC: u32 = 0x4F52_4253; // "ORBS"
pub const STRATA_QWEN_ORBITAL_MAX_SLOTS: i32 = 64;
pub const STRATA_QWEN_ORBITAL_MAX_FORCED: usize = 128;
pub const STRATA_QWEN_ORBITAL_QSA_BLK_TOKENS: i32 = 4;

/// 576 B, align 64 — byte-identical mirror of `StrataQwenOrbitalForcedBlocks` in `engines/qwen/qwen_cabi.h`
/// (`struct StrataQwenOrbitalForcedBlocks`) and `glimmer_orbital_qsa.GlimmerOrbitalForcedBlocks`.
pub const StrataQwenOrbitalForcedBlocks = extern struct {
    seq_gen: u32 align(64) = 0,
    seq_commit: u32 = 0,
    tier_magic: u32 = 0,
    count: u32 = 0,
    tier_commit_hash: u64 = 0,
    slot_id: i32 = 0,
    query_pos: i32 = -1,
    checksum_xor: u32 = 0,
    flags: u32 = 0,
    max_l1_blk_hint: u32 = 0,
    reserved: [5]u32 = .{ 0, 0, 0, 0, 0 },
    blk_ids: [STRATA_QWEN_ORBITAL_MAX_FORCED]u32 = [_]u32{0} ** STRATA_QWEN_ORBITAL_MAX_FORCED,
};

/// 64 B, align 8 — exact mirror of `StrataQwenOrbitalStats` in `engines/qwen/qwen_cabi.h` (`struct StrataQwenOrbitalStats`).
pub const StrataQwenOrbitalStats = extern struct {
    orbital_blocks_injected_total: u64 align(8) = 0,
    orbital_calls_total: u64 = 0,
    orbital_evictions_total: u64 = 0,
    orbital_rejects_total: u64 = 0,
    tier_commit_hash: u64 = 0,
    tier_magic: u32 = 0,
    last_status: u32 = 0,
    enabled: i32 = 0,
    max_slots: i32 = 0,
    max_forced: i32 = 0,
    qsa_blk_tokens: i32 = 0,
};

comptime {
    if (@sizeOf(StrataQwenOrbitalForcedBlocks) != 576 or
        @alignOf(StrataQwenOrbitalForcedBlocks) != 64 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "seq_gen") != 0 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "seq_commit") != 4 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "tier_magic") != 8 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "count") != 12 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "tier_commit_hash") != 16 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "slot_id") != 24 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "query_pos") != 28 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "checksum_xor") != 32 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "flags") != 36 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "max_l1_blk_hint") != 40 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "reserved") != 44 or
        @offsetOf(StrataQwenOrbitalForcedBlocks, "blk_ids") != 64)
    {
        @compileError("StrataQwenOrbitalForcedBlocks ABI layout mismatch vs engines/qwen/qwen_cabi.h");
    }
    if (@sizeOf(StrataQwenOrbitalStats) != 64 or
        @alignOf(StrataQwenOrbitalStats) != 8 or
        @offsetOf(StrataQwenOrbitalStats, "orbital_blocks_injected_total") != 0 or
        @offsetOf(StrataQwenOrbitalStats, "orbital_calls_total") != 8 or
        @offsetOf(StrataQwenOrbitalStats, "orbital_evictions_total") != 16 or
        @offsetOf(StrataQwenOrbitalStats, "orbital_rejects_total") != 24 or
        @offsetOf(StrataQwenOrbitalStats, "tier_commit_hash") != 32 or
        @offsetOf(StrataQwenOrbitalStats, "tier_magic") != 40 or
        @offsetOf(StrataQwenOrbitalStats, "last_status") != 44 or
        @offsetOf(StrataQwenOrbitalStats, "enabled") != 48 or
        @offsetOf(StrataQwenOrbitalStats, "max_slots") != 52 or
        @offsetOf(StrataQwenOrbitalStats, "max_forced") != 56 or
        @offsetOf(StrataQwenOrbitalStats, "qsa_blk_tokens") != 60)
    {
        @compileError("StrataQwenOrbitalStats ABI layout mismatch vs engines/qwen/qwen_cabi.h");
    }
}

/// Magic tag for Wave 12 Glimmer-PHOTON (`GHF1`) config (`"ORBS"`, :8086 ONLY).
pub const GLIMMER_W12_PHOTON_TIER_MAGIC: u32 = 0x4F52_4253;

/// 32 B, align 8 — exact mirror of `GlimmerWave12PhotonConfig` in `glimmer/glimmer_wave8_cabi.h` (`struct GlimmerWave12PhotonConfig`).
pub const GlimmerWave12PhotonConfig = extern struct {
    tier_magic: u32 align(8) = 0,
    flags: u32 = 0,
    tier_commit_hash: u64 = 0,
    win_tokens: i32 = 0,
    tail_exact: i32 = 0,
    enable_teacher_taps: i32 = 0,
    reserved0: i32 = 0,
};

/// 40 B, align 8 — exact mirror of `GlimmerWave12Orb2SpliceConfig` in `glimmer_wave8_cabi.h`.
pub const GlimmerWave12Orb2SpliceConfig = extern struct {
    tier_magic: u32 align(8) = 0,
    stored_rec_crc32: u32 = 0,
    expected_tier_commit_hash: u64 = 0,
    active_vit_hash: u64 = 0,
    dst_start_tok: i32 = 0,
    system_prefix_end: i32 = 0,
    expected_placeholder_tok: i32 = 0,
    reserved0: i32 = 0,
};

/// 48 B, align 8 — exact mirror of `GlimmerVisionCacheStats` in `glimmer/glimmer_cabi.h`.
pub const GlimmerVisionCacheStats = extern struct {
    enabled: i32 align(8) = 0,
    entries: i32 = 0,
    max_bytes: u64 = 0,
    current_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
};

/// 32 B, align 8 — exact mirror of `GlimmerSelectiveKvConfig` in `glimmer/glimmer_wave8_cabi.h`.
pub const GlimmerSelectiveKvConfig = extern struct {
    tier_magic: u32 align(8) = GLIMMER_W11_MFLASH_TIER_MAGIC,
    flags: u32 = 0,
    tier_commit_hash: u64 = 0,
    kl_budget: f32 = 0.05,
    block_size: i32 = 64,
    top_p_blocks: i32 = 32,
    eta_summary: i32 = 1,
};

/// 64 B, align 8 — exact mirror of `GlimmerSelectiveKvTelemetry` in `glimmer/glimmer_wave8_cabi.h`.
pub const GlimmerSelectiveKvTelemetry = extern struct {
    active: i32 align(8) = 0,
    block_size: i32 = 0,
    top_p_blocks: i32 = 0,
    eta_summary: i32 = 0,
    kl_budget: f64 = 0.0,
    max_observed_kl_bound: f64 = 0.0,
    steps_evaluated: u64 = 0,
    steps_certified: u64 = 0,
    steps_fallback_exact: u64 = 0,
    reserved0: u64 = 0,
};

comptime {
    if ((GLIMMER_W11_ALL_SUPER_FLAGS & GLIMMER_W8_LOSSLESS_MASK) != 0) {
        @compileError("HARD DUAL-PORT FIREWALL: Wave 11 flags MUST NEVER intersect GLIMMER_W8_LOSSLESS_MASK");
    }
    if ((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_LOSSLESS_MASK) == 0 or
        (GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_SUPERLUMINAL_MASK) != 0)
    {
        @compileError("GLIMMER_W8_FLAG_ASYNC_GRAMMAR must lie strictly inside GLIMMER_W8_LOSSLESS_MASK");
    }
    if ((GLIMMER_W11_ALL_SUPER_FLAGS & ~GLIMMER_W8_SUPERLUMINAL_MASK) != 0) {
        @compileError("HARD DUAL-PORT FIREWALL: Wave 11 flags MUST lie strictly inside GLIMMER_W8_SUPERLUMINAL_MASK");
    }
    if (@sizeOf(GlimmerWave11MFlashConfig) != 40 or
        @alignOf(GlimmerWave11MFlashConfig) != 8 or
        @offsetOf(GlimmerWave11MFlashConfig, "tier_commit_hash") != 8 or
        @offsetOf(GlimmerWave11MFlashConfig, "reserved0") != 36)
    {
        @compileError("GlimmerWave11MFlashConfig ABI layout mismatch vs strata_mflash_kv.cuh");
    }
    if (@sizeOf(GlimmerWave11Telemetry) != 128 or
        @alignOf(GlimmerWave11Telemetry) != 8 or
        @offsetOf(GlimmerWave11Telemetry, "unsafe_excess_total") != 88 or
        @offsetOf(GlimmerWave11Telemetry, "exl3_layers_active") != 96 or
        @offsetOf(GlimmerWave11Telemetry, "pool_resident_pages") != 108)
    {
        @compileError("GlimmerWave11Telemetry ABI layout mismatch vs strata_mflash_kv.cuh");
    }
    if (@sizeOf(GlimmerKvIoSqEntry) != 64 or @alignOf(GlimmerKvIoSqEntry) != 64 or
        @sizeOf(GlimmerKvIoCqEntry) != 64 or @alignOf(GlimmerKvIoCqEntry) != 64 or
        @sizeOf(GlimmerKvIoRingHeader) != 64 or @alignOf(GlimmerKvIoRingHeader) != 64)
    {
        @compileError("Wave 11 64B SQ/CQ/RingHeader ABI layout mismatch vs strata_mflash_kv.cuh");
    }
    if (@sizeOf(GlimmerWave12PhotonConfig) != 32 or
        @alignOf(GlimmerWave12PhotonConfig) != 8 or
        @offsetOf(GlimmerWave12PhotonConfig, "tier_magic") != 0 or
        @offsetOf(GlimmerWave12PhotonConfig, "flags") != 4 or
        @offsetOf(GlimmerWave12PhotonConfig, "tier_commit_hash") != 8 or
        @offsetOf(GlimmerWave12PhotonConfig, "win_tokens") != 16 or
        @offsetOf(GlimmerWave12PhotonConfig, "tail_exact") != 20 or
        @offsetOf(GlimmerWave12PhotonConfig, "enable_teacher_taps") != 24 or
        @offsetOf(GlimmerWave12PhotonConfig, "reserved0") != 28)
    {
        @compileError("GlimmerWave12PhotonConfig ABI layout mismatch vs glimmer_wave8_cabi.h");
    }
    if (@sizeOf(GlimmerVisionCacheStats) != 48 or
        @alignOf(GlimmerVisionCacheStats) != 8 or
        @offsetOf(GlimmerVisionCacheStats, "max_bytes") != 8 or
        @offsetOf(GlimmerVisionCacheStats, "hits") != 24 or
        @offsetOf(GlimmerVisionCacheStats, "evictions") != 40)
    {
        @compileError("GlimmerVisionCacheStats ABI layout mismatch vs glimmer_cabi.h");
    }
    if (@sizeOf(GlimmerSelectiveKvConfig) != 32 or
        @alignOf(GlimmerSelectiveKvConfig) != 8 or
        @offsetOf(GlimmerSelectiveKvConfig, "tier_commit_hash") != 8 or
        @offsetOf(GlimmerSelectiveKvConfig, "kl_budget") != 16 or
        @offsetOf(GlimmerSelectiveKvConfig, "eta_summary") != 28)
    {
        @compileError("GlimmerSelectiveKvConfig ABI layout mismatch vs glimmer_wave8_cabi.h");
    }
    if (@sizeOf(GlimmerSelectiveKvTelemetry) != 64 or
        @alignOf(GlimmerSelectiveKvTelemetry) != 8 or
        @offsetOf(GlimmerSelectiveKvTelemetry, "kl_budget") != 16 or
        @offsetOf(GlimmerSelectiveKvTelemetry, "steps_evaluated") != 32 or
        @offsetOf(GlimmerSelectiveKvTelemetry, "steps_fallback_exact") != 48)
    {
        @compileError("GlimmerSelectiveKvTelemetry ABI layout mismatch vs glimmer_wave8_cabi.h");
    }
}

comptime {
    if (@sizeOf(GlimmerWave8TopLogprobsResult) != 168 or
        @alignOf(GlimmerWave8TopLogprobsResult) != 8 or
        @offsetOf(GlimmerWave8TopLogprobsResult, "chosen_token_id") != 0 or
        @offsetOf(GlimmerWave8TopLogprobsResult, "chosen_logprob") != 4 or
        @offsetOf(GlimmerWave8TopLogprobsResult, "top_token_ids") != 8 or
        @offsetOf(GlimmerWave8TopLogprobsResult, "top_logprobs") != 88)
    {
        @compileError("GlimmerWave8TopLogprobsResult ABI layout mismatch vs glimmer_wave8_cabi.h");
    }
    if (@sizeOf(GlimmerWave8SlotPenaltyConfig) != 32 or
        @alignOf(GlimmerWave8SlotPenaltyConfig) != 16 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "repeat_penalty") != 0 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "presence_penalty") != 4 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "frequency_penalty") != 8 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "n_hist_unique") != 12 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "n_bias") != 16 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "hist_offset") != 20 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "bias_offset") != 24 or
        @offsetOf(GlimmerWave8SlotPenaltyConfig, "max_hist_capacity") != 28)
    {
        @compileError("GlimmerWave8SlotPenaltyConfig ABI layout mismatch vs glimmer_wave8_cabi.h");
    }
    if (@sizeOf(GlimmerWave8Telemetry) != 128 or
        @alignOf(GlimmerWave8Telemetry) != 8 or
        @offsetOf(GlimmerWave8Telemetry, "active_flags") != 0 or
        @offsetOf(GlimmerWave8Telemetry, "streamk_gemm_dispatches") != 8 or
        @offsetOf(GlimmerWave8Telemetry, "pdl_attn_dispatches") != 16 or
        @offsetOf(GlimmerWave8Telemetry, "lm_unified_dispatches") != 24 or
        @offsetOf(GlimmerWave8Telemetry, "warp_pda_spliced_tokens") != 32 or
        @offsetOf(GlimmerWave8Telemetry, "warp_pda_masked_steps") != 40 or
        @offsetOf(GlimmerWave8Telemetry, "adaptive_k_star_overrides") != 48 or
        @offsetOf(GlimmerWave8Telemetry, "tree64_omnitrie_steps") != 56 or
        @offsetOf(GlimmerWave8Telemetry, "chunked_batch_steps") != 64 or
        @offsetOf(GlimmerWave8Telemetry, "gpu_penalty_steps") != 72 or
        @offsetOf(GlimmerWave8Telemetry, "top_logprobs_tokens") != 80 or
        @offsetOf(GlimmerWave8Telemetry, "mmap_brain_loads") != 88 or
        @offsetOf(GlimmerWave8Telemetry, "super_thought_gate_triggers") != 96 or
        @offsetOf(GlimmerWave8Telemetry, "super_turboquant_certified") != 104 or
        @offsetOf(GlimmerWave8Telemetry, "unsafe_excess_total") != 112 or
        @offsetOf(GlimmerWave8Telemetry, "sm_count") != 120 or
        @offsetOf(GlimmerWave8Telemetry, "active_k_star_slot0") != 124)
    {
        @compileError("GlimmerWave8Telemetry ABI layout mismatch vs glimmer_wave8_cabi.h");
    }
}

extern "c" fn geteuid() std.posix.uid_t;

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

/// Verifies that `path` is a trusted local shared library file: opened with `O_NOFOLLOW | O_NONBLOCK`,
/// regular file (`S_ISREG`), not group/world-writable (`mode & 0o022 == 0`), and owned by `euid` or `root` (`0`).
pub fn isTrustedLibraryFile(path: []const u8) bool {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return false;
    var flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .NONBLOCK = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;

    const fd = std.posix.open(path, flags, 0) catch return false;
    defer std.posix.close(fd);
    const st = std.posix.fstat(fd) catch return false;
    if (!std.posix.S.ISREG(st.mode)) return false;
    const euid = currentEuid();
    if (st.uid != euid and st.uid != 0) return false;
    if ((st.mode & 0o022) != 0) return false;
    return true;
}

/// Locate `libstrata_glimmer_cuda.so` across explicit flag, env var, executable-relative
/// installed/repo layouts, and system install dirs (never untrusted CWD `./`), applying
/// trusted-file checks (`O_NOFOLLOW`, `S_ISREG`, non-writable, owned by `euid` or `0`).
pub fn findGlimmerLibraryFromExeDir(
    allocator: std.mem.Allocator,
    explicit_path: ?[]const u8,
    exe_dir_opt: ?[]const u8,
) ![]u8 {
    if (explicit_path) |p| {
        if (p.len > 0) return allocator.dupe(u8, p);
    }
    if (std.posix.getenv("STRATA_GLIMMER_LIB")) |env_p| {
        if (env_p.len > 0 and isTrustedLibraryFile(env_p)) {
            return allocator.dupe(u8, env_p);
        }
    }

    const lib_name = "libstrata_glimmer_cuda.so";
    if (exe_dir_opt) |exe_dir| {
        const rel_cands = [_][]const []const u8{
            &.{ exe_dir, lib_name },
            &.{ exe_dir, "..", "lib", "neutr", lib_name },
            &.{ exe_dir, "..", "engines", "glimmer", lib_name },
            &.{ exe_dir, "..", "..", "engines", "glimmer", lib_name },
            &.{ exe_dir, "..", "..", "..", "engines", "glimmer", lib_name },
            &.{ exe_dir, "..", "glimmer", lib_name },
            &.{ exe_dir, "..", "..", "glimmer", lib_name },
            &.{ exe_dir, "..", "..", "..", "glimmer", lib_name },
            &.{ exe_dir, "..", lib_name },
            &.{ exe_dir, "..", "..", lib_name },
        };
        for (rel_cands) |parts| {
            const p = std.fs.path.resolve(allocator, parts) catch continue;
            if (isTrustedLibraryFile(p)) return p;
            allocator.free(p);
        }
    }

    const sys_cands = [_][]const u8{
        "/usr/local/lib/neutr/libstrata_glimmer_cuda.so",
        "/usr/lib/neutr/libstrata_glimmer_cuda.so",
    };
    for (sys_cands) |cand| {
        if (isTrustedLibraryFile(cand)) {
            return allocator.dupe(u8, cand);
        }
    }
    return error.GlimmerLibraryNotFound;
}

pub fn findGlimmerLibrary(allocator: std.mem.Allocator, explicit_path: ?[]const u8) ![]u8 {
    const exe_dir_opt: ?[]u8 = std.fs.selfExeDirPathAlloc(allocator) catch null;
    defer if (exe_dir_opt) |ed| allocator.free(ed);
    return findGlimmerLibraryFromExeDir(allocator, explicit_path, exe_dir_opt);
}

pub const GlimmerTpStats = extern struct {
    tp_size: i32 = 1,
    transport_mode: i32 = 0,
    p2p_mesh_full: i32 = 0,
    ar_bf16_wire: i32 = 0,
    allreduce_calls: u64 = 0,
    allreduce_bytes: u64 = 0,
    allreduce_ms_est: f64 = 0.0,
    device_ids: [8]i32 = [_]i32{0} ** 8,
    sm_counts: [8]i32 = [_]i32{0} ** 8,
    vram_bytes_per_rank: [8]u64 = [_]u64{0} ** 8,
};

comptime {
    if (@sizeOf(GlimmerTpStats) != 168 or
        @offsetOf(GlimmerTpStats, "allreduce_calls") != 16 or
        @offsetOf(GlimmerTpStats, "device_ids") != 40 or
        @offsetOf(GlimmerTpStats, "vram_bytes_per_rank") != 104)
        @compileError("GlimmerTpStats layout mismatch vs glimmer_cabi.h");
}

pub const GlimmerProvSpan = extern struct {
    start: i32,
    len: i32,
    tag: u8,
    pad: [3]u8 = .{ 0, 0, 0 },
};

comptime {
    if (@sizeOf(GlimmerProvSpan) != 12) @compileError("GlimmerProvSpan must be 12 bytes");
}

pub const GlimmerCabi = struct {
    handle: std.DynLib,

    // 1. Lifecycle & Metadata Queries (required)
    glimmer_create: *const fn (
        [*:0]const u8,
        ?[*:0]const u8,
        ?*const GlimmerSplinePack,
        i32,
        i32,
        u32,
    ) callconv(.c) ?*anyopaque,
    glimmer_create_tp: ?*const fn (
        [*:0]const u8,
        ?[*:0]const u8,
        ?*const GlimmerSplinePack,
        i32,
        i32,
        u32,
        i32,
        ?[*]const i32,
    ) callconv(.c) ?*anyopaque = null,
    glimmer_get_tp_size: ?*const fn (*const anyopaque) callconv(.c) i32 = null,
    glimmer_get_tp_stats: ?*const fn (*const anyopaque, *GlimmerTpStats) callconv(.c) i32 = null,
    glimmer_destroy: *const fn (*anyopaque) callconv(.c) void,
    glimmer_reset: *const fn (*anyopaque) callconv(.c) void,
    glimmer_slot_reset: *const fn (*anyopaque, i32) callconv(.c) i32,
    glimmer_seq_len: *const fn (*const anyopaque) callconv(.c) i32,
    glimmer_slot_seq_len: *const fn (*const anyopaque, i32) callconv(.c) i32,
    glimmer_vocab_size: *const fn (*const anyopaque) callconv(.c) i32,
    glimmer_has_dflash: *const fn (*const anyopaque) callconv(.c) i32,
    glimmer_has_vit: *const fn (*const anyopaque) callconv(.c) i32,
    glimmer_get_config: *const fn (*const anyopaque, *GlimmerConfig) callconv(.c) i32,

    // 2. Prefill & Multimodal VLM Prefill
    glimmer_prefill: *const fn (*anyopaque, [*]const i32, i32, ?[*]f32) callconv(.c) i32,
    glimmer_slot_prefill: *const fn (*anyopaque, i32, [*]const i32, i32, ?[*]f32) callconv(.c) i32,
    glimmer_slot_prefill_chunk: ?*const fn (*anyopaque, i32, [*]const i32, i32, i32, i32, ?[*]f32) callconv(.c) i32 = null,
    glimmer_slot_prefill_chunk_nosync: ?*const fn (*anyopaque, i32, [*]const i32, i32, i32, i32) callconv(.c) i32 = null,
    glimmer_prefill_burst_sync: ?*const fn (*anyopaque, [*]const i32, i32, [*]i32) callconv(.c) i32 = null,
    glimmer_slot_set_prov_spans: ?*const fn (*anyopaque, i32, [*]const GlimmerProvSpan, i32) callconv(.c) i32 = null,
    glimmer_prefill_vlm: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        i32,
        [*]const f32,
        i32,
        [*]const i32,
        i32,
        i32,
        ?[*]f32,
    ) callconv(.c) i32 = null,

    // 3. Autoregressive Decode & Continuous Batching (B = 1..32)
    glimmer_decode_step: *const fn (*anyopaque, i32, ?[*]f32) callconv(.c) i32,
    glimmer_slot_decode_batch: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        ?[*]const GlimmerSamplingParams,
        [*]i32,
        ?[*]f32,
    ) callconv(.c) i32 = null,

    // 4. Native DFlash-2 Speculative Decoding + Hyperdrive + Mask + SAM
    glimmer_dflash_step: ?*const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        ?[*]const i32,
        i32,
        [*]i32,
        i32,
        *i32,
        *i32,
    ) callconv(.c) i32 = null,
    glimmer_dflash_step_sampled: ?*const fn (
        *anyopaque,
        i32,
        i32,
        i32,
        f32,
        f32,
        i32,
        f32,
        *u64,
        ?[*]const i32,
        i32,
        [*]i32,
        i32,
        *i32,
        *i32,
    ) callconv(.c) i32 = null,
    glimmer_dflash_batch_step: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        [*]const i32,
        i32,
        ?[*]const GlimmerSamplingParams,
        [*]i32,
        i32,
        [*]i32,
        [*]i32,
    ) callconv(.c) i32 = null,
    glimmer_set_hyperdrive: ?*const fn (*anyopaque, i32, f32, i32) callconv(.c) i32 = null,
    glimmer_set_logit_mask: ?*const fn (*anyopaque, i32, ?[*]const u32, i32) callconv(.c) i32 = null,
    glimmer_sam_seed: ?*const fn (*anyopaque, [*]const i32, i32, i32) callconv(.c) void = null,

    // 5. GPU & Host Prefix Snapshot Cache
    glimmer_gpu_prefix_save: ?*const fn (*anyopaque, i32, i32, ?*usize) callconv(.c) i32 = null,
    glimmer_gpu_prefix_load: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    glimmer_gpu_prefix_free: ?*const fn (*anyopaque, i32) callconv(.c) void = null,
    glimmer_host_prefix_save: ?*const fn (*const anyopaque, i32, ?*anyopaque, usize, *usize) callconv(.c) i32 = null,
    glimmer_host_prefix_load: ?*const fn (*anyopaque, i32, *const anyopaque, usize) callconv(.c) i32 = null,

    // 6. Telemetry
    glimmer_telemetry: *const fn (*const anyopaque, *GlimmerTelemetry) callconv(.c) i32,
    glimmer_reset_telemetry: *const fn (*anyopaque) callconv(.c) void,
    glimmer_gpu_mem_info: ?*const fn (*const anyopaque, *u64, *u64) callconv(.c) i32 = null,

    // 7. Hyperdrive & Grace SoC Runtime Controls

    // 7. Hyperdrive & Grace SoC Runtime Controls
    glimmer_set_hyperdrive_eps: ?*const fn (*anyopaque, f32) callconv(.c) i32 = null,
    glimmer_get_grace_mailbox_ptr: ?*const fn (?*anyopaque) callconv(.c) ?*anyopaque = null,
    glimmer_get_grace_cancel_mask_ptr: ?*const fn (?*anyopaque) callconv(.c) ?*anyopaque = null,

    // 9. Wave 5 4M Orbital-QSA, DFlash-2 Cascade & Telemetry (nullable)
    glimmer_set_kv_mode: ?*const fn (?*anyopaque, i32, u64) callconv(.c) i32 = null,
    glimmer_set_cascade_df2: ?*const fn (?*anyopaque, i32) callconv(.c) i32 = null,
    glimmer_get_orbital_ring_ptr: ?*const fn (?*anyopaque, *i32) callconv(.c) ?*anyopaque = null,
    glimmer_get_wave5_telemetry: ?*const fn (?*anyopaque, *GlimmerWave5Telemetry) callconv(.c) i32 = null,
    glimmer_get_hyperflash_stats: ?*const fn (?*const anyopaque, *GlimmerHyperFlashStats) callconv(.c) i32 = null,

    // 10. Wave 8 Unified Flags, WarpPDA, GPU Penalties/Logprobs, Adaptive K*, MmapKV-Brain & Telemetry (nullable)
    glimmer_wave8_set_flags: ?*const fn (*anyopaque, u64) callconv(.c) i32 = null,
    glimmer_wave8_get_flags: ?*const fn (*const anyopaque) callconv(.c) u64 = null,
    glimmer_wave8_set_slot_warp_pda: ?*const fn (*anyopaque, i32, ?*const anyopaque, u32, i32) callconv(.c) i32 = null,
    glimmer_wave8_move_slot_warp_pda: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    glimmer_wave8_set_slot_penalties: ?*const fn (
        *anyopaque,
        i32,
        ?*const GlimmerWave8SlotPenaltyConfig,
        ?[*]const i32,
        ?[*]const f32,
        i32,
    ) callconv(.c) i32 = null,
    glimmer_wave8_set_slot_logprobs: ?*const fn (*anyopaque, i32, i32) callconv(.c) i32 = null,
    glimmer_wave8_get_slot_top_logprobs: ?*const fn (
        *const anyopaque,
        i32,
        [*]GlimmerWave8TopLogprobsResult,
        i32,
    ) callconv(.c) i32 = null,
    glimmer_wave8_set_slot_draft_k_hint: ?*const fn (*anyopaque, i32, i32, i32) callconv(.c) i32 = null,
    glimmer_wave8_mmap_brain_save: ?*const fn (*anyopaque, i32, [*:0]const u8) callconv(.c) i32 = null,
    glimmer_wave8_mmap_brain_load: ?*const fn (*anyopaque, i32, [*:0]const u8) callconv(.c) i32 = null,
    glimmer_wave8_get_telemetry: ?*const fn (*const anyopaque, *GlimmerWave8Telemetry) callconv(.c) i32 = null,

    // 11. Wave 11 (:8086 Superluminal ONLY) MFlashKV + EXL3 + TQ2 C-ABI (nullable)
    glimmer_wave11_mflash_configure: ?*const fn (*anyopaque, *const GlimmerWave11MFlashConfig) callconv(.c) i32 = null,
    glimmer_wave11_get_io_rings: ?*const fn (*anyopaque, ?*?*anyopaque, ?*?*anyopaque, ?*i32) callconv(.c) i32 = null,
    glimmer_wave11_load_lookahead_weights: ?*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32 = null,
    glimmer_wave11_load_exl3_dir: ?*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32 = null,
    glimmer_wave11_set_tq2_storage: ?*const fn (*anyopaque, i32, f32) callconv(.c) i32 = null,
    glimmer_wave11_get_telemetry: ?*const fn (*const anyopaque, *GlimmerWave11Telemetry) callconv(.c) i32 = null,

    // 12. Wave 12 (:8086 Superluminal ONLY) Glimmer-PHOTON (`GHF1`) + ORB2 Splice C-ABI (nullable)
    glimmer_wave12_load_photon: ?*const fn (*anyopaque, [*:0]const u8, *const GlimmerWave12PhotonConfig) callconv(.c) i32 = null,
    glimmer_wave12_prefill_orb2_bf16: ?*const fn (
        *anyopaque,
        i32,
        [*]const i32,
        i32,
        [*]const u8,
        [*]const u16,
        usize,
        *const GlimmerWave12Orb2SpliceConfig,
        ?[*]f32,
    ) callconv(.c) i32 = null,
    // 13. Deterministic host-RAM VisionCache (:8085 & :8086) & Certified Selective Global-KV (:8086 only)
    glimmer_set_vision_cache_mb: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    glimmer_get_vision_cache_stats: ?*const fn (*const anyopaque, *GlimmerVisionCacheStats) callconv(.c) i32 = null,
    glimmer_selective_kv_configure: ?*const fn (*anyopaque, *const GlimmerSelectiveKvConfig) callconv(.c) i32 = null,
    glimmer_selective_kv_get_telemetry: ?*const fn (*const anyopaque, *GlimmerSelectiveKvTelemetry) callconv(.c) i32 = null,
    // 14. Zero-recapture VMM Sleep/Wake & Full-Prompt-Hit Zero-Layer Resume
    glimmer_sleep: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    glimmer_wake_up: ?*const fn (*anyopaque) callconv(.c) i32 = null,
    glimmer_is_sleeping: ?*const fn (*const anyopaque) callconv(.c) i32 = null,
    glimmer_slot_resume_lm_head: ?*const fn (*anyopaque, i32, ?[*]f32) callconv(.c) i32 = null,
    glimmer_slot_cached_argmax: ?*const fn (*const anyopaque, i32) callconv(.c) i32 = null,

    // 15. Lossless KV prefix codec & async C2C grammar mask mailbox (nullable)
    glimmer_set_kv_codec_mode: ?*const fn (?*anyopaque, i32, i32) callconv(.c) i32 = null,
    glimmer_get_kv_codec_stats: ?*const fn (?*const anyopaque, *GlimmerKvCodecStats) callconv(.c) i32 = null,
    glimmer_wave8_get_grammar_mailbox_ptr: ?*const fn (?*anyopaque, *u64) callconv(.c) ?*anyopaque = null,
    glimmer_wave8_set_slot_async_grammar: ?*const fn (?*anyopaque, i32, u64, i32) callconv(.c) i32 = null,
    glimmer_wave8_move_slot_async_grammar: ?*const fn (?*anyopaque, i32, i32) callconv(.c) i32 = null,
    glimmer_wave8_get_grammar_mailbox_stats: ?*const fn (?*const anyopaque, *GlimmerAsyncGrammarStats) callconv(.c) i32 = null,

    pub fn open(path: []const u8) !GlimmerCabi {
        if (builtin.os.tag == .linux) {
            const c = @cImport({
                @cInclude("dlfcn.h");
            });
            const cuda_cands = [_][:0]const u8{
                "/usr/local/cuda/lib64/libcublas.so",
                "/usr/local/cuda/lib64/libcublas.so.12",
                "/usr/local/cuda/lib64/libcublas.so.13",
                "/usr/local/cuda/lib64/libcublasLt.so",
            };
            for (cuda_cands) |cand| {
                _ = c.dlopen(cand.ptr, c.RTLD_NOW | c.RTLD_GLOBAL);
            }
        }

        var lib = try std.DynLib.open(path);
        errdefer lib.close();

        return .{
            .handle = lib,
            .glimmer_create = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_create), "glimmer_create") orelse return error.MissingSymbol,
            .glimmer_create_tp = lib.lookup(*const fn ([*:0]const u8, ?[*:0]const u8, ?*const GlimmerSplinePack, i32, i32, u32, i32, ?[*]const i32) callconv(.c) ?*anyopaque, "glimmer_create_tp"),
            .glimmer_get_tp_size = lib.lookup(*const fn (*const anyopaque) callconv(.c) i32, "glimmer_get_tp_size"),
            .glimmer_get_tp_stats = lib.lookup(*const fn (*const anyopaque, *GlimmerTpStats) callconv(.c) i32, "glimmer_get_tp_stats"),
            .glimmer_destroy = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_destroy), "glimmer_destroy") orelse return error.MissingSymbol,
            .glimmer_reset = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_reset), "glimmer_reset") orelse return error.MissingSymbol,
            .glimmer_slot_reset = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_slot_reset), "glimmer_slot_reset") orelse return error.MissingSymbol,
            .glimmer_seq_len = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_seq_len), "glimmer_seq_len") orelse return error.MissingSymbol,
            .glimmer_slot_seq_len = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_slot_seq_len), "glimmer_slot_seq_len") orelse return error.MissingSymbol,
            .glimmer_vocab_size = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_vocab_size), "glimmer_vocab_size") orelse return error.MissingSymbol,
            .glimmer_has_dflash = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_has_dflash), "glimmer_has_dflash") orelse return error.MissingSymbol,
            .glimmer_has_vit = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_has_vit), "glimmer_has_vit") orelse return error.MissingSymbol,
            .glimmer_get_config = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_get_config), "glimmer_get_config") orelse return error.MissingSymbol,
            .glimmer_prefill = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_prefill), "glimmer_prefill") orelse return error.MissingSymbol,
            .glimmer_slot_prefill = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_slot_prefill), "glimmer_slot_prefill") orelse return error.MissingSymbol,
            .glimmer_slot_prefill_chunk = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, i32, i32, ?[*]f32) callconv(.c) i32, "glimmer_slot_prefill_chunk"),
            .glimmer_slot_prefill_chunk_nosync = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, i32, i32) callconv(.c) i32, "glimmer_slot_prefill_chunk_nosync"),
            .glimmer_prefill_burst_sync = lib.lookup(*const fn (*anyopaque, [*]const i32, i32, [*]i32) callconv(.c) i32, "glimmer_prefill_burst_sync"),
            .glimmer_slot_set_prov_spans = lib.lookup(*const fn (*anyopaque, i32, [*]const GlimmerProvSpan, i32) callconv(.c) i32, "glimmer_slot_set_prov_spans"),
            .glimmer_prefill_vlm = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, [*]const f32, i32, [*]const i32, i32, i32, ?[*]f32) callconv(.c) i32, "glimmer_prefill_vlm"),
            .glimmer_decode_step = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_decode_step), "glimmer_decode_step") orelse return error.MissingSymbol,
            .glimmer_slot_decode_batch = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, [*]const i32, ?[*]const GlimmerSamplingParams, [*]i32, ?[*]f32) callconv(.c) i32, "glimmer_slot_decode_batch"),
            .glimmer_dflash_step = lib.lookup(*const fn (*anyopaque, i32, i32, i32, ?[*]const i32, i32, [*]i32, i32, *i32, *i32) callconv(.c) i32, "glimmer_dflash_step"),
            .glimmer_dflash_step_sampled = lib.lookup(*const fn (*anyopaque, i32, i32, i32, f32, f32, i32, f32, *u64, ?[*]const i32, i32, [*]i32, i32, *i32, *i32) callconv(.c) i32, "glimmer_dflash_step_sampled"),
            .glimmer_dflash_batch_step = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, [*]const i32, i32, ?[*]const GlimmerSamplingParams, [*]i32, i32, [*]i32, [*]i32) callconv(.c) i32, "glimmer_dflash_batch_step"),
            .glimmer_set_hyperdrive = lib.lookup(*const fn (*anyopaque, i32, f32, i32) callconv(.c) i32, "glimmer_set_hyperdrive"),
            .glimmer_set_logit_mask = lib.lookup(*const fn (*anyopaque, i32, ?[*]const u32, i32) callconv(.c) i32, "glimmer_set_logit_mask"),
            .glimmer_sam_seed = lib.lookup(*const fn (*anyopaque, [*]const i32, i32, i32) callconv(.c) void, "glimmer_sam_seed"),
            .glimmer_gpu_prefix_save = lib.lookup(*const fn (*anyopaque, i32, i32, ?*usize) callconv(.c) i32, "glimmer_gpu_prefix_save"),
            .glimmer_gpu_prefix_load = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "glimmer_gpu_prefix_load"),
            .glimmer_gpu_prefix_free = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "glimmer_gpu_prefix_free"),
            .glimmer_host_prefix_save = lib.lookup(*const fn (*const anyopaque, i32, ?*anyopaque, usize, *usize) callconv(.c) i32, "glimmer_host_prefix_save"),
            .glimmer_host_prefix_load = lib.lookup(*const fn (*anyopaque, i32, *const anyopaque, usize) callconv(.c) i32, "glimmer_host_prefix_load"),
            .glimmer_telemetry = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_telemetry), "glimmer_telemetry") orelse return error.MissingSymbol,
            .glimmer_reset_telemetry = lib.lookup(@TypeOf(@as(GlimmerCabi, undefined).glimmer_reset_telemetry), "glimmer_reset_telemetry") orelse return error.MissingSymbol,
            .glimmer_gpu_mem_info = lib.lookup(*const fn (*const anyopaque, *u64, *u64) callconv(.c) i32, "glimmer_gpu_mem_info"),
            .glimmer_set_hyperdrive_eps = lib.lookup(*const fn (*anyopaque, f32) callconv(.c) i32, "glimmer_set_hyperdrive_eps"),
            .glimmer_get_grace_mailbox_ptr = lib.lookup(*const fn (?*anyopaque) callconv(.c) ?*anyopaque, "glimmer_get_grace_mailbox_ptr"),
            .glimmer_get_grace_cancel_mask_ptr = lib.lookup(*const fn (?*anyopaque) callconv(.c) ?*anyopaque, "glimmer_get_grace_cancel_mask_ptr"),
            .glimmer_set_kv_mode = lib.lookup(*const fn (?*anyopaque, i32, u64) callconv(.c) i32, "glimmer_set_kv_mode"),
            .glimmer_set_cascade_df2 = lib.lookup(*const fn (?*anyopaque, i32) callconv(.c) i32, "glimmer_set_cascade_df2"),
            .glimmer_get_orbital_ring_ptr = lib.lookup(*const fn (?*anyopaque, *i32) callconv(.c) ?*anyopaque, "glimmer_get_orbital_ring_ptr"),
            .glimmer_get_wave5_telemetry = lib.lookup(*const fn (?*anyopaque, *GlimmerWave5Telemetry) callconv(.c) i32, "glimmer_get_wave5_telemetry"),
            .glimmer_get_hyperflash_stats = lib.lookup(*const fn (?*const anyopaque, *GlimmerHyperFlashStats) callconv(.c) i32, "glimmer_get_hyperflash_stats"),
            .glimmer_wave8_set_flags = lib.lookup(*const fn (*anyopaque, u64) callconv(.c) i32, "glimmer_wave8_set_flags"),
            .glimmer_wave8_get_flags = lib.lookup(*const fn (*const anyopaque) callconv(.c) u64, "glimmer_wave8_get_flags"),
            .glimmer_wave8_set_slot_warp_pda = lib.lookup(*const fn (*anyopaque, i32, ?*const anyopaque, u32, i32) callconv(.c) i32, "glimmer_wave8_set_slot_warp_pda"),
            .glimmer_wave8_move_slot_warp_pda = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "glimmer_wave8_move_slot_warp_pda"),
            .glimmer_wave8_set_slot_penalties = lib.lookup(*const fn (*anyopaque, i32, ?*const GlimmerWave8SlotPenaltyConfig, ?[*]const i32, ?[*]const f32, i32) callconv(.c) i32, "glimmer_wave8_set_slot_penalties"),
            .glimmer_wave8_set_slot_logprobs = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i32, "glimmer_wave8_set_slot_logprobs"),
            .glimmer_wave8_get_slot_top_logprobs = lib.lookup(*const fn (*const anyopaque, i32, [*]GlimmerWave8TopLogprobsResult, i32) callconv(.c) i32, "glimmer_wave8_get_slot_top_logprobs"),
            .glimmer_wave8_set_slot_draft_k_hint = lib.lookup(*const fn (*anyopaque, i32, i32, i32) callconv(.c) i32, "glimmer_wave8_set_slot_draft_k_hint"),
            .glimmer_wave8_mmap_brain_save = lib.lookup(*const fn (*anyopaque, i32, [*:0]const u8) callconv(.c) i32, "glimmer_wave8_mmap_brain_save"),
            .glimmer_wave8_mmap_brain_load = lib.lookup(*const fn (*anyopaque, i32, [*:0]const u8) callconv(.c) i32, "glimmer_wave8_mmap_brain_load"),
            .glimmer_wave8_get_telemetry = lib.lookup(*const fn (*const anyopaque, *GlimmerWave8Telemetry) callconv(.c) i32, "glimmer_wave8_get_telemetry"),
            .glimmer_wave11_mflash_configure = lib.lookup(*const fn (*anyopaque, *const GlimmerWave11MFlashConfig) callconv(.c) i32, "glimmer_wave11_mflash_configure"),
            .glimmer_wave11_get_io_rings = lib.lookup(*const fn (*anyopaque, ?*?*anyopaque, ?*?*anyopaque, ?*i32) callconv(.c) i32, "glimmer_wave11_get_io_rings"),
            .glimmer_wave11_load_lookahead_weights = lib.lookup(*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32, "glimmer_wave11_load_lookahead_weights"),
            .glimmer_wave11_load_exl3_dir = lib.lookup(*const fn (*anyopaque, [*:0]const u8) callconv(.c) i32, "glimmer_wave11_load_exl3_dir"),
            .glimmer_wave11_set_tq2_storage = lib.lookup(*const fn (*anyopaque, i32, f32) callconv(.c) i32, "glimmer_wave11_set_tq2_storage"),
            .glimmer_wave11_get_telemetry = lib.lookup(*const fn (*const anyopaque, *GlimmerWave11Telemetry) callconv(.c) i32, "glimmer_wave11_get_telemetry"),
            .glimmer_wave12_load_photon = lib.lookup(*const fn (*anyopaque, [*:0]const u8, *const GlimmerWave12PhotonConfig) callconv(.c) i32, "glimmer_wave12_load_photon"),
            .glimmer_wave12_prefill_orb2_bf16 = lib.lookup(*const fn (*anyopaque, i32, [*]const i32, i32, [*]const u8, [*]const u16, usize, *const GlimmerWave12Orb2SpliceConfig, ?[*]f32) callconv(.c) i32, "glimmer_wave12_prefill_orb2_bf16"),
            .glimmer_set_vision_cache_mb = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "glimmer_set_vision_cache_mb"),
            .glimmer_get_vision_cache_stats = lib.lookup(*const fn (*const anyopaque, *GlimmerVisionCacheStats) callconv(.c) i32, "glimmer_get_vision_cache_stats"),
            .glimmer_selective_kv_configure = lib.lookup(*const fn (*anyopaque, *const GlimmerSelectiveKvConfig) callconv(.c) i32, "glimmer_selective_kv_configure"),
            .glimmer_selective_kv_get_telemetry = lib.lookup(*const fn (*const anyopaque, *GlimmerSelectiveKvTelemetry) callconv(.c) i32, "glimmer_selective_kv_get_telemetry"),
            .glimmer_sleep = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "glimmer_sleep"),
            .glimmer_wake_up = lib.lookup(*const fn (*anyopaque) callconv(.c) i32, "glimmer_wake_up"),
            .glimmer_is_sleeping = lib.lookup(*const fn (*const anyopaque) callconv(.c) i32, "glimmer_is_sleeping"),
            .glimmer_slot_resume_lm_head = lib.lookup(*const fn (*anyopaque, i32, ?[*]f32) callconv(.c) i32, "glimmer_slot_resume_lm_head"),
            .glimmer_slot_cached_argmax = lib.lookup(*const fn (*const anyopaque, i32) callconv(.c) i32, "glimmer_slot_cached_argmax"),
            .glimmer_set_kv_codec_mode = lib.lookup(*const fn (?*anyopaque, i32, i32) callconv(.c) i32, "glimmer_set_kv_codec_mode"),
            .glimmer_get_kv_codec_stats = lib.lookup(*const fn (?*const anyopaque, *GlimmerKvCodecStats) callconv(.c) i32, "glimmer_get_kv_codec_stats"),
            .glimmer_wave8_get_grammar_mailbox_ptr = lib.lookup(*const fn (?*anyopaque, *u64) callconv(.c) ?*anyopaque, "glimmer_wave8_get_grammar_mailbox_ptr"),
            .glimmer_wave8_set_slot_async_grammar = lib.lookup(*const fn (?*anyopaque, i32, u64, i32) callconv(.c) i32, "glimmer_wave8_set_slot_async_grammar"),
            .glimmer_wave8_move_slot_async_grammar = lib.lookup(*const fn (?*anyopaque, i32, i32) callconv(.c) i32, "glimmer_wave8_move_slot_async_grammar"),
            .glimmer_wave8_get_grammar_mailbox_stats = lib.lookup(*const fn (?*const anyopaque, *GlimmerAsyncGrammarStats) callconv(.c) i32, "glimmer_wave8_get_grammar_mailbox_stats"),
        };
    }

    pub fn close(self: *GlimmerCabi) void {
        self.handle.close();
    }
};

pub const GlimmerLib = GlimmerCabi;

test "Glimmer C ABI struct layout assertions" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GlimmerSplinePack));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GlimmerSamplingParams));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GlimmerSamplingParams, "seed"));
    try std.testing.expectEqual(@as(usize, 280), @sizeOf(GlimmerTelemetry));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(GlimmerTelemetry, "spec_rounds"));
    try std.testing.expectEqual(@as(usize, 96), @offsetOf(GlimmerTelemetry, "unsafe_excess_total"));
    try std.testing.expectEqual(@as(usize, 104), @offsetOf(GlimmerTelemetry, "unsafe_excess_16"));
    try std.testing.expectEqual(@as(usize, 232), @offsetOf(GlimmerTelemetry, "vram_bytes"));
    try std.testing.expectEqual(@as(usize, 240), @offsetOf(GlimmerTelemetry, "kv_mib"));
    try std.testing.expectEqual(@as(usize, 272), @offsetOf(GlimmerTelemetry, "has_vit"));
    try std.testing.expectEqual(@as(usize, 324), @sizeOf(GlimmerVisionConfig));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(GlimmerVisionConfig, "layer_types"));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(GlimmerDFlashConfig));
    try std.testing.expectEqual(@as(usize, 100), @offsetOf(GlimmerDFlashConfig, "rope_theta"));
    try std.testing.expectEqual(@as(usize, 1080), @sizeOf(GlimmerConfig));
    try std.testing.expectEqual(@as(usize, 576), @offsetOf(GlimmerConfig, "output_multiplier"));
    try std.testing.expectEqual(@as(usize, 652), @offsetOf(GlimmerConfig, "vision"));
    try std.testing.expectEqual(@as(usize, 976), @offsetOf(GlimmerConfig, "dflash"));
    try std.testing.expectEqual(@as(u32, 1 << 0), GLIMMER_FLAG_NVFP4_W4A4_MLP);
    try std.testing.expectEqual(@as(u32, 1 << 1), GLIMMER_FLAG_NVFP4_GLOBAL_KV);
    try std.testing.expectEqual(@as(u32, 1 << 13), GLIMMER_FLAG_DYNAMIC_A4_MLP);
    try std.testing.expectEqual(@as(u32, 1 << 14), GLIMMER_FLAG_EAGER_VIT);
    try std.testing.expectEqual(@as(i32, 0), GLIMMER_KV_MODE_FULL_VMM);
    try std.testing.expectEqual(@as(i32, 1), GLIMMER_KV_MODE_QSA);
    try std.testing.expectEqual(@as(i32, 2), GLIMMER_KV_MODE_ORBITAL_QSA);
    try std.testing.expectEqual(@as(i32, 3), GLIMMER_KV_MODE_NARMER_NOPE);
    try std.testing.expectEqual(@as(i32, 4), GLIMMER_KV_MODE_KIVI2);
    try std.testing.expectEqual(@as(i32, 5), GLIMMER_KV_MODE_KEEPKV_20_80);
    try std.testing.expectEqual(@as(i32, 6), GLIMMER_KV_MODE_NARMER_ORBITAL);
    try std.testing.expectEqual(@as(i32, 7), GLIMMER_KV_MODE_ORBITAL_KIVI2);
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(GlimmerWave5Telemetry));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerWave5Telemetry, "kv_mode"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(GlimmerWave5Telemetry, "qsa_enabled"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerWave5Telemetry, "cascade_df2_enabled"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(GlimmerWave5Telemetry, "max_context"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerWave5Telemetry, "vmm_used_mib"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GlimmerWave5Telemetry, "nvme_spilled_mib"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(GlimmerWave5Telemetry, "cascade_m16_steps"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(GlimmerWave5Telemetry, "cascade_m32_df2_steps"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(GlimmerWave5Telemetry, "cascade_m32_sam_steps"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(GlimmerWave5Telemetry, "orbital_blocks_injected_total"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(GlimmerWave5Telemetry, "nope_gist_compactions_total"));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerHyperFlashStats));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerHyperFlashStats, "hyperflash_hop1_steps"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(GlimmerHyperFlashStats, "hyperflash_sam64_steps"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(GlimmerHyperFlashStats, "hyperflash_mean_hops"));

    // Wave 8 ABI parity assertions vs glimmer/glimmer_wave8_cabi.h
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(GlimmerWave8TopLogprobsResult));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlimmerWave8TopLogprobsResult));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerWave8TopLogprobsResult, "chosen_token_id"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(GlimmerWave8TopLogprobsResult, "chosen_logprob"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerWave8TopLogprobsResult, "top_token_ids"));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(GlimmerWave8TopLogprobsResult, "top_logprobs"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GlimmerWave8SlotPenaltyConfig));
    try std.testing.expectEqual(@as(usize, 16), @alignOf(GlimmerWave8SlotPenaltyConfig));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerWave8SlotPenaltyConfig, "repeat_penalty"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerWave8SlotPenaltyConfig, "n_bias"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(GlimmerWave8SlotPenaltyConfig, "max_hist_capacity"));

    try std.testing.expectEqual(@as(usize, 128), @sizeOf(GlimmerWave8Telemetry));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlimmerWave8Telemetry));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerWave8Telemetry, "active_flags"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(GlimmerWave8Telemetry, "warp_pda_spliced_tokens"));
    try std.testing.expectEqual(@as(usize, 112), @offsetOf(GlimmerWave8Telemetry, "unsafe_excess_total"));
    try std.testing.expectEqual(@as(usize, 120), @offsetOf(GlimmerWave8Telemetry, "sm_count"));
    try std.testing.expectEqual(@as(usize, 124), @offsetOf(GlimmerWave8Telemetry, "active_k_star_slot0"));

    try std.testing.expectEqual(@as(u64, 0x0000_0000_0000_00CF), GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS);
    try std.testing.expectEqual(@as(u64, 0), GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS & GLIMMER_W8_SUPERLUMINAL_MASK);
    try std.testing.expectEqual(@as(u32, 144_256), GLIMMER_W8_WARP_PDA_TABLE_BYTES);
    try std.testing.expectEqual(@as(u32, 202_048), GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);
    try std.testing.expectEqual(@as(u32, 346_304), GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES);
    try std.testing.expectEqual(@as(i32, -2), GLIMMER_W8_ERR_SUPER_DENIED);

    // Wave 11 ABI & Dual-Port Firewall parity assertions vs glimmer/glimmer_wave8_cabi.h & strata_mflash_kv.cuh
    try std.testing.expectEqual(@as(u64, 0), GLIMMER_W11_ALL_SUPER_FLAGS & GLIMMER_W8_LOSSLESS_MASK);
    try std.testing.expectEqual(@as(u64, 0), GLIMMER_W11_ALL_SUPER_FLAGS & ~GLIMMER_W8_SUPERLUMINAL_MASK);
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(GlimmerWave11MFlashConfig));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(GlimmerWave11Telemetry));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerKvIoSqEntry));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerKvIoCqEntry));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerKvIoRingHeader));

    // Wave 12 Glimmer-PHOTON (`GHF1`) ABI parity assertions vs `glimmer/glimmer_wave8_cabi.h` (`GlimmerWave12PhotonConfig`)
    try std.testing.expectEqual(@as(u32, 0x4F52_4253), GLIMMER_W12_PHOTON_TIER_MAGIC);
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GlimmerWave12PhotonConfig));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlimmerWave12PhotonConfig));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerWave12PhotonConfig, "tier_magic"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(GlimmerWave12PhotonConfig, "flags"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerWave12PhotonConfig, "tier_commit_hash"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerWave12PhotonConfig, "win_tokens"));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(GlimmerWave12PhotonConfig, "tail_exact"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GlimmerWave12PhotonConfig, "enable_teacher_taps"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(GlimmerWave12PhotonConfig, "reserved0"));

    // Wave 12 ORB2 BF16 embedding splice ABI parity vs `engines/glimmer/glimmer_wave8_cabi.h`
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(GlimmerWave12Orb2SpliceConfig));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlimmerWave12Orb2SpliceConfig));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerWave12Orb2SpliceConfig, "tier_magic"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(GlimmerWave12Orb2SpliceConfig, "stored_rec_crc32"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerWave12Orb2SpliceConfig, "expected_tier_commit_hash"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerWave12Orb2SpliceConfig, "active_vit_hash"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GlimmerWave12Orb2SpliceConfig, "dst_start_tok"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(GlimmerWave12Orb2SpliceConfig, "system_prefix_end"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(GlimmerWave12Orb2SpliceConfig, "expected_placeholder_tok"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(GlimmerWave12Orb2SpliceConfig, "reserved0"));

    // Qwen 4 Tier 2 Orbital C2C forced-block ABI parity vs `engines/qwen/qwen_cabi.h` (`StrataQwenOrbitalForcedBlocks` / `StrataQwenOrbitalStats`) & Glimmer ring
    try std.testing.expectEqual(@as(u32, 0x4F52_4253), STRATA_QWEN_ORBITAL_TIER_MAGIC);
    try std.testing.expectEqual(@as(usize, 576), @sizeOf(StrataQwenOrbitalForcedBlocks));
    try std.testing.expectEqual(@as(usize, 64), @alignOf(StrataQwenOrbitalForcedBlocks));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(StrataQwenOrbitalStats));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(StrataQwenOrbitalStats));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(StrataQwenOrbitalForcedBlocks, "blk_ids"));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(StrataQwenOrbitalStats, "qsa_blk_tokens"));

    // Lossless KV prefix codec & async grammar mailbox ABI parity assertions
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(StrataKvCodecStats));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(GlimmerKvCodecStats));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(StrataKvCodecStats));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(StrataKvCodecStats, "mode"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(StrataKvCodecStats, "green_ctx_active"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(StrataKvCodecStats, "codec_sms"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(StrataKvCodecStats, "reserved0"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(StrataKvCodecStats, "encode_calls"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(StrataKvCodecStats, "decode_calls"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(StrataKvCodecStats, "raw_bytes_total"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(StrataKvCodecStats, "compressed_bytes_total"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(StrataKvCodecStats, "literal_fallbacks"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(StrataKvCodecStats, "crc_errors"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(StrataKvCodecStats, "encode_ms_total"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(StrataKvCodecStats, "decode_ms_total"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(StrataAsyncGrammarStats));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerAsyncGrammarStats));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(StrataAsyncGrammarStats));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(StrataAsyncGrammarStats, "initialized"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(StrataAsyncGrammarStats, "active_slots"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(StrataAsyncGrammarStats, "last_fail_closed"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(StrataAsyncGrammarStats, "max_compact_rows"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(StrataAsyncGrammarStats, "req_epoch"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(StrataAsyncGrammarStats, "resp_epoch"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(StrataAsyncGrammarStats, "gpu_wait_hits"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(StrataAsyncGrammarStats, "gpu_wait_stalls"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(StrataAsyncGrammarStats, "gpu_timeouts"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(StrataAsyncGrammarStats, "gpu_wait_ns_total"));

    try std.testing.expectEqual(@as(u64, 1 << 8), GLIMMER_W8_FLAG_ASYNC_GRAMMAR);
    try std.testing.expect((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_LOSSLESS_MASK) != 0);
    try std.testing.expectEqual(@as(u64, 0), GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_SUPERLUMINAL_MASK);
}

test "findGlimmerLibraryFromExeDir supports installed lib/neutr and engines/glimmer with trusted-file checks" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(root);

    // 1. Installed layout: <prefix>/bin -> <prefix>/lib/neutr/libstrata_glimmer_cuda.so
    try tmp.dir.makePath("prefix/bin");
    try tmp.dir.makePath("prefix/lib/neutr");
    try tmp.dir.writeFile(.{ .sub_path = "prefix/lib/neutr/libstrata_glimmer_cuda.so", .data = "ELF" });
    {
        const f = try tmp.dir.openFile("prefix/lib/neutr/libstrata_glimmer_cuda.so", .{});
        defer f.close();
        try std.posix.fchmod(f.handle, 0o755);
    }

    const bin_dir = try std.fs.path.join(alloc, &.{ root, "prefix", "bin" });
    defer alloc.free(bin_dir);
    const expected_inst = try std.fs.path.join(alloc, &.{ root, "prefix", "lib", "neutr", "libstrata_glimmer_cuda.so" });
    defer alloc.free(expected_inst);

    if (std.posix.getenv("STRATA_GLIMMER_LIB") == null) {
        const found = try findGlimmerLibraryFromExeDir(alloc, null, bin_dir);
        defer alloc.free(found);
        try std.testing.expectEqualStrings(expected_inst, found);
    }

    // 2. Group/world-writable file MUST be rejected by isTrustedLibraryFile
    {
        const f = try tmp.dir.openFile("prefix/lib/neutr/libstrata_glimmer_cuda.so", .{});
        defer f.close();
        try std.posix.fchmod(f.handle, 0o666);
    }
    try std.testing.expect(!isTrustedLibraryFile(expected_inst));

    // 3. Symlink MUST be rejected by isTrustedLibraryFile (O_NOFOLLOW)
    try tmp.dir.makePath("repo/zig/zig-out/bin");
    try tmp.dir.makePath("repo/engines/glimmer");
    try tmp.dir.writeFile(.{ .sub_path = "repo/engines/glimmer/real.so", .data = "ELF" });
    {
        const f = try tmp.dir.openFile("repo/engines/glimmer/real.so", .{});
        defer f.close();
        try std.posix.fchmod(f.handle, 0o755);
    }
    try tmp.dir.symLink("real.so", "repo/engines/glimmer/libstrata_glimmer_cuda.so", .{});
    const sym_p = try std.fs.path.join(alloc, &.{ root, "repo", "engines", "glimmer", "libstrata_glimmer_cuda.so" });
    defer alloc.free(sym_p);
    try std.testing.expect(!isTrustedLibraryFile(sym_p));

    // 4. Regular non-writable engines/glimmer/<lib> resolves cleanly
    try tmp.dir.deleteFile("repo/engines/glimmer/libstrata_glimmer_cuda.so");
    try tmp.dir.writeFile(.{ .sub_path = "repo/engines/glimmer/libstrata_glimmer_cuda.so", .data = "ELF" });
    {
        const f = try tmp.dir.openFile("repo/engines/glimmer/libstrata_glimmer_cuda.so", .{});
        defer f.close();
        try std.posix.fchmod(f.handle, 0o755);
    }
    const repo_bin = try std.fs.path.join(alloc, &.{ root, "repo", "zig", "zig-out", "bin" });
    defer alloc.free(repo_bin);
    if (std.posix.getenv("STRATA_GLIMMER_LIB") == null) {
        const found2 = try findGlimmerLibraryFromExeDir(alloc, null, repo_bin);
        defer alloc.free(found2);
        try std.testing.expectEqualStrings(sym_p, found2);
    }
}
