// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Standalone pure-host C ABI translation unit for NeuTR Strata Qwen 3.8 / Qwen 4.
// Exports 134 extern "C" symbols (plus 8 in strata_ondevice_loop.cuh = 142 total in engines/qwen/qwen_cabi.h).
// Zero ggml_quant_kernels.cuh, neutr_splines.cuh, strata_*.cuh, __global__ kernels,
// __constant__ symbols, or Qwen38Engine field layout dependencies (~1s host rebuild!).

#include "qwen_flash_internal.cuh"

extern "C" {

void* strata_create(const strata::Qwen38Config* cfg, const strata::LayerSpec* layers, const strata::SplinePack* splines, int32_t n_shards, const char* const* shard_paths, const uint8_t* const* mem_shards, const int64_t* mem_sizes) {
  return strata::cabi_impl::strata_create(cfg, layers, splines, n_shards, shard_paths, mem_shards, mem_sizes);
}

void* strata_create_distributed(const strata::Qwen38Config* cfg, const strata::LayerSpec* layers, const strata::SplinePack* splines, int32_t n_shards, const char* const* shard_paths, const uint8_t* const* mem_shards, const int64_t* mem_sizes, int32_t ep_rank, int32_t ep_size, int32_t device_id, int32_t group_id) {
  return strata::cabi_impl::strata_create_distributed(cfg, layers, splines, n_shards, shard_paths, mem_shards, mem_sizes, ep_rank, ep_size, device_id, group_id);
}

void strata_get_scale_info(void* handle, strata::StrataScaleInfo* out_info) {
  strata::cabi_impl::strata_get_scale_info(handle, out_info);
}

void strata_destroy(void* handle) {
  strata::cabi_impl::strata_destroy(handle);
}

void strata_reset(void* handle) {
  strata::cabi_impl::strata_reset(handle);
}

void strata_reset_cache_stats(void* handle, int32_t flush_cache) {
  strata::cabi_impl::strata_reset_cache_stats(handle, flush_cache);
}

int32_t strata_step(void* handle, int32_t tok, int32_t pos, float* out_logits) {
  return strata::cabi_impl::strata_step(handle, tok, pos, out_logits);
}

int32_t strata_prefill(void* handle, const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits) {
  return strata::cabi_impl::strata_prefill(handle, toks, n_toks, start_pos, out_last_logits);
}

int32_t strata_prefill_interruptible(void* handle, const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits, const volatile uint8_t* preempt_flag, int32_t* out_done_toks) {
  return strata::cabi_impl::strata_prefill_interruptible(handle, toks, n_toks, start_pos, out_last_logits, preempt_flag, out_done_toks);
}

int32_t strata_spec_decode(void* handle, int32_t first_tok, int32_t start_pos, int32_t n_gen, int32_t draft_k, float min_p, int32_t* out_tokens) {
  return strata::cabi_impl::strata_spec_decode(handle, first_tok, start_pos, n_gen, draft_k, min_p, out_tokens);
}

int32_t strata_spec_decode_stream(void* handle, int32_t first_tok, int32_t start_pos, int32_t n_gen, int32_t draft_k, float min_p, const int32_t* stop_toks, int32_t n_stop_toks, strata::strata_token_cb_t on_tokens, void* user_data, int32_t* out_tokens) {
  return strata::cabi_impl::strata_spec_decode_stream(handle, first_tok, start_pos, n_gen, draft_k, min_p, stop_toks, n_stop_toks, on_tokens, user_data, out_tokens);
}

int32_t strata_spec_verify_custom(void* handle, int32_t first_tok, int32_t start_pos, const int32_t* custom_drafts, int32_t draft_k, int32_t* out_accepted) {
  return strata::cabi_impl::strata_spec_verify_custom(handle, first_tok, start_pos, custom_drafts, draft_k, out_accepted);
}

int32_t strata_generate_batch(void* handle, int32_t B, const int32_t* prompts_flat, const int32_t* prompt_offsets, int32_t n_gen, int32_t* out_tokens, double* out_prefill_ms, double* out_decode_ms) {
  return strata::cabi_impl::strata_generate_batch(handle, B, prompts_flat, prompt_offsets, n_gen, out_tokens, out_prefill_ms, out_decode_ms);
}

int32_t strata_slot_pool_init(void* handle, int32_t max_slots) {
  return strata::cabi_impl::strata_slot_pool_init(handle, max_slots);
}

int32_t strata_single_to_slot(void* handle, int32_t slot_id, int32_t kv_len) {
  return strata::cabi_impl::strata_single_to_slot(handle, slot_id, kv_len);
}

int32_t strata_slot_to_single(void* handle, int32_t slot_id, int32_t kv_len) {
  return strata::cabi_impl::strata_slot_to_single(handle, slot_id, kv_len);
}

int32_t strata_slot_step_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* toks, const int32_t* positions, int32_t* out_next_toks, float* out_logits) {
  return strata::cabi_impl::strata_slot_step_batch(handle, B, slot_ids, toks, positions, out_next_toks, out_logits);
}

int32_t strata_slot_spec_step_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* positions, int32_t draft_k, int32_t* out_emitted, int32_t* out_counts) {
  return strata::cabi_impl::strata_slot_spec_step_batch(handle, B, slot_ids, cur_toks, positions, draft_k, out_emitted, out_counts);
}

int32_t strata_slot_prefill_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* toks_flat, const int32_t* tok_offsets, const int32_t* start_positions, int32_t* out_first_toks, float* out_logits) {
  return strata::cabi_impl::strata_slot_prefill_batch(handle, B, slot_ids, toks_flat, tok_offsets, start_positions, out_first_toks, out_logits);
}

int32_t strata_warmup_batch_graphs(void* handle, int32_t max_slots, int32_t draft_k) {
  return strata::cabi_impl::strata_warmup_batch_graphs(handle, max_slots, draft_k);
}

int32_t strata_prefix_save(void* handle, int32_t kv_len) {
  return strata::cabi_impl::strata_prefix_save(handle, kv_len);
}

int32_t strata_slot_prefix_save(void* handle, int32_t slot_id, int32_t kv_len) {
  return strata::cabi_impl::strata_slot_prefix_save(handle, slot_id, kv_len);
}

int32_t strata_prefix_restore(void* handle, int32_t snap_id) {
  return strata::cabi_impl::strata_prefix_restore(handle, snap_id);
}

void strata_prefix_free(void* handle, int32_t snap_id) {
  strata::cabi_impl::strata_prefix_free(handle, snap_id);
}

int32_t strata_resume_lm_head(void* handle, float* out_last_logits) {
  return strata::cabi_impl::strata_resume_lm_head(handle, out_last_logits);
}

int32_t strata_get_cached_argmax(void* handle) {
  return strata::cabi_impl::strata_get_cached_argmax(handle);
}

void strata_get_telemetry(void* handle, float* out_excess, float* out_tail) {
  strata::cabi_impl::strata_get_telemetry(handle, out_excess, out_tail);
}

void strata_get_stats(void* handle, strata::RuntimeStats* out_stats) {
  strata::cabi_impl::strata_get_stats(handle, out_stats);
}

void strata_slot_release(void* handle, int32_t slot_id) {
  strata::cabi_impl::strata_slot_release(handle, slot_id);
}

int32_t strata_get_vmm_stats(void* handle, int64_t* out_mapped_bytes, int64_t* out_cap_bytes, int64_t* out_free_cache_bytes, int64_t* out_peak_bytes) {
  return strata::cabi_impl::strata_get_vmm_stats(handle, out_mapped_bytes, out_cap_bytes, out_free_cache_bytes, out_peak_bytes);
}

int64_t strata_get_vmm_warm_cap(void* handle) {
  return strata::cabi_impl::strata_get_vmm_warm_cap(handle);
}

float strata_set_single_yarn(void* handle, int32_t need_ctx) {
  return strata::cabi_impl::strata_set_single_yarn(handle, need_ctx);
}

float strata_set_slot_yarn(void* handle, int32_t slot_id, int32_t need_ctx) {
  return strata::cabi_impl::strata_set_slot_yarn(handle, slot_id, need_ctx);
}

int32_t strata_get_yarn_info(void* handle, float* out_orig_max_pos, float* out_max_yarn, int32_t* out_dynamic) {
  return strata::cabi_impl::strata_get_yarn_info(handle, out_orig_max_pos, out_max_yarn, out_dynamic);
}

int32_t strata_get_moe_info(void* handle, int32_t* out_mode, float* out_mass_thresh, int32_t* out_min_k, int32_t* out_max_k, int64_t* out_experts_vram_bytes) {
  return strata::cabi_impl::strata_get_moe_info(handle, out_mode, out_mass_thresh, out_min_k, out_max_k, out_experts_vram_bytes);
}

void strata_test_dequant_row(int32_t qtype, const uint8_t* src, float* dst, int32_t cols) {
  strata::cabi_impl::strata_test_dequant_row(qtype, src, dst, cols);
}

void strata_set_batch_spec_params(void* handle, float min_p, int32_t min_k) {
  strata::cabi_impl::strata_set_batch_spec_params(handle, min_p, min_k);
}

void strata_clear_suffix_cache(void* handle) {
  strata::cabi_impl::strata_clear_suffix_cache(handle);
}

void strata_set_prefill_chunk(void* handle, int32_t chunk_m) {
  strata::cabi_impl::strata_set_prefill_chunk(handle, chunk_m);
}

void strata_set_prefill_profile(void* handle, int32_t enabled) {
  strata::cabi_impl::strata_set_prefill_profile(handle, enabled);
}

void strata_set_w3_fp4_prefill(int32_t mode) {
  strata::cabi_impl::strata_set_w3_fp4_prefill(mode);
}

void strata_set_v135_lt_mask(void* handle, int32_t mask) {
  strata::cabi_impl::strata_set_v135_lt_mask(handle, mask);
}

int32_t strata_hotswap_moe(void* handle, int32_t target_mode, float mass_thresh, int32_t min_k, int32_t max_k, int64_t vmm_cap_mib, int64_t vmm_warm_mib) {
  return strata::cabi_impl::strata_hotswap_moe(handle, target_mode, mass_thresh, min_k, max_k, vmm_cap_mib, vmm_warm_mib);
}

int32_t strata_sleep(void* handle, int32_t level) {
  return strata::cabi_impl::strata_sleep(handle, level);
}

int32_t strata_wake_up(void* handle) {
  return strata::cabi_impl::strata_wake_up(handle);
}

int32_t strata_is_sleeping(void* handle) {
  return strata::cabi_impl::strata_is_sleeping(handle);
}

void strata_set_qsa_enabled(void* handle, int32_t enabled) {
  strata::cabi_impl::strata_set_qsa_enabled(handle, enabled);
}

void strata_test_q8x2_quant_dequant(const float* src, float* dst, int32_t cols) {
  strata::cabi_impl::strata_test_q8x2_quant_dequant(src, dst, cols);
}

int32_t strata_load_dflash2(void* handle, const char* dir_path) {
  return strata::cabi_impl::strata_load_dflash2(handle, dir_path);
}

void strata_set_dflash2_enabled(void* handle, int32_t enabled) {
  strata::cabi_impl::strata_set_dflash2_enabled(handle, enabled);
}

int32_t strata_load_loop_pack(void* handle, const char* dir_path) {
  return strata::cabi_impl::strata_load_loop_pack(handle, dir_path);
}

int32_t strata_set_default_loop_passes(void* handle, int32_t num_passes) {
  return strata::cabi_impl::strata_set_default_loop_passes(handle, num_passes);
}

int32_t strata_set_single_loop_passes(void* handle, int32_t num_passes) {
  return strata::cabi_impl::strata_set_single_loop_passes(handle, num_passes);
}

int32_t strata_set_slot_loop_passes(void* handle, int32_t slot_id, int32_t num_passes) {
  return strata::cabi_impl::strata_set_slot_loop_passes(handle, slot_id, num_passes);
}

float strata_set_default_loop_cd_omega(void* handle, float omega) {
  return strata::cabi_impl::strata_set_default_loop_cd_omega(handle, omega);
}

float strata_set_single_loop_cd_omega(void* handle, float omega) {
  return strata::cabi_impl::strata_set_single_loop_cd_omega(handle, omega);
}

float strata_set_slot_loop_cd_omega(void* handle, int32_t slot_id, float omega) {
  return strata::cabi_impl::strata_set_slot_loop_cd_omega(handle, slot_id, omega);
}

int32_t strata_get_loop_info(void* handle, int32_t* out_loaded, int32_t* out_default_passes, int32_t* out_max_passes, int32_t* out_core_start, int32_t* out_core_end) {
  return strata::cabi_impl::strata_get_loop_info(handle, out_loaded, out_default_passes, out_max_passes, out_core_start, out_core_end);
}

int32_t strata_get_loop_cond_graph_info(void* handle, int32_t* out_compiled, int32_t* out_runtime_enabled, int32_t* out_captured_slots, uint64_t* out_total_launches, int32_t* out_last_halted_pass) {
  return strata::cabi_impl::strata_get_loop_cond_graph_info(handle, out_compiled, out_runtime_enabled, out_captured_slots, out_total_launches, out_last_halted_pass);
}

int32_t strata_set_loop_halt_eps(void* handle, float halt_eps) {
  return strata::cabi_impl::strata_set_loop_halt_eps(handle, halt_eps);
}

int32_t strata_set_loop_halt_eps_by_pass(void* handle, int32_t enabled, const float* eps_by_pass_8) {
  return strata::cabi_impl::strata_set_loop_halt_eps_by_pass(handle, enabled, eps_by_pass_8);
}

int32_t strata_get_last_tok_vel(void* handle, float* out_vel, int32_t max_m) {
  return strata::cabi_impl::strata_get_last_tok_vel(handle, out_vel, max_m);
}

int32_t strata_set_w2_draft_lm_head(void* handle, const uint8_t* host_ptr, int32_t rows, int32_t cols, int64_t nbytes, const int32_t* vocab_map) {
  return strata::cabi_impl::strata_set_w2_draft_lm_head(handle, host_ptr, rows, cols, nbytes, vocab_map);
}

int32_t strata_load_w2_draft_lm_head_vmap_file(void* handle, const char* file_path, const char* vmap_path, int64_t file_offset, int32_t rows, int32_t cols, int64_t nbytes) {
  return strata::cabi_impl::strata_load_w2_draft_lm_head_vmap_file(handle, file_path, vmap_path, file_offset, rows, cols, nbytes);
}

int32_t strata_load_w2_draft_lm_head_file(void* handle, const char* file_path, int64_t file_offset, int32_t rows, int32_t cols, int64_t nbytes) {
  return strata::cabi_impl::strata_load_w2_draft_lm_head_file(handle, file_path, file_offset, rows, cols, nbytes);
}

void strata_set_moe_union_budget(void* handle, int32_t cap_per_req, int32_t cap_max, int32_t keep_min, float beta) {
  strata::cabi_impl::strata_set_moe_union_budget(handle, cap_per_req, cap_max, keep_min, beta);
}

void strata_set_moe_union_cap(void* handle, int32_t cap_per_req, int32_t cap_max, int32_t keep_core, float beta) {
  strata::cabi_impl::strata_set_moe_union_cap(handle, cap_per_req, cap_max, keep_core, beta);
}

void strata_set_moe_skip_mask(void* handle, uint64_t skip_mask) {
  strata::cabi_impl::strata_set_moe_skip_mask(handle, skip_mask);
}

void strata_set_moe_mass_prune(void* handle, float mass_thresh, int32_t min_k, int32_t max_k, int32_t prune_all) {
  strata::cabi_impl::strata_set_moe_mass_prune(handle, mass_thresh, min_k, max_k, prune_all);
}

void strata_set_spec_verify_params(void* handle, int32_t accept_top_k, float accept_margin, float accept_soft, int32_t mtp_sample) {
  strata::cabi_impl::strata_set_spec_verify_params(handle, accept_top_k, accept_margin, accept_soft, mtp_sample);
}

int32_t strata_slot_spec_step_batch_ex(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* positions, int32_t draft_k, const strata::SlotSpecParams* slot_params, int32_t* out_emitted, int32_t* out_counts) {
  return strata::cabi_impl::strata_slot_spec_step_batch_ex(handle, B, slot_ids, cur_toks, positions, draft_k, slot_params, out_emitted, out_counts);
}

int32_t strata_slot_spec_last_noeos(void* handle, int32_t B, int32_t* out_noeos) {
  return strata::cabi_impl::strata_slot_spec_last_noeos(handle, B, out_noeos);
}

int32_t strata_slot_set_grammar_bitmaps(void* handle, const uint32_t* host_bitmaps, int32_t n_rows, int32_t words_per_row) {
  return strata::cabi_impl::strata_slot_set_grammar_bitmaps(handle, host_bitmaps, n_rows, words_per_row);
}

int32_t strata_slot_set_grammar_draft_cb(void* handle, ::StrataGrammarDraftCb cb, void* ctx) {
  return strata::cabi_impl::strata_slot_set_grammar_draft_cb(handle, cb, ctx);
}

int32_t strata_cuda_device_name(char* buf, int32_t max_len) {
  return strata::cabi_impl::strata_cuda_device_name(buf, max_len);
}

int32_t strata_load_vision_ex(void* handle, const char* model_dir, int32_t dynamic_mode) {
  return strata::cabi_impl::strata_load_vision_ex(handle, model_dir, dynamic_mode);
}

int32_t strata_load_vision(void* handle, const char* model_dir) {
  return strata::cabi_impl::strata_load_vision(handle, model_dir);
}

int32_t strata_get_vision_mode(void* handle) {
  return strata::cabi_impl::strata_get_vision_mode(handle);
}

int32_t strata_get_vision_info(void* handle, int32_t* out_loaded, int32_t* out_hidden, int32_t* out_patch_size, int32_t* out_merge_size, int64_t* out_vram_bytes) {
  return strata::cabi_impl::strata_get_vision_info(handle, out_loaded, out_hidden, out_patch_size, out_merge_size, out_vram_bytes);
}

int32_t strata_vision_encode_image(void* handle, const float* patches_f32, int32_t grid_t, int32_t grid_h, int32_t grid_w, float* out_embeds_host) {
  return strata::cabi_impl::strata_vision_encode_image(handle, patches_f32, grid_t, grid_h, grid_w, out_embeds_host);
}

int32_t strata_prefill_vision(void* handle, const int32_t* toks, int32_t n_tok, int32_t start_pos, const int32_t* mrope_pos3, int32_t rope_delta, const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis, int32_t want_logits, float* out_logits) {
  return strata::cabi_impl::strata_prefill_vision(handle, toks, n_tok, start_pos, mrope_pos3, rope_delta, vis_embeds, vis_tok_idx, n_vis, want_logits, out_logits);
}

int32_t strata_slot_prefill_vision(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_tok, int32_t start_pos, const int32_t* mrope_pos3, int32_t rope_delta, const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis, int32_t want_logits, float* out_logits) {
  return strata::cabi_impl::strata_slot_prefill_vision(handle, slot_id, toks, n_tok, start_pos, mrope_pos3, rope_delta, vis_embeds, vis_tok_idx, n_vis, want_logits, out_logits);
}

int32_t strata_seed_shared_sam(void* handle, const int32_t* toks, int32_t n_toks) {
  return strata::cabi_impl::strata_seed_shared_sam(handle, toks, n_toks);
}

int32_t strata_set_rope_delta(void* handle, int32_t slot_id, int32_t delta) {
  return strata::cabi_impl::strata_set_rope_delta(handle, slot_id, delta);
}

int64_t strata_slot_prefix_state_bytes(void* h, int32_t sid, int32_t kv_len) {
  return strata::cabi_impl::strata_slot_prefix_state_bytes(h, sid, kv_len);
}

int64_t strata_slot_export_prefix_state(void* h, int32_t sid, int32_t kv_len, uint8_t* out, int64_t cap) {
  return strata::cabi_impl::strata_slot_export_prefix_state(h, sid, kv_len, out, cap);
}

int32_t strata_slot_import_prefix_state(void* h, int32_t sid, const uint8_t* in, int64_t nbytes) {
  return strata::cabi_impl::strata_slot_import_prefix_state(h, sid, in, nbytes);
}

int32_t strata_slot_set_cpu_suffix_hints(void* h, int32_t sid, const int32_t* ids, int32_t len) {
  return strata::cabi_impl::strata_slot_set_cpu_suffix_hints(h, sid, ids, len);
}

int32_t strata_slot_set_cpu_suffix_hints_ex(void* handle, int32_t slot_id, const int32_t* hint_ids, int32_t hint_len, int32_t matched_len, int32_t from_cursor, int32_t source_kind, int32_t recommended_tier) {
  return strata::cabi_impl::strata_slot_set_cpu_suffix_hints_ex(handle, slot_id, hint_ids, hint_len, matched_len, from_cursor, source_kind, recommended_tier);
}

const uint8_t* strata_get_ple_host_ptr(void* h, int64_t* out_nbytes, int32_t* out_row_bytes) {
  return strata::cabi_impl::strata_get_ple_host_ptr(h, out_nbytes, out_row_bytes);
}

int32_t strata_slot_loopd_pipeline(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t* out_toks, int32_t* out_eos_guard_saves) {
  return strata::cabi_impl::strata_slot_loopd_pipeline(handle, slot_id, cur_tok, pos0, max_rounds, token_budget, sp, eos_ids, n_eos, ignore_eos, block_premature_eos, out_toks, out_eos_guard_saves);
}

int32_t strata_load_loopd_lora(void* handle, const char* ldra_path) {
  return strata::cabi_impl::strata_load_loopd_lora(handle, ldra_path);
}

int32_t strata_get_loopd_info(void* handle, int32_t* out_lora_loaded, int32_t* out_rank, int32_t* out_has_bridge, int64_t* out_vram_bytes) {
  return strata::cabi_impl::strata_get_loopd_info(handle, out_lora_loaded, out_rank, out_has_bridge, out_vram_bytes);
}

int32_t strata_test_loopd_parity(void* handle, int32_t slot_id, const int32_t* prompt_toks, int32_t n_prompt, int32_t n_steps, int32_t target_T, int32_t* out_ref_toks, int32_t* out_pipe_toks, float* out_unsafe_excess) {
  return strata::cabi_impl::strata_test_loopd_parity(handle, slot_id, prompt_toks, n_prompt, n_steps, target_T, out_ref_toks, out_pipe_toks, out_unsafe_excess);
}

int32_t strata_extract_loopd_teacher(void* handle, const int32_t* prompt_toks, int32_t n_prompt, int32_t n_gen, int32_t target_T, int32_t top_k, int32_t* out_rollout_toks, int32_t* out_topk_ids, float* out_topk_probs, uint16_t* out_p1_anchor_f16, uint16_t* out_p1_s0_f16, uint16_t* out_pT_hfinal_f16) {
  return strata::cabi_impl::strata_extract_loopd_teacher(handle, prompt_toks, n_prompt, n_gen, target_T, top_k, out_rollout_toks, out_topk_ids, out_topk_probs, out_p1_anchor_f16, out_p1_s0_f16, out_pT_hfinal_f16);
}

int32_t strata_slot_loop_self_spec(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k_df2, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t self_spec_mode, int32_t* out_toks, int32_t* out_eos_guard_saves) {
  return strata::cabi_impl::strata_slot_loop_self_spec(handle, slot_id, cur_tok, pos0, draft_k_df2, max_rounds, token_budget, sp, eos_ids, n_eos, ignore_eos, block_premature_eos, self_spec_mode, out_toks, out_eos_guard_saves);
}

int32_t strata_slot_ponder_on_fork(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k_df2, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, float tau_ponder, float fork_omega, int32_t* out_toks, int32_t* out_eos_guard_saves) {
  return strata::cabi_impl::strata_slot_ponder_on_fork(handle, slot_id, cur_tok, pos0, draft_k_df2, max_rounds, token_budget, sp, eos_ids, n_eos, ignore_eos, block_premature_eos, tau_ponder, fork_omega, out_toks, out_eos_guard_saves);
}

int32_t strata_test_half_verify_logits(void* handle, int32_t slot_id, const int32_t* toks, int32_t N, int32_t pos0, int32_t target_T, int32_t run_half, float* out_logits_f32) {
  return strata::cabi_impl::strata_test_half_verify_logits(handle, slot_id, toks, N, pos0, target_T, run_half, out_logits_f32);
}

int32_t strata_slot_spec_devloop(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t* out_toks, int32_t* out_eos_guard_saves) {
  return strata::cabi_impl::strata_slot_spec_devloop(handle, slot_id, cur_tok, pos0, draft_k, max_rounds, token_budget, sp, eos_ids, n_eos, ignore_eos, block_premature_eos, out_toks, out_eos_guard_saves);
}

int32_t strata_slot_spec_devloop_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* pos0s, int32_t draft_k, int32_t max_rounds, const int32_t* token_budgets, const strata::SlotSpecParams* sp_arr, const int32_t* eos_ids, int32_t n_eos, const int32_t* ignore_eos_arr, const int32_t* block_premature_eos_arr, int32_t out_stride, int32_t* out_toks, int32_t* out_counts, int32_t* out_eos_guard_saves) {
  return strata::cabi_impl::strata_slot_spec_devloop_batch(handle, B, slot_ids, cur_toks, pos0s, draft_k, max_rounds, token_budgets, sp_arr, eos_ids, n_eos, ignore_eos_arr, block_premature_eos_arr, out_stride, out_toks, out_counts, out_eos_guard_saves);
}

int32_t strata_extract_dflash2_taps(void* handle, const int32_t* toks, int32_t n_toks, int32_t loop_passes, uint16_t* out_bf16_feats) {
  return strata::cabi_impl::strata_extract_dflash2_taps(handle, toks, n_toks, loop_passes, out_bf16_feats);
}

int32_t strata_df2_copy_last_taps(void* handle, float* host_out, int32_t max_rows) {
  return strata::cabi_impl::strata_df2_copy_last_taps(handle, host_out, max_rows);
}

int32_t strata_extract_dflash2_taps_and_hfinal(void* handle, const int32_t* toks, int32_t n_toks, int32_t loop_passes, uint16_t* out_bf16_feats, uint16_t* out_bf16_h_final) {
  return strata::cabi_impl::strata_extract_dflash2_taps_and_hfinal(handle, toks, n_toks, loop_passes, out_bf16_feats, out_bf16_h_final);
}

int32_t strata_export_lm_head_fp16(void* handle, uint16_t* out_fp16) {
  return strata::cabi_impl::strata_export_lm_head_fp16(handle, out_fp16);
}

int32_t strata_load_photon_ex(void* handle, const char* hfp_path, int32_t threshold, int32_t lazy_spans, int32_t front_anchor, int32_t tail_exact, float adaptive_r_thresh, int32_t decode_lazy) {
  return strata::cabi_impl::strata_load_photon_ex(handle, hfp_path, threshold, lazy_spans, front_anchor, tail_exact, adaptive_r_thresh, decode_lazy);
}

int32_t strata_load_photon(void* handle, const char* hfp_path, int32_t threshold, int32_t lazy_spans) {
  return strata::cabi_impl::strata_load_photon(handle, hfp_path, threshold, lazy_spans);
}

int32_t strata_load_photon_c4(void* handle, const char* hfp_c4_path, float adaptive_r_c4) {
  return strata::cabi_impl::strata_load_photon_c4(handle, hfp_c4_path, adaptive_r_c4);
}

int32_t strata_slot_prefill_photon_ex(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_toks, int32_t start_pos, float adaptive_r_override, int32_t force_c4, int32_t* out_first_tok, float* out_logits) {
  return strata::cabi_impl::strata_slot_prefill_photon_ex(handle, slot_id, toks, n_toks, start_pos, adaptive_r_override, force_c4, out_first_tok, out_logits);
}

int32_t strata_slot_prefill_photon(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_toks, int32_t start_pos, int32_t* out_first_tok, float* out_logits) {
  return strata::cabi_impl::strata_slot_prefill_photon(handle, slot_id, toks, n_toks, start_pos, out_first_tok, out_logits);
}

int32_t strata_slot_photon_lazy_tick(void* handle, int32_t slot_id) {
  return strata::cabi_impl::strata_slot_photon_lazy_tick(handle, slot_id);
}

int32_t strata_get_photon_info(void* handle, int32_t* out_loaded, int32_t* out_compress_factor, int32_t* out_threshold, int32_t* out_lazy_spans, int64_t* out_vram_bytes) {
  return strata::cabi_impl::strata_get_photon_info(handle, out_loaded, out_compress_factor, out_threshold, out_lazy_spans, out_vram_bytes);
}

int32_t strata_get_photon_info_ex(void* handle, int32_t* out_front_anchor, int32_t* out_tail_exact, float* out_adaptive_r_thresh, int32_t* out_decode_lazy) {
  return strata::cabi_impl::strata_get_photon_info_ex(handle, out_front_anchor, out_tail_exact, out_adaptive_r_thresh, out_decode_lazy);
}

int32_t strata_get_photon_c4_info(void* handle, int32_t* out_c4_loaded, float* out_adaptive_r_c4, int64_t* out_c4_weight_bytes) {
  return strata::cabi_impl::strata_get_photon_c4_info(handle, out_c4_loaded, out_adaptive_r_c4, out_c4_weight_bytes);
}

int32_t strata_extract_photon_teacher_v2(void* handle, const int32_t* toks, int32_t n_toks, int32_t compress_factor, uint16_t* out_hbar2_f16, uint16_t* out_qsa_k_ex_f16, uint16_t* out_qsa_v_ex_f16, uint16_t* out_qsa_idxk_ex_f16, uint16_t* out_qsa_kc_f16, uint16_t* out_qsa_vc_f16, uint16_t* out_qsa_idxkc_f16, uint16_t* out_gdn_qkv_c_f16, float* out_gdn_ba_c_f32, uint16_t* out_gdn_S_ex_f16, float* out_gdn_dt_a_f32, float* out_qsa_knorm_f32, float* out_qsa_idxknorm_f32, int32_t n_q_probes, uint16_t* out_qsa_q_ex_f16, uint16_t* out_qsa_idxq_ex_f16) {
  return strata::cabi_impl::strata_extract_photon_teacher_v2(handle, toks, n_toks, compress_factor, out_hbar2_f16, out_qsa_k_ex_f16, out_qsa_v_ex_f16, out_qsa_idxk_ex_f16, out_qsa_kc_f16, out_qsa_vc_f16, out_qsa_idxkc_f16, out_gdn_qkv_c_f16, out_gdn_ba_c_f32, out_gdn_S_ex_f16, out_gdn_dt_a_f32, out_qsa_knorm_f32, out_qsa_idxknorm_f32, n_q_probes, out_qsa_q_ex_f16, out_qsa_idxq_ex_f16);
}

int32_t strata_extract_photon_teacher(void* handle, const int32_t* toks, int32_t n_toks, int32_t compress_factor, uint16_t* out_hbar2_f16, uint16_t* out_qsa_k_ex_f16, uint16_t* out_qsa_v_ex_f16, uint16_t* out_qsa_idxk_ex_f16, uint16_t* out_qsa_kc_f16, uint16_t* out_qsa_vc_f16, uint16_t* out_qsa_idxkc_f16, uint16_t* out_gdn_qkv_c_f16, float* out_gdn_ba_c_f32, uint16_t* out_gdn_S_ex_f16, float* out_gdn_dt_a_f32, float* out_qsa_knorm_f32, float* out_qsa_idxknorm_f32) {
  return strata::cabi_impl::strata_extract_photon_teacher(handle, toks, n_toks, compress_factor, out_hbar2_f16, out_qsa_k_ex_f16, out_qsa_v_ex_f16, out_qsa_idxk_ex_f16, out_qsa_kc_f16, out_qsa_vc_f16, out_qsa_idxkc_f16, out_gdn_qkv_c_f16, out_gdn_ba_c_f32, out_gdn_S_ex_f16, out_gdn_dt_a_f32, out_qsa_knorm_f32, out_qsa_idxknorm_f32);
}

int32_t strata_load_l20_probe(void* handle, const char* path, float tau_override) {
  return strata::cabi_impl::strata_load_l20_probe(handle, path, tau_override);
}

int32_t strata_extract_l20_traces(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t max_steps, int32_t draft_k, uint16_t* out_h20_fp16, uint16_t* out_emb_fp16, uint8_t* out_rejected, int32_t* out_draft_pos, int32_t max_samples) {
  return strata::cabi_impl::strata_extract_l20_traces(handle, prompt_ids, prompt_len, max_steps, draft_k, out_h20_fp16, out_emb_fp16, out_rejected, out_draft_pos, max_samples);
}

int32_t strata_load_l12_probe(void* handle, const char* path, float tau_override) {
  return strata::cabi_impl::strata_load_l12_probe(handle, path, tau_override);
}

int32_t strata_extract_l12_traces(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t max_steps, int32_t draft_k, uint16_t* out_h12_fp16, uint16_t* out_emb_fp16, uint8_t* out_rejected, int32_t* out_draft_pos, int32_t max_samples) {
  return strata::cabi_impl::strata_extract_l12_traces(handle, prompt_ids, prompt_len, max_steps, draft_k, out_h12_fp16, out_emb_fp16, out_rejected, out_draft_pos, max_samples);
}

int32_t strata_slot_sparse_self_spec(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t* out_toks, int32_t* out_eos_guard_saves) {
  return strata::cabi_impl::strata_slot_sparse_self_spec(handle, slot_id, cur_tok, pos0, draft_k, max_rounds, token_budget, sp, eos_ids, n_eos, ignore_eos, block_premature_eos, out_toks, out_eos_guard_saves);
}

int32_t strata_get_dense_int8_info(void* handle, int32_t* out_loaded, int32_t* out_n_tensors, int64_t* out_vram_bytes) {
  return strata::cabi_impl::strata_get_dense_int8_info(handle, out_loaded, out_n_tensors, out_vram_bytes);
}

int32_t strata_extract_dflash2_teacher(void* handle, const int32_t* toks, int32_t n_toks, int32_t top_k, uint16_t* out_taps_bf16, int32_t* out_topk_ids, float* out_topk_logits, float* out_lse_f32, float* out_unsafe_excess) {
  return strata::cabi_impl::strata_extract_dflash2_teacher(handle, toks, n_toks, top_k, out_taps_bf16, out_topk_ids, out_topk_logits, out_lse_f32, out_unsafe_excess);
}

int32_t strata_export_dflash2_shared_weights(void* handle, uint16_t* out_tok_embd_bf16, uint16_t* out_lm_head_bf16) {
  return strata::cabi_impl::strata_export_dflash2_shared_weights(handle, out_tok_embd_bf16, out_lm_head_bf16);
}

int32_t strata_dflash2_debug_draft(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t anchor_tok, int32_t draft_k, int32_t use_w2_shortlist, int32_t* out_drafts, int32_t* out_top_ids, float* out_top_vals, float* out_sel_hid, uint16_t* out_taps_bf16) {
  return strata::cabi_impl::strata_dflash2_debug_draft(handle, prompt_ids, prompt_len, anchor_tok, draft_k, use_w2_shortlist, out_drafts, out_top_ids, out_top_vals, out_sel_hid, out_taps_bf16);
}

int32_t strata_load_lm_cert_sketch(void* handle, const char* path) {
  return strata::cabi_impl::strata_load_lm_cert_sketch(handle, path);
}

int32_t strata_eval_lm_cert_skip_on_prompt(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t n_decode_steps, int32_t draft_k, int32_t max_cands, int32_t* out_total_rows, int32_t* out_direct_pass, int32_t* out_refine_pass, int32_t* out_exact_matches, double* out_avg_cands, double* out_cert_ms, double* out_full_ms) {
  return strata::cabi_impl::strata_eval_lm_cert_skip_on_prompt(handle, prompt_ids, prompt_len, n_decode_steps, draft_k, max_cands, out_total_rows, out_direct_pass, out_refine_pass, out_exact_matches, out_avg_cands, out_cert_ms, out_full_ms);
}

int32_t strata_collect_moe_hessians(void* handle, const int32_t* toks_flat, const int32_t* seq_offs, int32_t n_seqs, float* out_H_gu, float* out_H_dn) {
  return strata::cabi_impl::strata_collect_moe_hessians(handle, toks_flat, seq_offs, n_seqs, out_H_gu, out_H_dn);
}

int32_t strata_get_hyperdrive_stats(void* handle, StrataHyperdriveCStats* out) {
  return strata::cabi_impl::strata_get_hyperdrive_stats(handle, out);
}

int32_t strata_qwen_orbital_init(void* handle, uint64_t tier_commit_hash, int32_t max_slots, int32_t max_forced, int32_t sink_blks, int32_t local_blks) {
  return strata::cabi_impl::strata_qwen_orbital_init(handle, tier_commit_hash, max_slots, max_forced, sink_blks, local_blks);
}

void* strata_qwen_orbital_get_ring_ptr(void* handle, int32_t* out_max_slots) {
  return strata::cabi_impl::strata_qwen_orbital_get_ring_ptr(handle, out_max_slots);
}

int32_t strata_qwen_orbital_set_forced_blocks(void* handle, int32_t slot_id, uint64_t tier_commit_hash, const uint32_t* blk_ids, int32_t count, int32_t query_pos, uint32_t max_l1_blk_hint, uint32_t flags) {
  return strata::cabi_impl::strata_qwen_orbital_set_forced_blocks(handle, slot_id, tier_commit_hash, blk_ids, count, query_pos, max_l1_blk_hint, flags);
}

int32_t strata_qwen_orbital_clear_slot(void* handle, int32_t slot_id) {
  return strata::cabi_impl::strata_qwen_orbital_clear_slot(handle, slot_id);
}

int32_t strata_qwen_orbital_get_stats(void* handle, StrataQwenOrbitalStats* out_stats) {
  return strata::cabi_impl::strata_qwen_orbital_get_stats(handle, out_stats);
}

int32_t strata_qwen_orbital_disable(void* handle) {
  return strata::cabi_impl::strata_qwen_orbital_disable(handle);
}

int32_t strata_set_kv_codec_mode(void* handle, int32_t mode, int32_t codec_sms) {
  return strata::cabi_impl::strata_set_kv_codec_mode(handle, mode, codec_sms);
}

int32_t strata_get_kv_codec_stats(void* handle, StrataKvCodecStats* out_stats) {
  return strata::cabi_impl::strata_get_kv_codec_stats(handle, out_stats);
}

void* strata_get_grammar_mailbox_ptr(void* handle, uint64_t* out_bytes) {
  return strata::cabi_impl::strata_get_grammar_mailbox_ptr(handle, out_bytes);
}

int32_t strata_slot_set_async_grammar(void* handle, int32_t slot_id, uint64_t generation, int32_t enable) {
  return strata::cabi_impl::strata_slot_set_async_grammar(handle, slot_id, generation, enable);
}

int32_t strata_slot_clear_async_grammar_carryover(void* handle, int32_t slot_id) {
  return strata::cabi_impl::strata_slot_clear_async_grammar_carryover(handle, slot_id);
}

int32_t strata_get_grammar_mailbox_stats(void* handle, StrataAsyncGrammarStats* out_stats) {
  return strata::cabi_impl::strata_get_grammar_mailbox_stats(handle, out_stats);
}

}  // extern "C"
