/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * test_glimmer_thought_gate.cu
 *
 * Comprehensive verification, PTX/SASS zero-spill target, <5 us GB10 latency
 * benchmark, :8085 fail-closed bypass proof, and offline FORGET_64 token-stream
 * evaluator for `[E6-1] ThoughtGate-SAM-PID` (`strata_glimmer_thought_gate.cuh`).
 * ============================================================================ */

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "strata_glimmer_thought_gate.cuh"

using namespace glimmer_thought_gate;

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_e));                                     \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

static const char* kDefaultTokenizerJson =
    "./models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json";

struct TestRunner {
  int passed = 0;
  int failed = 0;

  void check(const char* name, bool ok, const std::string& detail = "") {
    if (ok) {
      ++passed;
      std::printf("  [PASS] %s%s%s\n", name, detail.empty() ? "" : " (",
                  detail.empty() ? "" : (detail + ")").c_str());
    } else {
      ++failed;
      std::printf("  [FAIL] %s%s%s\n", name, detail.empty() ? "" : " (",
                  detail.empty() ? "" : (detail + ")").c_str());
    }
  }
};

struct ReplayOutcome {
  std::vector<int32_t> out_tokens;
  uint32_t             final_trigger = 0u;
  uint16_t             final_words   = 0u;
};

/* Compute exact rolling longest previous suffix match length L_sam[i] for
 * token stream (mirrors online SAM longest repeated suffix at each step). */
static std::vector<int32_t> compute_rolling_sam_lens(const std::vector<int32_t>& seq) {
  const int n = int(seq.size());
  std::vector<int32_t> sam(n, 0);
  for (int i = 1; i < n; ++i) {
    int best = 0;
    for (int j = 0; j < i; ++j) {
      if (seq[j] != seq[i]) continue;
      int k = 1;
      while (j - k >= 0 && seq[j - k] == seq[i - k] && k < 128) {
        ++k;
      }
      if (k > best) best = k;
    }
    sam[i] = best;
  }
  return sam;
}

static ReplayOutcome run_gpu_replay(
    const ThoughtGateDeviceContext& ctx,
    const ThoughtGateConfig& cfg,
    const std::vector<int32_t>& seq_tokens,
    const std::vector<int32_t>& seq_sam_lens,
    const std::vector<float>& seq_entropies,
    bool start_in_thought) {
  const int32_t n = int32_t(seq_tokens.size());
  int32_t*  d_in    = nullptr;
  int32_t*  d_sam   = nullptr;
  float*    d_ent   = nullptr;
  int32_t*  d_out   = nullptr;
  int32_t*  d_len   = nullptr;
  uint32_t* d_trig  = nullptr;
  uint16_t* d_words = nullptr;

  CUDA_CHECK(cudaMalloc(&d_in, size_t(std::max(1, n)) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, size_t(std::max(1, n)) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_len, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_trig, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_words, sizeof(uint16_t)));

  if (n > 0) {
    CUDA_CHECK(cudaMemcpy(d_in, seq_tokens.data(), size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice));
  }
  if (!seq_sam_lens.empty()) {
    CUDA_CHECK(cudaMalloc(&d_sam, size_t(n) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_sam, seq_sam_lens.data(), size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice));
  }
  if (!seq_entropies.empty()) {
    CUDA_CHECK(cudaMalloc(&d_ent, size_t(n) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_ent, seq_entropies.data(), size_t(n) * sizeof(float), cudaMemcpyHostToDevice));
  }

  thought_gate_replay_seq_kernel<<<dim3(1u), dim3(32u)>>>(
      cfg, ctx.d_tok_word_inc, ctx.d_tok_term_mask,
      d_in, d_sam, d_ent, n, start_in_thought,
      d_out, d_len, d_trig, d_words);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  ReplayOutcome res;
  int32_t emitted_len = 0;
  CUDA_CHECK(cudaMemcpy(&emitted_len, d_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&res.final_trigger, d_trig, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&res.final_words, d_words, sizeof(uint16_t), cudaMemcpyDeviceToHost));
  res.out_tokens.resize(size_t(std::max(0, emitted_len)));
  if (emitted_len > 0) {
    CUDA_CHECK(cudaMemcpy(res.out_tokens.data(), d_out, size_t(emitted_len) * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }

  cudaFree(d_in);
  if (d_sam) cudaFree(d_sam);
  if (d_ent) cudaFree(d_ent);
  cudaFree(d_out);
  cudaFree(d_len);
  cudaFree(d_trig);
  cudaFree(d_words);
  return res;
}

static int run_replay_batch_file(
    const ThoughtGateDeviceContext& ctx,
    const std::string& in_path,
    const std::string& out_path) {
  std::ifstream ifs(in_path);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "Failed to open replay input: %s\n", in_path.c_str());
    return 1;
  }
  std::ofstream ofs(out_path);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "Failed to open replay output: %s\n", out_path.c_str());
    return 1;
  }

  std::string line;
  int count = 0;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string task_id;
    int max_words = 400;
    int soft_cap  = 340;
    int sam_hard  = 64;
    if (!(iss >> task_id >> max_words >> soft_cap >> sam_hard)) continue;
    std::vector<int32_t> toks;
    int32_t tid = 0;
    while (iss >> tid) toks.push_back(tid);

    ThoughtGateConfig cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, /*enabled=*/1);
    cfg.max_words     = uint16_t(max_words);
    cfg.soft_word_cap = uint16_t(soft_cap);
    cfg.sam_hard_len  = sam_hard;
    cfg.enable_pid    = 1u;

    std::vector<int32_t> sam_lens = compute_rolling_sam_lens(toks);
    std::vector<float>   ents(toks.size(), 0.5f);
    ReplayOutcome out = run_gpu_replay(ctx, cfg, toks, sam_lens, ents, /*start_in_thought=*/false);

    ofs << task_id << " " << out.final_trigger << " " << out.final_words << " " << out.out_tokens.size();
    for (int32_t t : out.out_tokens) {
      ofs << " " << t;
    }
    ofs << "\n";
    ++count;
  }
  std::printf("[ThoughtGate] GPU replay processed %d sequences -> %s\n", count, out_path.c_str());
  return 0;
}

int main(int argc, char** argv) {
  std::string tok_path =
      std::getenv("NEUTR_MODEL_DIR")
          ? (std::string(std::getenv("NEUTR_MODEL_DIR")) + "/tokenizer.json")
          : std::string(kDefaultTokenizerJson);
  std::string replay_in;
  std::string replay_out;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--tokenizer" && i + 1 < argc) {
      tok_path = argv[++i];
    } else if (a == "--replay-file" && i + 2 < argc) {
      replay_in  = argv[++i];
      replay_out = argv[++i];
    }
  }

  std::printf("=== [E6-1] ThoughtGate-SAM-PID Verification & GB10 Latency Suite ===\n");
  TestRunner tr;

  /* 1. Build real 394.6 KiB L2 LUTs from Muse-Glimmer tokenizer.json */
  ThoughtGateHostLuts luts;
  std::string err_msg;
  bool built = build_luts_from_tokenizer_json(tok_path, luts, &err_msg);
  if (!built) {
    std::fprintf(stderr, "LUT build failed: %s\n", err_msg.c_str());
    return 1;
  }
  tr.check("lut_size_394_6_kib",
           luts.tok_word_inc.size() == 202048u && luts.tok_term_mask.size() == 202048u &&
               kThoughtGateLutBytes == 404096u,
           "2 x 202048 B = 404096 B = 394.625 KiB, parsed=" + std::to_string(luts.parsed_vocab_entries));
  tr.check("fsm_4byte_and_pid_2reg_sizes",
           sizeof(ThoughtGateFsm4B) == 4u && sizeof(ThoughtGatePid2Reg) == 8u,
           "FSM=4B, PID=8B (2x32b regs)");

  /* Verify key real vocab tokens */
  tr.check("real_vocab_token_masks",
           (luts.tok_term_mask[26] & kTmEndsDot) != 0u &&            /* '.' */
               (luts.tok_term_mask[335] & kTmConfirmedEnd) != 0u &&  /* '.\n' */
               (luts.tok_term_mask[1574] & kTmConfirmedEnd) != 0u && /* '.\n\n' */
               (luts.tok_term_mask[13126] & kTmAbbrevStem) != 0u &&  /* ' Mr' */
               (luts.tok_term_mask[5057] & kTmAbbrevStem) != 0u &&   /* ' Dr' */
               (luts.tok_term_mask[2071] & kTmAbbrevStem) != 0u &&   /* '.g' */
               (luts.tok_term_mask[2699] & kTmAbbrevStem) != 0u &&   /* '.e' */
               (luts.tok_term_mask[5071] & kTmAbbrevStem) != 0u &&   /* ' vs' */
               (luts.tok_term_mask[6541] & kTmAbbrevStem) != 0u &&   /* ' etc' */
               (luts.tok_term_mask[31] & kTmEndsDigit) != 0u &&      /* '3' */
               (luts.tok_term_mask[981] & kTmStartsDigit) != 0u &&   /* '14' */
               (luts.tok_term_mask[1043] & (kTmEndsDot | kTmConfirmedEnd)) == 0u, /* '...' */
           "abbrevs=" + std::to_string(luts.abbrev_stem_count) +
               " sent_ends=" + std::to_string(luts.sent_end_count));

  ThoughtGateDeviceContext ctx;
  CUDA_CHECK(ctx.init(luts, 32));
  CUDA_CHECK(cudaDeviceSynchronize());

  if (!replay_in.empty()) {
    int rc = run_replay_batch_file(ctx, replay_in, replay_out);
    ctx.destroy();
    return rc;
  }

  /* 2. STRICT :8085 FAIL-CLOSED BYPASS TEST (tier <= GLIMMER_HYPERDRIVE_SAFE) */
  {
    int32_t*  d_cand = nullptr;
    int32_t*  d_sam  = nullptr;
    float*    d_ent  = nullptr;
    int32_t*  d_out  = nullptr;
    uint32_t* d_trig = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cand, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sam, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_trig, sizeof(uint32_t)));

    int32_t h_cand = 290; /* ' the' */
    int32_t h_sam  = 128; /* >> 64! Would fire hard SAM breaker if not bypassed! */
    float   h_ent  = 9.5f;
    int32_t h_sentinel_out = 0x13572468;
    uint32_t h_sentinel_trg = 0xCAFEBABEu;
    ThoughtGateFsm4B init_fsm{};
    init_fsm.flags = kFsmConfirmedEnd;
    init_fsm.word_count = 999u; /* >> max_words = 400! */
    ThoughtGatePid2Reg init_pid{};
    init_pid.reg0_ema_integral = 0x11223344u;
    init_pid.reg1_stall_deriv  = 0x55667788u;

    CUDA_CHECK(cudaMemcpy(d_cand, &h_cand, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sam, &h_sam, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ent, &h_ent, sizeof(float), cudaMemcpyHostToDevice));

    bool all_bypassed = true;
    for (int test_case = 0; test_case < 3; ++test_case) {
      ThoughtGateConfig cfg = make_default_config(GLIMMER_HYPERDRIVE_SAFE, 1);
      cfg.max_words = 400u;
      cfg.soft_word_cap = 350u;
      if (test_case == 0) { cfg.hyperdrive_tier = GLIMMER_HYPERDRIVE_OFF;   cfg.enabled = 1; }
      if (test_case == 1) { cfg.hyperdrive_tier = GLIMMER_HYPERDRIVE_SAFE;  cfg.enabled = 1; }
      if (test_case == 2) { cfg.hyperdrive_tier = GLIMMER_HYPERDRIVE_TURBO; cfg.enabled = 0; }

      CUDA_CHECK(cudaMemcpy(d_out, &h_sentinel_out, sizeof(int32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_trig, &h_sentinel_trg, sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ctx.d_fsm_states, &init_fsm, sizeof(ThoughtGateFsm4B), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ctx.d_pid_states, &init_pid, sizeof(ThoughtGatePid2Reg), cudaMemcpyHostToDevice));

      /* Direct kernel launch (not just host wrapper!) to prove device-side line-1 fail-closed guard */
      thought_gate_step_kernel<<<dim3(1u), dim3(32u)>>>(
          cfg, ctx.d_tok_word_inc, ctx.d_tok_term_mask,
          d_cand, d_sam, nullptr, 0, 1.0f, d_ent,
          ctx.d_fsm_states, ctx.d_pid_states, d_out, d_trig);
      CUDA_CHECK(cudaDeviceSynchronize());

      int32_t got_out = 0;
      uint32_t got_trg = 0;
      ThoughtGateFsm4B got_fsm{};
      ThoughtGatePid2Reg got_pid{};
      CUDA_CHECK(cudaMemcpy(&got_out, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_trg, d_trig, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_fsm, ctx.d_fsm_states, sizeof(ThoughtGateFsm4B), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_pid, ctx.d_pid_states, sizeof(ThoughtGatePid2Reg), cudaMemcpyDeviceToHost));

      if (got_out != h_sentinel_out || got_trg != h_sentinel_trg ||
          std::memcmp(&got_fsm, &init_fsm, sizeof(init_fsm)) != 0 ||
          std::memcmp(&got_pid, &init_pid, sizeof(init_pid)) != 0) {
        all_bypassed = false;
      }
    }

    ThoughtGateConfig safe_cfg = make_default_config(GLIMMER_HYPERDRIVE_SAFE, 1);
    safe_cfg.max_words = 2u;
    safe_cfg.soft_word_cap = 1u;
    std::vector<int32_t> s_seq = {32542, 373, 220, 31, 26, 981, 26, 13528};
    ReplayOutcome r_safe = run_gpu_replay(ctx, safe_cfg, s_seq, {}, {}, false);
    all_bypassed = all_bypassed && (r_safe.final_trigger == TG_TRIGGER_BYPASS_SAFE_TIER) &&
                   (r_safe.out_tokens == s_seq);

    tr.check("port8085_fail_closed_bypass", all_bypassed,
             "OFF/SAFE/disabled: 0 device writes, bit-identical bypass");

    cudaFree(d_cand);
    cudaFree(d_sam);
    cudaFree(d_ent);
    cudaFree(d_out);
    cudaFree(d_trig);
  }

  /* 3. 4-BYTE 1-TOKEN LOOKBACK FSM: DECIMALS (`3.14`, `1.5`, `2.718`) */
  {
    ThoughtGateConfig cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);
    cfg.enable_pid      = 0u;
    cfg.min_words_floor = 2u;

    /* "Pi is 3.14 and e is 2.718. Next sentence." */
    std::vector<int32_t> dec1 = {32542, 373, 220, 31, 26, 981, 341, 325, 373, 220, 30, 26, 40234, 26, 13528, 17705, 26};
    cfg.max_words = 12u;
    cfg.soft_word_cap = 3u;
    ReplayOutcome o1 = run_gpu_replay(ctx, cfg, dec1, {}, {}, false);
    bool ok1 = (o1.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o1.out_tokens.size() == 15u) &&
               (o1.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o1.out_tokens[13] == 26) &&
               (o1.final_words == 9u);
    tr.check("fsm_decimal_3_14_and_2_718_suppression", ok1,
             "emitted=" + std::to_string(o1.out_tokens.size()) + "/15 words=" + std::to_string(o1.final_words));

    /* "Version 1.5 works well. Next sentence." */
    std::vector<int32_t> dec2 = {7301, 220, 29, 26, 33, 5844, 2515, 26, 13528, 17705, 26};
    cfg.max_words = 10u;
    cfg.soft_word_cap = 2u;
    ReplayOutcome o2 = run_gpu_replay(ctx, cfg, dec2, {}, {}, false);
    bool ok2 = (o2.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o2.out_tokens.size() == 9u) &&
               (o2.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o2.out_tokens[7] == 26) &&
               (o2.final_words == 5u);
    tr.check("fsm_decimal_1_5_suppression", ok2,
             "emitted=" + std::to_string(o2.out_tokens.size()) + "/9 words=" + std::to_string(o2.final_words));

    /* "In 2025. Next sentence." */
    std::vector<int32_t> num_end = {592, 220, 837, 33, 26, 13528, 17705, 26};
    cfg.max_words = 6u;
    cfg.soft_word_cap = 2u;
    ReplayOutcome o3 = run_gpu_replay(ctx, cfg, num_end, {}, {}, false);
    bool ok3 = (o3.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o3.out_tokens.size() == 6u) &&
               (o3.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o3.out_tokens[4] == 26) &&
               (o3.final_words == 2u);
    tr.check("fsm_digit_sentence_end_2025", ok3,
             "emitted=" + std::to_string(o3.out_tokens.size()) + "/6 words=" + std::to_string(o3.final_words));
  }

  /* 4. 4-BYTE 1-TOKEN LOOKBACK FSM: ABBREVIATIONS (`Mr.`, `Dr.`, `e.g.`, `i.e.`, `vs.`, `etc.`) */
  {
    ThoughtGateConfig cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);
    cfg.enable_pid      = 0u;
    cfg.min_words_floor = 2u;

    /* "Hello Mr. Smith and Dr. Jones. Next sentence." */
    std::vector<int32_t> ab1 = {19873, 13126, 26, 16445, 341, 5057, 26, 23770, 26, 13528, 17705, 26};
    cfg.max_words = 12u;
    cfg.soft_word_cap = 2u;
    ReplayOutcome o1 = run_gpu_replay(ctx, cfg, ab1, {}, {}, false);
    bool ok1 = (o1.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o1.out_tokens.size() == 10u) &&
               (o1.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o1.out_tokens[8] == 26) &&
               (o1.final_words == 6u);
    tr.check("fsm_abbrev_mr_dr_suppression", ok1,
             "emitted=" + std::to_string(o1.out_tokens.size()) + "/10 words=" + std::to_string(o1.final_words));

    /* "Use trees, e.g. B-trees, i.e. balanced ones. Next sentence." */
    std::vector<int32_t> ab2 = {7533, 18699, 24, 325, 2071, 26, 410, 1700, 7658, 24, 597, 2699, 26, 26226, 11645, 26, 13528, 17705, 26};
    cfg.max_words = 15u;
    cfg.soft_word_cap = 3u;
    ReplayOutcome o2 = run_gpu_replay(ctx, cfg, ab2, {}, {}, false);
    bool ok2 = (o2.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o2.out_tokens.size() == 17u) &&
               (o2.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o2.out_tokens[15] == 26);
    tr.check("fsm_abbrev_eg_ie_suppression", ok2,
             "emitted=" + std::to_string(o2.out_tokens.size()) + "/17 words=" + std::to_string(o2.final_words));

    /* "Compare A vs. B etc. Now stop. Next sentence." */
    std::vector<int32_t> ab3 = {33576, 352, 5071, 26, 410, 6541, 26, 8193, 5705, 26, 13528, 17705, 26};
    cfg.max_words = 12u;
    cfg.soft_word_cap = 3u;
    ReplayOutcome o3 = run_gpu_replay(ctx, cfg, ab3, {}, {}, false);
    bool ok3 = (o3.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o3.out_tokens.size() == 11u) &&
               (o3.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o3.out_tokens[9] == 26);
    tr.check("fsm_abbrev_vs_etc_suppression", ok3,
             "emitted=" + std::to_string(o3.out_tokens.size()) + "/11 words=" + std::to_string(o3.final_words));

    /* "Visit example.com/v2.0 for docs. Next sentence." */
    std::vector<int32_t> url = {37581, 3234, 1127, 6716, 30, 26, 28, 393, 37801, 26, 13528, 17705, 26};
    cfg.max_words = 12u;
    cfg.soft_word_cap = 2u;
    ReplayOutcome o4 = run_gpu_replay(ctx, cfg, url, {}, {}, false);
    bool ok4 = (o4.final_trigger == TG_TRIGGER_WORD_CAP_SENT) &&
               (o4.out_tokens.size() == 11u) &&
               (o4.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
               (o4.out_tokens[9] == 26);
    tr.check("fsm_url_and_version_suppression", ok4,
             "emitted=" + std::to_string(o4.out_tokens.size()) + "/11 words=" + std::to_string(o4.final_words));
  }

  /* 5. FUSED 2-REGISTER SAM & ENTROPY LOOP-BREAKER PID CONTROLLER */
  {
    ThoughtGateConfig cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);
    cfg.enable_pid = 1u;

    /* Test 5A: Hard SAM repetition loop-breaker (L_sam >= 64) inside thought block -> emits <|eom|> */
    std::vector<int32_t> seq(72, 290);
    std::vector<int32_t> sam_hard(72, 16); /* Below soft_len=32 until step 64 */
    sam_hard[64] = 64;                     /* Immediate 64-token SAM match -> hard circuit breaker */
    std::vector<float> ent_low(72, 0.4f);
    ReplayOutcome o_sam = run_gpu_replay(ctx, cfg, seq, sam_hard, ent_low, /*start_in_thought=*/true);
    bool found_eom_at_64 = (o_sam.out_tokens.size() == 72u) &&
                           (o_sam.out_tokens[64] == GLIMMER_TOK_EOM) &&
                           (o_sam.final_trigger == TG_TRIGGER_SAM_LOOP_HARD);
    tr.check("pid_sam_hard_64_eom_exit", found_eom_at_64,
             "step64_tok=" + std::to_string(o_sam.out_tokens[64]) + " (expected 200007 <|eom|>), then resumed answer");

    /* Test 5B: Ramping SAM pressure (32..63) triggers early PID <|eom|> exit before 64 */
    std::vector<int32_t> sam_ramp(64, 0);
    for (int i = 0; i < 64; ++i) sam_ramp[i] = i;
    ReplayOutcome o_ramp = run_gpu_replay(ctx, cfg, std::vector<int32_t>(64, 290), sam_ramp, std::vector<float>(64, 0.4f), true);
    int ramp_eom_pos = -1;
    for (int i = 0; i < int(o_ramp.out_tokens.size()); ++i) {
      if (o_ramp.out_tokens[i] == GLIMMER_TOK_EOM) { ramp_eom_pos = i; break; }
    }
    tr.check("pid_sam_ramp_early_eom_exit",
             ramp_eom_pos >= 44 && ramp_eom_pos < 64 && o_ramp.final_trigger == TG_TRIGGER_PID_ENTROPY_LOOP,
             "early_eom_at_sam_len=" + std::to_string(ramp_eom_pos));

    /* Test 5C: Transient 3-step entropy spike must NOT false-trigger */
    std::vector<int32_t> sam0(40, 0);
    std::vector<float>   ent_spike(40, 0.5f);
    ent_spike[10] = 5.0f;
    ent_spike[11] = 5.0f;
    ent_spike[12] = 5.0f;
    ReplayOutcome o_spike = run_gpu_replay(ctx, cfg, std::vector<int32_t>(40, 290), sam0, ent_spike, true);
    tr.check("pid_transient_entropy_no_false_trigger",
             o_spike.final_trigger == TG_TRIGGER_NONE && o_spike.out_tokens.size() == 40u,
             "trigger=" + std::to_string(o_spike.final_trigger));

    /* Test 5D: Sustained high-entropy stall via on-GPU warp top-K entropy (uniform 64 logits -> H=4.16) */
    const int topk_k = 64;
    float*    d_logits = nullptr;
    int32_t*  d_cand   = nullptr;
    int32_t*  d_sam_g  = nullptr;
    int32_t*  d_out    = nullptr;
    uint32_t* d_trig   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, topk_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cand, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sam_g, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_trig, sizeof(uint32_t)));

    std::vector<float> h_flat(topk_k, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_logits, h_flat.data(), topk_k * sizeof(float), cudaMemcpyHostToDevice));
    int32_t h_cand = 290, h_s0 = 0;
    CUDA_CHECK(cudaMemcpy(d_cand, &h_cand, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sam_g, &h_s0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ThoughtGateFsm4B   fsm_t = make_initial_fsm(/*in_thought_block=*/true);
    ThoughtGatePid2Reg pid_t = make_initial_pid();
    CUDA_CHECK(cudaMemcpy(ctx.d_fsm_states, &fsm_t, sizeof(fsm_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx.d_pid_states, &pid_t, sizeof(pid_t), cudaMemcpyHostToDevice));

    int trig_step = -1;
    int32_t trig_tok = -1;
    uint32_t trig_code = 0u;
    for (int step = 0; step < 40; ++step) {
      CUDA_CHECK(ctx.launch_step(cfg, 1, d_cand, d_sam_g, d_logits, topk_k, 1.0f, nullptr, d_out, d_trig));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&trig_tok, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&trig_code, d_trig, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      if (trig_code != TG_TRIGGER_NONE) {
        trig_step = step;
        break;
      }
    }
    tr.check("pid_gpu_warp_entropy_stall_eom_exit",
             trig_step >= int(cfg.min_stall_steps - 1) && trig_step < 25 &&
                 trig_tok == GLIMMER_TOK_EOM && trig_code == TG_TRIGGER_PID_ENTROPY_LOOP,
             "fired_at_step=" + std::to_string(trig_step) + " tok=" + std::to_string(trig_tok));

    /* 6. < 5 us SINGLE-STEP KERNEL RUNTIME BENCHMARK ON GB10 (sm_121a)
     * Measure BOTH CUDA-Graph-captured decode replay (actual :8086 decode path)
     * AND bare host-submitted kernel launch after GPU clock warmup. */
    ThoughtGateFsm4B   bench_fsm = make_initial_fsm(false);
    ThoughtGatePid2Reg bench_pid = make_initial_pid();
    CUDA_CHECK(cudaMemcpy(ctx.d_fsm_states, &bench_fsm, sizeof(bench_fsm), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx.d_pid_states, &bench_pid, sizeof(bench_pid), cudaMemcpyHostToDevice));

    std::vector<float> h_peaked(topk_k, -10.0f);
    h_peaked[0] = 10.0f;
    CUDA_CHECK(cudaMemcpy(d_logits, h_peaked.data(), topk_k * sizeof(float), cudaMemcpyHostToDevice));

    ThoughtGateConfig bench_cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);
    bench_cfg.max_words = 400u;
    bench_cfg.soft_word_cap = 340u;

    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));

    /* Capture 100 fused decode-step invocations into a single CUDA Graph */
    const int kGraphSteps = 100;
    const int kGraphReplays = 40; /* 4000 total kernel executions */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
    for (int s = 0; s < kGraphSteps; ++s) {
      thought_gate_step_kernel<<<dim3(1u), dim3(32u), 0, bstream>>>(
          bench_cfg, ctx.d_tok_word_inc, ctx.d_tok_term_mask,
          d_cand, d_sam_g, d_logits, topk_k, 1.0f, nullptr,
          ctx.d_fsm_states, ctx.d_pid_states, d_out, d_trig);
    }
    CUDA_CHECK(cudaStreamEndCapture(bstream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    /* Warmup GPU clocks cleanly */
    for (int w = 0; w < 50; ++w) {
      CUDA_CHECK(cudaGraphLaunch(graph_exec, bstream));
    }
    CUDA_CHECK(cudaStreamSynchronize(bstream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, bstream));
    for (int r = 0; r < kGraphReplays; ++r) {
      CUDA_CHECK(cudaGraphLaunch(graph_exec, bstream));
    }
    CUDA_CHECK(cudaEventRecord(ev1, bstream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float graph_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&graph_ms, ev0, ev1));
    double graph_us = (double(graph_ms) * 1000.0) / double(kGraphSteps * kGraphReplays);

    /* Also measure bare ungraphed launch time for transparency */
    const int kBareIters = 2000;
    CUDA_CHECK(cudaEventRecord(ev0, bstream));
    for (int it = 0; it < kBareIters; ++it) {
      thought_gate_step_kernel<<<dim3(1u), dim3(32u), 0, bstream>>>(
          bench_cfg, ctx.d_tok_word_inc, ctx.d_tok_term_mask,
          d_cand, d_sam_g, d_logits, topk_k, 1.0f, nullptr,
          ctx.d_fsm_states, ctx.d_pid_states, d_out, d_trig);
    }
    CUDA_CHECK(cudaEventRecord(ev1, bstream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float bare_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&bare_ms, ev0, ev1));
    double bare_us = (double(bare_ms) * 1000.0) / double(kBareIters);

    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "cuda_graph=%.3f us/step (4000 steps), bare_launch=%.3f us/step (budget < 5.0 us)",
                  graph_us, bare_us);
    tr.check("kernel_latency_under_5us", graph_us < 5.0, buf);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(bstream);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_logits);
    cudaFree(d_cand);
    cudaFree(d_sam_g);
    cudaFree(d_out);
    cudaFree(d_trig);
  }

  /* 7. WAVE 8 HARDENING REGRESSIONS (Bounds/Null, Slot Reset/Map, Lookback Leak, -Inf Entropy, 4B UTF-8) */
  {
    ThoughtGateConfig cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);

    /* 7A: launch_step bounds check (active_slots > max_slots) + uninit/null checks */
    int32_t* d_c = nullptr;
    int32_t* d_o = nullptr;
    uint32_t* d_t = nullptr;
    CUDA_CHECK(cudaMalloc(&d_c, 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_o, 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_t, 4 * sizeof(uint32_t)));

    ThoughtGateDeviceContext uninit_ctx;
    cudaError_t e_oob   = ctx.launch_step(cfg, ctx.max_slots + 1, d_c, nullptr, nullptr, 0, 1.0f, nullptr, d_o, d_t);
    cudaError_t e_unini = uninit_ctx.launch_step(cfg, 1, d_c, nullptr, nullptr, 0, 1.0f, nullptr, d_o, d_t);
    cudaError_t e_nullc = ctx.launch_step(cfg, 1, nullptr, nullptr, nullptr, 0, 1.0f, nullptr, d_o, d_t);
    cudaError_t e_nullo = ctx.launch_step(cfg, 1, d_c, nullptr, nullptr, 0, 1.0f, nullptr, nullptr, d_t);
    ThoughtGateConfig safe8085 = make_default_config(GLIMMER_HYPERDRIVE_SAFE, 1);
    cudaError_t e_8085  = ctx.launch_step(safe8085, ctx.max_slots + 10, nullptr, nullptr, nullptr, 0, 1.0f, nullptr, nullptr, nullptr);
    tr.check("launch_step_bounds_and_null_guards",
             e_oob == cudaErrorInvalidValue && e_unini == cudaErrorInvalidValue &&
                 e_nullc == cudaErrorInvalidValue && e_nullo == cudaErrorInvalidValue &&
                 e_8085 == cudaSuccess,
             "active_slots>max_slots & nulls rejected; :8085 no-op preserved");

    /* 7B: Per-slot reset, kFsmInThought seeding & compacted d_slot_ids mapping */
    CUDA_CHECK(ctx.reset_all_slots(/*in_thought_block=*/false));
    CUDA_CHECK(ctx.reset_slot(5, /*in_thought_block=*/true));
    int32_t h_slot_ids[2] = {5, 2};
    int32_t h_c2[2] = {290, 290}; /* ' the' -> 1 word in prose, 0 words in thought */
    int32_t* d_sids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sids, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_sids, h_slot_ids, sizeof(h_slot_ids), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c2, sizeof(h_c2), cudaMemcpyHostToDevice));

    ThoughtGateConfig wc_cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);
    wc_cfg.enable_pid = 0u;
    wc_cfg.max_words  = 10u;
    for (int st = 0; st < 3; ++st) {
      CUDA_CHECK(ctx.launch_step(wc_cfg, 2, d_c, nullptr, nullptr, 0, 1.0f, nullptr, d_o, d_t, nullptr, d_sids));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ThoughtGateFsm4B h_fsm0{}, h_fsm2{}, h_fsm5{};
    CUDA_CHECK(cudaMemcpy(&h_fsm0, ctx.d_fsm_states + 0, sizeof(ThoughtGateFsm4B), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_fsm2, ctx.d_fsm_states + 2, sizeof(ThoughtGateFsm4B), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_fsm5, ctx.d_fsm_states + 5, sizeof(ThoughtGateFsm4B), cudaMemcpyDeviceToHost));
    /* Reset slot 2 and verify word_count returns to 0 */
    CUDA_CHECK(ctx.reset_slot(2, false));
    CUDA_CHECK(cudaDeviceSynchronize());
    ThoughtGateFsm4B h_fsm2_rst{};
    CUDA_CHECK(cudaMemcpy(&h_fsm2_rst, ctx.d_fsm_states + 2, sizeof(ThoughtGateFsm4B), cudaMemcpyDeviceToHost));
    tr.check("slot_reset_thought_seed_and_compacted_slot_ids",
             h_fsm0.word_count == 0u && h_fsm2.word_count == 3u &&
                 h_fsm5.word_count == 0u && ((h_fsm5.flags & kFsmInThought) != 0u) &&
                 h_fsm2_rst.word_count == 0u,
             "slot0=0(untouched) slot2=3->0(reset) slot5=0(in_thought)");
    cudaFree(d_sids);

    /* 7C: Forced thought exit (SAM hard AND PID entropy) resets lookback flags -> exact max_words! */
    ThoughtGateConfig cap1_cfg = make_default_config(GLIMMER_HYPERDRIVE_TURBO, 1);
    cap1_cfg.max_words     = 1u;
    cap1_cfg.soft_word_cap = 1u;
    cap1_cfg.min_words_floor = 1u;
    cap1_cfg.enable_pid    = 1u;

    /* Token 32542 = "Pi" (starts with word byte, NO leading space, ends with word byte!)
     * Step 0 (in thought): emits "Pi" -> sets kFsmPrevEndedWord while in thought!
     * Step 1 (in thought, L_sam=64): forced <|eom|> -> MUST clear kFsmPrevEndedWord!
     * Step 2 (in answer): emits "Pi" (no leading space) -> MUST count as word 1!
     * Step 3 (in answer): emits " the" (290) -> MUST hit TG_TRIGGER_WORD_CAP_HARD (not admit max_words+1)! */
    std::vector<int32_t> seq_sam = {32542, 32542, 32542, 290};
    std::vector<int32_t> sam_l   = {0, 64, 0, 0};
    std::vector<float>   ent_l   = {0.2f, 0.2f, 0.2f, 0.2f};
    ReplayOutcome o_fexit_sam = run_gpu_replay(ctx, cap1_cfg, seq_sam, sam_l, ent_l, /*start_in_thought=*/true);

    /* Same check for forced PID entropy exit inside thought */
    std::vector<int32_t> seq_pid(30, 32542);
    seq_pid[28] = 32542;
    seq_pid[29] = 290;
    std::vector<float> ent_high(30, 5.0f);
    ReplayOutcome o_fexit_pid = run_gpu_replay(ctx, cap1_cfg, seq_pid, std::vector<int32_t>(30, 0), ent_high, true);
    /* Wait: after PID exits thought at step k, step k+1 is "Pi" (word 1), step k+2 is "Pi" -> wait:
     * two consecutive "Pi" without space merge into one word ("PiPi"), so use 290 (" the") after "Pi"! */
    int eom_idx = -1;
    for (int i = 0; i < int(o_fexit_pid.out_tokens.size()); ++i) {
      if (o_fexit_pid.out_tokens[i] == GLIMMER_TOK_EOM) { eom_idx = i; break; }
    }
    bool pid_exit_ok = false;
    if (eom_idx >= 0 && eom_idx + 2 < 30) {
      std::vector<int32_t> seq_pid2(eom_idx + 3, 32542);
      seq_pid2[eom_idx + 1] = 32542; /* First answer word without leading space ("Pi") */
      seq_pid2[eom_idx + 2] = 290;   /* Second answer word (" the") -> MUST hard-cap at max_words=1! */
      std::vector<float> ent_p2(eom_idx + 3, 5.0f);
      ent_p2[eom_idx + 1] = 0.2f;
      ent_p2[eom_idx + 2] = 0.2f;
      ReplayOutcome o2 = run_gpu_replay(ctx, cap1_cfg, seq_pid2, std::vector<int32_t>(eom_idx + 3, 0), ent_p2, true);
      pid_exit_ok = (o2.out_tokens.size() == size_t(eom_idx + 3)) &&
                    (o2.out_tokens[eom_idx] == GLIMMER_TOK_EOM) &&
                    (o2.out_tokens.back() == GLIMMER_TOK_EOS_EOT) &&
                    (o2.final_trigger == TG_TRIGGER_WORD_CAP_HARD) &&
                    (o2.final_words == 1u);
    }
    bool sam_exit_ok = (o_fexit_sam.out_tokens.size() == 4u) &&
                       (o_fexit_sam.out_tokens[1] == GLIMMER_TOK_EOM) &&
                       (o_fexit_sam.out_tokens[2] == 32542) &&
                       (o_fexit_sam.out_tokens[3] == GLIMMER_TOK_EOS_EOT) &&
                       (o_fexit_sam.final_trigger == TG_TRIGGER_WORD_CAP_HARD) &&
                       (o_fexit_sam.final_words == 1u);
    tr.check("forced_thought_exit_clears_lookback_flags",
             sam_exit_ok && pid_exit_ok,
             "SAM & PID exits reset kFsmPrevEndedWord -> exact max_words=1 (never max_words+1)");

    /* 7D: -INFINITY masked top-k logits do NOT zero entropy! */
    const int tk = 64;
    float* d_inf_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_inf_logits, tk * sizeof(float)));
    std::vector<float> h_masked(tk, -INFINITY);
    for (int i = 0; i < 32; ++i) h_masked[i] = 1.0f; /* 32 equal logits -> H = ln(32) = 3.4657 > 2.60! */
    CUDA_CHECK(cudaMemcpy(d_inf_logits, h_masked.data(), tk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(ctx.reset_slot(0, /*in_thought_block=*/true));
    int32_t h_c0 = 290;
    CUDA_CHECK(cudaMemcpy(d_c, &h_c0, sizeof(int32_t), cudaMemcpyHostToDevice));
    int inf_trig_step = -1;
    uint32_t inf_trig_code = 0u;
    for (int st = 0; st < 40; ++st) {
      CUDA_CHECK(ctx.launch_step(cfg, 1, d_c, nullptr, d_inf_logits, tk, 1.0f, nullptr, d_o, d_t));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&inf_trig_code, d_t, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      if (inf_trig_code != TG_TRIGGER_NONE) { inf_trig_step = st; break; }
    }
    tr.check("topk_entropy_neg_inf_mask_safe",
             inf_trig_step >= int(cfg.min_stall_steps - 1) && inf_trig_step < 30 &&
                 inf_trig_code == TG_TRIGGER_PID_ENTROPY_LOOP,
             "32 finite + 32 -Inf -> H=3.47 nats fired at step=" + std::to_string(inf_trig_step));
    cudaFree(d_inf_logits);

    /* 7E: decode_bytelevel_token preserves 4-byte UTF-8 codepoints >= 0x10000 */
    int16_t u2b[512];
    detail::build_bytelevel_u2b(u2b);
    const std::string u4_in("\xF0\x9F\x9A\x80", 4);  /* U+1F680 */
    const std::string u4_out = detail::decode_bytelevel_token(u4_in, u2b);
    tr.check("decode_bytelevel_4byte_utf8_preserved",
             u4_out == u4_in,
             "U+1F680 4-byte UTF-8 round-trip exact");

    cudaFree(d_c);
    cudaFree(d_o);
    cudaFree(d_t);
  }

  ctx.destroy();
  std::printf("=== ThoughtGate-SAM-PID Result: %d/%d PASS ===\n", tr.passed, tr.passed + tr.failed);
  return (tr.failed == 0) ? 0 : 1;
}
