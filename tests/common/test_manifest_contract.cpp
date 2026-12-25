// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_manifest_contract.cpp — Host Unit Tests for strata_manifest_contract.h
//                              and strata_arch_macros.h
//
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengines/common
//     tests/common/test_manifest_contract.cpp -o /tmp/test_manifest_contract
//   /tmp/test_manifest_contract
// =============================================================================

#include <cassert>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "strata_arch_macros.h"
#include "strata_manifest_contract.h"

#ifndef TEST_EXPECT_BLACKWELL_FP4
#  define TEST_EXPECT_BLACKWELL_FP4 0
#endif
#ifndef TEST_EXPECT_HIP_AMD
#  define TEST_EXPECT_HIP_AMD 0
#endif
#ifndef TEST_EXPECT_SM86
#  define TEST_EXPECT_SM86 0
#endif
#ifndef TEST_EXPECT_SM89
#  define TEST_EXPECT_SM89 0
#endif
#ifndef TEST_EXPECT_SM120
#  define TEST_EXPECT_SM120 0
#endif

// Verify macro predicates work inside `#if` as well as constant expressions.
#if STRATA_HAS_BLACKWELL_FP4_ENABLED != TEST_EXPECT_BLACKWELL_FP4
#  error "Unexpected STRATA_HAS_BLACKWELL_FP4_ENABLED value"
#endif
#if STRATA_IS_HIP_AMD_ENABLED != TEST_EXPECT_HIP_AMD
#  error "Unexpected STRATA_IS_HIP_AMD_ENABLED value"
#endif
#if STRATA_IS_SM86_OR_NEWER != TEST_EXPECT_SM86
#  error "Unexpected STRATA_IS_SM86_OR_NEWER value"
#endif
#if STRATA_IS_SM89_OR_NEWER != TEST_EXPECT_SM89
#  error "Unexpected STRATA_IS_SM89_OR_NEWER value"
#endif
#if STRATA_IS_SM120_PLUS != TEST_EXPECT_SM120
#  error "Unexpected STRATA_IS_SM120_PLUS value"
#endif

static void test_arch_macros() {
  static_assert(STRATA_HAS_BLACKWELL_FP4_ENABLED == TEST_EXPECT_BLACKWELL_FP4);
  static_assert(STRATA_IS_HIP_AMD_ENABLED == TEST_EXPECT_HIP_AMD);
  static_assert(STRATA_IS_SM86_OR_NEWER == TEST_EXPECT_SM86);
  static_assert(STRATA_IS_SM89_OR_NEWER == TEST_EXPECT_SM89);
  static_assert(STRATA_IS_SM120_PLUS == TEST_EXPECT_SM120);
  static_assert(STRATA_HAS_BLACKWELL_FP4_ENABLED == 0 || STRATA_HAS_BLACKWELL_FP4_ENABLED == 1);
  static_assert(STRATA_IS_HIP_AMD_ENABLED == 0 || STRATA_IS_HIP_AMD_ENABLED == 1);
  static_assert(STRATA_IS_SM86_OR_NEWER == 0 || STRATA_IS_SM86_OR_NEWER == 1);
  static_assert(STRATA_IS_SM89_OR_NEWER == 0 || STRATA_IS_SM89_OR_NEWER == 1);
  static_assert(STRATA_IS_SM120_PLUS == 0 || STRATA_IS_SM120_PLUS == 1);
}

static void test_qtype_ids_and_names() {
  namespace m = strata::manifest;
  static_assert(STRATA_QTYPE_F32 == 0);
  static_assert(STRATA_QTYPE_F16 == 1);
  static_assert(STRATA_QTYPE_Q8_0 == 8);
  static_assert(STRATA_QTYPE_BF16 == 30);
  static_assert(STRATA_QTYPE_NVFP4 == 40);
  static_assert(STRATA_QTYPE_Q8_P == 45);
  static_assert(m::kQtypeF32 == 0);
  static_assert(m::kQtypeF16 == 1);
  static_assert(m::kQtypeQ8_0 == 8);
  static_assert(m::kQtypeBF16 == 30);
  static_assert(m::kQtypeNVFP4 == 40);
  static_assert(m::kQtypeQ8_P == 45);

  assert(std::strcmp(m::qtype_name(m::kQtypeF32), "F32") == 0);
  assert(std::strcmp(m::qtype_name(m::kQtypeF16), "F16") == 0);
  assert(std::strcmp(m::qtype_name(m::kQtypeQ8_0), "Q8_0") == 0);
  assert(std::strcmp(m::qtype_name(m::kQtypeBF16), "BF16") == 0);
  assert(std::strcmp(m::qtype_name(m::kQtypeNVFP4), "NVFP4") == 0);
  assert(std::strcmp(m::qtype_name(m::kQtypeQ8_P), "Q8_P") == 0);
  assert(std::strcmp(m::qtype_name(999), "UNKNOWN") == 0);
}

static void test_classify_all_roles() {
  namespace m = strata::manifest;
  struct Case {
    const char*   name;
    m::TensorRole expected;
  };
  const Case cases[] = {
      // ROU_EXPERT
      {"ffn_gate_exps", STRATA_ROLE_ROU_EXPERT},
      {"ffn_up_exps", STRATA_ROLE_ROU_EXPERT},
      {"ffn_down_exps", STRATA_ROLE_ROU_EXPERT},
      {"layers.12.ffn_gate_exps.weight", STRATA_ROLE_ROU_EXPERT},
      // SHEXP_PROJ
      {"ffn_gate_shexp", STRATA_ROLE_SHEXP_PROJ},
      {"ffn_up_shexp", STRATA_ROLE_SHEXP_PROJ},
      {"ffn_down_shexp", STRATA_ROLE_SHEXP_PROJ},
      {"blk.0.ffn_down_shexp.weight", STRATA_ROLE_SHEXP_PROJ},
      // DENSE_PROJ
      {"ssm_qkv", STRATA_ROLE_DENSE_PROJ},
      {"ssm_gate", STRATA_ROLE_DENSE_PROJ},
      {"ssm_beta", STRATA_ROLE_DENSE_PROJ},
      {"ssm_alpha", STRATA_ROLE_DENSE_PROJ},
      {"ssm_out", STRATA_ROLE_DENSE_PROJ},
      {"attn_q", STRATA_ROLE_DENSE_PROJ},
      {"attn_k", STRATA_ROLE_DENSE_PROJ},
      {"attn_v", STRATA_ROLE_DENSE_PROJ},
      {"attn_o", STRATA_ROLE_DENSE_PROJ},
      {"blk.3.attn_output.weight", STRATA_ROLE_DENSE_PROJ},
      {"ple_key", STRATA_ROLE_DENSE_PROJ},
      {"ple_value", STRATA_ROLE_DENSE_PROJ},
      {"mtp.mtp_eh_proj", STRATA_ROLE_DENSE_PROJ},
      // LM_HEAD
      {"lm_head", STRATA_ROLE_LM_HEAD},
      {"globals.lm_head", STRATA_ROLE_LM_HEAD},
      // TOK_EMBD
      {"tok_embd", STRATA_ROLE_TOK_EMBD},
      {"token_embd.weight", STRATA_ROLE_TOK_EMBD},
      // HC_MAT
      {"hc_head_down", STRATA_ROLE_HC_MAT},
      {"hc_head_up", STRATA_ROLE_HC_MAT},
      {"hc_attn_down", STRATA_ROLE_HC_MAT},
      {"hc_attn_up", STRATA_ROLE_HC_MAT},
      {"hc_attn_inject", STRATA_ROLE_HC_MAT},
      {"hc_ffn_down", STRATA_ROLE_HC_MAT},
      {"hc_ffn_up", STRATA_ROLE_HC_MAT},
      {"hc_ffn_inject", STRATA_ROLE_HC_MAT},
      {"mtp_hc_head_down", STRATA_ROLE_HC_MAT},
      {"mtp_hc_head_up", STRATA_ROLE_HC_MAT},
      // ROUTER_GATE
      {"ffn_gate_inp", STRATA_ROLE_ROUTER_GATE},
      {"layers.0.ffn_gate_inp", STRATA_ROLE_ROUTER_GATE},
      // NORM_VEC (including hc_*_norm collision checks)
      {"hc_head_norm", STRATA_ROLE_NORM_VEC},
      {"hc_attn_norm", STRATA_ROLE_NORM_VEC},
      {"hc_ffn_norm", STRATA_ROLE_NORM_VEC},
      {"mtp_hc_head_norm", STRATA_ROLE_NORM_VEC},
      {"ple_norm_key", STRATA_ROLE_NORM_VEC},
      {"ple_norm_query", STRATA_ROLE_NORM_VEC},
      {"ple_norm_conv", STRATA_ROLE_NORM_VEC},
      {"ssm_norm", STRATA_ROLE_NORM_VEC},
      {"attn_q_norm", STRATA_ROLE_NORM_VEC},
      {"attn_k_norm", STRATA_ROLE_NORM_VEC},
      {"mtp_enorm", STRATA_ROLE_NORM_VEC},
      {"mtp_hnorm", STRATA_ROLE_NORM_VEC},
      // SSM_PARAM (including ffn_gate_inp_shexp collision check)
      {"ssm_dt", STRATA_ROLE_SSM_PARAM},
      {"ssm_dt.bias", STRATA_ROLE_SSM_PARAM},
      {"ssm_a", STRATA_ROLE_SSM_PARAM},
      {"ssm_conv1d", STRATA_ROLE_SSM_PARAM},
      {"ple_conv1d", STRATA_ROLE_SSM_PARAM},
      {"ffn_gate_inp_shexp", STRATA_ROLE_SSM_PARAM},
      // PLE_META
      {"ple_table", STRATA_ROLE_PLE_META},
      {"ple_meta", STRATA_ROLE_PLE_META},
      // UNKNOWN
      {"", STRATA_ROLE_UNKNOWN},
      {nullptr, STRATA_ROLE_UNKNOWN},
      {"mystery_tensor", STRATA_ROLE_UNKNOWN},
  };

  for (const Case& c : cases) {
    const m::TensorRole got = m::classify_tensor_role(c.name);
    assert(got == c.expected);
    assert(::strata_classify_tensor_role(c.name) == c.expected);
    assert(std::strlen(m::role_name(got)) > 0);
  }
}

static void test_fp32_bloat_catch() {
  namespace m = strata::manifest;
  const m::TensorRole roles[] = {
      STRATA_ROLE_DENSE_PROJ,
      STRATA_ROLE_SHEXP_PROJ,
      STRATA_ROLE_LM_HEAD,
  };
  const char* names[] = {"attn_q", "ffn_gate_shexp", "lm_head"};

  for (int i = 0; i < 3; ++i) {
    for (bool strict : {false, true}) {
      const m::ContractIssue iss =
          m::validate_tensor_contract(roles[i], names[i], m::kQtypeF32, false, strict);
      assert(iss.severity == STRATA_CONTRACT_ERROR);
      assert(std::strcmp(iss.code, "fp32_bloat") == 0);
      assert(iss.role == roles[i]);
      assert(iss.qtype == m::kQtypeF32);
      assert(std::strcmp(iss.name, names[i]) == 0);
      assert(std::strlen(iss.message) > 0);
    }
  }
}

static void test_non_uniform_s2_and_strict_bf16() {
  namespace m = strata::manifest;
  const m::TensorRole roles[] = {
      STRATA_ROLE_DENSE_PROJ,
      STRATA_ROLE_SHEXP_PROJ,
      STRATA_ROLE_LM_HEAD,
  };
  const char* names[] = {"ssm_out", "ffn_down_shexp", "lm_head"};

  for (int i = 0; i < 3; ++i) {
    const m::ContractIssue warn_p6 =
        m::validate_tensor_contract(roles[i], names[i], m::kQtypeNVFP4, false, false);
    assert(warn_p6.severity == STRATA_CONTRACT_WARN);
    assert(std::strcmp(warn_p6.code, "non_uniform_s2_skips_p6") == 0);
    assert(!warn_p6.has_uniform_s2);

    const m::ContractIssue err_p6 =
        m::validate_tensor_contract(roles[i], names[i], m::kQtypeNVFP4, false, true);
    assert(err_p6.severity == STRATA_CONTRACT_ERROR);
    assert(std::strcmp(err_p6.code, "non_uniform_s2_skips_p6") == 0);

    const m::ContractIssue ok_bf16 =
        m::validate_tensor_contract(roles[i], names[i], m::kQtypeBF16, false, false);
    assert(ok_bf16.severity == STRATA_CONTRACT_OK);
    assert(std::strcmp(ok_bf16.code, "ok") == 0);

    const m::ContractIssue warn_bf16 =
        m::validate_tensor_contract(roles[i], names[i], m::kQtypeBF16, false, true);
    assert(warn_bf16.severity == STRATA_CONTRACT_WARN);
    assert(std::strcmp(warn_bf16.code, "unquantized_dense_slow") == 0);
  }
}

static void test_norm_ssm_and_expert_rules() {
  namespace m = strata::manifest;

  // NORM_VEC and SSM_PARAM must be F32.
  for (int32_t bad_qt : {m::kQtypeF16, m::kQtypeBF16, m::kQtypeQ8_0, m::kQtypeNVFP4}) {
    const m::ContractIssue norm_iss =
        m::validate_tensor_contract(STRATA_ROLE_NORM_VEC, "attn_q_norm", bad_qt, false, false);
    assert(norm_iss.severity == STRATA_CONTRACT_ERROR);
    assert(std::strcmp(norm_iss.code, "expected_f32") == 0);

    const m::ContractIssue ssm_iss =
        m::validate_tensor_contract(STRATA_ROLE_SSM_PARAM, "ssm_dt", bad_qt, false, false);
    assert(ssm_iss.severity == STRATA_CONTRACT_ERROR);
    assert(std::strcmp(ssm_iss.code, "expected_f32") == 0);
  }
  assert(m::validate_tensor_contract(STRATA_ROLE_NORM_VEC, "hc_attn_norm", m::kQtypeF32, false, true).severity ==
         STRATA_CONTRACT_OK);
  assert(m::validate_tensor_contract(STRATA_ROLE_SSM_PARAM, "ple_conv1d", m::kQtypeF32, false, true).severity ==
         STRATA_CONTRACT_OK);
  assert(m::validate_tensor_contract(STRATA_ROLE_SSM_PARAM, "ffn_gate_inp_shexp", m::kQtypeF32, false, true).severity ==
         STRATA_CONTRACT_OK);

  // ROU_EXPERT must be NVFP4.
  for (int32_t bad_qt : {m::kQtypeF32, m::kQtypeF16, m::kQtypeBF16, m::kQtypeQ8_0, static_cast<int32_t>(STRATA_QTYPE_Q2_0)}) {
    const m::ContractIssue exp_iss =
        m::validate_tensor_contract(STRATA_ROLE_ROU_EXPERT, "ffn_gate_exps", bad_qt, true, true);
    assert(exp_iss.severity == STRATA_CONTRACT_ERROR);
    assert(std::strcmp(exp_iss.code, "expected_nvfp4_expert") == 0);
  }
  assert(m::validate_tensor_contract(STRATA_ROLE_ROU_EXPERT, "ffn_down_exps", m::kQtypeNVFP4, false, true).severity ==
         STRATA_CONTRACT_OK);

  // Null name safety via C API.
  const StrataContractIssue null_iss =
      ::strata_validate_tensor_contract(STRATA_ROLE_LM_HEAD, nullptr, STRATA_QTYPE_F32, false, false);
  assert(null_iss.severity == STRATA_CONTRACT_ERROR);
  assert(null_iss.name != nullptr && null_iss.name[0] == '\0');
  assert(std::strcmp(::strata_contract_severity_name(null_iss.severity), "ERROR") == 0);
}

static void test_valid_nvidia_d4u_uniform_s2_manifest() {
  namespace m = strata::manifest;
  struct Entry {
    const char* name;
    int32_t     qtype;
    bool        uniform_s2;
  };
  const Entry manifest[] = {
      {"tok_embd", m::kQtypeBF16, false},
      {"lm_head", m::kQtypeNVFP4, true},
      {"hc_head_norm", m::kQtypeF32, false},
      {"hc_head_down", m::kQtypeBF16, false},
      {"hc_head_up", m::kQtypeBF16, false},
      {"hc_attn_norm", m::kQtypeF32, false},
      {"hc_attn_down", m::kQtypeBF16, false},
      {"hc_attn_up", m::kQtypeBF16, false},
      {"hc_attn_inject", m::kQtypeBF16, false},
      {"hc_ffn_norm", m::kQtypeF32, false},
      {"hc_ffn_down", m::kQtypeBF16, false},
      {"hc_ffn_up", m::kQtypeBF16, false},
      {"hc_ffn_inject", m::kQtypeBF16, false},
      {"ple_key", m::kQtypeNVFP4, true},
      {"ple_value", m::kQtypeNVFP4, true},
      {"ple_norm_key", m::kQtypeF32, false},
      {"ple_norm_query", m::kQtypeF32, false},
      {"ple_norm_conv", m::kQtypeF32, false},
      {"ple_conv1d", m::kQtypeF32, false},
      {"ple_table", m::kQtypeNVFP4, false},
      {"ssm_qkv", m::kQtypeNVFP4, true},
      {"ssm_gate", m::kQtypeNVFP4, true},
      {"ssm_beta", m::kQtypeNVFP4, true},
      {"ssm_alpha", m::kQtypeNVFP4, true},
      {"ssm_conv1d", m::kQtypeF32, false},
      {"ssm_dt", m::kQtypeF32, false},
      {"ssm_a", m::kQtypeF32, false},
      {"ssm_norm", m::kQtypeF32, false},
      {"ssm_out", m::kQtypeNVFP4, true},
      {"attn_q", m::kQtypeNVFP4, true},
      {"attn_k", m::kQtypeNVFP4, true},
      {"attn_v", m::kQtypeNVFP4, true},
      {"attn_o", m::kQtypeNVFP4, true},
      {"attn_q_norm", m::kQtypeF32, false},
      {"attn_k_norm", m::kQtypeF32, false},
      {"ffn_gate_inp", m::kQtypeBF16, false},
      {"ffn_gate_exps", m::kQtypeNVFP4, false},
      {"ffn_up_exps", m::kQtypeNVFP4, false},
      {"ffn_down_exps", m::kQtypeNVFP4, false},
      {"ffn_gate_inp_shexp", m::kQtypeF32, false},
      {"ffn_gate_shexp", m::kQtypeNVFP4, true},
      {"ffn_up_shexp", m::kQtypeNVFP4, true},
      {"ffn_down_shexp", m::kQtypeNVFP4, true},
      {"mtp_eh_proj", m::kQtypeNVFP4, true},
  };

  for (const Entry& e : manifest) {
    const m::TensorRole role = m::classify_tensor_role(e.name);
    assert(role != STRATA_ROLE_UNKNOWN);
    const m::ContractIssue iss =
        m::validate_tensor_contract(role, e.name, e.qtype, e.uniform_s2, true);
    assert(iss.severity == STRATA_CONTRACT_OK);
    assert(std::strcmp(iss.code, "ok") == 0);
  }
}

int main() {
  test_arch_macros();
  test_qtype_ids_and_names();
  test_classify_all_roles();
  test_fp32_bloat_catch();
  test_non_uniform_s2_and_strict_bf16();
  test_norm_ssm_and_expert_rules();
  test_valid_nvidia_d4u_uniform_s2_manifest();
  std::printf(
      "[test_manifest_contract] PASS (fp4=%d hip=%d sm86=%d sm89=%d sm120=%d)\n",
      STRATA_HAS_BLACKWELL_FP4_ENABLED,
      STRATA_IS_HIP_AMD_ENABLED,
      STRATA_IS_SM86_OR_NEWER,
      STRATA_IS_SM89_OR_NEWER,
      STRATA_IS_SM120_PLUS);
  return 0;
}
