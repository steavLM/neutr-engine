// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_manifest_contract.h — Explicit `.neutr_nvfp4_cache/manifest.json` Contract
// =============================================================================
// Header-only C/C++17 contract preventing two regressions observed on
// `nvidia/Qwen4-35B-A3B-NVFP4`:
//   1. Silent BF16 -> FP32 bloat on dense/shexp/lm_head matrices (causing
//      `#luet` corruption and 32 GiB VRAM OOM).
//   2. Per-row `s2` (`per_row_s2=True`) on NVFP4 dense/shexp/lm_head matrices
//      (`uniform_s2=0/251`), silently skipping Planar-P6 and cublasLt FP4 prefill.
//
// Canonical GGML qtype IDs verified against:
//   - engines/common/ggml_quant_kernels.cuh
//   - tools/pack_qwen38_nvfp4.py
// =============================================================================
#ifndef STRATA_COMMON_STRATA_MANIFEST_CONTRACT_H
#define STRATA_COMMON_STRATA_MANIFEST_CONTRACT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Canonical GGML qtype IDs used in `.neutr_nvfp4_cache/manifest.json` and runtime.
typedef enum StrataContractQtype {
  STRATA_QTYPE_F32     = 0,
  STRATA_QTYPE_F16     = 1,
  STRATA_QTYPE_Q8_0    = 8,
  STRATA_QTYPE_F8_E4M3 = 24,
  STRATA_QTYPE_BF16    = 30,
  STRATA_QTYPE_NVFP4   = 40,
  STRATA_QTYPE_Q2_0    = 42,
  STRATA_QTYPE_Q8_P    = 45,
} StrataContractQtype;

// Semantic role of a tensor inside `.neutr_nvfp4_cache/manifest.json`.
typedef enum StrataTensorRole {
  STRATA_ROLE_ROU_EXPERT  = 0,  // ffn_{gate,up,down}_exps
  STRATA_ROLE_DENSE_PROJ  = 1,  // ssm_{qkv,gate,beta,alpha,out}, attn_{q,k,v,o}, ple_{key,value}, mtp_eh_proj
  STRATA_ROLE_SHEXP_PROJ  = 2,  // ffn_{gate,up,down}_shexp
  STRATA_ROLE_LM_HEAD     = 3,  // lm_head
  STRATA_ROLE_TOK_EMBD    = 4,  // tok_embd
  STRATA_ROLE_HC_MAT      = 5,  // hc_{head,attn,ffn}_{down,up,inject}, mtp_hc_head_{down,up}
  STRATA_ROLE_ROUTER_GATE = 6,  // ffn_gate_inp
  STRATA_ROLE_NORM_VEC    = 7,  // *_norm, *_norm_*, mtp_{enorm,hnorm}
  STRATA_ROLE_SSM_PARAM   = 8,  // ssm_{dt,a,conv1d}, ple_conv1d, ffn_gate_inp_shexp (must remain F32)
  STRATA_ROLE_PLE_META    = 9,  // ple_table, ple_meta, ple_{multipliers,head_offsets,head_vocab_sizes}
  STRATA_ROLE_UNKNOWN     = 10,
} StrataTensorRole;

typedef enum StrataContractSeverity {
  STRATA_CONTRACT_OK    = 0,
  STRATA_CONTRACT_WARN  = 1,
  STRATA_CONTRACT_ERROR = 2,
} StrataContractSeverity;

// C-friendly POD validation result (borrowed `name`, static `code`/`message`).
typedef struct StrataContractIssue {
  StrataContractSeverity severity;
  StrataTensorRole       role;
  int32_t                qtype;
  bool                   has_uniform_s2;
  const char*            code;
  const char*            name;
  const char*            message;
} StrataContractIssue;

static inline const char* strata_contract_qtype_name(int32_t qtype) {
  switch (qtype) {
    case STRATA_QTYPE_F32:     return "F32";
    case STRATA_QTYPE_F16:     return "F16";
    case STRATA_QTYPE_Q8_0:    return "Q8_0";
    case STRATA_QTYPE_F8_E4M3: return "F8_E4M3";
    case STRATA_QTYPE_BF16:    return "BF16";
    case STRATA_QTYPE_NVFP4:   return "NVFP4";
    case STRATA_QTYPE_Q2_0:    return "Q2_0";
    case STRATA_QTYPE_Q8_P:    return "Q8_P";
    default:                   return "UNKNOWN";
  }
}

static inline const char* strata_tensor_role_name(StrataTensorRole role) {
  switch (role) {
    case STRATA_ROLE_ROU_EXPERT:  return "ROU_EXPERT";
    case STRATA_ROLE_DENSE_PROJ:  return "DENSE_PROJ";
    case STRATA_ROLE_SHEXP_PROJ:  return "SHEXP_PROJ";
    case STRATA_ROLE_LM_HEAD:     return "LM_HEAD";
    case STRATA_ROLE_TOK_EMBD:    return "TOK_EMBD";
    case STRATA_ROLE_HC_MAT:      return "HC_MAT";
    case STRATA_ROLE_ROUTER_GATE: return "ROUTER_GATE";
    case STRATA_ROLE_NORM_VEC:    return "NORM_VEC";
    case STRATA_ROLE_SSM_PARAM:   return "SSM_PARAM";
    case STRATA_ROLE_PLE_META:    return "PLE_META";
    case STRATA_ROLE_UNKNOWN:
    default:                      return "UNKNOWN";
  }
}

static inline const char* strata_contract_severity_name(StrataContractSeverity sev) {
  switch (sev) {
    case STRATA_CONTRACT_OK:    return "OK";
    case STRATA_CONTRACT_WARN:  return "WARN";
    case STRATA_CONTRACT_ERROR: return "ERROR";
    default:                    return "UNKNOWN";
  }
}

static inline bool strata_manifest_eq_span_(const char* p, size_t n, const char* lit) {
  return (strlen(lit) == n) && (memcmp(p, lit, n) == 0);
}

// Strip optional dotted prefix (e.g. `layers.0.`, `blk.3.`, `mtp.mtp_layer.`)
// and optional `.weight` / `.bias` suffix to obtain the canonical manifest key.
static inline StrataTensorRole strata_classify_tensor_role(const char* name) {
  if (name == NULL || name[0] == '\0') {
    return STRATA_ROLE_UNKNOWN;
  }

  const char* end = name + strlen(name);
  size_t full_len = (size_t)(end - name);
  if (full_len > 7 && memcmp(end - 7, ".weight", 7) == 0) {
    end -= 7;
  } else if (full_len > 5 && memcmp(end - 5, ".bias", 5) == 0) {
    end -= 5;
  }

  const char* base = name;
  for (const char* p = name; p < end; ++p) {
    if (*p == '.') {
      base = p + 1;
    }
  }
  const size_t n = (size_t)(end - base);
  if (n == 0) {
    return STRATA_ROLE_UNKNOWN;
  }

  // Routed MoE expert stacks (must stay GGML_NVFP4).
  if (strata_manifest_eq_span_(base, n, "ffn_gate_exps") ||
      strata_manifest_eq_span_(base, n, "ffn_up_exps") ||
      strata_manifest_eq_span_(base, n, "ffn_down_exps")) {
    return STRATA_ROLE_ROU_EXPERT;
  }

  // Shared expert projections.
  if (strata_manifest_eq_span_(base, n, "ffn_gate_shexp") ||
      strata_manifest_eq_span_(base, n, "ffn_up_shexp") ||
      strata_manifest_eq_span_(base, n, "ffn_down_shexp")) {
    return STRATA_ROLE_SHEXP_PROJ;
  }

  // Output LM head.
  if (strata_manifest_eq_span_(base, n, "lm_head") ||
      strata_manifest_eq_span_(base, n, "output")) {
    return STRATA_ROLE_LM_HEAD;
  }

  // Token embedding table.
  if (strata_manifest_eq_span_(base, n, "tok_embd") ||
      strata_manifest_eq_span_(base, n, "token_embd")) {
    return STRATA_ROLE_TOK_EMBD;
  }

  // Norms (checked before HC_MAT so `hc_*_norm` never matches HC_MAT).
  if (strata_manifest_eq_span_(base, n, "hc_head_norm") ||
      strata_manifest_eq_span_(base, n, "hc_attn_norm") ||
      strata_manifest_eq_span_(base, n, "hc_ffn_norm") ||
      strata_manifest_eq_span_(base, n, "mtp_hc_head_norm") ||
      strata_manifest_eq_span_(base, n, "output_hc_norm") ||
      strata_manifest_eq_span_(base, n, "ple_norm_key") ||
      strata_manifest_eq_span_(base, n, "ple_norm_query") ||
      strata_manifest_eq_span_(base, n, "ple_norm_conv") ||
      strata_manifest_eq_span_(base, n, "ssm_norm") ||
      strata_manifest_eq_span_(base, n, "attn_q_norm") ||
      strata_manifest_eq_span_(base, n, "attn_k_norm") ||
      strata_manifest_eq_span_(base, n, "mtp_enorm") ||
      strata_manifest_eq_span_(base, n, "mtp_hnorm")) {
    return STRATA_ROLE_NORM_VEC;
  }

  // 1D SSM / conv / shared-expert scalar-gate parameters (must remain F32).
  if (strata_manifest_eq_span_(base, n, "ssm_dt") ||
      strata_manifest_eq_span_(base, n, "ssm_a") ||
      strata_manifest_eq_span_(base, n, "ssm_conv1d") ||
      strata_manifest_eq_span_(base, n, "ple_conv1d") ||
      strata_manifest_eq_span_(base, n, "ffn_gate_inp_shexp")) {
    return STRATA_ROLE_SSM_PARAM;
  }

  // Hyper-connection matrices.
  if (strata_manifest_eq_span_(base, n, "hc_head_down") ||
      strata_manifest_eq_span_(base, n, "hc_head_up") ||
      strata_manifest_eq_span_(base, n, "hc_attn_down") ||
      strata_manifest_eq_span_(base, n, "hc_attn_up") ||
      strata_manifest_eq_span_(base, n, "hc_attn_inject") ||
      strata_manifest_eq_span_(base, n, "hc_ffn_down") ||
      strata_manifest_eq_span_(base, n, "hc_ffn_up") ||
      strata_manifest_eq_span_(base, n, "hc_ffn_inject") ||
      strata_manifest_eq_span_(base, n, "mtp_hc_head_down") ||
      strata_manifest_eq_span_(base, n, "mtp_hc_head_up") ||
      strata_manifest_eq_span_(base, n, "output_hc_down") ||
      strata_manifest_eq_span_(base, n, "output_hc_up")) {
    return STRATA_ROLE_HC_MAT;
  }

  // MoE router gate matrix.
  if (strata_manifest_eq_span_(base, n, "ffn_gate_inp")) {
    return STRATA_ROLE_ROUTER_GATE;
  }

  // Dense linear projections (GDN/SSM, full attention, PLE projections, MTP eh).
  if (strata_manifest_eq_span_(base, n, "ssm_qkv") ||
      strata_manifest_eq_span_(base, n, "ssm_gate") ||
      strata_manifest_eq_span_(base, n, "ssm_beta") ||
      strata_manifest_eq_span_(base, n, "ssm_alpha") ||
      strata_manifest_eq_span_(base, n, "ssm_out") ||
      strata_manifest_eq_span_(base, n, "attn_qkv") ||
      strata_manifest_eq_span_(base, n, "attn_gate") ||
      strata_manifest_eq_span_(base, n, "attn_q") ||
      strata_manifest_eq_span_(base, n, "attn_k") ||
      strata_manifest_eq_span_(base, n, "attn_v") ||
      strata_manifest_eq_span_(base, n, "attn_o") ||
      strata_manifest_eq_span_(base, n, "attn_output") ||
      strata_manifest_eq_span_(base, n, "ple_key") ||
      strata_manifest_eq_span_(base, n, "ple_value") ||
      strata_manifest_eq_span_(base, n, "mtp_eh_proj")) {
    return STRATA_ROLE_DENSE_PROJ;
  }

  // External PLE embedding table & metadata fields.
  if (strata_manifest_eq_span_(base, n, "ple_table") ||
      strata_manifest_eq_span_(base, n, "ple_meta") ||
      strata_manifest_eq_span_(base, n, "ple_multipliers") ||
      strata_manifest_eq_span_(base, n, "ple_head_offsets") ||
      strata_manifest_eq_span_(base, n, "ple_head_vocab_sizes")) {
    return STRATA_ROLE_PLE_META;
  }

  return STRATA_ROLE_UNKNOWN;
}

static inline StrataContractIssue strata_make_contract_issue_(
    StrataContractSeverity severity,
    StrataTensorRole       role,
    int32_t                qtype,
    bool                   has_uniform_s2,
    const char*            code,
    const char*            name,
    const char*            message) {
  StrataContractIssue issue;
  issue.severity       = severity;
  issue.role           = role;
  issue.qtype          = qtype;
  issue.has_uniform_s2 = has_uniform_s2;
  issue.code           = code;
  issue.name           = (name != NULL) ? name : "";
  issue.message        = message;
  return issue;
}

static inline StrataContractIssue strata_validate_tensor_contract(
    StrataTensorRole role,
    const char*      name,
    int32_t          qtype,
    bool             has_uniform_s2,
    bool             strict_nvfp4_dense) {
  switch (role) {
    case STRATA_ROLE_DENSE_PROJ:
    case STRATA_ROLE_SHEXP_PROJ:
    case STRATA_ROLE_LM_HEAD:
      if (qtype == STRATA_QTYPE_F32) {
        return strata_make_contract_issue_(
            STRATA_CONTRACT_ERROR,
            role,
            qtype,
            has_uniform_s2,
            "fp32_bloat",
            name,
            "Dense/shared-expert/lm_head tensor is F32; preserve BF16/F16 or quantize to NVFP4 with uniform_s2.");
      }
      if (qtype == STRATA_QTYPE_NVFP4 && !has_uniform_s2) {
        return strata_make_contract_issue_(
            strict_nvfp4_dense ? STRATA_CONTRACT_ERROR : STRATA_CONTRACT_WARN,
            role,
            qtype,
            has_uniform_s2,
            "non_uniform_s2_skips_p6",
            name,
            "NVFP4 dense/shared-expert/lm_head tensor lacks uniform_s2; Planar-P6 and cublasLt FP4 prefill will be skipped.");
      }
      if (qtype == STRATA_QTYPE_BF16 && strict_nvfp4_dense) {
        return strata_make_contract_issue_(
            STRATA_CONTRACT_WARN,
            role,
            qtype,
            has_uniform_s2,
            "unquantized_dense_slow",
            name,
            "Dense/shared-expert/lm_head tensor is BF16 under strict_nvfp4_dense mode; expected NVFP4 with uniform_s2.");
      }
      return strata_make_contract_issue_(
          STRATA_CONTRACT_OK, role, qtype, has_uniform_s2, "ok", name, "ok");

    case STRATA_ROLE_NORM_VEC:
    case STRATA_ROLE_SSM_PARAM:
      if (qtype != STRATA_QTYPE_F32) {
        return strata_make_contract_issue_(
            STRATA_CONTRACT_ERROR,
            role,
            qtype,
            has_uniform_s2,
            "expected_f32",
            name,
            "Norm/SSM/1D float parameter tensor must remain GGML F32 (0).");
      }
      return strata_make_contract_issue_(
          STRATA_CONTRACT_OK, role, qtype, has_uniform_s2, "ok", name, "ok");

    case STRATA_ROLE_ROU_EXPERT:
      if (qtype != STRATA_QTYPE_NVFP4) {
        return strata_make_contract_issue_(
            STRATA_CONTRACT_ERROR,
            role,
            qtype,
            has_uniform_s2,
            "expected_nvfp4_expert",
            name,
            "Routed MoE expert tensor must be GGML NVFP4 (40).");
      }
      return strata_make_contract_issue_(
          STRATA_CONTRACT_OK, role, qtype, has_uniform_s2, "ok", name, "ok");

    case STRATA_ROLE_TOK_EMBD:
    case STRATA_ROLE_HC_MAT:
    case STRATA_ROLE_ROUTER_GATE:
    case STRATA_ROLE_PLE_META:
    case STRATA_ROLE_UNKNOWN:
    default:
      return strata_make_contract_issue_(
          STRATA_CONTRACT_OK, role, qtype, has_uniform_s2, "ok", name, "ok");
  }
}

#ifdef __cplusplus
}  // extern "C"

namespace strata {
namespace manifest {

using Qtype            = ::StrataContractQtype;
using TensorRole       = ::StrataTensorRole;
using ContractSeverity = ::StrataContractSeverity;
using ContractIssue    = ::StrataContractIssue;

inline constexpr int32_t kQtypeF32    = STRATA_QTYPE_F32;
inline constexpr int32_t kQtypeF16    = STRATA_QTYPE_F16;
inline constexpr int32_t kQtypeQ8_0   = STRATA_QTYPE_Q8_0;
inline constexpr int32_t kQtypeF8E4M3 = STRATA_QTYPE_F8_E4M3;
inline constexpr int32_t kQtypeBF16   = STRATA_QTYPE_BF16;
inline constexpr int32_t kQtypeNVFP4  = STRATA_QTYPE_NVFP4;
inline constexpr int32_t kQtypeQ2_0   = STRATA_QTYPE_Q2_0;
inline constexpr int32_t kQtypeQ8_P   = STRATA_QTYPE_Q8_P;

inline const char* qtype_name(int32_t qtype) {
  return ::strata_contract_qtype_name(qtype);
}

inline const char* role_name(TensorRole role) {
  return ::strata_tensor_role_name(role);
}

inline const char* severity_name(ContractSeverity sev) {
  return ::strata_contract_severity_name(sev);
}

inline TensorRole classify_tensor_role(const char* name) {
  return ::strata_classify_tensor_role(name);
}

inline ContractIssue validate_tensor_contract(
    TensorRole  role,
    const char* name,
    int32_t     qtype,
    bool        has_uniform_s2,
    bool        strict_nvfp4_dense = false) {
  return ::strata_validate_tensor_contract(
      role, name, qtype, has_uniform_s2, strict_nvfp4_dense);
}

}  // namespace manifest
}  // namespace strata
#endif  // __cplusplus

#endif  // STRATA_COMMON_STRATA_MANIFEST_CONTRACT_H
