#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Canonical AMD ROCm/HIP shared library builder for NeuTR-Strata (Strix Halo gfx1151 / RDNA 3.5+).
# Compiles the exact same strata_qwen38_flash.cu via hipcc with wave32 WMMA + hipBLASLt + ROCm VMM.
#
# Usage:
#   ./build_hip.sh [out.so] [--arch gfx1151] [extra hipcc flags...]
# Environment:
#   STRATA_HIP_ARCH              Target AMDGPU arch (default: gfx1151; --arch overrides)
#   HIPCC                        Path to hipcc compiler
#   ROCM_PATH / ROCM_LIB         ROCm prefix or lib dir (falls back to /opt/rocm/lib, latest /opt/rocm-*/lib)
#   STRATA_SPILL_AUDIT           off|report|ratchet|strict (default: off)
#   STRATA_SPILL_AUDIT_MAX_SPILLS  Integer ceiling for STRATA_SPILL_AUDIT=ratchet
#   STRATA_REQUIRE_CABI_EXPORTS  Set to 1 to fail if any required strata_* symbol is missing in nm -D
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_DIR="$(cd "$HERE/../common" && pwd)"

OUT=""
ARCH="${STRATA_HIP_ARCH:-gfx1151}"
EXTRA_FLAGS=()

usage() {
  cat >&2 <<'EOF'
usage: build_hip.sh [out.so] [--arch gfx1151] [extra hipcc flags...]
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --arch)
      if (( $# < 2 )) || [[ -z "$2" ]]; then
        echo "[build_hip] ERROR: --arch requires a gfx1151 value" >&2
        exit 2
      fi
      ARCH="$2"
      shift 2
      ;;
    --arch=*)
      ARCH="${1#--arch=}"
      if [[ -z "$ARCH" ]]; then
        echo "[build_hip] ERROR: --arch requires a gfx1151 value" >&2
        exit 2
      fi
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while (( $# > 0 )); do
        EXTRA_FLAGS+=("$1")
        shift
      done
      ;;
    -*)
      EXTRA_FLAGS+=("$1")
      shift
      ;;
    *)
      if [[ -z "$OUT" ]]; then
        OUT="$1"
      else
        EXTRA_FLAGS+=("$1")
      fi
      shift
      ;;
  esac
done

OUT="${OUT:-$HERE/libstrata_qwen38_hip.so}"

# Validate desktop-only AMDGPU offload architecture (AMD Strix Halo gfx1151 / RDNA 3.5).
if ! [[ "$ARCH" =~ ^gfx1151(:(xnack|sramecc)[+-])*$ ]]; then
  echo "[build_hip] ERROR: unsupported HIP arch '${ARCH}' (desktop-only repository supports gfx1151)" >&2
  exit 2
fi

AUDIT_MODE="${STRATA_SPILL_AUDIT:-off}"
case "$AUDIT_MODE" in
  off|0|false|none|report|ratchet|strict)
    ;;
  *)
    echo "[build_hip] ERROR: unsupported STRATA_SPILL_AUDIT='${AUDIT_MODE}' (expected off|report|ratchet|strict)" >&2
    exit 2
    ;;
esac

MAX_SPILLS="${STRATA_SPILL_AUDIT_MAX_SPILLS:-}"
if [[ "$AUDIT_MODE" == "ratchet" ]]; then
  if [[ -z "$MAX_SPILLS" ]] || ! [[ "$MAX_SPILLS" =~ ^[0-9]+$ ]]; then
    echo "[build_hip] ERROR: STRATA_SPILL_AUDIT=ratchet requires non-negative integer STRATA_SPILL_AUDIT_MAX_SPILLS" >&2
    exit 2
  fi
fi

latest_versioned_path() {
  local -a matches=()
  local kind="$1"
  shift
  local p
  for p in "$@"; do
    if [[ "$kind" == "dir" && -d "$p" ]] || [[ "$kind" == "exec" && -x "$p" ]]; then
      matches+=("$p")
    fi
  done
  if (( ${#matches[@]} > 0 )); then
    printf '%s\n' "${matches[@]}" | sort -V | awk 'END{print}'
  fi
  return 0
}

if [[ -z "${HIPCC:-}" ]]; then
  HIPCC="$(command -v hipcc || true)"
  if [[ -z "$HIPCC" && -n "${ROCM_PATH:-}" && -x "${ROCM_PATH%/}/bin/hipcc" ]]; then
    HIPCC="${ROCM_PATH%/}/bin/hipcc"
  fi
  if [[ -z "$HIPCC" && -x /opt/rocm/bin/hipcc ]]; then
    HIPCC="/opt/rocm/bin/hipcc"
  fi
  if [[ -z "$HIPCC" ]]; then
    HIPCC="$(latest_versioned_path exec /opt/rocm-*/bin/hipcc)"
  fi
  HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
fi
if [[ ! -x "$HIPCC" ]]; then
  echo "error: hipcc not found at $HIPCC" >&2
  exit 1
fi

if [[ -z "${ROCM_LIB:-}" ]]; then
  if [[ -n "${ROCM_PATH:-}" && -d "${ROCM_PATH%/}/lib" ]]; then
    ROCM_LIB="${ROCM_PATH%/}/lib"
  elif [[ -d /opt/rocm/lib ]]; then
    ROCM_LIB="/opt/rocm/lib"
  else
    ROCM_LIB="$(latest_versioned_path dir /opt/rocm-*/lib)"
  fi
  if [[ -z "$ROCM_LIB" ]]; then
    _hipcc_prefix_lib="$(cd "$(dirname "$HIPCC")/.." && pwd)/lib"
    if [[ -d "$_hipcc_prefix_lib" ]]; then
      ROCM_LIB="$_hipcc_prefix_lib"
    fi
  fi
fi
if [[ -z "${ROCM_LIB:-}" || ! -d "$ROCM_LIB" ]]; then
  echo "[build_hip] ERROR: ROCm lib directory not found (checked ROCM_LIB, ROCM_PATH/lib, /opt/rocm/lib, /opt/rocm-*/lib)" >&2
  exit 1
fi

AUDIT_FLAGS=()
SPILL_LOG=""
CO_TMP=""
OUT_TMP="${OUT}.tmp.$$"
cleanup_tmp() {
  local rc=$?
  if [[ -n "$SPILL_LOG" ]]; then
    rm -f "$SPILL_LOG"
  fi
  if [[ -n "$CO_TMP" ]]; then
    rm -f "$CO_TMP"
  fi
  rm -f "$OUT_TMP"
  return "$rc"
}
trap cleanup_tmp EXIT

# Prevent silent reuse of stale shared libraries on compile/link failure.
rm -f "$OUT"

case "$AUDIT_MODE" in
  report|ratchet|strict)
    AUDIT_FLAGS+=("-Rpass-analysis=kernel-resource-usage")
    SPILL_LOG="$(mktemp)"
    ;;
esac

# Note: HIP builds compile the thin strata_qwen38_flash.cu unity shim because
# engines/common/strata_gpu_compat.cuh defines 2 non-inline HIP __global__ kernels.
echo "[build_hip] hipcc=$HIPCC rocm_lib=$ROCM_LIB out=$OUT arch=$ARCH spill_audit=$AUDIT_MODE flags=(${EXTRA_FLAGS[*]+"${EXTRA_FLAGS[*]}"})" >&2
CMD=(
  "$HIPCC" -O3 -std=c++17 -fPIC -pthread -shared -x hip -Wno-unused-result -Wno-unused-value
  --offload-arch="$ARCH"
  -I "$HERE" -I "$HERE/hip" -I "$COMMON_DIR"
  '-DSTRATA_RDNA35_KERNELS_HEADER="strata_rdna35_kernels.cuh"'
  -DSTRATA_RDNA35_SCALE_HIP_HEADERS=1
  -DSTRATA_W3_HIP_HEADERS=1
)
if (( ${#AUDIT_FLAGS[@]} > 0 )); then
  CMD+=("${AUDIT_FLAGS[@]}")
fi
if (( ${#EXTRA_FLAGS[@]} > 0 )); then
  CMD+=("${EXTRA_FLAGS[@]}")
fi
CMD+=(
  "$HERE/strata_qwen38_flash.cu"
  -L "$ROCM_LIB" -Wl,-rpath,"$ROCM_LIB" -lhipblas -lhipblaslt -lhsa-runtime64
  -o "$OUT_TMP"
)

if [[ -n "$SPILL_LOG" ]]; then
  COMPILE_RC=0
  "${CMD[@]}" 2>"$SPILL_LOG" || COMPILE_RC=$?
  cat "$SPILL_LOG" >&2
  if (( COMPILE_RC != 0 )); then
    exit "$COMPILE_RC"
  fi
else
  "${CMD[@]}"
fi
mv -f "$OUT_TMP" "$OUT"

# Optional scratch/spill audit using -Rpass-analysis=kernel-resource-usage remarks,
# with fallback to AMDGPU code-object notes via llvm-readobj/llvm-objdump if remarks yield 0 kernels.
parse_rpass_spills() {
  awk '
    function record(name, bytes) {
      if (name == "") name = "unknown"
      if (!(name in seen) || bytes > scratch[name]) {
        seen[name] = 1
        scratch[name] = bytes
      }
    }
    /remark:.*kernel-resource-usage/ {
      cur = $0
      if (match(cur, /function '\''[^'\'']+'\''/)) {
        cur = substr(cur, RSTART + 10, RLENGTH - 11)
      } else if (match(cur, /^[^:]+:[0-9]+:[0-9]+:/)) {
        cur = substr(cur, RSTART, RLENGTH - 1)
      }
      if (match($0, /ScratchSize( \[bytes\/lane\])?:[[:space:]]*[0-9]+/)) {
        val = substr($0, RSTART, RLENGTH)
        sub(/^.*:[[:space:]]*/, "", val)
        record(cur, val + 0)
        cur = ""
      }
      next
    }
    cur != "" && /ScratchSize( \[bytes\/lane\])?:[[:space:]]*[0-9]+/ {
      val = $0
      sub(/^.*ScratchSize( \[bytes\/lane\])?:[[:space:]]*/, "", val)
      sub(/[^0-9].*$/, "", val)
      record(cur, val + 0)
      cur = ""
      next
    }
    END {
      for (k in scratch) {
        print scratch[k] "\t" k
      }
    }
  ' "$1"
}

parse_codeobj_spills() {
  local so_path="$1"
  local rocm_root
  rocm_root="$(cd "$ROCM_LIB/.." && pwd)"
  local bundler="${CLANG_OFFLOAD_BUNDLER:-}"
  if [[ -z "$bundler" ]]; then
    if [[ -x "$rocm_root/llvm/bin/clang-offload-bundler" ]]; then
      bundler="$rocm_root/llvm/bin/clang-offload-bundler"
    else
      bundler="$(command -v clang-offload-bundler || true)"
    fi
  fi
  local readobj="${LLVM_READOBJ:-}"
  if [[ -z "$readobj" ]]; then
    if [[ -x "$rocm_root/llvm/bin/llvm-readobj" ]]; then
      readobj="$rocm_root/llvm/bin/llvm-readobj"
    else
      readobj="$(command -v llvm-readobj || true)"
    fi
  fi
  local objdump="${LLVM_OBJDUMP:-}"
  if [[ -z "$objdump" ]]; then
    if [[ -x "$rocm_root/llvm/bin/llvm-objdump" ]]; then
      objdump="$rocm_root/llvm/bin/llvm-objdump"
    else
      objdump="$(command -v llvm-objdump || true)"
    fi
  fi

  local target_elf="$so_path"
  if [[ -n "$bundler" && -x "$bundler" ]]; then
    CO_TMP="$(mktemp)"
    local target_id="hipv4-amdgcn-amd-amdhsa--${ARCH}"
    if "$bundler" --type=o --targets="$target_id" --input="$so_path" --output="$CO_TMP" --unbundle >/dev/null 2>&1 && [[ -s "$CO_TMP" ]]; then
      target_elf="$CO_TMP"
    fi
  fi

  local dump_txt=""
  if [[ -n "$readobj" && -x "$readobj" ]]; then
    dump_txt="$("$readobj" --notes "$target_elf" 2>/dev/null || true)"
  elif [[ -n "$objdump" && -x "$objdump" ]]; then
    dump_txt="$("$objdump" --all-headers "$target_elf" 2>/dev/null || true)"
  fi
  if [[ -z "$dump_txt" ]]; then
    return 0
  fi
  printf '%s\n' "$dump_txt" | awk '
    /\.name:[[:space:]]*/ {
      k = $0
      sub(/^.*\.name:[[:space:]]*/, "", k)
      sub(/[[:space:]]+$/, "", k)
      cur = k
      next
    }
    cur != "" && /\.private_segment_fixed_size:[[:space:]]*[0-9]+/ {
      val = $0
      sub(/^.*\.private_segment_fixed_size:[[:space:]]*/, "", val)
      sub(/[^0-9].*$/, "", val)
      b = val + 0
      if (!(cur in seen) || b > scratch[cur]) {
        seen[cur] = 1
        scratch[cur] = b
      }
      cur = ""
      next
    }
    END {
      for (k in scratch) {
        print scratch[k] "\t" k
      }
    }
  '
}

case "$AUDIT_MODE" in
  report|ratchet|strict)
    SPILL_ENTRIES="$(parse_rpass_spills "$SPILL_LOG")"
    SPILL_SRC="rpass-analysis"
    if [[ -z "$SPILL_ENTRIES" ]]; then
      SPILL_ENTRIES="$(parse_codeobj_spills "$OUT")"
      SPILL_SRC="code-object-notes"
    fi
    if [[ -z "$SPILL_ENTRIES" ]]; then
      if [[ "$AUDIT_MODE" == "report" ]]; then
        echo "[build_hip] spill-audit: warning: parsed 0 kernel resource entries (neither -Rpass-analysis nor AMDGPU notes produced kernel data)" >&2
      else
        echo "[build_hip] ERROR: spill-audit ($AUDIT_MODE) parsed 0 kernel resource entries; refusing silent pass" >&2
        exit 1
      fi
    else
      SUMMARY="$(printf '%s\n' "$SPILL_ENTRIES" | awk -F'\t' '
        {
          n++
          b = $1 + 0
          if (b > 0) sp++
          if (b > mx) mx = b
        }
        END {
          printf "%d %d %d\n", n + 0, sp + 0, mx + 0
        }
      ')"
      read -r AUDITED SPILLING MAX_SCRATCH <<<"$SUMMARY"
      echo "[build_hip] spill-audit ($SPILL_SRC): audited=${AUDITED} spilling=${SPILLING} max_scratch=${MAX_SCRATCH}B target=${OUT}" >&2
      if (( SPILLING > 0 )); then
        printf '%s\n' "$SPILL_ENTRIES" | awk -F'\t' '($1 + 0) > 0' | sort -t$'\t' -k1,1nr | awk -F'\t' 'NR <= 25 { printf "  scratch=%5dB  %s\n", $1 + 0, $2 }' >&2
      fi
      if [[ "$AUDIT_MODE" == "strict" ]] && (( SPILLING > 0 )); then
        echo "[build_hip] ERROR: strict spill audit failed (${SPILLING} spilling kernel(s), max=${MAX_SCRATCH}B)" >&2
        exit 1
      fi
      if [[ "$AUDIT_MODE" == "ratchet" ]]; then
        if (( SPILLING > MAX_SPILLS )); then
          echo "[build_hip] ERROR: spilling kernel count ${SPILLING} exceeds ratchet ceiling ${MAX_SPILLS}" >&2
          exit 1
        fi
        echo "[build_hip] RATCHET PASS: spilling=${SPILLING} <= max=${MAX_SPILLS}" >&2
      fi
    fi
    ;;
esac

# Optional exported C-ABI symbol sanity check matching zig/src/cabi.zig StrataLib.open requirements.
REQUIRED_CABI_SYMS=(
  strata_create
  strata_destroy
  strata_reset
  strata_reset_cache_stats
  strata_step
  strata_prefill
  strata_spec_decode_stream
  strata_slot_pool_init
  strata_single_to_slot
  strata_slot_to_single
  strata_slot_step_batch
  strata_slot_spec_step_batch
  strata_prefix_save
  strata_prefix_restore
  strata_prefix_free
  strata_get_telemetry
  strata_get_stats
)
if command -v nm >/dev/null 2>&1; then
  EXPORTED_SYMS="$(nm -D --defined-only "$OUT" 2>/dev/null | awk '$2 ~ /^[TW]$/ && $3 ~ /^strata_/ { print $3 }' || true)"
  if [[ -n "$EXPORTED_SYMS" ]]; then
    TOTAL_STRATA="$(printf '%s\n' "$EXPORTED_SYMS" | awk 'END{print NR}')"
    FOUND_REQ=0
    MISSING_REQ=()
    for sym in "${REQUIRED_CABI_SYMS[@]}"; do
      if printf '%s\n' "$EXPORTED_SYMS" | grep -Fxq "$sym"; then
        FOUND_REQ=$((FOUND_REQ + 1))
      else
        MISSING_REQ+=("$sym")
      fi
    done
    echo "[build_hip] nm -D check: ${FOUND_REQ}/${#REQUIRED_CABI_SYMS[@]} required C-ABI symbols exported (${TOTAL_STRATA} total strata_*)" >&2
    if (( ${#MISSING_REQ[@]} > 0 )); then
      echo "[build_hip] warning: missing required C-ABI symbols: ${MISSING_REQ[*]}" >&2
      if [[ "${STRATA_REQUIRE_CABI_EXPORTS:-0}" == "1" ]]; then
        exit 1
      fi
    fi
  else
    echo "[build_hip] note: nm -D found no strata_* dynamic text symbols in $OUT" >&2
    if [[ "${STRATA_REQUIRE_CABI_EXPORTS:-0}" == "1" ]]; then
      exit 1
    fi
  fi
else
  echo "[build_hip] note: nm not found; skipping exported C-ABI symbol check" >&2
fi
