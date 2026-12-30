#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Canonical CUDA shared library builder for NeuTR Strata Qwen 3.8 / Qwen 4.
# Targets NVIDIA RTX 3090 (sm_86), RTX 4090 (sm_89), RTX 5090 (sm_120a),
# and DGX Spark GB10 (sm_121a); links -lcublas -lcublasLt.
#
# Usage:
#   ./build_cuda.sh [out.so] [extra nvcc flags...]
#   ./build_cuda.sh --arch sm_120a [--out out.so] [extra nvcc flags...]
#   ./build_cuda.sh --arch all [--out out.so]
#   STRATA_CUDA_ARCH=sm_120a ./build_cuda.sh
#   STRATA_CABI_CHECK=1 ./build_cuda.sh   -> fail on missing/extra strata_* exports vs qwen_cabi.h
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_DIR="$(cd "$HERE/../common" && pwd)"
OUT="$HERE/libstrata_qwen38_cuda.so"
CLI_ARCH=""
EXTRA_FLAGS=()
POS_OUT_SET=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      CLI_ARCH="$2"
      shift 2
      ;;
    --arch=*)
      CLI_ARCH="${1#--arch=}"
      shift
      ;;
    --out)
      OUT="$2"
      POS_OUT_SET=1
      shift 2
      ;;
    --out=*)
      OUT="${1#--out=}"
      POS_OUT_SET=1
      shift
      ;;
    -*)
      EXTRA_FLAGS+=("$1")
      shift
      ;;
    *)
      if (( POS_OUT_SET == 0 )); then
        OUT="$1"
        POS_OUT_SET=1
      else
        EXTRA_FLAGS+=("$1")
      fi
      shift
      ;;
  esac
done

NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
if [[ ! -x "$NVCC" ]]; then
  echo "error: nvcc not found at $NVCC" >&2
  exit 1
fi
CUDA_LIB="$(cd "$(dirname "$NVCC")/.." && pwd)/lib64"

ARCH_SPEC="${CLI_ARCH:-${STRATA_CUDA_ARCH:-}}"
ARCH_FLAGS=()
HAS_BLACKWELL_FP4=0

add_arch() {
  local raw_a="$1"
  local a="${raw_a//[[:space:]]/}"
  [[ -z "$a" ]] && return 0
  local suffix="${a#sm_}"
  suffix="${suffix#compute_}"
  case "$suffix" in
    86|89)
      ARCH_FLAGS+=("-gencode=arch=compute_${suffix},code=sm_${suffix}")
      ;;
    86a|89a)
      echo "[build_cuda] ERROR: sm_${suffix} is not a valid target; use bare sm_${suffix%a} instead." >&2
      exit 2
      ;;
    120a|121a)
      ARCH_FLAGS+=("-gencode=arch=compute_${suffix},code=sm_${suffix}")
      HAS_BLACKWELL_FP4=1
      ;;
    120|121)
      echo "[build_cuda] ERROR: bare sm_${suffix} disables arch-accelerated PTX (mxf4nvf4). Use sm_${suffix}a instead." >&2
      exit 2
      ;;
    *)
      echo "[build_cuda] ERROR: unsupported arch '${raw_a}'. Supported: sm_86 (RTX 3090), sm_89 (RTX 4090), sm_120a (RTX 5090), sm_121a (DGX Spark GB10), all." >&2
      exit 2
      ;;
  esac
}

if [[ -n "$ARCH_SPEC" ]]; then
  if [[ "$ARCH_SPEC" == "all" ]]; then
    ARCH_SPEC="sm_86,sm_89,sm_120a,sm_121a"
  fi
  IFS=',;' read -ra ARCH_LIST <<< "$ARCH_SPEC"
  for raw_a in "${ARCH_LIST[@]}"; do
    add_arch "$raw_a"
  done
  if (( ${#ARCH_FLAGS[@]} == 0 )); then
    echo "[build_cuda] ERROR: empty arch spec '${ARCH_SPEC}'." >&2
    exit 2
  fi
else
  # Drain all lines via awk instead of head -n1 to avoid SIGPIPE (exit 141) under pipefail.
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk 'NR==1{gsub(/[[:space:]]+/,""); print}' || true)"
  if [[ "$CC" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    MAJ="${BASH_REMATCH[1]}"
    MIN="${BASH_REMATCH[2]}"
    if (( MAJ == 12 )) && (( MIN == 0 || MIN == 1 )); then
      add_arch "sm_12${MIN}a"
    elif (( MAJ == 8 )) && (( MIN == 6 || MIN == 9 )); then
      add_arch "sm_8${MIN}"
    else
      echo "[build_cuda] ERROR: detected compute capability ${MAJ}.${MIN}; supported: sm_86 (8.6), sm_89 (8.9), sm_120a (12.0), sm_121a (12.1)." >&2
      exit 2
    fi
  else
    add_arch "sm_121a"
  fi
fi

# Emit feature macros ONLY when the corresponding target is actually built.
# Never pass -DSTRATA_HAS_BLACKWELL_FP4=0 (old `#if defined(...)` checks treated 0 as enabled).
if (( HAS_BLACKWELL_FP4 == 1 )); then
  ARCH_FLAGS+=("-DSTRATA_HAS_BLACKWELL_FP4=1")
fi

# Compile the modular Qwen translation units in parallel:
#   - qwen_device_tu.cu               : single device-module owner (aggregates the 6 GPU domain modules,
#                                       hip/ excluded on NVIDIA, single c_spline_meta / c_rope_f64_cache /
#                                       ggml_quant_kernels.cuh / neutr_dist_comm.cuh instance)
#   - qwen_loader_io.cu               : standalone pure-host TU (io_uring PLE reader + caches)
#   - qwen_runtime.cu                 : standalone pure-host C ABI TU (extern "C" exports)
#   - neutr_lossless_kv_codec_gpu.cu  : standalone lossless KV codec TU (compiled WITHOUT --use_fast_math)
# Keep cicc's module-wide inline budget high enough for qwen_device_tu.cu so NVFP4 dequant
# helpers inline before LoopUnroll across all M=1 kernels.
# Note: strata_qwen38_cpu_moe.h (auto-included via -I "$HERE") uses runtime CPUID dispatch
# (avx512f+avx512bw+fma / avx2+fma / scalar), so no -march=native flag is passed; one binary
# stays portable across EPYC Zen3/Zen4/Zen5 hosts.
CICC_OPT_FLAGS=("-Xcicc" "--Xopt=-inline-total-budget=50000000")

# Strip --use_fast_math from EXTRA_FLAGS for the lossless KV codec TU so IEEE-754
# operations match the pure-host reference codec bit-for-bit.
CODEC_EXTRA_FLAGS=()
for _f in ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}; do
  case "$_f" in
    --use_fast_math|-use_fast_math) ;;
    *) CODEC_EXTRA_FLAGS+=("$_f") ;;
  esac
done

# Prevent silent reuse of stale shared libraries on compile/link failure.
rm -f "$OUT"
OBJ_DIR="$(mktemp -d)"
OUT_TMP="${OUT}.tmp.$$"
cleanup_build_tmp() {
  local rc=$?
  rm -rf "$OBJ_DIR"
  rm -f "$OUT_TMP"
  return "$rc"
}
trap cleanup_build_tmp EXIT

if (( ${#EXTRA_FLAGS[@]} > 0 )); then
  echo "[build_cuda] nvcc=$NVCC out=$OUT mode=modular-4tu flags=(${ARCH_FLAGS[*]} ${CICC_OPT_FLAGS[*]} ${EXTRA_FLAGS[*]})" >&2
else
  echo "[build_cuda] nvcc=$NVCC out=$OUT mode=modular-4tu flags=(${ARCH_FLAGS[*]} ${CICC_OPT_FLAGS[*]})" >&2
fi

"$NVCC" -O3 -std=c++17 --compiler-options -fPIC,-pthread \
  -DNEUTR_KV_CODEC_HAS_CUDA_TU=1 \
  -I "$HERE" -I "$COMMON_DIR" "${ARCH_FLAGS[@]}" "${CICC_OPT_FLAGS[@]}" \
  ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} -c "$HERE/qwen_device_tu.cu" \
  -o "$OBJ_DIR/qwen_device_tu.o" &
PID_DEV=$!

"$NVCC" -O3 -std=c++17 --compiler-options -fPIC,-pthread \
  -I "$HERE" -I "$COMMON_DIR" \
  ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} -c "$HERE/qwen_loader_io.cu" \
  -o "$OBJ_DIR/qwen_loader_io.o" &
PID_IO=$!

"$NVCC" -O3 -std=c++17 --compiler-options -fPIC,-pthread \
  -DNEUTR_KV_CODEC_HAS_CUDA_TU=1 \
  -I "$HERE" -I "$COMMON_DIR" \
  ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} -c "$HERE/qwen_runtime.cu" \
  -o "$OBJ_DIR/qwen_runtime.o" &
PID_RT=$!

"$NVCC" -O3 -std=c++17 --compiler-options -fPIC,-pthread \
  -DNEUTR_KV_CODEC_HAS_CUDA_TU=1 \
  -I "$COMMON_DIR" "${ARCH_FLAGS[@]}" \
  ${CODEC_EXTRA_FLAGS[@]+"${CODEC_EXTRA_FLAGS[@]}"} \
  -c "$COMMON_DIR/neutr_lossless_kv_codec_gpu.cu" \
  -o "$OBJ_DIR/neutr_lossless_kv_codec_gpu.o" &
PID_CODEC=$!

RC_DEV=0; RC_IO=0; RC_RT=0; RC_CODEC=0
wait "$PID_DEV"   || RC_DEV=$?
wait "$PID_IO"    || RC_IO=$?
wait "$PID_RT"    || RC_RT=$?
wait "$PID_CODEC" || RC_CODEC=$?
if (( RC_DEV != 0 || RC_IO != 0 || RC_RT != 0 || RC_CODEC != 0 )); then
  echo "[build_cuda] ERROR: compile failed (device_tu=${RC_DEV}, loader_io=${RC_IO}, runtime=${RC_RT}, kv_codec=${RC_CODEC})" >&2
  exit 1
fi

"$NVCC" -O3 -std=c++17 --compiler-options -fPIC,-pthread -shared \
  "${ARCH_FLAGS[@]}" \
  "$OBJ_DIR/qwen_device_tu.o" "$OBJ_DIR/qwen_loader_io.o" "$OBJ_DIR/qwen_runtime.o" \
  "$OBJ_DIR/neutr_lossless_kv_codec_gpu.o" \
  -L "$CUDA_LIB" -Xlinker "--no-as-needed,-rpath,$CUDA_LIB" -lcublas -lcublasLt -ldl \
  -o "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT"

ROOT_DIR="$(cd "$HERE/../.." && pwd)"

# Optional exact C ABI export check (STRATA_CABI_CHECK=report|strict|1|off|0).
# Run before PTX spill auditing so ABI mismatches are always reported first.
CABI_CHECK_MODE="${STRATA_CABI_CHECK:-report}"
CABI_CHECK_SCRIPT="$ROOT_DIR/tools/check_cabi_exports.py"
CABI_HEADER="$HERE/qwen_cabi.h"

case "$CABI_CHECK_MODE" in
  off|0|false|none)
    ;;
  report|warn)
    if [[ ! -f "$CABI_CHECK_SCRIPT" || ! -f "$CABI_HEADER" ]]; then
      echo "[build_cuda] WARNING: skipping C ABI export report (missing checker or header)" >&2
    elif ! command -v python3 >/dev/null 2>&1; then
      echo "[build_cuda] WARNING: skipping C ABI export report (python3 not found)" >&2
    else
      python3 "$CABI_CHECK_SCRIPT" \
        --header "$CABI_HEADER" \
        --so "$OUT" \
        --prefix strata_ \
        --report >&2 || echo "[build_cuda] WARNING: C ABI export report exited non-zero" >&2
    fi
    ;;
  1|true|strict)
    if [[ ! -f "$CABI_CHECK_SCRIPT" ]]; then
      echo "[build_cuda] ERROR: C ABI export checker not found at $CABI_CHECK_SCRIPT" >&2
      exit 1
    fi
    if [[ ! -f "$CABI_HEADER" ]]; then
      echo "[build_cuda] ERROR: C ABI header not found at $CABI_HEADER" >&2
      exit 1
    fi
    if ! command -v python3 >/dev/null 2>&1; then
      echo "[build_cuda] ERROR: python3 is required for STRATA_CABI_CHECK=$CABI_CHECK_MODE" >&2
      exit 1
    fi
    python3 "$CABI_CHECK_SCRIPT" \
      --header "$CABI_HEADER" \
      --so "$OUT" \
      --prefix strata_ \
      --strict
    ;;
  *)
    echo "[build_cuda] ERROR: unsupported STRATA_CABI_CHECK='$CABI_CHECK_MODE' (expected report|strict|1|off|0)" >&2
    exit 2
    ;;
esac

# Optional PTX/SASS spill audit (STRATA_SPILL_AUDIT=off|report|ratchet|strict|hot-strict).
# Verified v1.7.0 strict 0 B spills across all 4 supported NVIDIA desktop architectures:
#   sm_120a: 2734 kernels, 0 spilling (0B) | sm_121a: 2734 kernels, 0 spilling (0B)
#   sm_89:   2706 kernels, 0 spilling (0B) | sm_86:   2706 kernels, 0 spilling (0B)
# Note: callers using `cuobjdump ... | grep ... | head -n ...` under pipefail should use awk to avoid SIGPIPE (141).
AUDIT_SCRIPT="$ROOT_DIR/tools/audit_ptx_spills.py"
CUOBJDUMP_BIN="$(cd "$(dirname "$NVCC")" && pwd)/cuobjdump"
AUDIT_MODE="${STRATA_SPILL_AUDIT:-off}"
DEFAULT_QWEN_MAX_SPILLS=0
MAX_SPILLS="${STRATA_SPILL_AUDIT_MAX_SPILLS:-}"

case "$AUDIT_MODE" in
  off|0|false|none)
    ;;
  report|ratchet|strict|hot-strict)
    if [[ ! -f "$AUDIT_SCRIPT" ]]; then
      echo "[build_cuda] ERROR: spill audit script not found at $AUDIT_SCRIPT" >&2
      exit 1
    fi
    if ! command -v python3 >/dev/null 2>&1; then
      echo "[build_cuda] ERROR: python3 is required for STRATA_SPILL_AUDIT=$AUDIT_MODE" >&2
      exit 1
    fi
    AUDIT_ARGS=("$OUT" --cuobjdump "$CUOBJDUMP_BIN" --top 25)
    if [[ "$AUDIT_MODE" == "strict" ]]; then
      AUDIT_ARGS+=(--strict)
    elif [[ "$AUDIT_MODE" == "hot-strict" ]]; then
      AUDIT_ARGS+=(--strict --hot-only)
    elif [[ "$AUDIT_MODE" == "ratchet" ]]; then
      if [[ -n "${STRATA_SPILL_BASELINE:-}" ]]; then
        AUDIT_ARGS+=(--ratchet "$STRATA_SPILL_BASELINE")
      else
        MAX_SPILLS="${MAX_SPILLS:-$DEFAULT_QWEN_MAX_SPILLS}"
      fi
    fi
    AUDIT_OUT=""
    AUDIT_RC=0
    AUDIT_OUT="$(python3 "$AUDIT_SCRIPT" "${AUDIT_ARGS[@]}")" || AUDIT_RC=$?
    printf '%s\n' "$AUDIT_OUT" >&2
    if (( AUDIT_RC != 0 )); then
      exit "$AUDIT_RC"
    fi
    if [[ -n "$MAX_SPILLS" ]]; then
      if ! [[ "$MAX_SPILLS" =~ ^[0-9]+$ ]]; then
        echo "[build_cuda] ERROR: invalid STRATA_SPILL_AUDIT_MAX_SPILLS='$MAX_SPILLS'" >&2
        exit 2
      fi
      SPILLING_COUNT="$(printf '%s\n' "$AUDIT_OUT" | awk '!found && match($0, /spilling=[0-9]+/) { s=substr($0, RSTART+9, RLENGTH-9); found=1 } END { if (found) print s }')"
      if [[ -z "$SPILLING_COUNT" ]]; then
        echo "[build_cuda] ERROR: failed to parse spilling=<N> from audit_ptx_spills.py output" >&2
        exit 1
      fi
      if (( SPILLING_COUNT > MAX_SPILLS )); then
        echo "[build_cuda] ERROR: spilling kernel count ${SPILLING_COUNT} exceeds ratchet ceiling ${MAX_SPILLS}" >&2
        exit 1
      fi
      echo "[build_cuda] RATCHET PASS: spilling=${SPILLING_COUNT} <= max=${MAX_SPILLS}" >&2
    fi
    ;;
  *)
    echo "[build_cuda] ERROR: unsupported STRATA_SPILL_AUDIT='$AUDIT_MODE' (expected off|report|ratchet|strict|hot-strict)" >&2
    exit 2
    ;;
esac
