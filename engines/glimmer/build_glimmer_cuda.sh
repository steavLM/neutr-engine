#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Build script for Meta Muse Glimmer 1.5 Core CUDA Engine (`libstrata_glimmer_cuda.so`)
# Target: NVIDIA RTX 3090 (sm_86), RTX 4090 (sm_89), RTX 5090 (sm_120a),
#         and DGX Spark GB10 (sm_121a) — CUDA 12.8+ / 13.0+
#
# Usage:
#   ./build_glimmer_cuda.sh                         -> auto-detect GPU arch + build .so + strict audit
#   ./build_glimmer_cuda.sh --arch sm_86            -> cross-compile for RTX 3090 (sm_86)
#   ./build_glimmer_cuda.sh --arch sm_89            -> cross-compile for RTX 4090 (sm_89)
#   ./build_glimmer_cuda.sh --arch sm_120a          -> cross-compile for RTX 5090 (sm_120a)
#   ./build_glimmer_cuda.sh --arch sm_121a          -> cross-compile for DGX Spark GB10 (sm_121a)
#   ./build_glimmer_cuda.sh --arch all              -> fatbin across all 4 desktop architectures
#   ./build_glimmer_cuda.sh --arch all -j 4         -> parallel nvcc codegen across arches (`--threads 4`)
#   ./build_glimmer_cuda.sh --superluminal          -> enable :8086-only superluminal headers (`-DSTRATA_ENABLE_SUPERLUMINAL=1`, default 0)
#   ./build_glimmer_cuda.sh --test                  -> builds .so + test_glimmer_parity
#   ./build_glimmer_cuda.sh --test-only             -> builds test_glimmer_parity against existing .so
#   STRATA_CUDA_ARCH=sm_120a ./build_glimmer_cuda.sh
#   GLIMMER_NVCC_THREADS=0 ./build_glimmer_cuda.sh --arch all  -> use all host CPUs for multi-arch codegen
#   STRATA_SPILL_AUDIT=report ./build_glimmer_cuda.sh  -> print spill report without failing
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$HERE/../.." && pwd)"
COMMON_DIR="$ROOT_DIR/engines/common"
if [[ -z "${NVCC:-}" ]]; then
  NVCC="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
fi
if [[ ! -x "$NVCC" ]]; then
  echo "[build_glimmer_cuda] ERROR: nvcc not found at '$NVCC'" >&2
  exit 1
fi
CUDA_BIN="$(dirname "$NVCC")"
CUDA_DIR="$(cd "$CUDA_BIN/.." && pwd)"
CUDA_LIB="$CUDA_DIR/lib64"
if [[ -z "${CUOBJDUMP:-}" ]]; then
  if [[ -x "$CUDA_BIN/cuobjdump" ]]; then
    CUOBJDUMP="$CUDA_BIN/cuobjdump"
  else
    CUOBJDUMP="$(command -v cuobjdump || echo "$CUDA_BIN/cuobjdump")"
  fi
fi
AUDIT_SCRIPT="$ROOT_DIR/tools/audit_ptx_spills.py"

BUILD_SO=1
BUILD_TEST=0
RUN_AUDIT=1
ENABLE_SUPERLUMINAL=0
OUT_SO="$HERE/libstrata_glimmer_cuda.so"
OUT_TEST="$HERE/test_glimmer_parity"
CLI_ARCH=""
CLI_JOBS=""
EXTRA_FLAGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --test)
      BUILD_TEST=1
      shift
      ;;
    --test-only)
      BUILD_SO=0
      BUILD_TEST=1
      shift
      ;;
    --no-audit)
      RUN_AUDIT=0
      shift
      ;;
    --superluminal)
      ENABLE_SUPERLUMINAL=1
      shift
      ;;
    --out)
      OUT_SO="$2"
      shift 2
      ;;
    --arch)
      CLI_ARCH="$2"
      shift 2
      ;;
    --arch=*)
      CLI_ARCH="${1#--arch=}"
      shift
      ;;
    -j|--jobs)
      if [[ $# -lt 2 ]]; then
        echo "[build_glimmer_cuda] ERROR: $1 requires a non-negative integer argument." >&2
        exit 2
      fi
      CLI_JOBS="$2"
      shift 2
      ;;
    -j[0-9]*)
      CLI_JOBS="${1#-j}"
      shift
      ;;
    --jobs=*)
      CLI_JOBS="${1#--jobs=}"
      shift
      ;;
    *)
      EXTRA_FLAGS+=("$1")
      shift
      ;;
  esac
done

# CRITICAL: CUDA 13.0 requires `-gencode=arch=compute_<ver>a,code=sm_<ver>a` (NOT bare `-arch=sm_*`)
# so arch-accelerated virtual targets expose m16n8k64 NVFP4 (120a/121a).
ARCH_SPEC="${CLI_ARCH:-${STRATA_CUDA_ARCH:-}}"
ARCH_FLAGS=()
if [[ -n "$ARCH_SPEC" ]]; then
  if [[ "$ARCH_SPEC" == "all" ]]; then
    ARCH_SPEC="sm_86,sm_89,sm_120a,sm_121a"
  fi
  IFS=',;' read -ra ARCH_LIST <<< "$ARCH_SPEC"
  for raw_a in "${ARCH_LIST[@]}"; do
    a="${raw_a//[[:space:]]/}"
    [[ -z "$a" ]] && continue
    SUFFIX="${a#sm_}"
    SUFFIX="${SUFFIX#compute_}"
    case "$SUFFIX" in
      86|89)
        ARCH_FLAGS+=("-gencode=arch=compute_${SUFFIX},code=sm_${SUFFIX}")
        ;;
      86a|89a)
        echo "[build_glimmer_cuda] ERROR: sm_${SUFFIX} is not a valid target; use bare sm_${SUFFIX%a} instead." >&2
        exit 2
        ;;
      120a|121a)
        ARCH_FLAGS+=("-gencode=arch=compute_${SUFFIX},code=sm_${SUFFIX}")
        ;;
      120|121)
        echo "[build_glimmer_cuda] ERROR: bare sm_${SUFFIX} disables arch-accelerated PTX (mxf4nvf4). Use sm_${SUFFIX}a instead." >&2
        exit 2
        ;;
      *)
        echo "[build_glimmer_cuda] ERROR: unsupported arch '${raw_a}'. Supported: sm_86 (RTX 3090), sm_89 (RTX 4090), sm_120a (RTX 5090), sm_121a (DGX Spark GB10)." >&2
        exit 2
        ;;
    esac
  done
else
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk 'NR==1{gsub(/[[:space:]]/, ""); print}' || true)"
  if [[ "$CC" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    MAJ="${BASH_REMATCH[1]}"
    MIN="${BASH_REMATCH[2]}"
    if (( MAJ == 12 )) && (( MIN == 0 || MIN == 1 )); then
      ARCH_FLAGS+=("-gencode=arch=compute_12${MIN}a,code=sm_12${MIN}a")
    elif (( MAJ == 8 )) && (( MIN == 6 || MIN == 9 )); then
      ARCH_FLAGS+=("-gencode=arch=compute_8${MIN},code=sm_8${MIN}")
    else
      echo "[build_glimmer_cuda] ERROR: detected compute capability ${MAJ}.${MIN}; supported: sm_86 (8.6), sm_89 (8.9), sm_120a (12.0), sm_121a (12.1)." >&2
      exit 2
    fi
  else
    ARCH_FLAGS+=("-gencode=arch=compute_121a,code=sm_121a")
  fi
fi

NVCC_THREADS="${CLI_JOBS:-${GLIMMER_NVCC_THREADS:-}}"
if [[ -z "$NVCC_THREADS" ]]; then
  if (( ${#ARCH_FLAGS[@]} > 1 )); then
    NVCC_THREADS=0
  else
    NVCC_THREADS=1
  fi
fi
if [[ ! "$NVCC_THREADS" =~ ^[0-9]+$ ]]; then
  echo "[build_glimmer_cuda] ERROR: invalid parallel jobs value '${NVCC_THREADS}' (expected integer >= 0)." >&2
  exit 2
fi

COMMON_FLAGS=(
  -O3
  -std=c++17
  --use_fast_math
  -DGLIMMER_ENABLE_PDL
  -DNEUTR_KV_CODEC_HAS_CUDA_TU=1
  -I "$HERE"
  -I "$COMMON_DIR"
  "${ARCH_FLAGS[@]}"
)
if (( ENABLE_SUPERLUMINAL == 1 )); then
  COMMON_FLAGS+=("-DSTRATA_ENABLE_SUPERLUMINAL=1")
fi
if [[ "$NVCC_THREADS" != "1" ]]; then
  COMMON_FLAGS+=("--threads" "$NVCC_THREADS")
fi
if (( ${#EXTRA_FLAGS[@]} > 0 )); then
  COMMON_FLAGS+=("${EXTRA_FLAGS[@]}")
fi

# Standalone lossless KV codec TU MUST compile WITHOUT --use_fast_math so IEEE-754
# predictor kernels match the pure-host reference bit-for-bit.
CODEC_FLAGS=(
  -O3
  -std=c++17
  -DNEUTR_KV_CODEC_HAS_CUDA_TU=1
  -I "$COMMON_DIR"
  "${ARCH_FLAGS[@]}"
)
if [[ "$NVCC_THREADS" != "1" ]]; then
  CODEC_FLAGS+=("--threads" "$NVCC_THREADS")
fi
for _f in ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}; do
  case "$_f" in
    --use_fast_math|-use_fast_math) ;;
    *) CODEC_FLAGS+=("$_f") ;;
  esac
done

if (( BUILD_SO == 1 )); then
  TMP_SO="${OUT_SO}.tmp.$$"
  OBJ_DIR="$(mktemp -d)"
  cleanup_glimmer_build() {
    local rc=$?
    rm -rf "$OBJ_DIR"
    rm -f "$TMP_SO"
    return "$rc"
  }
  trap cleanup_glimmer_build EXIT
  echo "[build_glimmer_cuda] Compiling $OUT_SO (${ARCH_FLAGS[*]})..." >&2

  "$NVCC" "${COMMON_FLAGS[@]}" \
    -Xcompiler "-fPIC,-fvisibility=hidden,-O3" \
    -c "$HERE/strata_glimmer_flash.cu" \
    -o "$OBJ_DIR/strata_glimmer_flash.o" &
  PID_GLIMMER=$!

  "$NVCC" "${CODEC_FLAGS[@]}" \
    -Xcompiler "-fPIC,-fvisibility=hidden,-O3" \
    -c "$COMMON_DIR/neutr_lossless_kv_codec_gpu.cu" \
    -o "$OBJ_DIR/neutr_lossless_kv_codec_gpu.o" &
  PID_CODEC=$!

  RC_GLIMMER=0; RC_CODEC=0
  wait "$PID_GLIMMER" || RC_GLIMMER=$?
  wait "$PID_CODEC"   || RC_CODEC=$?
  if (( RC_GLIMMER != 0 || RC_CODEC != 0 )); then
    echo "[build_glimmer_cuda] ERROR: compile failed (glimmer=${RC_GLIMMER}, kv_codec=${RC_CODEC})" >&2
    exit 1
  fi

  "$NVCC" -O3 -std=c++17 "${ARCH_FLAGS[@]}" \
    -shared -Xcompiler "-fPIC,-fvisibility=hidden,-O3" \
    "$OBJ_DIR/strata_glimmer_flash.o" "$OBJ_DIR/neutr_lossless_kv_codec_gpu.o" \
    -L "$CUDA_LIB" -Xlinker "-rpath,$CUDA_LIB" \
    -lcuda -lcublas -lcublasLt -ldl \
    -o "$TMP_SO"
  echo "[build_glimmer_cuda] Built $TMP_SO ($(du -h "$TMP_SO" | awk '{print $1}'))" >&2

  AUDIT_MODE="${STRATA_SPILL_AUDIT:-strict}"
  if (( RUN_AUDIT == 1 )) && [[ -f "$AUDIT_SCRIPT" ]]; then
    case "$AUDIT_MODE" in
      off|0|false|none) ;;
      report)
        echo "[build_glimmer_cuda] Running PTX/SASS spill audit (report mode)..." >&2
        python3 "$AUDIT_SCRIPT" "$TMP_SO" --cuobjdump "$CUOBJDUMP" --top 25
        ;;
      strict)
        echo "[build_glimmer_cuda] Running PTX/SASS zero-spill audit (ALL kernels --strict)..." >&2
        python3 "$AUDIT_SCRIPT" "$TMP_SO" --cuobjdump "$CUOBJDUMP" --strict --top 25
        ;;
      *)
        echo "[build_glimmer_cuda] ERROR: unsupported STRATA_SPILL_AUDIT='${AUDIT_MODE}' (expected strict|report|off)." >&2
        exit 2
        ;;
    esac
  fi

  CABI_CHECK_SCRIPT="$ROOT_DIR/tools/check_cabi_exports.py"
  if [[ ! -f "$CABI_CHECK_SCRIPT" ]]; then
    echo "[build_glimmer_cuda] ERROR: C ABI export checker not found at $CABI_CHECK_SCRIPT" >&2
    exit 1
  fi
  echo "[build_glimmer_cuda] Verifying exported glimmer_* C ABI symbols against headers..." >&2
  python3 "$CABI_CHECK_SCRIPT" \
    --header "$HERE/glimmer_cabi.h" \
    --header "$HERE/glimmer_wave8_cabi.h" \
    --so "$TMP_SO" \
    --prefix glimmer_ \
    --strict
  mv -f "$TMP_SO" "$OUT_SO"
  rm -rf "$OBJ_DIR"
  trap - EXIT
  echo "[build_glimmer_cuda] Installed $OUT_SO atomically ($(du -h "$OUT_SO" | awk '{print $1}'))" >&2
fi

if (( BUILD_TEST == 1 )); then
  echo "[build_glimmer_cuda] Compiling $OUT_TEST..." >&2
  "$NVCC" -O3 -std=c++17 \
    -I "$HERE" -I "$COMMON_DIR" "${ARCH_FLAGS[@]}" \
    "$ROOT_DIR/tests/glimmer/test_glimmer_parity.cu" \
    -L "$HERE" -L "$CUDA_LIB" \
    -Xlinker "-rpath,$HERE" -Xlinker "-rpath,$CUDA_LIB" \
    -lstrata_glimmer_cuda -lcuda -lcublas -lcublasLt -ldl -lz \
    -o "$OUT_TEST"
  echo "[build_glimmer_cuda] Built $OUT_TEST" >&2
fi
