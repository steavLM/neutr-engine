#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Install prebuilt NeuTR Engine release artifacts with strict SHA-256 verification.
#
# Runtime requirements:
#   - NVIDIA bundles (sm_120a, sm_89, sm_86, sm_121a): CUDA 13.0+ driver
#     (nvidia-smi CUDA Version >= 13.0 / Linux driver >= 580) and CUDA 13
#     runtime libraries (libcudart.so.13, libcublas.so.13, libcublasLt.so.13).
#   - AMD Strix Halo bundle (gfx1151): ROCm 7.1+ runtime libraries.
#
# Usage:
#   sh install.sh [--dry-run] [--version v1.4.0] [--prefix ~/.local] [--arch sm_120a]
#
# Environment overrides:
#   NEUTR_REPO     GitHub repository (default: steavLM/neutr-engine)
#   NEUTR_VERSION  Release tag or "latest" (default: v1.4.0)
#   NEUTR_PREFIX   Install prefix (default: $HOME/.local)
#   NEUTR_ARCH     Override backend target (sm_120a | sm_89 | sm_86 | sm_121a | gfx1151 | zig-only)
#   GH_TOKEN       Optional GitHub token (used when gh CLI is installed)
set -eu

REPO="${NEUTR_REPO:-steavLM/neutr-engine}"
VERSION="${NEUTR_VERSION:-v1.4.0}"
PREFIX="${NEUTR_PREFIX:-$HOME/.local}"
ARCH_OVERRIDE="${NEUTR_ARCH:-}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: install.sh [options]

Options:
  --version TAG     Release tag to install (default: v1.4.0, or "latest")
  --prefix DIR      Install prefix (default: $HOME/.local)
  --arch TARGET     Override backend target (sm_120a, sm_89, sm_86, sm_121a, gfx1151, zig-only)
  --repo OWNER/REPO GitHub repo (default: steavLM/neutr-engine)
  --dry-run         Print detected platform and asset without downloading
  -h, --help        Show this help

Runtime requirements:
  NVIDIA bundles (sm_120a, sm_89, sm_86, sm_121a) require CUDA 13.0+
  (nvidia-smi CUDA Version >= 13.0 / Linux driver >= 580, plus libcudart.so.13,
  libcublas.so.13, and libcublasLt.so.13). AMD gfx1151 requires ROCm 7.1+.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { echo "error: --version requires an argument" >&2; exit 2; }
      VERSION="$2"; shift 2 ;;
    --prefix)
      [ "$#" -ge 2 ] || { echo "error: --prefix requires an argument" >&2; exit 2; }
      PREFIX="$2"; shift 2 ;;
    --arch)
      [ "$#" -ge 2 ] || { echo "error: --arch requires an argument" >&2; exit 2; }
      ARCH_OVERRIDE="$2"; shift 2 ;;
    --repo)
      [ "$#" -ge 2 ] || { echo "error: --repo requires an argument" >&2; exit 2; }
      REPO="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

OS="$(uname -s)"
MACHINE="$(uname -m)"
if [ "$OS" != "Linux" ]; then
  echo "error: prebuilt release bundles currently support Linux only (detected: $OS)." >&2
  echo "Build from source or use the Makefile targets for other hosts." >&2
  exit 1
fi

case "$MACHINE" in
  x86_64|amd64) CPU_ARCH="x86_64" ;;
  aarch64|arm64) CPU_ARCH="aarch64" ;;
  *)
    echo "error: unsupported CPU architecture: $MACHINE" >&2
    exit 1 ;;
esac

resolve_version() {
  if [ "$VERSION" != "latest" ]; then
    return 0
  fi
  resolved=""
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    resolved="$(gh release view -R "$REPO" --json tagName -q .tagName 2>/dev/null || true)"
  fi
  if [ -z "$resolved" ]; then
    loc="$(curl -fsSI "https://github.com/${REPO}/releases/latest" 2>/dev/null \
      | awk 'tolower($1) == "location:" { sub(/\r$/, "", $2); print $2; exit }' || true)"
    case "$loc" in
      */releases/tag/*)
        resolved="${loc##*/releases/tag/}"
        resolved="${resolved%%\?*}"
        ;;
    esac
  fi
  if [ -z "$resolved" ]; then
    echo "error: could not resolve --version latest for ${REPO}; pass an explicit tag (e.g. --version v1.4.0)." >&2
    exit 1
  fi
  VERSION="$resolved"
}

detect_cuda_arch() {
  if [ -n "$ARCH_OVERRIDE" ]; then
    printf '%s\n' "$ARCH_OVERRIDE"
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk 'NR==1{gsub(/[[:space:]]/, ""); print}' || true)"
    case "$cap" in
      8.6*)  echo "sm_86"; return 0 ;;
      8.9*)  echo "sm_89"; return 0 ;;
      12.0*) echo "sm_120a"; return 0 ;;
      12.1*) echo "sm_121a"; return 0 ;;
      "")    ;;
      *)     echo "unsupported:${cap}"; return 0 ;;
    esac
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    if rocminfo 2>/dev/null | grep -q 'gfx1151'; then
      echo "gfx1151"; return 0
    fi
  elif command -v amd-smi >/dev/null 2>&1; then
    if amd-smi static 2>/dev/null | grep -qi 'gfx1151'; then
      echo "gfx1151"; return 0
    fi
  fi
  if [ "$CPU_ARCH" = "aarch64" ]; then
    echo "zig-only"
  else
    echo "no-gpu"
  fi
}

resolve_version
BACKEND="$(detect_cuda_arch)"
case "$CPU_ARCH:$BACKEND" in
  x86_64:sm_120a)   BUNDLE="neutr-${VERSION}-linux-x86_64-sm_120a" ;;
  x86_64:sm_89)     BUNDLE="neutr-${VERSION}-linux-x86_64-sm_89" ;;
  x86_64:sm_86)     BUNDLE="neutr-${VERSION}-linux-x86_64-sm_86" ;;
  x86_64:gfx1151)   BUNDLE="neutr-${VERSION}-linux-x86_64-gfx1151" ;;
  aarch64:sm_121a)  BUNDLE="neutr-${VERSION}-linux-aarch64-sm_121a" ;;
  aarch64:zig-only) BUNDLE="neutr-${VERSION}-linux-aarch64-zig" ;;
  x86_64:no-gpu|x86_64:unsupported:*)
    echo "error: no supported desktop GPU detected on x86_64 (detected: ${BACKEND})." >&2
    echo "Supported prebuilt x86_64 targets: sm_120a (RTX 5090), sm_89 (RTX 4090), sm_86 (RTX 3090), gfx1151 (AMD Strix Halo)." >&2
    echo "Override explicitly: sh install.sh --arch sm_120a|sm_89|sm_86|gfx1151" >&2
    exit 1 ;;
  *)
    echo "error: unsupported combo cpu=${CPU_ARCH} backend=${BACKEND}." >&2
    echo "Valid prebuilt targets: x86_64:sm_120a, x86_64:sm_89, x86_64:sm_86, x86_64:gfx1151, aarch64:sm_121a, aarch64:zig-only." >&2
    exit 1 ;;
esac

TARBALL="${BUNDLE}.tar.gz"
RUNTIME_REQ="none"
case "$BACKEND" in
  sm_120a|sm_89|sm_86|sm_121a)
    RUNTIME_REQ="CUDA 13.0+ driver & runtime (libcudart.so.13, libcublas.so.13, libcublasLt.so.13)" ;;
  gfx1151)
    RUNTIME_REQ="ROCm 7.1+ runtime" ;;
esac

echo "repo:     $REPO"
echo "version:  $VERSION"
echo "target:   ${CPU_ARCH} / ${BACKEND}"
echo "requires: ${RUNTIME_REQ}"
echo "asset:    $TARBALL"
echo "prefix:   $PREFIX"

has_shared_lib() {
  lib="$1"
  if command -v ldconfig >/dev/null 2>&1; then
    if ldconfig -p 2>/dev/null | grep -Fq "$lib"; then
      return 0
    fi
  fi
  for d in /usr/local/cuda/lib64 /usr/local/cuda-13/lib64 /usr/local/cuda-13.0/lib64 /usr/local/cuda-13.1/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu; do
    if [ -e "${d}/${lib}" ]; then
      return 0
    fi
  done
  if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    old_ifs="$IFS"
    IFS=":"
    set -f
    for d in $LD_LIBRARY_PATH; do
      if [ -n "$d" ] && [ -e "${d}/${lib}" ]; then
        set +f
        IFS="$old_ifs"
        return 0
      fi
    done
    set +f
    IFS="$old_ifs"
  fi
  return 1
}

check_cuda13_runtime() {
  case "$BACKEND" in
    sm_120a|sm_89|sm_86|sm_121a) ;;
    *) return 0 ;;
  esac

  if command -v nvidia-smi >/dev/null 2>&1; then
    drv_cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    drv_major="${drv_cuda%%.*}"
    if [ -n "$drv_major" ] && [ "$drv_major" -lt 13 ] 2>/dev/null; then
      echo "warning: detected NVIDIA driver CUDA Version ${drv_cuda}, but prebuilt ${BACKEND} libraries require CUDA 13.0+ (Linux driver >= 580)." >&2
      echo "warning: upgrade your NVIDIA driver to CUDA 13.0+, use the CUDA 13 Docker image, or build from source." >&2
    fi
  fi

  missing=""
  for lib in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
    if ! has_shared_lib "$lib"; then
      missing="${missing} ${lib}"
    fi
  done
  if [ -n "$missing" ]; then
    echo "warning: missing CUDA 13 runtime library(ies):${missing}" >&2
    echo "warning: prebuilt ${BACKEND} GPU libraries dynamically link CUDA 13.0 and will fail to load without them." >&2
    echo "warning: install the CUDA 13.0+ runtime toolkit (or add /usr/local/cuda-13.0/lib64 to LD_LIBRARY_PATH)." >&2
  fi
}

check_cuda13_runtime

if [ "$DRY_RUN" -eq 1 ]; then
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

download_asset() {
  asset="$1"
  out="$TMP_DIR/$asset"
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh release download "$VERSION" -R "$REPO" -p "$asset" -D "$TMP_DIR"
    return 0
  fi

  # Public release URLs redirect to third-party object storage; never attach
  # an Authorization header to curl redirects.
  url="https://github.com/${REPO}/releases/download/${VERSION}/${asset}"
  curl -fsSL -o "$out" "$url"
}

lookup_checksum() {
  awk -v f="$1" 'NF == 2 && ($2 == f || $2 == ("*" f)) { print $1 "  " f; found=1; exit } END { exit (found ? 0 : 1) }' \
    "$TMP_DIR/SHA256SUMS.txt"
}

echo "Downloading SHA256SUMS.txt..."
download_asset "SHA256SUMS.txt"

EXPECTED_LINE="$(lookup_checksum "$TARBALL" || true)"
if [ -z "$EXPECTED_LINE" ] && [ "$CPU_ARCH" = "aarch64" ] && [ "$BACKEND" = "sm_121a" ]; then
  FALLBACK_BUNDLE="neutr-${VERSION}-linux-aarch64-zig"
  FALLBACK_TARBALL="${FALLBACK_BUNDLE}.tar.gz"
  EXPECTED_LINE="$(lookup_checksum "$FALLBACK_TARBALL" || true)"
  if [ -n "$EXPECTED_LINE" ]; then
    echo "note: native ${TARBALL} is not present in release ${VERSION}; falling back to ${FALLBACK_TARBALL}." >&2
    echo "note: build native DGX Spark kernels locally with: make glimmer-cuda CUDA_ARCH=sm_121a" >&2
    BUNDLE="$FALLBACK_BUNDLE"
    TARBALL="$FALLBACK_TARBALL"
    BACKEND="zig-only"
  fi
fi

if [ -z "$EXPECTED_LINE" ]; then
  echo "error: ${TARBALL} not listed in SHA256SUMS.txt (fail-closed)." >&2
  exit 1
fi

echo "Downloading ${TARBALL}..."
download_asset "$TARBALL"

printf '%s\n' "$EXPECTED_LINE" > "$TMP_DIR/verify.sha256"
( cd "$TMP_DIR" && sha256sum -c verify.sha256 )

echo "Extracting into ${PREFIX}..."
tar -xzf "$TMP_DIR/$TARBALL" -C "$TMP_DIR"
mkdir -p "$PREFIX/bin"
cp "$TMP_DIR/$BUNDLE/bin/"* "$PREFIX/bin/"
chmod +x "$PREFIX/bin/"*

if [ -d "$TMP_DIR/$BUNDLE/lib" ]; then
  mkdir -p "$PREFIX/lib/neutr"
  cp "$TMP_DIR/$BUNDLE/lib/"*.so "$PREFIX/lib/neutr/"
  echo "Installed GPU libraries in ${PREFIX}/lib/neutr"
fi

if [ -d "$TMP_DIR/$BUNDLE/splines" ]; then
  mkdir -p "$PREFIX/share/neutr/splines"
  cp "$TMP_DIR/$BUNDLE/splines/"*.npz "$PREFIX/share/neutr/splines/"
  echo "Installed spline tables in ${PREFIX}/share/neutr/splines"
fi

echo "Installed binaries in ${PREFIX}/bin:"
ls -1 "$TMP_DIR/$BUNDLE/bin" | sed 's/^/  - /'

if [ "$BACKEND" = "zig-only" ]; then
  echo "note: installed aarch64 Zig binaries only (no native libstrata_*.so in this bundle)."
  echo "Build native DGX Spark kernels with: make glimmer-cuda CUDA_ARCH=sm_121a"
fi

case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) echo "note: add ${PREFIX}/bin to your PATH to invoke strata-openai-server directly." ;;
esac
