# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Multi-stage CUDA 13.0 image for NeuTR Engine (amd64 sm_120a / arm64 sm_121a).
# Build:
#   docker build --build-arg CUDA_ARCH=sm_120a -t neutr-engine:1.3.1 .
#   docker build --platform linux/arm64 --build-arg CUDA_ARCH=sm_121a -t neutr-engine:1.3.1-arm64 .
# Run:
#   docker run --gpus all -p 8085:8085 -v /path/to/models:/models:ro \
#     neutr-engine:1.3.1 --arch glimmer --model-dir /models/Muse-Glimmer-1.5-30B-NVFP4 ...

ARG CUDA_ARCH=sm_120a
ARG ZIG_CPU=
ARG ZIG_VERSION=0.14.1
ARG ZIG_SHA256_AMD64=24aeeec8af16c381934a6cd7d95c807a8cb2cf7df9fa40d359aa884195c4716c
ARG ZIG_SHA256_ARM64=f7a654acc967864f7a050ddacfaa778c7504a0eca8d2b678839c21eea47c992b

FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS builder
ARG TARGETARCH
ARG CUDA_ARCH
ARG ZIG_CPU
ARG ZIG_VERSION
ARG ZIG_SHA256_AMD64
ARG ZIG_SHA256_ARM64

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      binutils ca-certificates curl python3 xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    arch="${TARGETARCH:-$(uname -m)}"; \
    case "$arch" in \
      amd64|x86_64) zig_arch="x86_64"; zig_sha="${ZIG_SHA256_AMD64}" ;; \
      arm64|aarch64) zig_arch="aarch64"; zig_sha="${ZIG_SHA256_ARM64}" ;; \
      *) echo "Unsupported TARGETARCH: ${arch}" >&2; exit 1 ;; \
    esac; \
    tarball="zig-${zig_arch}-linux-${ZIG_VERSION}.tar.xz"; \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/${tarball}" -o "/tmp/${tarball}"; \
    echo "${zig_sha}  /tmp/${tarball}" | sha256sum -c -; \
    mkdir -p /opt/zig; \
    tar -xJf "/tmp/${tarball}" --strip-components=1 -C /opt/zig; \
    rm -f "/tmp/${tarball}"
ENV PATH="/opt/zig:${PATH}"

WORKDIR /src
COPY . .

RUN set -eu; \
    arch="${TARGETARCH:-$(uname -m)}"; \
    cpu="${ZIG_CPU}"; \
    if [ -z "$cpu" ]; then \
      case "$arch" in \
        amd64|x86_64) cpu="x86_64_v3" ;; \
        arm64|aarch64) cpu="baseline" ;; \
        *) echo "Unsupported TARGETARCH: ${arch}" >&2; exit 1 ;; \
      esac; \
    fi; \
    cd zig && zig build -Dcpu="${cpu}" -Doptimize=ReleaseFast
RUN STRATA_SPILL_AUDIT=strict ./engines/glimmer/build_glimmer_cuda.sh --arch "${CUDA_ARCH}"
RUN STRATA_CUDA_ARCH="${CUDA_ARCH}" STRATA_CABI_CHECK=strict \
    STRATA_SPILL_AUDIT=ratchet STRATA_SPILL_BASELINE="tools/spill_baselines/qwen_${CUDA_ARCH}.json" \
    ./engines/qwen/build_cuda.sh

FROM nvidia/cuda:13.0.3-runtime-ubuntu24.04 AS runtime

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin neutr

COPY --from=builder /src/zig/zig-out/bin/ /usr/local/bin/
COPY --from=builder /src/engines/glimmer/libstrata_glimmer_cuda.so /usr/local/lib/neutr/
COPY --from=builder /src/engines/qwen/libstrata_qwen38_cuda.so /usr/local/lib/neutr/
COPY --from=builder /src/splines/ /usr/local/share/neutr/splines/
RUN mkdir -p /usr/share/neutr && ln -s /usr/local/share/neutr/splines /usr/share/neutr/splines
COPY --from=builder /src/LICENSE /src/COMMERCIAL_LICENSE.md /src/THIRD_PARTY_NOTICES.md /usr/share/doc/neutr/

ENV LD_LIBRARY_PATH="/usr/local/lib/neutr"
ENV PORT=8085
EXPOSE 8085

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -sf "http://127.0.0.1:${PORT:-8085}/health" >/dev/null || exit 1

USER neutr
WORKDIR /home/neutr
ENTRYPOINT ["strata-openai-server"]
CMD ["--help"]
