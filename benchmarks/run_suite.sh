#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# One-command NeuTR Engine benchmark suite & JSON receipt emitter.
# Measures health, M=1 AR throughput, DFlash-2 decode throughput, prefill
# throughput, TTFT/TPOT p50, KV memory, unsafe_excess, and a needle sanity check.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

MODEL_DIR=""
OUT_PATH=""
PORT="8085"
PORT_SET=0
HOST="127.0.0.1"
NO_DFLASH=0
MEASURE_AR=0
MAX_CONTEXT="32768"
KV_MODE=""
TP=""
ARCH="glimmer"
SERVER_BIN=""
LIB_PATH=""
SPLINES_DIR=""
DFLASH2_DIR=""
MODEL_NAME=""
API_KEY_ENV=""
ATTACH=0
NO_LAUNCH=0
GEN_TOKENS="128"
PREFILL_TOKENS="1024"
RUNS="3"
STARTUP_TIMEOUT_S="300"

usage() {
  cat <<'EOF'
Usage: benchmarks/run_suite.sh --out <receipt.json> [options]

Options:
  --model-dir <path>      Model directory (required when launching a server)
  --out <path>            Output JSON receipt path (required)
  --port <port>           Server TCP port (default: 8085, or 8086 for non-full-vmm --kv-mode)
  --host <host>           Server bind/connect host (default: 127.0.0.1)
  --attach                Benchmark an already-running server (do not launch/stop)
  --no-launch             Alias for --attach
  --arch <glimmer|qwen>   Engine architecture when launching (default: glimmer)
  --server-bin <path>     Path to strata-openai-server binary
  --lib-path <path>       Path to libstrata_*_cuda.so
  --splines-dir <path>    Path to frozen splines directory
  --dflash2-dir <path>    Path to DFlash-2 assistant directory
  --model-name <name>     Override model name sent to /v1/chat/completions
  --no-dflash             Disable DFlash-2 (measures M=1 raw AR directly)
  --measure-ar            When launching with DFlash-2, run a separate --no-dflash pass
  --max-context <N>       Max KV context length when launching (default: 32768)
  --kv-mode <mode>        KV mode when launching (full-vmm, qsa, orbital-qsa, narmer-nope, kivi2, keepkv20)
  --tp <N>                Tensor-parallel degree when launching
  --api-key-env <VAR>     Env var name holding Bearer token (never logged)
  --gen-tokens <N>        Tokens to generate per decode run (default: 128)
  --prefill-tokens <N>    Approx prompt tokens for prefill test (default: 1024)
  --runs <N>              Number of timed runs for median p50 (default: 3)
  --startup-timeout <S>   Seconds to wait for /health on launch (default: 300)
  -h, --help              Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)        MODEL_DIR="$2"; shift 2 ;;
    --model-dir=*)      MODEL_DIR="${1#--model-dir=}"; shift ;;
    --out)              OUT_PATH="$2"; shift 2 ;;
    --out=*)            OUT_PATH="${1#--out=}"; shift ;;
    --port)             PORT="$2"; PORT_SET=1; shift 2 ;;
    --port=*)           PORT="${1#--port=}"; PORT_SET=1; shift ;;
    --host)             HOST="$2"; shift 2 ;;
    --host=*)           HOST="${1#--host=}"; shift ;;
    --attach)           ATTACH=1; shift ;;
    --no-launch)        NO_LAUNCH=1; shift ;;
    --arch)             ARCH="$2"; shift 2 ;;
    --arch=*)           ARCH="${1#--arch=}"; shift ;;
    --server-bin)       SERVER_BIN="$2"; shift 2 ;;
    --server-bin=*)     SERVER_BIN="${1#--server-bin=}"; shift ;;
    --lib-path)         LIB_PATH="$2"; shift 2 ;;
    --lib-path=*)       LIB_PATH="${1#--lib-path=}"; shift ;;
    --splines-dir)      SPLINES_DIR="$2"; shift 2 ;;
    --splines-dir=*)    SPLINES_DIR="${1#--splines-dir=}"; shift ;;
    --dflash2-dir)      DFLASH2_DIR="$2"; shift 2 ;;
    --dflash2-dir=*)    DFLASH2_DIR="${1#--dflash2-dir=}"; shift ;;
    --model-name)       MODEL_NAME="$2"; shift 2 ;;
    --model-name=*)     MODEL_NAME="${1#--model-name=}"; shift ;;
    --no-dflash)        NO_DFLASH=1; shift ;;
    --measure-ar)       MEASURE_AR=1; shift ;;
    --max-context)      MAX_CONTEXT="$2"; shift 2 ;;
    --max-context=*)    MAX_CONTEXT="${1#--max-context=}"; shift ;;
    --kv-mode)          KV_MODE="$2"; shift 2 ;;
    --kv-mode=*)        KV_MODE="${1#--kv-mode=}"; shift ;;
    --tp)               TP="$2"; shift 2 ;;
    --tp=*)             TP="${1#--tp=}"; shift ;;
    --api-key-env)      API_KEY_ENV="$2"; shift 2 ;;
    --api-key-env=*)    API_KEY_ENV="${1#--api-key-env=}"; shift ;;
    --gen-tokens)       GEN_TOKENS="$2"; shift 2 ;;
    --gen-tokens=*)     GEN_TOKENS="${1#--gen-tokens=}"; shift ;;
    --prefill-tokens)   PREFILL_TOKENS="$2"; shift 2 ;;
    --prefill-tokens=*) PREFILL_TOKENS="${1#--prefill-tokens=}"; shift ;;
    --runs)             RUNS="$2"; shift 2 ;;
    --runs=*)           RUNS="${1#--runs=}"; shift ;;
    --startup-timeout)  STARTUP_TIMEOUT_S="$2"; shift 2 ;;
    --startup-timeout=*) STARTUP_TIMEOUT_S="${1#--startup-timeout=}"; shift ;;
    -h|--help)          usage; exit 0 ;;
    *)
      echo "[run_suite] ERROR: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$OUT_PATH" ]]; then
  echo "[run_suite] ERROR: --out <receipt.json> is required" >&2
  usage >&2
  exit 2
fi

if [[ "$NO_LAUNCH" == "1" ]]; then
  ATTACH=1
fi

if [[ -n "$KV_MODE" && "$KV_MODE" != "full-vmm" && "$PORT_SET" == "0" ]]; then
  PORT="8086"
fi

for num_pair in "port:$PORT" "max-context:$MAX_CONTEXT" "gen-tokens:$GEN_TOKENS" "prefill-tokens:$PREFILL_TOKENS" "runs:$RUNS" "startup-timeout:$STARTUP_TIMEOUT_S"; do
  k="${num_pair%%:*}"
  v="${num_pair#*:}"
  if ! [[ "$v" =~ ^[0-9]+$ ]] || (( v <= 0 )); then
    echo "[run_suite] ERROR: invalid --${k} '${v}' (expected positive integer)" >&2
    exit 2
  fi
done
if [[ -n "$TP" ]] && { ! [[ "$TP" =~ ^[0-9]+$ ]] || (( TP <= 0 )); }; then
  echo "[run_suite] ERROR: invalid --tp '${TP}' (expected positive integer)" >&2
  exit 2
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[run_suite] ERROR: python3 is required" >&2
  exit 1
fi

# Auto-detect GPU without early-close pipes (avoid SIGPIPE under pipefail).
GPU_NAME="unknown"
GPU_VRAM_MIB=""
GPU_CC="unknown"
GPU_SM_ARCH="unknown"
GPU_DRIVER="unknown"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_CSV="$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits 2>/dev/null | awk 'NR==1{print}' || true)"
  if [[ -n "$GPU_CSV" ]]; then
    IFS=',' read -r raw_name raw_vram raw_cc raw_drv <<< "$GPU_CSV"
    GPU_NAME="$(printf '%s' "${raw_name:-unknown}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    GPU_VRAM_MIB="$(printf '%s' "${raw_vram:-}" | tr -d '[:space:]')"
    GPU_CC="$(printf '%s' "${raw_cc:-unknown}" | tr -d '[:space:]')"
    GPU_DRIVER="$(printf '%s' "${raw_drv:-unknown}" | tr -d '[:space:]')"
    case "$GPU_CC" in
      12.1) GPU_SM_ARCH="sm_121a" ;;
      12.0) GPU_SM_ARCH="sm_120a" ;;
      8.9)  GPU_SM_ARCH="sm_89" ;;
      8.6)  GPU_SM_ARCH="sm_86" ;;
      *)    GPU_SM_ARCH="unknown" ;;
    esac
  fi
fi

GIT_COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BASE_URL="http://${HOST}:${PORT}"
TMP_DIR="$(mktemp -d)"
LAUNCHED_PID=""
SERVER_LOG="$TMP_DIR/server.log"

stop_server() {
  if [[ -n "$LAUNCHED_PID" ]] && kill -0 "$LAUNCHED_PID" 2>/dev/null; then
    kill "$LAUNCHED_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$LAUNCHED_PID" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$LAUNCHED_PID" 2>/dev/null; then
      kill -9 "$LAUNCHED_PID" 2>/dev/null || true
    fi
    wait "$LAUNCHED_PID" 2>/dev/null || true
  fi
  LAUNCHED_PID=""
}

cleanup() {
  stop_server
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

resolve_server_bin() {
  if [[ -n "$SERVER_BIN" ]]; then
    return 0
  fi
  if [[ -x "$REPO_ROOT/zig/zig-out/bin/strata-openai-server" ]]; then
    SERVER_BIN="$REPO_ROOT/zig/zig-out/bin/strata-openai-server"
  elif command -v strata-openai-server >/dev/null 2>&1; then
    SERVER_BIN="$(command -v strata-openai-server)"
  else
    echo "[run_suite] ERROR: strata-openai-server not found; pass --server-bin or build zig/" >&2
    exit 1
  fi
}

resolve_lib_path() {
  if [[ -n "$LIB_PATH" ]]; then
    return 0
  fi
  if [[ "$ARCH" == "glimmer" && -f "$REPO_ROOT/engines/glimmer/libstrata_glimmer_cuda.so" ]]; then
    LIB_PATH="$REPO_ROOT/engines/glimmer/libstrata_glimmer_cuda.so"
  elif [[ "$ARCH" == "qwen" && -f "$REPO_ROOT/engines/qwen/libstrata_qwen38_cuda.so" ]]; then
    LIB_PATH="$REPO_ROOT/engines/qwen/libstrata_qwen38_cuda.so"
  fi
}

start_server() {
  local extra_no_df="$1"
  resolve_server_bin
  resolve_lib_path
  if [[ -z "$MODEL_DIR" ]]; then
    echo "[run_suite] ERROR: --model-dir is required when launching a server (or pass --attach)" >&2
    exit 2
  fi
  local cmd=("$SERVER_BIN" --arch "$ARCH" --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-context "$MAX_CONTEXT")
  if [[ -n "$LIB_PATH" ]]; then
    cmd+=(--lib-path "$LIB_PATH")
  fi
  if [[ -n "$SPLINES_DIR" ]]; then
    cmd+=(--splines-dir "$SPLINES_DIR")
  elif [[ -d "$REPO_ROOT/splines" ]]; then
    cmd+=(--splines-dir "$REPO_ROOT/splines")
  fi
  if [[ "$extra_no_df" == "1" ]]; then
    cmd+=(--no-dflash)
  elif [[ -n "$DFLASH2_DIR" ]]; then
    cmd+=(--dflash2-dir "$DFLASH2_DIR")
  fi
  if [[ -n "$KV_MODE" ]]; then
    cmd+=(--kv-mode "$KV_MODE")
    if [[ "$KV_MODE" != "full-vmm" ]]; then
      cmd+=(--hyperdrive superluminal)
    fi
  fi
  if [[ -n "$TP" ]]; then
    cmd+=(--tp "$TP")
  fi
  if [[ -n "$API_KEY_ENV" ]]; then
    cmd+=(--api-key-file "$TMP_DIR/api_key")
    python3 - "$API_KEY_ENV" "$TMP_DIR/api_key" <<'PY'
import os, sys
val = os.environ.get(sys.argv[1], "")
if not val:
    sys.stderr.write(f"[run_suite] ERROR: env var {sys.argv[1]} is empty\n")
    sys.exit(2)
with open(sys.argv[2], "w", encoding="utf-8") as fh:
    fh.write(val + "\n")
os.chmod(sys.argv[2], 0o600)
PY
  fi
  echo "[run_suite] Launching server (arch=${ARCH}, port=${PORT}, max_context=${MAX_CONTEXT}, no_dflash=${extra_no_df})..." >&2
  "${cmd[@]}" >"$SERVER_LOG" 2>&1 &
  LAUNCHED_PID="$!"

  local deadline=$(( $(date +%s) + STARTUP_TIMEOUT_S ))
  while true; do
    if ! kill -0 "$LAUNCHED_PID" 2>/dev/null; then
      echo "[run_suite] ERROR: server exited during startup; tail of log:" >&2
      tail -n 30 "$SERVER_LOG" >&2 || true
      exit 1
    fi
    if python3 - "$BASE_URL/health" "$API_KEY_ENV" <<'PY'
import os, sys, urllib.request
req = urllib.request.Request(sys.argv[1])
key_env = sys.argv[2]
if key_env and os.environ.get(key_env):
    req.add_header("Authorization", "Bearer " + os.environ[key_env])
try:
    with urllib.request.urlopen(req, timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
    then
      break
    fi
    if (( $(date +%s) >= deadline )); then
      echo "[run_suite] ERROR: timed out waiting for $BASE_URL/health after ${STARTUP_TIMEOUT_S}s" >&2
      tail -n 30 "$SERVER_LOG" >&2 || true
      exit 1
    fi
    sleep 1
  done
}

run_probe() {
  local mode="$1"
  local out_json="$2"
  python3 - "$BASE_URL" "$mode" "$out_json" "$MODEL_NAME" "$API_KEY_ENV" "$GEN_TOKENS" "$PREFILL_TOKENS" "$RUNS" "$MAX_CONTEXT" <<'PY'
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

base_url = sys.argv[1].rstrip("/")
mode = sys.argv[2]
out_path = sys.argv[3]
model_override = sys.argv[4]
api_key_env = sys.argv[5]
gen_tokens = int(sys.argv[6])
prefill_tokens = int(sys.argv[7])
n_runs = int(sys.argv[8])
max_ctx_cfg = int(sys.argv[9])

def auth_headers():
    h = {"Content-Type": "application/json"}
    if api_key_env:
        tok = os.environ.get(api_key_env, "")
        if tok:
            h["Authorization"] = "Bearer " + tok
    return h

def get_health():
    req = urllib.request.Request(base_url + "/health", headers=auth_headers())
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))

def stream_chat(model, messages, max_tokens, timeout_s=300):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base_url + "/v1/chat/completions", data=data, headers=auth_headers(), method="POST")
    t0 = time.perf_counter()
    first_tok_t = None
    last_tok_t = None
    token_times = []
    text_parts = []
    usage = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now
                    token_times.append(now)
                    text_parts.append(piece)
                    chunks += 1
    t_end = time.perf_counter()
    if first_tok_t is None:
        first_tok_t = t_end
        last_tok_t = t_end
    comp_toks = None
    prompt_toks = None
    if isinstance(usage, dict):
        ct = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        if isinstance(ct, (int, float)) and ct > 0:
            comp_toks = int(ct)
        if isinstance(pt, (int, float)) and pt > 0:
            prompt_toks = int(pt)
    if comp_toks is None:
        comp_toks = chunks
    ttft_ms = (first_tok_t - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    decode_s = max(1e-6, (last_tok_t - first_tok_t))
    tok_s = (comp_toks - 1) / decode_s if comp_toks > 1 else (comp_toks / max(1e-6, t_end - t0))
    tpot_ms = (decode_s * 1000.0 / (comp_toks - 1)) if comp_toks > 1 else None
    return {
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "total_ms": round(total_ms, 3),
        "completion_tokens": comp_toks,
        "prompt_tokens": prompt_toks,
        "usage_reported": usage is not None,
        "tok_s": round(tok_s, 3),
        "text": "".join(text_parts),
    }

health_pre = get_health()
model = model_override or health_pre.get("model") or "muse-glimmer-1.5-30b-neutr"

decode_prompt = (
    "Write a clear, structured technical explanation of how tiled matrix multiplication "
    "uses shared memory and register blocking to reduce DRAM bandwidth pressure."
)
# Warmup request (captures CUDA graphs / warms caches).
_ = stream_chat(model, [{"role": "user", "content": "Say OK."}], max_tokens=16)

decode_runs = []
for _ in range(n_runs):
    r = stream_chat(model, [{"role": "user", "content": decode_prompt}], max_tokens=gen_tokens)
    decode_runs.append({k: v for k, v in r.items() if k != "text"})

med_tok_s = round(statistics.median([r["tok_s"] for r in decode_runs]), 3)
med_ttft = round(statistics.median([r["ttft_ms"] for r in decode_runs]), 3)
tpot_vals = [r["tpot_ms"] for r in decode_runs if r["tpot_ms"] is not None]
med_tpot = round(statistics.median(tpot_vals), 3) if tpot_vals else None

result = {
    "mode": mode,
    "model": model,
    "health_pre": health_pre,
    "decode_tok_s": med_tok_s,
    "ttft_p50_ms": med_ttft,
    "tpot_p50_ms": med_tpot,
    "decode_runs": decode_runs,
}

if mode in ("main", "ar_only"):
    filler_unit = "The river basin geology records seasonal sediment deposits across layered limestone ridges. "
    target_ctx = min(prefill_tokens, max(256, max_ctx_cfg // 2))
    # Rough ~16 tokens per sentence.
    reps = max(8, target_ctx // 16)
    long_text = (filler_unit * reps) + "\nReply with the single word READY."
    pf = stream_chat(model, [{"role": "user", "content": long_text}], max_tokens=4)
    p_toks = pf["prompt_tokens"] if pf["prompt_tokens"] is not None else int(len(long_text.split()) * 1.33)
    pf_s = max(1e-6, pf["ttft_ms"] / 1000.0)
    result["prefill_tok_s"] = round(p_toks / pf_s, 3)
    result["prefill_run"] = {
        "prompt_tokens": p_toks,
        "prompt_tokens_exact": pf["prompt_tokens"] is not None,
        "ttft_ms": pf["ttft_ms"],
    }

    needle_key = "NEUTR-NEEDLE-7492"
    n_reps = max(6, min(64, max_ctx_cfg // 64))
    half = n_reps // 2
    needle_prompt = (
        (filler_unit * half)
        + f" Important archival record: the verification passkey is {needle_key}. "
        + (filler_unit * (n_reps - half))
        + "\nWhat is the verification passkey stated above? Reply with the exact passkey only."
    )
    nd = stream_chat(model, [{"role": "user", "content": needle_prompt}], max_tokens=48)
    result["needle_check"] = {
        "expected": needle_key,
        "pass": needle_key in nd["text"],
        "response_snippet": nd["text"].strip()[:120],
    }

result["health_post"] = get_health()
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(result, fh, indent=2, sort_keys=True)
PY
}

AR_JSON="$TMP_DIR/ar.json"
MAIN_JSON="$TMP_DIR/main.json"

if [[ "$ATTACH" == "1" ]]; then
  echo "[run_suite] Attaching to running server at $BASE_URL..." >&2
  run_probe "main" "$MAIN_JSON"
else
  if [[ "$NO_DFLASH" == "1" ]]; then
    start_server "1"
    run_probe "ar_only" "$AR_JSON"
    cp "$AR_JSON" "$MAIN_JSON"
    stop_server
  else
    if [[ "$MEASURE_AR" == "1" ]]; then
      start_server "1"
      run_probe "ar_only" "$AR_JSON"
      stop_server
    fi
    start_server "0"
    run_probe "main" "$MAIN_JSON"
    stop_server
  fi
fi

mkdir -p "$(dirname "$OUT_PATH")"
python3 - "$MAIN_JSON" "$AR_JSON" "$OUT_PATH" "$GIT_COMMIT" "$GPU_NAME" "$GPU_VRAM_MIB" "$GPU_CC" "$GPU_SM_ARCH" "$GPU_DRIVER" "$ARCH" "$MAX_CONTEXT" "$KV_MODE" "$TP" "$NO_DFLASH" "$GEN_TOKENS" "$PREFILL_TOKENS" "$RUNS" <<'PY'
import datetime
import json
import os
import sys

(
    main_path, ar_path, out_path, git_commit, gpu_name, gpu_vram, gpu_cc,
    gpu_sm, gpu_driver, arch, max_ctx, kv_mode, tp, no_dflash, gen_tokens,
    prefill_tokens, n_runs
) = sys.argv[1:]

main_d = json.load(open(main_path, encoding="utf-8"))
ar_d = json.load(open(ar_path, encoding="utf-8")) if os.path.isfile(ar_path) else None

health_pre = main_d.get("health_pre") or {}
health_post = main_d.get("health_post") or {}
df_enabled = bool(health_pre.get("dflash2_enabled", no_dflash != "1"))

m1_ar_tok_s = ar_d["decode_tok_s"] if ar_d else (main_d["decode_tok_s"] if not df_enabled else None)
df2_tok_s = main_d["decode_tok_s"] if df_enabled else None

kv_mib = health_post.get("kv_mib")
if kv_mib is None:
    kv_mib = health_pre.get("kv_mib")
unsafe_excess = health_post.get("unsafe_excess_total")
if unsafe_excess is None:
    unsafe_excess = health_pre.get("unsafe_excess_total")

receipt = {
    "schema_version": 1,
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "git_commit": git_commit,
    "gpu": {
        "name": gpu_name,
        "vram_total_mib": float(gpu_vram) if gpu_vram else None,
        "compute_cap": gpu_cc,
        "sm_arch": gpu_sm,
        "driver_version": gpu_driver,
    },
    "config": {
        "arch": arch,
        "model": main_d.get("model"),
        "max_context": int(max_ctx),
        "kv_mode": kv_mode or None,
        "tp": int(tp) if tp else 1,
        "dflash2_enabled": df_enabled,
        "gen_tokens": int(gen_tokens),
        "prefill_tokens": int(prefill_tokens),
        "runs": int(n_runs),
    },
    "m1_ar_tok_s": m1_ar_tok_s,
    "df2_tok_s": df2_tok_s,
    "prefill_tok_s": main_d.get("prefill_tok_s"),
    "ttft_p50_ms": main_d.get("ttft_p50_ms"),
    "tpot_p50_ms": main_d.get("tpot_p50_ms"),
    "kv_mib": kv_mib,
    "unsafe_excess": unsafe_excess,
    "needle_check": main_d.get("needle_check"),
    "health_pre": health_pre,
    "health_post": health_post,
    "runs": {
        "main": main_d.get("decode_runs"),
        "ar": ar_d.get("decode_runs") if ar_d else None,
        "prefill": main_d.get("prefill_run"),
    },
}

with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(receipt, fh, indent=2, sort_keys=True)
    fh.write("\n")

print(
    f"[run_suite] receipt={out_path} gpu={gpu_name} ({gpu_sm}) "
    f"m1_ar_tok_s={m1_ar_tok_s} df2_tok_s={df2_tok_s} "
    f"prefill_tok_s={receipt['prefill_tok_s']} ttft_p50_ms={receipt['ttft_p50_ms']} "
    f"tpot_p50_ms={receipt['tpot_p50_ms']} kv_mib={kv_mib} "
    f"unsafe_excess={unsafe_excess} needle={receipt['needle_check']['pass'] if receipt['needle_check'] else None}"
)
PY
