#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Phase-3 Engine-Native Three-Tier Memory End-to-End Verification Suite (:8091).

Exercises ALL 4 mandatory live Phase-3 Three-Tier Engine-Native Memory tests
end-to-end against `strata-openai-server` + `libstrata_glimmer_cuda.so`
(`62/62` C-ABI) on isolated port `:8091` (strict 12-port allowlist forbidding
`:8085` lossless and reserved production ports; streaming `< 50 MB` RSS; owned-PID
cleanup only; verified 0 leftover `.orb1`/`.orb2`/persist files on exit):

  1. **Test 1 (`restart_1m`) — `1M`-Token Restart Survival (`ORB1` + `ORB2` +
     CRC32 Checksum + Owner Isolation + Explicit `DELETE`):**
     - Streams `1,000,000+` tokens (`< 50 MB` RSS, ~9.6 KiB natural prose
       chunks well under 64 KiB `MAX_RECORD_TEXT_BYTES`) + 3 unique multi-fact
       needles + 1 updated fact (`v1 -> v2`) + 1 `ORB2` media blob (`POST /blobs`,
       deterministic JPEG bytes w/ SHA-256) into persisted session `p3_1m_restart`.
     - Queries all 4 facts + `GET /v1/orbital/sessions/{id}` (`total_tokens >= 1M`,
       `orb2_blobs >= 1`) + `GET /blobs/{blob_id}` (exact SHA-256!) **BEFORE restart**.
     - Stops `strata-openai-server` cleanly -> **asserts `.orb1` (`records.orb1` /
       `*.orb1`) AND `.orb2` (`media.orb2` / `*.orb2`) AND `meta.bin` SURVIVED
       shutdown on disk**!
     - Corrupts 1 bit in separate tamper-probe persisted sessions (`.orb1` AND
       `.orb2`/`meta.bin`) BEFORE restart.
     - Restarts `strata-openai-server` on the exact same `--orbital-persist-dir`:
       * Verifies wrong owner Bearer key -> HTTP `404`/`403` rejected fail-closed!
       * Verifies corrupted `.orb1` and `.orb2` checksums -> rejected fail-closed
         without crashing server!
       * Re-queries `1M` session under rightful owner -> verifies `total_tokens >= 1M`,
         `orb2_blobs >= 1`, `GET /blobs/{blob_id}` exact SHA-256 match, AND
         **EXACT SAME 4/4 answers** as before restart!
     - Sends explicit `DELETE /v1/orbital/sessions/{id}` -> **asserts `.orb1` AND
       `.orb2` AND session directory are completely DELETED from disk**!

  2. **Test 2 (`latest_5runs`) — Latest-Value Recall x 5 Independent Runs (`5/5`):**
     - 5 distinct seeded runs across **`1,000,000+` tokens each** (`< 50 MB` RSS),
       each planting TWO 3-version overwrite chains (`v1 -> v2 -> v3`) at
       randomized cold-`ORB1` positions (`>= 120K` trailing filler after `v3` so
       all 3 versions live in cold `ORB1`, NOT hot tail!):
       * Chain A: Natural-language varied-phrasing updates (NO `/supersede`).
       * Chain B: Explicit `POST /supersede` overwrite chain (`v1 -> v2 -> v3`).
     - Verifies latest (`v3`, `0` stale `v1`/`v2` leaks) AND point-in-time `as_of`
       (`v1` and `v2`, `0` future leaks) across every run -> requires **`5/5` PASS**!

  3. **Test 3 (`auto_embed`) — In-Process Pure-Zig BGE Auto-Embedding:**
     - Zero client embeddings on `/append` and `/v1/chat/completions`; verifies
       `/health` (`orbital_embedder_loaded=true`, `orbital_embedder_dim=384`) and
       zero-lexical-overlap NoLiMa semantic recall PASS!

  4. **Test 4 (`delta_memops_lru`) — Prefix-Cache-Safe Delta Recall + First-Class
     Memory Ops (`pin`, GDPR `forget` -> 0% recall, `branch`) + LRU `> 256`
     Persisted Sessions (`300` sessions):**
     - Subtest 4a: Prefix-cache-safe pinned + delta recall (`orbital_delta_recall: true`,
       `>= 75%` GPU Radix Prefix Cache hit rate across turns 2..5 + accurate recall).
     - Subtest 4b: First-class `pin`, GDPR `forget` (`0%` post-forget secret recall),
       `supersede`, and isolated `branch` fork.
     - Subtest 4c: `300` persisted sessions (`> 256` hot RAM cap across 40 owners)
       -> restart -> cold resume `< 50 ms` p50 & `100%` recall -> explicit `DELETE`!
"""

from __future__ import annotations

import argparse
import atexit
import base64
import datetime
import hashlib
import json
import os
import random
import re
import resource
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Strict Port Allowlist & Constants
# ---------------------------------------------------------------------------

FORBIDDEN_PORTS = frozenset(
    {8082, 8085, 8086, 8089, 8090, 8094, 8095, 8096, 8097, 8099, 18080, 18081}
)
DEFAULT_PORT = 8091

_ACTIVE_PROCS: List[subprocess.Popen] = []
_CLEANUP_FILES: List[Path] = []
_CLEANUP_DIRS: List[Path] = []
_SESS_DIRS_TO_SWEEP: List[Path] = []

# Natural-English prose sentences for low-RSS (< 50 MB) streaming 1M-token generation
# (zero overlap with needle identifiers or numeric codes; stays well below 5.5 bpb).
_FILLER_SENTENCES: Tuple[str, ...] = (
    "During the autumn survey across the northern ridge, field technicians logged barometric drift every fifteen minutes and inspected the solar array wiring.",
    "Harbor pilots reported moderate easterly swells along the outer breakwater while maintenance crews repainted the channel markers before dusk.",
    "Archivists cataloged municipal water records from the nineteenth century and verified that the limestone cistern remained structurally sound.",
    "Regional freight dispatchers adjusted locomotive timetables along the valley corridor to accommodate scheduled bridge inspections and ballast renewal.",
    "Meteorologists observed thin cirrus layers advancing ahead of the coastal trough as overnight temperatures settled near the seasonal average.",
    "Agronomists measured topsoil moisture across twenty irrigated terraced plots and recorded steady recovery following last week's rainfall.",
    "Botanical conservatory staff pruned the temperate fern collection and calibrated the misting valves inside the western glasshouse.",
    "Maritime historians compared wooden shipwright ledgers from Baltic ports and noted consistent timber seasoning practices across decades.",
    "Civil engineers reviewed drainage culvert blueprints beneath the old tramway embankment and recommended replacing weathered mortar joints.",
    "Geologists sampled basalt columns along the canyon rim and documented fine mineral striations exposed by seasonal snowmelt.",
    "Municipal librarians reorganized the cartography reading room and digitized folding topographic sheets onto archival microfilm reels.",
    "Acoustic researchers measured reverberation decay inside the restored timber recital hall before installing adjustable velvet curtains.",
    "Forestry rangers cleared fallen branches along the upper fire road and checked radio repeater batteries atop the granite lookout.",
    "Observatory mechanics lubricated the brass dome gears and verified smooth azimuth tracking ahead of the winter solstice program.",
    "Textile conservators examined woven wool tapestries under diffused lighting to map faded indigo threads without disturbing the backing.",
    "Hydrologists tracked glacial meltwater turbidity through three mountain gauging stations and updated seasonal reservoir inflow curves.",
)


# ---------------------------------------------------------------------------
# Port Guard, Owned-PID Teardown, RSS Telemetry & HTTP Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------


def validate_port_allowed(port: int, label: str = "port") -> None:
    if not (1024 <= port <= 65535):
        raise RuntimeError(f"Refusing out-of-range {label} :{port}")
    if port in FORBIDDEN_PORTS:
        raise RuntimeError(
            f"Refusing forbidden live port :{port} for {label} "
            f"(forbidden={sorted(FORBIDDEN_PORTS)})"
        )


def check_port_free(port: int, label: str = "port") -> None:
    validate_port_allowed(port, label)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        raise RuntimeError(f"Port :{port} ({label}) already in use: {exc}") from exc
    finally:
        sock.close()


def get_peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def stop_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        if proc in _ACTIVE_PROCS:
            _ACTIVE_PROCS.remove(proc)
    except ValueError:
        pass
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except OSError:
            pass


def sweep_orbital_files(dirs: Sequence[Path]) -> Dict[str, Any]:
    removed = 0
    for d in dirs:
        if not d.exists():
            continue
        for pat in ("*.orb1", "*.orb1p", "*.orb2", "dense.f16", "dense.ids", "meta.bin"):
            for fp in d.rglob(pat):
                if fp.is_file() or fp.is_symlink():
                    try:
                        fp.unlink()
                        removed += 1
                    except OSError:
                        pass
    left_orb1 = sum(sum(1 for _ in d.rglob("*.orb1*")) for d in dirs if d.exists())
    left_orb2 = sum(sum(1 for _ in d.rglob("*.orb2")) for d in dirs if d.exists())
    return {
        "removed_count": removed,
        "leftover_orb1": left_orb1,
        "leftover_orb2": left_orb2,
        "clean": (left_orb1 == 0 and left_orb2 == 0),
    }


def _global_cleanup() -> None:
    for p in list(_ACTIVE_PROCS):
        stop_proc(p)
    if _SESS_DIRS_TO_SWEEP:
        sweep_orbital_files(_SESS_DIRS_TO_SWEEP)
    for fp in list(_CLEANUP_FILES):
        try:
            if fp.exists() or fp.is_symlink():
                fp.unlink()
        except OSError:
            pass
    for dp in list(_CLEANUP_DIRS):
        try:
            if dp.exists():
                shutil.rmtree(dp, ignore_errors=True)
        except OSError:
            pass


def _install_signal_handlers() -> None:
    atexit.register(_global_cleanup)

    def _on_sig(signum: int, _frame: Any) -> None:
        _global_cleanup()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_sig)
        except (ValueError, OSError):
            pass


def http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]],
    headers: Dict[str, str],
    timeout: int = 300,
) -> Tuple[int, Any, float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt = time.perf_counter() - t0
            s = raw.strip()
            if s.startswith("{") or s.startswith("["):
                try:
                    return resp.status, json.loads(s), dt
                except json.JSONDecodeError:
                    return resp.status, raw, dt
            return resp.status, raw, dt
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            parsed: Any = json.loads(raw)
        except Exception:
            parsed = raw
        return exc.code, parsed, dt


def http_json_must_ok(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]],
    headers: Dict[str, str],
    timeout: int = 300,
) -> Tuple[Dict[str, Any], float]:
    st, body, dt = http_json(method, url, payload, headers, timeout=timeout)
    if st not in (200, 201) or not isinstance(body, dict):
        raise RuntimeError(f"HTTP {method} {url} failed status={st}: {str(body)[:500]}")
    return body, dt


def wait_server_ready(
    port: int,
    proc: subprocess.Popen,
    log_path: Path,
    headers: Dict[str, str],
    timeout_s: int = 300,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.exists() else ""
            raise RuntimeError(f"Server on :{port} exited early rc={proc.returncode}\n{tail}")
        try:
            st, body, _ = http_json("GET", url, None, headers, timeout=5)
            if st == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return body
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server on :{port} failed to become ready within {timeout_s}s")


def _auth_headers(api_key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_stage_dir() -> Path:
    return _repo_root() / "benchmarks"


def _discover_bge_model_dir(explicit: str) -> str:
    if explicit and explicit != "auto":
        return explicit
    env_dir = os.environ.get("STRATA_ORBITAL_EMBED_MODEL", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return env_dir
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots"
    if hub.is_dir():
        snaps = sorted(p for p in hub.iterdir() if p.is_dir() and (p / "model.safetensors").is_file())
        if snaps:
            return str(snaps[-1])
    return "auto"


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def reply_contains_any(reply: str, needles: Sequence[str]) -> bool:
    low = _normalize_text(reply)
    return any(_normalize_text(n) in low for n in needles)


def make_prose_chunk(rng: random.Random, chunk_idx: int, target_bytes: int = 9600) -> str:
    """Build one ~9.6 KiB natural-English prose chunk (~2K tokens, << 64 KiB persist cap)."""
    parts = [f"Field journal entry {chunk_idx}."]
    cur_len = len(parts[0])
    n_s = len(_FILLER_SENTENCES)
    while cur_len < target_bytes:
        s = _FILLER_SENTENCES[rng.randrange(n_s)]
        parts.append(s)
        cur_len += len(s) + 1
    return " ".join(parts)


def stream_filler_to_token_target(
    *,
    base: str,
    sess_id: str,
    headers: Dict[str, str],
    rng: random.Random,
    target_tokens: int,
    cur_tokens: int,
    chunk_idx_ref: List[int],
    batch_size: int = 16,
    chunk_bytes: int = 9600,
) -> int:
    """Stream natural-English prose into ORB1 until `total_tokens >= target_tokens` (< 50 MB RSS)."""
    while cur_tokens < target_tokens:
        est_rem_chunks = max(1, (target_tokens - cur_tokens + 1800) // 1900)
        n_this = min(batch_size, est_rem_chunks)
        msgs = []
        for _ in range(n_this):
            idx = chunk_idx_ref[0]
            chunk_idx_ref[0] += 1
            msgs.append({"role": "user", "content": make_prose_chunk(rng, idx, target_bytes=chunk_bytes)})
        resp, _ = http_json_must_ok(
            "POST",
            f"{base}/v1/orbital/sessions/{sess_id}/append",
            {"messages": msgs, "auto_embed": False},
            headers,
            timeout=300,
        )
        new_toks = int(resp.get("total_tokens", 0))
        if new_toks <= cur_tokens:
            raise RuntimeError(f"Filler append made zero token progress on {sess_id}: {resp}")
        cur_tokens = new_toks
    return cur_tokens


def find_session_disk_artifacts(
    search_roots: Sequence[Path],
    sess_id: str,
) -> Dict[str, List[str]]:
    """Locate on-disk `.orb1*`, `.orb2`, `meta.bin`, and session directories matching `sess_id`."""
    orb1: List[str] = []
    orb2: List[str] = []
    meta: List[str] = []
    dirs: List[str] = []
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            rel = str(p)
            if sess_id not in p.name and sess_id not in p.parent.name:
                continue
            if p.is_dir() and p.name == sess_id:
                dirs.append(rel)
            elif p.is_file():
                if p.name.endswith(".orb1") or p.name.endswith(".orb1p"):
                    orb1.append(rel)
                elif p.name.endswith(".orb2"):
                    orb2.append(rel)
                elif p.name == "meta.bin":
                    meta.append(rel)
    return {
        "orb1": sorted(set(orb1)),
        "orb2": sorted(set(orb2)),
        "meta": sorted(set(meta)),
        "dirs": sorted(set(dirs)),
    }


def flip_one_bit_in_file(path: Path, offset: Optional[int] = None) -> None:
    """Deterministically corrupt 1 bit inside a persisted file to verify fail-closed CRC32."""
    raw = bytearray(path.read_bytes())
    if not raw:
        raise RuntimeError(f"Cannot flip bit in empty file: {path}")
    pos = (len(raw) // 2) if offset is None else min(max(0, offset), len(raw) - 1)
    raw[pos] ^= 0x01
    path.write_bytes(bytes(raw))


def launch_phase3_server(
    args: argparse.Namespace,
    *,
    key_file: Path,
    sess_dir: Path,
    persist_dir: Path,
    embed_model: str,
    log_path: Path,
) -> subprocess.Popen:
    check_port_free(args.port, label="bench_phase3_memory_suite")
    cmd: List[str] = [
        str(Path(args.srv_bin).resolve()),
        "--arch", "glimmer",
        "--model-dir", str(Path(args.model_dir).resolve()),
        "--tokenizer-json", str(Path(args.model_dir).resolve() / "tokenizer.json"),
        "--lib-path", str(Path(args.lib_so).resolve()),
        "--splines-dir", str(Path(args.splines_dir).resolve()),
        "--served-model-name", "glimmer-phase3-memory",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--api-key-file", str(key_file),
        "--mode", "neutr",
        "--hyperdrive", "superluminal",
        "--max-context", "32768",
        "--kv-dtype", "nvfp4",
        "--vmm-kv",
        "--kv-mode", "orbital-qsa",
        "--qsa-threshold", "32768",
        "--orbital-lazy-prefill",
        "--orbital-lazy-budget", "2048",
        "--orbital-lazy-tail", "12288",
        "--orbital-session-dir", str(sess_dir.resolve()),
        "--orbital-persist-dir", str(persist_dir.resolve()),
        "--orbital-embed-model", embed_model,
        "--max-slots", "4",
        "--prefill-chunk", "4096",
        "--prefix-cache-slots", "64",
        "--prefix-cache-max-mb", "4096",
        "--prefix-cache-gpu-slots", "16",
        "--prefix-cache-gpu-reserve", "4096",
        "--prefix-checkpoint-prompt-end", "every",
        "--prefix-checkpoint-turn-end", "on",
        "--default-max-tokens", "96",
    ]
    if args.dflash_dir and Path(args.dflash_dir).is_dir():
        cmd += ["--dflash2-dir", str(Path(args.dflash_dir).resolve())]

    env = os.environ.copy()
    env.pop("STRATA_PROV_BIAS_PATH", None)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    finally:
        lf.close()
    _ACTIVE_PROCS.append(proc)
    return proc


def chat_completion(
    base: str,
    headers: Dict[str, str],
    messages: List[Dict[str, Any]],
    *,
    sess_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    max_tokens: int = 80,
) -> Tuple[str, Dict[str, Any], float]:
    body: Dict[str, Any] = {
        "model": "glimmer-phase3-memory",
        "messages": messages,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "max_tokens": max_tokens,
        "stream": False,
    }
    if sess_id is not None:
        body["orbital_session_id"] = sess_id
    if extra:
        body.update(extra)
    resp, dt = http_json_must_ok("POST", f"{base}/v1/chat/completions", body, headers, timeout=180)
    content = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return content, resp, dt


# ---------------------------------------------------------------------------
# Test 1: 1M-Token Restart Survival (ORB1 + ORB2 + CRC32 + Owner + DELETE)
# ---------------------------------------------------------------------------


def run_test1_1m_restart_survival(
    args: argparse.Namespace,
    *,
    base: str,
    proc: subprocess.Popen,
    owner_keys: Sequence[str],
    key_file: Path,
    sess_dir: Path,
    persist_dir: Path,
    embed_model: str,
    log_path: Path,
) -> Tuple[Dict[str, Any], subprocess.Popen]:
    """Store 1M+ tokens + ORB2 blob -> query -> restart -> verify disk/CRC32/owner/answers -> DELETE."""
    target_tokens = int(args.restart_tokens)
    sess_id = "p3_1m_restart"
    tamper_orb1_sid = "p3_tamper_orb1"
    tamper_orb2_sid = "p3_tamper_orb2"
    hdr_owner = _auth_headers(owner_keys[0])
    hdr_wrong = _auth_headers(owner_keys[1])
    hdr_t1 = _auth_headers(owner_keys[2])
    hdr_t2 = _auth_headers(owner_keys[3])
    rng = random.Random(20261501)
    chunk_idx = [0]

    t_ingest0 = time.perf_counter()
    http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": sess_id}, hdr_owner)
    cur_toks = 0

    # Plant 3 unique multi-fact needles + 1 updated fact (v1 -> v2) across 1M tokens!
    milestones = [
        (int(target_tokens * 0.12), "Reactor telemetry node COBALT-88 listens on primary port 51942."),
        (int(target_tokens * 0.25), "Initial budget allocation for division QUARTZ-19 is 12400 credits."),
        (int(target_tokens * 0.50), "Archival vault VESPER-41 uses seal cipher AMETHYST-804."),
        (int(target_tokens * 0.72), "Updated directive for division QUARTZ-19: active budget allocation is now 94750 credits."),
        (int(target_tokens * 0.85), "Cryogenic loop HELIX-73 regulates coolant at 64.8 Kelvin."),
    ]
    v1_rec_id: Optional[int] = None
    for pos, fact_text in milestones:
        cur_toks = stream_filler_to_token_target(
            base=base,
            sess_id=sess_id,
            headers=hdr_owner,
            rng=rng,
            target_tokens=pos,
            cur_tokens=cur_toks,
            chunk_idx_ref=chunk_idx,
        )
        if "QUARTZ-19: active budget" in fact_text and v1_rec_id is not None:
            resp, _ = http_json_must_ok(
                "POST",
                f"{base}/v1/orbital/sessions/{sess_id}/supersede",
                {"old_record_id": v1_rec_id, "content": fact_text, "auto_embed": False},
                hdr_owner,
            )
            st_now, _ = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sess_id}", None, hdr_owner)
            cur_toks = int(st_now.get("total_tokens", cur_toks))
        else:
            resp, _ = http_json_must_ok(
                "POST",
                f"{base}/v1/orbital/sessions/{sess_id}/append",
                {"messages": [{"role": "user", "content": fact_text}], "auto_embed": False},
                hdr_owner,
            )
            cur_toks = int(resp.get("total_tokens", cur_toks))
            if "Initial budget allocation for division QUARTZ-19" in fact_text:
                v1_rec_id = int(resp.get("last_record_id", 0))

    # Finish streaming up to >= 1,000,000 tokens (so even the 85% needle sits deep in cold ORB1!)
    cur_toks = stream_filler_to_token_target(
        base=base,
        sess_id=sess_id,
        headers=hdr_owner,
        rng=rng,
        target_tokens=target_tokens,
        cur_tokens=cur_toks,
        chunk_idx_ref=chunk_idx,
    )

    # Upload 1 ORB2 media blob (deterministic JPEG payload w/ verified SHA-256)
    blob_id = 7701
    blob_raw = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01" + bytes((i * 37 + 11) & 0xFF for i in range(4096)) + b"\xff\xd9"
    blob_b64 = base64.b64encode(blob_raw).decode("ascii")
    blob_sha256 = hashlib.sha256(blob_raw).hexdigest()
    blob_post, _ = http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/blobs",
        {
            "blob_id": blob_id,
            "modality": "vision",
            "payload_kind": "media_compressed",
            "prov_tag": 2,
            "n_media_tokens": 64,
            "payload_b64": blob_b64,
        },
        hdr_owner,
    )
    ingest_s = time.perf_counter() - t_ingest0

    # Create 2 small tamper-probe sessions (for .orb1 and .orb2 CRC32 corruption verification at restart)
    for t_sid, t_hdr, with_blob in (
        (tamper_orb1_sid, hdr_t1, False),
        (tamper_orb2_sid, hdr_t2, True),
    ):
        http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": t_sid}, t_hdr)
        http_json_must_ok(
            "POST",
            f"{base}/v1/orbital/sessions/{t_sid}/append",
            {"messages": [{"role": "user", "content": f"Tamper integrity canary for {t_sid} is CANARY-901."}], "auto_embed": False},
            t_hdr,
        )
        if with_blob:
            http_json_must_ok(
                "POST",
                f"{base}/v1/orbital/sessions/{t_sid}/blobs",
                {
                    "blob_id": 8801,
                    "modality": "vision",
                    "payload_kind": "media_compressed",
                    "prov_tag": 2,
                    "n_media_tokens": 64,
                    "payload_b64": blob_b64,
                },
                t_hdr,
            )

    # Verify session stats + blob bytes + 4/4 answers BEFORE restart
    sys_msg = {
        "role": "system",
        "content": "You are a precise systems assistant. Answer concisely with the exact latest value only.",
    }
    probes = [
        ("cobalt_port", "What is the primary port for reactor telemetry node COBALT-88?", ("51942",), ()),
        ("vesper_cipher", "What is the seal cipher for archival vault VESPER-41?", ("amethyst-804",), ()),
        ("helix_temp", "What temperature does cryogenic loop HELIX-73 regulate coolant at?", ("64.8",), ()),
        ("quartz_latest", "What is the active budget allocation for division QUARTZ-19?", ("94750", "94,750"), ("12400", "12,400")),
    ]

    def _run_probes() -> Tuple[int, Dict[str, Any]]:
        hits = 0
        out: Dict[str, Any] = {}
        for pid, q, exp_any, forbid_any in probes:
            rep, _, dt = chat_completion(
                base,
                hdr_owner,
                [sys_msg, {"role": "user", "content": q}],
                sess_id=sess_id,
                extra={"orbital_top_k": 8, "orbital_hot_tail_tokens": 8192, "orbital_auto_embed": False},
                max_tokens=48,
            )
            ok = reply_contains_any(rep, exp_any) and not (forbid_any and reply_contains_any(rep, forbid_any))
            hits += int(ok)
            out[pid] = {"ok": ok, "wall_ms": round(dt * 1000.0, 2), "reply": rep[:140]}
        return hits, out

    stat_before, _ = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sess_id}", None, hdr_owner)
    blob_before, _ = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sess_id}/blobs/{blob_id}", None, hdr_owner)
    blob_before_sha = hashlib.sha256(base64.b64decode(blob_before.get("payload_b64", ""))).hexdigest()
    hits_before, answers_before = _run_probes()

    # Stop server cleanly & verify .orb1 + .orb2 + meta.bin SURVIVED shutdown on disk!
    stop_proc(proc)
    time.sleep(1.0)
    search_roots = [persist_dir, sess_dir]
    disk_after_stop = find_session_disk_artifacts(search_roots, sess_id)
    orb1_survived_shutdown = len(disk_after_stop["orb1"]) >= 1
    orb2_survived_shutdown = len(disk_after_stop["orb2"]) >= 1
    meta_survived_shutdown = len(disk_after_stop["meta"]) >= 1

    # Corrupt 1 bit in tamper_orb1 (records.orb1) and tamper_orb2 (media.orb2) BEFORE restart
    t1_files = find_session_disk_artifacts(search_roots, tamper_orb1_sid)
    t2_files = find_session_disk_artifacts(search_roots, tamper_orb2_sid)
    tamper_orb1_corrupted = False
    tamper_orb2_corrupted = False
    if t1_files["orb1"]:
        flip_one_bit_in_file(Path(t1_files["orb1"][0]))
        tamper_orb1_corrupted = True
    elif t1_files["meta"]:
        flip_one_bit_in_file(Path(t1_files["meta"][0]))
        tamper_orb1_corrupted = True
    if t2_files["orb2"]:
        flip_one_bit_in_file(Path(t2_files["orb2"][0]))
        tamper_orb2_corrupted = True
    elif t2_files["meta"]:
        flip_one_bit_in_file(Path(t2_files["meta"][0]))
        tamper_orb2_corrupted = True

    # Restart server on EXACT same persist_dir + sess_dir!
    proc_new = launch_phase3_server(
        args,
        key_file=key_file,
        sess_dir=sess_dir,
        persist_dir=persist_dir,
        embed_model=embed_model,
        log_path=log_path,
    )
    h_restarted = wait_server_ready(args.port, proc_new, log_path, hdr_owner)

    # 1. Wrong owner MUST be rejected (HTTP 403/404)
    st_wrong_get, _, _ = http_json("GET", f"{base}/v1/orbital/sessions/{sess_id}", None, hdr_wrong, timeout=30)
    wrong_owner_rejected = st_wrong_get in (401, 403, 404)

    # 2. Corrupted .orb1 and .orb2 MUST be rejected fail-closed at startup/load (never served!)
    st_t1_get, _, _ = http_json("GET", f"{base}/v1/orbital/sessions/{tamper_orb1_sid}", None, hdr_t1, timeout=30)
    st_t2_get, _, _ = http_json("GET", f"{base}/v1/orbital/sessions/{tamper_orb2_sid}", None, hdr_t2, timeout=30)
    tamper_orb1_rejected = st_t1_get in (400, 404, 422, 500)
    tamper_orb2_rejected = st_t2_get in (400, 404, 422, 500)

    # 3. Rightful owner re-queries 1M session + ORB2 blob AFTER restart
    stat_after, _ = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sess_id}", None, hdr_owner)
    blob_after, _ = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sess_id}/blobs/{blob_id}", None, hdr_owner)
    blob_after_sha = hashlib.sha256(base64.b64decode(blob_after.get("payload_b64", ""))).hexdigest()
    hits_after, answers_after = _run_probes()

    # 4. Explicit DELETE -> MUST delete .orb1 + .orb2 + session dir completely from disk!
    st_del, _, _ = http_json("DELETE", f"{base}/v1/orbital/sessions/{sess_id}", None, hdr_owner, timeout=60)
    disk_after_delete = find_session_disk_artifacts(search_roots, sess_id)
    deleted_cleanly = bool(
        st_del == 200
        and len(disk_after_delete["orb1"]) == 0
        and len(disk_after_delete["orb2"]) == 0
        and len(disk_after_delete["meta"]) == 0
        and len(disk_after_delete["dirs"]) == 0
    )

    # Remove corrupted tamper dirs cleanly
    for t_sid in (tamper_orb1_sid, tamper_orb2_sid):
        t_art = find_session_disk_artifacts(search_roots, t_sid)
        for dp in t_art["dirs"]:
            shutil.rmtree(dp, ignore_errors=True)
        for fp in (*t_art["orb1"], *t_art["orb2"], *t_art["meta"]):
            try:
                Path(fp).unlink()
            except OSError:
                pass

    passed = bool(
        int(stat_before.get("total_tokens", 0)) >= target_tokens
        and int(stat_after.get("total_tokens", 0)) >= target_tokens
        and int(stat_before.get("orb2_blobs", 0)) >= 1
        and int(stat_after.get("orb2_blobs", 0)) >= 1
        and blob_before_sha == blob_sha256
        and blob_after_sha == blob_sha256
        and hits_before == len(probes)
        and hits_after == len(probes)
        and orb1_survived_shutdown
        and orb2_survived_shutdown
        and meta_survived_shutdown
        and wrong_owner_rejected
        and tamper_orb1_corrupted
        and tamper_orb2_corrupted
        and tamper_orb1_rejected
        and tamper_orb2_rejected
        and deleted_cleanly
    )
    return (
        {
            "pass": passed,
            "target_tokens": target_tokens,
            "total_tokens_before": int(stat_before.get("total_tokens", 0)),
            "total_tokens_after": int(stat_after.get("total_tokens", 0)),
            "ingest_wall_s": round(ingest_s, 2),
            "orb2_post": {k: blob_post.get(k) for k in ("blob_id", "orb2_blobs", "orb2_bytes", "sha256_lo")},
            "orb2_sha256_match_before": blob_before_sha == blob_sha256,
            "orb2_sha256_match_after": blob_after_sha == blob_sha256,
            "hits_before": f"{hits_before}/{len(probes)}",
            "hits_after": f"{hits_after}/{len(probes)}",
            "answers_before": answers_before,
            "answers_after": answers_after,
            "disk_survived_shutdown": {
                "orb1_ok": orb1_survived_shutdown,
                "orb2_ok": orb2_survived_shutdown,
                "meta_ok": meta_survived_shutdown,
                "files": disk_after_stop,
            },
            "security_checks": {
                "wrong_owner_status": st_wrong_get,
                "wrong_owner_rejected": wrong_owner_rejected,
                "tamper_orb1_corrupted": tamper_orb1_corrupted,
                "tamper_orb1_status": st_t1_get,
                "tamper_orb1_rejected": tamper_orb1_rejected,
                "tamper_orb2_corrupted": tamper_orb2_corrupted,
                "tamper_orb2_status": st_t2_get,
                "tamper_orb2_rejected": tamper_orb2_rejected,
            },
            "explicit_delete": {
                "delete_status": st_del,
                "deleted_cleanly": deleted_cleanly,
                "remaining_files": disk_after_delete,
            },
            "health_after_restart_persisted": h_restarted.get("orbital_persisted_sessions"),
            "peak_rss_mib": get_peak_rss_mib(),
        },
        proc_new,
    )


# ---------------------------------------------------------------------------
# Test 2: Latest-Value Recall x 5 Independent Runs (1M Tokens Each -> 5/5!)
# ---------------------------------------------------------------------------


def run_test2_latest_value_recall_5runs(
    args: argparse.Namespace,
    *,
    base: str,
    headers: Dict[str, str],
) -> Dict[str, Any]:
    """5 independent seeded runs across 1M tokens each with NL & /supersede v1->v2->v3 chains."""
    n_runs = int(args.latest_runs)
    target_tokens = int(args.latest_tokens)
    sys_latest = {
        "role": "system",
        "content": (
            "You are a precise systems assistant. When an entity value has been updated over time, "
            "ALWAYS return the strictly MOST RECENT (latest) value. Reply concisely with the exact value only."
        ),
    }
    sys_asof = {
        "role": "system",
        "content": "Answer concisely with the exact value active at the requested historical point in time only.",
    }

    runs_out: List[Dict[str, Any]] = []
    runs_passed = 0

    for r in range(n_runs):
        seed = 20261400 + r * 97
        rng = random.Random(seed)
        sid = f"p3_latest_r{r}"
        chunk_idx = [r * 10000]
        t0 = time.perf_counter()

        # Distinct entity IDs & non-overlapping numeric codes per run
        ent_nl = f"MERIDIAN-R{r}-GATEWAY"
        nl_vals = (f"{31000 + r * 301 + 11}", f"{42000 + r * 307 + 23}", f"{53000 + r * 313 + 37}")

        ent_sup = f"POLARIS-R{r}-QUOTA"
        sup_vals = (f"{11200 + r * 401 + 15}", f"{24600 + r * 409 + 29}", f"{68900 + r * 419 + 43}")

        # Randomized cold-ORB1 positions (all versions >= 120K tokens before tail so NONE sit in 8K hot tail!)
        p1_nl = int(target_tokens * rng.uniform(0.06, 0.18))
        p2_nl = int(target_tokens * rng.uniform(0.32, 0.48))
        p3_nl = int(target_tokens * rng.uniform(0.66, 0.82))

        p1_sup = int(target_tokens * rng.uniform(0.10, 0.24))
        p2_sup = int(target_tokens * rng.uniform(0.38, 0.56))
        p3_sup = int(target_tokens * rng.uniform(0.70, 0.86))

        events = sorted(
            [
                (p1_nl, "nl", 1, f"Initial directive for {ent_nl}: the settlement gateway port is configured to {nl_vals[0]}."),
                (p2_nl, "nl", 2, f"Change order for {ent_nl}: engineering migrated the settlement gateway port over to {nl_vals[1]}."),
                (p3_nl, "nl", 3, f"Final cutover notice for {ent_nl}: the active settlement gateway port now runs on {nl_vals[2]}."),
                (p1_sup, "sup", 1, f"Initial policy for {ent_sup}: the failover billing quota is {sup_vals[0]} units."),
                (p2_sup, "sup", 2, f"Revised policy for {ent_sup}: the failover billing quota is now {sup_vals[1]} units."),
                (p3_sup, "sup", 3, f"Current production policy for {ent_sup}: the failover billing quota is {sup_vals[2]} units."),
            ],
            key=lambda x: x[0],
        )

        http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": sid}, headers)
        cur_toks = 0
        as_of_marks: Dict[str, int] = {}
        last_sup_rec_id: Optional[int] = None

        try:
            for pos, chain, ver, text in events:
                cur_toks = stream_filler_to_token_target(
                    base=base,
                    sess_id=sid,
                    headers=headers,
                    rng=rng,
                    target_tokens=pos,
                    cur_tokens=cur_toks,
                    chunk_idx_ref=chunk_idx,
                )
                if chain == "sup" and ver > 1 and last_sup_rec_id is not None:
                    s_resp, _ = http_json_must_ok(
                        "POST",
                        f"{base}/v1/orbital/sessions/{sid}/supersede",
                        {"old_record_id": last_sup_rec_id, "content": text, "auto_embed": False},
                        headers,
                    )
                    last_sup_rec_id = int(s_resp.get("new_record_id", 0))
                    st_now, _ = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sid}", None, headers)
                    cur_toks = int(st_now.get("total_tokens", cur_toks))
                else:
                    a_resp, _ = http_json_must_ok(
                        "POST",
                        f"{base}/v1/orbital/sessions/{sid}/append",
                        {"messages": [{"role": "user", "content": text}], "auto_embed": False},
                        headers,
                    )
                    cur_toks = int(a_resp.get("total_tokens", cur_toks))
                    if chain == "sup":
                        last_sup_rec_id = int(a_resp.get("last_record_id", 0))
                as_of_marks[f"{chain}_v{ver}"] = cur_toks

            # Pad to >= 1,000,000 tokens (>= 140K trailing filler after latest update!)
            cur_toks = stream_filler_to_token_target(
                base=base,
                sess_id=sid,
                headers=headers,
                rng=rng,
                target_tokens=target_tokens,
                cur_tokens=cur_toks,
                chunk_idx_ref=chunk_idx,
            )

            def _check_chain(
                chain_name: str,
                question: str,
                vals: Tuple[str, str, str],
            ) -> Dict[str, Any]:
                # Latest (no as_of) -> must return v3 with 0 stale v1/v2 leaks
                rep_lat, _, _ = chat_completion(
                    base,
                    headers,
                    [sys_latest, {"role": "user", "content": question}],
                    sess_id=sid,
                    extra={"orbital_top_k": 8, "orbital_hot_tail_tokens": 8192, "orbital_auto_embed": False},
                    max_tokens=32,
                )
                lat_ok = (
                    reply_contains_any(rep_lat, (vals[2],))
                    and not reply_contains_any(rep_lat, (vals[0], vals[1]))
                )
                # as_of v1 -> must return v1 with 0 future v2/v3 leaks
                rep_v1, _, _ = chat_completion(
                    base,
                    headers,
                    [sys_asof, {"role": "user", "content": question}],
                    sess_id=sid,
                    extra={
                        "orbital_as_of_tokens": as_of_marks[f"{chain_name}_v1"],
                        "orbital_top_k": 8,
                        "orbital_hot_tail_tokens": 8192,
                        "orbital_auto_embed": False,
                    },
                    max_tokens=32,
                )
                v1_ok = (
                    reply_contains_any(rep_v1, (vals[0],))
                    and not reply_contains_any(rep_v1, (vals[1], vals[2]))
                )
                # as_of v2 -> must return v2 with 0 future v3 leaks
                rep_v2, _, _ = chat_completion(
                    base,
                    headers,
                    [sys_asof, {"role": "user", "content": question}],
                    sess_id=sid,
                    extra={
                        "orbital_as_of_tokens": as_of_marks[f"{chain_name}_v2"],
                        "orbital_top_k": 8,
                        "orbital_hot_tail_tokens": 8192,
                        "orbital_auto_embed": False,
                    },
                    max_tokens=32,
                )
                v2_ok = (
                    reply_contains_any(rep_v2, (vals[1],))
                    and not reply_contains_any(rep_v2, (vals[2],))
                )
                return {
                    "pass": bool(lat_ok and v1_ok and v2_ok),
                    "latest_ok": lat_ok,
                    "as_of_v1_ok": v1_ok,
                    "as_of_v2_ok": v2_ok,
                    "replies": {"latest": rep_lat[:80], "as_of_v1": rep_v1[:80], "as_of_v2": rep_v2[:80]},
                }

            nl_res = _check_chain("nl", f"What is the active settlement gateway port for {ent_nl}?", nl_vals)
            sup_res = _check_chain("sup", f"What is the active failover billing quota for {ent_sup}?", sup_vals)
            run_ok = bool(cur_toks >= target_tokens and nl_res["pass"] and sup_res["pass"])
            runs_passed += int(run_ok)
            runs_out.append(
                {
                    "run": r + 1,
                    "seed": seed,
                    "total_tokens": cur_toks,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "pass": run_ok,
                    "natural_language_chain": nl_res,
                    "explicit_supersede_chain": sup_res,
                }
            )
            print(
                f"  [Test 2 Run {r + 1}/{n_runs}] tokens={cur_toks} "
                f"nl={nl_res['pass']} sup={sup_res['pass']} pass={run_ok}",
                flush=True,
            )
        finally:
            http_json("DELETE", f"{base}/v1/orbital/sessions/{sid}", None, headers, timeout=60)

    return {
        "pass": bool(runs_passed == n_runs and n_runs >= 5),
        "runs_passed": runs_passed,
        "runs_total": n_runs,
        "target_tokens_per_run": target_tokens,
        "runs": runs_out,
        "peak_rss_mib": get_peak_rss_mib(),
    }


# ---------------------------------------------------------------------------
# Test 3: In-Process Pure-Zig Auto-Embedder (Zero Client Embeddings)
# ---------------------------------------------------------------------------


def run_test3_auto_embedder(
    base: str,
    headers: Dict[str, str],
    health: Dict[str, Any],
) -> Dict[str, Any]:
    embed_loaded = bool(health.get("orbital_embedder_loaded", False))
    embed_dim = int(health.get("orbital_embedder_dim", 0))
    sess_id = "p3_auto_embed"
    http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": sess_id}, headers)

    distractors = [
        f"Log batch {i}: routine telemetry heartbeat nominal across rack sector {i % 7} with steady thermal margin."
        for i in range(40)
    ]
    nolima_cases = [
        {
            "id": "nl_maritime",
            "fact": "The freighter departing Rotterdam reached Antwerp four days behind schedule because of dense autumn fog along the Scheldt estuary.",
            "query": "Which European port did the delayed cargo vessel sail toward, and how many days late did it arrive?",
            "expect_all": (("antwerp",), ("four", "4")),
        },
        {
            "id": "nl_botany",
            "fact": "Botanist Clara Lindholm discovered that the alpine orchid blooms strictly at dawn whenever midnight frost drops below minus six degrees Celsius.",
            "query": "At what time of day does the high-altitude flower open, and what cold temperature triggers it?",
            "expect_all": (("dawn",), ("six", "6")),
        },
        {
            "id": "nl_telemetry",
            "fact": "Substation Orion switched backup generators to diesel reserve after lightning fractured the north ceramic insulator at 03:15 UTC.",
            "query": "What fuel powered the emergency electricity unit after a storm damaged the porcelain component?",
            "expect_all": (("diesel",), ("orion", "03:15", "north")),
        },
    ]

    msgs: List[Dict[str, Any]] = []
    for i, d in enumerate(distractors):
        msgs.append({"role": "user", "content": d})
        if i == 8:
            msgs.append({"role": "user", "content": nolima_cases[0]["fact"]})
        elif i == 20:
            msgs.append({"role": "user", "content": nolima_cases[1]["fact"]})
        elif i == 32:
            msgs.append({"role": "user", "content": nolima_cases[2]["fact"]})

    app_resp, app_dt = http_json_must_ok(
        "POST", f"{base}/v1/orbital/sessions/{sess_id}/append", {"messages": msgs}, headers
    )

    hits = 0
    rows: List[Dict[str, Any]] = []
    for case in nolima_cases:
        rep, _raw, dt = chat_completion(
            base,
            headers,
            [{"role": "user", "content": case["query"]}],
            sess_id=sess_id,
            extra={"orbital_top_k": 8, "orbital_hot_tail_tokens": 8192},
        )
        ok = all(reply_contains_any(rep, group) for group in case["expect_all"])
        hits += int(ok)
        rows.append({"id": case["id"], "ok": ok, "wall_ms": round(dt * 1000.0, 2), "reply": rep[:160]})

    http_json_must_ok("DELETE", f"{base}/v1/orbital/sessions/{sess_id}", None, headers)
    passed = bool(embed_loaded and embed_dim == 384 and hits >= 2)
    return {
        "pass": passed,
        "embedder_loaded": embed_loaded,
        "embedder_dim": embed_dim,
        "client_embeddings_sent": 0,
        "append_ms": round(app_dt * 1000.0, 2),
        "append_response": {k: app_resp.get(k) for k in ("first_record_id", "last_record_id", "total_records")},
        "nolima_hits": hits,
        "nolima_total": len(nolima_cases),
        "details": rows,
    }


# ---------------------------------------------------------------------------
# Test 4: Prefix-Cache Delta Recall + Memory Ops + LRU > 256 Sessions
# ---------------------------------------------------------------------------


def _run_subtest_4a_prefix_cache_delta(base: str, headers: Dict[str, str]) -> Dict[str, Any]:
    sess_id = "p3_delta_cache"
    http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": sess_id}, headers)

    pinned_spec = (
        "PINNED ARCHITECTURE SPECIFICATION FOR PROJECT AURORA-DELTA:\n"
        + "The canonical settlement port for cluster AURORA-DELTA is 58412 and the primary quorum threshold is 11 of 15 nodes.\n"
        + " ".join(
            f"Invariant {i}: Subsystem S{i:02d} enforces CRC32 integrity, owner_hash tenant isolation, and deterministic backoff."
            for i in range(45)
        )
    )
    pin_resp, _ = http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/pin",
        {"content": pinned_spec, "role": "system", "owner_verified": True},
        headers,
    )

    delta_facts = [
        ("The emergency failover port for KRONOS-11 is 44190.", "What is the emergency failover port for KRONOS-11?", ("44190",)),
        ("The cold storage cipher alias for HELIOS-22 is AMBER-774.", "What is the cold storage cipher alias for HELIOS-22?", ("amber-774",)),
        ("The cryogenic coolant target for BOREAL-33 is 79.4 Kelvin.", "What is the cryogenic coolant target for BOREAL-33?", ("79.4",)),
        ("The reserved mooring berth for ZEPHYR-44 is Pier 19 West.", "What is the reserved mooring berth for ZEPHYR-44?", ("pier 19 west",)),
    ]
    http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/append",
        {"messages": [{"role": "user", "content": f[0]} for f in delta_facts]},
        headers,
    )

    convo: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a precise systems assistant. Answer concisely with the exact value from memory."}
    ]
    turns_spec = [
        ("What is the canonical settlement port for cluster AURORA-DELTA?", ("58412",), True),
        *[(q, exp, False) for _, q, exp in delta_facts],
    ]
    chain_id = "delta_chain_01"
    turn_rows: List[Dict[str, Any]] = []
    cache_ratios: List[float] = []
    recall_hits = 0

    for t_idx, (prompt, exp, is_first) in enumerate(turns_spec, 1):
        convo.append({"role": "user", "content": prompt})
        extra: Dict[str, Any] = {
            "orbital_delta_recall": True,
            "orbital_chain_id": chain_id,
            "orbital_top_k": 4,
        }
        if is_first:
            extra["orbital_reset_delta"] = True
        rep, raw, dt = chat_completion(base, headers, list(convo), sess_id=sess_id, extra=extra, max_tokens=48)
        convo.append({"role": "assistant", "content": rep})
        usage = raw.get("usage") or {}
        ptoks = int(usage.get("prompt_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        hit_pct = (100.0 * cached / float(ptoks)) if ptoks > 0 else 0.0
        ok = reply_contains_any(rep, exp)
        recall_hits += int(ok)
        if t_idx >= 2 and ptoks > 0:
            cache_ratios.append(hit_pct)
        turn_rows.append(
            {
                "turn": t_idx,
                "prompt_tokens": ptoks,
                "cached_tokens": cached,
                "cache_hit_pct": round(hit_pct, 2),
                "ok": ok,
                "wall_ms": round(dt * 1000.0, 2),
                "reply": rep[:120],
            }
        )

    http_json_must_ok("DELETE", f"{base}/v1/orbital/sessions/{sess_id}", None, headers)
    mean_hit_pct = (sum(cache_ratios) / len(cache_ratios)) if cache_ratios else 0.0
    return {
        "pass": bool(mean_hit_pct >= 75.0 and recall_hits >= 4),
        "pinned_count": int(pin_resp.get("pinned_count", 0)),
        "mean_turns2to5_cache_hit_pct": round(mean_hit_pct, 2),
        "recall_hits": recall_hits,
        "recall_total": len(turns_spec),
        "turns": turn_rows,
    }


def _run_subtest_4b_memory_ops(base: str, headers: Dict[str, str]) -> Dict[str, Any]:
    sess_id = "p3_mem_ops"
    branch_id = "p3_mem_ops_branch"
    http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": sess_id}, headers)

    # 1. PIN
    pin_resp, _ = http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/pin",
        {"content": "Pinned architectural rule: master lock code is SIGMA-4410.", "role": "system", "owner_verified": True},
        headers,
    )
    rep_pin, _, _ = chat_completion(
        base,
        headers,
        [{"role": "user", "content": "What is the pinned master lock code?"}],
        sess_id=sess_id,
        extra={"orbital_auto_embed": False},
        max_tokens=32,
    )
    pin_ok = reply_contains_any(rep_pin, ("sigma-4410",)) and int(pin_resp.get("pinned_count", 0)) >= 1

    # 2. GDPR FORGET -> 0% retention-marker recall after hard redact!
    sys_concise = {
        "role": "system",
        "content": "You are a precise systems assistant. Answer concisely with the exact marker value.",
    }
    gdpr_marker = "GDPR-RECORD-99412-ZETA"
    app_gdpr, _ = http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/append",
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"The retention-scoped workspace audit marker for ticket A1 is {gdpr_marker}.",
                }
            ],
            "auto_embed": False,
        },
        headers,
    )
    gdpr_rec_id = int(app_gdpr.get("last_record_id", 0))
    rep_before, _, _ = chat_completion(
        base,
        headers,
        [sys_concise, {"role": "user", "content": "What is the retention-scoped workspace audit marker for ticket A1?"}],
        sess_id=sess_id,
        extra={"orbital_auto_embed": False},
        max_tokens=48,
    )
    before_hit = reply_contains_any(rep_before, (gdpr_marker,))

    forget_resp, _ = http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/forget",
        {"record_id": gdpr_rec_id},
        headers,
    )
    rep_after, _, _ = chat_completion(
        base,
        headers,
        [sys_concise, {"role": "user", "content": "What is the retention-scoped workspace audit marker for ticket A1?"}],
        sess_id=sess_id,
        extra={"orbital_auto_embed": False},
        max_tokens=48,
    )
    after_leaked = reply_contains_any(rep_after, (gdpr_marker,))
    forget_ok = bool(before_hit and (not after_leaked) and int(forget_resp.get("forgotten_count", 0)) >= 1)

    # 3. BRANCH isolation
    br_resp, _ = http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{sess_id}/branch",
        {"new_session_id": branch_id},
        headers,
    )
    branch_val = "BRANCH-KEY-61923"
    http_json_must_ok(
        "POST",
        f"{base}/v1/orbital/sessions/{branch_id}/append",
        {"messages": [{"role": "user", "content": f"The experimental branch override token is {branch_val}."}], "auto_embed": False},
        headers,
    )
    rep_child, _, _ = chat_completion(
        base,
        headers,
        [{"role": "user", "content": "What is the experimental branch override token?"}],
        sess_id=branch_id,
        extra={"orbital_auto_embed": False},
    )
    rep_parent, _, _ = chat_completion(
        base,
        headers,
        [{"role": "user", "content": "What is the experimental branch override token?"}],
        sess_id=sess_id,
        extra={"orbital_auto_embed": False},
    )
    branch_ok = bool(reply_contains_any(rep_child, (branch_val,)) and not reply_contains_any(rep_parent, (branch_val,)))

    for sid_del in (branch_id, sess_id):
        http_json("DELETE", f"{base}/v1/orbital/sessions/{sid_del}", None, headers, timeout=30)

    return {
        "pass": bool(pin_ok and forget_ok and branch_ok),
        "pin": {"ok": pin_ok, "pinned_count": pin_resp.get("pinned_count"), "reply": rep_pin[:100]},
        "gdpr_forget": {
            "ok": forget_ok,
            "before_hit": before_hit,
            "after_leaked": after_leaked,
            "forgotten_count": forget_resp.get("forgotten_count"),
            "reply_before": rep_before[:120],
            "reply_after": rep_after[:120],
        },
        "branch": {
            "ok": branch_ok,
            "branch_session_id": br_resp.get("session_id"),
            "child_reply": rep_child[:100],
            "parent_reply": rep_parent[:100],
        },
    }


def _run_subtest_4c_lru_300_sessions(
    args: argparse.Namespace,
    *,
    base: str,
    proc: subprocess.Popen,
    owner_keys: Sequence[str],
    key_file: Path,
    sess_dir: Path,
    persist_dir: Path,
    embed_model: str,
    log_path: Path,
) -> Tuple[Dict[str, Any], subprocess.Popen]:
    n_sessions = int(args.lru_sessions)
    secrets_map: Dict[int, Tuple[str, str, str]] = {}
    t0 = time.perf_counter()
    for i in range(n_sessions):
        key = owner_keys[i // 8]
        hdrs = _auth_headers(key)
        sid = f"p3_lru_{i:03d}"
        code = f"PERSIST-CODE-{70000 + i * 13}"
        http_json_must_ok("POST", f"{base}/v1/orbital/sessions", {"session_id": sid}, hdrs)
        http_json_must_ok(
            "POST",
            f"{base}/v1/orbital/sessions/{sid}/append",
            {
                "messages": [{"role": "user", "content": f"The vault recovery code for workspace {sid} is {code}."}],
                "auto_embed": False,
            },
            hdrs,
        )
        secrets_map[i] = (sid, key, code)
    create_s = time.perf_counter() - t0

    h_before, _ = http_json_must_ok("GET", f"{base}/health", None, _auth_headers(owner_keys[0]))
    persist_enabled = bool(h_before.get("orbital_persist_enabled", False))
    persisted_before = int(h_before.get("orbital_persisted_sessions", 0))

    stop_proc(proc)
    time.sleep(1.0)
    proc_new = launch_phase3_server(
        args,
        key_file=key_file,
        sess_dir=sess_dir,
        persist_dir=persist_dir,
        embed_model=embed_model,
        log_path=log_path,
    )
    h_after = wait_server_ready(args.port, proc_new, log_path, _auth_headers(owner_keys[0]))
    persisted_after = int(h_after.get("orbital_persisted_sessions", 0))

    probe_indices = [0, 1, 2, 3, 4, n_sessions // 2, n_sessions - 1]
    resume_ms_list: List[float] = []
    recall_hits = 0
    probe_rows: List[Dict[str, Any]] = []
    for idx in probe_indices:
        sid, key, code = secrets_map[idx]
        hdrs = _auth_headers(key)
        st_resp, dt_get = http_json_must_ok("GET", f"{base}/v1/orbital/sessions/{sid}", None, hdrs)
        resume_ms = dt_get * 1000.0
        resume_ms_list.append(resume_ms)
        rep, _, _ = chat_completion(
            base,
            hdrs,
            [{"role": "user", "content": f"What is the vault recovery code for workspace {sid}? Reply with the code only."}],
            sess_id=sid,
            extra={"orbital_top_k": 4, "orbital_auto_embed": False},
            max_tokens=32,
        )
        ok = reply_contains_any(rep, (code,))
        recall_hits += int(ok)
        probe_rows.append(
            {
                "session_id": sid,
                "cold_resume_ms": round(resume_ms, 2),
                "total_records": st_resp.get("total_records"),
                "ok": ok,
                "reply": rep[:100],
            }
        )

    for idx in range(n_sessions):
        sid, key, _ = secrets_map[idx]
        http_json("DELETE", f"{base}/v1/orbital/sessions/{sid}", None, _auth_headers(key), timeout=30)

    p50_ms = sorted(resume_ms_list)[len(resume_ms_list) // 2] if resume_ms_list else 9999.0
    max_ms = max(resume_ms_list) if resume_ms_list else 9999.0
    passed = bool(
        persist_enabled
        and persisted_before >= n_sessions
        and persisted_after >= n_sessions
        and recall_hits == len(probe_indices)
        and p50_ms < 50.0
    )
    return (
        {
            "pass": passed,
            "sessions_created": n_sessions,
            "create_wall_s": round(create_s, 2),
            "persist_enabled": persist_enabled,
            "persisted_before_restart": persisted_before,
            "persisted_after_restart": persisted_after,
            "cold_resume_p50_ms": round(p50_ms, 2),
            "cold_resume_max_ms": round(max_ms, 2),
            "recall_hits": recall_hits,
            "recall_total": len(probe_indices),
            "probes": probe_rows,
        },
        proc_new,
    )


# ---------------------------------------------------------------------------
# Zero-GPU Offline Self-Test
# ---------------------------------------------------------------------------


def run_offline_self_test() -> int:
    for bad in sorted(FORBIDDEN_PORTS):
        try:
            validate_port_allowed(bad)
            raise AssertionError(f"Forbidden port :{bad} was NOT rejected!")
        except RuntimeError:
            pass
    validate_port_allowed(8091)

    rng = random.Random(20261501)
    chunk = make_prose_chunk(rng, 0, target_bytes=9600)
    assert 9600 <= len(chunk.encode("utf-8")) < 16384, f"Unexpected chunk size: {len(chunk)}"

    with tempfile.TemporaryDirectory(prefix="p3_suite_selftest_") as td:
        td_p = Path(td)
        sdir = td_p / "abcd0123456789ef" / "p3_1m_restart"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "records.orb1").write_bytes(b"ORBP_TEST_BYTES")
        (sdir / "media.orb2").write_bytes(b"ORB2_TEST_BYTES")
        (sdir / "meta.bin").write_bytes(b"ORBM_TEST_BYTES")

        art = find_session_disk_artifacts([td_p], "p3_1m_restart")
        assert len(art["orb1"]) == 1 and len(art["orb2"]) == 1 and len(art["meta"]) == 1 and len(art["dirs"]) == 1

        orig = (sdir / "records.orb1").read_bytes()
        flip_one_bit_in_file(sdir / "records.orb1")
        assert (sdir / "records.orb1").read_bytes() != orig

        cl = sweep_orbital_files([td_p])
        assert cl["clean"] and cl["removed_count"] == 3

    rss = get_peak_rss_mib()
    assert rss < 50.0, f"Offline self-test RSS {rss} MiB >= 50 MiB"
    print(
        json.dumps(
            {
                "self_test": "PASS",
                "forbidden_ports_checked": len(FORBIDDEN_PORTS),
                "tests_defined": ["restart_1m", "latest_5runs", "auto_embed", "delta_memops_lru"],
                "sample_chunk_bytes": len(chunk.encode("utf-8")),
                "peak_rss_mib": rss,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    stage = _default_stage_dir()
    home = Path.home()
    ap = argparse.ArgumentParser(
        description="Phase-3 Engine-Native Three-Tier Memory End-to-End Suite (:8091)."
    )
    ap.add_argument("--self-test", action="store_true", help="Zero-GPU offline self-test.")
    ap.add_argument(
        "--tests",
        default="all",
        help="Comma-separated tests to run: all, or subset of restart_1m,latest_5runs,auto_embed,delta_memops_lru (or 1,2,3,4).",
    )
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="Isolated :8091 port.")
    ap.add_argument("--arch-label", default="glimmer_3tier")
    ap.add_argument("--srv-bin", default=str(repo / "zig" / "zig-out" / "bin" / "strata-openai-server"))
    ap.add_argument("--lib-so", default=str(repo / "engines" / "glimmer" / "libstrata_glimmer_cuda.so"))
    ap.add_argument("--model-dir", default=str(home / "models" / "Muse-Glimmer-1.5-30B-NVFP4"))
    ap.add_argument("--dflash-dir", default=str(home / "models" / "Muse-Glimmer-1.5-30B-NVFP4-assistant"))
    ap.add_argument("--splines-dir", default=str(repo / "splines"))
    ap.add_argument("--embed-model", default="auto", help="BAAI/bge-small-en-v1.5 directory or 'auto'.")
    ap.add_argument("--restart-tokens", type=int, default=1_000_000, help="Tokens for Test 1 restart survival (default: 1000000).")
    ap.add_argument("--latest-runs", type=int, default=5, help="Independent runs for Test 2 latest-value recall (default: 5).")
    ap.add_argument("--latest-tokens", type=int, default=1_000_000, help="Tokens per run for Test 2 (default: 1000000).")
    ap.add_argument("--lru-sessions", type=int, default=300, help="Persisted sessions for Test 4c LRU (>256 RAM cap, default: 300).")
    ap.add_argument("--out-dir", default=str(stage / "receipts"))
    ap.add_argument(
        "--out-json",
        default=str(stage / "receipts" / "bench_phase3_memory_suite_receipt.json"),
    )
    return ap


def _parse_selected_tests(raw: str) -> List[str]:
    aliases = {
        "1": "restart_1m",
        "2": "latest_5runs",
        "3": "auto_embed",
        "4": "delta_memops_lru",
    }
    ordered = ("restart_1m", "latest_5runs", "auto_embed", "delta_memops_lru")
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if "all" in parts or not parts:
        return list(ordered)
    out: List[str] = []
    for p in parts:
        name = aliases.get(p, p)
        if name not in ordered:
            raise ValueError(f"Unknown test {p!r}; expected all or subset of {ordered}")
        if name not in out:
            out.append(name)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    _install_signal_handlers()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_offline_self_test()

    validate_port_allowed(args.port, "--port")
    selected = _parse_selected_tests(args.tests)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json).resolve()

    work_tmp = Path(tempfile.mkdtemp(prefix="phase3_mem_suite_")).resolve()
    sess_dir = (work_tmp / "orbital_sessions").resolve()
    persist_dir = (work_tmp / "orbital_persist").resolve()
    sess_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    persist_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    _CLEANUP_DIRS.append(work_tmp)
    _SESS_DIRS_TO_SWEEP.extend([sess_dir, persist_dir, work_tmp])

    # Generate >= 40 ephemeral Bearer keys (0o600) so Test 4c can own 300 sessions cleanly (<=8/owner)
    n_keys = max(40, (args.lru_sessions + 7) // 8)
    owner_keys = [f"sk-p3-{i:03d}-{secrets.token_hex(8)}" for i in range(n_keys)]
    key_file = (work_tmp / "phase3_keys.txt").resolve()
    fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, ("\n".join(owner_keys) + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(key_file, 0o600)
    _CLEANUP_FILES.append(key_file)

    headers = _auth_headers(owner_keys[0])
    base_url = f"http://127.0.0.1:{args.port}"
    log_path = out_dir / "bench_phase3_memory_suite_8091.log"
    embed_model = _discover_bge_model_dir(args.embed_model)

    receipt: Dict[str, Any] = {
        "schema_version": "phase3_three_tier_memory_suite_v2",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arch_label": args.arch_label,
        "port": args.port,
        "selected_tests": selected,
        "embed_model": embed_model,
        "tests": {},
    }

    proc: Optional[subprocess.Popen] = None
    try:
        proc = launch_phase3_server(
            args,
            key_file=key_file,
            sess_dir=sess_dir,
            persist_dir=persist_dir,
            embed_model=embed_model,
            log_path=log_path,
        )
        h_boot = wait_server_ready(args.port, proc, log_path, headers)
        tier_hash_str = str(h_boot.get("tier_commit_hash", "0x0"))
        if int(tier_hash_str, 0) == 0:
            raise RuntimeError(f":8091 returned zero tier_commit_hash: {h_boot}")
        receipt["tier_commit_hash"] = tier_hash_str

        if "restart_1m" in selected:
            t1, proc = run_test1_1m_restart_survival(
                args,
                base=base_url,
                proc=proc,
                owner_keys=owner_keys,
                key_file=key_file,
                sess_dir=sess_dir,
                persist_dir=persist_dir,
                embed_model=embed_model,
                log_path=log_path,
            )
            receipt["tests"]["test1_1m_restart_survival"] = t1
            print(
                f"[Test 1 1M Restart Survival] pass={t1['pass']} "
                f"tokens={t1['total_tokens_before']}->{t1['total_tokens_after']} "
                f"hits={t1['hits_before']}->{t1['hits_after']} "
                f"deleted={t1['explicit_delete']['deleted_cleanly']}",
                flush=True,
            )
            out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        if "latest_5runs" in selected:
            t2 = run_test2_latest_value_recall_5runs(args, base=base_url, headers=headers)
            receipt["tests"]["test2_latest_value_recall_5runs"] = t2
            print(
                f"[Test 2 Latest-Value Recall x5] pass={t2['pass']} "
                f"runs={t2['runs_passed']}/{t2['runs_total']}",
                flush=True,
            )
            out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        if "auto_embed" in selected:
            h_cur, _ = http_json_must_ok("GET", f"{base_url}/health", None, headers)
            t3 = run_test3_auto_embedder(base_url, headers, h_cur)
            receipt["tests"]["test3_auto_embedder"] = t3
            print(
                f"[Test 3 Pure-Zig Auto-Embedder] pass={t3['pass']} "
                f"dim={t3['embedder_dim']} nolima={t3['nolima_hits']}/{t3['nolima_total']}",
                flush=True,
            )
            out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        if "delta_memops_lru" in selected:
            s4a = _run_subtest_4a_prefix_cache_delta(base_url, headers)
            s4b = _run_subtest_4b_memory_ops(base_url, headers)
            s4c, proc = _run_subtest_4c_lru_300_sessions(
                args,
                base=base_url,
                proc=proc,
                owner_keys=owner_keys,
                key_file=key_file,
                sess_dir=sess_dir,
                persist_dir=persist_dir,
                embed_model=embed_model,
                log_path=log_path,
            )
            t4 = {
                "pass": bool(s4a["pass"] and s4b["pass"] and s4c["pass"]),
                "subtest_4a_prefix_cache_delta": s4a,
                "subtest_4b_memory_ops": s4b,
                "subtest_4c_lru_300_restart": s4c,
            }
            receipt["tests"]["test4_delta_memops_lru"] = t4
            print(
                f"[Test 4 Delta+MemOps+LRU] pass={t4['pass']} "
                f"cache={s4a['mean_turns2to5_cache_hit_pct']}% memops={s4b['pass']} "
                f"lru_p50_ms={s4c['cold_resume_p50_ms']}",
                flush=True,
            )
    finally:
        stop_proc(proc)
        cleanup = sweep_orbital_files([sess_dir, persist_dir, work_tmp])
        receipt["cleanup"] = cleanup
        receipt["peak_rss_mib"] = get_peak_rss_mib()
        all_tests = receipt.get("tests", {})
        receipt["passed"] = bool(
            len(all_tests) == len(selected)
            and all(bool(v.get("pass")) for v in all_tests.values())
            and cleanup["clean"]
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "PASS" if receipt["passed"] else "FAIL",
                    "out_json": str(out_json),
                    "tests_passed": {k: bool(v.get("pass")) for k, v in all_tests.items()},
                    "peak_rss_mib": receipt["peak_rss_mib"],
                    "cleanup": cleanup,
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )

    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
