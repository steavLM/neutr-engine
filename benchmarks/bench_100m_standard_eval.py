#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Standard 100M-Token Multi-Run Long-Context Benchmark (:8091 Superluminal).

Evaluates NeuTR's two-tier/three-tier hybrid 100M-token memory architecture
(~99M persistent ORB1 NVMe + ~1M live PHOTON C=8 / QSA-4M GPU tail over real
WikiText-103) across multiple independent randomized runs (`--runs 3`, distinct
RNG seeds, randomized needle/chain positions spanning 0..100M, fresh ORB1
sessions per run).

Standard Long-Context Task Battery (5 task families per run):
  1. RULER Variable Tracking (`VT`): 5-hop pointer chain scattered across
     0..100M (`X1 -> X2 -> X3 -> X4 -> X5`); requires retrieving all 5 links
     at once and resolving the full chain + terminal value.
  2. RULER Multi-Part Aggregation / Synthesis (`AGG_MV`): 6-8 scattered
     numeric/entity ledger records across 0..100M (both ORB1 and live 1M tail);
     requires exact sum, sorted entity list, and min/max across all parts at once.
  3. NoLiMa Zero-Lexical-Overlap Rewordings (`NOLIMA_PARA`): facts stored in
     BOTH cold ORB1 and the live 1M tail queried via pure paraphrases with
     programmatically asserted 0 shared content words (and 0 shared stem
     prefixes >= 4 chars). Uniformly embeds all 100M haystack chunks + task
     records + queries with a locally cached `BAAI/bge-small-en-v1.5` (384-dim
     L2-normalized CLS embeddings; background shard embeddings cached on disk
     in float16 so 3 runs finish quickly while every task record & query is
     freshly embedded).
  4. Cross-Corpus Multi-Hop Reasoning (`MULTI_HOP`): 4-hop operational chain
     bridging cold ORB1 (hops 1-3 across 0..99M) into the live 1M GPU tail
     (hop 4), requiring simultaneous synthesis across both tiers.
  5. Temporal Fact Updates (`UPDATES`): 3-version overwrite chains spanning
     10M -> 50M -> 86M/99.5M, scored on BOTH latest authoritative value AND
     historical `orbital_as_of_tokens` point-in-time queries (0 future leaks).

Honest Architecture Framing:
  This benchmark measures a two-tier/three-tier hybrid system (~99M cold NVMe
  ORB1 lexical+entity+dense index + ~1M live GPU KV with PHOTON C=8 / QSA-4M),
  NOT 100M dense quadratic attention.

Safety & Hygiene Guarantees:
  - Strict port allowlist forbidding reserved production ports.
  - Streaming WikiText-103 corpus reader with disk-cached background embeddings.
  - Owned-PID-only process cleanup (never calls pkill) and verified 0 leftover
    `.orb1`/`.orb2` files on exit.
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import gc
import hashlib
import json
import math
import os
import random
import re
import resource
import secrets
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

# Optional ML dependencies for BGE-small-en-v1.5 dense embeddings (resolved lazily
# or via --embed-python so offline --self-test runs with pure stdlib!).
try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

# ---------------------------------------------------------------------------
# Strict Port Allowlist & Protocol Constants
# ---------------------------------------------------------------------------

FORBIDDEN_PORTS = frozenset(
    {8082, 8085, 8086, 8089, 8090, 8094, 8095, 8096, 8097, 8099, 18080, 18081}
)

DEFAULT_PORT = 8091
DEFAULT_RUNS = 3
DEFAULT_BASE_SEED = 20261225
DEFAULT_ORB_TOKENS = 99_000_000
DEFAULT_TAIL_TOKENS = 1_000_000
DEFAULT_WIKI_BYTES_PER_TOKEN = 4.5661
DEFAULT_DOC_TARGET_BYTES = 1600  # ~350 tokens/chunk (<= 384-tok BGE window; never truncates >512 toks & fits 16+ hits in recall budget!)
BGE_DIM = 384
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Stopwords excluded from NoLiMa zero-lexical-overlap content-word check
NOLIMA_STOPWORDS: Set[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
        "do", "does", "for", "from", "had", "has", "have", "he", "her", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "more",
        "my", "no", "not", "of", "on", "one", "only", "or", "our", "out", "over",
        "per", "she", "so", "some", "such", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "up", "us", "was", "we", "were", "what", "when",
        "where", "which", "who", "whom", "why", "will", "with", "within",
        "without", "would", "you", "your",
    }
)

# Owned processes and cleanup registry for signal-safe teardown
_ACTIVE_PROCS: List[subprocess.Popen] = []
_CLEANUP_FILES: List[Path] = []
_CLEANUP_DIRS: List[Path] = []
_SESS_DIRS_TO_SWEEP: List[Path] = []


# ---------------------------------------------------------------------------
# Process, Port, RSS, HTTP, and Cleanup Utilities
# ---------------------------------------------------------------------------


def get_process_rss_mib() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
        except OSError:
            pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 * 1024.0), 2)
    return round(float(ru) / 1024.0, 2)


def get_peak_rss_mib() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 2)
        except OSError:
            pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 * 1024.0), 2)
    return round(float(ru) / 1024.0, 2)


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
        raise RuntimeError(f"Port :{port} ({label}) is already in use: {exc}") from exc
    finally:
        sock.close()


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
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except OSError:
            pass


def sweep_orbital_files(dirs: Sequence[Path]) -> Dict[str, Any]:
    removed: List[str] = []
    for d in dirs:
        if not d.exists():
            continue
        for pat in ("*.orb1", "*.orb2"):
            for fp in d.rglob(pat):
                if fp.is_file() or fp.is_symlink():
                    try:
                        fp.unlink()
                        removed.append(fp.name)
                    except OSError:
                        pass
    left_orb1 = sum(sum(1 for _ in d.rglob("*.orb1")) for d in dirs if d.exists())
    left_orb2 = sum(sum(1 for _ in d.rglob("*.orb2")) for d in dirs if d.exists())
    return {
        "removed_count": len(removed),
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
    timeout: float = 300.0,
) -> Tuple[int, Any, float]:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt = time.perf_counter() - t0
            try:
                return resp.status, json.loads(raw), dt
            except json.JSONDecodeError:
                return resp.status, raw, dt
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            return err.code, json.loads(raw), dt
        except json.JSONDecodeError:
            return err.code, raw, dt


def http_json_must_ok(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]],
    headers: Dict[str, str],
    timeout: float = 300.0,
) -> Tuple[Dict[str, Any], float]:
    st, body, dt = http_json(method, url, payload, headers, timeout=timeout)
    if st < 200 or st >= 300 or not isinstance(body, dict):
        raise RuntimeError(f"HTTP {method} {url} failed status={st} body={str(body)[:400]}")
    return body, dt


def extract_reply_text(resp: Dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    if content:
        return content
    return (msg.get("reasoning_content") or "").strip()


def parse_json_obj(text: str) -> Dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        v = json.loads(s)
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    return {}


def append_jsonl(path: Optional[Path], obj: Dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# NoLiMa Zero-Lexical-Overlap Assertion Utility
# ---------------------------------------------------------------------------


def extract_content_words(text: str) -> Set[str]:
    """Extract lowercase content words (len >= 2, stopwords removed)."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) >= 2 and t not in NOLIMA_STOPWORDS}


def assert_zero_lexical_overlap(
    fact_text: str,
    question_text: str,
    label: str = "",
) -> Dict[str, Any]:
    """Programmatically assert 0 shared content words and 0 shared 4-char stems."""
    fw = extract_content_words(fact_text)
    qw = extract_content_words(question_text)
    exact_overlap = sorted(fw & qw)
    if exact_overlap:
        raise AssertionError(
            f"NoLiMa lexical overlap violation ({label}): shared content words={exact_overlap}\n"
            f"  fact={fact_text!r}\n  question={question_text!r}"
        )
    f_stems = {w[:4] for w in fw if len(w) >= 4}
    q_stems = {w[:4] for w in qw if len(w) >= 4}
    stem_overlap = sorted(f_stems & q_stems)
    if stem_overlap:
        raise AssertionError(
            f"NoLiMa stem-prefix overlap violation ({label}): shared 4-char stems={stem_overlap}\n"
            f"  fact={fact_text!r}\n  question={question_text!r}"
        )
    return {
        "fact_content_words": len(fw),
        "question_content_words": len(qw),
        "shared_content_words": 0,
        "shared_4char_stems": 0,
    }


# ---------------------------------------------------------------------------
# Uniform BGE-small-en-v1.5 Embedder + Disk-Cached Background Haystack Shards
# ---------------------------------------------------------------------------


def resolve_cached_bge_snapshot(model_id: str = BGE_MODEL_ID) -> Optional[Path]:
    """Locate local HuggingFace snapshot for BAAI/bge-small-en-v1.5 (offline-safe)."""
    env_override = os.environ.get("STRATA_BGE_MODEL_DIR", "").strip()
    if env_override and Path(env_override).is_dir():
        return Path(env_override)
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    slug = "models--" + model_id.replace("/", "--")
    snaps_root = hub_dir / slug / "snapshots"
    if snaps_root.is_dir():
        snaps = sorted(p for p in snaps_root.iterdir() if p.is_dir() and (p / "config.json").is_file())
        if snaps:
            return snaps[-1]
    return None


class BgeEmbedder:
    """Uniform BAAI/bge-small-en-v1.5 (384-d L2-normalized CLS) encoder.

    Encodes BOTH background haystack chunks and task records/queries using the
    exact same model and pooling so dense recall is evaluated honestly over the
    entire 100M corpus (never task-only dense indexing!).
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: str = "auto",
        batch_size: int = 256,
        max_length: int = 384,
    ) -> None:
        if np is None:
            raise RuntimeError("numpy is required for BgeEmbedder (use --embed-python or venv)")
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        snap = model_path if (model_path is not None and model_path.is_dir()) else resolve_cached_bge_snapshot()
        load_src = str(snap) if snap is not None else BGE_MODEL_ID
        local_only = snap is not None

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(32, int(max_length))
        self.model_src = load_src
        self.tokenizer = AutoTokenizer.from_pretrained(load_src, local_files_only=local_only)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(load_src, local_files_only=local_only, torch_dtype=dtype)
        self.model.eval()
        self.model.to(self.device)
        self.dim = int(getattr(self.model.config, "hidden_size", BGE_DIM))
        self._torch = torch

    def encode_passages(self, texts: Sequence[str]) -> "np.ndarray":
        return self._encode_raw(texts)

    def encode_queries(self, texts: Sequence[str]) -> "np.ndarray":
        prefixed = [BGE_QUERY_PREFIX + t for t in texts]
        return self._encode_raw(prefixed)

    def _encode_raw(self, texts: Sequence[str]) -> "np.ndarray":
        assert np is not None
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self._torch
        out_chunks: List[Any] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = list(texts[i : i + self.batch_size])
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                model_out = self.model(**enc)
                # BGE-small-en-v1.5 uses CLS token pooling + L2 normalization
                cls = model_out.last_hidden_state[:, 0, :].float()
                cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
                out_chunks.append(cls.cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(out_chunks, axis=0)

    def close(self) -> None:
        torch = self._torch
        del self.model
        del self.tokenizer
        gc.collect()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


class HashFallbackEmbedder:
    """Deterministic pure-stdlib 384-d unit-vector embedder used ONLY in --self-test."""

    def __init__(self, dim: int = BGE_DIM) -> None:
        self.dim = dim
        self.model_src = "selftest_hash_fallback"
        self.device = "cpu"

    def _vec(self, text: str) -> List[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        vals = [((h[i % len(h)] / 127.5) - 1.0) for i in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [round(v / norm, 5) for v in vals]

    def encode_passages(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def encode_queries(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(BGE_QUERY_PREFIX + t) for t in texts]

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Streaming WikiText-103 Corpus + Disk-Cached Background Embeddings
# ---------------------------------------------------------------------------


def sha256_file_streaming(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class StreamingWikiCorpus:
    """Streaming WikiText-103 reader with deterministic chunking & disk embedding cache."""

    def __init__(
        self,
        path: Path,
        bytes_per_token: float = DEFAULT_WIKI_BYTES_PER_TOKEN,
        doc_target_bytes: int = DEFAULT_DOC_TARGET_BYTES,
    ) -> None:
        self.path = path
        self.bytes_per_token = max(0.5, float(bytes_per_token))
        self.doc_target_bytes = max(512, int(doc_target_bytes))
        self.sha256 = sha256_file_streaming(path)
        self.file_bytes = path.stat().st_size

    def estimate_tokens(self, text: str) -> int:
        return max(1, int(round(len(text.encode("utf-8")) / self.bytes_per_token)))

    def iter_docs(self, start_offset: int = 0) -> Iterator[Tuple[str, int, int, int]]:
        """Yield (doc_text, est_tokens, chunk_idx_in_pass, next_file_byte_offset)."""
        with self.path.open("rb") as fh:
            if start_offset > 0:
                fh.seek(start_offset % max(1, self.file_bytes))
            cur_lines: List[str] = []
            cur_len = 0
            idx = 0
            while True:
                raw = fh.readline()
                if not raw:
                    if cur_lines:
                        doc = "\n".join(cur_lines)
                        cur_lines = []
                        cur_len = 0
                        yield doc, self.estimate_tokens(doc), idx, fh.tell()
                        idx += 1
                    fh.seek(0)
                    continue
                s = raw.decode("utf-8", errors="replace").strip()
                if len(s) < 24:
                    continue
                cur_lines.append(s)
                cur_len += len(s) + 1
                if cur_len >= self.doc_target_bytes:
                    doc = "\n".join(cur_lines)
                    cur_lines = []
                    cur_len = 0
                    yield doc, self.estimate_tokens(doc), idx, fh.tell()
                    idx += 1

    def ensure_background_embedding_cache(
        self,
        cache_dir: Path,
        embedder: BgeEmbedder,
        start_offset: int = 0,
    ) -> Tuple[Path, int, float]:
        """Compute once and cache float16 BGE embeddings for one full pass of corpus chunks.

        At `doc_target_bytes=1600` (~350 tokens/chunk <= 384-tok BGE window), zero
        content is truncated past BGE's 512-token limit AND top-K dense recall fits
        all 16+ top passages cleanly inside `orbital_recall_budget_tokens`.
        """
        assert np is not None
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = f"bge384_{self.sha256[:16]}_b{self.doc_target_bytes}_off{start_offset}"
        npy_path = cache_dir / f"{key}.f16.npy"
        meta_path = cache_dir / f"{key}.meta.json"

        if npy_path.is_file() and meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("wiki_sha256") == self.sha256
                    and meta.get("doc_target_bytes") == self.doc_target_bytes
                    and meta.get("dim") == embedder.dim
                ):
                    return npy_path, int(meta["n_chunks"]), 0.0
            except Exception:
                pass

        t0 = time.perf_counter()
        vecs: List[Any] = []
        batch_texts: List[str] = []
        n_chunks = 0
        with self.path.open("rb") as fh:
            if start_offset > 0:
                fh.seek(start_offset % max(1, self.file_bytes))
            cur_lines: List[str] = []
            cur_len = 0
            while True:
                raw = fh.readline()
                if not raw:
                    if cur_lines:
                        batch_texts.append("\n".join(cur_lines))
                        cur_lines = []
                        cur_len = 0
                    break
                s = raw.decode("utf-8", errors="replace").strip()
                if len(s) < 24:
                    continue
                cur_lines.append(s)
                cur_len += len(s) + 1
                if cur_len >= self.doc_target_bytes:
                    batch_texts.append("\n".join(cur_lines))
                    cur_lines = []
                    cur_len = 0
                    if len(batch_texts) >= 512:
                        emb = embedder.encode_passages(batch_texts).astype(np.float16)
                        vecs.append(emb)
                        n_chunks += len(batch_texts)
                        batch_texts = []
        if batch_texts:
            emb = embedder.encode_passages(batch_texts).astype(np.float16)
            vecs.append(emb)
            n_chunks += len(batch_texts)

        mat = np.concatenate(vecs, axis=0) if vecs else np.zeros((0, embedder.dim), dtype=np.float16)
        tmp_npy = npy_path.with_suffix(".tmp.npy")
        np.save(str(tmp_npy), mat)
        os.replace(tmp_npy, npy_path)
        meta_path.write_text(
            json.dumps(
                {
                    "wiki_sha256": self.sha256,
                    "doc_target_bytes": self.doc_target_bytes,
                    "dim": embedder.dim,
                    "n_chunks": int(mat.shape[0]),
                    "model": BGE_MODEL_ID,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return npy_path, int(mat.shape[0]), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Standard 100M Benchmark Scenario Generator (Seeded, Randomized Across 0..100M)
# ---------------------------------------------------------------------------

# Carefully curated NoLiMa-style zero-lexical-overlap fact / question / answer triples.
# Every pair is programmatically verified via `assert_zero_lexical_overlap` at runtime!
NOLIMA_CORPUS_BANK: Tuple[Dict[str, Any], ...] = (
    {
        "id": "nl_c1",
        "fact": (
            "During midnight upkeep, the auxiliary diesel generator took over when the "
            "primary turbine inlet valve froze shut, drawing from cylinder seven."
        ),
        "question": (
            "What caused the emergency electrical backup to switch energy supply overnight, "
            "and which numbered tank fed it?"
        ),
        "expected_any": (("froze", "frozen", "valve", "turbine"), ("seven", "7")),
        "label": "power_failover",
    },
    {
        "id": "nl_c2",
        "fact": (
            "Dr. Henrik Solberg relocated the cryogenics centrifuge from Reykjavik "
            "to Trondheim because coastal salt mist corroded the brass rotor seals."
        ),
        "question": (
            "To which Norwegian municipality was the subzero spinning apparatus transferred, "
            "and what ruined its metallic gaskets?"
        ),
        "expected_any": (("trondheim",), ("salt", "mist", "corrod", "coastal")),
        "label": "lab_relocation",
    },
    {
        "id": "nl_c3",
        "fact": (
            "Cargo vessel MV Albatross halted outside Rotterdam harbor for forty-two hours "
            "after a ruptured hydraulic hose disabled the starboard bow crane."
        ),
        "question": (
            "Near which Dutch port did the freighter pause, how long was the delay, "
            "and which broken fluid line crippled the right-side hoist?"
        ),
        "expected_any": (("rotterdam",), ("42", "forty-two"), ("hydraulic", "hose")),
        "label": "maritime_delay",
    },
    {
        "id": "nl_c4",
        "fact": (
            "Botanist Nadia Okafor cataloged nine albino orchids blooming inside "
            "an abandoned limestone quarry south of Krakow every late October."
        ),
        "question": (
            "How many colorless flowering specimens were recorded in the deserted Polish "
            "stone pit, and during which autumn month do they blossom?"
        ),
        "expected_any": (("9", "nine"), ("october",)),
        "label": "botany_survey",
    },
    {
        "id": "nl_c5",
        "fact": (
            "Archivist Mateo Villalobos sealed thirty-four parchment codices inside "
            "cedar chests dusted with dried lavender to repel silverfish in Toledo."
        ),
        "question": (
            "What wooden boxes stored the ancient Spanish manuscripts, how many volumes "
            "were protected, and which fragrant herb deterred insects?"
        ),
        "expected_any": (("cedar",), ("34", "thirty-four"), ("lavender",)),
        "label": "archive_preservation",
    },
    {
        "id": "nl_c6",
        "fact": (
            "Geologist Mei-Ling Zhou detected faint sulfur plumes rising beside "
            "the western basalt ridge of Mount Sakurajima three days before rainfall ceased."
        ),
        "question": (
            "Which yellow volcanic gas emerged near the Japanese peak's sunset cliffside, "
            "and how many mornings elapsed prior to dry skies?"
        ),
        "expected_any": (("sulfur", "sulphur"), ("3", "three")),
        "label": "volcano_monitoring",
    },
)

ENTITY_CODENAMES: Tuple[str, ...] = (
    "ALDER", "AMBER", "ASPEN", "BASALT", "BIRCH", "CEDAR", "COBALT", "CORAL",
    "FALCON", "FLINT", "GARNET", "GRANITE", "HELIOS", "IVORY", "JASPER", "KESTREL",
    "LARCH", "LYNX", "MANGO", "MAPLE", "NICKEL", "OBSIDIAN", "OCHRE", "ONYX",
    "OPAL", "ORION", "OSPREY", "OTTER", "QUARTZ", "SIENNA", "SLATE", "SUMAC",
    "TITAN", "TOPAZ", "WILLOW", "ZINC",
)

REGIONS: Tuple[str, ...] = (
    "APAC-NORTH", "APAC-SOUTH", "EU-CENTRAL", "EU-WEST",
    "NA-EAST", "NA-WEST", "SA-EAST", "ME-CENTRAL",
)


def _spread_positions(
    rng: random.Random,
    lo: int,
    hi: int,
    count: int,
    min_gap: int = 100_000,
) -> List[int]:
    """Sample `count` well-separated randomized positions across [lo, hi]."""
    if count <= 0:
        return []
    span = max(count * min_gap, hi - lo)
    seg = span // count
    out: List[int] = []
    for i in range(count):
        a = lo + i * seg + seg // 10
        b = min(hi, lo + (i + 1) * seg - seg // 10)
        if b <= a:
            b = a + 1
        out.append(rng.randint(a, b))
    rng.shuffle(out)
    return out


def build_run_scenario(
    run_idx: int,
    seed: int,
    orb_tokens: int,
    tail_tokens: int,
) -> Dict[str, Any]:
    """Generate a fresh, randomized 100M-token standard benchmark scenario for one run."""
    rng = random.Random(seed)
    tag = f"R{run_idx + 1}"

    orb_events: List[Dict[str, Any]] = []
    tail_events: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Task 1: RULER Variable Tracking (VT) — 5-hop chain across 0..100M
    #   Hops 1..4 in ORB1 (randomized across 4%..92% of orb_tokens),
    #   Hop 5 in live 1M tail (or 96% ORB1 -> randomized per run).
    # ------------------------------------------------------------------
    vt_prefix = f"VT_{tag}_{rng.randint(100, 999)}"
    vt_vars = [f"{vt_prefix}_V{k}" for k in range(1, 7)]  # V1 -> V2 -> V3 -> V4 -> V5 -> V6
    vt_terminal_num = rng.randint(10000, 99999)
    vt_terminal_word = rng.choice(ENTITY_CODENAMES)
    vt_terminal_val = f"{vt_terminal_word}_{vt_terminal_num}"

    vt_orb_positions = _spread_positions(
        rng, int(orb_tokens * 0.04), int(orb_tokens * 0.90), 4, min_gap=max(1000, orb_tokens // 20)
    )
    # 4 hops in ORB1 + 1 final hop in live 1M tail (all 5 hops required at once!)
    vt_links: List[Dict[str, Any]] = []
    for i in range(4):
        txt = (
            f"[RULER_VT_{tag}] Variable assignment: {vt_vars[i]} = {vt_vars[i + 1]} "
            f"(chain_step={i + 1}/5, scope={vt_prefix})."
        )
        pos = vt_orb_positions[i]
        orb_events.append({"pos": pos, "role": "tool", "content": txt, "label": f"vt_hop{i + 1}", "embed": True})
        vt_links.append({"hop": i + 1, "tier": "orb1", "pos": pos, "src": vt_vars[i], "dst": vt_vars[i + 1]})

    vt_tail_pos = rng.randint(int(tail_tokens * 0.12), int(tail_tokens * 0.85))
    vt_hop5_txt = (
        f"\n[RULER_VT_{tag}] Terminal assignment: {vt_vars[4]} = {vt_terminal_val} "
        f"(chain_step=5/5, scope={vt_prefix}).\n"
    )
    tail_events.append({"pos": vt_tail_pos, "label": "vt_hop5_tail", "content": vt_hop5_txt})
    vt_links.append({"hop": 5, "tier": "live_tail", "pos": orb_tokens + vt_tail_pos, "src": vt_vars[4], "dst": vt_terminal_val})

    # ------------------------------------------------------------------
    # Task 2: RULER Multi-Part Aggregation / Synthesis (AGG_MV)
    #   7 scattered numeric/entity ledger records (5 in ORB1 + 2 in live 1M tail)
    #   All 7 records share one unique batch anchor so retrieval can fetch all 7
    #   simultaneously; model must compute EXACT sum, min, max, and sorted list!
    # ------------------------------------------------------------------
    agg_tag = f"LEDGER_{tag}_{rng.randint(100, 999)}"
    agg_names = sorted(rng.sample(list(ENTITY_CODENAMES), 7))
    agg_values = rng.sample(range(17, 195), 7)
    agg_entries = [{"name": n, "units": v} for n, v in zip(agg_names, agg_values)]
    rng.shuffle(agg_entries)

    agg_orb_positions = _spread_positions(
        rng, int(orb_tokens * 0.06), int(orb_tokens * 0.93), 5, min_gap=max(1000, orb_tokens // 20)
    )
    agg_tail_positions = sorted(
        _spread_positions(rng, int(tail_tokens * 0.10), int(tail_tokens * 0.88), 2, min_gap=max(500, tail_tokens // 10))
    )

    agg_records_meta: List[Dict[str, Any]] = []
    for i in range(5):
        ent = agg_entries[i]
        txt = (
            f"[{agg_tag}] Ledger entry #{i + 1}/7: shard={ent['name']} "
            f"allocated_units={ent['units']} (batch={agg_tag})."
        )
        pos = agg_orb_positions[i]
        orb_events.append({"pos": pos, "role": "tool", "content": txt, "label": f"agg_{i + 1}", "embed": True})
        agg_records_meta.append({"tier": "orb1", "pos": pos, **ent})

    for j in range(2):
        ent = agg_entries[5 + j]
        txt = (
            f"\n[{agg_tag}] Ledger entry #{6 + j}/7: shard={ent['name']} "
            f"allocated_units={ent['units']} (batch={agg_tag}).\n"
        )
        tpos = agg_tail_positions[j]
        tail_events.append({"pos": tpos, "label": f"agg_tail_{j + 1}", "content": txt})
        agg_records_meta.append({"tier": "live_tail", "pos": orb_tokens + tpos, **ent})

    agg_expected_sum = sum(e["units"] for e in agg_entries)
    agg_sorted_names = sorted(e["name"] for e in agg_entries)
    agg_min_entry = min(agg_entries, key=lambda e: e["units"])
    agg_max_entry = max(agg_entries, key=lambda e: e["units"])

    # ------------------------------------------------------------------
    # Task 3: NoLiMa Zero-Lexical-Overlap Rewordings (NOLIMA_PARA)
    #   Pick 2 distinct NoLiMa items per run (1 in cold ORB1, 1 in live 1M tail).
    #   Programmatically assert ZERO shared content words & ZERO 4-char stems!
    # ------------------------------------------------------------------
    nl_indices = [(run_idx * 2) % len(NOLIMA_CORPUS_BANK), (run_idx * 2 + 1) % len(NOLIMA_CORPUS_BANK)]
    nl_orb_item = dict(NOLIMA_CORPUS_BANK[nl_indices[0]])
    nl_tail_item = dict(NOLIMA_CORPUS_BANK[nl_indices[1]])

    nl_orb_overlap = assert_zero_lexical_overlap(nl_orb_item["fact"], nl_orb_item["question"], f"{tag}_orb1")
    nl_tail_overlap = assert_zero_lexical_overlap(nl_tail_item["fact"], nl_tail_item["question"], f"{tag}_tail")

    nl_orb_pos = rng.randint(int(orb_tokens * 0.18), int(orb_tokens * 0.82))
    orb_events.append(
        {
            "pos": nl_orb_pos,
            "role": "document",
            "content": nl_orb_item["fact"],
            "label": "nolima_orb1",
            "embed": True,
        }
    )
    nl_tail_pos = rng.randint(int(tail_tokens * 0.22), int(tail_tokens * 0.78))
    tail_events.append(
        {
            "pos": nl_tail_pos,
            "label": "nolima_tail",
            "content": f"\n{nl_tail_item['fact']}\n",
        }
    )

    # ------------------------------------------------------------------
    # Task 4: Cross-Corpus Multi-Hop Reasoning (MULTI_HOP)
    #   4-hop operational chain spanning ORB1 (hops 1..3) + live 1M tail (hop 4)
    # ------------------------------------------------------------------
    mh_alias = f"ALIAS_{rng.choice(ENTITY_CODENAMES)}_{rng.randint(10, 99)}"
    mh_ticket = f"TICKET-{rng.randint(1000, 9999)}"
    mh_commit = f"COMMIT_{rng.randint(0x10000000, 0xFFFFFFFE):08X}"
    mh_flag = f"FLAG_{rng.choice(ENTITY_CODENAMES)}_GATE"
    mh_value = f"VERIFIED_{rng.randint(1000, 9999)}_{tag}"

    mh_orb_positions = _spread_positions(
        rng, int(orb_tokens * 0.08), int(orb_tokens * 0.88), 3, min_gap=max(1000, orb_tokens // 15)
    )
    mh_texts = [
        f"[HOP1_{tag}] Service alias {mh_alias} maps strictly to incident ticket {mh_ticket}.",
        f"[HOP2_{tag}] Incident ticket {mh_ticket} was patched by git revision {mh_commit}.",
        f"[HOP3_{tag}] Git revision {mh_commit} governs runtime feature flag {mh_flag}.",
    ]
    for idx_h, (pos, txt) in enumerate(zip(mh_orb_positions, mh_texts), start=1):
        orb_events.append({"pos": pos, "role": "tool", "content": txt, "label": f"mh_hop{idx_h}", "embed": True})

    mh_tail_pos = rng.randint(int(tail_tokens * 0.25), int(tail_tokens * 0.82))
    mh_hop4_txt = f"\n[HOP4_{tag}] Live runtime configuration sets {mh_flag}={mh_value}.\n"
    tail_events.append({"pos": mh_tail_pos, "label": "mh_hop4_tail", "content": mh_hop4_txt})

    # ------------------------------------------------------------------
    # Task 5: Temporal Fact Updates (UPDATES) — 3-version overwrite chain
    #   v1 @ ~10% ORB1, v2 @ ~50% ORB1, v3 @ ~86% ORB1 (+ optional second chain
    #   ending in live 1M tail at 99.5M). Tested on BOTH latest AND as_of!
    # ------------------------------------------------------------------
    upd_key = f"CLUSTER_ROUTING_TOKEN_{tag}_{rng.randint(10, 99)}"
    upd_v1 = f"ROUTE_V1_{rng.choice(REGIONS)}_{rng.randint(100, 999)}"
    upd_v2 = f"ROUTE_V2_{rng.choice(REGIONS)}_{rng.randint(100, 999)}"
    upd_v3 = f"ROUTE_V3_{rng.choice(REGIONS)}_{rng.randint(100, 999)}"

    p_v1 = rng.randint(int(orb_tokens * 0.09), int(orb_tokens * 0.14))
    p_v2 = rng.randint(int(orb_tokens * 0.47), int(orb_tokens * 0.54))
    p_v3 = rng.randint(int(orb_tokens * 0.84), int(orb_tokens * 0.90))
    as_of_after_v1 = (p_v1 + p_v2) // 2
    as_of_after_v2 = (p_v2 + p_v3) // 2

    orb_events.append(
        {
            "pos": p_v1,
            "role": "tool",
            "content": f"[CONFIG_V1] {upd_key}={upd_v1} (revision=1, status=ACTIVE).",
            "label": "upd_v1",
            "embed": True,
        }
    )
    orb_events.append(
        {
            "pos": p_v2,
            "role": "tool",
            "content": f"[CONFIG_V2] {upd_key}={upd_v2} (revision=2; previous value {upd_v1} is SUPERSEDED).",
            "label": "upd_v2",
            "embed": True,
        }
    )
    orb_events.append(
        {
            "pos": p_v3,
            "role": "tool",
            "content": f"[CONFIG_V3] {upd_key}={upd_v3} (revision=3; previous value {upd_v2} is SUPERSEDED).",
            "label": "upd_v3",
            "embed": True,
        }
    )

    # Second temporal chain bridging ORB1 (v1 @ 30%, v2 @ 70%) -> live 1M tail (v3 @ 99.5M)
    tail_upd_key = f"SESSION_FAILOVER_KEY_{tag}_{rng.randint(10, 99)}"
    tupd_v1 = f"FAILOVER_OLD1_{rng.randint(1000, 9999)}"
    tupd_v2 = f"FAILOVER_OLD2_{rng.randint(1000, 9999)}"
    tupd_v3 = f"FAILOVER_FINAL_{rng.randint(1000, 9999)}"
    orb_events.append(
        {
            "pos": rng.randint(int(orb_tokens * 0.28), int(orb_tokens * 0.34)),
            "role": "tool",
            "content": f"[FAILOVER_V1] {tail_upd_key}={tupd_v1}.",
            "label": "tupd_v1",
            "embed": True,
        }
    )
    orb_events.append(
        {
            "pos": rng.randint(int(orb_tokens * 0.68), int(orb_tokens * 0.74)),
            "role": "tool",
            "content": f"[FAILOVER_V2] {tail_upd_key}={tupd_v2}; {tupd_v1} is SUPERSEDED.",
            "label": "tupd_v2",
            "embed": True,
        }
    )
    tupd_tail_pos = rng.randint(int(tail_tokens * 0.45), int(tail_tokens * 0.75))
    tail_events.append(
        {
            "pos": tupd_tail_pos,
            "label": "tupd_v3_tail",
            "content": f"\n[FAILOVER_V3_OVERRIDE] {tail_upd_key}={tupd_v3}; previous value {tupd_v2} is SUPERSEDED.\n",
        }
    )

    return {
        "run_idx": run_idx,
        "seed": seed,
        "tag": tag,
        "orb_events": sorted(orb_events, key=lambda e: e["pos"]),
        "tail_events": sorted(tail_events, key=lambda e: e["pos"]),
        "vt": {
            "prefix": vt_prefix,
            "start_var": vt_vars[0],
            "vars": vt_vars[:5],
            "terminal_value": vt_terminal_val,
            "links": vt_links,
        },
        "agg_mv": {
            "batch_tag": agg_tag,
            "entries": agg_records_meta,
            "expected_sum": agg_expected_sum,
            "sorted_names": agg_sorted_names,
            "min_entry": agg_min_entry,
            "max_entry": agg_max_entry,
        },
        "nolima": {
            "orb1": {**nl_orb_item, "pos": nl_orb_pos, "overlap_proof": nl_orb_overlap},
            "live_tail": {**nl_tail_item, "pos": orb_tokens + nl_tail_pos, "overlap_proof": nl_tail_overlap},
        },
        "multi_hop": {
            "alias": mh_alias,
            "ticket": mh_ticket,
            "commit": mh_commit,
            "flag": mh_flag,
            "expected_value": mh_value,
            "orb_positions": mh_orb_positions,
            "tail_pos": orb_tokens + mh_tail_pos,
        },
        "updates": {
            "orb1_key": upd_key,
            "v1": upd_v1,
            "v2": upd_v2,
            "v3": upd_v3,
            "positions": {"v1": p_v1, "v2": p_v2, "v3": p_v3},
            "as_of_after_v1": as_of_after_v1,
            "as_of_after_v2": as_of_after_v2,
            "cross_tier_key": tail_upd_key,
            "cross_v1": tupd_v1,
            "cross_v2": tupd_v2,
            "cross_v3": tupd_v3,
        },
    }


# ---------------------------------------------------------------------------
# Scoring Helpers (Strict Exact + Programmatic Verification)
# ---------------------------------------------------------------------------


def _matches_expected_groups(reply_lower: str, groups: Sequence[Sequence[str]]) -> bool:
    for grp in groups:
        if not any(tok.lower() in reply_lower for tok in grp):
            return False
    return True


def score_vt(reply: str, vt: Dict[str, Any]) -> Dict[str, Any]:
    obj = parse_json_obj(reply)
    val = str(obj.get("terminal_value") or "").strip()
    chain = obj.get("chain") if isinstance(obj.get("chain"), list) else []
    chain_str = " ".join(str(x) for x in chain)
    exact_val = vt["terminal_value"] in (val or reply)
    all_vars_in_chain = all(v in (chain_str or reply) for v in vt["vars"])
    return {
        "pass": bool(exact_val),
        "strict_chain_pass": bool(exact_val and all_vars_in_chain),
        "extracted_value": val,
        "expected_value": vt["terminal_value"],
        "all_5_vars_present": all_vars_in_chain,
        "reply_preview": reply[:320],
    }


def score_agg_mv(reply: str, agg: Dict[str, Any]) -> Dict[str, Any]:
    obj = parse_json_obj(reply)
    got_sum: Optional[int] = None
    raw_sum = obj.get("total_units")
    if isinstance(raw_sum, (int, float)):
        got_sum = int(round(raw_sum))
    elif isinstance(raw_sum, str) and re.search(r"-?\d+", raw_sum):
        got_sum = int(re.search(r"-?\d+", raw_sum).group(0))  # type: ignore[union-attr]
    sum_ok = got_sum == agg["expected_sum"]

    got_names = obj.get("sorted_shards")
    if isinstance(got_names, list):
        norm_names = [str(x).strip().upper() for x in got_names]
        sorted_ok = norm_names == agg["sorted_names"]
    else:
        sorted_ok = False

    min_name = str(obj.get("min_shard") or "").strip().upper()
    max_name = str(obj.get("max_shard") or "").strip().upper()
    minmax_ok = (min_name == agg["min_entry"]["name"] and max_name == agg["max_entry"]["name"])

    return {
        "pass": bool(sum_ok and sorted_ok and minmax_ok),
        "sum_ok": sum_ok,
        "sorted_ok": sorted_ok,
        "minmax_ok": minmax_ok,
        "got_sum": got_sum,
        "expected_sum": agg["expected_sum"],
        "got_sorted": got_names,
        "expected_sorted": agg["sorted_names"],
        "got_min_max": [min_name, max_name],
        "expected_min_max": [agg["min_entry"]["name"], agg["max_entry"]["name"]],
        "reply_preview": reply[:360],
    }


def score_nolima(reply: str, item: Dict[str, Any]) -> Dict[str, Any]:
    low = reply.lower()
    ok = _matches_expected_groups(low, item["expected_any"])
    return {
        "pass": ok,
        "label": item["label"],
        "overlap_proof": item["overlap_proof"],
        "reply_preview": reply[:320],
    }


def score_multi_hop(reply: str, mh: Dict[str, Any]) -> Dict[str, Any]:
    obj = parse_json_obj(reply)
    got_val = str(obj.get("flag_value") or "").strip()
    exact = mh["expected_value"] in (got_val or reply)
    intermediates = all(x in reply for x in (mh["ticket"], mh["commit"], mh["flag"]))
    return {
        "pass": bool(exact),
        "intermediates_present": intermediates,
        "extracted_value": got_val,
        "expected_value": mh["expected_value"],
        "reply_preview": reply[:320],
    }


def score_updates(
    reply_latest: str,
    reply_as_of_v1: str,
    reply_as_of_v2: str,
    reply_cross_latest: str,
    upd: Dict[str, Any],
) -> Dict[str, Any]:
    latest_ok = (upd["v3"] in reply_latest) and (upd["v1"] not in reply_latest) and (upd["v2"] not in reply_latest)
    as_of_v1_ok = (upd["v1"] in reply_as_of_v1) and (upd["v2"] not in reply_as_of_v1) and (upd["v3"] not in reply_as_of_v1)
    as_of_v2_ok = (upd["v2"] in reply_as_of_v2) and (upd["v3"] not in reply_as_of_v2)
    cross_ok = (upd["cross_v3"] in reply_cross_latest) and (upd["cross_v1"] not in reply_cross_latest) and (upd["cross_v2"] not in reply_cross_latest)
    future_leak = (upd["v2"] in reply_as_of_v1) or (upd["v3"] in reply_as_of_v1) or (upd["v3"] in reply_as_of_v2)
    return {
        "pass": bool(latest_ok and as_of_v1_ok and as_of_v2_ok and cross_ok and not future_leak),
        "latest_orb1_ok": latest_ok,
        "as_of_v1_ok": as_of_v1_ok,
        "as_of_v2_ok": as_of_v2_ok,
        "cross_tier_latest_ok": cross_ok,
        "future_leak": future_leak,
        "replies": {
            "latest": reply_latest[:200],
            "as_of_v1": reply_as_of_v1[:200],
            "as_of_v2": reply_as_of_v2[:200],
            "cross_latest": reply_cross_latest[:200],
        },
    }


# ---------------------------------------------------------------------------
# Server Launch & Readiness Helpers
# ---------------------------------------------------------------------------


def launch_glimmer_server(
    *,
    srv_bin: Path,
    lib_so: Path,
    model_dir: Path,
    dflash_dir: Optional[Path],
    splines_dir: Path,
    port: int,
    key_file: Path,
    log_path: Path,
    served_name: str,
    kv_mode: str,
    max_context: int,
    sess_dir: Path,
    hot_tail: int,
    photon_path: Optional[Path],
    photon_commit_hash: str = "0x4F52425300000001",
    default_max_tokens: int = 512,
    intrinsic_salience: bool = True,
) -> subprocess.Popen:
    check_port_free(port, label=served_name)
    cmd: List[str] = [
        str(srv_bin),
        "--arch", "glimmer",
        "--model-dir", str(model_dir),
        "--tokenizer-json", str(model_dir / "tokenizer.json"),
        "--lib-path", str(lib_so),
        "--splines-dir", str(splines_dir),
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key-file", str(key_file),
        "--mode", "neutr",
        "--hyperdrive", "superluminal",
        "--max-context", str(max_context),
        "--kv-dtype", "nvfp4",
        "--vmm-kv",
        "--kv-mode", kv_mode,
        "--max-slots", "1",
        "--prefill-chunk", "8192",
        "--prefix-cache-slots", "8",
        "--prefix-cache-max-mb", "8192",
        "--prefix-cache-gpu-slots", "1",
        "--prefix-cache-gpu-reserve", "6144",
        "--prefix-checkpoint-prompt-end", "every",
        "--default-max-tokens", str(default_max_tokens),
        "--qsa-threshold", "32768",
        "--orbital-lazy-prefill",
        "--orbital-lazy-budget", "4096",
        "--orbital-lazy-tail", str(hot_tail),
        "--orbital-session-dir", str(sess_dir),
    ]
    if dflash_dir is not None and dflash_dir.is_dir():
        cmd += ["--dflash2-dir", str(dflash_dir)]
    if photon_path is not None and photon_path.is_file():
        cmd += [
            "--photon", str(photon_path),
            "--photon-win", "8192",
            "--photon-tail", "4096",
            "--photon-commit-hash", photon_commit_hash,
        ]

    env = os.environ.copy()
    env.pop("STRATA_PROV_BIAS_PATH", None)
    env["STRATA_QSA4M_TOP_L3"] = "64"
    env["STRATA_QSA4M_TOP_L2"] = "128"
    env["STRATA_PHOTON_INTRINSIC_SALIENCE"] = "1" if intrinsic_salience else "0"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
    log_fh.close()
    _ACTIVE_PROCS.append(proc)
    return proc


def wait_server_ready(
    port: int,
    proc: subprocess.Popen,
    log_path: Path,
    headers: Dict[str, str],
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1600:] if log_path.is_file() else ""
            raise RuntimeError(f"Server exited early rc={proc.returncode}:\n{tail}")
        try:
            st, body, _ = http_json("GET", url, None, headers, timeout=5.0)
            if st == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return body
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for server on :{port}")


# ---------------------------------------------------------------------------
# 100M Streaming Ingest (Uniform Dense + Lexical) & Tail Builder
# ---------------------------------------------------------------------------


def _vec_to_list(v: Any, digits: int = 4) -> List[float]:
    if np is not None and isinstance(v, np.ndarray):
        return [round(float(x), digits) for x in v.tolist()]
    return [round(float(x), digits) for x in v]


def stream_ingest_100m_orb1_with_dense(
    *,
    base_url: str,
    sess_id: str,
    corpus: StreamingWikiCorpus,
    bg_embs_f16: Optional[Any],
    bg_chunk_offset: int,
    target_tokens: int,
    events: Sequence[Dict[str, Any]],
    embedder: Any,
    headers: Dict[str, str],
    embed_field: str = "embedding",
    dense_bg_stride: int = 1,
    batch_max_bytes: int = 1_500_000,
) -> Tuple[int, float, Dict[str, int], Dict[str, Any]]:
    """Stream `target_tokens` + task events into ORB1 with uniform BGE embeddings.

    Background chunks reuse pre-computed disk-cached float16 BGE vectors (indexed
    modulo `bg_embs_f16.shape[0]`); every task event is freshly encoded via
    `embedder.encode_passages`. Sends BOTH `dense_vec` and `embedding` (or the
    requested field) so older and newer server routes attach to DenseStore.
    """
    t0 = time.perf_counter()
    ev_sorted = sorted(events, key=lambda e: int(e["pos"]))
    ev_texts = [e["content"] for e in ev_sorted]
    ev_embs = embedder.encode_passages(ev_texts) if ev_texts else []

    n_bg_embs = int(bg_embs_f16.shape[0]) if (bg_embs_f16 is not None and len(bg_embs_f16) > 0) else 0
    ev_i = 0
    cur_tok = 0
    planted: Dict[str, int] = {}
    batch: List[Dict[str, Any]] = []
    batch_bytes = 0
    end_offset = 0
    bg_embs_sent = 0

    def flush() -> None:
        nonlocal batch, batch_bytes
        if not batch:
            return
        http_json_must_ok(
            "POST",
            f"{base_url}/v1/orbital/sessions/{sess_id}/append",
            {"messages": batch},
            headers,
            timeout=300,
        )
        batch = []
        batch_bytes = 0

    def post_event(ev_idx: int) -> None:
        nonlocal cur_tok
        ev = ev_sorted[ev_idx]
        planted[ev["label"]] = cur_tok
        et = corpus.estimate_tokens(ev["content"])
        msg: Dict[str, Any] = {"role": ev["role"], "content": ev["content"], "tokens": et}
        if ev.get("embed", True):
            vec_list = _vec_to_list(ev_embs[ev_idx])
            msg[embed_field] = vec_list
            if embed_field != "dense_vec":
                msg["dense_vec"] = vec_list
        resp, _ = http_json_must_ok(
            "POST",
            f"{base_url}/v1/orbital/sessions/{sess_id}/append",
            {"messages": [msg]},
            headers,
            timeout=300,
        )
        cur_tok = int(resp.get("total_tokens", cur_tok + et))

    if target_tokens > 0:
        for doc_txt, doc_toks, idx_in_pass, next_off in corpus.iter_docs(start_offset=0):
            end_offset = next_off
            while ev_i < len(ev_sorted) and cur_tok >= int(ev_sorted[ev_i]["pos"]):
                flush()
                post_event(ev_i)
                ev_i += 1
            item: Dict[str, Any] = {"role": "document", "content": doc_txt, "tokens": doc_toks}
            if n_bg_embs > 0 and (idx_in_pass % max(1, dense_bg_stride) == 0):
                vec_list = _vec_to_list(bg_embs_f16[(bg_chunk_offset + idx_in_pass) % n_bg_embs])
                item[embed_field] = vec_list
                bg_embs_sent += 1
            batch.append(item)
            batch_bytes += len(doc_txt) + (3200 if embed_field in item else 64)
            cur_tok += doc_toks
            if batch_bytes >= batch_max_bytes or len(batch) >= 1024 or cur_tok >= target_tokens:
                flush()
            if cur_tok >= target_tokens:
                break

    flush()
    while ev_i < len(ev_sorted):
        post_event(ev_i)
        ev_i += 1

    dt = time.perf_counter() - t0
    stats, _ = http_json_must_ok(
        "GET", f"{base_url}/v1/orbital/sessions/{sess_id}", None, headers, timeout=60
    )
    stats["bg_embs_sent"] = bg_embs_sent
    gc.collect()
    return end_offset, dt, planted, stats


def build_disjoint_live_tail(
    corpus: StreamingWikiCorpus,
    start_offset: int,
    tail_target_tokens: int,
    events: Sequence[Dict[str, Any]],
    chunk_tokens: int = 64_000,
    embedder: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, Dict[str, int], int]:
    """Build a disjoint ~1M-token live prompt tail (plain + uniformly BGE-embedded parts).

    Returns `(plain_tail_msgs, dense_tail_msgs, tail_toks, planted, end_offset)`:
      - `plain_tail_msgs`: identical text concatenated per `chunk_tokens` user message (compact JSON).
      - `dense_tail_msgs`: exact same text split into uniform `content` text parts
        `{"type": "text", "text": "<~350-tok passage>\n", "embedding": [...]}` where EVERY
        background WikiText passage AND EVERY task passage is embedded uniformly with
        `BAAI/bge-small-en-v1.5` (zero needle special-casing!). Because `glimmer_template.zig`
        concatenates text parts verbatim, the rendered prompt tokens are bit-for-bit identical
        to `plain_tail_msgs` while letting the server map exact byte spans -> L1 32-tok blocks
        for dense-assisted PHOTON Stage-3b exact refresh!
    """
    ev_sorted = sorted(events, key=lambda e: int(e["pos"]))
    ev_i = 0
    # Collect `(is_new_msg, passage_text)` groups matching `chunk_tokens` boundaries
    msg_groups: List[List[str]] = []
    cur_parts: List[str] = []
    cur_toks = 0
    tail_toks = 0
    planted: Dict[str, int] = {}
    end_offset = start_offset

    for doc_txt, doc_toks, _idx, next_off in corpus.iter_docs(start_offset=start_offset):
        end_offset = next_off
        while ev_i < len(ev_sorted) and tail_toks >= int(ev_sorted[ev_i]["pos"]):
            ev = ev_sorted[ev_i]
            planted[ev["label"]] = tail_toks
            cur_parts.append(ev["content"])
            ta = corpus.estimate_tokens(ev["content"])
            tail_toks += ta
            cur_toks += ta
            ev_i += 1
        cur_parts.append(doc_txt)
        tail_toks += doc_toks
        cur_toks += doc_toks
        if cur_toks >= chunk_tokens or tail_toks >= tail_target_tokens:
            msg_groups.append(cur_parts)
            cur_parts = []
            cur_toks = 0
        if tail_toks >= tail_target_tokens:
            break

    while ev_i < len(ev_sorted):
        ev = ev_sorted[ev_i]
        planted[ev["label"]] = tail_toks
        cur_parts.append(ev["content"])
        tail_toks += corpus.estimate_tokens(ev["content"])
        ev_i += 1

    if cur_parts:
        msg_groups.append(cur_parts)

    plain_tail_msgs: List[Dict[str, Any]] = [
        {"role": "user", "content": "\n".join(parts)} for parts in msg_groups
    ]

    if embedder is None:
        return plain_tail_msgs, plain_tail_msgs, tail_toks, planted, end_offset

    # Uniformly embed ALL ~2,800 live-tail passages (both background and task events)
    flat_texts: List[str] = [p for parts in msg_groups for p in parts]
    flat_embs = embedder.encode_passages(flat_texts)
    dense_tail_msgs: List[Dict[str, Any]] = []
    pos_e = 0
    for parts in msg_groups:
        content_parts: List[Dict[str, Any]] = []
        n_p = len(parts)
        for pi, ptxt in enumerate(parts):
            # Preserve exact "\n".join(parts) byte-for-byte text parity with plain_tail_msgs
            seg_txt = ptxt + ("\n" if pi + 1 < n_p else "")
            content_parts.append(
                {
                    "type": "text",
                    "text": seg_txt,
                    "embedding": _vec_to_list(flat_embs[pos_e], digits=4),
                }
            )
            pos_e += 1
        dense_tail_msgs.append({"role": "user", "content": content_parts})

    return plain_tail_msgs, dense_tail_msgs, tail_toks, planted, end_offset


# ---------------------------------------------------------------------------
# Single-Run Execution Across All 5 Standard Long-Context Tasks
# ---------------------------------------------------------------------------


def execute_single_100m_run(
    *,
    run_idx: int,
    seed: int,
    args: argparse.Namespace,
    corpus: StreamingWikiCorpus,
    bg_embs_f16: Optional[Any],
    embedder: Any,
    base_url: str,
    model_name: str,
    headers: Dict[str, str],
    out_jsonl: Optional[Path],
) -> Dict[str, Any]:
    """Run one fresh, independent 100M-token session across all 5 task families."""
    scenario = build_run_scenario(run_idx, seed, args.orb_tokens, args.tail_tokens)
    sess_id = f"std100m_r{run_idx + 1}_{seed}"

    # Create fresh isolated ORB1 session
    http_json_must_ok("POST", f"{base_url}/v1/orbital/sessions", {"session_id": sess_id}, headers, timeout=60)
    try:
        bg_offset = (run_idx * 4099) % max(1, int(bg_embs_f16.shape[0]) if bg_embs_f16 is not None else 1)
        end_off, ing_s, planted_orb, orb_stats = stream_ingest_100m_orb1_with_dense(
            base_url=base_url,
            sess_id=sess_id,
            corpus=corpus,
            bg_embs_f16=bg_embs_f16,
            bg_chunk_offset=bg_offset,
            target_tokens=args.orb_tokens,
            events=scenario["orb_events"],
            embedder=embedder,
            headers=headers,
            dense_bg_stride=args.dense_bg_stride,
        )

        # Build disjoint ~1M live tail (both plain AND uniformly BGE-embedded parts)
        tail_msgs, dense_tail_msgs, tail_est_toks, planted_tail, _ = build_disjoint_live_tail(
            corpus, end_off, args.tail_tokens, scenario["tail_events"], embedder=embedder
        )

        sys_msg = {
            "role": "system",
            "content": (
                "You are a precise long-context verifier. Answer strictly from the "
                "provided conversation and ORBITAL_SESSION_MEMORY records. Never fabricate."
            ),
        }

        def chat_query(
            question: str,
            *,
            include_tail: bool = False,
            use_dense_tail: bool = False,
            as_of_tokens: Optional[int] = None,
            top_k: int = 32,
            max_hops: int = 6,
            recall_budget_tokens: int = 8192,
            query_vec: Optional[List[float]] = None,
            query_vecs: Optional[List[List[float]]] = None,
            tail_dense_top_k: Optional[int] = None,
            dense_margin: Optional[float] = None,
            max_tokens: int = 256,
            timeout: float = 1200.0,
            use_orbital_session: bool = True,
        ) -> Tuple[str, Dict[str, Any], float]:
            msgs: List[Dict[str, Any]] = [sys_msg]
            if include_tail:
                msgs.extend(dense_tail_msgs if use_dense_tail else tail_msgs)
            msgs.append({"role": "user", "content": question})
            payload: Dict[str, Any] = {
                "model": model_name,
                "messages": msgs,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "max_tokens": max_tokens,
                "stream": False,
            }
            if use_orbital_session:
                payload.update(
                    {
                        "orbital_session_id": sess_id,
                        "orbital_top_k": top_k,
                        "orbital_max_hops": max_hops,
                        "orbital_recall_budget_tokens": recall_budget_tokens,
                        "orbital_hot_tail_tokens": (args.tail_tokens + 65_536) if include_tail else 8192,
                        "orbital_memory_after_tail": include_tail,
                    }
                )
                if as_of_tokens is not None:
                    payload["orbital_as_of_tokens"] = int(as_of_tokens)
            if query_vec is not None:
                payload["orbital_query_vec"] = query_vec
            if query_vecs is not None:
                payload["orbital_query_vecs"] = query_vecs
            if tail_dense_top_k is not None:
                payload["orbital_tail_dense_top_k"] = int(tail_dense_top_k)
            if dense_margin is not None:
                payload["orbital_dense_margin"] = float(dense_margin)
            resp, dt = http_json_must_ok(
                "POST", f"{base_url}/v1/chat/completions", payload, headers, timeout=timeout
            )
            return extract_reply_text(resp), resp.get("usage") or {}, dt

        # Freshly encode all task queries with BGE-small-en-v1.5 (uniformly for ORB1 + live tail)
        vt = scenario["vt"]
        agg = scenario["agg_mv"]
        mh = scenario["multi_hop"]
        upd = scenario["updates"]

        nl_orb_q = scenario["nolima"]["orb1"]["question"]
        nl_tail_q = scenario["nolima"]["live_tail"]["question"]
        agg_tail_q_emb = (
            f"{agg['batch_tag']} Ledger entry shard allocated_units batch {agg['batch_tag']}"
        )
        q_vecs = embedder.encode_queries([nl_orb_q, nl_tail_q, agg_tail_q_emb])
        nl_orb_qvec = _vec_to_list(q_vecs[0], digits=4)
        nl_tail_qvec = _vec_to_list(q_vecs[1], digits=4)
        agg_qvec = _vec_to_list(q_vecs[2], digits=4)

        # Warm the 1M live-tail KV prefix ONCE cleanly (without per-query ORB1 memory
        # inserted before the final message) so the server's GPU/RAM prefix cache saves
        # the exact `[sys_msg, *tail_msgs]` 1M-token KV prefix. Note: for dense-assisted
        # PHOTON Stage-3b turns (NoLiMa tail & AGG_MV), we run BEFORE warmup or with
        # `use_dense_tail=True` so PHOTON Stage-3b refreshes those exact 1M-tail spans at 1x!
        # Run dense-assisted Stage-3b turns FIRST when live-tail needs 1x Stage-3b refresh
        # (and prefix-cached turns share the 1M tail afterward).

        # 1. NoLiMa Zero-Overlap Rewording (Live 1M Tail — Dense-Assisted PHOTON Stage-3b!)
        #    Uses uniformly BGE-embedded 1M live-tail passages + `orbital_query_vec` so the
        #    server maps top dense passages -> exact L1 32-tok blocks in GlimmerOrbitalForcedBlocks
        #    and PHOTON Stage-3b refreshes them at 1x lossless precision (ZERO keyword overlap!).
        nl_tail_reply, nl_tail_usage, nl_tail_s = chat_query(
            f"Answer concisely and verbatim from the earlier conversation messages: {nl_tail_q}",
            include_tail=True,
            use_dense_tail=True,
            use_orbital_session=False,
            query_vec=nl_tail_qvec,
            tail_dense_top_k=16,
            dense_margin=0.12,
            max_tokens=128,
            timeout=2400.0,
        )
        nl_tail_res = score_nolima(nl_tail_reply, scenario["nolima"]["live_tail"])

        # 2. RULER Multi-Part Aggregation (7 scattered ledger entries: 5 ORB1 + 2 live 1M tail)
        #    Uses BOTH lexical ORBS (`batch_tag`) AND dense-assisted Stage-3b (`agg_qvec`) so
        #    both live-tail ledger entries refresh at 1x precision alongside all 5 ORB1 entries!
        agg_q = (
            f"Find ALL 7 ledger entries for batch {agg['batch_tag']} across BOTH ORBITAL_SESSION_MEMORY "
            f"and the conversation messages (entries #1 through #7, each having shard and allocated_units). "
            f"Add all 7 allocated_units values into a single computed integer (NEVER write an expression like a+b). "
            f"Return ONLY valid JSON with exact keys: "
            f"{{\"total_units\": <single integer>, \"sorted_shards\": [<7 alphabetical shard names>], "
            f"\"min_shard\": \"<shard with smallest allocated_units>\", "
            f"\"max_shard\": \"<shard with largest allocated_units>\"}}."
        )
        agg_reply, agg_usage, agg_s = chat_query(
            agg_q,
            include_tail=True,
            use_dense_tail=True,
            top_k=32,
            max_hops=3,
            recall_budget_tokens=4096,
            query_vec=agg_qvec,
            tail_dense_top_k=16,
            dense_margin=0.12,
            max_tokens=256,
            timeout=2400.0,
        )
        agg_res = score_agg_mv(agg_reply, agg)

        # 3. RULER Variable Tracking (5-hop: hops 1..4 ORB1 + hop 5 live 1M tail)
        vt_q = (
            f"Follow the 5-hop variable assignment chain in scope {vt['prefix']} starting from {vt['start_var']} "
            f"across both ORBITAL_SESSION_MEMORY and the conversation. "
            f"Return ONLY valid JSON with exact keys: "
            f"{{\"chain\": [\"...\", ...], \"terminal_value\": \"<exact final assigned value>\"}}."
        )
        vt_reply, vt_usage, vt_s = chat_query(
            vt_q,
            include_tail=True,
            top_k=32,
            max_hops=6,
            recall_budget_tokens=4096,
            max_tokens=192,
            timeout=2400.0,
        )
        vt_res = score_vt(vt_reply, vt)

        # 4. Cross-Corpus Multi-Hop (4-hop: hops 1..3 ORB1 + hop 4 live 1M tail)
        mh_q = (
            f"Trace service alias {mh['alias']} across ORBITAL_SESSION_MEMORY and the conversation "
            f"to its incident ticket, git revision commit, runtime feature flag, and exact assigned flag value. "
            f"Return ONLY valid JSON with exact keys: "
            f"{{\"ticket\": \"...\", \"commit\": \"...\", \"flag\": \"...\", \"flag_value\": \"...\"}}."
        )
        mh_reply, _, mh_s = chat_query(
            mh_q,
            include_tail=True,
            top_k=32,
            max_hops=5,
            recall_budget_tokens=4096,
            max_tokens=192,
            timeout=2400.0,
        )
        mh_res = score_multi_hop(mh_reply, mh)

        # 5. Pure Cold 99M ORB1 NoLiMa Zero-Overlap Query (BGE-small-en-v1.5 Dense RRF, <=384-tok chunks)
        nl_orb_reply, _, nl_orb_s = chat_query(
            f"Answer concisely using only ORBITAL_SESSION_MEMORY: {nl_orb_q}",
            include_tail=False,
            top_k=24,
            max_hops=1,
            recall_budget_tokens=12288,
            query_vec=nl_orb_qvec,
            dense_margin=0.10,
            max_tokens=128,
            timeout=180.0,
        )
        nl_orb_res = score_nolima(nl_orb_reply, scenario["nolima"]["orb1"])

        # 6. Temporal Fact Updates (ORB1 latest + historical as_of v1/v2 + cross-tier live tail v3)
        upd_q = (
            f"What is the active value of {upd['orb1_key']}? "
            f"Reply with ONLY the exact value string and nothing else."
        )
        r_upd_latest, _, _ = chat_query(upd_q, include_tail=False, as_of_tokens=None, top_k=16, max_hops=2, max_tokens=64)
        r_upd_v1, _, _ = chat_query(
            upd_q,
            include_tail=False,
            as_of_tokens=int(planted_orb.get("upd_v1", upd["positions"]["v1"])) + max(500, (upd["as_of_after_v1"] - upd["positions"]["v1"])),
            top_k=16,
            max_hops=2,
            max_tokens=64,
        )
        r_upd_v2, _, _ = chat_query(
            upd_q,
            include_tail=False,
            as_of_tokens=int(planted_orb.get("upd_v2", upd["positions"]["v2"])) + max(500, (upd["as_of_after_v2"] - upd["positions"]["v2"])),
            top_k=16,
            max_hops=2,
            max_tokens=64,
        )
        cross_upd_reply, _, cross_upd_s = chat_query(
            f"What is the current latest authoritative value of {upd['cross_tier_key']} after all overrides "
            f"across ORBITAL_SESSION_MEMORY and the conversation? Reply with ONLY the exact value string.",
            include_tail=True,
            top_k=16,
            max_hops=2,
            recall_budget_tokens=2048,
            max_tokens=64,
            timeout=2400.0,
        )
        upd_res = score_updates(r_upd_latest, r_upd_v1, r_upd_v2, cross_upd_reply, upd)

        comb_usage = vt_usage or agg_usage or nl_tail_usage
        comb_s = nl_tail_s + agg_s + vt_s + mh_s + cross_upd_s

        tasks_map = {
            "ruler_vt_5hop": vt_res,
            "ruler_agg_mv_7part": agg_res,
            "nolima_orb1_zero_overlap": nl_orb_res,
            "nolima_tail_zero_overlap": nl_tail_res,
            "multi_hop_4hop_cross_tier": mh_res,
            "temporal_updates_and_as_of": upd_res,
        }
        n_pass = sum(1 for v in tasks_map.values() if v.get("pass"))
        n_total = len(tasks_map)

        run_receipt = {
            "run_idx": run_idx,
            "seed": seed,
            "session_id": sess_id,
            "architecture_honest": (
                "Two-tier/Three-tier hybrid: ~99M persistent ORB1 NVMe (lexical+entity+BGE-small-en-v1.5 dense) "
                "+ ~1M live GPU KV (PHOTON C=8 / QSA-4M); NOT 100M dense quadratic attention."
            ),
            "scale": {
                "orb1_tokens": int(orb_stats.get("total_tokens", 0)),
                "orb1_records": int(orb_stats.get("total_records", 0)),
                "orb1_dense_records": int(orb_stats.get("dense_records", 0)),
                "orb1_dense_dim": int(orb_stats.get("dense_dim", 0)),
                "orb1_spill_mib": round(float(orb_stats.get("spill_bytes", 0)) / (1024.0 * 1024.0), 2),
                "orb1_ingest_s": round(ing_s, 2),
                "live_tail_est_tokens": tail_est_toks,
                "live_gpu_prompt_tokens": int(comb_usage.get("prompt_tokens", 0)),
                "combined_total_tokens": int(orb_stats.get("total_tokens", 0)) + int(comb_usage.get("prompt_tokens", 0)),
                "combined_query_wall_s": round(comb_s, 2),
                "nolima_orb1_query_wall_s": round(nl_orb_s, 3),
            },
            "planted_orb1": planted_orb,
            "planted_tail": planted_tail,
            "tasks": tasks_map,
            "tasks_passed": n_pass,
            "tasks_total": n_total,
            "pass": (n_pass == n_total),
        }
        append_jsonl(out_jsonl, {"event": "run_complete", **run_receipt})
        return run_receipt
    finally:
        try:
            http_json("DELETE", f"{base_url}/v1/orbital/sessions/{sess_id}", None, headers, timeout=60)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Offline Self-Test (Pure Stdlib, Zero GPU)
# ---------------------------------------------------------------------------


def run_offline_self_test() -> int:
    """Validate port guard, NoLiMa 0-overlap assertions, scenario builder, and scorers."""
    for bad_port in sorted(FORBIDDEN_PORTS):
        try:
            validate_port_allowed(bad_port)
            raise AssertionError(f"Forbidden port :{bad_port} was NOT rejected!")
        except RuntimeError:
            pass
    validate_port_allowed(8091)

    # Verify EVERY NoLiMa pair in the bank passes strict zero-overlap assertion
    for item in NOLIMA_CORPUS_BANK:
        proof = assert_zero_lexical_overlap(item["fact"], item["question"], item["id"])
        assert proof["shared_content_words"] == 0 and proof["shared_4char_stems"] == 0

    # Verify negative overlap detector actually catches shared words & 4-char stems
    for bad_fact, bad_q in (
        ("The diesel generator froze.", "Why did the generator stop?"),
        ("Valves corroded in winter.", "What caused corrosion overnight?"),
    ):
        caught = False
        try:
            assert_zero_lexical_overlap(bad_fact, bad_q, "neg_check")
        except AssertionError:
            caught = True
        assert caught, f"Overlap detector missed ({bad_fact!r}, {bad_q!r})"

    # Generate 3 independent multi-run scenarios & verify scoring on exact synthetic replies
    scenarios = [
        build_run_scenario(i, DEFAULT_BASE_SEED + i * 7919, 99_000_000, 1_000_000)
        for i in range(3)
    ]
    assert len({s["vt"]["terminal_value"] for s in scenarios}) == 3
    assert len({s["agg_mv"]["expected_sum"] for s in scenarios}) >= 2
    assert len({s["multi_hop"]["expected_value"] for s in scenarios}) == 3

    s0 = scenarios[0]
    assert score_vt(
        json.dumps({"chain": s0["vt"]["vars"], "terminal_value": s0["vt"]["terminal_value"]}),
        s0["vt"],
    )["strict_chain_pass"]
    assert score_agg_mv(
        json.dumps(
            {
                "total_units": s0["agg_mv"]["expected_sum"],
                "sorted_shards": s0["agg_mv"]["sorted_names"],
                "min_shard": s0["agg_mv"]["min_entry"]["name"],
                "max_shard": s0["agg_mv"]["max_entry"]["name"],
            }
        ),
        s0["agg_mv"],
    )["pass"]
    assert score_multi_hop(
        json.dumps(
            {
                "ticket": s0["multi_hop"]["ticket"],
                "commit": s0["multi_hop"]["commit"],
                "flag": s0["multi_hop"]["flag"],
                "flag_value": s0["multi_hop"]["expected_value"],
            }
        ),
        s0["multi_hop"],
    )["pass"]
    upd = s0["updates"]
    assert score_updates(upd["v3"], upd["v1"], upd["v2"], upd["cross_v3"], upd)["pass"]
    assert not score_updates(upd["v3"], upd["v3"], upd["v2"], upd["cross_v3"], upd)["pass"]  # future leak rejected

    # Verify streaming corpus + hash fallback embedder + sweep cleanup
    with tempfile.TemporaryDirectory(prefix="bench_100m_selftest_") as td:
        td_p = Path(td)
        wiki_p = td_p / "mini_wiki.txt"
        line = "Atmospheric telemetry across northern observatories remained stable through autumn.\n"
        wiki_p.write_text(line * 600, encoding="utf-8")
        corpus = StreamingWikiCorpus(wiki_p, doc_target_bytes=2048)
        emb = HashFallbackEmbedder()
        msgs, dense_msgs, est_t, planted, _ = build_disjoint_live_tail(
            corpus, 0, 4096, s0["tail_events"], chunk_tokens=2048, embedder=emb
        )
        assert msgs and dense_msgs and est_t >= 4096 and len(planted) == len(s0["tail_events"])
        assert isinstance(dense_msgs[0]["content"], list) and "embedding" in dense_msgs[0]["content"][0]
        # Verify exact text byte parity between plain and dense content-part messages!
        for pm, dm in zip(msgs, dense_msgs):
            joined = "".join(p["text"] for p in dm["content"])
            assert joined == pm["content"], "Dense tail content parts must match plain text byte-for-byte"
        vecs = emb.encode_queries([s0["nolima"]["orb1"]["question"]])
        assert len(vecs) == 1 and len(vecs[0]) == BGE_DIM
        (td_p / "dummy.orb1").write_bytes(b"x")
        cl = sweep_orbital_files([td_p])
        assert cl["clean"] and cl["removed_count"] == 1

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "forbidden_ports_checked": len(FORBIDDEN_PORTS),
                "nolima_bank_pairs_verified": len(NOLIMA_CORPUS_BANK),
                "scenarios_checked": len(scenarios),
                "process_rss_mib": get_process_rss_mib(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_stage_dir() -> Path:
    return _repo_root() / "benchmarks"


def build_arg_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    home = Path.home()
    stage = _default_stage_dir()
    ap = argparse.ArgumentParser(
        description=(
            "Standard 100M-Token Multi-Run Long-Context Benchmark (:8091 Superluminal): "
            "RULER VT (5-hop), RULER Multi-Part Aggregation (7-part), NoLiMa Zero-Overlap "
            "Rewordings (uniform BGE-small-en-v1.5), Cross-Tier 4-Hop, and Temporal Updates + as_of."
        )
    )
    ap.add_argument("--self-test", action="store_true", help="Zero-GPU offline self-test.")
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Independent randomized runs (default: 3).")
    ap.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED, help="Base RNG seed (run i uses base_seed + i*7919).")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="Isolated superluminal port (default: 8091).")
    ap.add_argument("--arch-label", default="glimmer_100m", help="Hardware/arch receipt label.")

    ap.add_argument("--orb-tokens", type=int, default=DEFAULT_ORB_TOKENS, help="Cold ORB1 tokens per run (default: 99000000).")
    ap.add_argument("--tail-tokens", type=int, default=DEFAULT_TAIL_TOKENS, help="Live GPU tail tokens per run (default: 1000000).")
    ap.add_argument("--max-context", type=int, default=1_200_000, help="Server GPU max-context (default: 1200000).")
    ap.add_argument("--kv-mode", default="orbital-qsa", choices=("orbital-qsa", "orbital-kivi2"), help="GPU KV mode.")
    ap.add_argument("--no-photon", action="store_true", help="Disable PHOTON C=8 on live tail.")
    ap.add_argument("--no-salience", action="store_true", help="Disable STRATA_PHOTON_INTRINSIC_SALIENCE=1.")

    ap.add_argument("--srv-bin", default=str(repo / "zig" / "zig-out" / "bin" / "strata-openai-server"), help="Path to strata-openai-server.")
    ap.add_argument("--lib-so", default=str(repo / "engines" / "glimmer" / "libstrata_glimmer_cuda.so"), help="Path to superluminal libglimmer .so.")
    ap.add_argument("--model-dir", default=str(home / "models" / "Muse-Glimmer-1.5-30B-NVFP4"), help="Glimmer NVFP4 model dir.")
    ap.add_argument("--dflash-dir", default=str(home / "models" / "Muse-Glimmer-1.5-30B-NVFP4-assistant"), help="Optional DFlash-2 dir.")
    ap.add_argument("--splines-dir", default=str(repo / "splines"), help="Frozen splines dir.")
    ap.add_argument("--photon-path", default=os.environ.get("STRATA_PHOTON_PATH", ""), help="PHOTON C=8 GHF1 path.")
    ap.add_argument("--wiki-path", default=os.environ.get("NEUTR_WIKITEXT_PATH", ""), help="WikiText-103 corpus path.")

    ap.add_argument("--bge-model-dir", default="", help="Optional local BAAI/bge-small-en-v1.5 snapshot path.")
    ap.add_argument("--bge-device", default="auto", choices=("auto", "cpu", "cuda"), help="Device for BGE embedding pass (default: auto).")
    ap.add_argument("--bge-cache-dir", default=str(stage / "bge_cache"), help="Disk cache for background WikiText BGE float16 shards.")
    ap.add_argument("--doc-target-bytes", type=int, default=DEFAULT_DOC_TARGET_BYTES, help="Background chunk size in bytes (~1600 B ~= 350 tok <= 384-tok BGE window).")
    ap.add_argument("--dense-bg-stride", type=int, default=1, help="Embed every Nth background chunk into ORB1 DenseStore (default: 1 = ALL chunks).")

    ap.add_argument("--sess-dir", default=str(stage / "orbital_sessions_100m_std"), help="Isolated session directory (swept on exit).")
    ap.add_argument("--out-dir", default=str(stage / "receipts"), help="Server log & receipt output dir.")
    ap.add_argument("--out-json", default=str(stage / "receipts" / "bench_100m_standard_eval_receipt.json"), help="Final aggregated JSON receipt.")
    ap.add_argument("--out-jsonl", default=str(stage / "receipts" / "bench_100m_standard_eval_stream.jsonl"), help="Per-run JSONL stream.")
    return ap


def aggregate_multi_run_results(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    task_names = [
        "ruler_vt_5hop",
        "ruler_agg_mv_7part",
        "nolima_orb1_zero_overlap",
        "nolima_tail_zero_overlap",
        "multi_hop_4hop_cross_tier",
        "temporal_updates_and_as_of",
    ]
    per_task: Dict[str, Any] = {}
    for tn in task_names:
        passed = sum(1 for r in runs if r["tasks"][tn]["pass"])
        n = len(runs)
        per_task[tn] = {
            "passed": passed,
            "total": n,
            "pass_rate": round(passed / n, 4) if n else 0.0,
        }
    tot_passed = sum(r["tasks_passed"] for r in runs)
    tot_tasks = sum(r["tasks_total"] for r in runs)
    comb_toks = [r["scale"]["combined_total_tokens"] for r in runs]
    comb_s = [r["scale"]["combined_query_wall_s"] for r in runs]
    ing_s = [r["scale"]["orb1_ingest_s"] for r in runs]
    return {
        "n_runs": len(runs),
        "all_runs_perfect": all(r["pass"] for r in runs),
        "overall_tasks_passed": tot_passed,
        "overall_tasks_total": tot_tasks,
        "overall_pass_rate": round(tot_passed / tot_tasks, 4) if tot_tasks else 0.0,
        "per_task": per_task,
        "median_combined_tokens": int(statistics.median(comb_toks)) if comb_toks else 0,
        "median_orb1_ingest_s": round(statistics.median(ing_s), 2) if ing_s else 0.0,
        "median_combined_query_wall_s": round(statistics.median(comb_s), 2) if comb_s else 0.0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    _install_signal_handlers()
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_offline_self_test()

    if args.runs < 1:
        ap.error("--runs must be >= 1")
    validate_port_allowed(args.port, "--port")

    wiki_p = Path(args.wiki_path)
    if not wiki_p.is_file():
        raise FileNotFoundError(f"WikiText-103 corpus not found: {wiki_p}")
    corpus = StreamingWikiCorpus(wiki_p, doc_target_bytes=args.doc_target_bytes)

    sess_dir = Path(args.sess_dir).resolve()
    sess_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(sess_dir, 0o700)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json).resolve()
    out_jsonl = Path(args.out_jsonl).resolve() if args.out_jsonl else None

    work_tmp = Path(tempfile.mkdtemp(prefix="neutr_100m_std_")).resolve()
    _CLEANUP_DIRS.append(work_tmp)
    _SESS_DIRS_TO_SWEEP.extend([sess_dir, work_tmp])

    # Step 1: Precompute / load disk-cached BGE-small-en-v1.5 background shard embeddings
    # BEFORE booting the 30B Glimmer server so BGE can use full GPU speed cleanly with 0 contention!
    bge_dir = Path(args.bge_model_dir) if args.bge_model_dir else None
    embedder = BgeEmbedder(model_path=bge_dir, device=args.bge_device)
    bg_cache_npy, bg_n_chunks, bg_cache_build_s = corpus.ensure_background_embedding_cache(
        Path(args.bge_cache_dir).resolve(), embedder, start_offset=0
    )
    # After background cache is built, move/re-open on CPU if BGE was on CUDA so GPU is 100% free for Glimmer!
    if embedder.device.startswith("cuda"):
        embedder.close()
        embedder = BgeEmbedder(model_path=bge_dir, device="cpu")

    assert np is not None
    bg_embs_f16 = np.load(str(bg_cache_npy), mmap_mode="r")

    ephem_key = secrets.token_urlsafe(24)
    key_file = (work_tmp / "ephem_api_key.txt").resolve()
    fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (ephem_key + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(key_file, 0o600)
    _CLEANUP_FILES.append(key_file)
    headers = {"Authorization": f"Bearer {ephem_key}", "Content-Type": "application/json"}

    served_name = f"glimmer-std100m-{args.kv_mode}"
    log_path = out_dir / f"bench_100m_std_{args.kv_mode}.log"
    base_url = f"http://127.0.0.1:{args.port}"

    receipt: Dict[str, Any] = {
        "schema_version": "standard_100m_multi_run_eval_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arch_label": args.arch_label,
        "port": args.port,
        "kv_mode": args.kv_mode,
        "photon_enabled": (not args.no_photon),
        "intrinsic_salience": (not args.no_salience),
        "config": {
            "runs": args.runs,
            "base_seed": args.base_seed,
            "orb_tokens_target": args.orb_tokens,
            "tail_tokens_target": args.tail_tokens,
            "dense_bg_stride": args.dense_bg_stride,
            "bge_model": BGE_MODEL_ID,
            "bge_bg_chunks_cached": bg_n_chunks,
            "bge_cache_build_s": round(bg_cache_build_s, 2),
        },
        "corpus": {
            "wiki_path": str(wiki_p),
            "wiki_sha256": corpus.sha256,
            "wiki_bytes": corpus.file_bytes,
        },
        "runs": [],
    }

    proc: Optional[subprocess.Popen] = None
    try:
        proc = launch_glimmer_server(
            srv_bin=Path(args.srv_bin),
            lib_so=Path(args.lib_so),
            model_dir=Path(args.model_dir),
            dflash_dir=Path(args.dflash_dir) if args.dflash_dir else None,
            splines_dir=Path(args.splines_dir),
            port=args.port,
            key_file=key_file,
            log_path=log_path,
            served_name=served_name,
            kv_mode=args.kv_mode,
            max_context=args.max_context,
            sess_dir=sess_dir,
            hot_tail=args.tail_tokens + 131_072,
            photon_path=None if args.no_photon else Path(args.photon_path),
            intrinsic_salience=(not args.no_salience),
        )
        wait_server_ready(args.port, proc, log_path, headers)

        for r_i in range(args.runs):
            seed = args.base_seed + r_i * 7919
            r_res = execute_single_100m_run(
                run_idx=r_i,
                seed=seed,
                args=args,
                corpus=corpus,
                bg_embs_f16=bg_embs_f16,
                embedder=embedder,
                base_url=base_url,
                model_name=served_name,
                headers=headers,
                out_jsonl=out_jsonl,
            )
            receipt["runs"].append(r_res)
            receipt["summary"] = aggregate_multi_run_results(receipt["runs"])
            out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        stop_proc(proc)
        embedder.close()
        cleanup_res = sweep_orbital_files([sess_dir, work_tmp])
        receipt["cleanup"] = cleanup_res
        receipt["peak_rss_mib"] = get_peak_rss_mib()
        receipt["summary"] = aggregate_multi_run_results(receipt["runs"])
        receipt["passed"] = bool(
            receipt["runs"] and receipt["summary"]["all_runs_perfect"] and cleanup_res["clean"]
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "PASS" if receipt["passed"] else "FAIL",
                    "summary": receipt["summary"],
                    "out_json": str(out_json),
                    "cleanup": cleanup_res,
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )

    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
