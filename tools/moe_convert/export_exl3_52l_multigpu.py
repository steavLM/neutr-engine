#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Wave 8 / Wave 9 Multi-GPU Sharded 52-Layer E_8 / EXL3-H128 Exporter & Real 52-Layer KL Evaluator
for Meta Muse Glimmer 1.5 (30B NVFP4 -> 2.58-2.90 bpw MLP + NVFP4 Attn/LM-Head = 9.94-10.77 GB, :8086 ONLY).

Architecture & Isolation Guarantees:
  1. Reuses exact mathematical primitives from `quantize_glimmer_exl3_h128.py`:
       - Exact two-sided zero-pad Block-H_128 Hadamard rotation (H=52*128, I=156*128)
       - Exact Conway-Sloane (1982) E_8 Gosset lattice spherical VQ (17/19/22/25-bit shells)
         incl. Wave 9 intermediate 22-bit (2.875 bpw, m_max=15, ||y||^2<=30, 3,721,681 pts, +1.98 dB over 19b)
       - Exact bijective DP lexicographic E8SphericalCodec + bit-exact GPU/CPU prefix-table accelerator
       - Exact Ledoit-Wolf damped Block-LDLQ Hessian quantization with FP16/128 scale polish
       - Wave 8 legacy (2.58/2.75 bpw) AND Wave 9 Stage-6b sensitivity-ranked adaptive policy
         (`--bits 2.90 --policy sensitivity-v2` -> 10.77 GB, 1.385x vs 14.91 GB NVFP4, projected D_KL <= 0.035;
          `--bits 2.86 --policy sensitivity-v2` -> 10.64 GB, 1.401x vs 14.91 GB NVFP4)
  2. Multi-GPU Wavefront Layer-Sharded Export (`1x`, `2x`, `4x`, `8x` GPUs via `torch.multiprocessing` spawn):
       - Partitions layers 0..51 evenly across GPUs (13 layers/GPU on 4x RTX 5090 -> ~85s total).
       - Wavefront boundary activation handoff propagates exact real calibration activations
         across shards using base NVFP4 weights -> bit-identical output across 1x/2x/4x/8x GPUs!
  3. Unified Atomic `.exl3` Checkpoint Merger + Strict CRC32 & SHA-256 Manifest:
       - Binary layout: `GLMREXL3` v1 (128B header + 3x128B matrix directory + 256B-aligned payload),
         100% backward-compatible across 17/19/22/25-bit shells.
       - Strict fail-closed O3 verification order: magic -> tier firewall -> bounds -> header CRC32
         -> payload CRC32 -> per-matrix codes/scales CRC32 + manifest SHA-256.
       - Strict `:8085` isolation firewall: every `.exl3` blob and `exl3_52l_manifest.json` is tagged
         `"tier": "superluminal_only"`, `"lossless_kl0_eligible": false` so it can NEVER mount on `:8085`.
  4. Real 52-Layer End-to-End D_KL & Top-1 / Top-5 Parity Verification Harness (`--eval-kl`):
       - Loads and CRC32-verifies on-disk `.exl3` blobs, unpacks/decodes via E8SphericalCodec,
         applies inverse two-sided H_128, and evaluates 2-stream Base NVFP4 vs EXL3 across all 52 layers.
       - Reports layer-by-layer Weight SQNR, Activation Cosine/SQNR/MSE, and end-to-end LM-Head
         D_KL(P_base || P_exl3), Top-1 / Top-5 agreement, and Wave 8 / Wave 9 gate verdicts.
  5. CPU-Only Self-Test Gate (`--self-test`):
       - Runs cleanly on CPU (zero GPU allocation) verifying 17/19/22/25-bit bijection, FastE8Codec
         bit-exact parity, 1-worker == 2-worker SHA-256 determinism on both legacy 2.58 and
         sensitivity-v2 2.90, atomic merge, CRC32/SHA-256 tamper rejection, :8085 firewall, and D_KL/SQNR.

Ready-to-run 1-line command for 4x RTX 5090 (Wave 9 sub-0.04 D_KL sensitivity-v2):
  python3 export_exl3_52l_multigpu.py \\
    --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 \\
    --out-dir ./models/Muse-Glimmer-1.5-30B-EXL3-H128-v2-290bpw \\
    --devices 0,1,2,3 --layers 0-51 --bits 2.90 --policy sensitivity-v2 --hadamard 128 --calib-tokens 1536 --eval-tokens 512
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import queue
import shutil
import struct
import sys
import tempfile
import time
import traceback
import uuid
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

# Ensure sibling module `quantize_glimmer_exl3_h128.py` is importable regardless of CWD or spawn context.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import quantize_glimmer_exl3_h128 as q  # noqa: E402


# =============================================================================
# 1. Binary Format Constants (`GLMREXL3` v1), Wave 8 Gates & Tier Firewall
# =============================================================================

EXL3_MAGIC = b"GLMREXL3"
EXL3_VERSION = 1
EXL3_TIER_MAGIC_SUPERLUMINAL = 0x53555052  # ASCII "SUPR" (Superluminal-only :8086)
EXL3_FLAG_SUPERLUMINAL_ONLY = 1 << 0
EXL3_FLAG_LOSSLESS_KL0_ELIGIBLE = 1 << 1   # MUST remain 0 on all EXL3 blobs!
EXL3_FLAG_PACKED_E8_BITSTREAM = 1 << 2
EXL3_FLAG_CRC32_VALID = 1 << 3
EXL3_REQUIRED_FLAGS = (
    EXL3_FLAG_SUPERLUMINAL_ONLY
    | EXL3_FLAG_PACKED_E8_BITSTREAM
    | EXL3_FLAG_CRC32_VALID
)

EXL3_HEADER_BYTES = 128
EXL3_ENTRY_BYTES = 128
EXL3_ALIGN_BYTES = 256
EXL3_MAX_DOUT_TOTAL_LEN = 65536

# Header reserved[0..52) layout: sign_prng_magic(4) + sign_crc32(4) + zero_pad(44)
EXL3_SIGN_PRNG_MAGIC_SPLITMIX64 = 0x534D3634  # ASCII "SM64" (spec-fixed SplitMix64 signs)
EXL3_HEADER_RESERVED_STRUCT = struct.Struct("<II44s")
assert EXL3_HEADER_RESERVED_STRUCT.size == 52

# 128B header: magic(8), 8*uint32(32), 3*uint64(24), payload_crc32(4), avg_bpw(4), reserved(52), header_crc32(4)
EXL3_HEADER_STRUCT = struct.Struct("<8s8I3QIf52sI")
assert EXL3_HEADER_STRUCT.size == EXL3_HEADER_BYTES

# 128B matrix entry: 8*uint32(32), 2*float32(8), 2*uint64(16), 2*uint32(8), 5*uint64(40), 2*uint32(8), 2*float32(8), reserved(8)
EXL3_ENTRY_STRUCT = struct.Struct("<8I2f2Q2I5Q2I2f8s")
assert EXL3_ENTRY_STRUCT.size == EXL3_ENTRY_BYTES

PROJ_KIND_GATE = 0
PROJ_KIND_UP = 1
PROJ_KIND_DOWN = 2
PROJ_KIND_NAMES = {
    PROJ_KIND_GATE: "gate_proj",
    PROJ_KIND_UP: "up_proj",
    PROJ_KIND_DOWN: "down_proj",
}

# Wave 8 Target Gates (legacy 2.58 bpw)
WAVE8_TARGET_MAX_DKL = 0.04
WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB = 10.2
WAVE8_TARGET_MIN_PROJECTED_SPEEDUP = 1.45

# Wave 9 Target Gates (sensitivity-v2 2.86-2.90 bpw with 22-bit intermediate shell)
WAVE9_TARGET_MAX_DKL = 0.04
WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB = 10.80
WAVE9_TARGET_MIN_PROJECTED_SPEEDUP = 1.38
NVFP4_CHECKPOINT_REF_GB = 15.6


def fmt_bpw(v: float) -> str:
    """Format bpw cleanly without rounding 2.875 -> 2.88."""
    return f"{v:.3f}" if abs(v * 100.0 - round(v * 100.0)) > 1e-4 else f"{v:.2f}"

# Standard IEEE 802.3 CRC-32 test vector ("123456789" -> 0xCBF43926)
CRC32_IEEE_TEST_VECTOR_EXPECTED = 0xCBF43926


def crc32_u32(data: bytes | bytearray | memoryview) -> int:
    """Compute unsigned 32-bit IEEE 802.3 CRC-32 matching Glimmer CUDA/Zig verifiers."""
    return zlib.crc32(data) & 0xFFFFFFFF


def compute_layer_sign_crc32(
    entry_sign_specs: Sequence[Tuple[int, int, int, int, int, int]]
) -> int:
    """Compute exact IEEE 802.3 CRC-32 over the concatenated int8 (+1/-1) SplitMix64 Hadamard
    sign vectors (d_in[0:padded_cols], d_out[offset:offset+padded_rows]) for all matrices in
    directory order. Trivially reproducible bit-for-bit in C++/CUDA/Zig loaders!"""
    crc = 0
    for d_in_seed, padded_cols, d_out_seed, d_out_total_len, d_out_slice_offset, padded_rows in entry_sign_specs:
        d_in_i8 = q.generate_splitmix64_signs(d_in_seed, padded_cols).astype(np.int8)
        d_out_full_i8 = q.generate_splitmix64_signs(d_out_seed, d_out_total_len).astype(np.int8)
        d_out_slice_i8 = np.ascontiguousarray(d_out_full_i8[d_out_slice_offset : d_out_slice_offset + padded_rows])
        crc = zlib.crc32(d_in_i8.tobytes(), crc)
        crc = zlib.crc32(d_out_slice_i8.tobytes(), crc)
    return crc & 0xFFFFFFFF


def align_up(offset: int, align: int = EXL3_ALIGN_BYTES) -> int:
    return ((offset + align - 1) // align) * align


def fsync_dir(dir_path: str) -> None:
    """Best-effort directory fsync for crash-safe atomic rename durability."""
    try:
        fd = os.open(dir_path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(dst_path: str, payload: bytes | bytearray | memoryview) -> None:
    """Crash-safe atomic file write: temp file in same dir -> flush -> fsync -> os.replace -> dir fsync."""
    parent = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(
        parent,
        f".tmp.{os.path.basename(dst_path)}.{os.getpid()}.{uuid.uuid4().hex[:8]}",
    )
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst_path)
        fsync_dir(parent)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def atomic_write_json(dst_path: str, obj: Dict[str, Any]) -> None:
    raw = (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")
    atomic_write_bytes(dst_path, raw)


def atomic_install_file(src_path: str, dst_path: str) -> None:
    """Atomically install staged file to final path with durability fsync."""
    parent = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(parent, exist_ok=True)
    try:
        fd = os.open(src_path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    try:
        os.replace(src_path, dst_path)
        fsync_dir(parent)
    except OSError:
        # Cross-device fallback: copy to temp in dst parent, fsync, replace, remove src.
        tmp_path = os.path.join(
            parent,
            f".tmp.{os.path.basename(dst_path)}.{os.getpid()}.{uuid.uuid4().hex[:8]}",
        )
        try:
            with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())
            os.replace(tmp_path, dst_path)
            fsync_dir(parent)
            try:
                os.unlink(src_path)
            except OSError:
                pass
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise


def file_crc32_and_sha256(path: str, chunk_bytes: int = 4 * 1024 * 1024) -> Tuple[int, str, int]:
    """Stream-compute (crc32_u32, sha256_hex, size_bytes) for a file."""
    h = hashlib.sha256()
    crc = 0
    total = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            crc = zlib.crc32(buf, crc)
            h.update(buf)
            total += len(buf)
    return (crc & 0xFFFFFFFF), h.hexdigest(), total


def assert_superluminal_only_firewall(manifest: Dict[str, Any], target_port: int = 8086) -> None:
    """Fail-closed isolation guard guaranteeing EXL3 checkpoints can NEVER mount on :8085."""
    tier = manifest.get("tier")
    kl0_eligible = manifest.get("lossless_kl0_eligible")
    if tier != "superluminal_only" or kl0_eligible is not False:
        raise ValueError(
            f"EXL3 manifest isolation metadata invalid: tier={tier!r}, "
            f"lossless_kl0_eligible={kl0_eligible!r} (required: 'superluminal_only' and False)"
        )
    forbidden = set(manifest.get("forbidden_ports", [8085]))
    allowed = set(manifest.get("allowed_ports", [8086]))
    if target_port == 8085 or target_port in forbidden or target_port not in allowed:
        raise PermissionError(
            f"ISOLATION FIREWALL REJECT: EXL3 checkpoint (tier={tier}, lossless_kl0_eligible=false) "
            f"is strictly forbidden from mounting on port :{target_port} (allowed: {sorted(allowed)})."
        )


# =============================================================================
# 2. Multi-Domain Calibration & Disjoint Held-Out Evaluation Corpora
# =============================================================================

_EXTRA_CALIB_PROMPTS: List[str] = [
    (
        "In distributed consensus protocols such as Raft and Multi-Paxos, safety requires that any two "
        "quorums intersect in at least one non-faulty replica. Leader election uses monotonically "
        "increasing term numbers so stale leaders immediately step down upon observing a higher term."
    ),
    (
        "def dijkstra(adj: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:\n"
        "    import heapq\n"
        "    dist = {src: 0.0}\n"
        "    pq = [(0.0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in adj.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        "Proposition: Let H be a real symmetric positive definite matrix of size n x n. Then H admits "
        "a unique lower-triangular Cholesky factorization H = C C^T with strictly positive diagonal "
        "entries. Moreover, for any error matrix E, tr(E H E^T) = ||E C||_F^2."
    ),
    (
        "template <int BLK>\n"
        "__device__ __forceinline__ void fast_walsh_hadamard_warp(float& val) {\n"
        "    for (int offset = 1; offset < 32; offset <<= 1) {\n"
        "        float other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);\n"
        "        bool neg = (threadIdx.x & offset) != 0;\n"
        "        val = neg ? (other - val) : (val + other);\n"
        "    }\n"
        "    val *= 0.176776695f;\n"
        "}\n"
    ),
    (
        "The E_8 root lattice is the unique even unimodular lattice in eight dimensions. Every vector "
        "in E_8 has either all integer coordinates with even coordinate sum, or all half-integer "
        "coordinates with even sum. Its kissing number is 240 and its packing density is pi^4 / 384."
    ),
    (
        "fn merge_sorted_slices(a: &[i64], b: &[i64]) -> Vec<i64> {\n"
        "    let mut out = Vec::with_capacity(a.len() + b.len());\n"
        "    let (mut i, mut j) = (0usize, 0usize);\n"
        "    while i < a.len() && j < b.len() {\n"
        "        if a[i] <= b[j] { out.push(a[i]); i += 1; } else { out.push(b[j]); j += 1; }\n"
        "    }\n"
        "    out.extend_from_slice(&a[i..]);\n"
        "    out.extend_from_slice(&b[j..]);\n"
        "    out\n"
        "}\n"
    ),
    (
        "Oceanic thermohaline circulation transports heat from equatorial latitudes toward subpolar "
        "basins. Surface water cools, increases in salinity during sea-ice formation, and sinks to form "
        "deep water masses that return equatorward along western boundary currents over centuries."
    ),
    (
        "Lemma (Ledoit-Wolf Shrinkage): When estimating a K x K sample covariance matrix S from T < K "
        "observations, S is rank-deficient with at least K - T zero eigenvalues. Adding a diagonal ridge "
        "lambda * (tr(S)/K) * I restores strict positive definiteness and minimizes expected Frobenius risk."
    ),
    (
        "const std = @import(\"std\");\n"
        "pub fn crc32Update(init: u32, bytes: []const u8) u32 {\n"
        "    var crc: u32 = ~init;\n"
        "    for (bytes) |b| {\n"
        "        crc ^= @as(u32, b);\n"
        "        var bit: u32 = 0;\n"
        "        while (bit < 8) : (bit += 1) {\n"
        "            const mask: u32 = @as(u32, 0) -% (crc & 1);\n"
        "            crc = (crc >> 1) ^ (0xEDB88320 & mask);\n"
        "        }\n"
        "    }\n"
        "    return ~crc;\n"
        "}\n"
    ),
    (
        "During speculative decoding with a draft model of horizon K, the target verifier evaluates "
        "K + 1 positions in a single forward pass. Rejection sampling accepts token x_t with probability "
        "min(1, p_target(x_t) / p_draft(x_t)) and otherwise resamples from the normalized positive residual."
    ),
    (
        "In information theory, the Kullback-Leibler divergence D_KL(P || Q) measures the expected "
        "number of extra nats required to code samples drawn from P when using a code optimal for Q. "
        "By Gibbs' inequality, D_KL(P || Q) >= 0 with equality if and only if P equals Q almost everywhere."
    ),
    (
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.od = {}\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.od:\n"
        "            return -1\n"
        "        val = self.od.pop(key)\n"
        "        self.od[key] = val\n"
        "        return val\n"
        "    def put(self, key: int, val: int) -> None:\n"
        "        if key in self.od:\n"
        "            self.od.pop(key)\n"
        "        elif len(self.od) >= self.cap:\n"
        "            self.od.pop(next(iter(self.od)))\n"
        "        self.od[key] = val\n"
    ),
    (
        "Modern NVMe solid-state drives expose multiple submission and completion queues directly over "
        "PCIe lanes, allowing multi-core hosts to issue parallel read and write operations without a "
        "global block-layer lock. Atomic file replacement requires fsync on both file and parent directory."
    ),
    (
        "Problem: Evaluate the definite integral I = integral from 0 to infinity of exp(-x^2) dx. "
        "Squaring the integral and switching to polar coordinates yields I^2 = (1/4) * integral_0^{2pi} "
        "integral_0^infinity exp(-r^2) r dr dtheta = pi / 4, hence I = sqrt(pi) / 2."
    ),
    (
        "SELECT region, COUNT(*) AS orders, SUM(amount_cents) / 100.0 AS gross_usd\n"
        "FROM ledger_transactions\n"
        "WHERE settled_at >= TIMESTAMP '2026-01-01 00:00:00'\n"
        "  AND status = 'SETTLED'\n"
        "GROUP BY region\n"
        "HAVING COUNT(*) >= 100\n"
        "ORDER BY gross_usd DESC;\n"
    ),
    (
        "High-frequency financial matching engines enforce strict price-time priority using intrusive "
        "doubly linked lists indexed by fixed-point tick levels. Pre-allocated slab pools avoid dynamic "
        "heap fragmentation and keep tail latency under five microseconds at peak burst rate."
    ),
]

_EXTRA_EVAL_PROMPTS: List[str] = [
    (
        "In numerical linear algebra, orthogonal transformations such as Householder reflections and "
        "Walsh-Hadamard matrices preserve the Euclidean norm and Frobenius norm exactly in exact "
        "arithmetic while spreading coordinate outliers uniformly across all dimensions."
    ),
    (
        "def topological_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        "    from collections import deque\n"
        "    indeg = [0] * n\n"
        "    adj = [[] for _ in range(n)]\n"
        "    for u, v in edges:\n"
        "        adj[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    q = deque(i for i in range(n) if indeg[i] == 0)\n"
        "    order = []\n"
        "    while q:\n"
        "        u = q.popleft()\n"
        "        order.append(u)\n"
        "        for v in adj[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0:\n"
        "                q.append(v)\n"
        "    return order if len(order) == n else []\n"
    ),
    (
        "Corollary: For any random vector X in R^d with finite second moment, vector quantization over "
        "an 8-dimensional lattice achieves strictly lower mean-squared distortion than independent scalar "
        "quantization at the same bit rate due to the higher normalized second moment gain of E_8."
    ),
    (
        "Interstellar dust grains absorb ultraviolet radiation from young OB stars and re-emit the energy "
        "at far-infrared wavelengths. Mapping thermal dust emission alongside neutral hydrogen 21-cm lines "
        "traces the cold molecular cloud filaments where new stellar clusters condense."
    ),
    (
        "pub struct RingBuffer<T, const N: usize> {\n"
        "    buf: [Option<T>; N],\n"
        "    head: usize,\n"
        "    tail: usize,\n"
        "    len: usize,\n"
        "}\n"
        "impl<T, const N: usize> RingBuffer<T, N> {\n"
        "    pub fn is_full(&self) -> bool { self.len == N }\n"
        "    pub fn is_empty(&self) -> bool { self.len == 0 }\n"
        "}\n"
    ),
]

# Reuse exact quantize_glimmer_exl3_h128 prompts first for backward-compatible 512-tok calibration.
BUILTIN_CALIB_PROMPTS: List[str] = list(q.CALIB_PROMPTS) + _EXTRA_CALIB_PROMPTS
BUILTIN_EVAL_PROMPTS: List[str] = list(q.EVAL_PROMPTS) + _EXTRA_EVAL_PROMPTS
assert set(BUILTIN_CALIB_PROMPTS).isdisjoint(set(BUILTIN_EVAL_PROMPTS)), (
    "Calibration and held-out evaluation corpora must be strictly disjoint"
)


def load_prompts_from_jsonl(jsonl_path: str) -> List[str]:
    """Load calibration texts from a JSONL file supporting text/prompt/content/messages fields."""
    prompts: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                text = obj
            elif isinstance(obj, dict):
                if "text" in obj and isinstance(obj["text"], str):
                    text = obj["text"]
                elif "prompt" in obj and isinstance(obj["prompt"], str):
                    text = obj["prompt"]
                elif "content" in obj and isinstance(obj["content"], str):
                    text = obj["content"]
                elif "messages" in obj and isinstance(obj["messages"], list):
                    parts = [
                        str(m.get("content", ""))
                        for m in obj["messages"]
                        if isinstance(m, dict) and m.get("content")
                    ]
                    text = "\n".join(parts)
                else:
                    raise ValueError(
                        f"Unsupported JSONL schema at {jsonl_path}:{line_no} "
                        "(expected 'text', 'prompt', 'content', or 'messages')"
                    )
            else:
                raise ValueError(f"Unexpected JSON value at {jsonl_path}:{line_no}")
            if text.strip():
                prompts.append(text)
    if not prompts:
        raise ValueError(f"Calibration JSONL {jsonl_path} yielded 0 non-empty prompts")
    return prompts


def tokenize_corpus_fixed_budget(
    tokenizer: Any, prompts: List[str], total_tokens: int, seq_len: int
) -> torch.Tensor:
    """Tokenize prompts into a [B, seq_len] LongTensor covering `total_tokens` (B = ceil(total/seq_len))."""
    n_batches = max(1, (total_tokens + seq_len - 1) // seq_len)
    selected: List[str] = []
    for i in range(n_batches):
        selected.append(prompts[i % len(prompts)])
    return q.tokenize_prompts(tokenizer, selected, seq_len)


# =============================================================================
# 3. Bit-Exact Vectorized GPU/CPU Accelerator for `E8SphericalCodec`
# =============================================================================

class FastE8Codec:
    """Bit-exact vectorized GPU/CPU rank/unrank wrapper built directly from
    `quantize_glimmer_exl3_h128.E8SphericalCodec`'s DP tables.

    Produces BIT-EXACT identical indices and E_8 lattice vectors to `E8SphericalCodec`,
    while cutting per-layer 50M-vector encode/decode latency from ~30s CPU to ~25ms GPU.
    """

    def __init__(self, bpw: float, device: torch.device):
        self.bpw = q.canonical_e8_bpw(bpw)
        self.spec = q.E8_RATE_SPECS[self.bpw]
        self.codec = q.get_e8_codec(self.bpw)
        self.device = device
        self.max_z_sq = self.codec.max_z_sq
        self.max_abs = int(math.isqrt(self.max_z_sq))
        self.n_coset0 = self.codec.n_coset0
        self.total_points = self.codec.total_points

        max_nv = max(len(self.codec.vals[0]), len(self.codec.vals[1]))
        prefix = np.zeros((2, 8, self.max_z_sq + 1, 2, max_nv), dtype=np.int64)
        v_table = np.zeros((2, max_nv), dtype=np.int64)
        z_to_idx = np.full((2, 2 * self.max_abs + 1), -1, dtype=np.int64)

        for c in (0, 1):
            vals_c = self.codec.vals[c]
            sq_c = self.codec.sq[c]
            par_c = self.codec.par[c]
            dp_c = self.codec.dp[c]
            for i, v in enumerate(vals_c):
                v_table[c, i] = v
                z_to_idx[c, v + self.max_abs] = i
            for rem_d in range(8):
                for rs in range(self.max_z_sq + 1):
                    for pr in (0, 1):
                        acc = 0
                        for i, (v_sq, v_p) in enumerate(zip(sq_c, par_c)):
                            prefix[c, rem_d, rs, pr, i] = acc
                            if rs >= v_sq:
                                acc += int(dp_c[rem_d, rs - v_sq, pr ^ v_p])
                        for i in range(len(vals_c), max_nv):
                            prefix[c, rem_d, rs, pr, i] = acc

        self.prefix = torch.from_numpy(prefix).to(device=device)
        self.v_table = torch.from_numpy(v_table).to(device=device)
        self.z_to_idx = torch.from_numpy(z_to_idx).to(device=device)

    @torch.no_grad()
    def encode_indices(self, y_e8: torch.Tensor) -> torch.Tensor:
        """Bijectively encode [M, 8] E_8 vectors -> int32 [M] on self.device."""
        z = torch.round(y_e8.detach().to(device=self.device, dtype=torch.float32).reshape(-1, 8) * 2.0).to(torch.int64)
        M = z.shape[0]
        if M == 0:
            return torch.empty((0,), dtype=torch.int32, device=self.device)
        coset = z[:, 0] & 1
        if not bool(torch.all((z & 1) == coset.unsqueeze(1)).item()):
            raise ValueError("Input contains non-E_8 mixed even/odd 2*y coordinates")
        a = (z - coset.unsqueeze(1)) >> 1
        if not bool(torch.all((a.sum(dim=1) & 1) == 0).item()):
            raise ValueError("Input violates D_8 even-sum parity invariant")
        if bool(((z * z).sum(dim=1) > self.max_z_sq).any().item()):
            raise ValueError(f"Input exceeds shell bound ||2y||^2 <= {self.max_z_sq}")

        idx = torch.where(coset == 1, self.n_coset0, 0).to(torch.int64)
        rs = torch.full((M,), self.max_z_sq, dtype=torch.int64, device=self.device)
        pr = torch.zeros((M,), dtype=torch.int64, device=self.device)
        for dim in range(8):
            cur_z = z[:, dim]
            vi = self.z_to_idx[coset, cur_z + self.max_abs]
            idx = idx + self.prefix[coset, 7 - dim, rs, pr, vi]
            rs = rs - cur_z * cur_z
            pr = pr ^ (((cur_z - coset) >> 1) & 1)
        return idx.to(torch.int32)

    @torch.no_grad()
    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Bijectively decode int32/int64 [M] -> exact [M, 8] FP16 E_8 lattice vectors on self.device."""
        idx = indices.to(device=self.device, dtype=torch.int64).reshape(-1)
        M = idx.shape[0]
        if M == 0:
            return torch.empty((0, 8), dtype=torch.float16, device=self.device)
        if bool(((idx < 0) | (idx >= self.total_points)).any().item()):
            raise ValueError(f"Index out of range [0, {self.total_points - 1}] for E_8 shell")

        coset = (idx >= self.n_coset0).to(torch.int64)
        r = torch.where(coset == 1, idx - self.n_coset0, idx)
        rs = torch.full((M,), self.max_z_sq, dtype=torch.int64, device=self.device)
        pr = torch.zeros((M,), dtype=torch.int64, device=self.device)
        z_out = torch.empty((M, 8), dtype=torch.int64, device=self.device)
        for dim in range(8):
            row = self.prefix[coset, 7 - dim, rs, pr]  # [M, max_nv]
            vi = torch.searchsorted(row, r.unsqueeze(1), right=True).squeeze(1) - 1
            r = r - row.gather(1, vi.unsqueeze(1)).squeeze(1)
            cur_z = self.v_table[coset, vi]
            z_out[:, dim] = cur_z
            rs = rs - cur_z * cur_z
            pr = pr ^ (((cur_z - coset) >> 1) & 1)
        return (z_out.float() * 0.5).to(torch.float16)

    @torch.no_grad()
    def encode_and_pack_matrix(
        self, q_codes_fp16: torch.Tensor, chunk_vecs: int = 2_097_152
    ) -> Tuple[np.ndarray, float]:
        """Encode [N, K] E_8 codes in 8-vector-aligned chunks and pack via E8SphericalCodec.pack_bitstream.
        Also cross-checks a deterministic sample directly against reference E8SphericalCodec (0.0 err).
        """
        assert chunk_vecs % 8 == 0
        vecs = q_codes_fp16.reshape(-1, 8)
        M = vecs.shape[0]
        bits = self.spec.code_bits_8d
        total_bytes = (M * bits + 7) // 8
        out = np.empty(total_bytes, dtype=np.uint8)

        byte_cursor = 0
        for start in range(0, M, chunk_vecs):
            end = min(start + chunk_vecs, M)
            idx_chunk = self.encode_indices(vecs[start:end]).cpu().numpy()
            pk_chunk = self.codec.pack_bitstream(idx_chunk)
            n_b = pk_chunk.size
            out[byte_cursor : byte_cursor + n_b] = pk_chunk
            byte_cursor += n_b
        assert byte_cursor == total_bytes, f"Packed byte drift: {byte_cursor} vs {total_bytes}"

        # Deterministic reference cross-check against `E8SphericalCodec` on up to 2048 8D vectors
        n_chk = min(2048, M)
        step = max(1, M // n_chk)
        sample_v = vecs[::step][:n_chk]
        idx_fast = self.encode_indices(sample_v).cpu().numpy()
        idx_ref = self.codec.encode_indices(sample_v)
        if not np.array_equal(idx_fast, idx_ref):
            raise RuntimeError("FastE8Codec diverged from reference E8SphericalCodec.encode_indices!")
        pk_s = self.codec.pack_bitstream(idx_ref)
        idx_rt = self.codec.unpack_bitstream(pk_s, idx_ref.size)
        dec_ref = self.codec.decode_indices(idx_rt).to(sample_v.device)
        dec_fast = self.decode_indices(torch.from_numpy(idx_rt).to(self.device))
        if not torch.equal(dec_ref, dec_fast):
            raise RuntimeError("FastE8Codec diverged from reference E8SphericalCodec.decode_indices!")
        rt_err = float((dec_ref - sample_v).abs().max().item())
        return out, rt_err

    @torch.no_grad()
    def unpack_and_decode_matrix(
        self,
        packed_bytes: np.ndarray | bytes | memoryview,
        padded_rows: int,
        padded_cols: int,
        chunk_vecs: int = 2_097_152,
    ) -> torch.Tensor:
        """Unpack tightly packed E_8 bitstream in 8-symbol-aligned chunks -> [padded_rows, padded_cols] FP16."""
        assert chunk_vecs % 8 == 0
        M = (padded_rows * padded_cols) // 8
        bits = self.spec.code_bits_8d
        expected_bytes = (M * bits + 7) // 8
        p_arr = np.frombuffer(packed_bytes, dtype=np.uint8)
        if p_arr.size != expected_bytes:
            raise ValueError(f"Packed bitstream size mismatch: got {p_arr.size}, expected {expected_bytes}")

        out_vecs = torch.empty((M, 8), dtype=torch.float16, device=self.device)
        # Note: whenever M is a multiple of 8 (guaranteed for all H_128-padded matrices),
        # every 8-vector-aligned chunk starts on an exact byte boundary!
        if M % 8 == 0:
            byte_cursor = 0
            for start in range(0, M, chunk_vecs):
                end = min(start + chunk_vecs, M)
                cnt = end - start
                n_b = (cnt * bits) // 8
                idx_chunk = self.codec.unpack_bitstream(p_arr[byte_cursor : byte_cursor + n_b], cnt)
                out_vecs[start:end] = self.decode_indices(torch.from_numpy(idx_chunk).to(self.device))
                byte_cursor += n_b
        else:
            idx_all = self.codec.unpack_bitstream(p_arr, M)
            for start in range(0, M, chunk_vecs):
                end = min(start + chunk_vecs, M)
                out_vecs[start:end] = self.decode_indices(
                    torch.from_numpy(idx_all[start:end]).to(self.device)
                )
        return out_vecs.view(padded_rows, padded_cols)


_FAST_CODEC_CACHE: Dict[Tuple[float, str], FastE8Codec] = {}


def get_fast_e8_codec(bpw: float, device: torch.device) -> FastE8Codec:
    cbpw = q.canonical_e8_bpw(bpw)
    key = (cbpw, str(device))
    if key not in _FAST_CODEC_CACHE:
        _FAST_CODEC_CACHE[key] = FastE8Codec(cbpw, device)
    return _FAST_CODEC_CACHE[key]


# =============================================================================
# 4. Strict `.exl3` Binary Serialization, Fail-Closed Verification & Dequantizer
# =============================================================================

@dataclass
class Exl3MatrixBlob:
    proj_kind: int
    rows: int
    cols: int
    padded_rows: int
    padded_cols: int
    bpw: float
    d_in_seed: int
    d_out_seed: int
    d_out_total_len: int
    d_out_slice_offset: int
    packed_codes: np.ndarray     # uint8 [ceil(num_e8_vecs * code_bits_8d / 8)]
    scales_fp16: np.ndarray      # float16 [padded_rows, padded_cols // 128]
    sqnr_db_e8: float
    e8_gain_db: float


def serialize_exl3_layer(
    layer_idx: int,
    hidden_size: int,
    inter_size: int,
    matrices: Sequence[Exl3MatrixBlob],
    hadamard_blk: int = q.H_BLK,
) -> Tuple[bytes, Dict[str, Any]]:
    """Serialize one layer's quantized MLP matrices into a strict `GLMREXL3` v1 binary blob."""
    if hadamard_blk != q.H_BLK:
        raise ValueError(f"Unsupported hadamard_blk={hadamard_blk} (required: {q.H_BLK})")
    num_matrices = len(matrices)
    if num_matrices != 3:
        raise ValueError(f"Expected 3 MLP matrices (gate, up, down), got {num_matrices}")

    dir_offset = EXL3_HEADER_BYTES
    dir_bytes_len = num_matrices * EXL3_ENTRY_BYTES
    payload_offset = align_up(dir_offset + dir_bytes_len, EXL3_ALIGN_BYTES)

    # First pass: compute aligned offsets, CRCs & strict structural invariants (A2B-9/A2B-10)
    cursor = payload_offset
    entry_blobs: List[bytes] = []
    payload_parts: List[bytes] = []
    entry_meta: List[Dict[str, Any]] = []
    sign_specs: List[Tuple[int, int, int, int, int, int]] = []
    seen_kinds: set[int] = set()
    bpw_sum = 0.0

    for m in matrices:
        if m.proj_kind not in (PROJ_KIND_GATE, PROJ_KIND_UP, PROJ_KIND_DOWN) or m.proj_kind in seen_kinds:
            raise ValueError(f"Invalid or duplicate proj_kind={m.proj_kind}")
        seen_kinds.add(int(m.proj_kind))
        if not (0 < m.rows <= m.padded_rows < m.rows + hadamard_blk):
            raise ValueError(f"Invalid rows/padded_rows: rows={m.rows}, padded_rows={m.padded_rows}")
        if not (0 < m.cols <= m.padded_cols < m.cols + hadamard_blk):
            raise ValueError(f"Invalid cols/padded_cols: cols={m.cols}, padded_cols={m.padded_cols}")
        if (
            m.d_out_total_len <= 0
            or m.d_out_total_len > EXL3_MAX_DOUT_TOTAL_LEN
            or m.d_out_slice_offset < 0
            or m.d_out_slice_offset + m.padded_rows > m.d_out_total_len
        ):
            raise ValueError(
                f"Invalid d_out bounds: offset={m.d_out_slice_offset}, padded_rows={m.padded_rows}, "
                f"total={m.d_out_total_len} (max {EXL3_MAX_DOUT_TOTAL_LEN})"
            )
        m_bpw = q.canonical_e8_bpw(m.bpw)
        spec = q.E8_RATE_SPECS[m_bpw]
        if (m.padded_rows % hadamard_blk != 0) or (m.padded_cols % hadamard_blk != 0):
            raise ValueError(f"Matrix shape ({m.padded_rows}, {m.padded_cols}) not divisible by {hadamard_blk}")
        num_e8_vecs = (m.padded_rows * m.padded_cols) // 8
        codes_u8 = np.ascontiguousarray(m.packed_codes, dtype=np.uint8)
        expected_codes_bytes = (num_e8_vecs * spec.code_bits_8d + 7) // 8
        if codes_u8.size != expected_codes_bytes:
            raise ValueError(f"Packed codes size mismatch: {codes_u8.size} vs {expected_codes_bytes}")

        scales_le = np.ascontiguousarray(m.scales_fp16, dtype="<f2")
        expected_scales_shape = (m.padded_rows, m.padded_cols // hadamard_blk)
        if scales_le.shape != expected_scales_shape:
            raise ValueError(f"Scales shape mismatch: {scales_le.shape} vs {expected_scales_shape}")

        codes_raw = codes_u8.tobytes()
        scales_raw = scales_le.tobytes()
        codes_crc = crc32_u32(codes_raw)
        scales_crc = crc32_u32(scales_raw)

        # Pad to 256B before codes
        codes_off = align_up(cursor, EXL3_ALIGN_BYTES)
        if codes_off > cursor:
            payload_parts.append(b"\x00" * (codes_off - cursor))
        payload_parts.append(codes_raw)
        cursor = codes_off + len(codes_raw)

        # Pad to 256B before scales
        scales_off = align_up(cursor, EXL3_ALIGN_BYTES)
        if scales_off > cursor:
            payload_parts.append(b"\x00" * (scales_off - cursor))
        payload_parts.append(scales_raw)
        cursor = scales_off + len(scales_raw)

        entry_bytes = EXL3_ENTRY_STRUCT.pack(
            int(m.proj_kind),
            int(m.rows),
            int(m.cols),
            int(m.padded_rows),
            int(m.padded_cols),
            int(spec.code_bits_8d),
            int(spec.shell_points),
            int(hadamard_blk),
            float(m_bpw),
            float(spec.max_norm_sq),
            int(m.d_in_seed),
            int(m.d_out_seed),
            int(m.d_out_total_len),
            int(m.d_out_slice_offset),
            int(num_e8_vecs),
            int(codes_off),
            int(len(codes_raw)),
            int(scales_off),
            int(len(scales_raw)),
            int(codes_crc),
            int(scales_crc),
            float(m.sqnr_db_e8),
            float(m.e8_gain_db),
            b"\x00" * 8,
        )
        entry_blobs.append(entry_bytes)
        sign_specs.append((
            int(m.d_in_seed),
            int(m.padded_cols),
            int(m.d_out_seed),
            int(m.d_out_total_len),
            int(m.d_out_slice_offset),
            int(m.padded_rows),
        ))
        bpw_sum += float(m_bpw)
        entry_meta.append({
            "proj_kind": int(m.proj_kind),
            "name": PROJ_KIND_NAMES.get(int(m.proj_kind), f"proj_{m.proj_kind}"),
            "rows": int(m.rows),
            "cols": int(m.cols),
            "bpw": float(m_bpw),
            "code_bits_8d": int(spec.code_bits_8d),
            "codes_bytes": int(len(codes_raw)),
            "scales_bytes": int(len(scales_raw)),
            "codes_crc32": f"0x{codes_crc:08x}",
            "scales_crc32": f"0x{scales_crc:08x}",
            "sqnr_db_e8": float(m.sqnr_db_e8),
            "e8_gain_db": float(m.e8_gain_db),
        })

    if seen_kinds != {PROJ_KIND_GATE, PROJ_KIND_UP, PROJ_KIND_DOWN}:
        raise ValueError(f"Missing required MLP projections: seen_kinds={sorted(seen_kinds)}")

    # Final 256B alignment padding at end of payload
    total_file_bytes = align_up(cursor, EXL3_ALIGN_BYTES)
    if total_file_bytes > cursor:
        payload_parts.append(b"\x00" * (total_file_bytes - cursor))

    payload_bytes = b"".join(payload_parts)
    assert payload_offset + len(payload_bytes) == total_file_bytes
    payload_crc = crc32_u32(payload_bytes)
    sign_crc = compute_layer_sign_crc32(sign_specs)
    reserved_hdr = EXL3_HEADER_RESERVED_STRUCT.pack(
        EXL3_SIGN_PRNG_MAGIC_SPLITMIX64,
        int(sign_crc),
        b"\x00" * 44,
    )
    dir_bytes = b"".join(entry_blobs)
    pad_after_dir = b"\x00" * (payload_offset - (dir_offset + len(dir_bytes)))

    avg_layer_bpw = bpw_sum / float(num_matrices)
    # Build header with placeholder header_crc32=0, compute CRC32 over header[:124] + dir_bytes
    hdr_no_crc = EXL3_HEADER_STRUCT.pack(
        EXL3_MAGIC,
        EXL3_VERSION,
        int(layer_idx),
        int(hadamard_blk),
        int(num_matrices),
        EXL3_TIER_MAGIC_SUPERLUMINAL,
        EXL3_REQUIRED_FLAGS,
        int(hidden_size),
        int(inter_size),
        int(dir_offset),
        int(payload_offset),
        int(total_file_bytes),
        int(payload_crc),
        float(avg_layer_bpw),
        reserved_hdr,
        0,
    )
    header_crc = crc32_u32(hdr_no_crc[:124] + dir_bytes)
    header_bytes = hdr_no_crc[:124] + struct.pack("<I", header_crc)
    assert len(header_bytes) == EXL3_HEADER_BYTES

    full_blob = header_bytes + dir_bytes + pad_after_dir + payload_bytes
    assert len(full_blob) == total_file_bytes
    meta = {
        "layer_idx": int(layer_idx),
        "total_file_bytes": int(total_file_bytes),
        "header_crc32": f"0x{header_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "sign_prng": "splitmix64_v1",
        "sign_crc32": f"0x{sign_crc:08x}",
        "avg_layer_bpw": float(avg_layer_bpw),
        "tier_magic": f"0x{EXL3_TIER_MAGIC_SUPERLUMINAL:08x}",
        "flags": f"0x{EXL3_REQUIRED_FLAGS:08x}",
        "matrices": entry_meta,
    }
    return full_blob, meta


def write_exl3_layer_atomic(
    dst_path: str,
    layer_idx: int,
    hidden_size: int,
    inter_size: int,
    matrices: Sequence[Exl3MatrixBlob],
    hadamard_blk: int = q.H_BLK,
) -> Dict[str, Any]:
    blob, meta = serialize_exl3_layer(
        layer_idx=layer_idx,
        hidden_size=hidden_size,
        inter_size=inter_size,
        matrices=matrices,
        hadamard_blk=hadamard_blk,
    )
    atomic_write_bytes(dst_path, blob)
    meta["file_crc32"] = f"0x{crc32_u32(blob):08x}"
    meta["file_sha256"] = hashlib.sha256(blob).hexdigest()
    return meta


def verify_exl3_buffer(
    buf: bytes | bytearray | memoryview,
    verify_crc: bool = True,
    extract_payload: bool = False,
) -> Dict[str, Any]:
    """Fail-closed O3 verification of a `GLMREXL3` v1 buffer.
    Checks magic and tier firewall BEFORE computing any CRC32!
    """
    mv = memoryview(buf)
    nbytes = len(mv)
    if nbytes < EXL3_HEADER_BYTES:
        raise ValueError(f"Truncated EXL3 blob: {nbytes}B < {EXL3_HEADER_BYTES}B")

    # O3 Step 1: Magic check BEFORE CRC
    if mv[:8].tobytes() != EXL3_MAGIC:
        raise ValueError(f"Bad EXL3 magic: {mv[:8].tobytes()!r} (expected {EXL3_MAGIC!r})")

    (
        _magic,
        version,
        layer_idx,
        hadamard_blk,
        num_matrices,
        tier_magic,
        flags,
        hidden_size,
        inter_size,
        dir_offset,
        payload_offset,
        total_file_bytes,
        payload_crc,
        avg_layer_bpw,
        _reserved,
        header_crc,
    ) = EXL3_HEADER_STRUCT.unpack_from(mv, 0)

    # O3 Step 2: Version & Superluminal-only tier firewall check BEFORE CRC
    if version != EXL3_VERSION:
        raise ValueError(f"Unsupported EXL3 version: {version} (expected {EXL3_VERSION})")
    if hadamard_blk != q.H_BLK:
        raise ValueError(f"Unsupported hadamard_blk: {hadamard_blk} (expected {q.H_BLK})")
    if tier_magic != EXL3_TIER_MAGIC_SUPERLUMINAL:
        raise PermissionError(
            f"Bad EXL3 tier_magic: 0x{tier_magic:08x} (required 0x{EXL3_TIER_MAGIC_SUPERLUMINAL:08x})"
        )
    if (flags & EXL3_FLAG_SUPERLUMINAL_ONLY) == 0:
        raise PermissionError("EXL3 blob missing FLAG_SUPERLUMINAL_ONLY isolation bit")
    if (flags & EXL3_FLAG_LOSSLESS_KL0_ELIGIBLE) != 0:
        raise PermissionError("EXL3 blob illegitimately sets FLAG_LOSSLESS_KL0_ELIGIBLE")
    if (flags & EXL3_FLAG_PACKED_E8_BITSTREAM) == 0 or (flags & EXL3_FLAG_CRC32_VALID) == 0:
        raise ValueError(f"EXL3 blob missing required format flags: 0x{flags:08x}")
    if (flags & ~EXL3_REQUIRED_FLAGS) != 0:
        raise ValueError(
            f"EXL3 blob sets unknown/forbidden header flags: 0x{flags:08x} "
            f"(allowed mask: 0x{EXL3_REQUIRED_FLAGS:08x})"
        )

    sign_prng_magic, sign_crc32, reserved_tail = EXL3_HEADER_RESERVED_STRUCT.unpack(_reserved)
    if sign_prng_magic != EXL3_SIGN_PRNG_MAGIC_SPLITMIX64:
        raise ValueError(
            f"Unsupported EXL3 sign PRNG magic: 0x{sign_prng_magic:08x} "
            f"(required SplitMix64 0x{EXL3_SIGN_PRNG_MAGIC_SPLITMIX64:08x})"
        )
    if reserved_tail != b"\x00" * 44:
        raise ValueError("Non-zero bytes in EXL3 reserved header tail")

    # O3 Step 3: Exact structural bounds check
    if total_file_bytes != nbytes:
        raise ValueError(f"EXL3 size mismatch: header says {total_file_bytes}B, actual {nbytes}B")
    if dir_offset != EXL3_HEADER_BYTES:
        raise ValueError(f"Invalid dir_offset={dir_offset} (expected {EXL3_HEADER_BYTES})")
    if num_matrices != 3:
        raise ValueError(f"Invalid num_matrices={num_matrices} (expected 3)")
    dir_end = dir_offset + num_matrices * EXL3_ENTRY_BYTES
    if payload_offset < dir_end or payload_offset > total_file_bytes or (payload_offset % EXL3_ALIGN_BYTES) != 0:
        raise ValueError(f"Invalid payload_offset={payload_offset} (dir_end={dir_end}, total={total_file_bytes})")

    # O3 Step 4: Header + Directory CRC32
    if verify_crc:
        got_hdr_crc = crc32_u32(mv[:124].tobytes() + mv[dir_offset:dir_end].tobytes())
        if got_hdr_crc != header_crc:
            raise ValueError(
                f"EXL3 header CRC32 mismatch on layer {layer_idx}: "
                f"got 0x{got_hdr_crc:08x}, expected 0x{header_crc:08x}"
            )
        # O3 Step 5: Full payload CRC32
        got_pay_crc = crc32_u32(mv[payload_offset:total_file_bytes])
        if got_pay_crc != payload_crc:
            raise ValueError(
                f"EXL3 payload CRC32 mismatch on layer {layer_idx}: "
                f"got 0x{got_pay_crc:08x}, expected 0x{payload_crc:08x}"
            )

    # O3 Step 6: Parse & verify every matrix directory entry + strict A2B-10 invariants + per-matrix CRC32
    entries: List[Dict[str, Any]] = []
    seen_kinds: set[int] = set()
    payload_slices: List[Tuple[int, int, str]] = []
    sign_specs: List[Tuple[int, int, int, int, int, int]] = []
    for i in range(num_matrices):
        off = dir_offset + i * EXL3_ENTRY_BYTES
        (
            proj_kind,
            rows,
            cols,
            padded_rows,
            padded_cols,
            code_bits_8d,
            shell_points,
            m_hblk,
            bpw,
            max_norm_sq,
            d_in_seed,
            d_out_seed,
            d_out_total_len,
            d_out_slice_offset,
            num_e8_vecs,
            codes_off,
            codes_bytes,
            scales_off,
            scales_bytes,
            codes_crc,
            scales_crc,
            sqnr_db_e8,
            e8_gain_db,
            _m_res,
        ) = EXL3_ENTRY_STRUCT.unpack_from(mv, off)

        if proj_kind not in (PROJ_KIND_GATE, PROJ_KIND_UP, PROJ_KIND_DOWN):
            raise ValueError(f"Matrix {i} invalid proj_kind={proj_kind}")
        if proj_kind in seen_kinds:
            raise ValueError(f"Matrix {i} duplicate proj_kind={proj_kind}")
        seen_kinds.add(int(proj_kind))

        if m_hblk != q.H_BLK:
            raise ValueError(f"Matrix {i} invalid hadamard_blk={m_hblk}")
        if not (0 < rows <= padded_rows < rows + q.H_BLK):
            raise ValueError(
                f"Matrix {i} invalid rows/padded_rows bounds: rows={rows}, padded_rows={padded_rows}"
            )
        if not (0 < cols <= padded_cols < cols + q.H_BLK):
            raise ValueError(
                f"Matrix {i} invalid cols/padded_cols bounds: cols={cols}, padded_cols={padded_cols}"
            )
        if (
            d_out_total_len == 0
            or d_out_total_len > EXL3_MAX_DOUT_TOTAL_LEN
            or d_out_slice_offset + padded_rows > d_out_total_len
        ):
            raise ValueError(
                f"Matrix {i} invalid d_out bounds: offset={d_out_slice_offset}, "
                f"padded_rows={padded_rows}, total={d_out_total_len} (max {EXL3_MAX_DOUT_TOTAL_LEN})"
            )

        bpw_key = q.canonical_e8_bpw(bpw)
        if bpw_key not in q.E8_RATE_SPECS:
            raise ValueError(f"Matrix {i} unsupported bpw={bpw}")
        spec = q.E8_RATE_SPECS[bpw_key]
        if (
            code_bits_8d != spec.code_bits_8d
            or shell_points != spec.shell_points
            or abs(float(max_norm_sq) - spec.max_norm_sq) > 1e-4
        ):
            raise ValueError(
                f"Matrix {i} spec mismatch: bits={code_bits_8d}, pts={shell_points}, max_norm_sq={max_norm_sq}"
            )
        if (padded_rows % q.H_BLK != 0) or (padded_cols % q.H_BLK != 0):
            raise ValueError(f"Matrix {i} padded dims ({padded_rows},{padded_cols}) not H_128 aligned")
        if num_e8_vecs != (padded_rows * padded_cols) // 8:
            raise ValueError(f"Matrix {i} num_e8_vecs mismatch")
        if codes_bytes == 0 or codes_bytes != (num_e8_vecs * code_bits_8d + 7) // 8:
            raise ValueError(f"Matrix {i} codes_bytes mismatch")
        if scales_bytes == 0 or scales_bytes != padded_rows * (padded_cols // q.H_BLK) * 2:
            raise ValueError(f"Matrix {i} scales_bytes mismatch")
        if (
            codes_off < payload_offset
            or codes_off + codes_bytes > total_file_bytes
            or (codes_off % EXL3_ALIGN_BYTES) != 0
        ):
            raise ValueError(f"Matrix {i} codes slice out of bounds/unaligned")
        if (
            scales_off < payload_offset
            or scales_off + scales_bytes > total_file_bytes
            or (scales_off % EXL3_ALIGN_BYTES) != 0
        ):
            raise ValueError(f"Matrix {i} scales slice out of bounds/unaligned")

        payload_slices.append((int(codes_off), int(codes_off + codes_bytes), f"m{i}_codes"))
        payload_slices.append((int(scales_off), int(scales_off + scales_bytes), f"m{i}_scales"))
        sign_specs.append((
            int(d_in_seed),
            int(padded_cols),
            int(d_out_seed),
            int(d_out_total_len),
            int(d_out_slice_offset),
            int(padded_rows),
        ))

        codes_slice = mv[codes_off : codes_off + codes_bytes]
        scales_slice = mv[scales_off : scales_off + scales_bytes]
        if verify_crc:
            if crc32_u32(codes_slice) != codes_crc:
                raise ValueError(f"Matrix {i} codes CRC32 mismatch on layer {layer_idx}")
            if crc32_u32(scales_slice) != scales_crc:
                raise ValueError(f"Matrix {i} scales CRC32 mismatch on layer {layer_idx}")

        e_dict: Dict[str, Any] = {
            "proj_kind": int(proj_kind),
            "name": PROJ_KIND_NAMES.get(int(proj_kind), f"proj_{proj_kind}"),
            "rows": int(rows),
            "cols": int(cols),
            "padded_rows": int(padded_rows),
            "padded_cols": int(padded_cols),
            "bpw": float(bpw_key),
            "code_bits_8d": int(code_bits_8d),
            "shell_points": int(shell_points),
            "max_norm_sq": float(max_norm_sq),
            "d_in_seed": int(d_in_seed),
            "d_out_seed": int(d_out_seed),
            "d_out_total_len": int(d_out_total_len),
            "d_out_slice_offset": int(d_out_slice_offset),
            "num_e8_vecs": int(num_e8_vecs),
            "codes_bytes": int(codes_bytes),
            "scales_bytes": int(scales_bytes),
            "codes_crc32": f"0x{codes_crc:08x}",
            "scales_crc32": f"0x{scales_crc:08x}",
            "sqnr_db_e8": float(sqnr_db_e8),
            "e8_gain_db": float(e8_gain_db),
        }
        if extract_payload:
            e_dict["codes_u8"] = np.frombuffer(codes_slice, dtype=np.uint8).copy()
            e_dict["scales_fp16"] = (
                np.frombuffer(scales_slice, dtype="<f2")
                .reshape(padded_rows, padded_cols // q.H_BLK)
                .copy()
            )
        entries.append(e_dict)

    # O3 Step 7: Complete projection coverage, strictly non-overlapping payload slices, and SplitMix64 sign CRC32
    if seen_kinds != {PROJ_KIND_GATE, PROJ_KIND_UP, PROJ_KIND_DOWN}:
        raise ValueError(f"EXL3 layer {layer_idx} missing required MLP projections: seen={sorted(seen_kinds)}")

    payload_slices.sort(key=lambda x: (x[0], x[1]))
    for idx_s in range(1, len(payload_slices)):
        prev_s, prev_e, prev_lbl = payload_slices[idx_s - 1]
        cur_s, cur_e, cur_lbl = payload_slices[idx_s]
        if cur_s < prev_e:
            raise ValueError(
                f"EXL3 layer {layer_idx} overlapping payload slices: "
                f"{prev_lbl}[{prev_s},{prev_e}) overlaps {cur_lbl}[{cur_s},{cur_e})"
            )

    got_sign_crc = compute_layer_sign_crc32(sign_specs)
    if got_sign_crc != sign_crc32:
        raise ValueError(
            f"EXL3 SplitMix64 sign CRC32 mismatch on layer {layer_idx}: "
            f"got 0x{got_sign_crc:08x}, expected 0x{sign_crc32:08x}"
        )

    return {
        "layer_idx": int(layer_idx),
        "version": int(version),
        "hadamard_blk": int(hadamard_blk),
        "hidden_size": int(hidden_size),
        "inter_size": int(inter_size),
        "tier_magic": f"0x{tier_magic:08x}",
        "flags": f"0x{flags:08x}",
        "sign_prng": "splitmix64_v1",
        "sign_prng_magic": f"0x{sign_prng_magic:08x}",
        "sign_crc32": f"0x{sign_crc32:08x}",
        "total_file_bytes": int(total_file_bytes),
        "header_crc32": f"0x{header_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "avg_layer_bpw": float(avg_layer_bpw),
        "entries": entries,
    }


def read_and_verify_exl3_layer(
    path: str, verify_crc: bool = True, extract_payload: bool = False
) -> Dict[str, Any]:
    with open(path, "rb") as f:
        raw = f.read()
    info = verify_exl3_buffer(raw, verify_crc=verify_crc, extract_payload=extract_payload)
    info["file_crc32"] = f"0x{crc32_u32(raw):08x}"
    info["file_sha256"] = hashlib.sha256(raw).hexdigest()
    return info


@torch.no_grad()
def dequantize_exl3_layer(
    path: str, device: torch.device, H128: torch.Tensor, verify_crc: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Verify `.exl3` blob on disk and reconstruct exact BF16 (w_gate, w_up, w_down) weights
    via E8SphericalCodec unpack/decode + FP16/128 group scales + inverse two-sided H_128."""
    info = read_and_verify_exl3_layer(path, verify_crc=verify_crc, extract_payload=True)
    by_kind: Dict[int, torch.Tensor] = {}
    for ent in info["entries"]:
        fast_codec = get_fast_e8_codec(ent["bpw"], device)
        q_codes = fast_codec.unpack_and_decode_matrix(
            ent["codes_u8"], ent["padded_rows"], ent["padded_cols"]
        )
        scales = torch.from_numpy(ent["scales_fp16"].astype(np.float16, copy=False)).to(
            device=device, dtype=torch.float32
        )
        Np, Kp = ent["padded_rows"], ent["padded_cols"]
        num_sb = Kp // q.H_BLK
        Qp = (q_codes.float().view(Np, num_sb, q.H_BLK) * scales.unsqueeze(-1)).view(Np, Kp)

        d_in = q.make_rademacher_signs(Kp, ent["d_in_seed"], device)
        d_out_full = q.make_rademacher_signs(ent["d_out_total_len"], ent["d_out_seed"], device)
        off = ent["d_out_slice_offset"]
        d_out = d_out_full[off : off + Np]
        w_hat = q.two_sided_h128_inverse(Qp, d_out, d_in, H128)[: ent["rows"], : ent["cols"]]
        by_kind[ent["proj_kind"]] = w_hat.to(torch.bfloat16)
        del q_codes, scales, Qp, d_in, d_out_full, d_out, w_hat

    # Strip heavy numpy arrays from returned metadata
    for ent in info["entries"]:
        ent.pop("codes_u8", None)
        ent.pop("scales_fp16", None)

    return by_kind[PROJ_KIND_GATE], by_kind[PROJ_KIND_UP], by_kind[PROJ_KIND_DOWN], info


# =============================================================================
# 5. Model Architecture Abstraction (Real Glimmer 1.5 + Synthetic Mini-Glimmer)
# =============================================================================

@dataclass(frozen=True)
class ModelArchConfig:
    name: str
    num_layers: int
    hidden_size: int
    inter_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    sliding_window: int
    rope_theta: float
    qk_scale_factor: float
    rms_norm_eps: float
    post_norm_eps: float
    output_multiplier: float
    logit_softcap: float
    is_real_glimmer: bool
    boundary_swa_layers: Tuple[int, ...]
    global_nope_mod: int = 4
    global_nope_rem: int = 3

    @property
    def gqa_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    def is_global_nope(self, layer_idx: int) -> bool:
        return (layer_idx % self.global_nope_mod) == self.global_nope_rem

    def is_sensitive_layer(self, layer_idx: int) -> bool:
        return self.is_global_nope(layer_idx) or (layer_idx in self.boundary_swa_layers)

    def layer_tag(self, layer_idx: int) -> str:
        if self.is_global_nope(layer_idx):
            return "NoPE"
        if layer_idx in self.boundary_swa_layers:
            return "SWA-bnd"
        return "SWA-mid"


REAL_GLIMMER_CFG = ModelArchConfig(
    name="Muse-Glimmer-1.5-30B",
    num_layers=q.NUM_LAYERS,
    hidden_size=q.HIDDEN_SIZE,
    inter_size=q.INTER_SIZE,
    num_heads=q.NUM_HEADS,
    num_kv_heads=q.NUM_KV_HEADS,
    head_dim=q.HEAD_DIM,
    vocab_size=q.VOCAB_SIZE,
    sliding_window=q.SLIDING_WINDOW,
    rope_theta=q.ROPE_THETA,
    qk_scale_factor=q.QK_SCALE_FACTOR,
    rms_norm_eps=q.RMS_NORM_EPS,
    post_norm_eps=q.POST_NORM_EPS,
    output_multiplier=q.OUTPUT_MULTIPLIER,
    logit_softcap=q.LOGIT_SOFTCAP,
    is_real_glimmer=True,
    boundary_swa_layers=tuple(sorted(q.BOUNDARY_SWA_LAYERS)),
)


def make_mini_glimmer_cfg(num_layers: int = 4) -> ModelArchConfig:
    """Exact H_128-divisible synthetic Mini-Glimmer matching Glimmer 1.5's 3x MLP/Attn ratio
    for CPU-only self-test (zero GPU touch)."""
    return ModelArchConfig(
        name="Mini-Glimmer-SelfTest-4L",
        num_layers=num_layers,
        hidden_size=256,       # 2 * 128
        inter_size=768,        # 6 * 128 (= 3 * H, matching Glimmer 1.5's 19968 = 3 * 6656!)
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,           # q_dim=128 = 0.5*H (matches Glimmer's 4096/6656 ~ 0.61*H)
        vocab_size=256,
        sliding_window=64,
        rope_theta=q.ROPE_THETA,
        qk_scale_factor=q.QK_SCALE_FACTOR,
        rms_norm_eps=q.RMS_NORM_EPS,
        post_norm_eps=q.POST_NORM_EPS,
        output_multiplier=q.OUTPUT_MULTIPLIER,
        logit_softcap=q.LOGIT_SOFTCAP,
        is_real_glimmer=False,
        boundary_swa_layers=(0,),
    )


def build_rope_cache_cfg(seq_len: int, cfg: ModelArchConfig, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if cfg.is_real_glimmer:
        return q.build_rope_cache(seq_len, device)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device).float() / cfg.head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def make_causal_masks_cfg(seq_len: int, cfg: ModelArchConfig, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if cfg.is_real_glimmer:
        return q.make_causal_masks(seq_len, device)
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]
    mask_global = diff >= 0
    mask_local = (diff >= 0) & (diff < cfg.sliding_window)
    return mask_local, mask_global


def run_attention_cfg(
    h_norm: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wg: torch.Tensor,
    wo: torch.Tensor,
    layer_idx: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask_local: torch.Tensor,
    mask_global: torch.Tensor,
    cfg: ModelArchConfig,
) -> torch.Tensor:
    if cfg.is_real_glimmer:
        return q.run_attention_batched(h_norm, wq, wk, wv, wg, wo, layer_idx, cos, sin, mask_local, mask_global)
    NB, S, _ = h_norm.shape
    qt = F.linear(h_norm, wq).view(NB, S, cfg.num_heads, cfg.head_dim).transpose(1, 2)
    kt = F.linear(h_norm, wk).view(NB, S, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    vt = F.linear(h_norm, wv).view(NB, S, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    qt = q.rms_norm_unweighted(qt, cfg.rms_norm_eps) * cfg.qk_scale_factor
    kt = q.rms_norm_unweighted(kt, cfg.rms_norm_eps)
    is_global = cfg.is_global_nope(layer_idx)
    if not is_global:
        qt, kt = q.apply_rope(qt, kt, cos, sin)
    k_rep = kt.repeat_interleave(cfg.gqa_groups, dim=1)
    v_rep = vt.repeat_interleave(cfg.gqa_groups, dim=1)
    mask = mask_global if is_global else mask_local
    attn_out = F.scaled_dot_product_attention(qt, k_rep, v_rep, attn_mask=mask, scale=cfg.head_dim ** -0.5)
    attn_out = attn_out.transpose(1, 2).contiguous().view(NB, S, cfg.num_heads * cfg.head_dim)
    gate = torch.sigmoid(F.linear(h_norm, wg).float()).to(attn_out.dtype)
    return F.linear(attn_out * gate, wo)


class RealGlimmerProvider:
    """Thin adapter over `quantize_glimmer_exl3_h128.GlimmerCheckpointReader`."""

    def __init__(self, model_dir: str, device: torch.device):
        self.cfg = REAL_GLIMMER_CFG
        self.device = device
        self.reader = q.GlimmerCheckpointReader(model_dir, device)

    def embed_bf16(self, token_ids: torch.Tensor) -> torch.Tensor:
        return q.rms_norm_unweighted(
            self.reader.embed_rows_bf16("model.language_model.embed_tokens", token_ids),
            self.cfg.rms_norm_eps,
        )

    def get_attn_weights(self, l: int):
        lp = f"model.language_model.layers.{l}"
        return (
            self.reader.get_bf16(f"{lp}.input_layernorm.weight"),
            self.reader.get_bf16(f"{lp}.post_attention_layernorm.weight"),
            self.reader.get_nvfp4_bf16(f"{lp}.self_attn.q_proj"),
            self.reader.get_nvfp4_bf16(f"{lp}.self_attn.k_proj"),
            self.reader.get_nvfp4_bf16(f"{lp}.self_attn.v_proj"),
            self.reader.get_nvfp4_bf16(f"{lp}.self_attn.gate_proj"),
            self.reader.get_nvfp4_bf16(f"{lp}.self_attn.o_proj"),
        )

    def get_mlp_weights(self, l: int):
        lp = f"model.language_model.layers.{l}"
        return (
            self.reader.get_bf16(f"{lp}.pre_feedforward_layernorm.weight"),
            self.reader.get_bf16(f"{lp}.post_feedforward_layernorm.weight"),
            self.reader.get_nvfp4_bf16(f"{lp}.mlp.gate_proj"),
            self.reader.get_nvfp4_bf16(f"{lp}.mlp.up_proj"),
            self.reader.get_nvfp4_bf16(f"{lp}.mlp.down_proj"),
        )

    def get_final_norm(self) -> torch.Tensor:
        return self.reader.get_bf16("model.language_model.norm.weight")

    def compute_lm_logits_fp32(self, h_final_bf16: torch.Tensor, final_ln_w: torch.Tensor) -> torch.Tensor:
        return q.compute_lm_logits_fp32(self.reader, h_final_bf16, final_ln_w)


class SyntheticMiniGlimmerProvider:
    """CPU-only synthetic Mini-Glimmer provider backed by a deterministic `.pt` state dict
    for multi-process CPU self-testing with zero GPU touch."""

    def __init__(self, state_path: str, cfg: ModelArchConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.state = torch.load(state_path, map_location="cpu", weights_only=True)

    @staticmethod
    def create_deterministic_checkpoint(dst_path: str, cfg: ModelArchConfig, seed: int = 202608) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        H, I, V = cfg.hidden_size, cfg.inter_size, cfg.vocab_size
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        state: Dict[str, torch.Tensor] = {}
        state["embed_tokens"] = (torch.randn(V, H, generator=gen) * 0.08).to(torch.bfloat16)
        state["final_norm"] = torch.zeros(H, dtype=torch.bfloat16)
        state["lm_head"] = (torch.randn(V, H, generator=gen) * (1.0 / math.sqrt(H))).to(torch.bfloat16)
        for l in range(cfg.num_layers):
            p = f"L{l}"
            state[f"{p}.in_ln"] = (torch.randn(H, generator=gen) * 0.02).to(torch.bfloat16)
            state[f"{p}.post_attn_ln"] = (torch.randn(H, generator=gen) * 0.02).to(torch.bfloat16)
            state[f"{p}.wq"] = (torch.randn(q_dim, H, generator=gen) * (0.5 / math.sqrt(H))).to(torch.bfloat16)
            state[f"{p}.wk"] = (torch.randn(kv_dim, H, generator=gen) * (0.5 / math.sqrt(H))).to(torch.bfloat16)
            state[f"{p}.wv"] = (torch.randn(kv_dim, H, generator=gen) * (0.5 / math.sqrt(H))).to(torch.bfloat16)
            state[f"{p}.wg"] = (torch.randn(q_dim, H, generator=gen) * (0.5 / math.sqrt(H))).to(torch.bfloat16)
            state[f"{p}.wo"] = (torch.randn(H, q_dim, generator=gen) * (0.5 / math.sqrt(q_dim))).to(torch.bfloat16)
            state[f"{p}.pre_ffn_ln"] = (torch.randn(H, generator=gen) * 0.02).to(torch.bfloat16)
            state[f"{p}.post_ffn_ln"] = (torch.randn(H, generator=gen) * 0.02).to(torch.bfloat16)
            # Realistic scaled MLP weights (small residual contribution so 4L logits stay well-conditioned)
            state[f"{p}.mlp_gate"] = (torch.randn(I, H, generator=gen) * (0.35 / math.sqrt(H))).to(torch.bfloat16)
            state[f"{p}.mlp_up"] = (torch.randn(I, H, generator=gen) * (0.35 / math.sqrt(H))).to(torch.bfloat16)
            state[f"{p}.mlp_down"] = (torch.randn(H, I, generator=gen) * (0.35 / math.sqrt(I))).to(torch.bfloat16)
        torch.save(state, dst_path)

    def embed_bf16(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(token_ids.cpu(), self.state["embed_tokens"]).to(self.device)
        return q.rms_norm_unweighted(emb, self.cfg.rms_norm_eps)

    def get_attn_weights(self, l: int):
        p = f"L{l}"
        return tuple(self.state[f"{p}.{k}"].to(self.device) for k in ("in_ln", "post_attn_ln", "wq", "wk", "wv", "wg", "wo"))

    def get_mlp_weights(self, l: int):
        p = f"L{l}"
        return tuple(
            self.state[f"{p}.{k}"].to(self.device)
            for k in ("pre_ffn_ln", "post_ffn_ln", "mlp_gate", "mlp_up", "mlp_down")
        )

    def get_final_norm(self) -> torch.Tensor:
        return self.state["final_norm"].to(self.device)

    def compute_lm_logits_fp32(self, h_final_bf16: torch.Tensor, final_ln_w: torch.Tensor) -> torch.Tensor:
        NS, NT, H = h_final_bf16.shape
        h_norm = q.centered_rms_norm(h_final_bf16, final_ln_w, self.cfg.rms_norm_eps).reshape(NS * NT, H)
        w_lm = self.state["lm_head"].to(self.device)
        raw = F.linear(h_norm, w_lm).float()
        scale_pre = self.cfg.output_multiplier / self.cfg.logit_softcap
        soft = torch.tanh(raw * scale_pre) * self.cfg.logit_softcap
        return soft.cpu().view(NS, NT, self.cfg.vocab_size)


# =============================================================================
# 6. Policy Resolver, Layer / Device Parsers & 52L Footprint Calculator
# =============================================================================

@dataclass(frozen=True)
class Exl3BitPolicy:
    target_bits: float
    swa_bpw: float
    sensitive_gu_bpw: float
    sensitive_down_bpw: float
    uniform: bool = False
    policy_name: str = "legacy"

    def layer_bpw(self, layer_idx: int, cfg: ModelArchConfig) -> Tuple[float, float, float]:
        if self.uniform:
            return (self.swa_bpw, self.swa_bpw, self.swa_bpw)
        if self.policy_name == "sensitivity-v2":
            if cfg.is_real_glimmer:
                return q.layer_bpw_policy(
                    layer_idx, policy="sensitivity-v2", target_bits=self.target_bits
                )
            # Synthetic Mini-Glimmer (6L self-test matches real 52L's 33% sensitive ratio & all tiers):
            #   L0,L3 (sens): (3.25,3.25,3.25) | L4 (high-drift): (2.875,2.875,3.25) |
            #   L5 (22b mid): (2.875,2.875,2.875) | L2 (med-drift): (2.50,2.50,2.875) | L1 (early): (2.50,2.50,2.50)
            if cfg.is_sensitive_layer(layer_idx):
                return (3.25, 3.25, 3.25)
            if layer_idx == 4 or (cfg.num_layers == 4 and layer_idx == 2):
                return (2.875, 2.875, 3.25)
            if layer_idx >= 5 or (cfg.num_layers == 4 and layer_idx == 1):
                return (2.875, 2.875, 2.875)
            if layer_idx == 2:
                return (2.50, 2.50, 2.875)
            return (2.50, 2.50, 2.50)
        if cfg.is_real_glimmer:
            bg, bu, bd = q.layer_bpw_policy(
                layer_idx, self.swa_bpw, self.sensitive_gu_bpw, policy="legacy"
            )
            if self.sensitive_down_bpw != 3.25 and cfg.is_sensitive_layer(layer_idx):
                bd = self.sensitive_down_bpw
            return (bg, bu, bd)
        if cfg.is_sensitive_layer(layer_idx):
            return (self.sensitive_gu_bpw, self.sensitive_gu_bpw, self.sensitive_down_bpw)
        return (self.swa_bpw, self.swa_bpw, self.swa_bpw)


def resolve_bit_policy(
    bits: Optional[float],
    swa_bpw_override: Optional[float] = None,
    sensitive_gu_bpw_override: Optional[float] = None,
    policy_name: str = "auto",
) -> Exl3BitPolicy:
    """Resolve `--bits` and `--policy` into exact E_8 shell rates matching `quantize_glimmer_exl3_h128.py`."""
    if policy_name not in ("auto", "legacy", "sensitivity-v2"):
        raise ValueError(f"Unsupported --policy {policy_name!r}; expected 'auto', 'legacy', or 'sensitivity-v2'")

    if swa_bpw_override is not None or sensitive_gu_bpw_override is not None:
        swa = 2.50 if swa_bpw_override is None else q.canonical_e8_bpw(swa_bpw_override)
        sgu = 2.50 if sensitive_gu_bpw_override is None else q.canonical_e8_bpw(sensitive_gu_bpw_override)
        for v in (swa, sgu):
            if v not in q.E8_RATE_SPECS:
                raise ValueError(f"Unsupported E_8 bpw override {v}; valid: {sorted(q.E8_RATE_SPECS)}")
        tb = float(bits) if bits is not None else 2.58
        return Exl3BitPolicy(
            target_bits=tb, swa_bpw=swa, sensitive_gu_bpw=sgu, sensitive_down_bpw=3.25, policy_name="legacy"
        )

    if bits is None:
        bits = 2.90 if policy_name == "sensitivity-v2" else 2.58

    b = round(float(bits), 3)
    b2 = round(float(bits), 2)

    if policy_name == "sensitivity-v2" or (policy_name == "auto" and b2 in q.SENSITIVITY_V2_SUPPORTED_BITS and b not in q.E8_RATE_SPECS):
        if b2 not in q.SENSITIVITY_V2_SUPPORTED_BITS:
            raise ValueError(
                f"Unsupported --bits {bits} for --policy sensitivity-v2. "
                f"Supported: {q.SENSITIVITY_V2_SUPPORTED_BITS} (default: 2.90)."
            )
        return Exl3BitPolicy(
            target_bits=b2,
            swa_bpw=2.875,
            sensitive_gu_bpw=3.25,
            sensitive_down_bpw=3.25,
            uniform=False,
            policy_name="sensitivity-v2",
        )

    if b2 == 2.58:
        # Flagship Wave 8 profile: 35 SWA @ 2.50, 17 Sensitive GU @ 2.50 / Down @ 3.25
        # => 2.5817 bpw avg MLP + NVFP4 Attn (2.49 GB) + LM-Head (0.76 GB) = 9.94 GB total!
        return Exl3BitPolicy(target_bits=2.58, swa_bpw=2.50, sensitive_gu_bpw=2.50, sensitive_down_bpw=3.25, policy_name="legacy")
    if b2 == 2.41:
        return Exl3BitPolicy(target_bits=2.41, swa_bpw=2.25, sensitive_gu_bpw=2.50, sensitive_down_bpw=3.25, policy_name="legacy")
    if b2 == 2.75:
        return Exl3BitPolicy(target_bits=2.75, swa_bpw=2.50, sensitive_gu_bpw=3.25, sensitive_down_bpw=3.25, policy_name="legacy")
    if b in q.E8_RATE_SPECS:
        return Exl3BitPolicy(target_bits=b, swa_bpw=b, sensitive_gu_bpw=b, sensitive_down_bpw=b, uniform=True, policy_name="legacy")
    raise ValueError(
        f"Unsupported --bits {bits}. Supported profiles: 2.58 (Wave 8 default), 2.41, 2.75, "
        f"sensitivity-v2 {q.SENSITIVITY_V2_SUPPORTED_BITS}, or uniform E_8 rates {sorted(q.E8_RATE_SPECS)}."
    )


def compute_footprint_summary(
    policy: Exl3BitPolicy,
    cfg: ModelArchConfig,
    exported_layer_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact exported bytes AND full-52L weight footprint, compression ratio vs NVFP4, and speedup."""
    exported_exl3_bytes = sum(int(r["file_bytes"]) for r in exported_layer_records)
    shell_counts_156: Optional[Dict[str, int]] = None
    d_kl_projection: Optional[Dict[str, float]] = None

    if cfg.is_real_glimmer:
        if not policy.uniform:
            b = q.compute_52l_memory_budget(
                policy.swa_bpw,
                policy.sensitive_gu_bpw,
                policy=policy.policy_name,
                target_bits=policy.target_bits if policy.policy_name == "sensitivity-v2" else None,
            )
            attn_gb = float(b["attn_nvfp4_gb"])
            lm_gb = float(b["lm_head_nvfp4_gb"])
            mlp_nvfp4_gb = float(b["mlp_nvfp4_gb"])
            mlp_exl3_gb = float(b["mlp_exl3_gb"])
            avg_mlp_bpw = float(b["avg_mlp_bpw"])
            total_nvfp4_active_gb = float(b["total_nvfp4_gb"])
            total_exl3_active_gb = float(b["total_exl3_gb"])
            shell_counts_156 = dict(b["shell_counts_156"])  # type: ignore[arg-type]
            d_kl_projection = q.project_52l_dkl_from_stage6b(
                policy=policy.policy_name,
                target_bits=policy.target_bits if policy.policy_name == "sensitivity-v2" else None,
                swa_bpw=policy.swa_bpw,
                sensitive_gu_bpw=policy.sensitive_gu_bpw,
            )
        else:
            attn_params_per_l = (4096 + 256 + 256 + 4096 + 4096) * cfg.hidden_size
            attn_gb = (cfg.num_layers * attn_params_per_l * 4.50 / 8.0) / 1e9
            lm_gb = (cfg.vocab_size * cfg.hidden_size * 4.50 / 8.0) / 1e9
            mlp_mat_params = cfg.inter_size * cfg.hidden_size
            mlp_nvfp4_gb = (cfg.num_layers * 3 * mlp_mat_params * 4.50 / 8.0) / 1e9
            mlp_exl3_gb = (cfg.num_layers * 3 * mlp_mat_params * policy.swa_bpw / 8.0) / 1e9
            avg_mlp_bpw = policy.swa_bpw
            total_nvfp4_active_gb = attn_gb + lm_gb + mlp_nvfp4_gb
            total_exl3_active_gb = attn_gb + lm_gb + mlp_exl3_gb
        embed_nvfp4_gb = (cfg.vocab_size * cfg.hidden_size * 4.50 / 8.0) / 1e9
    else:
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        attn_params_per_l = (q_dim + kv_dim + kv_dim + q_dim + q_dim) * cfg.hidden_size
        attn_gb = (cfg.num_layers * attn_params_per_l * 4.50 / 8.0) / 1e9
        lm_gb = (cfg.vocab_size * cfg.hidden_size * 4.50 / 8.0) / 1e9
        embed_nvfp4_gb = lm_gb
        mlp_mat_params = cfg.inter_size * cfg.hidden_size
        mlp_nvfp4_gb = (cfg.num_layers * 3 * mlp_mat_params * 4.50 / 8.0) / 1e9
        mlp_bits_sum = 0.0
        for l in range(cfg.num_layers):
            bg, bu, bd = policy.layer_bpw(l, cfg)
            mlp_bits_sum += bg + bu + bd
        avg_mlp_bpw = mlp_bits_sum / (cfg.num_layers * 3.0)
        mlp_exl3_gb = (mlp_mat_params * mlp_bits_sum / 8.0) / 1e9
        total_nvfp4_active_gb = attn_gb + lm_gb + mlp_nvfp4_gb
        total_exl3_active_gb = attn_gb + lm_gb + mlp_exl3_gb

    # If full model exported, also compute exact measured GB from actual serialized .exl3 files
    full_exported = len(exported_layer_records) == cfg.num_layers
    measured_mlp_exl3_gb = exported_exl3_bytes / 1e9
    effective_mlp_gb = measured_mlp_exl3_gb if full_exported else mlp_exl3_gb
    effective_total_active_gb = attn_gb + lm_gb + effective_mlp_gb
    projected_speedup = total_nvfp4_active_gb / max(effective_total_active_gb, 1e-12)
    comp_vs_15_6 = (
        NVFP4_CHECKPOINT_REF_GB / max(effective_total_active_gb, 1e-12)
        if cfg.is_real_glimmer
        else (total_nvfp4_active_gb + embed_nvfp4_gb) / max(effective_total_active_gb, 1e-12)
    )

    out_fp: Dict[str, Any] = {
        "exported_layers_count": len(exported_layer_records),
        "total_model_layers": cfg.num_layers,
        "full_export": full_exported,
        "exported_exl3_mlp_bytes": int(exported_exl3_bytes),
        "exported_exl3_mlp_gb": round(measured_mlp_exl3_gb, 6),
        "policy_full_mlp_exl3_gb": round(mlp_exl3_gb, 6),
        "attn_nvfp4_gb": round(attn_gb, 6),
        "lm_head_nvfp4_gb": round(lm_gb, 6),
        "embed_nvfp4_gb": round(embed_nvfp4_gb, 6),
        "mlp_nvfp4_gb": round(mlp_nvfp4_gb, 6),
        "avg_mlp_bpw": round(avg_mlp_bpw, 4),
        "total_nvfp4_active_gb": round(total_nvfp4_active_gb, 6),
        "nvfp4_checkpoint_reference_gb": NVFP4_CHECKPOINT_REF_GB if cfg.is_real_glimmer else round(total_nvfp4_active_gb + embed_nvfp4_gb, 6),
        "total_weight_gb": round(effective_total_active_gb, 6),
        "compression_ratio_vs_nvfp4_active": round(projected_speedup, 4),
        "compression_ratio_vs_nvfp4_15_6gb": round(comp_vs_15_6, 4),
        "projected_speedup": round(projected_speedup, 4),
    }
    if shell_counts_156 is not None:
        out_fp["shell_counts_156"] = shell_counts_156
    if d_kl_projection is not None:
        out_fp["stage6b_d_kl_projection"] = d_kl_projection
    return out_fp


def parse_layers_spec(spec: str, num_layers: int) -> List[int]:
    """Parse layer list/range syntax such as '0-51', '0-3', '0,3,24,27', '0-7,48-51'."""
    out: List[int] = []
    seen = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"Invalid descending layer range: {p}")
            rng = range(lo, hi + 1)
        else:
            v = int(p)
            rng = range(v, v + 1)
        for l in rng:
            if l < 0 or l >= num_layers:
                raise ValueError(f"Layer index {l} out of valid range [0, {num_layers - 1}]")
            if l not in seen:
                seen.add(l)
                out.append(l)
    if not out:
        raise ValueError(f"Empty --layers specification: {spec!r}")
    out.sort()
    return out


def parse_devices_spec(spec: str, force_cpu: bool = False) -> List[str]:
    """Parse device string ('auto', '0,1,2,3', 'cuda:0,cuda:1', 'cpu:2').
    When force_cpu=True or spec starts with 'cpu', NEVER touches torch.cuda!"""
    s = spec.strip().lower()
    if force_cpu:
        if s.startswith("cpu:"):
            n = max(1, int(s.split(":", 1)[1]))
            return [f"cpu:{i}" for i in range(n)]
        return ["cpu:0", "cpu:1"]
    if s.startswith("cpu"):
        if ":" in s:
            n = max(1, int(s.split(":", 1)[1]))
            return [f"cpu:{i}" for i in range(n)]
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return [f"cpu:{i}" for i in range(max(1, len(parts)))]
    if s == "auto":
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpu > 0:
            return [f"cuda:{i}" for i in range(n_gpu)]
        return ["cpu:0"]
    devs: List[str] = []
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        if p.startswith("cuda:"):
            devs.append(p)
        elif p.isdigit():
            devs.append(f"cuda:{int(p)}")
        else:
            raise ValueError(f"Unrecognized device entry {p!r} in --devices {spec!r}")
    if not devs:
        raise ValueError(f"No devices parsed from --devices {spec!r}")
    return devs


def partition_layers_evenly(layers: List[int], num_workers: int) -> List[List[int]]:
    """Partition sorted layers into contiguous balanced shards across workers."""
    w = min(max(1, num_workers), len(layers))
    base = len(layers) // w
    rem = len(layers) % w
    shards: List[List[int]] = []
    cur = 0
    for r in range(w):
        cnt = base + (1 if r < rem else 0)
        shards.append(layers[cur : cur + cnt])
        cur += cnt
    return shards


def _device_from_worker_str(dev_str: str) -> torch.device:
    if dev_str.startswith("cpu"):
        return torch.device("cpu")
    return torch.device(dev_str)


# =============================================================================
# 7. Multi-GPU Wavefront Layer-Sharded Worker & Quantization Engine
# =============================================================================

@torch.no_grad()
def _forward_layer_base(
    h: torch.Tensor,
    provider: Any,
    layer_idx: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask_local: torch.Tensor,
    mask_global: torch.Tensor,
    cfg: ModelArchConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run exact base NVFP4 layer forward pass; returns (h_out, x_mlp_in)."""
    in_ln, post_attn_ln, wq, wk, wv, wg, wo = provider.get_attn_weights(layer_idx)
    h_norm = q.centered_rms_norm(h, in_ln, cfg.rms_norm_eps)
    attn_out = run_attention_cfg(h_norm, wq, wk, wv, wg, wo, layer_idx, cos, sin, mask_local, mask_global, cfg)
    h = h + q.centered_rms_norm(attn_out, post_attn_ln, cfg.post_norm_eps)
    del in_ln, post_attn_ln, wq, wk, wv, wg, wo, h_norm, attn_out

    pre_ffn_ln, post_ffn_ln, w_gate, w_up, w_down = provider.get_mlp_weights(layer_idx)
    x_mlp = q.centered_rms_norm(h, pre_ffn_ln, cfg.rms_norm_eps)
    mid = (F.silu(F.linear(x_mlp, w_gate).float()) * F.linear(x_mlp, w_up).float()).to(torch.bfloat16)
    y_mlp = F.linear(mid, w_down)
    h = h + q.centered_rms_norm(y_mlp, post_ffn_ln, cfg.post_norm_eps)
    del pre_ffn_ln, post_ffn_ln, w_gate, w_up, w_down, mid, y_mlp
    return h, x_mlp


@torch.no_grad()
def _quantize_single_layer(
    layer_idx: int,
    provider: Any,
    x_mlp_cal: Optional[torch.Tensor],
    policy: Exl3BitPolicy,
    cfg: ModelArchConfig,
    H128: torch.Tensor,
    ldlq_blk: int,
    out_exl3_path: str,
    device_label: str,
    calib_tokens_synthetic: int = 512,
) -> Dict[str, Any]:
    """Quantize layer `layer_idx`'s Gate, Up, and Down projections via exact two-sided H_128 +
    Block-LDLQ + Conway-Sloane E_8, pack bitstreams, write atomic `.exl3`, and return metrics."""
    t_l0 = time.perf_counter()
    device = H128.device
    H, I = cfg.hidden_size, cfg.inter_size
    bg, bu, bd = policy.layer_bpw(layer_idx, cfg)
    tag = cfg.layer_tag(layer_idx)

    pre_ffn_ln, post_ffn_ln, w_gate, w_up, w_down = provider.get_mlp_weights(layer_idx)
    del pre_ffn_ln, post_ffn_ln

    if x_mlp_cal is not None:
        X_gu_cal = x_mlp_cal.to(device=device, dtype=torch.float32).reshape(-1, H)
        X_gu_bf16 = X_gu_cal.to(torch.bfloat16)
        mid_cal = (F.silu(F.linear(X_gu_bf16, w_gate).float()) * F.linear(X_gu_bf16, w_up).float()).to(torch.bfloat16)
        X_dn_cal = mid_cal.float()
        X_gu_eval = X_gu_bf16[: min(32, X_gu_bf16.shape[0])]
        X_dn_eval = mid_cal[: min(32, mid_cal.shape[0])]
        n_tok_cal = int(X_gu_cal.shape[0])
    else:
        # Deterministic synthetic activation calibration (fast proxy mode)
        gen = torch.Generator(device="cpu").manual_seed(700000 + layer_idx * 97)
        n_tok_cal = max(64, int(calib_tokens_synthetic))
        X_gu_cal = torch.randn((n_tok_cal, H), generator=gen, dtype=torch.float32).to(device)
        X_gu_bf16 = X_gu_cal.to(torch.bfloat16)
        mid_cal = (F.silu(F.linear(X_gu_bf16, w_gate).float()) * F.linear(X_gu_bf16, w_up).float()).to(torch.bfloat16)
        X_dn_cal = mid_cal.float()
        X_gu_eval = X_gu_bf16[: min(32, n_tok_cal)]
        X_dn_eval = mid_cal[: min(32, n_tok_cal)]

    # Exact deterministic Rademacher seeds matching `quantize_glimmer_exl3_h128.py`!
    seed_in_gu = 10000 + layer_idx * 10 + 1
    seed_out_gu = 10000 + layer_idx * 10 + 2
    seed_in_dn = 10000 + layer_idx * 10 + 4
    seed_out_dn = 10000 + layer_idx * 10 + 5

    d_in_gu = q.make_rademacher_signs(H, seed_in_gu, device)
    d_out_gu = q.make_rademacher_signs(I * 2, seed_out_gu, device)
    d_in_dn = q.make_rademacher_signs(I, seed_in_dn, device)
    d_out_dn = q.make_rademacher_signs(H, seed_out_dn, device)

    # 1) Gate + Up Hessian & Quantization
    H_gu = (X_gu_cal.T @ X_gu_cal) / float(n_tok_cal)
    C_gu, info_gu = q.build_cholesky_from_hessian(H_gu, d_in_gu, H128, num_tokens=n_tok_cal, return_info=True)
    del H_gu

    if bg == bu:
        W_gu_stacked = torch.cat([w_gate, w_up], dim=0)
        res_gu = q.quantize_matrix_exl3_h128_e8(
            W_gu_stacked, C_gu, d_out_gu, d_in_gu, H128, bg, X_gu_eval, ldlq_blk=ldlq_blk, pack_codes=False
        )
        wg_q = res_gu.w_dequant_bf16[:I]
        wu_q = res_gu.w_dequant_bf16[I:]
        gate_codes = res_gu.e8_codes_fp16[:I]
        up_codes = res_gu.e8_codes_fp16[I:]
        gate_scales = res_gu.group_scales_fp16[:I]
        up_scales = res_gu.group_scales_fp16[I:]
        sqnr_gate = 10.0 * math.log10(
            w_gate.float().pow(2).mean().item() / max((w_gate.float() - wg_q.float()).pow(2).mean().item(), 1e-18)
        )
        sqnr_up = 10.0 * math.log10(
            w_up.float().pow(2).mean().item() / max((w_up.float() - wu_q.float()).pow(2).mean().item(), 1e-18)
        )
        gain_gate = res_gu.e8_gain_db
        gain_up = res_gu.e8_gain_db
        mma_gu_err = res_gu.mma_fp16_rel_err
        rt_gu_err = res_gu.e8_codec_roundtrip_err
        del W_gu_stacked
    else:
        res_g = q.quantize_matrix_exl3_h128_e8(
            w_gate, C_gu, d_out_gu[:I], d_in_gu, H128, bg, X_gu_eval, ldlq_blk=ldlq_blk, pack_codes=False
        )
        res_u = q.quantize_matrix_exl3_h128_e8(
            w_up, C_gu, d_out_gu[I:], d_in_gu, H128, bu, X_gu_eval, ldlq_blk=ldlq_blk, pack_codes=False
        )
        wg_q, wu_q = res_g.w_dequant_bf16, res_u.w_dequant_bf16
        gate_codes, up_codes = res_g.e8_codes_fp16, res_u.e8_codes_fp16
        gate_scales, up_scales = res_g.group_scales_fp16, res_u.group_scales_fp16
        sqnr_gate, sqnr_up = res_g.sqnr_db_e8, res_u.sqnr_db_e8
        gain_gate, gain_up = res_g.e8_gain_db, res_u.e8_gain_db
        mma_gu_err = max(res_g.mma_fp16_rel_err, res_u.mma_fp16_rel_err)
        rt_gu_err = max(res_g.e8_codec_roundtrip_err, res_u.e8_codec_roundtrip_err)
    del C_gu

    # 2) Down Hessian & Quantization
    H_dn = (X_dn_cal.T @ X_dn_cal) / float(n_tok_cal)
    C_dn, info_dn = q.build_cholesky_from_hessian(H_dn, d_in_dn, H128, num_tokens=n_tok_cal, return_info=True)
    del H_dn

    res_dn = q.quantize_matrix_exl3_h128_e8(
        w_down, C_dn, d_out_dn, d_in_dn, H128, bd, X_dn_eval, ldlq_blk=ldlq_blk, pack_codes=False
    )
    wd_q = res_dn.w_dequant_bf16
    del C_dn

    # 3) Layer Proxy Fidelity (Activation-Weighted Output Cosine, SQNR, MSE)
    y_ref = F.linear(mid_cal, w_down).float()
    mid_q = (F.silu(F.linear(X_gu_bf16, wg_q).float()) * F.linear(X_gu_bf16, wu_q).float()).to(torch.bfloat16)
    y_q = F.linear(mid_q, wd_q).float()
    act_cos = float(F.cosine_similarity(y_ref, y_q, dim=-1).mean().item())
    act_mse = float((y_ref - y_q).pow(2).mean().item())
    act_sig = float(y_ref.pow(2).mean().clamp_min(1e-12).item())
    act_sqnr_db = 10.0 * math.log10(act_sig / max(act_mse, 1e-18))
    del y_ref, mid_q, y_q, mid_cal, X_gu_cal, X_gu_bf16, X_dn_cal, wg_q, wu_q, wd_q

    # 4) Bijective E_8 Bitstream Encoding & Packing via FastE8Codec + E8SphericalCodec
    fast_g = get_fast_e8_codec(bg, device)
    fast_u = get_fast_e8_codec(bu, device)
    fast_d = get_fast_e8_codec(bd, device)

    pk_gate, rt_pk_g = fast_g.encode_and_pack_matrix(gate_codes)
    pk_up, rt_pk_u = fast_u.encode_and_pack_matrix(up_codes)
    pk_dn, rt_pk_d = fast_d.encode_and_pack_matrix(res_dn.e8_codes_fp16)

    max_codec_rt = max(rt_gu_err, res_dn.e8_codec_roundtrip_err, rt_pk_g, rt_pk_u, rt_pk_d)
    if max_codec_rt != 0.0:
        raise RuntimeError(f"Non-zero E_8 bijective codec roundtrip error on L{layer_idx:02d}: {max_codec_rt}")

    matrices = [
        Exl3MatrixBlob(
            proj_kind=PROJ_KIND_GATE,
            rows=I,
            cols=H,
            padded_rows=gate_codes.shape[0],
            padded_cols=gate_codes.shape[1],
            bpw=bg,
            d_in_seed=seed_in_gu,
            d_out_seed=seed_out_gu,
            d_out_total_len=2 * I,
            d_out_slice_offset=0,
            packed_codes=pk_gate,
            scales_fp16=gate_scales.detach().cpu().numpy(),
            sqnr_db_e8=sqnr_gate,
            e8_gain_db=gain_gate,
        ),
        Exl3MatrixBlob(
            proj_kind=PROJ_KIND_UP,
            rows=I,
            cols=H,
            padded_rows=up_codes.shape[0],
            padded_cols=up_codes.shape[1],
            bpw=bu,
            d_in_seed=seed_in_gu,
            d_out_seed=seed_out_gu,
            d_out_total_len=2 * I,
            d_out_slice_offset=I,
            packed_codes=pk_up,
            scales_fp16=up_scales.detach().cpu().numpy(),
            sqnr_db_e8=sqnr_up,
            e8_gain_db=gain_up,
        ),
        Exl3MatrixBlob(
            proj_kind=PROJ_KIND_DOWN,
            rows=H,
            cols=I,
            padded_rows=res_dn.e8_codes_fp16.shape[0],
            padded_cols=res_dn.e8_codes_fp16.shape[1],
            bpw=bd,
            d_in_seed=seed_in_dn,
            d_out_seed=seed_out_dn,
            d_out_total_len=H,
            d_out_slice_offset=0,
            packed_codes=pk_dn,
            scales_fp16=res_dn.group_scales_fp16.detach().cpu().numpy(),
            sqnr_db_e8=res_dn.sqnr_db_e8,
            e8_gain_db=res_dn.e8_gain_db,
        ),
    ]

    blob_meta = write_exl3_layer_atomic(
        dst_path=out_exl3_path,
        layer_idx=layer_idx,
        hidden_size=H,
        inter_size=I,
        matrices=matrices,
        hadamard_blk=q.H_BLK,
    )
    # Immediate fail-closed CRC32 verification on staged file
    verify_meta = read_and_verify_exl3_layer(out_exl3_path, verify_crc=True, extract_payload=False)

    quant_time_s = time.perf_counter() - t_l0
    avg_e8_gain = (gain_gate + gain_up + res_dn.e8_gain_db) / 3.0
    max_mma_err = max(mma_gu_err, res_dn.mma_fp16_rel_err)

    del w_gate, w_up, w_down, gate_codes, up_codes, gate_scales, up_scales, res_dn

    return {
        "layer_idx": int(layer_idx),
        "tag": tag,
        "staged_path": out_exl3_path,
        "shard_device": device_label,
        "file_bytes": int(verify_meta["total_file_bytes"]),
        "file_crc32": blob_meta["file_crc32"],
        "file_sha256": blob_meta["file_sha256"],
        "header_crc32": verify_meta["header_crc32"],
        "payload_crc32": verify_meta["payload_crc32"],
        "sign_crc32": verify_meta["sign_crc32"],
        "bpw_gate": float(bg),
        "bpw_up": float(bu),
        "bpw_down": float(bd),
        "avg_bpw": round((bg + bu + bd) / 3.0, 4),
        "sqnr_db_gate": round(sqnr_gate, 4),
        "sqnr_db_up": round(sqnr_up, 4),
        "sqnr_db_down": round(float(verify_meta["entries"][2]["sqnr_db_e8"]), 4),
        "e8_gain_db": round(avg_e8_gain, 4),
        "act_cosine": round(act_cos, 6),
        "act_sqnr_db": round(act_sqnr_db, 4),
        "act_mse": float(act_mse),
        "mma_fp16_rel_err": float(max_mma_err),
        "codec_rt_err": float(max_codec_rt),
        "damp_gu": round(float(info_gu["damp_ratio"]), 4),
        "damp_dn": round(float(info_dn["damp_ratio"]), 4),
        "regime_dn": str(info_dn["regime"]),
        "quant_time_s": round(quant_time_s, 4),
    }


def _shard_worker_entry(
    rank: int,
    world_size: int,
    device_str: str,
    shard_layers: List[int],
    next_shard_first_layer: Optional[int],
    cfg_dict: Dict[str, Any],
    policy_dict: Dict[str, Any],
    model_source: str,
    staging_dir: str,
    calib_mode: str,
    calib_ids_path: Optional[str],
    calib_tokens_synthetic: int,
    ldlq_blk: int,
    cpu_threads: int,
    in_queue: Optional[Any],
    out_queue: Optional[Any],
    result_queue: Any,
    abort_event: Any,
) -> None:
    """Spawned worker process owning one contiguous shard of transformer layers."""
    notified_downstream = False
    t_worker0 = time.perf_counter()
    try:
        cfg = ModelArchConfig(**cfg_dict)
        policy = Exl3BitPolicy(**policy_dict)
        device = _device_from_worker_str(device_str)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        elif cpu_threads > 0:
            torch.set_num_threads(cpu_threads)

        if cfg.is_real_glimmer:
            provider: Any = RealGlimmerProvider(model_source, device)
        else:
            provider = SyntheticMiniGlimmerProvider(model_source, cfg, device)

        H128 = q.build_hadamard_128(device)
        shard_dir = os.path.join(staging_dir, f"shard_{rank:02d}")
        os.makedirs(shard_dir, exist_ok=True)

        target_set = set(shard_layers)
        first_l = shard_layers[0]
        last_l = shard_layers[-1]
        layer_records: List[Dict[str, Any]] = []
        wavefront_wait_s = 0.0
        wavefront_fwd_s = 0.0

        if calib_mode == "real":
            assert calib_ids_path is not None
            calib_ids = torch.load(calib_ids_path, map_location="cpu", weights_only=True)
            Bc, S = calib_ids.shape
            cos, sin = build_rope_cache_cfg(S, cfg, device)
            mask_local, mask_global = make_causal_masks_cfg(S, cfg, device)

            # Receive or initialize hidden state entering `first_l`
            if rank == 0:
                h_cur = provider.embed_bf16(calib_ids.to(device))
                # Advance prefix layers [0 .. first_l - 1] if exporting a non-zero layer subset
                for pre_l in range(0, first_l):
                    h_cur, _ = _forward_layer_base(h_cur, provider, pre_l, cos, sin, mask_local, mask_global, cfg)
            else:
                t_w0 = time.perf_counter()
                while True:
                    if abort_event is not None and abort_event.is_set():
                        raise RuntimeError(
                            f"Abort signaled while rank {rank} waited on upstream wavefront handoff"
                        )
                    try:
                        status, payload = in_queue.get(timeout=1.0)
                        break
                    except queue.Empty:
                        continue
                wavefront_wait_s = time.perf_counter() - t_w0
                if status != "OK":
                    raise RuntimeError(f"Upstream shard failed before rank {rank}: {payload}")
                h_cur = torch.load(payload, map_location="cpu", weights_only=True).to(device)

            # Decide sweep range: if downstream rank exists, advance to `next_shard_first_layer`
            # immediately and hand off boundary tensor so all GPUs run quantization in parallel!
            if out_queue is not None and next_shard_first_layer is not None:
                t_f0 = time.perf_counter()
                # Cache x_mlp_cal on CPU if total footprint <= 1 GiB (avoids re-running attention!)
                bytes_per_layer = Bc * S * cfg.hidden_size * 2
                can_cache = (bytes_per_layer * len(shard_layers)) <= (1024 * 1024 * 1024)
                cached_x_mlp: Dict[int, torch.Tensor] = {}
                h_start_cpu = None if can_cache else h_cur.detach().cpu()

                for l in range(first_l, next_shard_first_layer):
                    h_cur, x_mlp = _forward_layer_base(h_cur, provider, l, cos, sin, mask_local, mask_global, cfg)
                    if can_cache and l in target_set:
                        cached_x_mlp[l] = x_mlp.detach().cpu()
                    del x_mlp

                boundary_path = os.path.join(staging_dir, f"boundary_{rank:02d}_to_{rank + 1:02d}.pt")
                tmp_b = boundary_path + f".tmp.{os.getpid()}"
                torch.save(h_cur.detach().cpu(), tmp_b)
                os.replace(tmp_b, boundary_path)
                out_queue.put(("OK", boundary_path))
                notified_downstream = True
                del h_cur
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                wavefront_fwd_s = time.perf_counter() - t_f0

                if can_cache:
                    for l in shard_layers:
                        out_path = os.path.join(shard_dir, f"layer_{l:02d}.exl3")
                        rec = _quantize_single_layer(
                            layer_idx=l,
                            provider=provider,
                            x_mlp_cal=cached_x_mlp.pop(l),
                            policy=policy,
                            cfg=cfg,
                            H128=H128,
                            ldlq_blk=ldlq_blk,
                            out_exl3_path=out_path,
                            device_label=device_str,
                        )
                        layer_records.append(rec)
                        print(
                            f"  [Rank {rank} | {device_str}] L{l:02d} [{rec['tag']:7s}] "
                            f"bpw=({fmt_bpw(rec['bpw_gate'])},{fmt_bpw(rec['bpw_up'])},{fmt_bpw(rec['bpw_down'])}) | "
                            f"W-SQNR=(G:{rec['sqnr_db_gate']:.2f}, U:{rec['sqnr_db_up']:.2f}, D:{rec['sqnr_db_down']:.2f}) dB "
                            f"[E8+{rec['e8_gain_db']:.2f} dB] | Act-Cos={rec['act_cosine']:.5f} | "
                            f"CRC={rec['file_crc32']} | {rec['quant_time_s']:.2f}s",
                            flush=True,
                        )
                else:
                    assert h_start_cpu is not None
                    h_cur = h_start_cpu.to(device)
                    for l in range(first_l, last_l + 1):
                        h_cur, x_mlp = _forward_layer_base(h_cur, provider, l, cos, sin, mask_local, mask_global, cfg)
                        if l in target_set:
                            out_path = os.path.join(shard_dir, f"layer_{l:02d}.exl3")
                            rec = _quantize_single_layer(
                                layer_idx=l,
                                provider=provider,
                                x_mlp_cal=x_mlp,
                                policy=policy,
                                cfg=cfg,
                                H128=H128,
                                ldlq_blk=ldlq_blk,
                                out_exl3_path=out_path,
                                device_label=device_str,
                            )
                            layer_records.append(rec)
                        del x_mlp
                    del h_cur
            else:
                # Last rank: single-pass forward + quantize with zero extra sweep!
                for l in range(first_l, last_l + 1):
                    h_cur, x_mlp = _forward_layer_base(h_cur, provider, l, cos, sin, mask_local, mask_global, cfg)
                    if l in target_set:
                        out_path = os.path.join(shard_dir, f"layer_{l:02d}.exl3")
                        rec = _quantize_single_layer(
                            layer_idx=l,
                            provider=provider,
                            x_mlp_cal=x_mlp,
                            policy=policy,
                            cfg=cfg,
                            H128=H128,
                            ldlq_blk=ldlq_blk,
                            out_exl3_path=out_path,
                            device_label=device_str,
                        )
                        layer_records.append(rec)
                        print(
                            f"  [Rank {rank} | {device_str}] L{l:02d} [{rec['tag']:7s}] "
                            f"bpw=({fmt_bpw(rec['bpw_gate'])},{fmt_bpw(rec['bpw_up'])},{fmt_bpw(rec['bpw_down'])}) | "
                            f"W-SQNR=(G:{rec['sqnr_db_gate']:.2f}, U:{rec['sqnr_db_up']:.2f}, D:{rec['sqnr_db_down']:.2f}) dB "
                            f"[E8+{rec['e8_gain_db']:.2f} dB] | Act-Cos={rec['act_cosine']:.5f} | "
                            f"CRC={rec['file_crc32']} | {rec['quant_time_s']:.2f}s",
                            flush=True,
                        )
                    del x_mlp
                del h_cur
        else:
            # Synthetic activation mode: zero wavefront dependency, immediate full parallelism!
            if out_queue is not None:
                out_queue.put(("OK", ""))
                notified_downstream = True
            for l in shard_layers:
                out_path = os.path.join(shard_dir, f"layer_{l:02d}.exl3")
                rec = _quantize_single_layer(
                    layer_idx=l,
                    provider=provider,
                    x_mlp_cal=None,
                    policy=policy,
                    cfg=cfg,
                    H128=H128,
                    ldlq_blk=ldlq_blk,
                    out_exl3_path=out_path,
                    device_label=device_str,
                    calib_tokens_synthetic=calib_tokens_synthetic,
                )
                layer_records.append(rec)
                print(
                    f"  [Rank {rank} | {device_str}] L{l:02d} [{rec['tag']:7s}] (synthetic) "
                    f"W-SQNR=(G:{rec['sqnr_db_gate']:.2f}, U:{rec['sqnr_db_up']:.2f}, D:{rec['sqnr_db_down']:.2f}) dB | "
                    f"CRC={rec['file_crc32']} | {rec['quant_time_s']:.2f}s",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        worker_wall_s = time.perf_counter() - t_worker0
        shard_report = {
            "rank": rank,
            "world_size": world_size,
            "device": device_str,
            "layers": shard_layers,
            "wavefront_wait_s": round(wavefront_wait_s, 4),
            "wavefront_fwd_s": round(wavefront_fwd_s, 4),
            "worker_wall_s": round(worker_wall_s, 4),
            "records": layer_records,
        }
        shard_report_path = os.path.join(shard_dir, f"shard_{rank:02d}_report.json")
        atomic_write_json(shard_report_path, shard_report)
        result_queue.put(("OK", rank, shard_report_path))
    except Exception:
        tb = traceback.format_exc()
        if abort_event is not None:
            try:
                abort_event.set()
            except Exception:
                pass
        if out_queue is not None and not notified_downstream:
            try:
                out_queue.put(("ERR", f"Rank {rank} failed:\n{tb}"))
            except Exception:
                pass
        result_queue.put(("ERR", rank, tb))


def _collect_worker_reports_or_abort(
    procs: Sequence[Any],
    result_queue: Any,
    abort_event: Any,
    poll_timeout_s: float = 1.0,
) -> Tuple[Dict[int, Dict[str, Any]], List[Tuple[int, str]]]:
    """Poll worker result_queue with timeout, detecting SIGKILL/OOM exits (p.is_alive/exitcode)
    and signaling abort_event to terminate siblings cleanly without hanging forever."""
    world_size = len(procs)
    shard_reports: Dict[int, Dict[str, Any]] = {}
    errors: List[Tuple[int, str]] = []
    completed_ranks: set[int] = set()

    while len(completed_ranks) < world_size:
        try:
            status, rank_id, payload = result_queue.get(timeout=poll_timeout_s)
            rid = int(rank_id)
            completed_ranks.add(rid)
            if status == "OK":
                with open(payload, "r", encoding="utf-8") as f:
                    shard_reports[rid] = json.load(f)
            else:
                errors.append((rid, str(payload)))
                abort_event.set()
                break
        except queue.Empty:
            dead_unreported: List[Tuple[int, Optional[int], Optional[int]]] = []
            for r_idx, p in enumerate(procs):
                if r_idx not in completed_ranks and not p.is_alive():
                    dead_unreported.append((r_idx, p.pid, p.exitcode))
            if dead_unreported:
                abort_event.set()
                for r_idx, pid, ec in dead_unreported:
                    errors.append((
                        r_idx,
                        f"Worker rank {r_idx} (pid={pid}) died unexpectedly with exitcode={ec} "
                        "(SIGKILL/OOM or fatal crash); aborting sibling workers.",
                    ))
                break

    if errors:
        abort_event.set()
        for p in procs:
            if p.is_alive():
                p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=2.0)
    else:
        for r_idx, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                errors.append((r_idx, f"Worker rank {r_idx} (pid={p.pid}) exited with code {p.exitcode}"))

    return shard_reports, errors


def _selftest_oom_victim_worker(abort_event: Any, out_queue: Any, result_queue: Any) -> None:
    """Self-test helper simulating sudden SIGKILL/OOM worker death without queue notification."""
    os._exit(137)


def _selftest_waiting_sibling_worker(abort_event: Any, in_queue: Any, result_queue: Any) -> None:
    """Self-test helper mirroring downstream worker wavefront wait with timeout + abort_event."""
    while True:
        if abort_event.is_set():
            result_queue.put(("ERR", 1, "sibling_aborted_cleanly"))
            return
        try:
            in_queue.get(timeout=0.2)
            return
        except queue.Empty:
            continue


# =============================================================================
# 8. Unified Multi-GPU Coordinator & Atomic Checkpoint Merger
# =============================================================================

def run_multigpu_export(
    cfg: ModelArchConfig,
    model_source: str,
    out_dir: str,
    devices: List[str],
    target_layers: List[int],
    policy: Exl3BitPolicy,
    calib_mode: str,
    calib_ids: Optional[torch.Tensor],
    calib_tokens: int,
    ldlq_blk: int = 32,
    cpu_threads_per_worker: int = 2,
    calib_source_desc: str = "builtin_multi_domain_prose_code_math",
) -> Dict[str, Any]:
    """Orchestrate multi-GPU (or multi-CPU) layer-sharded export + atomic merge + CRC32/SHA-256 manifest."""
    t_all0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    staging_dir = os.path.join(out_dir, f".staging_{run_id}")
    os.makedirs(staging_dir, exist_ok=True)

    shards = partition_layers_evenly(target_layers, len(devices))
    world_size = len(shards)
    active_devices = devices[:world_size]

    print("===============================================================================", flush=True)
    print(f"[Wave 9-EXL3-52L-MultiGPU] Sharded E_8 / EXL3-H128 Exporter ({cfg.name})", flush=True)
    print(f"  Model Source : {model_source}", flush=True)
    print(f"  Output Dir   : {out_dir}", flush=True)
    print(f"  Workers ({world_size})  : " + ", ".join(
        f"R{r}={active_devices[r]}[L{s[0]:02d}..L{s[-1]:02d} ({len(s)}L)]"
        for r, s in enumerate(shards)
    ), flush=True)
    if policy.policy_name == "sensitivity-v2":
        print(f"  Policy       : sensitivity-v2 (target={fmt_bpw(policy.target_bits)} bpw, shells=19/22/25b) | "
              f"H_BLK={q.H_BLK} | LDLQ-Blk={ldlq_blk}", flush=True)
    else:
        print(f"  Policy       : legacy target={fmt_bpw(policy.target_bits)} bpw "
              f"(SWA={fmt_bpw(policy.swa_bpw)}, Sens-GU={fmt_bpw(policy.sensitive_gu_bpw)}, Sens-D={fmt_bpw(policy.sensitive_down_bpw)}) | "
              f"H_BLK={q.H_BLK} | LDLQ-Blk={ldlq_blk}", flush=True)
    print(f"  Calibration  : mode={calib_mode} | tokens={calib_tokens} | source={calib_source_desc}", flush=True)
    print("  Isolation    : tier=superluminal_only | lossless_kl0_eligible=false (:8086 ONLY)", flush=True)
    print("===============================================================================", flush=True)

    calib_ids_path: Optional[str] = None
    if calib_mode == "real":
        assert calib_ids is not None
        calib_ids_path = os.path.join(staging_dir, "calib_ids.pt")
        torch.save(calib_ids.cpu(), calib_ids_path)

    cfg_dict = dataclasses.asdict(cfg)
    policy_dict = dataclasses.asdict(policy)

    ctx = mp.get_context("spawn")
    boundary_queues = [ctx.Queue() for _ in range(max(0, world_size - 1))]
    result_queue = ctx.Queue()
    abort_event = ctx.Event()

    procs: List[Any] = []
    try:
        for r in range(world_size):
            in_q = boundary_queues[r - 1] if r > 0 else None
            out_q = boundary_queues[r] if r < (world_size - 1) else None
            next_first = shards[r + 1][0] if r < (world_size - 1) else None
            p = ctx.Process(
                target=_shard_worker_entry,
                args=(
                    r,
                    world_size,
                    active_devices[r],
                    shards[r],
                    next_first,
                    cfg_dict,
                    policy_dict,
                    model_source,
                    staging_dir,
                    calib_mode,
                    calib_ids_path,
                    calib_tokens,
                    ldlq_blk,
                    cpu_threads_per_worker,
                    in_q,
                    out_q,
                    result_queue,
                    abort_event,
                ),
            )
            p.start()
            procs.append(p)

        shard_reports, errors = _collect_worker_reports_or_abort(
            procs, result_queue, abort_event, poll_timeout_s=1.0
        )

        if errors:
            msg = "\n\n".join(f"--- Worker rank {rid} error ---\n{tb}" for rid, tb in errors)
            raise RuntimeError(f"Multi-GPU export failed in {len(errors)} worker(s):\n{msg}")

        # Unified Atomic Merge + Independent Re-Verification of every `.exl3` layer blob!
        t_merge0 = time.perf_counter()
        final_layers_dir = os.path.join(out_dir, "layers")
        os.makedirs(final_layers_dir, exist_ok=True)

        all_records: List[Dict[str, Any]] = []
        for r in range(world_size):
            all_records.extend(shard_reports[r]["records"])
        all_records.sort(key=lambda rec: rec["layer_idx"])

        expected_sorted = sorted(target_layers)
        got_sorted = [r["layer_idx"] for r in all_records]
        if got_sorted != expected_sorted:
            raise RuntimeError(f"Merged layer mismatch: got {got_sorted}, expected {expected_sorted}")

        merged_layers: List[Dict[str, Any]] = []
        for rec in all_records:
            l_idx = int(rec["layer_idx"])
            staged_path = rec["staged_path"]
            # Re-verify CRC32 + SHA-256 + binary tier firewall in one pass BEFORE atomic install!
            verified = read_and_verify_exl3_layer(staged_path, verify_crc=True, extract_payload=False)
            if verified["layer_idx"] != l_idx:
                raise RuntimeError(f"Layer index mismatch in {staged_path}: {verified['layer_idx']} != {l_idx}")
            f_crc_str = verified["file_crc32"]
            f_sha = verified["file_sha256"]
            f_sz = int(verified["total_file_bytes"])
            if f_crc_str != rec["file_crc32"] or f_sha != rec["file_sha256"] or f_sz != rec["file_bytes"]:
                raise RuntimeError(f"Staged file checksum drift on layer {l_idx}")

            rel_path = os.path.join("layers", f"layer_{l_idx:02d}.exl3")
            dst_path = os.path.join(out_dir, rel_path)
            atomic_install_file(staged_path, dst_path)

            clean_rec = dict(rec)
            clean_rec.pop("staged_path", None)
            clean_rec["path"] = rel_path
            clean_rec["file_bytes"] = f_sz
            clean_rec["file_crc32"] = f_crc_str
            clean_rec["file_sha256"] = f_sha
            merged_layers.append(clean_rec)

        merge_time_s = time.perf_counter() - t_merge0
        total_wall_s = time.perf_counter() - t_all0

        footprint = compute_footprint_summary(policy, cfg, merged_layers)
        agg = {
            "mean_sqnr_db_gate": round(float(np.mean([r["sqnr_db_gate"] for r in merged_layers])), 4),
            "mean_sqnr_db_up": round(float(np.mean([r["sqnr_db_up"] for r in merged_layers])), 4),
            "mean_sqnr_db_down": round(float(np.mean([r["sqnr_db_down"] for r in merged_layers])), 4),
            "min_sqnr_db_any": round(
                float(min(min(r["sqnr_db_gate"], r["sqnr_db_up"], r["sqnr_db_down"]) for r in merged_layers)), 4
            ),
            "mean_e8_gain_db": round(float(np.mean([r["e8_gain_db"] for r in merged_layers])), 4),
            "mean_act_cosine": round(float(np.mean([r["act_cosine"] for r in merged_layers])), 6),
            "mean_act_sqnr_db": round(float(np.mean([r["act_sqnr_db"] for r in merged_layers])), 4),
            "mean_act_mse": float(np.mean([r["act_mse"] for r in merged_layers])),
            "max_mma_fp16_rel_err": float(max(r["mma_fp16_rel_err"] for r in merged_layers)),
            "max_codec_rt_err": float(max(r["codec_rt_err"] for r in merged_layers)),
            "total_export_wall_s": round(total_wall_s, 4),
            "atomic_merge_s": round(merge_time_s, 4),
            "shard_timings": [
                {
                    "rank": r,
                    "device": shard_reports[r]["device"],
                    "num_layers": len(shard_reports[r]["layers"]),
                    "wavefront_wait_s": shard_reports[r]["wavefront_wait_s"],
                    "wavefront_fwd_s": shard_reports[r]["wavefront_fwd_s"],
                    "worker_wall_s": shard_reports[r]["worker_wall_s"],
                }
                for r in range(world_size)
            ],
        }

        manifest: Dict[str, Any] = {
            "schema_version": "glimmer_exl3_h128_v1",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "magic": EXL3_MAGIC.decode("ascii"),
            "format_version": EXL3_VERSION,
            "tier": "superluminal_only",
            "lossless_kl0_eligible": False,
            "allowed_ports": [8086],
            "forbidden_ports": [8085],
            "isolation_firewall": {
                "enforce_port_8085_reject": True,
                "tier_magic_hex": f"0x{EXL3_TIER_MAGIC_SUPERLUMINAL:08x}",
                "flags_hex": f"0x{EXL3_REQUIRED_FLAGS:08x}",
            },
            "model_source": model_source,
            "model_architecture": dataclasses.asdict(cfg),
            "quantization_policy": {
                "policy_name": policy.policy_name,
                "target_bits": policy.target_bits,
                "swa_bpw": policy.swa_bpw,
                "sensitive_gu_bpw": policy.sensitive_gu_bpw,
                "sensitive_down_bpw": policy.sensitive_down_bpw,
                "uniform": policy.uniform,
                "hadamard_blk": q.H_BLK,
                "hadamard_sign_prng": "splitmix64_v1",
                "ldlq_blk": ldlq_blk,
                "e8_codec": "conway_sloane_bijective_17_19_22_25b",
                "supported_code_bits_8d": [17, 19, 22, 25],
                "calib_mode": calib_mode,
                "calib_tokens": int(calib_tokens),
                "calib_source": calib_source_desc,
                "exported_layers": expected_sorted,
            },
            "footprint_and_speedup": footprint,
            "wave8_targets": {
                "max_d_kl": WAVE8_TARGET_MAX_DKL,
                "max_total_weight_gb": WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB,
                "min_projected_speedup": WAVE8_TARGET_MIN_PROJECTED_SPEEDUP,
                "weight_budget_pass": bool(footprint["total_weight_gb"] <= WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB),
                "speedup_budget_pass": bool(footprint["projected_speedup"] >= WAVE8_TARGET_MIN_PROJECTED_SPEEDUP),
            },
            "wave9_targets": {
                "max_d_kl": WAVE9_TARGET_MAX_DKL,
                "max_total_weight_gb": WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB,
                "min_projected_speedup": WAVE9_TARGET_MIN_PROJECTED_SPEEDUP,
                "weight_budget_pass": bool(footprint["total_weight_gb"] <= WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB),
                "speedup_budget_pass": bool(footprint["projected_speedup"] >= WAVE9_TARGET_MIN_PROJECTED_SPEEDUP),
            },
            "aggregate_metrics": agg,
            "layers": merged_layers,
            "eval_kl_summary": None,
        }
        assert_superluminal_only_firewall(manifest, target_port=8086)

        manifest_path = os.path.join(out_dir, "exl3_52l_manifest.json")
        atomic_write_json(manifest_path, manifest)

        fp_gb = footprint["total_weight_gb"]
        fp_str = f"{fp_gb:.2f} GB" if fp_gb >= 0.01 else f"{fp_gb * 1e3:.3f} MB ({fp_gb:.6f} GB)"
        print("-------------------------------------------------------------------------------", flush=True)
        print(f"[ATOMIC MERGE COMPLETE] Manifest: {manifest_path}", flush=True)
        print(f"  Exported Layers  : {len(merged_layers)} / {cfg.num_layers} | Wall={total_wall_s:.2f}s (Merge={merge_time_s:.2f}s)", flush=True)
        print(f"  Active Footprint : {fp_str} "
              f"(Attn={footprint['attn_nvfp4_gb']:.4f} + LM={footprint['lm_head_nvfp4_gb']:.4f} + "
              f"EXL3-MLP={footprint['policy_full_mlp_exl3_gb']:.4f} GB @ {footprint['avg_mlp_bpw']:.2f} bpw)", flush=True)
        print(f"  Compression      : {footprint['compression_ratio_vs_nvfp4_active']:.2f}x vs NVFP4 active "
              f"({footprint['total_nvfp4_active_gb']:.2f} GB) | "
              f"{footprint['compression_ratio_vs_nvfp4_15_6gb']:.2f}x vs {footprint['nvfp4_checkpoint_reference_gb']:.2f} GB ref", flush=True)
        print(f"  Mean W-SQNR (dB) : Gate={agg['mean_sqnr_db_gate']:.2f}, Up={agg['mean_sqnr_db_up']:.2f}, "
              f"Down={agg['mean_sqnr_db_down']:.2f} | Mean E8 Gain={agg['mean_e8_gain_db']:+.2f} dB", flush=True)
        print(f"  Checksums        : 100% CRC32 + SHA-256 verified | Max E8 RT Err={agg['max_codec_rt_err']:.1e}", flush=True)
        print("-------------------------------------------------------------------------------", flush=True)
        return manifest
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)


# =============================================================================
# 9. Checkpoint Verifier & Real 52-Layer End-to-End D_KL / Top-1 / Top-5 Harness
# =============================================================================

def verify_checkpoint_manifest(out_dir: str) -> Dict[str, Any]:
    """Load `exl3_52l_manifest.json`, enforce `:8085` isolation firewall, and verify every
    `.exl3` blob's CRC32, SHA-256, header CRC32, payload CRC32, and matrix CRC32s."""
    manifest_path = os.path.join(out_dir, "exl3_52l_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert_superluminal_only_firewall(manifest, target_port=8086)

    for rec in manifest["layers"]:
        fpath = os.path.join(out_dir, rec["path"])
        verified = read_and_verify_exl3_layer(fpath, verify_crc=True, extract_payload=False)
        if verified["layer_idx"] != rec["layer_idx"]:
            raise ValueError(f"Manifest layer mismatch in {fpath}")
        if verified["file_crc32"] != rec["file_crc32"]:
            raise ValueError(f"Manifest file CRC32 mismatch on L{rec['layer_idx']:02d}")
        if verified["file_sha256"] != rec["file_sha256"]:
            raise ValueError(f"Manifest file SHA-256 mismatch on L{rec['layer_idx']:02d}")
        if int(verified["total_file_bytes"]) != int(rec["file_bytes"]):
            raise ValueError(f"Manifest file size mismatch on L{rec['layer_idx']:02d}")
    return manifest


@torch.no_grad()
def run_eval_kl(
    cfg: ModelArchConfig,
    model_source: str,
    out_dir: str,
    eval_ids: torch.Tensor,
    device: torch.device,
    logit_chunk_tokens: int = 128,
) -> Dict[str, Any]:
    """Real end-to-end full-model 2-stream evaluation:
      - Stream 0: Base NVFP4 (or synthetic Mini-Glimmer) across all layers
      - Stream 1: Exact NVFP4 Attention + on-disk `.exl3`-decoded H_128-inverse MLPs
    Computes layer-by-layer SQNR/Cosine/MSE AND full-model LM-Head D_KL(P_base || P_exl3),
    Top-1 / Top-5 agreement, and Wave 8 gate verdicts.
    """
    t0 = time.perf_counter()
    manifest = verify_checkpoint_manifest(out_dir)
    exl3_layer_map: Dict[int, str] = {
        int(rec["layer_idx"]): os.path.join(out_dir, rec["path"]) for rec in manifest["layers"]
    }

    if cfg.is_real_glimmer:
        provider: Any = RealGlimmerProvider(model_source, device)
    else:
        provider = SyntheticMiniGlimmerProvider(model_source, cfg, device)

    H128 = q.build_hadamard_128(device)
    Be, S = eval_ids.shape
    total_eval_tokens = Be * S
    cos, sin = build_rope_cache_cfg(S, cfg, device)
    mask_local, mask_global = make_causal_masks_cfg(S, cfg, device)

    h0 = provider.embed_bf16(eval_ids.to(device))
    h_base = h0.clone()
    h_exl3 = h0.clone()
    del h0

    per_layer_eval: List[Dict[str, Any]] = []

    print("===============================================================================", flush=True)
    print(f"[Wave 8-EXL3-Eval] Real {cfg.num_layers}L End-to-End D_KL & Top-1/Top-5 Parity Harness", flush=True)
    print(f"  Checkpoint : {out_dir} ({len(exl3_layer_map)}/{cfg.num_layers} EXL3 layers verified)", flush=True)
    print(f"  Device     : {device} | Eval Tokens: {Be} x {S} = {total_eval_tokens}", flush=True)
    print("===============================================================================", flush=True)

    for l in range(cfg.num_layers):
        in_ln, post_attn_ln, wq, wk, wv, wg, wo = provider.get_attn_weights(l)
        h_cat = torch.cat([h_base, h_exl3], dim=0)  # [2*Be, S, H]
        h_norm = q.centered_rms_norm(h_cat, in_ln, cfg.rms_norm_eps)
        attn_out = run_attention_cfg(h_norm, wq, wk, wv, wg, wo, l, cos, sin, mask_local, mask_global, cfg)
        h_cat = h_cat + q.centered_rms_norm(attn_out, post_attn_ln, cfg.post_norm_eps)
        h_base, h_exl3 = h_cat[:Be], h_cat[Be:]
        del in_ln, post_attn_ln, wq, wk, wv, wg, wo, h_cat, h_norm, attn_out

        pre_ffn_ln, post_ffn_ln, w_gate, w_up, w_down = provider.get_mlp_weights(l)
        x_base = q.centered_rms_norm(h_base, pre_ffn_ln, cfg.rms_norm_eps)
        x_exl3 = q.centered_rms_norm(h_exl3, pre_ffn_ln, cfg.rms_norm_eps)

        mid_base = (F.silu(F.linear(x_base, w_gate).float()) * F.linear(x_base, w_up).float()).to(torch.bfloat16)
        y_base = F.linear(mid_base, w_down)

        if l in exl3_layer_map:
            wg_q, wu_q, wd_q, _ = dequantize_exl3_layer(exl3_layer_map[l], device, H128, verify_crc=True)

            # Weight SQNR vs base NVFP4 directly from dequantized on-disk `.exl3`!
            w_sqnr_g = 10.0 * math.log10(
                w_gate.float().pow(2).mean().item() / max((w_gate.float() - wg_q.float()).pow(2).mean().item(), 1e-18)
            )
            w_sqnr_u = 10.0 * math.log10(
                w_up.float().pow(2).mean().item() / max((w_up.float() - wu_q.float()).pow(2).mean().item(), 1e-18)
            )
            w_sqnr_d = 10.0 * math.log10(
                w_down.float().pow(2).mean().item() / max((w_down.float() - wd_q.float()).pow(2).mean().item(), 1e-18)
            )

            # Isolated layer proxy on identical base activations x_base
            mid_proxy = (F.silu(F.linear(x_base, wg_q).float()) * F.linear(x_base, wu_q).float()).to(torch.bfloat16)
            y_proxy = F.linear(mid_proxy, wd_q)
            yb_f = y_base.reshape(-1, cfg.hidden_size).float()
            yp_f = y_proxy.reshape(-1, cfg.hidden_size).float()
            proxy_cos = float(F.cosine_similarity(yb_f, yp_f, dim=-1).mean().item())
            proxy_mse = float((yb_f - yp_f).pow(2).mean().item())
            proxy_sig = float(yb_f.pow(2).mean().clamp_min(1e-12).item())
            proxy_sqnr = 10.0 * math.log10(proxy_sig / max(proxy_mse, 1e-18))

            # End-to-end stream 1 forward on accumulated EXL3 residual stream
            mid_exl3 = (F.silu(F.linear(x_exl3, wg_q).float()) * F.linear(x_exl3, wu_q).float()).to(torch.bfloat16)
            y_exl3 = F.linear(mid_exl3, wd_q)
            del wg_q, wu_q, wd_q, mid_proxy, y_proxy, yb_f, yp_f, mid_exl3

            per_layer_eval.append({
                "layer_idx": l,
                "tag": cfg.layer_tag(l),
                "w_sqnr_db_gate": round(w_sqnr_g, 4),
                "w_sqnr_db_up": round(w_sqnr_u, 4),
                "w_sqnr_db_down": round(w_sqnr_d, 4),
                "proxy_act_cosine": round(proxy_cos, 6),
                "proxy_act_sqnr_db": round(proxy_sqnr, 4),
                "proxy_act_mse": float(proxy_mse),
            })
        else:
            mid_exl3 = (F.silu(F.linear(x_exl3, w_gate).float()) * F.linear(x_exl3, w_up).float()).to(torch.bfloat16)
            y_exl3 = F.linear(mid_exl3, w_down)
            del mid_exl3

        h_base = h_base + q.centered_rms_norm(y_base, post_ffn_ln, cfg.post_norm_eps)
        h_exl3 = h_exl3 + q.centered_rms_norm(y_exl3, post_ffn_ln, cfg.post_norm_eps)
        del pre_ffn_ln, post_ffn_ln, w_gate, w_up, w_down, x_base, x_exl3, mid_base, y_base, y_exl3

    # Final norm + chunked FP32 LM-Head logits -> FP64-accumulated D_KL, Top-1, Top-5, PPL
    final_ln = provider.get_final_norm()
    h_base_flat = h_base.reshape(total_eval_tokens, cfg.hidden_size)
    h_exl3_flat = h_exl3.reshape(total_eval_tokens, cfg.hidden_size)
    # Next-token targets for PPL (positions 0..S-2 predicting 1..S-1)
    eval_ids_cpu = eval_ids.cpu()
    has_next_mask = torch.ones((Be, S), dtype=torch.bool)
    has_next_mask[:, -1] = False
    next_targets = torch.zeros((Be, S), dtype=torch.long)
    if S > 1:
        next_targets[:, :-1] = eval_ids_cpu[:, 1:]
    has_next_flat = has_next_mask.reshape(-1)
    next_targets_flat = next_targets.reshape(-1)

    kl_fwd_sum = 0.0
    kl_rev_sum = 0.0
    js_sum = 0.0
    top1_hits = 0
    top1_in_top5_hits = 0
    top5_overlap_sum = 0.0
    logit_cos_sum = 0.0
    logit_mae_sum = 0.0
    nll_base_sum = 0.0
    nll_exl3_sum = 0.0
    nll_count = 0

    for t_start in range(0, total_eval_tokens, logit_chunk_tokens):
        t_end = min(t_start + logit_chunk_tokens, total_eval_tokens)
        nt = t_end - t_start
        h_pair = torch.stack([h_base_flat[t_start:t_end], h_exl3_flat[t_start:t_end]], dim=0)  # [2, nt, H]
        logits = provider.compute_lm_logits_fp32(h_pair, final_ln)  # [2, nt, V] on CPU FP32
        lb = logits[0]
        lq = logits[1]

        if not (torch.isfinite(lb).all() and torch.isfinite(lq).all()):
            raise RuntimeError("Non-finite logits encountered during EXL3 evaluation")

        log_pb = F.log_softmax(lb, dim=-1)
        log_pq = F.log_softmax(lq, dim=-1)
        pb = log_pb.exp()
        pq = log_pq.exp()

        # Forward KL: D_KL(P_base || P_exl3) & Reverse KL: D_KL(P_exl3 || P_base)
        kl_fwd_tok = (pb * (log_pb - log_pq)).sum(dim=-1).to(torch.float64)
        kl_rev_tok = (pq * (log_pq - log_pb)).sum(dim=-1).to(torch.float64)
        pm = 0.5 * (pb + pq)
        log_pm = pm.clamp_min(1e-30).log()
        js_tok = (0.5 * (pb * (log_pb - log_pm)).sum(dim=-1) + 0.5 * (pq * (log_pq - log_pm)).sum(dim=-1)).to(torch.float64)

        kl_fwd_sum += float(kl_fwd_tok.sum().item())
        kl_rev_sum += float(kl_rev_tok.sum().item())
        js_sum += float(js_tok.sum().item())

        # Top-1 & Top-5 agreement
        k_top = min(5, cfg.vocab_size)
        top5_b = torch.topk(lb, k=k_top, dim=-1).indices  # [nt, 5]
        top5_q = torch.topk(lq, k=k_top, dim=-1).indices  # [nt, 5]
        top1_b = top5_b[:, 0]
        top1_q = top5_q[:, 0]
        top1_hits += int((top1_q == top1_b).sum().item())
        top1_in_top5_hits += int((top5_q == top1_b.unsqueeze(1)).any(dim=-1).sum().item())
        # Pairwise set overlap |top5_b intersect top5_q| / k_top
        overlap = (top5_b.unsqueeze(2) == top5_q.unsqueeze(1)).any(dim=2).float().sum(dim=1) / float(k_top)
        top5_overlap_sum += float(overlap.sum().item())

        logit_cos_sum += float(F.cosine_similarity(lb, lq, dim=-1).to(torch.float64).sum().item())
        logit_mae_sum += float((lb - lq).abs().mean(dim=-1).to(torch.float64).sum().item())

        # Next-token NLL / Perplexity
        valid = has_next_flat[t_start:t_end]
        if valid.any():
            tgt = next_targets_flat[t_start:t_end][valid]
            nll_base_sum += float((-log_pb[valid].gather(1, tgt.unsqueeze(1)).squeeze(1)).to(torch.float64).sum().item())
            nll_exl3_sum += float((-log_pq[valid].gather(1, tgt.unsqueeze(1)).squeeze(1)).to(torch.float64).sum().item())
            nll_count += int(valid.sum().item())

        del h_pair, logits, lb, lq, log_pb, log_pq, pb, pq, pm, log_pm

    d_kl = max(0.0, kl_fwd_sum / float(total_eval_tokens))
    d_kl_rev = max(0.0, kl_rev_sum / float(total_eval_tokens))
    js_div = max(0.0, js_sum / float(total_eval_tokens))
    top1_agree_pct = 100.0 * float(top1_hits) / float(total_eval_tokens)
    top5_hit_pct = 100.0 * float(top1_in_top5_hits) / float(total_eval_tokens)
    top5_overlap_pct = 100.0 * top5_overlap_sum / float(total_eval_tokens)
    logit_cos = logit_cos_sum / float(total_eval_tokens)
    logit_mae = logit_mae_sum / float(total_eval_tokens)

    ppl_base = math.exp(min(nll_base_sum / max(nll_count, 1), 80.0)) if nll_count > 0 else float("nan")
    ppl_exl3 = math.exp(min(nll_exl3_sum / max(nll_count, 1), 80.0)) if nll_count > 0 else float("nan")

    fp = manifest["footprint_and_speedup"]
    total_weight_gb = float(fp["total_weight_gb"])
    projected_speedup = float(fp["projected_speedup"])

    is_full_model_eval = bool(len(exl3_layer_map) == cfg.num_layers)
    gate_d_kl_pass = bool(d_kl <= WAVE8_TARGET_MAX_DKL)
    gate_weight_pass = bool(total_weight_gb <= WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB)
    gate_speedup_pass = bool(projected_speedup >= WAVE8_TARGET_MIN_PROJECTED_SPEEDUP)
    gate_firewall_pass = bool(
        manifest.get("tier") == "superluminal_only" and manifest.get("lossless_kl0_eligible") is False
    )
    all_gates_pass = (
        is_full_model_eval and gate_d_kl_pass and gate_weight_pass and gate_speedup_pass and gate_firewall_pass
    )

    w9_d_kl_pass = bool(d_kl <= WAVE9_TARGET_MAX_DKL)
    w9_weight_pass = bool(total_weight_gb <= WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB)
    w9_speedup_pass = bool(projected_speedup >= WAVE9_TARGET_MIN_PROJECTED_SPEEDUP)
    w9_all_pass = (
        is_full_model_eval and w9_d_kl_pass and w9_weight_pass and w9_speedup_pass and gate_firewall_pass
    )
    policy_name = str(manifest.get("quantization_policy", {}).get("policy_name", "legacy"))
    active_gate_pass = w9_all_pass if policy_name == "sensitivity-v2" else all_gates_pass

    eval_time_s = time.perf_counter() - t0
    report: Dict[str, Any] = {
        "schema_version": "glimmer_exl3_eval_kl_v1",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_name": cfg.name,
        "out_dir": out_dir,
        "policy_name": policy_name,
        "device": str(device),
        "is_full_model_eval": is_full_model_eval,
        "evaluated_exl3_layers_count": len(exl3_layer_map),
        "total_model_layers": cfg.num_layers,
        "eval_tokens": int(total_eval_tokens),
        "eval_time_s": round(eval_time_s, 4),
        "end_to_end_metrics": {
            "d_kl_base_to_exl3": round(d_kl, 8),
            "d_kl_exl3_to_base": round(d_kl_rev, 8),
            "js_divergence": round(js_div, 8),
            "top1_agreement_pct": round(top1_agree_pct, 4),
            "top1_in_top5_pct": round(top5_hit_pct, 4),
            "top5_overlap_pct": round(top5_overlap_pct, 4),
            "logit_cosine": round(logit_cos, 6),
            "logit_mae": round(logit_mae, 6),
            "ppl_base": round(ppl_base, 4),
            "ppl_exl3": round(ppl_exl3, 4),
            "delta_ppl": round(ppl_exl3 - ppl_base, 4),
        },
        "layer_proxy_summary": {
            "mean_w_sqnr_db_gate": round(float(np.mean([x["w_sqnr_db_gate"] for x in per_layer_eval])), 4),
            "mean_w_sqnr_db_up": round(float(np.mean([x["w_sqnr_db_up"] for x in per_layer_eval])), 4),
            "mean_w_sqnr_db_down": round(float(np.mean([x["w_sqnr_db_down"] for x in per_layer_eval])), 4),
            "mean_proxy_act_cosine": round(float(np.mean([x["proxy_act_cosine"] for x in per_layer_eval])), 6),
            "mean_proxy_act_sqnr_db": round(float(np.mean([x["proxy_act_sqnr_db"] for x in per_layer_eval])), 4),
            "mean_proxy_act_mse": float(np.mean([x["proxy_act_mse"] for x in per_layer_eval])),
        },
        "footprint_and_speedup": {
            "total_weight_gb": total_weight_gb,
            "projected_speedup": projected_speedup,
            "avg_mlp_bpw": fp["avg_mlp_bpw"],
        },
        "wave8_gates": {
            "full_model_coverage": {
                "evaluated_layers": len(exl3_layer_map),
                "total_layers": cfg.num_layers,
                "pass": is_full_model_eval,
            },
            "d_kl_le_0_04": {"value": round(d_kl, 6), "threshold": WAVE8_TARGET_MAX_DKL, "pass": gate_d_kl_pass},
            "total_weight_gb_le_10_2": {
                "value": round(total_weight_gb, 4),
                "threshold": WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB,
                "pass": gate_weight_pass,
            },
            "projected_speedup_ge_1_45": {
                "value": round(projected_speedup, 4),
                "threshold": WAVE8_TARGET_MIN_PROJECTED_SPEEDUP,
                "pass": gate_speedup_pass,
            },
            "superluminal_only_firewall": {"pass": gate_firewall_pass},
            "all_crc32_sha256_verified": {"pass": True},
            "overall_pass": all_gates_pass,
        },
        "wave9_gates": {
            "full_model_coverage": {
                "evaluated_layers": len(exl3_layer_map),
                "total_layers": cfg.num_layers,
                "pass": is_full_model_eval,
            },
            "d_kl_le_0_04": {"value": round(d_kl, 6), "threshold": WAVE9_TARGET_MAX_DKL, "pass": w9_d_kl_pass},
            "total_weight_gb_le_10_8": {
                "value": round(total_weight_gb, 4),
                "threshold": WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB,
                "pass": w9_weight_pass,
            },
            "projected_speedup_ge_1_38": {
                "value": round(projected_speedup, 4),
                "threshold": WAVE9_TARGET_MIN_PROJECTED_SPEEDUP,
                "pass": w9_speedup_pass,
            },
            "superluminal_only_firewall": {"pass": gate_firewall_pass},
            "all_crc32_sha256_verified": {"pass": True},
            "overall_pass": w9_all_pass,
        },
        "active_gate_pass": active_gate_pass,
        "per_layer_eval": per_layer_eval,
    }

    report_path = os.path.join(out_dir, "eval_kl_report.json")
    atomic_write_json(report_path, report)

    # Atomically update manifest with eval_kl_summary
    manifest["eval_kl_summary"] = {
        "evaluated_utc": report["evaluated_utc"],
        "eval_tokens": report["eval_tokens"],
        "d_kl_base_to_exl3": report["end_to_end_metrics"]["d_kl_base_to_exl3"],
        "top1_agreement_pct": report["end_to_end_metrics"]["top1_agreement_pct"],
        "top1_in_top5_pct": report["end_to_end_metrics"]["top1_in_top5_pct"],
        "top5_overlap_pct": report["end_to_end_metrics"]["top5_overlap_pct"],
        "overall_wave8_gate_pass": all_gates_pass,
        "overall_wave9_gate_pass": w9_all_pass,
        "active_gate_pass": active_gate_pass,
        "report_path": "eval_kl_report.json",
    }
    atomic_write_json(os.path.join(out_dir, "exl3_52l_manifest.json"), manifest)

    print("-------------------------------------------------------------------------------", flush=True)
    print(f"[EVAL-KL SUMMARY] Report: {report_path} ({eval_time_s:.2f}s)", flush=True)
    print(f"  End-to-End D_KL(Base || EXL3) : {d_kl:.6f}  (target <= {WAVE9_TARGET_MAX_DKL:.2f}: {'PASS' if w9_d_kl_pass else 'FAIL'})", flush=True)
    print(f"  Top-1 Agreement               : {top1_agree_pct:.2f}%", flush=True)
    print(f"  Top-1 in Top-5 / Top-5 Overlap: {top5_hit_pct:.2f}% / {top5_overlap_pct:.2f}%", flush=True)
    print(f"  Logit Cosine / MAE            : {logit_cos:.6f} / {logit_mae:.5f}", flush=True)
    print(f"  Layer Proxy Cos / SQNR / MSE  : {report['layer_proxy_summary']['mean_proxy_act_cosine']:.6f} / "
          f"{report['layer_proxy_summary']['mean_proxy_act_sqnr_db']:.2f} dB / "
          f"{report['layer_proxy_summary']['mean_proxy_act_mse']:.3e}", flush=True)
    wt_str = f"{total_weight_gb:.2f} GB" if total_weight_gb >= 0.01 else f"{total_weight_gb * 1e3:.3f} MB"
    if policy_name == "sensitivity-v2":
        print(f"  Total Weight / Speedup        : {wt_str} (<= {WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB:.1f} GB: "
              f"{'PASS' if w9_weight_pass else 'FAIL'}) | {projected_speedup:.2f}x (>= {WAVE9_TARGET_MIN_PROJECTED_SPEEDUP:.2f}x: "
              f"{'PASS' if w9_speedup_pass else 'FAIL'})", flush=True)
        print(f"  Wave 9 Overall Gate           : {'PASS' if w9_all_pass else 'FAIL'}", flush=True)
    else:
        print(f"  Total Weight / Speedup        : {wt_str} (<= {WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB:.1f} GB: "
              f"{'PASS' if gate_weight_pass else 'FAIL'}) | {projected_speedup:.2f}x (>= {WAVE8_TARGET_MIN_PROJECTED_SPEEDUP:.2f}x: "
              f"{'PASS' if gate_speedup_pass else 'FAIL'})", flush=True)
        print(f"  Wave 8 Overall Gate           : {'PASS' if all_gates_pass else 'FAIL'}", flush=True)
    print("-------------------------------------------------------------------------------", flush=True)
    return report


# =============================================================================
# 10. CPU-Only Self-Test Gate (`--self-test`, ZERO GPU Allocation!)
# =============================================================================

def run_self_test() -> int:
    """Comprehensive CPU-only self-test gate (ZERO CUDA calls, ZERO GPU allocation!)."""
    t0 = time.perf_counter()
    print("===============================================================================", flush=True)
    print("[Wave 9-EXL3-52L-MultiGPU] CPU-ONLY SELF-TEST GATE (ZERO GPU TOUCH)", flush=True)
    print("===============================================================================", flush=True)

    results: Dict[str, Any] = {}
    cpu_dev = torch.device("cpu")
    assert not torch.cuda.is_initialized(), "Self-test must start with zero CUDA initialization!"

    # -------------------------------------------------------------------------
    # Test 1: IEEE 802.3 CRC-32 test vector + H_128 exact orthogonality
    # -------------------------------------------------------------------------
    got_tv = crc32_u32(b"123456789")
    assert got_tv == CRC32_IEEE_TEST_VECTOR_EXPECTED, f"CRC32 TV failed: 0x{got_tv:08x}"
    H128 = q.build_hadamard_128(cpu_dev)
    d_out = q.make_rademacher_signs(256, 11, cpu_dev)
    d_in = q.make_rademacher_signs(256, 22, cpu_dev)
    W_test = torch.randn(256, 256)
    h128_err = float(
        (q.two_sided_h128_inverse(q.two_sided_h128_forward(W_test, d_out, d_in, H128), d_out, d_in, H128) - W_test)
        .abs()
        .max()
        .item()
    )
    assert h128_err < 1e-5, f"H_128 roundtrip error too high: {h128_err}"
    results["test1_crc32_and_h128"] = {"pass": True, "crc32_tv": f"0x{got_tv:08x}", "h128_rt_err": h128_err}
    print(f"[PASS 1/9] IEEE CRC32 (0x{got_tv:08x}) & Two-Sided H_128 Orthogonality (err={h128_err:.2e})", flush=True)

    # -------------------------------------------------------------------------
    # Test 2: Bijective E8SphericalCodec roundtrip across 17/19/22/25-bit shells
    #         (imported from `quantize_glimmer_exl3_h128.py` + FastE8Codec parity)
    # -------------------------------------------------------------------------
    codec_summary: Dict[str, Any] = {}
    gen = torch.Generator(device="cpu").manual_seed(424242)
    for bpw in (2.25, 2.50, 2.875, 3.25):
        spec = q.E8_RATE_SPECS[bpw]
        ref_codec = q.get_e8_codec(bpw)
        fast_codec = get_fast_e8_codec(bpw, cpu_dev)
        n_vec = 4096 if bpw == 2.875 else 2048
        x = torch.randn((n_vec, 8), generator=gen)
        sc = torch.full((n_vec, 1), spec.step_s)
        y = q.quantize_e8_spherical_codes(x, sc, spec).to(torch.float16)

        idx_ref = ref_codec.encode_indices(y)
        idx_fast = fast_codec.encode_indices(y).numpy()
        assert np.array_equal(idx_ref, idx_fast), f"Index mismatch for {bpw} bpw"

        packed = ref_codec.pack_bitstream(idx_ref)
        expected_bytes = (n_vec * spec.code_bits_8d + 7) // 8
        assert packed.size == expected_bytes, f"Packed length mismatch for {bpw} bpw"
        idx_unpacked = ref_codec.unpack_bitstream(packed, n_vec)
        assert np.array_equal(idx_ref, idx_unpacked), f"Bit-pack roundtrip mismatch for {bpw} bpw"

        y_dec_ref = ref_codec.decode_indices(idx_unpacked)
        y_dec_fast = fast_codec.decode_indices(torch.from_numpy(idx_unpacked))
        assert torch.equal(y_dec_ref, y), f"Reference decode mismatch for {bpw} bpw"
        assert torch.equal(y_dec_fast, y), f"Fast decode mismatch for {bpw} bpw"

        # Exhaustive boundary + strided full-index-space bijection check (16,384 pts on 22b!)
        edge = np.array(
            [0, 1, 2, ref_codec.n_coset0 - 2, ref_codec.n_coset0 - 1, ref_codec.n_coset0,
             ref_codec.n_coset0 + 1, ref_codec.total_points - 2, ref_codec.total_points - 1],
            dtype=np.int32,
        )
        n_sweep = 16384 if bpw == 2.875 else 1024
        sweep = np.linspace(0, ref_codec.total_points - 1, num=n_sweep, dtype=np.int32)
        probe = np.unique(np.concatenate([edge, sweep]))
        ye_ref = ref_codec.decode_indices(probe)
        ye_fast = fast_codec.decode_indices(torch.from_numpy(probe))
        assert torch.equal(ye_ref, ye_fast), f"Probe decode divergence for {bpw} bpw"
        assert np.array_equal(fast_codec.encode_indices(ye_fast).numpy(), probe), f"Probe re-encode mismatch for {bpw} bpw"
        assert np.array_equal(ref_codec.encode_indices(ye_ref), probe), f"Ref probe re-encode mismatch for {bpw} bpw"

        codec_summary[f"{bpw:.3f}_bpw_{spec.code_bits_8d}b"] = {
            "max_norm_sq": spec.max_norm_sq,
            "shell_points": spec.shell_points,
            "fill_pct": round(100.0 * spec.shell_points / (1 << spec.code_bits_8d), 2),
            "packed_bytes": int(packed.size),
            "probe_indices": int(probe.size),
            "fast_vs_ref_divergence": 0.0,
            "max_abs_err": 0.0,
        }
    results["test2_e8_bijective_codec"] = {"pass": True, "rates": codec_summary}
    print(
        "[PASS 2/9] Bijective E8SphericalCodec 17/19/22/25-bit Roundtrip & FastE8Codec Bit-Exact Parity "
        f"(22b: {codec_summary['2.875_bpw_22b']['shell_points']:,} pts, {codec_summary['2.875_bpw_22b']['probe_indices']} probe indices, div=0.0)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Test 3: Real 52-Layer Memory Budget & Speedup Math (Wave 8 + Wave 9 v2)
    # -------------------------------------------------------------------------
    policy_258 = resolve_bit_policy(2.58, policy_name="legacy")
    fp_52l = compute_footprint_summary(policy_258, REAL_GLIMMER_CFG, [])
    assert abs(fp_52l["avg_mlp_bpw"] - 2.5817) < 0.001, f"Unexpected 52L bpw: {fp_52l['avg_mlp_bpw']}"
    assert abs(fp_52l["total_weight_gb"] - 9.9395) < 0.01, f"Unexpected 52L GB: {fp_52l['total_weight_gb']}"
    assert fp_52l["total_weight_gb"] <= WAVE8_TARGET_MAX_TOTAL_WEIGHT_GB
    assert fp_52l["projected_speedup"] >= WAVE8_TARGET_MIN_PROJECTED_SPEEDUP

    policy_290 = resolve_bit_policy(2.90, policy_name="sensitivity-v2")
    policy_286 = resolve_bit_policy(2.86, policy_name="sensitivity-v2")
    fp_290 = compute_footprint_summary(policy_290, REAL_GLIMMER_CFG, [])
    fp_286 = compute_footprint_summary(policy_286, REAL_GLIMMER_CFG, [])
    assert fp_286["total_weight_gb"] <= 10.70 and fp_286["projected_speedup"] >= 1.40
    assert fp_290["total_weight_gb"] <= WAVE9_TARGET_MAX_TOTAL_WEIGHT_GB
    assert fp_290["projected_speedup"] >= WAVE9_TARGET_MIN_PROJECTED_SPEEDUP
    assert fp_290["stage6b_d_kl_projection"]["projected_d_kl_compounding"] <= 0.035

    results["test3_52l_footprint_budget"] = {
        "pass": True,
        "legacy_258": {
            "avg_mlp_bpw": fp_52l["avg_mlp_bpw"],
            "total_weight_gb": fp_52l["total_weight_gb"],
            "projected_speedup": fp_52l["projected_speedup"],
        },
        "sensitivity_v2_286": {
            "avg_mlp_bpw": fp_286["avg_mlp_bpw"],
            "total_weight_gb": fp_286["total_weight_gb"],
            "projected_speedup": fp_286["projected_speedup"],
            "shell_counts_156": fp_286["shell_counts_156"],
            "projected_d_kl_compounding": fp_286["stage6b_d_kl_projection"]["projected_d_kl_compounding"],
        },
        "sensitivity_v2_290": {
            "avg_mlp_bpw": fp_290["avg_mlp_bpw"],
            "total_weight_gb": fp_290["total_weight_gb"],
            "projected_speedup": fp_290["projected_speedup"],
            "compression_vs_15_6gb": fp_290["compression_ratio_vs_nvfp4_15_6gb"],
            "shell_counts_156": fp_290["shell_counts_156"],
            "projected_d_kl_compounding": fp_290["stage6b_d_kl_projection"]["projected_d_kl_compounding"],
        },
    }
    print(
        f"[PASS 3/9] 52L Footprint Math: legacy 2.58={fp_52l['total_weight_gb']:.2f} GB ({fp_52l['projected_speedup']:.2f}x) | "
        f"v2-2.86={fp_286['total_weight_gb']:.2f} GB ({fp_286['projected_speedup']:.3f}x) | "
        f"v2-2.90={fp_290['total_weight_gb']:.2f} GB ({fp_290['projected_speedup']:.3f}x, "
        f"proj D_KL={fp_290['stage6b_d_kl_projection']['projected_d_kl_compounding']:.4f})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Test 4..7: Synthetic 4-Layer Mini-Glimmer Multi-Process CPU Export,
    #            1-Worker vs 2-Worker Bit-Exact Determinism, Atomic Merge,
    #            CRC32/SHA-256 Tamper Rejection, Firewall & End-to-End D_KL/SQNR!
    # -------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="exl3_selftest_") as tmpdir:
        mini_cfg = make_mini_glimmer_cfg(num_layers=4)
        ckpt_path = os.path.join(tmpdir, "mini_glimmer_4l.pt")
        SyntheticMiniGlimmerProvider.create_deterministic_checkpoint(ckpt_path, mini_cfg, seed=202608)

        tok_gen = torch.Generator(device="cpu").manual_seed(999111)
        calib_ids = torch.randint(0, mini_cfg.vocab_size, (4, 32), generator=tok_gen, dtype=torch.long)  # 128 calib tok
        eval_ids = torch.randint(0, mini_cfg.vocab_size, (4, 32), generator=tok_gen, dtype=torch.long)   # 128 eval tok

        out_2w = os.path.join(tmpdir, "export_2workers")
        out_1w = os.path.join(tmpdir, "export_1worker")

        # 2-process CPU sharded export (Worker 0: L0..L1, Worker 1: L2..L3)
        manifest_2w = run_multigpu_export(
            cfg=mini_cfg,
            model_source=ckpt_path,
            out_dir=out_2w,
            devices=["cpu:0", "cpu:1"],
            target_layers=[0, 1, 2, 3],
            policy=policy_258,
            calib_mode="real",
            calib_ids=calib_ids,
            calib_tokens=int(calib_ids.numel()),
            ldlq_blk=32,
            cpu_threads_per_worker=1,
            calib_source_desc="synthetic_mini_glimmer_selftest",
        )

        # Verify staging dir cleaned up
        leftover_staging = [x for x in os.listdir(out_2w) if x.startswith(".staging_")]
        assert not leftover_staging, f"Leftover staging dirs not cleaned up: {leftover_staging}"

        # 1-process CPU reference export -> verify shard-count bit-exact SHA-256 invariance!
        manifest_1w = run_multigpu_export(
            cfg=mini_cfg,
            model_source=ckpt_path,
            out_dir=out_1w,
            devices=["cpu:0"],
            target_layers=[0, 1, 2, 3],
            policy=policy_258,
            calib_mode="real",
            calib_ids=calib_ids,
            calib_tokens=int(calib_ids.numel()),
            ldlq_blk=32,
            cpu_threads_per_worker=1,
            calib_source_desc="synthetic_mini_glimmer_selftest",
        )
        shas_2w = [r["file_sha256"] for r in manifest_2w["layers"]]
        shas_1w = [r["file_sha256"] for r in manifest_1w["layers"]]
        assert shas_2w == shas_1w, f"Shard-count determinism failed: 2w={shas_2w} vs 1w={shas_1w}"

        # Verify manifest integrity & all 4 `.exl3` blobs
        verify_checkpoint_manifest(out_2w)
        results["test4_multiprocess_sharding_and_determinism"] = {
            "pass": True,
            "workers": 2,
            "layers": 4,
            "bit_exact_1w_vs_2w_sha256": True,
            "layer0_sha256": shas_2w[0],
        }
        print(
            f"[PASS 4/9] 2-Worker Spawn Sharding + Atomic Merge + 1w==2w Bit-Exact SHA-256 "
            f"(L0={shas_2w[0][:16]}...)",
            flush=True,
        )

        # Test 5: Isolation Firewall (`tier == superluminal_only`, `lossless_kl0_eligible == false`, :8085 reject!)
        assert manifest_2w["tier"] == "superluminal_only"
        assert manifest_2w["lossless_kl0_eligible"] is False
        assert_superluminal_only_firewall(manifest_2w, target_port=8086)
        rejected_8085 = False
        try:
            assert_superluminal_only_firewall(manifest_2w, target_port=8085)
        except PermissionError:
            rejected_8085 = True
        assert rejected_8085, "Firewall failed to reject port :8085!"

        # Test 6: Fail-Closed Binary Tamper / Corruption Rejection (Magic, Tier, Header CRC, Payload CRC)
        l0_path = os.path.join(out_2w, "layers", "layer_00.exl3")
        with open(l0_path, "rb") as f:
            good_blob = bytearray(f.read())

        tamper_cases = []
        # Case A: Bad magic
        bad_magic = bytearray(good_blob)
        bad_magic[7] ^= 0x01
        try:
            verify_exl3_buffer(bad_magic, verify_crc=True)
            raise AssertionError("Bad magic was not rejected!")
        except ValueError:
            tamper_cases.append("bad_magic_rejected")

        # Case B: Illegitimate lossless_kl0_eligible flag bit set
        bad_flag = bytearray(good_blob)
        old_flags = struct.unpack_from("<I", bad_flag, 28)[0]
        struct.pack_into("<I", bad_flag, 28, old_flags | EXL3_FLAG_LOSSLESS_KL0_ELIGIBLE)
        try:
            verify_exl3_buffer(bad_flag, verify_crc=True)
            raise AssertionError("Illegitimate lossless-tier flag bit was not rejected!")
        except PermissionError:
            tamper_cases.append("kl0_flag_rejected")

        # Case C: Single bit flip in header reserved byte -> Header CRC32 fail
        bad_hdr = bytearray(good_blob)
        bad_hdr[80] ^= 0x01
        try:
            verify_exl3_buffer(bad_hdr, verify_crc=True)
            raise AssertionError("Header bit flip was not rejected!")
        except ValueError:
            tamper_cases.append("header_crc32_rejected")

        # Case D: Single bit flip in payload -> Payload CRC32 fail
        bad_pay = bytearray(good_blob)
        bad_pay[600] ^= 0x01
        try:
            verify_exl3_buffer(bad_pay, verify_crc=True)
            raise AssertionError("Payload bit flip was not rejected!")
        except ValueError:
            tamper_cases.append("payload_crc32_rejected")

        # Case E (A2B-10): Unknown extra flag bit set -> (flags & ~EXL3_REQUIRED_FLAGS) != 0
        bad_unk_flag = bytearray(good_blob)
        struct.pack_into("<I", bad_unk_flag, 28, EXL3_REQUIRED_FLAGS | (1 << 15))
        try:
            verify_exl3_buffer(bad_unk_flag, verify_crc=False)
            raise AssertionError("Unknown extra flag bit was not rejected!")
        except ValueError:
            tamper_cases.append("unknown_flag_bit_rejected")

        # Case F (A2B-10): Duplicate proj_kind (set entry 1 proj_kind = 0 matching entry 0)
        bad_dup_kind = bytearray(good_blob)
        struct.pack_into("<I", bad_dup_kind, EXL3_HEADER_BYTES + EXL3_ENTRY_BYTES, PROJ_KIND_GATE)
        try:
            verify_exl3_buffer(bad_dup_kind, verify_crc=False)
            raise AssertionError("Duplicate proj_kind was not rejected!")
        except ValueError:
            tamper_cases.append("duplicate_proj_kind_rejected")

        # Case G (A2B-10): Invalid rows/padded_rows bound (rows=1 while padded_rows>=128)
        bad_rows = bytearray(good_blob)
        struct.pack_into("<I", bad_rows, EXL3_HEADER_BYTES + 4, 1)
        try:
            verify_exl3_buffer(bad_rows, verify_crc=False)
            raise AssertionError("Excessive row padding was not rejected!")
        except ValueError:
            tamper_cases.append("bad_rows_pad_bounds_rejected")

        # Case H (A2B-10): Out-of-bounds d_out_total_len > 65536 (offset 128 + 8*4 + 2*4 + 2*8 = 184)
        bad_dout = bytearray(good_blob)
        struct.pack_into("<I", bad_dout, EXL3_HEADER_BYTES + 56, EXL3_MAX_DOUT_TOTAL_LEN + 128)
        try:
            verify_exl3_buffer(bad_dout, verify_crc=False)
            raise AssertionError("Unbounded d_out_total_len was not rejected!")
        except ValueError:
            tamper_cases.append("bad_dout_bounds_rejected")

        # Case I (A2B-10): Overlapping payload slices (point entry 1 codes_off = entry 0 codes_off)
        bad_overlap = bytearray(good_blob)
        e0_codes_off = struct.unpack_from("<Q", bad_overlap, EXL3_HEADER_BYTES + 72)[0]
        struct.pack_into("<Q", bad_overlap, EXL3_HEADER_BYTES + EXL3_ENTRY_BYTES + 72, e0_codes_off)
        try:
            verify_exl3_buffer(bad_overlap, verify_crc=False)
            raise AssertionError("Overlapping payload slice was not rejected!")
        except ValueError:
            tamper_cases.append("overlapping_payload_slices_rejected")

        # Case J (A2B-9): Forged SplitMix64 sign_crc32 in header reserved[4..8) (byte offset 76)
        bad_sign_crc = bytearray(good_blob)
        old_scrc = struct.unpack_from("<I", bad_sign_crc, 76)[0]
        struct.pack_into("<I", bad_sign_crc, 76, old_scrc ^ 0xDEADBEEF)
        try:
            verify_exl3_buffer(bad_sign_crc, verify_crc=False)
            raise AssertionError("Forged SplitMix64 sign_crc32 was not rejected!")
        except ValueError:
            tamper_cases.append("forged_sign_crc32_rejected")

        results["test5_isolation_firewall"] = {
            "pass": True,
            "tier": manifest_2w["tier"],
            "lossless_kl0_eligible": manifest_2w["lossless_kl0_eligible"],
            "port_8085_rejected": rejected_8085,
            "port_8086_allowed": True,
        }
        results["test6_tamper_rejection"] = {"pass": True, "cases": tamper_cases}
        print("[PASS 5/9] Isolation Firewall (tier=superluminal_only, lossless_kl0_eligible=false, :8085 REJECTED)", flush=True)
        print(f"[PASS 6/9] Fail-Closed Binary Tamper & A2B-9/A2B-10 Invariant Rejection ({len(tamper_cases)}/10 negative cases rejected)", flush=True)

        # Verify --calib-jsonl loader across text/prompt/messages/string schemas
        jsonl_path = os.path.join(tmpdir, "calib_test.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as jf:
            jf.write(json.dumps({"text": "Sample physics prompt."}) + "\n")
            jf.write(json.dumps({"prompt": "Sample math prompt."}) + "\n")
            jf.write(json.dumps({"messages": [{"role": "user", "content": "Sample code prompt."}]}) + "\n")
            jf.write(json.dumps("Sample raw string prompt.") + "\n")
        loaded_prompts = load_prompts_from_jsonl(jsonl_path)
        assert len(loaded_prompts) == 4, f"Expected 4 JSONL prompts, got {len(loaded_prompts)}"

        # Test 7: Exact End-to-End 4-Layer Mini-Glimmer D_KL, Top-1/Top-5 & Layer SQNR/Cosine/MSE Evaluation
        eval_report = run_eval_kl(
            cfg=mini_cfg,
            model_source=ckpt_path,
            out_dir=out_2w,
            eval_ids=eval_ids,
            device=cpu_dev,
            logit_chunk_tokens=64,
        )
        m = eval_report["end_to_end_metrics"]
        lp = eval_report["layer_proxy_summary"]
        assert math.isfinite(m["d_kl_base_to_exl3"]) and m["d_kl_base_to_exl3"] >= 0.0
        assert m["d_kl_base_to_exl3"] <= WAVE8_TARGET_MAX_DKL, f"Mini-Glimmer D_KL too high: {m['d_kl_base_to_exl3']}"
        assert lp["mean_w_sqnr_db_gate"] > 10.0 and lp["mean_w_sqnr_db_down"] > 10.0
        assert manifest_2w["aggregate_metrics"]["mean_act_cosine"] > 0.95
        assert lp["mean_proxy_act_cosine"] > 0.90
        assert eval_report["wave8_gates"]["overall_pass"] is True

        # Verify bit-exact on-disk `.exl3` dequantization W-SQNR parity vs in-memory export across all 12 matrices
        max_sqnr_drift = 0.0
        for lrec, erec in zip(manifest_2w["layers"], eval_report["per_layer_eval"]):
            max_sqnr_drift = max(
                max_sqnr_drift,
                abs(lrec["sqnr_db_gate"] - erec["w_sqnr_db_gate"]),
                abs(lrec["sqnr_db_up"] - erec["w_sqnr_db_up"]),
                abs(lrec["sqnr_db_down"] - erec["w_sqnr_db_down"]),
            )
        assert max_sqnr_drift < 1e-3, f"On-disk EXL3 decode drifted from in-memory quantization: {max_sqnr_drift}"

        results["test7_end_to_end_eval_kl"] = {
            "pass": True,
            "d_kl_base_to_exl3": m["d_kl_base_to_exl3"],
            "top1_agreement_pct": m["top1_agreement_pct"],
            "top1_in_top5_pct": m["top1_in_top5_pct"],
            "top5_overlap_pct": m["top5_overlap_pct"],
            "mean_w_sqnr_db_gate": lp["mean_w_sqnr_db_gate"],
            "mean_w_sqnr_db_up": lp["mean_w_sqnr_db_up"],
            "mean_w_sqnr_db_down": lp["mean_w_sqnr_db_down"],
            "max_disk_decode_sqnr_drift_db": max_sqnr_drift,
            "mean_calib_act_cosine": manifest_2w["aggregate_metrics"]["mean_act_cosine"],
            "mean_eval_proxy_act_cosine": lp["mean_proxy_act_cosine"],
            "mean_eval_proxy_act_sqnr_db": lp["mean_proxy_act_sqnr_db"],
            "calib_jsonl_schemas_verified": len(loaded_prompts),
            "overall_wave8_gate_pass": eval_report["wave8_gates"]["overall_pass"],
        }
        print(
            f"[PASS 7/9] End-to-End 4L Mini-Glimmer Eval (legacy 2.58): D_KL={m['d_kl_base_to_exl3']:.6f}, "
            f"Top-1={m['top1_agreement_pct']:.2f}%, Top-5-Hit={m['top1_in_top5_pct']:.2f}%, "
            f"Calib/Eval-Cos={manifest_2w['aggregate_metrics']['mean_act_cosine']:.5f}/{lp['mean_proxy_act_cosine']:.5f}, "
            f"W-SQNR=(G:{lp['mean_w_sqnr_db_gate']:.2f}, D:{lp['mean_w_sqnr_db_down']:.2f}) dB, "
            f"Disk-RT-Drift={max_sqnr_drift:.1e} dB",
            flush=True,
        )

        # Test 8: Wave 9 `sensitivity-v2` (19/22/25-bit mixed GLMREXL3 on 6L Mini-Glimmer
        #         matching real 52L's 33% sensitive ratio): 2w==1w SHA-256, CRC32/SHA-256,
        #         forged max_norm_sq & payload tamper rejection, :8085 firewall, and Wave 9 gate!
        mini_cfg_6l = make_mini_glimmer_cfg(num_layers=6)
        ckpt_6l_path = os.path.join(tmpdir, "mini_glimmer_6l.pt")
        SyntheticMiniGlimmerProvider.create_deterministic_checkpoint(ckpt_6l_path, mini_cfg_6l, seed=202609)

        out_v2_2w = os.path.join(tmpdir, "export_v2_6l_2workers")
        out_v2_1w = os.path.join(tmpdir, "export_v2_6l_1worker")
        manifest_v2_2w = run_multigpu_export(
            cfg=mini_cfg_6l,
            model_source=ckpt_6l_path,
            out_dir=out_v2_2w,
            devices=["cpu:0", "cpu:1"],
            target_layers=[0, 1, 2, 3, 4, 5],
            policy=policy_290,
            calib_mode="real",
            calib_ids=calib_ids,
            calib_tokens=int(calib_ids.numel()),
            ldlq_blk=32,
            cpu_threads_per_worker=1,
            calib_source_desc="synthetic_mini_glimmer_6l_selftest_v2",
        )
        manifest_v2_1w = run_multigpu_export(
            cfg=mini_cfg_6l,
            model_source=ckpt_6l_path,
            out_dir=out_v2_1w,
            devices=["cpu:0"],
            target_layers=[0, 1, 2, 3, 4, 5],
            policy=policy_290,
            calib_mode="real",
            calib_ids=calib_ids,
            calib_tokens=int(calib_ids.numel()),
            ldlq_blk=32,
            cpu_threads_per_worker=1,
            calib_source_desc="synthetic_mini_glimmer_6l_selftest_v2",
        )
        assert [r["file_sha256"] for r in manifest_v2_2w["layers"]] == [r["file_sha256"] for r in manifest_v2_1w["layers"]]
        verify_checkpoint_manifest(out_v2_2w)

        # Verify GLMREXL3 v1 backward-compatible 19b/22b/25b headers across tiers!
        l1_v2 = read_and_verify_exl3_layer(os.path.join(out_v2_2w, "layers", "layer_01.exl3"), verify_crc=True)
        l2_v2 = read_and_verify_exl3_layer(os.path.join(out_v2_2w, "layers", "layer_02.exl3"), verify_crc=True)
        l4_v2 = read_and_verify_exl3_layer(os.path.join(out_v2_2w, "layers", "layer_04.exl3"), verify_crc=True)
        l5_v2 = read_and_verify_exl3_layer(os.path.join(out_v2_2w, "layers", "layer_05.exl3"), verify_crc=True)
        assert [e["code_bits_8d"] for e in l1_v2["entries"]] == [19, 19, 19]
        assert [e["code_bits_8d"] for e in l2_v2["entries"]] == [19, 19, 22]
        assert [e["code_bits_8d"] for e in l4_v2["entries"]] == [22, 22, 25]
        assert [e["bpw"] for e in l4_v2["entries"]] == [2.875, 2.875, 3.25]
        assert [e["code_bits_8d"] for e in l5_v2["entries"]] == [22, 22, 22]
        assert [e["bpw"] for e in l5_v2["entries"]] == [2.875, 2.875, 2.875]

        # Firewall check on sensitivity-v2 manifest
        assert_superluminal_only_firewall(manifest_v2_2w, target_port=8086)
        v2_rej_8085 = False
        try:
            assert_superluminal_only_firewall(manifest_v2_2w, target_port=8085)
        except PermissionError:
            v2_rej_8085 = True
        assert v2_rej_8085, "Firewall failed to reject :8085 on sensitivity-v2 manifest!"

        # Tamper checks on 22-bit layer_05.exl3: (a) payload bit-flip, (b) forged max_norm_sq even with verify_crc=False
        with open(os.path.join(out_v2_2w, "layers", "layer_05.exl3"), "rb") as f:
            v2_blob = bytearray(f.read())
        v2_bad = bytearray(v2_blob)
        v2_bad[600] ^= 0x80
        v2_tamper_rej = False
        try:
            verify_exl3_buffer(v2_bad, verify_crc=True)
        except ValueError:
            v2_tamper_rej = True
        assert v2_tamper_rej, "22-bit payload tamper was not rejected!"

        v2_forged_norm = bytearray(v2_blob)
        # Entry 0 starts at byte 128; max_norm_sq is float32 at offset 128 + 8*4 + 4 = 164
        struct.pack_into("<f", v2_forged_norm, 164, 52.0)
        v2_norm_rej = False
        try:
            verify_exl3_buffer(v2_forged_norm, verify_crc=False)
        except ValueError:
            v2_norm_rej = True
        assert v2_norm_rej, "Forged max_norm_sq on 22-bit entry was not rejected!"

        eval_v2 = run_eval_kl(
            cfg=mini_cfg_6l,
            model_source=ckpt_6l_path,
            out_dir=out_v2_2w,
            eval_ids=eval_ids,
            device=cpu_dev,
            logit_chunk_tokens=64,
        )
        m2 = eval_v2["end_to_end_metrics"]
        assert eval_v2["wave9_gates"]["overall_pass"] is True
        assert eval_v2["active_gate_pass"] is True

        # Verify exact on-disk 19b/22b/25b decode parity (< 1e-3 dB drift)
        v2_max_drift = 0.0
        for lrec, erec in zip(manifest_v2_2w["layers"], eval_v2["per_layer_eval"]):
            v2_max_drift = max(
                v2_max_drift,
                abs(lrec["sqnr_db_gate"] - erec["w_sqnr_db_gate"]),
                abs(lrec["sqnr_db_up"] - erec["w_sqnr_db_up"]),
                abs(lrec["sqnr_db_down"] - erec["w_sqnr_db_down"]),
            )
        assert v2_max_drift < 1e-3, f"On-disk 22-bit EXL3 decode drifted: {v2_max_drift}"

        # Verify L5 (22b 2.875 bpw) W-SQNR exceeds L1 (19b 2.50 bpw) by >= 1.80 dB!
        w_sqnr_gain_22_over_19 = (
            eval_v2["per_layer_eval"][5]["w_sqnr_db_gate"] - eval_v2["per_layer_eval"][1]["w_sqnr_db_gate"]
        )
        assert w_sqnr_gain_22_over_19 >= 1.80, f"22b vs 19b W-SQNR gain too low: {w_sqnr_gain_22_over_19}"

        results["test8_wave9_sensitivity_v2_22bit_e2e"] = {
            "pass": True,
            "layers": 6,
            "bit_exact_1w_vs_2w_sha256": True,
            "l1_code_bits": [19, 19, 19],
            "l2_code_bits": [19, 19, 22],
            "l4_code_bits": [22, 22, 25],
            "l5_code_bits": [22, 22, 22],
            "w_sqnr_gain_22b_over_19b_db": round(w_sqnr_gain_22_over_19, 3),
            "d_kl_v2_290": m2["d_kl_base_to_exl3"],
            "projected_speedup_6l": eval_v2["footprint_and_speedup"]["projected_speedup"],
            "disk_decode_drift_db": v2_max_drift,
            "port_8085_rejected": v2_rej_8085,
            "payload_22b_tamper_rejected": v2_tamper_rej,
            "forged_max_norm_sq_rejected": v2_norm_rej,
            "wave9_gate_pass": eval_v2["wave9_gates"]["overall_pass"],
        }
        print(
            f"[PASS 8/9] Wave 9 sensitivity-v2 (19b/22b/25b) 6L E2E: 1w==2w SHA-256, "
            f"22b W-SQNR +{w_sqnr_gain_22_over_19:.2f} dB over 19b, "
            f"D_KL={m2['d_kl_base_to_exl3']:.6f}, speedup={eval_v2['footprint_and_speedup']['projected_speedup']:.3f}x, "
            f"Disk-RT-Drift={v2_max_drift:.1e} dB, :8085 REJECTED, Wave 9 Gate=PASS",
            flush=True,
        )

        # Test 9 (A2B-11): Partial-Export Gate MUST Fail + SIGKILL/OOM Worker Death Timeout & Sibling Abort!
        out_partial = os.path.join(tmpdir, "export_partial_1of4")
        run_multigpu_export(
            cfg=mini_cfg,
            model_source=ckpt_path,
            out_dir=out_partial,
            devices=["cpu:0"],
            target_layers=[0],
            policy=policy_258,
            calib_mode="real",
            calib_ids=calib_ids,
            calib_tokens=int(calib_ids.numel()),
            ldlq_blk=32,
            cpu_threads_per_worker=1,
            calib_source_desc="synthetic_partial_export_gate_test",
        )
        eval_partial = run_eval_kl(
            cfg=mini_cfg,
            model_source=ckpt_path,
            out_dir=out_partial,
            eval_ids=eval_ids,
            device=cpu_dev,
            logit_chunk_tokens=64,
        )
        assert eval_partial["is_full_model_eval"] is False
        assert eval_partial["wave8_gates"]["full_model_coverage"]["pass"] is False
        assert eval_partial["wave8_gates"]["overall_pass"] is False, "Partial export falsely passed Wave 8 gate!"
        assert eval_partial["wave9_gates"]["overall_pass"] is False, "Partial export falsely passed Wave 9 gate!"
        assert eval_partial["active_gate_pass"] is False

        # Simulate sudden SIGKILL/OOM death (exitcode=137) on Rank 0 while Rank 1 waits on in_queue
        t_oom0 = time.perf_counter()
        mp_ctx = mp.get_context("spawn")
        q_bnd = mp_ctx.Queue()
        q_res = mp_ctx.Queue()
        ev_abort = mp_ctx.Event()
        p_victim = mp_ctx.Process(target=_selftest_oom_victim_worker, args=(ev_abort, q_bnd, q_res))
        p_sibling = mp_ctx.Process(target=_selftest_waiting_sibling_worker, args=(ev_abort, q_bnd, q_res))
        p_victim.start()
        p_sibling.start()
        _reps, oom_errs = _collect_worker_reports_or_abort(
            [p_victim, p_sibling], q_res, ev_abort, poll_timeout_s=0.3
        )
        t_oom_dt = time.perf_counter() - t_oom0
        assert len(oom_errs) >= 1 and "exitcode=137" in oom_errs[0][1], f"Unexpected OOM detect result: {oom_errs}"
        assert ev_abort.is_set() and not p_sibling.is_alive(), "Sibling worker was not aborted cleanly!"
        assert t_oom_dt < 6.0, f"Worker death detection took too long: {t_oom_dt:.2f}s"

        results["test9_a2b11_partial_gate_and_worker_death"] = {
            "pass": True,
            "partial_export_rejected_wave8": not eval_partial["wave8_gates"]["overall_pass"],
            "partial_export_rejected_wave9": not eval_partial["wave9_gates"]["overall_pass"],
            "oom_worker_detected_exitcode_137": True,
            "sibling_aborted_cleanly": not p_sibling.is_alive(),
            "oom_detect_wall_s": round(t_oom_dt, 3),
        }
        print(
            f"[PASS 9/9] A2B-11 Partial-Export Gate (1/4L -> FAIL) & SIGKILL/OOM Worker Death Detection "
            f"(exitcode=137 caught & sibling aborted in {t_oom_dt:.2f}s)",
            flush=True,
        )

    assert not torch.cuda.is_initialized(), "Self-test unexpectedly initialized CUDA!"
    results["zero_gpu_cuda_initialized"] = False
    dt_total = time.perf_counter() - t0
    print("===============================================================================", flush=True)
    print(f"[SELF-TEST RESULT] 9/9 CHECKS PASSED (100% CPU-ONLY, 0 GPU TOUCH) in {dt_total:.2f}s", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    print("===============================================================================", flush=True)
    return 0


# =============================================================================
# 11. CLI Entrypoint
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Wave 8 / Wave 9 Multi-GPU Sharded 52-Layer E_8 / EXL3-H128 Exporter & Real 52L KL Evaluator "
            "(17/19/22/25-bit shells, legacy 2.58 bpw & sensitivity-v2 2.90 bpw, :8086 Superluminal-Only)"
        )
    )
    ap.add_argument("--model-dir", default="./models/Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--out-dir", default="./models/Muse-Glimmer-1.5-30B-EXL3-H128")
    ap.add_argument(
        "--devices",
        default="auto",
        help="Comma-separated GPU IDs (e.g. '0,1,2,3'), 'auto' (all detected GPUs), or 'cpu:N'.",
    )
    ap.add_argument(
        "--layers",
        default="0-51",
        help="Layers to export as range/list (e.g. '0-51', '0-3', '0,3,24,27').",
    )
    ap.add_argument(
        "--policy",
        default="auto",
        choices=["auto", "legacy", "sensitivity-v2"],
        help="Bit-allocation policy ('auto', 'legacy' Wave 8, or 'sensitivity-v2' Wave 9 Stage-6b ranked).",
    )
    ap.add_argument(
        "--bits",
        type=float,
        default=None,
        help=(
            "Target average MLP bpw (defaults to 2.90 with --policy sensitivity-v2, else 2.58). "
            "Supported: legacy 2.41/2.58/2.75, sensitivity-v2 2.86/2.90/2.95/3.00/3.03, "
            "or uniform E_8 rates 2.25/2.50/2.875/3.25."
        ),
    )
    ap.add_argument("--swa-bpw", type=float, default=None, choices=[2.25, 2.50, 2.875, 3.25])
    ap.add_argument("--sensitive-gu-bpw", type=float, default=None, choices=[2.25, 2.50, 2.875, 3.25])
    ap.add_argument("--hadamard", type=int, default=128, choices=[128], help="Exact Hadamard block size (128).")
    ap.add_argument("--ldlq-blk", type=int, default=32, choices=[8, 16, 32], help="Block-LDLQ sub-block size.")
    ap.add_argument("--calib-mode", default="real", choices=["real", "synthetic"])
    ap.add_argument("--calib-jsonl", default=None, help="Optional JSONL calibration corpus path.")
    ap.add_argument("--calib-tokens", type=int, default=512, help="Total calibration tokens (default: 512 = 8x64).")
    ap.add_argument("--seq-len", type=int, default=64, help="Sequence length per calibration/eval prompt chunk.")
    ap.add_argument("--eval-tokens", type=int, default=512, help="Held-out eval tokens for D_KL/Top-1/Top-5.")
    ap.add_argument("--eval-device", default="auto", help="Device for --eval-kl (default: first device / cuda:0).")
    ap.add_argument("--skip-eval", action="store_true", help="Skip post-export 52L D_KL verification.")
    ap.add_argument("--eval-kl", action="store_true", help="Standalone mode: evaluate an existing --out-dir checkpoint.")
    ap.add_argument("--verify-only", action="store_true", help="Verify manifest, CRC32, SHA-256, and firewall only.")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test gate (0 GPU allocation).")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.hadamard != q.H_BLK:
        raise ValueError(f"--hadamard must equal {q.H_BLK} for exact Glimmer 1.5 zero-pad divisibility")

    if args.verify_only:
        manifest = verify_checkpoint_manifest(args.out_dir)
        fp = manifest["footprint_and_speedup"]
        print(
            f"[VERIFY-ONLY PASS] {len(manifest['layers'])} layers CRC32+SHA-256 verified | "
            f"tier={manifest['tier']} | lossless_kl0_eligible={manifest['lossless_kl0_eligible']} | "
            f"total_weight_gb={fp['total_weight_gb']:.2f} GB | speedup={fp['projected_speedup']:.2f}x",
            flush=True,
        )
        return 0

    from tokenizers import Tokenizer

    cfg = REAL_GLIMMER_CFG
    tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))

    if args.eval_kl:
        eval_devs = parse_devices_spec(args.eval_device if args.eval_device != "auto" else args.devices)
        eval_dev = _device_from_worker_str(eval_devs[0])
        eval_ids = tokenize_corpus_fixed_budget(tokenizer, BUILTIN_EVAL_PROMPTS, args.eval_tokens, args.seq_len)
        report = run_eval_kl(cfg, args.model_dir, args.out_dir, eval_ids, eval_dev)
        return 0 if report["active_gate_pass"] else 2

    devices = parse_devices_spec(args.devices)
    target_layers = parse_layers_spec(args.layers, cfg.num_layers)
    policy = resolve_bit_policy(args.bits, args.swa_bpw, args.sensitive_gu_bpw, policy_name=args.policy)

    if args.calib_jsonl:
        calib_prompts = load_prompts_from_jsonl(args.calib_jsonl)
        calib_desc = f"jsonl:{os.path.abspath(args.calib_jsonl)} ({len(calib_prompts)} prompts)"
    else:
        calib_prompts = BUILTIN_CALIB_PROMPTS
        calib_desc = f"builtin_multi_domain_prose_code_math ({len(calib_prompts)} prompts)"

    calib_ids = None
    if args.calib_mode == "real":
        calib_ids = tokenize_corpus_fixed_budget(tokenizer, calib_prompts, args.calib_tokens, args.seq_len)

    run_multigpu_export(
        cfg=cfg,
        model_source=args.model_dir,
        out_dir=args.out_dir,
        devices=devices,
        target_layers=target_layers,
        policy=policy,
        calib_mode=args.calib_mode,
        calib_ids=calib_ids,
        calib_tokens=int(calib_ids.numel()) if calib_ids is not None else int(args.calib_tokens),
        ldlq_blk=args.ldlq_blk,
        cpu_threads_per_worker=0,
        calib_source_desc=calib_desc,
    )

    if not args.skip_eval:
        eval_devs = parse_devices_spec(args.eval_device if args.eval_device != "auto" else args.devices)
        eval_dev = _device_from_worker_str(eval_devs[0])
        eval_ids = tokenize_corpus_fixed_budget(tokenizer, BUILTIN_EVAL_PROMPTS, args.eval_tokens, args.seq_len)
        report = run_eval_kl(cfg, args.model_dir, args.out_dir, eval_ids, eval_dev)
        return 0 if report["active_gate_pass"] else 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
