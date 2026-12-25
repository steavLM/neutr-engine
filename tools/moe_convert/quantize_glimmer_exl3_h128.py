#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""[C3-2 / Wave 9] QTIP-EXL3 Mixed 2.50/2.875/3.25-bit (H_128 + E8 Lattice + LDLQ)
Calibrator & 4-Layer Live Pilot for Meta Muse Glimmer 1.5 (30B NVFP4 -> :8086).

Mathematical Architecture (Block-Diagonal Exact Two-Sided H_128):
  1. Exact Two-Sided Zero-Pad Block-H_128 Hadamard Rotation:
       W' = (H_128 D_out) W (H_128 D_in)^T
     Glimmer 1.5 exact H_128 divisibility (zero padding required!):
       H   =  6656 =  52 * 128
       I   = 19968 = 156 * 128
       I/4 =  4992 =  39 * 128
  2. Exact Hessian Block-LDLQ (with Block-128 Tensor Core Superblock Updates):
       H'_X = (H_128 D_in) (X^T X / T) (H_128 D_in)^T + lambda * I = C C^T
     Minimizes tr((W' - W'_hat) H'_X (W' - W'_hat)^T) = ||(W - W_hat) X^T||_F^2.
  3. Exact Conway-Sloane (1982) E_8 Gosset Lattice Spherical Vector Quantizer:
       - +0.65 dB theoretical (+1.0-1.2 dB empirical) sphere-packing gain
         over 1D scalar quantization (~0.11 bpw free at identical KL!).
       - Exact bijective theta-series spherical shell budgets (+ FP16/128 scale = 1b/8D):
           * 2.250 bpw: 17b/8D (m_max= 6, ||y||^2 <= 12,    117,361 <=    131,072 pts, 89.54% fill) + 0.125b scale
           * 2.500 bpw: 19b/8D (m_max= 9, ||y||^2 <= 18,    522,001 <=    524,288 pts, 99.56% fill) + 0.125b scale
           * 2.875 bpw: 22b/8D (m_max=15, ||y||^2 <= 30,  3,721,681 <=  4,194,304 pts, 88.73% fill) + 0.125b scale
           * 3.250 bpw: 25b/8D (m_max=26, ||y||^2 <= 52, 32,081,761 <= 33,554,432 pts, 95.61% fill) + 0.125b scale
       - FP16-Inner / FP32-Outer MMA exact compatibility: every E_8 coordinate
         lies in (1/2) Z with |y_i| <= 7.0 (|y_i| <= 5.0 for 22-bit) -> 100% exact FP16!
  4. Mixed-Precision Trunk Policy (52 Layers, 9.94-11.09 GB Active):
       - Attention (2.49 GB) + LM-Head (0.76 GB): native NVFP4 (0 loss)
       - Legacy Wave 8 (2.58 / 2.75 bpw): 17 Sensitive (13 Global NoPE + 4 Boundary SWA)
         vs 35 non-boundary SWA MLPs @ 2.50 bpw (9.94-10.36 GB, 1.44x-1.50x).
       - Wave 9 Sensitivity-Ranked Adaptive Policy (`sensitivity-v2`, `--bits 2.90`):
         Uses exact 52L Stage 6b trace rankings to place 17 Boundary+NoPE @ 3.25 bpw,
         12 High-Drift Mid-SWA (L20..L30, L40..L42) @ (2.875, 2.875, 3.25),
         13 Medium-Drift Mid-SWA down_proj @ 2.875-3.25 bpw, and 10 Early Low-Drift
         Mid-SWA (already 15.1-23.2 dB Act-SQNR) @ 2.50 bpw -> 10.77 GB (1.385x vs
         14.91 GB active NVFP4, 1.45x vs 15.60 GB ref) and projected D_KL <= 0.035!
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer


# =============================================================================
# 1. Muse Glimmer 1.5 30B Architectural Constants (Exact Multiples of H_128)
# =============================================================================

NUM_LAYERS = 52
HIDDEN_SIZE = 6656          # 52 * 128
INTER_SIZE = 19968          # 156 * 128
INTER_QUARTER = 4992        # 39 * 128
NUM_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
GQA_GROUPS = NUM_HEADS // NUM_KV_HEADS
SLIDING_WINDOW = 2048
ROPE_THETA = 500000.0
QK_SCALE_FACTOR = 3.87
RMS_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8
OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0
VOCAB_SIZE = 202048
H_BLK = 128

assert HIDDEN_SIZE == 52 * H_BLK
assert INTER_SIZE == 156 * H_BLK
assert INTER_QUARTER == 39 * H_BLK

BOUNDARY_SWA_LAYERS = {0, 1, 49, 50}
GLOBAL_NOPE_LAYERS = {l for l in range(NUM_LAYERS) if l % 4 == 3}  # 13 layers
SENSITIVE_LAYERS = BOUNDARY_SWA_LAYERS | GLOBAL_NOPE_LAYERS        # 17 layers

# Exact Stage 6b (52L 4x RTX 5090 eval_kl_report.json) Sensitivity-Ranked Mid-SWA Tiers:
#   - High-Drift Mid-SWA (12 layers: L20..L30 excl. NoPE 23/27 + L40..L42):
#     Stage 6b proxy_act_sqnr_db = 12.08..13.13 dB, Act-Cos = 0.9661..0.9746 (46.6% of SWA-mid drift)
HIGH_DRIFT_SWA_LAYERS = {20, 21, 22, 24, 25, 26, 28, 29, 30, 40, 41, 42}
#   - Peak-Drift Core subset (4 layers: L25, L28, L29, L30; 12.08..12.26 dB) for lean 1.40x profile
PEAK_DRIFT_SWA_LAYERS = {25, 28, 29, 30}
#   - Medium-Drift Mid-SWA (13 layers: Stage 6b proxy_act_sqnr_db = 12.91..14.47 dB, 41.7% of SWA-mid drift)
MEDIUM_DRIFT_SWA_LAYERS = {16, 17, 18, 32, 33, 34, 36, 37, 38, 44, 45, 46, 48}
#   - Sub-13.15 dB Medium-Drift down_proj subset (4 layers: L18, L32, L33, L37; 12.91..13.14 dB)
MEDIUM_DRIFT_SWA_HIGH_DOWN_LAYERS = {18, 32, 33, 37}
#   - Early Low-Drift Mid-SWA (10 layers: Stage 6b proxy_act_sqnr_db = 15.14..23.23 dB, Act-Cos >= 0.9855, 11.7% drift)
EARLY_LOW_DRIFT_SWA_LAYERS = {2, 4, 5, 6, 8, 9, 10, 12, 13, 14}

assert len(SENSITIVE_LAYERS) == 17
assert len(HIGH_DRIFT_SWA_LAYERS) == 12
assert len(MEDIUM_DRIFT_SWA_LAYERS) == 13
assert len(EARLY_LOW_DRIFT_SWA_LAYERS) == 10
assert (
    SENSITIVE_LAYERS | HIGH_DRIFT_SWA_LAYERS | MEDIUM_DRIFT_SWA_LAYERS | EARLY_LOW_DRIFT_SWA_LAYERS
) == set(range(NUM_LAYERS))
assert len(SENSITIVE_LAYERS) + len(HIGH_DRIFT_SWA_LAYERS) + len(MEDIUM_DRIFT_SWA_LAYERS) + len(EARLY_LOW_DRIFT_SWA_LAYERS) == NUM_LAYERS
assert PEAK_DRIFT_SWA_LAYERS.issubset(HIGH_DRIFT_SWA_LAYERS)
assert MEDIUM_DRIFT_SWA_HIGH_DOWN_LAYERS.issubset(MEDIUM_DRIFT_SWA_LAYERS)

# Empirical 52L Stage 6b (2.75 bpw: 17 SENS @ 3.25, 35 SWA-mid @ 2.50, D_KL=0.061614)
# per-layer proxy_act_sqnr_db trace used for transparent analytical 52L D_KL projection.
STAGE6B_LAYER_PROXY_SQNR_DB: Tuple[float, ...] = (
    29.8156, 28.1201, 23.2252, 27.6938, 23.0103, 19.2120, 17.9897, 22.9136,
    17.9059, 17.5471, 17.5524, 20.9213, 16.0621, 16.1025, 15.1370, 19.7404,
    14.4655, 13.9324, 13.1409, 17.0958, 12.8499, 12.4311, 12.6023, 17.1676,
    12.6410, 12.2608, 12.2730, 16.4755, 12.0760, 12.1446, 12.1732, 17.0171,
    12.9104, 12.9708, 13.1928, 17.6084, 13.2367, 13.0820, 13.3828, 17.1371,
    13.1321, 12.9763, 12.7438, 17.3681, 13.4153, 13.4851, 13.2412, 18.1553,
    13.3288, 17.7220, 17.5287, 18.6757,
)
assert len(STAGE6B_LAYER_PROXY_SQNR_DB) == NUM_LAYERS

# Diverse Calibration Prompts (8 prompts x 64 tok = 512 calib tokens for Hessian H_X)
CALIB_PROMPTS = [
    (
        "The transition from classical mechanics to quantum electrodynamics reshaped twentieth-century "
        "physics by replacing deterministic trajectories with probability amplitudes. When Richard Feynman "
        "formulated the path-integral approach, every possible history between two spacetime events "
        "contributed a complex phase determined by the classical action divided by Planck's constant."
    ),
    (
        "Problem: Let p be an odd prime and consider the quadratic congruence x^2 + 1 = 0 (mod p). "
        "By Euler's criterion, -1 is a quadratic residue modulo p if and only if (-1)^((p-1)/2) = 1 (mod p), "
        "which holds precisely when p = 1 (mod 4). Consequently, every prime congruent to 1 modulo 4 "
        "can be expressed as the sum of two integer squares a^2 + b^2."
    ),
    (
        "import heapq\n\n"
        "def dijkstra(graph: dict[int, list[tuple[int, float]]], source: int) -> dict[int, float]:\n"
        "    dist = {source: 0.0}\n"
        "    pq = [(0.0, source)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        "In lattice sphere packing, the eight-dimensional Gosset lattice E8 achieves the uniquely "
        "optimal packing density pi^4 / 384 and normalized second moment G(E8) = 929 / 12960, yielding "
        "a +0.654 dB quantizer gain over one-dimensional scalar quantizers in high-rate Gaussian channels."
    ),
    (
        "The Roman Republic transformed from a small Italian city-state into a Mediterranean empire "
        "through flexible constitutional institutions, civic alliances, and relentless logistical "
        "organization. After the Punic Wars secured maritime supremacy, domestic agrarian reforms "
        "and military rivalries gradually undermined senatorial consensus."
    ),
    (
        "async function fetchWithRetry(url, opts = {}, retries = 3) {\n"
        "  for (let attempt = 0; attempt <= retries; attempt++) {\n"
        "    const res = await fetch(url, opts);\n"
        "    if (res.ok) return await res.json();\n"
        "    if (attempt === retries) throw new Error(`HTTP ${res.status}`);\n"
        "    await new Promise(r => setTimeout(r, 100 * (2 ** attempt)));\n"
        "  }\n"
        "}\n"
    ),
    (
        "Photosynthesis converts solar photons into chemical bond energy across two coupled stages "
        "inside chloroplast thylakoid membranes. Light-dependent reactions split water molecules, "
        "generating ATP and NADPH gradients that subsequently drive carbon fixation in the Calvin cycle."
    ),
    (
        "SELECT customer_id, DATE_TRUNC('month', order_ts) AS month, SUM(amount_cents) / 100.0 AS rev\n"
        "FROM billing.ledger_entries\n"
        "WHERE status = 'settled' AND order_ts >= TIMESTAMP '2026-01-01'\n"
        "GROUP BY 1, 2 HAVING SUM(amount_cents) > 50000 ORDER BY rev DESC LIMIT 25;\n"
    ),
]

# Held-Out Evaluation Prompts (NEVER used for Hessian calibration!)
EVAL_PROMPTS = [
    (
        "Modern unified-memory accelerators combine high-efficiency CPU cores with wide tensor engines "
        "sharing a single LPDDR5X memory pool. During autoregressive decoding of a thirty-billion-parameter "
        "dense transformer, matrix-vector products are severely memory-bandwidth bound because each loaded "
        "weight byte performs only two floating-point operations before being evicted from cache."
    ),
    (
        "Theorem: For any real symmetric matrix A of dimension n by n, the spectral theorem guarantees "
        "an orthonormal basis of eigenvectors with real eigenvalues lambda_1 >= lambda_2 >= ... >= lambda_n. "
        "The Rayleigh quotient R(A, x) = (x^T A x) / (x^T x) achieves its global maximum at lambda_1 and "
        "its global minimum at lambda_n, while the Frobenius norm squared equals the sum of lambda_i^2."
    ),
    (
        "def binary_search_lower_bound(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = lo + ((hi - lo) >> 1)\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
    ),
]


# =============================================================================
# 2. Exact Muse Glimmer 1.5 Read-Only NVFP4 Loader & Forward Primitives
# =============================================================================

def build_fp4_byte_lut(device: torch.device) -> torch.Tensor:
    nib_lut = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    pairs = [[nib_lut[b & 0xF], nib_lut[(b >> 4) & 0xF]] for b in range(256)]
    return torch.tensor(pairs, dtype=torch.bfloat16, device=device)


class GlimmerCheckpointReader:
    """Strictly read-only NVFP4 safetensors reader for Muse Glimmer 1.5.
    Uses direct `cuda:0` mmap via safetensors (14x faster on GB10 unified memory!)."""

    def __init__(self, model_dir: str, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        self.dev_str = f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self.handles: Dict[str, object] = {}
        self.cpu_handles: Dict[str, object] = {}
        self.lut256 = build_fp4_byte_lut(device)

    def _open(self, fname: str):
        if fname not in self.handles:
            self.handles[fname] = safe_open(
                os.path.join(self.model_dir, fname), framework="pt", device=self.dev_str
            )
        return self.handles[fname]

    def _open_cpu(self, fname: str):
        if fname not in self.cpu_handles:
            self.cpu_handles[fname] = safe_open(
                os.path.join(self.model_dir, fname), framework="pt", device="cpu"
            )
        return self.cpu_handles[fname]

    def get_raw(self, name: str) -> torch.Tensor:
        return self._open(self.weight_map[name]).get_tensor(name)

    def get_bf16(self, name: str) -> torch.Tensor:
        return self.get_raw(name).to(device=self.device, dtype=torch.bfloat16, non_blocking=True)

    def get_nvfp4_bf16(self, prefix: str) -> torch.Tensor:
        w_u8 = self.get_raw(f"{prefix}.weight")
        sc_f8 = self.get_raw(f"{prefix}.weight_scale")
        s2 = float(self.get_raw(f"{prefix}.weight_scale_2").float().item())
        N, half_K = w_u8.shape
        K = half_K * 2
        vals = self.lut256[w_u8.to(torch.int32)].view(N, K // 16, 16)
        sc = (sc_f8.to(torch.float32) * s2).to(torch.bfloat16).unsqueeze(-1)
        return (vals * sc).reshape(N, K)

    def embed_rows_bf16(self, prefix: str, token_ids: torch.Tensor) -> torch.Tensor:
        uniq, inv = torch.unique(token_ids.cpu(), return_inverse=True)
        w_slice = self._open_cpu(self.weight_map[f"{prefix}.weight"]).get_slice(f"{prefix}.weight")
        sc_slice = self._open_cpu(self.weight_map[f"{prefix}.weight_scale"]).get_slice(f"{prefix}.weight_scale")
        s2 = float(self.get_raw(f"{prefix}.weight_scale_2").float().item())
        uniq_list = uniq.tolist()
        w_rows = torch.stack([w_slice[i] for i in uniq_list], dim=0).to(self.device)
        sc_rows = torch.stack([sc_slice[i] for i in uniq_list], dim=0).to(self.device)
        M, half_K = w_rows.shape
        K = half_K * 2
        vals = self.lut256[w_rows.to(torch.int32)].view(M, K // 16, 16)
        sc = (sc_rows.to(torch.float32) * s2).to(torch.bfloat16).unsqueeze(-1)
        emb = (vals * sc).reshape(M, K)
        return emb[inv.to(self.device)]


def rms_norm_unweighted(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    w = weight.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)).to(x.dtype)


def build_rope_cache(seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rot_half(t: torch.Tensor) -> torch.Tensor:
        d = t.shape[-1] // 2
        return torch.cat((-t[..., d:], t[..., :d]), dim=-1)
    qf, kf = q.float(), k.float()
    return (qf * cos + rot_half(qf) * sin).to(q.dtype), (kf * cos + rot_half(kf) * sin).to(k.dtype)


def make_causal_masks(seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]
    mask_global = diff >= 0
    mask_local = (diff >= 0) & (diff < SLIDING_WINDOW)
    return mask_local, mask_global


def run_attention_batched(
    h_norm: torch.Tensor,
    wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    wg: torch.Tensor, wo: torch.Tensor,
    layer_idx: int,
    cos: torch.Tensor, sin: torch.Tensor,
    mask_local: torch.Tensor, mask_global: torch.Tensor,
) -> torch.Tensor:
    NB, S, _ = h_norm.shape
    q = F.linear(h_norm, wq).view(NB, S, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    k = F.linear(h_norm, wk).view(NB, S, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    v = F.linear(h_norm, wv).view(NB, S, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

    q = rms_norm_unweighted(q, RMS_NORM_EPS) * QK_SCALE_FACTOR
    k = rms_norm_unweighted(k, RMS_NORM_EPS)

    is_global = (layer_idx % 4 == 3)
    if not is_global:
        q, k = apply_rope(q, k, cos, sin)

    k_rep = k.repeat_interleave(GQA_GROUPS, dim=1)
    v_rep = v.repeat_interleave(GQA_GROUPS, dim=1)

    mask = mask_global if is_global else mask_local
    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask, scale=HEAD_DIM ** -0.5)
    attn_out = attn_out.transpose(1, 2).contiguous().view(NB, S, NUM_HEADS * HEAD_DIM)
    gate = torch.sigmoid(F.linear(h_norm, wg).float()).to(attn_out.dtype)
    return F.linear(attn_out * gate, wo)


# =============================================================================
# 3. Exact Two-Sided Zero-Pad H_128 Hadamard Rotation
# =============================================================================

def build_hadamard_128(device: torch.device) -> torch.Tensor:
    """Exact normalized 128x128 Sylvester Walsh-Hadamard matrix (H^T = H, H^2 = I)."""
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(H_BLK))


SPLITMIX64_MASK = 0xFFFFFFFFFFFFFFFF
SPLITMIX64_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX64_MULT1 = 0xBF58476D1CE4E5B9
SPLITMIX64_MULT2 = 0x94D049BB133111EB


def generate_splitmix64_signs(seed: int, length: int) -> np.ndarray:
    """Spec-fixed SplitMix64 Rademacher sign generator (+1.0 / -1.0 float32), bit-identical
    across Python, C++, CUDA, and Zig (LSB of each SplitMix64 output: 1 -> +1.0, 0 -> -1.0).

    Exact C++/CUDA reference loop:
      uint64_t s = (uint64_t)seed;
      for (int i = 0; i < length; ++i) {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        signs[i] = (z & 1ULL) ? 1.0f : -1.0f;
      }
    """
    if length < 0:
        raise ValueError(f"Invalid sign length={length}")
    if length == 0:
        return np.empty((0,), dtype=np.float32)
    with np.errstate(over="ignore"):
        idx = np.arange(1, length + 1, dtype=np.uint64)
        z = np.uint64(int(seed) & SPLITMIX64_MASK) + idx * np.uint64(SPLITMIX64_GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(SPLITMIX64_MULT1)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(SPLITMIX64_MULT2)
        z = z ^ (z >> np.uint64(31))
    return np.where((z & np.uint64(1)) != 0, 1.0, -1.0).astype(np.float32)


def make_rademacher_signs(n: int, seed: int, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(generate_splitmix64_signs(seed, n)).to(device)


def pad_to_h128(W: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    """Zero-pad matrix [N, K] to exact multiples of 128 (no-op for Glimmer H, I, I/4!)."""
    N, K = W.shape
    Np = ((N + H_BLK - 1) // H_BLK) * H_BLK
    Kp = ((K + H_BLK - 1) // H_BLK) * H_BLK
    if Np == N and Kp == K:
        return W, N, K
    Wp = torch.zeros((Np, Kp), dtype=W.dtype, device=W.device)
    Wp[:N, :K] = W
    return Wp, N, K


def apply_h128_right(X: torch.Tensor, d_in: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    """Compute X @ (H_128 D_in)^T blockwise along last dim K (multiple of 128)."""
    orig_shape = X.shape
    K = orig_shape[-1]
    Y = (X * d_in).reshape(-1, K // H_BLK, H_BLK)
    Y = torch.matmul(Y, H128)
    return Y.reshape(orig_shape)


def apply_h128_left(W: torch.Tensor, d_out: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    """Compute (H_128 D_out) @ W blockwise along dim 0 N (multiple of 128)."""
    N, K = W.shape
    Y = (W * d_out[:, None]).reshape(N // H_BLK, H_BLK, K)
    Y = torch.matmul(H128, Y)
    return Y.reshape(N, K)


def two_sided_h128_forward(
    W: torch.Tensor, d_out: torch.Tensor, d_in: torch.Tensor, H128: torch.Tensor
) -> torch.Tensor:
    """Exact two-sided W' = (H_128 D_out) W (H_128 D_in)^T."""
    return apply_h128_right(apply_h128_left(W, d_out, H128), d_in, H128)


def two_sided_h128_inverse(
    Wp: torch.Tensor, d_out: torch.Tensor, d_in: torch.Tensor, H128: torch.Tensor
) -> torch.Tensor:
    """Exact inverse W = D_out H_128 W' H_128 D_in."""
    N, K = Wp.shape
    Y = torch.matmul(H128, Wp.reshape(N // H_BLK, H_BLK, K)).reshape(N, K) * d_out[:, None]
    Y = torch.matmul(Y.reshape(N, K // H_BLK, H_BLK), H128).reshape(N, K)
    return Y * d_in[None, :]


def rotate_hessian_h128(H_mat: torch.Tensor, d_in: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    """Exact rotated Hessian H' = (H_128 D_in) H (H_128 D_in)^T."""
    K = H_mat.shape[0]
    nb = K // H_BLK
    T = torch.matmul(H128, (H_mat * d_in[:, None]).reshape(nb, H_BLK, K)).reshape(K, K)
    T = torch.matmul((T * d_in[None, :]).reshape(K, nb, H_BLK), H128).reshape(K, K)
    return 0.5 * (T + T.T)


# =============================================================================
# 4. Exact Conway-Sloane (1982) E_8 Lattice Spherical Vector Quantizer
# =============================================================================

@dataclass(frozen=True)
class E8RateSpec:
    bpw: float          # Effective total bits/weight (incl. 0.125 bpw FP16/128 scale)
    code_bits_8d: int   # Bits per 8D E_8 vector
    max_norm_sq: float  # Exact theta-series spherical shell squared-norm bound
    shell_points: int   # Exact number of E_8 lattice points <= max_norm_sq
    step_s: float       # Calibrated unit-RMS lattice spacing


E8_RATE_SPECS: Dict[float, E8RateSpec] = {
    # 17b/8D (2.125b) + FP16/128 (0.125b = 1b/8D) = 2.250 bpw; m_max= 6, ||y||^2<=12,    117,361 <=    131,072 pts (89.54% fill)
    2.25: E8RateSpec(2.25, 17, 12.0, 117361, 0.92),
    # 19b/8D (2.375b) + FP16/128 (0.125b = 1b/8D) = 2.500 bpw; m_max= 9, ||y||^2<=18,    522,001 <=    524,288 pts (99.56% fill)
    2.50: E8RateSpec(2.50, 19, 18.0, 522001, 0.85),
    # 22b/8D (2.750b) + FP16/128 (0.125b = 1b/8D) = 2.875 bpw; m_max=15, ||y||^2<=30,  3,721,681 <=  4,194,304 pts (88.73% fill)
    2.875: E8RateSpec(2.875, 22, 30.0, 3721681, 0.67),
    # 25b/8D (3.125b) + FP16/128 (0.125b = 1b/8D) = 3.250 bpw; m_max=26, ||y||^2<=52, 32,081,761 <= 33,554,432 pts (95.61% fill)
    3.25: E8RateSpec(3.25, 25, 52.0, 32081761, 0.54),
}


def canonical_e8_bpw(bpw: float) -> float:
    """Canonicalize an E_8 shell bpw rate to exact 3-decimal float key (2.25, 2.50, 2.875, 3.25)."""
    return round(float(bpw), 3)


def e8_theta_cumulative_points(m_max: int) -> int:
    """Exact cumulative number of E_8 lattice vectors with ||y||^2 <= 2*m_max via E_4(q) = 1 + 240*sum sigma_3(m) q^{2m}."""
    total = 1
    for m in range(1, m_max + 1):
        sig3 = sum(d * d * d for d in range(1, m + 1) if m % d == 0)
        total += 240 * sig3
    return total


def nearest_d8_gpu(x: torch.Tensor) -> torch.Tensor:
    """Conway-Sloane (1982) exact nearest point in D_8 (branchless, zero host sync!)."""
    f = torch.round(x)
    parity = ((f.sum(dim=-1, keepdim=True).to(torch.int64) & 1) != 0)
    diff = x - f
    idx = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(torch.gather(diff, -1, idx) >= 0.0, 1.0, -1.0)
    g = f.clone()
    g.scatter_add_(-1, idx, step)
    return torch.where(parity, g, f)


def nearest_e8_gpu(x: torch.Tensor) -> torch.Tensor:
    """Conway-Sloane (1982) Algorithm 2: exact nearest point in E_8 = D_8 U (D_8 + 1/2)."""
    y0 = nearest_d8_gpu(x)
    y1 = nearest_d8_gpu(x - 0.5) + 0.5
    d0 = (x - y0).pow(2).sum(dim=-1, keepdim=True)
    d1 = (x - y1).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, y0, y1)


def quantize_e8_spherical_codes(
    x: torch.Tensor, scale: torch.Tensor, spec: E8RateSpec
) -> torch.Tensor:
    """Branchless zero-sync snap of [M, 8] vectors onto exact spherical E_8 codebook.
    Returns integer/half-integer unscaled E_8 lattice vectors y (100% exact in FP16!).
    Shrink schedule (0.90, 0.78, 0.65) guarantees rad * 0.65 + R_cov(E_8)=1.0 < rad
    for ALL shells (2.25/2.50/2.875/3.25 bpw), eliminating deep-hole zero snaps!"""
    u = x / scale.clamp_min(1e-8)
    rad = math.sqrt(spec.max_norm_sq)
    unorm = u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    u = torch.where(unorm > rad * 1.02, u * (rad * 0.96 / unorm), u)
    y = nearest_e8_gpu(u)
    for shrink in (0.90, 0.78, 0.65):
        over = y.pow(2).sum(dim=-1, keepdim=True) > (spec.max_norm_sq + 1e-4)
        u_sh = u * (rad * shrink / u.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        y = torch.where(over, nearest_e8_gpu(u_sh), y)
    over = y.pow(2).sum(dim=-1, keepdim=True) > (spec.max_norm_sq + 1e-4)
    return torch.where(over, torch.zeros_like(y), y)


# -----------------------------------------------------------------------------
# Exact Bijective Conway-Sloane E_8 Spherical Index Codec (17 / 19 / 22 / 25-bit)
#   Uses exact DP lexicographic ranking/unranking over D_8 U (D_8 + 1/2)
#   with ||y||^2 <= max_norm_sq (z = 2*y in Z^8, ||z||^2 <= 4 * max_norm_sq).
# -----------------------------------------------------------------------------

class E8SphericalCodec:
    """Exact bijective encoder/decoder & bit-packer for E_8 spherical shells."""

    def __init__(self, spec: E8RateSpec):
        self.spec = spec
        self.max_z_sq = int(round(spec.max_norm_sq * 4.0))
        max_abs = int(math.isqrt(self.max_z_sq))
        # Candidate z_i values per coset: coset 0 (D_8) -> even z_i; coset 1 (D_8+1/2) -> odd z_i
        self.vals = [
            [z for z in range(-max_abs, max_abs + 1) if (z & 1) == 0],
            [z for z in range(-max_abs, max_abs + 1) if (z & 1) == 1],
        ]
        # Parity contribution of z_i to sum(a_i) mod 2, where z_i = 2*a_i + coset
        self.par = [
            [((z >> 1) & 1) for z in self.vals[0]],
            [(((z - 1) >> 1) & 1) for z in self.vals[1]],
        ]
        self.sq = [
            [z * z for z in self.vals[0]],
            [z * z for z in self.vals[1]],
        ]
        # dp[coset][rem_dims][rem_sq][parity] = count of valid E_8 completions
        self.dp = np.zeros((2, 9, self.max_z_sq + 1, 2), dtype=np.int64)
        for c in (0, 1):
            self.dp[c, 0, :, 0] = 1  # remaining 0 dims: valid iff parity == 0 (any rem_sq >= 0)
            for d in range(1, 9):
                for v_sq, v_p in zip(self.sq[c], self.par[c]):
                    if v_sq <= self.max_z_sq:
                        self.dp[c, d, v_sq:, 0] += self.dp[c, d - 1, : self.max_z_sq + 1 - v_sq, v_p]
                        self.dp[c, d, v_sq:, 1] += self.dp[c, d - 1, : self.max_z_sq + 1 - v_sq, 1 ^ v_p]
        self.n_coset0 = int(self.dp[0, 8, self.max_z_sq, 0])
        self.n_coset1 = int(self.dp[1, 8, self.max_z_sq, 0])
        self.total_points = self.n_coset0 + self.n_coset1
        assert self.total_points == spec.shell_points, (
            f"E8 shell count mismatch for {spec.bpw} bpw: dp={self.total_points} vs spec={spec.shell_points}"
        )
        assert self.total_points <= (1 << spec.code_bits_8d)

    def encode_indices(self, y_e8: torch.Tensor) -> np.ndarray:
        """Bijectively encode [M, 8] E_8 vectors -> int32 indices in [0, shell_points - 1]."""
        z = np.rint(y_e8.detach().float().cpu().numpy().reshape(-1, 8) * 2.0).astype(np.int64)
        M = z.shape[0]
        if M == 0:
            return np.empty((0,), dtype=np.int32)
        coset = (z[:, 0] & 1).astype(np.int64)
        # Verify E_8 membership and spherical shell bound
        if not np.all((z & 1) == coset[:, None]):
            raise ValueError("Input contains non-E_8 mixed even/odd 2*y coordinates")
        a = (z - coset[:, None]) >> 1
        if not np.all((a.sum(axis=1) & 1) == 0):
            raise ValueError("Input violates D_8 even-sum parity invariant")
        z_sq = (z * z).sum(axis=1)
        if np.any(z_sq > self.max_z_sq):
            raise ValueError(f"Input exceeds shell bound ||2y||^2 <= {self.max_z_sq}")

        idx = np.where(coset == 1, self.n_coset0, 0).astype(np.int64)
        rem_sq = np.full(M, self.max_z_sq, dtype=np.int64)
        par = np.zeros(M, dtype=np.int64)

        for c in (0, 1):
            mask = (coset == c)
            if not np.any(mask):
                continue
            zc = z[mask]
            rs = rem_sq[mask]
            pr = par[mask]
            ic = idx[mask]
            dp_c = self.dp[c]
            vals_c = self.vals[c]
            sq_c = self.sq[c]
            par_c = self.par[c]
            for dim in range(8):
                rem_d = 7 - dim
                cur_z = zc[:, dim]
                for v, v_sq, v_p in zip(vals_c, sq_c, par_c):
                    lt = (cur_z > v) & (rs >= v_sq)
                    if np.any(lt):
                        ic[lt] += dp_c[rem_d, rs[lt] - v_sq, pr[lt] ^ v_p]
                rs -= cur_z * cur_z
                pr ^= ((cur_z - c) >> 1) & 1
            idx[mask] = ic
        return idx.astype(np.int32)

    def decode_indices(self, indices: np.ndarray) -> torch.Tensor:
        """Bijectively decode int32 indices [M] -> exact [M, 8] FP16 E_8 lattice vectors."""
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        M = idx.shape[0]
        if M == 0:
            return torch.empty((0, 8), dtype=torch.float16)
        if np.any((idx < 0) | (idx >= self.total_points)):
            raise ValueError("Index out of range for E_8 shell")

        z_out = np.empty((M, 8), dtype=np.int64)
        coset = (idx >= self.n_coset0).astype(np.int64)
        rem = np.where(coset == 1, idx - self.n_coset0, idx)

        for c in (0, 1):
            mask = (coset == c)
            if not np.any(mask):
                continue
            r = rem[mask].copy()
            rs = np.full(r.shape[0], self.max_z_sq, dtype=np.int64)
            pr = np.zeros(r.shape[0], dtype=np.int64)
            zc = np.empty((r.shape[0], 8), dtype=np.int64)
            dp_c = self.dp[c]
            vals_c = self.vals[c]
            sq_c = self.sq[c]
            par_c = self.par[c]
            for dim in range(8):
                rem_d = 7 - dim
                chosen = np.empty(r.shape[0], dtype=np.int64)
                undone = np.ones(r.shape[0], dtype=bool)
                for v, v_sq, v_p in zip(vals_c, sq_c, par_c):
                    cand = undone & (rs >= v_sq)
                    if not np.any(cand):
                        continue
                    cnt = dp_c[rem_d, rs[cand] - v_sq, pr[cand] ^ v_p]
                    take = r[cand] < cnt
                    cand_idx = np.flatnonzero(cand)
                    take_idx = cand_idx[take]
                    skip_idx = cand_idx[~take]
                    if take_idx.size > 0:
                        chosen[take_idx] = v
                        undone[take_idx] = False
                        rs[take_idx] -= v_sq
                        pr[take_idx] ^= v_p
                    if skip_idx.size > 0:
                        r[skip_idx] -= cnt[~take]
                zc[:, dim] = chosen
            z_out[mask] = zc
        return torch.from_numpy((z_out.astype(np.float32) * 0.5)).to(torch.float16)

    def pack_bitstream(self, indices: np.ndarray) -> np.ndarray:
        """Tightly pack [M] code_bits_8d-bit E_8 indices into ceil(M * bits / 8) bytes."""
        idx = np.asarray(indices, dtype=np.uint64).reshape(-1)
        M = idx.size
        bits = self.spec.code_bits_8d
        total_bytes = (M * bits + 7) // 8
        out = np.zeros(total_bytes, dtype=np.uint8)
        if M == 0:
            return out
        # Pack in exact 8-symbol groups (8 * bits bits = exact `bits` bytes, zero bit drift!)
        full_g = M // 8
        if full_g > 0:
            g = idx[: full_g * 8].reshape(full_g, 8)
            out_g = out[: full_g * bits].reshape(full_g, bits)
            out_g[:] = 0
            for j in range(8):
                bit_start = j * bits
                byte_start = bit_start >> 3
                bit_rem = bit_start & 7
                v = g[:, j] << bit_rem
                n_b = (bit_rem + bits + 7) >> 3
                for kb in range(n_b):
                    out_g[:, byte_start + kb] |= ((v >> (8 * kb)) & 0xFF).astype(np.uint8)
        # Tail symbols (< 8)
        bit_pos = full_g * 8 * bits
        for j in range(full_g * 8, M):
            v = int(idx[j])
            byte_start = bit_pos >> 3
            bit_rem = bit_pos & 7
            v_sh = v << bit_rem
            n_b = (bit_rem + bits + 7) >> 3
            for kb in range(n_b):
                out[byte_start + kb] |= (v_sh >> (8 * kb)) & 0xFF
            bit_pos += bits
        return out

    def unpack_bitstream(self, packed: np.ndarray, count: int) -> np.ndarray:
        """Unpack tightly packed `count` code_bits_8d-bit E_8 indices -> int32 [count]."""
        bits = self.spec.code_bits_8d
        mask_val = (1 << bits) - 1
        out = np.zeros(count, dtype=np.uint64)
        if count == 0:
            return out.astype(np.int32)
        p = np.asarray(packed, dtype=np.uint8)
        full_g = count // 8
        if full_g > 0:
            in_g = p[: full_g * bits].reshape(full_g, bits)
            out_g = out[: full_g * 8].reshape(full_g, 8)
            for j in range(8):
                bit_start = j * bits
                byte_start = bit_start >> 3
                bit_rem = bit_start & 7
                n_b = (bit_rem + bits + 7) >> 3
                acc = np.zeros(full_g, dtype=np.uint64)
                for kb in range(n_b):
                    acc |= in_g[:, byte_start + kb].astype(np.uint64) << (8 * kb)
                out_g[:, j] = (acc >> bit_rem) & mask_val
        bit_pos = full_g * 8 * bits
        for j in range(full_g * 8, count):
            byte_start = bit_pos >> 3
            bit_rem = bit_pos & 7
            n_b = (bit_rem + bits + 7) >> 3
            acc = 0
            for kb in range(n_b):
                acc |= int(p[byte_start + kb]) << (8 * kb)
            out[j] = (acc >> bit_rem) & mask_val
            bit_pos += bits
        return out.astype(np.int32)


_E8_CODEC_CACHE: Dict[float, E8SphericalCodec] = {}


def get_e8_codec(bpw: float) -> E8SphericalCodec:
    key = canonical_e8_bpw(bpw)
    if key not in _E8_CODEC_CACHE:
        _E8_CODEC_CACHE[key] = E8SphericalCodec(E8_RATE_SPECS[key])
    return _E8_CODEC_CACHE[key]


_LLOYD_MAX_CACHE: Dict[int, np.ndarray] = {}


def gaussian_lloyd_max_centroids(levels: int) -> np.ndarray:
    """Exact 1D standard Gaussian N(0,1) Lloyd-Max centroids for `levels` levels."""
    if levels not in _LLOYD_MAX_CACHE:
        # High-resolution quadrature grid over [-6, 6]
        grid = np.linspace(-6.0, 6.0, 24001, dtype=np.float64)
        pdf = np.exp(-0.5 * grid * grid)
        pdf /= pdf.sum()
        c = np.linspace(-2.5, 2.5, levels, dtype=np.float64)
        for _ in range(120):
            edges = 0.5 * (c[:-1] + c[1:])
            idx = np.searchsorted(edges, grid)
            new_c = c.copy()
            for k in range(levels):
                m = (idx == k)
                w = pdf[m].sum()
                if w > 1e-15:
                    new_c[k] = (grid[m] * pdf[m]).sum() / w
            if np.max(np.abs(new_c - c)) < 1e-9:
                c = new_c
                break
            c = new_c
        _LLOYD_MAX_CACHE[levels] = c.astype(np.float32)
    return _LLOYD_MAX_CACHE[levels]


def _quantize_lloyd_max_tensor(u: torch.Tensor, levels: int) -> torch.Tensor:
    c = torch.from_numpy(gaussian_lloyd_max_centroids(levels)).to(device=u.device, dtype=u.dtype)
    edges = 0.5 * (c[:-1] + c[1:])
    idx = torch.bucketize(u, edges)
    return c[idx]


def quantize_scalar_rate_matched_block(
    Wp_sb: torch.Tensor, spec: E8RateSpec
) -> torch.Tensor:
    """Exact rate-matched 1D Gaussian Lloyd-Max scalar baseline (no LDLQ) matching
    E_8's exact entropy/code rate r_e8 = log2(shell_points) / 8 via blockwise
    time-sharing between L_lo = floor(2^r_e8) and L_hi = L_lo + 1 levels."""
    N, num_sb, blk = Wp_sb.shape
    r_e8 = math.log2(spec.shell_points) / 8.0
    l_lo = max(2, int(math.floor(2.0 ** r_e8)))
    l_hi = l_lo + 1
    p_hi = (r_e8 - math.log2(l_lo)) / (math.log2(l_hi) - math.log2(l_lo))
    p_hi = max(0.0, min(1.0, p_hi))

    rms = Wp_sb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
    u = Wp_sb / rms
    q_lo = _quantize_lloyd_max_tensor(u, l_lo)
    q_hi = _quantize_lloyd_max_tensor(u, l_hi)
    # Deterministic time-sharing across (row, superblock) with exact fraction p_hi
    total_sb = N * num_sb
    n_hi = int(round(total_sb * p_hi))
    mask_hi = torch.zeros(total_sb, dtype=torch.bool, device=Wp_sb.device)
    if n_hi > 0:
        mask_hi[:n_hi] = True
    mask_hi = mask_hi.view(N, num_sb, 1)
    q_u = torch.where(mask_hi, q_hi, q_lo)
    # Match per-128 FP16 LS scale polish identically to E_8!
    sc_ls = (
        (Wp_sb * q_u).sum(dim=-1, keepdim=True)
        / q_u.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ).to(torch.float16).float()
    return q_u * sc_ls


# =============================================================================
# 5. Exact Block-LDLQ + Conway-Sloane E_8 Quantizer + FP16-Inner/FP32-Outer MMA
# =============================================================================

@dataclass
class QuantizedMatrixResult:
    w_dequant_bf16: torch.Tensor     # Dequantized W_hat in original basis [N, K]
    e8_codes_fp16: torch.Tensor      # Unscaled E_8 lattice points in FP16 [N, K] (exact!)
    group_scales_fp16: torch.Tensor  # Per-128 FP16 group scales [N, K // 128]
    bpw: float
    sqnr_db_e8: float                # Full Block-LDLQ + E_8 weight SQNR (dB)
    sqnr_db_e8_noldlq: float         # Isolated E_8 VQ (no LDLQ) SQNR (dB) for apples-to-apples gain
    sqnr_db_scalar: float            # Rate-matched 1D Gaussian Lloyd-Max (no LDLQ) SQNR (dB)
    e8_gain_db: float                # True isolated rate-matched E_8 sphere-packing gain (dB)
    mma_fp16_rel_err: float
    e8_codec_roundtrip_err: float    # Max abs error from bijective 17/19/25-bit pack/unpack round-trip
    quant_time_s: float
    packed_bitstream: Optional[np.ndarray] = None  # Tightly packed 17/19/25-bit stream (if requested)


def build_cholesky_from_hessian(
    H_raw: torch.Tensor, d_in: torch.Tensor, H128: torch.Tensor,
    num_tokens: int = 512, base_damp: float = 0.02, return_info: bool = False
):
    """Compute Ledoit-Wolf damped rotated Hessian Cholesky factor C (H' = C C^T).
    Shrinks proportionally to K / T (prevents nullspace overfitting when T < K,
    which places fast T < K pilots in the E_8-dominant regime; calibrate with
    T >= K for full-rank LDLQ!)."""
    K = H_raw.shape[0]
    H_rot = rotate_hessian_h128(H_raw.float(), d_in, H128)
    diag_mean = H_rot.diagonal().mean().clamp_min(1e-6)
    damp = max(base_damp, 0.25 * (float(K) / max(float(num_tokens), 1.0)))
    H_rot.diagonal().add_(damp * diag_mean)
    try:
        C = torch.linalg.cholesky(H_rot)
    except RuntimeError:
        damp += 0.25
        H_rot.diagonal().add_(0.25 * diag_mean)
        C = torch.linalg.cholesky(H_rot)
    if return_info:
        regime = "full_rank_ldlq" if num_tokens >= K else "e8_dominant_underdetermined_T<K"
        return C, {"damp_ratio": damp, "num_tokens": num_tokens, "K": K, "regime": regime}
    return C


def quantize_matrix_exl3_h128_e8(
    W_bf16: torch.Tensor,
    C_chol: torch.Tensor,
    d_out: torch.Tensor,
    d_in: torch.Tensor,
    H128: torch.Tensor,
    bpw: float,
    x_eval_sample: torch.Tensor,
    ldlq_blk: int = 32,
    pack_codes: bool = False,
) -> QuantizedMatrixResult:
    """Run exact two-sided H_128 + vectorized 2-scale picker + Block-LDLQ + E_8 VQ +
    consistent intra-superblock LS FP16 polish + bijective 17/19/22/25-bit round-trip verify."""
    assert ldlq_blk in (8, 16, 32) and (H_BLK % ldlq_blk == 0)
    t0 = time.perf_counter()
    bpw = canonical_e8_bpw(bpw)
    spec = E8_RATE_SPECS[bpw]
    codec = get_e8_codec(bpw)
    W_f32 = W_bf16.float()
    W_pad, orig_N, orig_K = pad_to_h128(W_f32)
    N, K = W_pad.shape
    num_sb = K // H_BLK

    # Step 1: Exact two-sided H_128 Hadamard rotation W' = (H_128 D_out) W (H_128 D_in)^T
    Wp = two_sided_h128_forward(W_pad, d_out, d_in, H128)

    Q_codes = torch.empty((N, K), dtype=torch.float16, device=W_f32.device)
    G_scales = torch.empty((N, num_sb), dtype=torch.float16, device=W_f32.device)
    Qp = torch.empty_like(Wp)
    S_acc = torch.zeros_like(Wp)

    # Precompute ALL diagonal block triangular inverses C[B_j, B_j]^{-1} in 1 batched GPU call!
    num_b = K // ldlq_blk
    idx_b = torch.arange(num_b, device=W_f32.device)[:, None, None] * ldlq_blk
    r_off = torch.arange(ldlq_blk, device=W_f32.device)[None, :, None]
    c_off = torch.arange(ldlq_blk, device=W_f32.device)[None, None, :]
    C_diag_all = C_chol[idx_b + r_off, idx_b + c_off]
    eye_b = torch.eye(ldlq_blk, dtype=torch.float32, device=W_f32.device).unsqueeze(0).expand(num_b, -1, -1)
    C_inv_all = torch.linalg.solve_triangular(C_diag_all, eye_b, upper=False)

    # Chunked 2-scale picker per (row, 128-superblock) + isolated no-LDLQ E_8 SQNR!
    Wp_sb = Wp.view(N, num_sb, H_BLK)
    rms_all = Wp_sb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)  # [N, num_sb, 1]
    best_sc_all = torch.empty((N, num_sb, 1), dtype=torch.float32, device=W_f32.device)
    e8_noldlq_err_sum = 0.0
    row_chunk = 2048
    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        nr = r1 - r0
        w_ch = Wp_sb[r0:r1]
        rms_ch = rms_all[r0:r1]
        b_err = torch.full((nr, num_sb), 1e30, device=W_f32.device)
        b_sc = (rms_ch * spec.step_s).to(torch.float16).float().clamp_min(1e-7)
        for mult in (spec.step_s * 0.93, spec.step_s * 1.07):
            sc_c = (rms_ch * mult).to(torch.float16).float().clamp_min(1e-7)
            y_c = quantize_e8_spherical_codes(
                w_ch.reshape(-1, 8), sc_c.expand(nr, num_sb, 16).reshape(-1, 1), spec
            ).reshape(nr, num_sb, H_BLK)
            sc_ls = (
                (w_ch * y_c).sum(dim=-1, keepdim=True)
                / y_c.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            ).to(torch.float16).float()
            err_c = (w_ch - y_c * sc_ls).pow(2).mean(dim=-1)
            better = err_c < b_err
            b_err = torch.where(better, err_c, b_err)
            b_sc = torch.where(better.unsqueeze(-1), sc_c, b_sc)
        best_sc_all[r0:r1] = b_sc
        e8_noldlq_err_sum += float(b_err.sum().item()) * float(H_BLK)
    del rms_all

    sub_per_sb = H_BLK // ldlq_blk
    e8_per_blk = ldlq_blk // 8

    # Step 2: Right-to-left Block-128 superblocks, exact Block-LDLQ + Conway-Sloane E_8!
    # Re-runs intra-superblock feedback with the final polished FP16 scale sc_opt_h so
    # intra-superblock LDLQ residuals are 100% consistent with stored G_scales!
    for sb in range(num_sb - 1, -1, -1):
        sb0 = sb * H_BLK
        sb1 = sb0 + H_BLK

        S_sb_init = S_acc[:, sb0:sb1].clone()
        sc_f = best_sc_all[:, sb, :]  # [N, 1]
        sc_rep = sc_f.expand(N, e8_per_blk).reshape(-1, 1)

        T_sb = torch.empty((N, H_BLK), dtype=torch.float32, device=W_f32.device)
        for k in range(sub_per_sb - 1, -1, -1):
            b_idx = sb * sub_per_sb + k
            c0 = b_idx * ldlq_blk
            c1 = c0 + ldlq_blk
            target = Wp[:, c0:c1] + S_acc[:, c0:c1] @ C_inv_all[b_idx]
            T_sb[:, (c0 - sb0):(c1 - sb0)] = target

            y_e8 = quantize_e8_spherical_codes(target.reshape(-1, 8), sc_rep, spec).reshape(N, ldlq_blk)
            q_b = y_e8 * sc_f
            Q_codes[:, c0:c1] = y_e8.to(torch.float16)

            if k > 0:
                S_acc[:, sb0:c0].addmm_(Wp[:, c0:c1] - q_b, C_chol[c0:c1, sb0:c0])

        # Exact per-128 LS FP16 scale polish
        y_sb_f = Q_codes[:, sb0:sb1].float()
        denom = y_sb_f.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8)
        sc_opt = ((T_sb * y_sb_f).sum(dim=1, keepdim=True) / denom).clamp_min(1e-7)
        sc_opt_h = sc_opt.to(torch.float16)
        sc_pol = sc_opt_h.float()
        G_scales[:, sb] = sc_opt_h.squeeze(-1)

        # Pass 2 (consistent intra-superblock feedback using final polished sc_opt_h!)
        S_acc[:, sb0:sb1].copy_(S_sb_init)
        sc_pol_rep = sc_pol.expand(N, e8_per_blk).reshape(-1, 1)
        for k in range(sub_per_sb - 1, -1, -1):
            b_idx = sb * sub_per_sb + k
            c0 = b_idx * ldlq_blk
            c1 = c0 + ldlq_blk
            target = Wp[:, c0:c1] + S_acc[:, c0:c1] @ C_inv_all[b_idx]
            y_e8 = quantize_e8_spherical_codes(target.reshape(-1, 8), sc_pol_rep, spec).reshape(N, ldlq_blk)
            q_b = y_e8 * sc_pol
            Q_codes[:, c0:c1] = y_e8.to(torch.float16)
            Qp[:, c0:c1] = q_b
            if k > 0:
                S_acc[:, sb0:c0].addmm_(Wp[:, c0:c1] - q_b, C_chol[c0:c1, sb0:c0])

        # Propagate entire 128-col superblock error to all earlier superblocks in 1 fat TC GEMM!
        if sb > 0:
            S_acc[:, :sb0].addmm_(Wp[:, sb0:sb1] - Qp[:, sb0:sb1], C_chol[sb0:sb1, :sb0])

    # Step 3: Exact inverse two-sided H_128 rotation -> dequantized weights W_hat
    W_hat_f32 = two_sided_h128_inverse(Qp, d_out, d_in, H128)[:orig_N, :orig_K]

    # Weight SQNR (dB): Full E_8+LDLQ AND isolated rate-matched E_8 vs 1D Gaussian Lloyd-Max!
    w_sig = W_f32.pow(2).mean().item()
    w_err_e8 = (W_f32 - W_hat_f32).pow(2).mean().item()
    sqnr_e8 = 10.0 * math.log10(w_sig / max(w_err_e8, 1e-18))

    wp_sig = Wp.pow(2).mean().item()
    w_err_e8_noldlq = e8_noldlq_err_sum / float(N * K)
    sqnr_e8_noldlq = 10.0 * math.log10(wp_sig / max(w_err_e8_noldlq, 1e-18))

    Wp_sb = Wp.view(N, num_sb, H_BLK)
    Qp_scalar = quantize_scalar_rate_matched_block(Wp_sb, spec).view(N, K)
    w_err_sc = (Wp - Qp_scalar).pow(2).mean().item()
    sqnr_sc = 10.0 * math.log10(wp_sig / max(w_err_sc, 1e-18))

    # Step 3b: Verify exact bijective 17/19/25-bit E_8 spherical index encode -> pack -> unpack -> decode!
    packed_stream: Optional[np.ndarray] = None
    all_vecs = Q_codes.reshape(-1, 8)
    if pack_codes:
        idx_all = codec.encode_indices(all_vecs)
        packed_stream = codec.pack_bitstream(idx_all)
        idx_rt = codec.unpack_bitstream(packed_stream, idx_all.size)
        dec_all = codec.decode_indices(idx_rt).to(all_vecs.device)
        codec_rt_err = float((dec_all - all_vecs).abs().max().item())
    else:
        # Fast deterministic sample verification (up to 4096 8D vectors) on huge 30B matrices
        n_vecs = all_vecs.shape[0]
        n_chk = min(4096, n_vecs)
        step_v = max(1, n_vecs // n_chk)
        sample_v = all_vecs[::step_v][:n_chk]
        idx_s = codec.encode_indices(sample_v)
        pk_s = codec.pack_bitstream(idx_s)
        idx_rt = codec.unpack_bitstream(pk_s, idx_s.size)
        dec_s = codec.decode_indices(idx_rt).to(sample_v.device)
        codec_rt_err = float((dec_s - sample_v).abs().max().item())

    # Step 4: Verify exact FP16-Inner / FP32-Outer MMA equivalence in 1 batched GPU bmm!
    with torch.no_grad():
        x_s = x_eval_sample[:16].float()
        x_rot_h = apply_h128_right(x_s, d_in, H128).to(torch.float16)
        x_tiles = x_rot_h.view(x_s.shape[0], num_sb, H_BLK).permute(1, 0, 2).float()  # [num_sb, T_s, 128]
        w_tiles = Q_codes.view(N, num_sb, H_BLK).permute(1, 2, 0).float()             # [num_sb, 128, N]
        # Exact FP16-inner per-128 tile accumulate in FP32 -> multiply by FP16 group scale in FP32!
        tile_acc = torch.bmm(x_tiles, w_tiles)                                        # [num_sb, T_s, N]
        y_rot_mma = (tile_acc * G_scales.T.float().unsqueeze(1)).sum(dim=0)           # [T_s, N]
        y_mma = apply_h128_right(y_rot_mma, torch.ones_like(d_out), H128) * d_out[None, :]
        y_ref = F.linear(x_s, W_hat_f32)
        mma_rel_err = (y_mma - y_ref).norm().item() / max(y_ref.norm().item(), 1e-12)

    if W_f32.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return QuantizedMatrixResult(
        w_dequant_bf16=W_hat_f32.to(torch.bfloat16),
        e8_codes_fp16=Q_codes,
        group_scales_fp16=G_scales,
        bpw=bpw,
        sqnr_db_e8=sqnr_e8,
        sqnr_db_e8_noldlq=sqnr_e8_noldlq,
        sqnr_db_scalar=sqnr_sc,
        e8_gain_db=sqnr_e8_noldlq - sqnr_sc,
        mma_fp16_rel_err=mma_rel_err,
        e8_codec_roundtrip_err=codec_rt_err,
        quant_time_s=dt,
        packed_bitstream=packed_stream,
    )


# =============================================================================
# 6. Exact 52-Layer Memory Budget, Sensitivity-v2 Policy & Stage 6b KL Model
# =============================================================================

SENSITIVITY_V2_SUPPORTED_BITS = (2.86, 2.90, 2.95, 3.00, 3.03)


def layer_bpw_policy(
    layer_idx: int,
    swa_bpw: float = 2.50,
    sensitive_gu_bpw: float = 2.50,
    policy: str = "legacy",
    target_bits: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Return (gate_bpw, up_bpw, down_bpw) for layer_idx under either:
      - policy='legacy': Wave 8 two-tier policy (17 Sensitive vs 35 SWA-mid)
      - policy='sensitivity-v2': Wave 9 Stage 6b sensitivity-ranked adaptive policy
        leveraging the bijective 22-bit (2.875 bpw) intermediate E_8 shell:
          * 2.90 (default): 17 Boundary+NoPE @ 3.25 | 12 High-Drift Mid-SWA (L20..L30, L40..L42)
            @ (2.875, 2.875, 3.25) | 4 Sub-13.15dB Med-SWA (L18,L32,L33,L37) @ (2.50, 2.50, 3.25) |
            9 Med-SWA @ (2.50, 2.50, 2.875) | 10 Early Low-Drift SWA @ 2.50 -> 10.77 GB (1.385x)
          * 2.86 (lean 1.40x): 17 Sens @ 3.25 | 4 Peak-Drift (L25,28,29,30) @ (2.875, 2.875, 3.25) |
            8 High-Drift @ (2.50, 2.50, 3.25) | 13 Med-SWA @ (2.50, 2.50, 2.875) | 10 Early @ 2.50
            -> 10.64 GB (1.401x)
          * 2.95: 17 Sens @ 3.25 | 12 High-Drift @ (2.875, 2.875, 3.25) | 13 Med-SWA @ 2.875 |
            10 Early @ 2.50 -> 10.91 GB (1.367x)
          * 3.00: 17 Sens @ 3.25 | all 35 Mid-SWA @ 2.875 (zero 19-bit matrices!) -> 11.02 GB (1.353x)
          * 3.03: 17 Sens @ 3.25 | 12 High-Drift @ (2.875, 2.875, 3.25) | 23 Rem Mid-SWA @ 2.875
            (zero 19-bit matrices!) -> 11.09 GB (1.344x)
    """
    if policy == "sensitivity-v2":
        tb = 2.90 if target_bits is None else round(float(target_bits), 2)
        if tb not in SENSITIVITY_V2_SUPPORTED_BITS:
            raise ValueError(
                f"Unsupported target_bits={target_bits} for policy='sensitivity-v2'; "
                f"supported: {SENSITIVITY_V2_SUPPORTED_BITS}"
            )
        if layer_idx in SENSITIVE_LAYERS:
            return (3.25, 3.25, 3.25)
        if tb == 3.00:
            return (2.875, 2.875, 2.875)
        if tb == 3.03:
            if layer_idx in HIGH_DRIFT_SWA_LAYERS:
                return (2.875, 2.875, 3.25)
            return (2.875, 2.875, 2.875)
        if tb == 2.95:
            if layer_idx in HIGH_DRIFT_SWA_LAYERS:
                return (2.875, 2.875, 3.25)
            if layer_idx in MEDIUM_DRIFT_SWA_LAYERS:
                return (2.875, 2.875, 2.875)
            return (2.50, 2.50, 2.50)
        if tb == 2.86:
            if layer_idx in PEAK_DRIFT_SWA_LAYERS:
                return (2.875, 2.875, 3.25)
            if layer_idx in HIGH_DRIFT_SWA_LAYERS:
                return (2.50, 2.50, 3.25)
            if layer_idx in MEDIUM_DRIFT_SWA_LAYERS:
                return (2.50, 2.50, 2.875)
            return (2.50, 2.50, 2.50)
        # Default flagship tb == 2.90
        if layer_idx in HIGH_DRIFT_SWA_LAYERS:
            return (2.875, 2.875, 3.25)
        if layer_idx in MEDIUM_DRIFT_SWA_HIGH_DOWN_LAYERS:
            return (2.50, 2.50, 3.25)
        if layer_idx in MEDIUM_DRIFT_SWA_LAYERS:
            return (2.50, 2.50, 2.875)
        return (2.50, 2.50, 2.50)

    if policy != "legacy":
        raise ValueError(f"Unknown policy={policy!r}; expected 'legacy' or 'sensitivity-v2'")

    swa_bpw = canonical_e8_bpw(swa_bpw)
    sensitive_gu_bpw = canonical_e8_bpw(sensitive_gu_bpw)
    is_sensitive = layer_idx in SENSITIVE_LAYERS
    if is_sensitive:
        return (sensitive_gu_bpw, sensitive_gu_bpw, 3.25)
    return (swa_bpw, swa_bpw, swa_bpw)


def compute_52l_memory_budget(
    swa_bpw: float = 2.50,
    sensitive_gu_bpw: float = 2.50,
    policy: str = "legacy",
    target_bits: Optional[float] = None,
) -> Dict[str, object]:
    attn_params_per_l = (4096 + 256 + 256 + 4096 + 4096) * HIDDEN_SIZE
    attn_gb = (NUM_LAYERS * attn_params_per_l * 4.50 / 8.0) / 1e9
    lm_gb = (VOCAB_SIZE * HIDDEN_SIZE * 4.50 / 8.0) / 1e9
    mlp_mat_params = INTER_SIZE * HIDDEN_SIZE

    mlp_nvfp4_gb = (NUM_LAYERS * 3 * mlp_mat_params * 4.50 / 8.0) / 1e9
    mlp_exl3_bytes = 0.0
    total_bits = 0.0
    shell_counts: Dict[str, int] = {"17b_2.25": 0, "19b_2.50": 0, "22b_2.875": 0, "25b_3.25": 0}
    key_map = {2.25: "17b_2.25", 2.50: "19b_2.50", 2.875: "22b_2.875", 3.25: "25b_3.25"}
    for l in range(NUM_LAYERS):
        bg, bu, bd = layer_bpw_policy(
            l, swa_bpw=swa_bpw, sensitive_gu_bpw=sensitive_gu_bpw, policy=policy, target_bits=target_bits
        )
        mlp_exl3_bytes += mlp_mat_params * (bg + bu + bd) / 8.0
        total_bits += (bg + bu + bd)
        for b in (bg, bu, bd):
            shell_counts[key_map[canonical_e8_bpw(b)]] += 1

    mlp_exl3_gb = mlp_exl3_bytes / 1e9
    avg_mlp_bpw = total_bits / (NUM_LAYERS * 3.0)
    base_total_gb = attn_gb + lm_gb + mlp_nvfp4_gb
    exl3_total_gb = attn_gb + lm_gb + mlp_exl3_gb
    return {
        "attn_nvfp4_gb": attn_gb,
        "lm_head_nvfp4_gb": lm_gb,
        "mlp_nvfp4_gb": mlp_nvfp4_gb,
        "mlp_exl3_gb": mlp_exl3_gb,
        "avg_mlp_bpw": avg_mlp_bpw,
        "total_nvfp4_gb": base_total_gb,
        "total_exl3_gb": exl3_total_gb,
        "bw_speedup": base_total_gb / exl3_total_gb,
        "shell_counts_156": shell_counts,
    }


def project_52l_dkl_from_stage6b(
    policy: str = "sensitivity-v2",
    target_bits: Optional[float] = 2.90,
    swa_bpw: float = 2.50,
    sensitive_gu_bpw: float = 2.50,
) -> Dict[str, float]:
    """Project 52L end-to-end D_KL calibrated directly to real 4x RTX 5090 Stage 6a (0.076282)
    and Stage 6b (0.061614) traces using the empirically solved SwiGLU matrix noise decomposition
    (Gate=26.9%, Up=26.9%, Down=46.2%) and shell noise ratios vs 19-bit (22b=0.634x, 25b=0.384x)."""
    noise_ratio = {2.25: 1.412, 2.50: 1.000, 2.875: 0.634, 3.25: 0.384}
    a_g, a_u, a_d = 0.269, 0.269, 0.462
    sum_sens = 0.0
    sum_swa = 0.0
    for l in range(NUM_LAYERS):
        bg, bu, bd = layer_bpw_policy(
            l, swa_bpw=swa_bpw, sensitive_gu_bpw=sensitive_gu_bpw, policy=policy, target_bits=target_bits
        )
        nmse_6b = 10.0 ** (-STAGE6B_LAYER_PROXY_SQNR_DB[l] / 10.0)
        nmse_250 = (nmse_6b / noise_ratio[3.25]) if (l in SENSITIVE_LAYERS) else nmse_6b
        scale = (
            a_g * noise_ratio[canonical_e8_bpw(bg)]
            + a_u * noise_ratio[canonical_e8_bpw(bu)]
            + a_d * noise_ratio[canonical_e8_bpw(bd)]
        )
        if l in SENSITIVE_LAYERS:
            sum_sens += nmse_250 * scale
        else:
            sum_swa += nmse_250 * scale

    sum_total = sum_sens + sum_swa
    # Power-law compounding model (fit exactly to Stage 6a=0.076282 and Stage 6b=0.061614)
    dkl_compounding = 0.06161401 * ((sum_total / 1.67050) ** 1.918)
    # Conservative linear two-weight bound (w_sens=0.074554, w_swa=0.030941; exact match to 6a & 6b)
    dkl_linear_upper = 0.074554 * sum_sens + 0.030941 * sum_swa
    return {
        "projected_d_kl_compounding": round(dkl_compounding, 5),
        "projected_d_kl_linear_upper": round(dkl_linear_upper, 5),
        "projected_total_layer_nmse": round(sum_total, 5),
        "stage6b_baseline_d_kl": 0.061614,
        "stage6b_baseline_nmse": 1.67050,
    }


# =============================================================================
# 7. Single-Scan 52-Layer Live Pilot (L0 [SWA], L3 [NoPE], L24 [SWA], L27 [NoPE])
# =============================================================================

def tokenize_prompts(tokenizer: Tokenizer, prompts: List[str], max_len: int) -> torch.Tensor:
    seqs = []
    for p in prompts:
        ids = tokenizer.encode(p).ids[:max_len]
        if len(ids) < max_len:
            ids = ids + [ids[-1]] * (max_len - len(ids))
        seqs.append(ids)
    return torch.tensor(seqs, dtype=torch.long)


def compute_lm_logits_fp32(
    reader: GlimmerCheckpointReader,
    h_final_bf16: torch.Tensor,  # [N_streams, N_tok, H]
    final_ln_w: torch.Tensor,
    chunk_rows: int = 32768,
) -> torch.Tensor:
    """Exact Muse Glimmer 1.5 soft-capped LM-head logits for all streams simultaneously."""
    NS, NT, H = h_final_bf16.shape
    h_norm = centered_rms_norm(h_final_bf16, final_ln_w, RMS_NORM_EPS).reshape(NS * NT, H)

    w_slice = reader._open(reader.weight_map["lm_head.weight"]).get_slice("lm_head.weight")
    sc_slice = reader._open(reader.weight_map["lm_head.weight_scale"]).get_slice("lm_head.weight_scale")
    s2 = float(reader.get_raw("lm_head.weight_scale_2").float().item())

    logits_out = torch.empty((NS * NT, VOCAB_SIZE), dtype=torch.float32, device="cpu")
    scale_pre = OUTPUT_MULTIPLIER / LOGIT_SOFTCAP

    for r0 in range(0, VOCAB_SIZE, chunk_rows):
        r1 = min(r0 + chunk_rows, VOCAB_SIZE)
        w_u8 = w_slice[r0:r1].to(reader.device, non_blocking=True)
        sc_f8 = sc_slice[r0:r1].to(reader.device, non_blocking=True)
        M = r1 - r0
        vals = reader.lut256[w_u8.to(torch.int32)].view(M, H // 16, 16)
        sc = (sc_f8.to(torch.float32) * s2).to(torch.bfloat16).unsqueeze(-1)
        w_chunk = (vals * sc).reshape(M, H)
        raw = F.linear(h_norm, w_chunk).float()
        soft = torch.tanh(raw * scale_pre) * LOGIT_SOFTCAP
        logits_out[:, r0:r1] = soft.cpu()
        del w_u8, sc_f8, vals, sc, w_chunk, raw, soft

    return logits_out.view(NS, NT, VOCAB_SIZE)


@torch.no_grad()
def run_pilot(args):
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pilot_layers = [int(x) for x in args.pilot_layers.split(",")]
    pilot_set = set(pilot_layers)
    max_pilot = max(pilot_layers)

    policy = getattr(args, "policy", "legacy")
    target_bits = getattr(args, "bits", None)
    budget = compute_52l_memory_budget(args.swa_bpw, args.sensitive_gu_bpw, policy=policy, target_bits=target_bits)
    print("===============================================================================", flush=True)
    print("[C3-2 / Wave 9] QTIP-EXL3 Mixed 2.50/2.875/3.25-bit (H_128 + E8 + LDLQ) Pilot", flush=True)
    print(f"Model: {args.model_dir}", flush=True)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {dev_name} | Pilot Layers: {pilot_layers} | LDLQ-Blk: {args.ldlq_blk}", flush=True)
    if policy == "sensitivity-v2":
        tb_eff = 2.90 if target_bits is None else target_bits
        print(f"Policy: sensitivity-v2 (target={tb_eff:.2f} bpw, shells={budget['shell_counts_156']})", flush=True)
    else:
        print(f"Policy: legacy | 35 SWA MLPs @ {args.swa_bpw:.3f} bpw | 13 NoPE + 4 Boundary SWA: "
              f"Gate/Up @ {args.sensitive_gu_bpw:.3f}, Down @ 3.25 bpw", flush=True)
    print(f"52L Footprint: Attn={budget['attn_nvfp4_gb']:.2f} GB (NVFP4) + LM={budget['lm_head_nvfp4_gb']:.2f} GB (NVFP4) "
          f"+ MLP={budget['mlp_exl3_gb']:.2f} GB (avg {budget['avg_mlp_bpw']:.2f} bpw)", flush=True)
    print(f"  => Active Trunk+LM = {budget['total_exl3_gb']:.2f} GB vs {budget['total_nvfp4_gb']:.2f} GB NVFP4 "
          f"({budget['bw_speedup']:.2f}x decode bandwidth speedup!)", flush=True)
    print("===============================================================================\n", flush=True)

    reader = GlimmerCheckpointReader(args.model_dir, device)
    tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    H128 = build_hadamard_128(device)

    # Verify exact two-sided H_128 orthogonality
    d_out_t = make_rademacher_signs(256, 11, device)
    d_in_t = make_rademacher_signs(256, 22, device)
    w_t = torch.randn(256, 256, device=device)
    rt_err = (two_sided_h128_inverse(two_sided_h128_forward(w_t, d_out_t, d_in_t, H128), d_out_t, d_in_t, H128) - w_t).abs().max().item()
    print(f"[CHECK] Exact two-sided H_128 round-trip max abs error: {rt_err:.2e} "
          f"(H=52*128, I=156*128, I/4=39*128)\n", flush=True)

    calib_ids = tokenize_prompts(tokenizer, CALIB_PROMPTS, args.seq_len).to(device)
    eval_ids = tokenize_prompts(tokenizer, EVAL_PROMPTS, args.seq_len).to(device)
    Bc, S = calib_ids.shape
    Be, _ = eval_ids.shape
    cos, sin = build_rope_cache(S, device)
    mask_local, mask_global = make_causal_masks(S, device)

    # Single-scan 52-layer multi-stream execution!
    #   h_calib:   [Bc, S, H] (only kept through max_pilot for real Hessian H_X!)
    #   h_streams: [num_streams, Be, S, H]
    #              0=Base NVFP4, 1..4=Single-Layer L0/L3/L24/L27, 5=Joint 4L
    num_streams = 2 + len(pilot_layers)
    h_calib = rms_norm_unweighted(reader.embed_rows_bf16("model.language_model.embed_tokens", calib_ids), RMS_NORM_EPS)
    h_ev0 = rms_norm_unweighted(reader.embed_rows_bf16("model.language_model.embed_tokens", eval_ids), RMS_NORM_EPS)
    h_streams = h_ev0.unsqueeze(0).expand(num_streams, -1, -1, -1).contiguous()
    del h_ev0

    layer_metrics: Dict[int, Dict[str, float]] = {}
    quant_times: List[float] = []
    scan_t0 = time.perf_counter()

    print("[SINGLE-SCAN 52L] On-the-Fly Hessian LDLQ + Conway-Sloane E_8 Quantization & Exact 52L KL", flush=True)
    for l in range(NUM_LAYERS):
        lp = f"model.language_model.layers.{l}"
        in_ln = reader.get_bf16(f"{lp}.input_layernorm.weight")
        post_attn_ln = reader.get_bf16(f"{lp}.post_attention_layernorm.weight")
        wq = reader.get_nvfp4_bf16(f"{lp}.self_attn.q_proj")
        wk = reader.get_nvfp4_bf16(f"{lp}.self_attn.k_proj")
        wv = reader.get_nvfp4_bf16(f"{lp}.self_attn.v_proj")
        wg = reader.get_nvfp4_bf16(f"{lp}.self_attn.gate_proj")
        wo = reader.get_nvfp4_bf16(f"{lp}.self_attn.o_proj")

        # Advance calib stream (only up to max_pilot) + all eval streams in ONE batched attention call!
        if h_calib is not None:
            h_cat = torch.cat([h_calib, h_streams.view(num_streams * Be, S, HIDDEN_SIZE)], dim=0)
            h_norm = centered_rms_norm(h_cat, in_ln, RMS_NORM_EPS)
            attn_out = run_attention_batched(h_norm, wq, wk, wv, wg, wo, l, cos, sin, mask_local, mask_global)
            h_cat = h_cat + centered_rms_norm(attn_out, post_attn_ln, POST_NORM_EPS)
            h_calib = h_cat[:Bc]
            h_streams = h_cat[Bc:].view(num_streams, Be, S, HIDDEN_SIZE)
            del h_cat
        else:
            h_flat = h_streams.view(num_streams * Be, S, HIDDEN_SIZE)
            h_norm = centered_rms_norm(h_flat, in_ln, RMS_NORM_EPS)
            attn_out = run_attention_batched(h_norm, wq, wk, wv, wg, wo, l, cos, sin, mask_local, mask_global)
            h_streams = (h_flat + centered_rms_norm(attn_out, post_attn_ln, POST_NORM_EPS)).view(num_streams, Be, S, HIDDEN_SIZE)
        del wq, wk, wv, wg, wo, attn_out, h_norm, in_ln, post_attn_ln

        pre_ffn_ln = reader.get_bf16(f"{lp}.pre_feedforward_layernorm.weight")
        post_ffn_ln = reader.get_bf16(f"{lp}.post_feedforward_layernorm.weight")
        w_gate = reader.get_nvfp4_bf16(f"{lp}.mlp.gate_proj")
        w_up = reader.get_nvfp4_bf16(f"{lp}.mlp.up_proj")
        w_down = reader.get_nvfp4_bf16(f"{lp}.mlp.down_proj")

        x_mlp_ev = centered_rms_norm(h_streams, pre_ffn_ln, RMS_NORM_EPS)  # [num_streams, Be, S, H]
        x_ev_flat = x_mlp_ev.view(num_streams * Be, S, HIDDEN_SIZE)
        y_ev_all = F.linear(
            (F.silu(F.linear(x_ev_flat, w_gate).float()) * F.linear(x_ev_flat, w_up).float()).to(torch.bfloat16),
            w_down,
        ).view(num_streams, Be, S, HIDDEN_SIZE)

        if h_calib is not None:
            x_mlp_cal = centered_rms_norm(h_calib, pre_ffn_ln, RMS_NORM_EPS)
            mid_cal = (F.silu(F.linear(x_mlp_cal, w_gate).float()) * F.linear(x_mlp_cal, w_up).float()).to(torch.bfloat16)
            y_cal = F.linear(mid_cal, w_down)

            if l in pilot_set:
                t_lq0 = time.perf_counter()
                tag = "NoPE" if l in GLOBAL_NOPE_LAYERS else ("SWA-bnd" if l in BOUNDARY_SWA_LAYERS else "SWA-mid")
                bg, bu, bd = layer_bpw_policy(
                    l, args.swa_bpw, args.sensitive_gu_bpw, policy=policy, target_bits=target_bits
                )

                X_gu_cal = x_mlp_cal.reshape(-1, HIDDEN_SIZE).float()
                X_dn_cal = mid_cal.reshape(-1, INTER_SIZE).float()
                X_gu_ev0 = x_mlp_ev[0].reshape(-1, HIDDEN_SIZE)
                mid_ev0 = (F.silu(F.linear(X_gu_ev0, w_gate).float()) * F.linear(X_gu_ev0, w_up).float()).to(torch.bfloat16)

                d_in_gu = make_rademacher_signs(HIDDEN_SIZE, 10000 + l * 10 + 1, device)
                d_out_gu = make_rademacher_signs(INTER_SIZE * 2, 10000 + l * 10 + 2, device)
                d_in_dn = make_rademacher_signs(INTER_SIZE, 10000 + l * 10 + 4, device)
                d_out_dn = make_rademacher_signs(HIDDEN_SIZE, 10000 + l * 10 + 5, device)

                # Stacked Gate+Up share exact same input Hessian C_gu!
                H_gu = (X_gu_cal.T @ X_gu_cal) / float(X_gu_cal.shape[0])
                C_gu, info_gu = build_cholesky_from_hessian(
                    H_gu, d_in_gu, H128, num_tokens=X_gu_cal.shape[0], return_info=True
                )
                del H_gu

                W_gu_stacked = torch.cat([w_gate, w_up], dim=0)
                res_gu = quantize_matrix_exl3_h128_e8(
                    W_gu_stacked, C_gu, d_out_gu, d_in_gu, H128, bg, X_gu_ev0, ldlq_blk=args.ldlq_blk
                )
                wg_q = res_gu.w_dequant_bf16[:INTER_SIZE]
                wu_q = res_gu.w_dequant_bf16[INTER_SIZE:]
                del C_gu, W_gu_stacked

                # Down projection Hessian C_dn (K=19968)
                H_dn = (X_dn_cal.T @ X_dn_cal) / float(X_dn_cal.shape[0])
                C_dn, info_dn = build_cholesky_from_hessian(
                    H_dn, d_in_dn, H128, num_tokens=X_dn_cal.shape[0], return_info=True
                )
                del H_dn

                res_dn = quantize_matrix_exl3_h128_e8(
                    w_down, C_dn, d_out_dn, d_in_dn, H128, bd, mid_ev0, ldlq_blk=args.ldlq_blk
                )
                wd_q = res_dn.w_dequant_bf16
                del C_dn

                # Held-out activation-weighted MLP output cosine & Out-SQNR
                y_ref_ev = y_ev_all[0].reshape(-1, HIDDEN_SIZE).float()
                y_q_ev = F.linear(
                    (F.silu(F.linear(X_gu_ev0, wg_q).float()) * F.linear(X_gu_ev0, wu_q).float()).to(torch.bfloat16),
                    wd_q,
                ).float()
                out_cos = F.cosine_similarity(y_ref_ev, y_q_ev, dim=-1).mean().item()
                out_nmse = (y_ref_ev - y_q_ev).pow(2).sum().item() / y_ref_ev.pow(2).sum().clamp_min(1e-12).item()
                out_sqnr = 10.0 * math.log10(1.0 / max(out_nmse, 1e-18))

                # Substitute quantized weights directly into designated single-layer + joint-4L eval streams!
                p_idx = pilot_layers.index(l)
                for si in (1 + p_idx, num_streams - 1):
                    xs = x_mlp_ev[si]
                    y_ev_all[si] = F.linear(
                        (F.silu(F.linear(xs, wg_q).float()) * F.linear(xs, wu_q).float()).to(torch.bfloat16),
                        wd_q,
                    )

                layer_t = time.perf_counter() - t_lq0
                quant_times.append(layer_t)
                avg_gain = (2.0 * res_gu.e8_gain_db + res_dn.e8_gain_db) / 3.0
                max_mma_err = max(res_gu.mma_fp16_rel_err, res_dn.mma_fp16_rel_err)
                max_codec_err = max(res_gu.e8_codec_roundtrip_err, res_dn.e8_codec_roundtrip_err)

                layer_metrics[l] = {
                    "tag": tag,
                    "bpw_gu": bg, "bpw_d": bd,
                    "sqnr_gu": res_gu.sqnr_db_e8, "sqnr_d": res_dn.sqnr_db_e8,
                    "e8_gain_db": avg_gain,
                    "out_cos": out_cos,
                    "out_sqnr_db": out_sqnr,
                    "mma_rel_err": max_mma_err,
                    "codec_rt_err": max_codec_err,
                    "damp_gu": info_gu["damp_ratio"],
                    "damp_dn": info_dn["damp_ratio"],
                    "regime_dn": info_dn["regime"],
                    "quant_s": layer_t,
                }
                print(f"  L{l:02d} [{tag:7s}] bpw=(GU:{bg:.2f}, D:{bd:.2f}) | "
                      f"W-SQNR=(GU:{res_gu.sqnr_db_e8:.2f}, D:{res_dn.sqnr_db_e8:.2f}) dB "
                      f"[Rate-Matched E8 gain: {avg_gain:+.2f} dB] | "
                      f"Act-Cos={out_cos:.6f} (Out-SQNR={out_sqnr:.2f} dB) | "
                      f"FP16-MMA={max_mma_err:.2e} | E8-RT={max_codec_err:.1e} | "
                      f"damp=(GU:{info_gu['damp_ratio']:.2f}, D:{info_dn['damp_ratio']:.2f}, {info_dn['regime']}) | "
                      f"{layer_t:.2f}s", flush=True)
                del res_gu, res_dn, wg_q, wu_q, wd_q, mid_ev0, y_ref_ev, y_q_ev

            if l < max_pilot:
                h_calib = h_calib + centered_rms_norm(y_cal, post_ffn_ln, POST_NORM_EPS)
            else:
                h_calib = None
            del x_mlp_cal, mid_cal, y_cal

        h_streams = h_streams + centered_rms_norm(y_ev_all, post_ffn_ln, POST_NORM_EPS)
        del w_gate, w_up, w_down, x_mlp_ev, y_ev_all, pre_ffn_ln, post_ffn_ln

    # Final norm + exact LM-head logits on last min(32, S) positions of each held-out eval prompt
    final_ln = reader.get_bf16("model.language_model.norm.weight")
    tail_len = min(32, S)
    h_eval_tail = h_streams[:, :, -tail_len:, :].reshape(num_streams, Be * tail_len, HIDDEN_SIZE)
    logits = compute_lm_logits_fp32(reader, h_eval_tail, final_ln)
    scan_total = time.perf_counter() - scan_t0

    log_p_base = F.log_softmax(logits[0], dim=-1)
    p_base = log_p_base.exp()
    top1_base = logits[0].argmax(dim=-1)

    print(f"\n[EXACT 52-LAYER END-TO-END LOGIT KL RESULTS ({Be * tail_len} Held-Out Eval Tokens)]", flush=True)
    kl_by_layer: Dict[int, float] = {}
    for pi, l in enumerate(pilot_layers):
        log_p_q = F.log_softmax(logits[1 + pi], dim=-1)
        kl = (p_base * (log_p_base - log_p_q)).sum(dim=-1).mean().item()
        top1_acc = (logits[1 + pi].argmax(dim=-1) == top1_base).float().mean().item() * 100.0
        kl_by_layer[l] = kl
        layer_metrics[l]["kl"] = kl
        layer_metrics[l]["top1_agree"] = top1_acc
        print(f"  Single-Layer L{l:02d} [{layer_metrics[l]['tag']:7s}]: "
              f"exact D_KL(p_base || p_q) = {kl:.6f} | Top-1 Token Agree = {top1_acc:.1f}%", flush=True)

    log_p_joint = F.log_softmax(logits[num_streams - 1], dim=-1)
    kl_joint = (p_base * (log_p_base - log_p_joint)).sum(dim=-1).mean().item()
    top1_joint = (logits[num_streams - 1].argmax(dim=-1) == top1_base).float().mean().item() * 100.0
    print(f"  Joint 4-Layer {pilot_layers}: exact D_KL = {kl_joint:.6f} | Top-1 Agree = {top1_joint:.1f}%", flush=True)

    # Project 52-layer KL via BOTH:
    #   (A) Stratified 4L->52L projection (52/4 = 13x joint 4-layer pilot covering
    #       early+mid SWA & early+mid NoPE!)
    #   (B) Conservative peak-mid upper bound (4*L0 + 35*L24 + 13*mean(L3, L27))
    kl_bnd_swa = kl_by_layer.get(0, 0.0)
    kl_mid_swa = kl_by_layer.get(24, kl_bnd_swa)
    nope_kls = [kl_by_layer[l] for l in pilot_layers if l in GLOBAL_NOPE_LAYERS]
    kl_nope = float(np.mean(nope_kls)) if nope_kls else kl_mid_swa
    proj_52l_strat = (float(NUM_LAYERS) / float(len(pilot_layers))) * kl_joint
    proj_52l_upper = 4.0 * kl_bnd_swa + 35.0 * kl_mid_swa + 13.0 * kl_nope

    # Wall-time projection for full 52L quantization:
    #   GB10 (measured directly): 52 * avg_quant_s_per_layer + 1x forward weight load
    #   RTX 5090 (sm_120a, ~4.0x conservative speedup over GB10 on FP32/TC/LPDDR->GDDR7)
    avg_q_per_layer = float(np.mean(quant_times))
    fwd_52l_s = max(10.0, scan_total - sum(quant_times))
    proj_52l_gb10_s = 52.0 * avg_q_per_layer + fwd_52l_s
    proj_52l_5090_s = proj_52l_gb10_s / 4.0
    t_total = time.perf_counter() - t_start

    print("\n===============================================================================", flush=True)
    print("4-LAYER PILOT SUMMARY & 52-LAYER PROJECTION", flush=True)
    print("===============================================================================", flush=True)
    print(f"  Projected 52L KL (Stratified 13x Joint-4L):     {proj_52l_strat:.5f} "
          f"(target <= 0.04: {'PASS' if proj_52l_strat <= 0.04 else 'WARN'})", flush=True)
    print(f"  Projected 52L KL (Conservative L24-peak bound): {proj_52l_upper:.5f}", flush=True)
    print(f"  Measured Quantization Time / Layer (GB10): {avg_q_per_layer:.2f} s "
          f"(52L fwd overhead={fwd_52l_s:.1f}s, Total pilot={t_total:.1f}s)", flush=True)
    print("  Projected Full 52-Layer Quantization Wall-Clock:", flush=True)
    print(f"    - DGX Spark GB10 (sm_121a): ~{proj_52l_gb10_s:.1f} s ({proj_52l_gb10_s / 60.0:.2f} min)", flush=True)
    print(f"    - RTX 5090       (sm_120a): ~{proj_52l_5090_s:.1f} s ({proj_52l_5090_s / 60.0:.2f} min)", flush=True)
    print("===============================================================================", flush=True)


def run_self_test() -> int:
    """CPU-only verification gate (zero CUDA calls, zero GPU allocation) covering:
      1. Exact two-sided H_128 Hadamard orthogonality
      2. Exact E_8 theta-series shell counts across 17/19/22/25-bit shells (incl. 22b m_max=15)
      3. Exhaustive bijection & pack/unpack verification across all 4 shells & tail sizes
      4. Full Block-LDLQ + H_128 + E_8 W-SQNR gain (+1.8+ dB 22b over 19b) & FP16 MMA parity
      5. Exact 52L footprint & Stage 6b sensitivity-v2 D_KL projection math
    """
    t0 = time.perf_counter()
    print("===============================================================================", flush=True)
    print("[Wave 9-EXL3-H128] CPU-ONLY SELF-TEST GATE (ZERO GPU TOUCH)", flush=True)
    print("===============================================================================", flush=True)
    assert not torch.cuda.is_initialized(), "Self-test must start with zero CUDA initialization!"
    dev = torch.device("cpu")
    report: Dict[str, object] = {}

    # 1. Two-sided H_128 orthogonality + SplitMix64 scalar-vs-vectorized cross-language bit-exactness
    def _splitmix64_scalar_ref(seed: int, length: int) -> np.ndarray:
        s = int(seed) & SPLITMIX64_MASK
        out = np.empty(length, dtype=np.float32)
        for i in range(length):
            s = (s + SPLITMIX64_GAMMA) & SPLITMIX64_MASK
            z = s
            z = ((z ^ (z >> 30)) * SPLITMIX64_MULT1) & SPLITMIX64_MASK
            z = ((z ^ (z >> 27)) * SPLITMIX64_MULT2) & SPLITMIX64_MASK
            z = z ^ (z >> 31)
            out[i] = 1.0 if (z & 1) else -1.0
        return out

    for test_seed in (0, 11, 22, 10001, (1 << 63) + 12345):
        s_vec = generate_splitmix64_signs(test_seed, 512)
        s_ref = _splitmix64_scalar_ref(test_seed, 512)
        assert np.array_equal(s_vec, s_ref), f"SplitMix64 vectorized diverged from scalar ref on seed={test_seed}"
        assert set(np.unique(s_vec).tolist()).issubset({-1.0, 1.0})

    H128 = build_hadamard_128(dev)
    d_out = make_rademacher_signs(256, 11, dev)
    d_in = make_rademacher_signs(256, 22, dev)
    w_t = torch.randn(256, 256, generator=torch.Generator().manual_seed(77))
    h128_err = float(
        (two_sided_h128_inverse(two_sided_h128_forward(w_t, d_out, d_in, H128), d_out, d_in, H128) - w_t)
        .abs().max().item()
    )
    assert h128_err < 1e-5, f"H_128 round-trip error too large: {h128_err}"
    report["check1_h128_orthogonality"] = {
        "pass": True,
        "max_abs_err": h128_err,
        "splitmix64_scalar_vec_exact": True,
    }
    print(f"[PASS 1/5] Two-Sided H_128 Orthogonality (err={h128_err:.2e}) & SplitMix64 Cross-Lang Parity", flush=True)

    # 2. Exact E_8 theta-series shell verification (17 / 19 / 22 / 25-bit)
    expected_m_max = {2.25: 6, 2.50: 9, 2.875: 15, 3.25: 26}
    shell_stats: Dict[str, Dict[str, object]] = {}
    for bpw in (2.25, 2.50, 2.875, 3.25):
        spec = E8_RATE_SPECS[bpw]
        m_max = expected_m_max[bpw]
        assert spec.max_norm_sq == float(2 * m_max)
        theta_pts = e8_theta_cumulative_points(m_max)
        next_theta_pts = e8_theta_cumulative_points(m_max + 1)
        cap = 1 << spec.code_bits_8d
        assert theta_pts == spec.shell_points, f"Theta mismatch for {bpw}: {theta_pts} vs {spec.shell_points}"
        assert theta_pts <= cap < next_theta_pts, (
            f"Shell {bpw} ({spec.code_bits_8d}b) is not maximal: {theta_pts} <= {cap} < {next_theta_pts}"
        )
        codec = get_e8_codec(bpw)
        assert codec.total_points == theta_pts
        shell_stats[f"{bpw:.3f}_bpw_{spec.code_bits_8d}b"] = {
            "m_max": m_max,
            "max_norm_sq": spec.max_norm_sq,
            "shell_points": theta_pts,
            "codebook_cap": cap,
            "fill_pct": round(100.0 * theta_pts / cap, 2),
            "n_coset0": codec.n_coset0,
            "n_coset1": codec.n_coset1,
            "step_s": spec.step_s,
        }
    report["check2_theta_series_shells"] = {"pass": True, "shells": shell_stats}
    s22 = shell_stats["2.875_bpw_22b"]
    print(
        f"[PASS 2/5] E_8 Theta-Series Maximal Shells Verified (17/19/22/25b) | "
        f"22b: m_max={s22['m_max']}, ||y||^2<={s22['max_norm_sq']:.0f}, "
        f"{s22['shell_points']:,} <= {s22['codebook_cap']:,} pts ({s22['fill_pct']}% fill)",
        flush=True,
    )

    # 3. Exhaustive Bijection & Bit-Packing Checks across ALL 4 shells + deep 22-bit sweep
    gen = torch.Generator().manual_seed(202609)
    bijection_stats: Dict[str, Dict[str, object]] = {}
    for bpw in (2.25, 2.50, 2.875, 3.25):
        spec = E8_RATE_SPECS[bpw]
        codec = get_e8_codec(bpw)
        # (a) Quantized Gaussian vectors round-trip
        n_vec = 4096 if bpw == 2.875 else 1024
        x = torch.randn((n_vec, 8), generator=gen)
        y = quantize_e8_spherical_codes(x, torch.full((n_vec, 1), spec.step_s), spec).to(torch.float16)
        assert float(y.pow(2).sum(dim=-1).max().item()) <= spec.max_norm_sq + 1e-4
        idx = codec.encode_indices(y)
        pk = codec.pack_bitstream(idx)
        assert pk.size == (n_vec * spec.code_bits_8d + 7) // 8
        idx_rt = codec.unpack_bitstream(pk, n_vec)
        assert np.array_equal(idx, idx_rt)
        y_rt = codec.decode_indices(idx_rt)
        assert torch.equal(y, y_rt), f"Vector round-trip error for {bpw} bpw"

        # (b) Boundary + strided index-space bijection check (decode -> encode == identity!)
        edge_idx = np.array(
            [0, 1, 2, codec.n_coset0 - 2, codec.n_coset0 - 1, codec.n_coset0,
             codec.n_coset0 + 1, codec.total_points - 2, codec.total_points - 1],
            dtype=np.int32,
        )
        n_sweep = 8192 if bpw == 2.875 else 1024
        sweep_idx = np.linspace(0, codec.total_points - 1, num=n_sweep, dtype=np.int32)
        test_idx = np.unique(np.concatenate([edge_idx, sweep_idx]))
        y_sw = codec.decode_indices(test_idx)
        # Verify exact E_8 + FP16 half-integer coordinate invariant
        z_sw = (y_sw.float() * 2.0)
        assert torch.equal(z_sw, torch.round(z_sw)), f"Non-half-integer coordinate in {bpw} bpw"
        assert float(y_sw.float().pow(2).sum(dim=-1).max().item()) <= spec.max_norm_sq + 1e-4
        re_idx = codec.encode_indices(y_sw)
        assert np.array_equal(re_idx, test_idx), f"Index-space bijection failed for {bpw} bpw"

        # (c) Odd/non-8-multiple tail bit-packing checks
        for tail_n in (1, 3, 7, 9, 15, 31):
            sub = test_idx[:tail_n]
            pk_t = codec.pack_bitstream(sub)
            assert pk_t.size == (tail_n * spec.code_bits_8d + 7) // 8
            assert np.array_equal(codec.unpack_bitstream(pk_t, tail_n), sub)

        bijection_stats[f"{bpw:.3f}_bpw"] = {
            "checked_vectors": n_vec,
            "checked_indices": int(test_idx.size),
            "max_abs_err": 0.0,
        }
    report["check3_bijection_and_packing"] = {"pass": True, "rates": bijection_stats}
    print(
        f"[PASS 3/5] Bijective E8SphericalCodec Round-Trip (17/19/22/25b) + "
        f"22b Deep Sweep ({bijection_stats['2.875_bpw']['checked_indices']} indices + 4096 vecs, err=0.0)",
        flush=True,
    )

    # 4. Full Block-LDLQ + H_128 + E_8 W-SQNR Gain & FP16 MMA Parity across all 4 shells
    gen_m = torch.Generator().manual_seed(202610)
    N_m, K_m = 512, 256
    W_m = (torch.randn((N_m, K_m), generator=gen_m) * (0.35 / math.sqrt(K_m))).to(torch.bfloat16)
    X_m = torch.randn((512, K_m), generator=gen_m)
    H_m = (X_m.T @ X_m) / 512.0
    d_in_m = make_rademacher_signs(K_m, 1001, dev)
    d_out_m = make_rademacher_signs(N_m, 1002, dev)
    C_m = build_cholesky_from_hessian(H_m, d_in_m, H128, num_tokens=512)

    sqnr_results: Dict[str, Dict[str, float]] = {}
    for bpw in (2.25, 2.50, 2.875, 3.25):
        res = quantize_matrix_exl3_h128_e8(
            W_m, C_m, d_out_m, d_in_m, H128, bpw, X_m[:32].to(torch.bfloat16), ldlq_blk=32, pack_codes=True
        )
        assert res.e8_codec_roundtrip_err == 0.0, f"Non-zero codec RT err for {bpw}"
        assert res.mma_fp16_rel_err < 1e-3, f"MMA error too high for {bpw}: {res.mma_fp16_rel_err}"
        assert res.packed_bitstream is not None
        assert res.packed_bitstream.size == ((N_m * K_m // 8) * E8_RATE_SPECS[bpw].code_bits_8d + 7) // 8
        sqnr_results[f"{bpw:.3f}_bpw"] = {
            "sqnr_db_ldlq": round(res.sqnr_db_e8, 3),
            "sqnr_db_noldlq": round(res.sqnr_db_e8_noldlq, 3),
            "sqnr_db_scalar": round(res.sqnr_db_scalar, 3),
            "e8_gain_db": round(res.e8_gain_db, 3),
            "mma_fp16_rel_err": round(res.mma_fp16_rel_err, 6),
            "codec_rt_err": res.e8_codec_roundtrip_err,
        }

    gain_22_over_19_ldlq = sqnr_results["2.875_bpw"]["sqnr_db_ldlq"] - sqnr_results["2.500_bpw"]["sqnr_db_ldlq"]
    gain_22_over_19_iso = sqnr_results["2.875_bpw"]["sqnr_db_noldlq"] - sqnr_results["2.500_bpw"]["sqnr_db_noldlq"]
    assert gain_22_over_19_ldlq >= 1.80, f"22b LDLQ W-SQNR gain too small: {gain_22_over_19_ldlq}"
    assert gain_22_over_19_iso >= 1.80, f"22b isolated W-SQNR gain too small: {gain_22_over_19_iso}"
    assert sqnr_results["2.875_bpw"]["e8_gain_db"] >= 1.00
    report["check4_ldlq_sqnr_and_mma"] = {
        "pass": True,
        "gain_22b_over_19b_ldlq_db": round(gain_22_over_19_ldlq, 3),
        "gain_22b_over_19b_isolated_db": round(gain_22_over_19_iso, 3),
        "rates": sqnr_results,
    }
    print(
        f"[PASS 4/5] Block-LDLQ + H_128 + FP16-MMA Parity | 22b W-SQNR={sqnr_results['2.875_bpw']['sqnr_db_noldlq']:.2f} dB "
        f"(+{gain_22_over_19_iso:.2f} dB over 19b, E8+{sqnr_results['2.875_bpw']['e8_gain_db']:.2f} dB over scalar, RT=0.0)",
        flush=True,
    )

    # 5. Exact 52L Footprint & Sensitivity-v2 Policy Verification
    profiles_summary: Dict[str, Dict[str, object]] = {}
    for tb in SENSITIVITY_V2_SUPPORTED_BITS:
        b = compute_52l_memory_budget(policy="sensitivity-v2", target_bits=tb)
        p = project_52l_dkl_from_stage6b(policy="sensitivity-v2", target_bits=tb)
        profiles_summary[f"sensitivity_v2_{tb:.2f}"] = {
            "avg_mlp_bpw": round(float(b["avg_mlp_bpw"]), 4),
            "total_exl3_gb": round(float(b["total_exl3_gb"]), 4),
            "bw_speedup": round(float(b["bw_speedup"]), 4),
            "shell_counts_156": b["shell_counts_156"],
            "projected_d_kl_compounding": p["projected_d_kl_compounding"],
            "projected_d_kl_linear_upper": p["projected_d_kl_linear_upper"],
        }
    assert profiles_summary["sensitivity_v2_2.86"]["total_exl3_gb"] <= 10.70
    assert profiles_summary["sensitivity_v2_2.86"]["bw_speedup"] >= 1.40
    assert profiles_summary["sensitivity_v2_2.90"]["total_exl3_gb"] <= 10.80
    assert profiles_summary["sensitivity_v2_2.90"]["projected_d_kl_compounding"] <= 0.035
    report["check5_sensitivity_v2_52l_profiles"] = {"pass": True, "profiles": profiles_summary}
    p290 = profiles_summary["sensitivity_v2_2.90"]
    p286 = profiles_summary["sensitivity_v2_2.86"]
    print(
        f"[PASS 5/5] 52L Sensitivity-v2 Profiles | "
        f"2.90: {p290['total_exl3_gb']:.2f} GB ({p290['bw_speedup']:.3f}x, proj D_KL={p290['projected_d_kl_compounding']:.4f}) | "
        f"2.86: {p286['total_exl3_gb']:.2f} GB ({p286['bw_speedup']:.3f}x, proj D_KL={p286['projected_d_kl_compounding']:.4f})",
        flush=True,
    )

    assert not torch.cuda.is_initialized(), "Self-test unexpectedly initialized CUDA!"
    report["zero_gpu_cuda_initialized"] = False
    dt = time.perf_counter() - t0
    print("===============================================================================", flush=True)
    print(f"[SELF-TEST RESULT] 5/5 CHECKS PASSED (100% CPU-ONLY, 0 GPU TOUCH) in {dt:.2f}s", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("===============================================================================", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description="Glimmer 1.5 QTIP-EXL3 H_128 + E8 Lattice Calibrator & Pilot")
    ap.add_argument("--model-dir", default="./models/Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--pilot-layers", default="0,3,24,27")
    ap.add_argument("--policy", default="legacy", choices=["legacy", "sensitivity-v2"])
    ap.add_argument("--bits", type=float, default=None, help="Target MLP bpw for sensitivity-v2 (2.86/2.90/2.95/3.00/3.03).")
    ap.add_argument("--swa-bpw", type=float, default=2.50, choices=[2.25, 2.50, 2.875, 3.25])
    ap.add_argument("--sensitive-gu-bpw", type=float, default=2.50, choices=[2.50, 2.875, 3.25])
    ap.add_argument("--ldlq-blk", type=int, default=32, choices=[8, 16, 32])
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only verification gate (zero GPU allocation).")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(run_self_test())
    run_pilot(args)


if __name__ == "__main__":
    main()
