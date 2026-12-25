#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Offline GHF1 pack builder, verifier, and Skip-KV distiller for Glimmer-PHOTON.

Targets Meta Muse Glimmer 1.5 (`52L = 39 SWA-2048 + 13 Global NoPE`, H=6656,
Hkv=2, Hd=128, :8086 Superluminal ONLY, tier magic "ORBS" = 0x4F524253).

Binary format (`GHF1`, strictly matches `engines/glimmer/strata_glimmer_photon.cuh`):
  - 64-byte little-endian `Ghf1Header` with IEEE CRC32 over bytes [0..60)
  - 13 Global NoPE layer records, each containing:
      norm_w       [C, H]     float32
      pos_bias     [C, H]     float32
      conv_w       [4, H]     float32
      diff_w       [H]        float32
      coarse_alpha [C, 2]     float32
      w1           [SH, H]    float16
      w2           [SO, SH]   float16
  - Trailing 4-byte little-endian IEEE CRC32 over all payload bytes.

Calibration workflow (Pass A exact -> Pass B coarse -> Skip-KV distillation):
  1. Pass A (exact): capture post-L2 `hbar_l2 [N, 6656]` BF16 and pre-norm
     `exact_k[13], exact_v[13]` (`[N, 256]`) on diverse calibration text
     (Wikipedia + code + KEY=VAL synthetic needles).
  2. Pass B (coarse): run RMS-pooled `M_c = N / C` sweep through L3..L51 and
     capture `coarse_k[13], coarse_v[13]` (`[M_c, 256]`).
  3. Distill each global layer's Skip-KV MLP against residual targets
     `dK = exact_k - interp(coarse_k)`, `dV = exact_v - interp(coarse_v)` using
     MSE + cosine loss (`--train`, requires PyTorch).

Run `--self-test` to validate binary framing, CRC32 corruption rejection,
ORBS/hash fail-closed gates, and synthetic Skip-KV distillation end-to-end.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import stat
import struct
import sys
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _open_regular_ro(path: Path):
    """Open a regular file read-only without following symlinks or blocking on FIFOs."""
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, name, 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"cannot safely open regular file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {path}")
        return os.fdopen(fd, "rb"), st
    except BaseException:
        os.close(fd)
        raise

GHF1_MAGIC = b"GHF1"
GHF1_VERSION = 1
TIER_MAGIC_ORBS = 0x4F524253  # "ORBS" (:8086 Superluminal ONLY)

HIDDEN_SIZE = 6656
NUM_GLOBAL_LAYERS = 13
NUM_KV_HEADS = 2
HEAD_DIM = 128
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 256
SKIP_OUT_DIM = KV_DIM * 2         # 512 (dK | dV)
MAX_WIN_TOKENS = 8192
WIN_ALIGN = 64
MIN_TAIL_EXACT = 2048
MAX_SKIP_HIDDEN = 2048

HEADER_BODY_FMT = "<4sIIIQIIIIIIIHHHH"
HEADER_FMT = HEADER_BODY_FMT + "I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64, f"Ghf1Header must be 64B, got {HEADER_SIZE}"


@dataclass(frozen=True)
class Ghf1Header:
    tier_commit_hash: int
    compress_factor: int = 8
    skip_hidden_dim: int = 1024
    win_tokens: int = 8192
    tail_exact: int = 2048
    k_early_layers: int = 3
    hidden_size: int = HIDDEN_SIZE
    num_global_layers: int = NUM_GLOBAL_LAYERS
    num_kv_heads: int = NUM_KV_HEADS
    head_dim: int = HEAD_DIM
    skip_out_dim: int = SKIP_OUT_DIM
    tier_magic: int = TIER_MAGIC_ORBS
    version: int = GHF1_VERSION
    flags: int = 0
    reserved0: int = 0
    magic: bytes = GHF1_MAGIC

    def validate(self, expected_commit_hash: Optional[int] = None) -> None:
        if self.magic != GHF1_MAGIC:
            raise ValueError(f"bad GHF1 magic: {self.magic!r}")
        if self.version != GHF1_VERSION:
            raise ValueError(f"unsupported GHF1 version: {self.version}")
        if self.tier_magic != TIER_MAGIC_ORBS:
            raise ValueError(f"tier_magic != ORBS (0x{TIER_MAGIC_ORBS:08X}): 0x{self.tier_magic:08X}")
        if self.flags != 0 or self.reserved0 != 0:
            raise ValueError("non-zero flags or reserved0")
        if not (0 < self.tier_commit_hash < (1 << 64)):
            raise ValueError("tier_commit_hash must be in (0, 2^64)")
        if expected_commit_hash is not None and self.tier_commit_hash != expected_commit_hash:
            raise ValueError("tier_commit_hash mismatch")
        if self.hidden_size != HIDDEN_SIZE:
            raise ValueError(f"hidden_size != {HIDDEN_SIZE}")
        if self.num_global_layers != NUM_GLOBAL_LAYERS:
            raise ValueError(f"num_global_layers != {NUM_GLOBAL_LAYERS}")
        if self.num_kv_heads != NUM_KV_HEADS or self.head_dim != HEAD_DIM:
            raise ValueError("kv head geometry mismatch")
        if self.compress_factor not in (4, 8):
            raise ValueError("compress_factor must be 4 or 8")
        if not (1 <= self.skip_hidden_dim <= MAX_SKIP_HIDDEN):
            raise ValueError("skip_hidden_dim out of range")
        if self.skip_out_dim != SKIP_OUT_DIM:
            raise ValueError(f"skip_out_dim != {SKIP_OUT_DIM}")
        if not (WIN_ALIGN <= self.win_tokens <= MAX_WIN_TOKENS and self.win_tokens % WIN_ALIGN == 0):
            raise ValueError("win_tokens must be multiple of 64 in [64, 8192]")
        if not (0 <= self.tail_exact <= 0xFFFF) or self.tail_exact < MIN_TAIL_EXACT:
            raise ValueError("tail_exact must be in [2048, 65535]")
        if not (1 <= self.k_early_layers <= 3):
            raise ValueError("k_early_layers must be in [1, 3]")

    def pack(self) -> bytes:
        self.validate()
        body = struct.pack(
            HEADER_BODY_FMT,
            self.magic,
            self.version,
            self.tier_magic,
            self.flags,
            self.tier_commit_hash,
            self.hidden_size,
            self.num_global_layers,
            self.num_kv_heads,
            self.head_dim,
            self.compress_factor,
            self.skip_hidden_dim,
            self.skip_out_dim,
            self.win_tokens,
            self.tail_exact,
            self.k_early_layers,
            self.reserved0,
        )
        assert len(body) == 60
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack("<I", crc)

    @classmethod
    def unpack(cls, raw: bytes, expected_commit_hash: Optional[int] = None) -> "Ghf1Header":
        if len(raw) != HEADER_SIZE:
            raise ValueError(f"expected {HEADER_SIZE}B header, got {len(raw)}B")
        fields = struct.unpack(HEADER_FMT, raw)
        stored_crc = fields[-1]
        calc_crc = zlib.crc32(raw[:60]) & 0xFFFFFFFF
        if stored_crc != calc_crc:
            raise ValueError(f"header CRC32 mismatch: stored=0x{stored_crc:08X} calc=0x{calc_crc:08X}")
        hdr = cls(
            magic=fields[0],
            version=fields[1],
            tier_magic=fields[2],
            flags=fields[3],
            tier_commit_hash=fields[4],
            hidden_size=fields[5],
            num_global_layers=fields[6],
            num_kv_heads=fields[7],
            head_dim=fields[8],
            compress_factor=fields[9],
            skip_hidden_dim=fields[10],
            skip_out_dim=fields[11],
            win_tokens=fields[12],
            tail_exact=fields[13],
            k_early_layers=fields[14],
            reserved0=fields[15],
        )
        hdr.validate(expected_commit_hash=expected_commit_hash)
        return hdr


def layer_tensor_specs(C: int, H: int, SH: int, SO: int) -> List[Tuple[str, Tuple[int, ...], np.dtype]]:
    return [
        ("norm_w", (C, H), np.float32),
        ("pos_bias", (C, H), np.float32),
        ("conv_w", (4, H), np.float32),
        ("diff_w", (H,), np.float32),
        ("coarse_alpha", (C, 2), np.float32),
        ("w1", (SH, H), np.float16),
        ("w2", (SO, SH), np.float16),
    ]


def expected_payload_bytes(hdr: Ghf1Header) -> int:
    per_layer = sum(int(np.prod(shape)) * np.dtype(dt).itemsize
                    for _, shape, dt in layer_tensor_specs(
                        hdr.compress_factor, hdr.hidden_size, hdr.skip_hidden_dim, hdr.skip_out_dim))
    return hdr.num_global_layers * per_layer


def make_default_layer(C: int, H: int, SH: int, SO: int, rng: np.random.Generator, scale: float = 0.0) -> Dict[str, np.ndarray]:
    """Initialize a Skip-KV layer (`scale=0.0` yields identity pass-through over coarse interp)."""
    return {
        "norm_w": np.ones((C, H), dtype=np.float32),
        "pos_bias": np.zeros((C, H), dtype=np.float32),
        "conv_w": np.zeros((4, H), dtype=np.float32),
        "diff_w": np.zeros((H,), dtype=np.float32),
        "coarse_alpha": np.ones((C, 2), dtype=np.float32),
        "w1": (rng.standard_normal((SH, H)).astype(np.float32) * scale).astype(np.float16),
        "w2": (rng.standard_normal((SO, SH)).astype(np.float32) * scale).astype(np.float16),
    }


def write_ghf1(path: Path, hdr: Ghf1Header, layers: List[Dict[str, np.ndarray]]) -> int:
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refusing to write GHF1 through symlink: {path}")
    hdr.validate()
    if len(layers) != hdr.num_global_layers:
        raise ValueError(f"expected {hdr.num_global_layers} layers, got {len(layers)}")
    specs = layer_tensor_specs(hdr.compress_factor, hdr.hidden_size, hdr.skip_hidden_dim, hdr.skip_out_dim)
    header_bytes = hdr.pack()
    crc = 0
    total_pay = 0
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(header_bytes)
            for g, layer in enumerate(layers):
                for name, shape, dt in specs:
                    arr = np.ascontiguousarray(layer[name], dtype=np.dtype(dt).newbyteorder("<"))
                    if arr.shape != shape:
                        raise ValueError(f"layer {g} {name}: expected {shape}, got {arr.shape}")
                    if not np.all(np.isfinite(arr.astype(np.float32))):
                        raise ValueError(f"layer {g} {name}: non-finite values")
                    raw = arr.tobytes()
                    f.write(raw)
                    crc = zlib.crc32(raw, crc)
                    total_pay += len(raw)
            f.write(struct.pack("<I", crc & 0xFFFFFFFF))
            f.flush()
            os.fsync(f.fileno())
        assert total_pay == expected_payload_bytes(hdr)
        if path.is_symlink():
            raise ValueError(f"refusing to replace symlink target: {path}")
        os.replace(tmp_path, path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return HEADER_SIZE + total_pay + 4


def verify_ghf1(path: Path, expected_commit_hash: Optional[int] = None) -> Tuple[Ghf1Header, int]:
    f, st = _open_regular_ro(Path(path))
    with f:
        raw_size = st.st_size
        if raw_size < HEADER_SIZE + 4:
            raise ValueError("GHF1 file too short")
        hdr_raw = f.read(HEADER_SIZE)
        if len(hdr_raw) != HEADER_SIZE:
            raise ValueError("unexpected EOF in GHF1 header")
        hdr = Ghf1Header.unpack(hdr_raw, expected_commit_hash=expected_commit_hash)
        exp_pay = expected_payload_bytes(hdr)
        if raw_size != HEADER_SIZE + exp_pay + 4:
            raise ValueError(f"payload size mismatch: file={raw_size} expected={HEADER_SIZE + exp_pay + 4}")
        specs = layer_tensor_specs(
            hdr.compress_factor, hdr.hidden_size, hdr.skip_hidden_dim, hdr.skip_out_dim
        )
        crc = 0
        nonfinite_err: Optional[str] = None
        for g in range(hdr.num_global_layers):
            for name, shape, dt in specs:
                nbytes = int(np.prod(shape)) * np.dtype(dt).itemsize
                buf = f.read(nbytes)
                if len(buf) != nbytes:
                    raise ValueError(f"unexpected EOF in GHF1 layer {g} {name}")
                crc = zlib.crc32(buf, crc)
                if nonfinite_err is None:
                    arr = np.frombuffer(buf, dtype=np.dtype(dt).newbyteorder("<"))
                    if not np.all(np.isfinite(arr)):
                        nonfinite_err = f"GHF1 layer {g} {name} contains non-finite values"
        crc_bytes = f.read(4)
        if len(crc_bytes) != 4:
            raise ValueError("unexpected EOF reading trailing GHF1 payload CRC32")
        stored_crc = struct.unpack("<I", crc_bytes)[0]
        if (crc & 0xFFFFFFFF) != stored_crc:
            raise ValueError(f"payload CRC32 mismatch: stored=0x{stored_crc:08X} calc=0x{crc & 0xFFFFFFFF:08X}")
        if nonfinite_err is not None:
            raise ValueError(nonfinite_err)
    return hdr, raw_size


def causal_left_interp_np(coarse_kv: np.ndarray, C: int, alpha: np.ndarray) -> np.ndarray:
    """Reference numpy mirror of `k_glimmer_photon_skip_kv_interp_bf16`."""
    M_c, D = coarse_kv.shape
    N = M_c * C
    idx = np.arange(N)
    m = idx // C
    m_prev = np.maximum(m - 1, 0)
    r = idx % C
    a = alpha[r, None]  # [N, 1]
    return (1.0 - a) * coarse_kv[m_prev] + a * coarse_kv[m]


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Zero-dependency BF16 (stored as little-endian uint16) -> float32 conversion."""
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 (uint16 bit pattern)."""
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def to_f32_slice(arr: np.ndarray, dtype_tag: str) -> np.ndarray:
    if dtype_tag == "bf16":
        return bf16_u16_to_f32(arr)
    return np.asarray(arr, dtype=np.float32)


def load_taps_dir(taps_dir: Path) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Open raw binary teacher-tap directory emitted by `glimmer_wave12_calibrate_photon_taps`."""
    meta_path = taps_dir / "meta.json"
    f_meta, _ = _open_regular_ro(meta_path)
    with f_meta:
        meta = json.loads(f_meta.read().decode("utf-8"))
    dtype_tag = meta["dtype"]
    if dtype_tag not in ("bf16", "fp16"):
        raise ValueError(f"unsupported taps dtype: {dtype_tag}")
    dt = np.dtype("<u2") if dtype_tag == "bf16" else np.dtype("<f2")
    N = int(meta["n_tokens"])
    N_c = int(meta["n_coarse"])
    C = int(meta["compress_factor"])
    H = int(meta["hidden_size"])
    G = int(meta["num_global_layers"])
    KVD = int(meta["kv_dim"])
    if N <= 0 or N_c <= 0 or H <= 0 or N != N_c * C:
        raise ValueError(f"invalid taps geometry: N={N} N_c={N_c} C={C} H={H}")
    if G != NUM_GLOBAL_LAYERS or KVD != KV_DIM:
        raise ValueError(f"taps global/kv mismatch: G={G} KVD={KVD}")

    def open_mm(name: str, shape: Tuple[int, ...]) -> np.ndarray:
        p = taps_dir / name
        exp_b = int(np.prod(shape)) * dt.itemsize
        f_bin, st_bin = _open_regular_ro(p)
        with f_bin:
            got_b = st_bin.st_size
            if got_b != exp_b:
                raise ValueError(f"{p}: size {got_b} != expected {exp_b}")
            mm = mmap.mmap(f_bin.fileno(), exp_b, access=mmap.ACCESS_READ)
        return np.frombuffer(mm, dtype=dt).reshape(shape)

    hbar = open_mm("hbar_l2.bin", (N, H))
    ek = open_mm("exact_k.bin", (G, N, KVD))
    ev = open_mm("exact_v.bin", (G, N, KVD))
    ck = open_mm("coarse_k.bin", (G, N_c, KVD))
    cv = open_mm("coarse_v.bin", (G, N_c, KVD))
    return meta, hbar, ek, ev, ck, cv


def distill_skip_layer_torch(
    hbar: np.ndarray,
    exact_k: np.ndarray,
    exact_v: np.ndarray,
    coarse_k: np.ndarray,
    coarse_v: np.ndarray,
    C: int,
    SH: int,
    steps: int = 200,
    lr: float = 2e-3,
    device: str = "cpu",
    dtype_tag: str = "f32",
    batch_tokens: int = 4096,
    win_tokens: Optional[int] = None,
) -> Tuple[Dict[str, np.ndarray], float, float]:
    """Train one global layer's Skip-KV MLP using mini-batch MSE + cosine residual loss.

    Handles both in-memory float arrays and large memmapped BF16/FP16 `.bin` taps
    with exact 4-tap causal conv history and `win_tokens` (`win_tokens // C`) boundary resets
    matching the runtime kernels in `strata_glimmer_photon.cuh`.
    """
    import torch
    import torch.nn.functional as F

    H = int(hbar.shape[1])
    SO = int(exact_k.shape[1] + exact_v.shape[1])
    N = int(hbar.shape[0])
    assert N % C == 0
    eff_win = N if (win_tokens is None or win_tokens <= 0) else int(win_tokens)
    if eff_win % C != 0:
        raise ValueError(f"win_tokens ({eff_win}) must be divisible by C ({C})")
    mc_win = eff_win // C
    bsz = max(C, (int(batch_tokens) // C) * C)
    if bsz > N:
        bsz = N

    norm_w = torch.nn.Parameter(torch.ones(C, H, device=device))
    pos_bias = torch.nn.Parameter(torch.zeros(C, H, device=device))
    conv_w = torch.nn.Parameter(torch.zeros(4, H, device=device))
    diff_w = torch.nn.Parameter(torch.zeros(H, device=device))
    coarse_alpha = torch.nn.Parameter(torch.ones(C, 2, device=device))
    w1 = torch.nn.Parameter(torch.randn(SH, H, device=device) * (1.0 / math.sqrt(H)))
    w2 = torch.nn.Parameter(torch.zeros(SO, SH, device=device))

    opt = torch.optim.AdamW([norm_w, pos_bias, conv_w, diff_w, coarse_alpha, w1, w2], lr=lr)
    loss_start = 0.0
    loss_end = 0.0
    n_starts = max(1, (N + bsz - 1) // bsz)
    full_resident = (bsz == N)

    if full_resident:
        h_all = torch.from_numpy(to_f32_slice(hbar, dtype_tag)).to(device)
        ek_all = torch.from_numpy(to_f32_slice(exact_k, dtype_tag)).to(device)
        ev_all = torch.from_numpy(to_f32_slice(exact_v, dtype_tag)).to(device)
        ck_all = torch.from_numpy(to_f32_slice(coarse_k, dtype_tag)).to(device)
        cv_all = torch.from_numpy(to_f32_slice(coarse_v, dtype_tag)).to(device)

    for step in range(steps):
        b0 = 0 if full_resident else ((step * bsz) % (n_starts * bsz))
        if b0 + bsz > N:
            b0 = N - bsz
        b1 = b0 + bsz

        if full_resident:
            h_t, ek_t, ev_t = h_all, ek_all, ev_all
            idx = torch.arange(N, device=device)
            win_base = (idx // eff_win) * eff_win
            m = idx // C
            m_win_base = (m // mc_win) * mc_win
            m_prev = torch.maximum(m - 1, m_win_base)
            r = idx % C
            hm1 = h_t[torch.maximum(idx - 1, win_base)]
            hm2 = h_t[torch.maximum(idx - 2, win_base)]
            hm3 = h_t[torch.maximum(idx - 3, win_base)]
            ck_prev_t = ck_all[m_prev]
            ck_cur_t = ck_all[m]
            cv_prev_t = cv_all[m_prev]
            cv_cur_t = cv_all[m]
        else:
            # Fetch 3-token causal prefix and reset causal taps / m_prev at win_tokens boundaries.
            p0 = max(0, b0 - 3)
            h_pad = to_f32_slice(hbar[p0:b1], dtype_tag)
            if b0 < 3:
                pad_n = 3 - b0
                h_pad = np.concatenate([np.repeat(h_pad[:1], pad_n, axis=0), h_pad], axis=0)
            h_pad_t = torch.from_numpy(h_pad).to(device)
            h_t = h_pad_t[3:]
            g_idx = torch.arange(b0, b1, device=device)
            win_base = (g_idx // eff_win) * eff_win
            hm1 = h_pad_t[torch.maximum(g_idx - 1, win_base) - b0 + 3]
            hm2 = h_pad_t[torch.maximum(g_idx - 2, win_base) - b0 + 3]
            hm3 = h_pad_t[torch.maximum(g_idx - 3, win_base) - b0 + 3]
            ek_t = torch.from_numpy(to_f32_slice(exact_k[b0:b1], dtype_tag)).to(device)
            ev_t = torch.from_numpy(to_f32_slice(exact_v[b0:b1], dtype_tag)).to(device)
            mc0 = b0 // C
            mc1 = b1 // C
            cp0 = max(0, mc0 - 1)
            ck_sl = torch.from_numpy(to_f32_slice(coarse_k[cp0:mc1], dtype_tag)).to(device)
            cv_sl = torch.from_numpy(to_f32_slice(coarse_v[cp0:mc1], dtype_tag)).to(device)
            m_glob = g_idx // C
            m_win_base = (m_glob // mc_win) * mc_win
            m_prev_glob = torch.maximum(m_glob - 1, m_win_base)
            m_rel = m_glob - cp0
            m_prev_rel = m_prev_glob - cp0
            r = g_idx % C
            ck_prev_t = ck_sl[m_prev_rel]
            ck_cur_t = ck_sl[m_rel]
            cv_prev_t = cv_sl[m_prev_rel]
            cv_cur_t = cv_sl[m_rel]

        cmean = h_t.view(bsz // C, C, H).mean(dim=1, keepdim=True).expand(bsz // C, C, H).reshape(bsz, H)
        diff = h_t - cmean

        opt.zero_grad()
        cv = conv_w[0] * hm3 + conv_w[1] * hm2 + conv_w[2] * hm1 + conv_w[3] * h_t
        u = h_t + diff_w * diff + cv
        inv = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        x = u * inv * norm_w[r] + pos_bias[r]
        mid = F.silu(x @ w1.t())
        out = mid @ w2.t()
        ak = coarse_alpha[r, 0:1]
        av = coarse_alpha[r, 1:2]
        pk = (1.0 - ak) * ck_prev_t + ak * ck_cur_t + out[:, :KV_DIM]
        pv = (1.0 - av) * cv_prev_t + av * cv_cur_t + out[:, KV_DIM:]
        mse = F.mse_loss(pk, ek_t) + F.mse_loss(pv, ev_t)
        cos = (1.0 - F.cosine_similarity(pk, ek_t, dim=-1)).mean() + (
            1.0 - F.cosine_similarity(pv, ev_t, dim=-1)
        ).mean()
        loss = mse + 0.1 * cos
        loss.backward()
        opt.step()
        val = float(loss.detach().cpu().item())
        if step == 0:
            loss_start = val
        loss_end = val

    weights = {
        "norm_w": norm_w.detach().cpu().numpy().astype(np.float32),
        "pos_bias": pos_bias.detach().cpu().numpy().astype(np.float32),
        "conv_w": conv_w.detach().cpu().numpy().astype(np.float32),
        "diff_w": diff_w.detach().cpu().numpy().astype(np.float32),
        "coarse_alpha": coarse_alpha.detach().cpu().numpy().astype(np.float32),
        "w1": w1.detach().cpu().numpy().astype(np.float16),
        "w2": w2.detach().cpu().numpy().astype(np.float16),
    }
    return weights, loss_start, loss_end


def run_self_test() -> int:
    rng = np.random.default_rng(42)
    commit_hash = 0x51A7A80861234567
    hdr = Ghf1Header(tier_commit_hash=commit_hash, compress_factor=8, skip_hidden_dim=1024)
    exp_bytes = expected_payload_bytes(hdr)
    print(f"[self-test] GHF1 C=8 SH=1024 SO=512 13L payload = {exp_bytes / (1024 * 1024):.2f} MiB (+68B framing)")

    # 1. Fail-closed header checks (bad magic, out-of-range hash, bad tail_exact, unaligned win, bad k_early)
    bad_cases = [
        ("bad_tier_magic", Ghf1Header(tier_commit_hash=commit_hash, tier_magic=0x4F524235)),
        ("zero_hash", Ghf1Header(tier_commit_hash=0)),
        ("overflow_hash", Ghf1Header(tier_commit_hash=(1 << 64))),
        ("small_tail", Ghf1Header(tier_commit_hash=commit_hash, tail_exact=1024)),
        ("overflow_tail", Ghf1Header(tier_commit_hash=commit_hash, tail_exact=0x10000)),
        ("unaligned_win", Ghf1Header(tier_commit_hash=commit_hash, win_tokens=8160)),
        ("bad_k_early", Ghf1Header(tier_commit_hash=commit_hash, k_early_layers=4)),
    ]
    for name, bh in bad_cases:
        try:
            bh.validate()
        except ValueError:
            continue
        raise AssertionError(f"expected validation failure for {name}")

    # 2. Full 13L GHF1 write + verify + corrupt-header/payload/hash rejection
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_glimmer_c8.ghf1"
        layers = [make_default_layer(8, HIDDEN_SIZE, 1024, SKIP_OUT_DIM, rng, scale=0.0)
                  for _ in range(NUM_GLOBAL_LAYERS)]
        written = write_ghf1(p, hdr, layers)
        assert written == HEADER_SIZE + exp_bytes + 4
        parsed, fsz = verify_ghf1(p, expected_commit_hash=commit_hash)
        assert fsz == written and parsed.tier_magic == TIER_MAGIC_ORBS

        # Hash mismatch must fail closed
        try:
            verify_ghf1(p, expected_commit_hash=commit_hash ^ 1)
            raise AssertionError("expected commit hash mismatch rejection")
        except ValueError:
            pass

        # Single-bit header corruption must fail CRC32
        raw = bytearray(p.read_bytes())
        raw[10] ^= 0x01
        p_bad_hdr = Path(td) / "bad_hdr.ghf1"
        p_bad_hdr.write_bytes(raw)
        try:
            verify_ghf1(p_bad_hdr, expected_commit_hash=commit_hash)
            raise AssertionError("expected header CRC32 rejection")
        except ValueError:
            pass

        # Single-bit payload corruption must fail CRC32
        raw2 = bytearray(p.read_bytes())
        raw2[HEADER_SIZE + 123] ^= 0x80
        p_bad_pay = Path(td) / "bad_pay.ghf1"
        p_bad_pay.write_bytes(raw2)
        try:
            verify_ghf1(p_bad_pay, expected_commit_hash=commit_hash)
            raise AssertionError("expected payload CRC32 rejection")
        except ValueError:
            pass

        # Symlink target must be rejected fail-closed in BOTH write_ghf1 and verify_ghf1
        p_link = Path(td) / "link_out.ghf1"
        p_link.symlink_to(p)
        try:
            write_ghf1(p_link, hdr, layers)
            raise AssertionError("expected symlink target rejection in write_ghf1")
        except ValueError:
            pass
        assert not list(Path(td).glob(".*.tmp")), "unexpected leaked temp file after write_ghf1 error"
        try:
            verify_ghf1(p_link, expected_commit_hash=commit_hash)
            raise AssertionError("expected symlink rejection in verify_ghf1")
        except ValueError:
            pass

        # NaN/Inf in FP32 and FP16 weights must be rejected by verify_ghf1 EVEN WITH valid payload CRC32!
        def write_poisoned_with_valid_crc(out_path: Path, byte_offset: int, patch: bytes) -> None:
            buf = bytearray(p.read_bytes())
            buf[HEADER_SIZE + byte_offset:HEADER_SIZE + byte_offset + len(patch)] = patch
            new_crc = zlib.crc32(buf[HEADER_SIZE:-4]) & 0xFFFFFFFF
            buf[-4:] = struct.pack("<I", new_crc)
            out_path.write_bytes(buf)

        # Offset 0 is layer 0 norm_w[0] (FP32)
        p_nan_f32 = Path(td) / "nan_f32.ghf1"
        write_poisoned_with_valid_crc(p_nan_f32, 0, struct.pack("<f", float("nan")))
        try:
            verify_ghf1(p_nan_f32, expected_commit_hash=commit_hash)
            raise AssertionError("expected FP32 NaN rejection in verify_ghf1")
        except ValueError:
            pass

        p_inf_f32 = Path(td) / "inf_f32.ghf1"
        write_poisoned_with_valid_crc(p_inf_f32, 0, struct.pack("<f", float("inf")))
        try:
            verify_ghf1(p_inf_f32, expected_commit_hash=commit_hash)
            raise AssertionError("expected FP32 Inf rejection in verify_ghf1")
        except ValueError:
            pass

        # Layer 0 w1 starts right after all FP32 parameters in layer 0
        f32_layer_bytes = (2 * hdr.compress_factor * HIDDEN_SIZE + 5 * HIDDEN_SIZE + 2 * hdr.compress_factor) * 4
        p_nan_f16 = Path(td) / "nan_f16.ghf1"
        write_poisoned_with_valid_crc(p_nan_f16, f32_layer_bytes, struct.pack("<H", 0x7E00))
        try:
            verify_ghf1(p_nan_f16, expected_commit_hash=commit_hash)
            raise AssertionError("expected FP16 NaN rejection in verify_ghf1")
        except ValueError:
            pass

        p_inf_f16 = Path(td) / "inf_f16.ghf1"
        write_poisoned_with_valid_crc(p_inf_f16, f32_layer_bytes, struct.pack("<H", 0xFC00))
        try:
            verify_ghf1(p_inf_f16, expected_commit_hash=commit_hash)
            raise AssertionError("expected FP16 -Inf rejection in verify_ghf1")
        except ValueError:
            pass

    # 3. Synthetic Skip-KV distillation sanity check (ridge fallback if torch absent)
    N, C, H_s, SH_s = 64, 8, 64, 32
    M_c = N // C
    hbar = rng.standard_normal((N, H_s)).astype(np.float32)
    ck = rng.standard_normal((M_c, KV_DIM)).astype(np.float32)
    cv = rng.standard_normal((M_c, KV_DIM)).astype(np.float32)
    proj = rng.standard_normal((H_s, SKIP_OUT_DIM)).astype(np.float32) * 0.2
    alpha1 = np.ones((C, 2), dtype=np.float32)
    base_k = causal_left_interp_np(ck, C, alpha1[:, 0])
    base_v = causal_left_interp_np(cv, C, alpha1[:, 1])
    delta = (hbar.astype(np.float64) @ proj.astype(np.float64)).astype(np.float32)
    ek = base_k + delta[:, :KV_DIM]
    ev = base_v + delta[:, KV_DIM:]

    # Verify --taps-dir BF16 memmap round-trip (exact wire format emitted by C ABI)
    with tempfile.TemporaryDirectory() as tdir:
        td_p = Path(tdir)
        meta = {
            "format": "ghf1_taps_v1",
            "dtype": "bf16",
            "n_tokens": N,
            "n_coarse": M_c,
            "compress_factor": C,
            "win_tokens": N,
            "k_early_layers": 3,
            "hidden_size": H_s,
            "num_global_layers": NUM_GLOBAL_LAYERS,
            "kv_dim": KV_DIM,
        }
        (td_p / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        f32_to_bf16_u16(hbar).astype("<u2").tofile(td_p / "hbar_l2.bin")
        f32_to_bf16_u16(np.repeat(ek[None, ...], NUM_GLOBAL_LAYERS, axis=0)).astype("<u2").tofile(td_p / "exact_k.bin")
        f32_to_bf16_u16(np.repeat(ev[None, ...], NUM_GLOBAL_LAYERS, axis=0)).astype("<u2").tofile(td_p / "exact_v.bin")
        f32_to_bf16_u16(np.repeat(ck[None, ...], NUM_GLOBAL_LAYERS, axis=0)).astype("<u2").tofile(td_p / "coarse_k.bin")
        f32_to_bf16_u16(np.repeat(cv[None, ...], NUM_GLOBAL_LAYERS, axis=0)).astype("<u2").tofile(td_p / "coarse_v.bin")
        loaded_meta, mm_h, mm_ek, mm_ev, mm_ck, mm_cv = load_taps_dir(td_p)
        assert loaded_meta["dtype"] == "bf16" and mm_h.shape == (N, H_s)
        h_rt = to_f32_slice(mm_h, "bf16")
        assert np.max(np.abs(h_rt - hbar)) < 0.05

        try:
            import torch
            torch.manual_seed(42)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            _, l0, l1 = distill_skip_layer_torch(
                mm_h, mm_ek[0], mm_ev[0], mm_ck[0], mm_cv[0],
                C, SH_s, steps=120, lr=1e-2, device=dev, dtype_tag="bf16",
                batch_tokens=32, win_tokens=32,
            )
            assert l1 < l0 * 0.25, f"expected >=4x loss drop, got {l0:.4f} -> {l1:.4f}"
            print(f"[self-test] torch ({dev}) mini-batch taps-dir Skip-KV loss: {l0:.4f} -> {l1:.4f}")
        except ImportError:
            target = np.concatenate([
                to_f32_slice(mm_ek[0], "bf16") - causal_left_interp_np(to_f32_slice(mm_ck[0], "bf16"), C, alpha1[:, 0]),
                to_f32_slice(mm_ev[0], "bf16") - causal_left_interp_np(to_f32_slice(mm_cv[0], "bf16"), C, alpha1[:, 1]),
            ], axis=1).astype(np.float64)
            w_ls, _, _, _ = np.linalg.lstsq(h_rt.astype(np.float64), target, rcond=None)
            mse0 = float(np.mean(target ** 2))
            mse1 = float(np.mean((h_rt.astype(np.float64) @ w_ls - target) ** 2))
            assert mse1 < mse0 * 1e-4, f"unexpected residual mse {mse0:.6f} -> {mse1:.6f}"
            print(f"[self-test] numpy ridge taps-dir Skip-KV check (torch absent): {mse0:.4f} -> {mse1:.6f}")

    print("[self-test] PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/verify Glimmer-PHOTON GHF1 packs")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test")
    ap.add_argument("--verify", type=Path, help="Verify an existing .ghf1 file")
    ap.add_argument("--emit-zero-init", type=Path, help="Write a zero-delta identity-init .ghf1 pack")
    ap.add_argument("--taps-npz", type=Path, help="Pass A/B calibration taps (.npz) for --train")
    ap.add_argument("--taps-dir", type=Path, help="Raw BF16/FP16 taps dir emitted by glimmer_wave12_calibrate_photon_taps")
    ap.add_argument("--batch-tokens", type=int, default=4096, help="Mini-batch token count for GPU distillation")
    ap.add_argument("--train", type=Path, help="Train and write a distilled .ghf1 pack (requires torch)")
    ap.add_argument("--commit-hash", type=lambda s: int(s, 0), default=0, help="Non-zero :8086 tier_commit_hash")
    ap.add_argument("--compress", type=int, choices=(4, 8), default=8)
    ap.add_argument("--skip-hidden", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.verify is not None:
        exp_h = args.commit_hash if args.commit_hash != 0 else None
        hdr, fsz = verify_ghf1(args.verify, expected_commit_hash=exp_h)
        print(f"OK: {args.verify} ({fsz} B) C={hdr.compress_factor} SH={hdr.skip_hidden_dim} "
              f"win={hdr.win_tokens} tail_exact={hdr.tail_exact} hash=0x{hdr.tier_commit_hash:016X}")
        return 0
    if args.emit_zero_init is not None:
        if args.commit_hash == 0:
            raise SystemExit("ERROR: --commit-hash must be non-zero")
        rng = np.random.default_rng(0)
        hdr = Ghf1Header(
            tier_commit_hash=args.commit_hash,
            compress_factor=args.compress,
            skip_hidden_dim=args.skip_hidden,
        )
        layers = [make_default_layer(args.compress, HIDDEN_SIZE, args.skip_hidden, SKIP_OUT_DIM, rng, scale=0.0)
                  for _ in range(NUM_GLOBAL_LAYERS)]
        n = write_ghf1(args.emit_zero_init, hdr, layers)
        print(f"Wrote identity-init GHF1: {args.emit_zero_init} ({n} B)")
        return 0
    if args.train is not None:
        if (args.taps_npz is None and args.taps_dir is None) or args.commit_hash == 0:
            raise SystemExit("ERROR: --train requires (--taps-dir or --taps-npz) and non-zero --commit-hash")
        if args.steps <= 0:
            raise SystemExit(f"ERROR: --steps must be > 0, got {args.steps}")
        if not (1 <= args.skip_hidden <= MAX_SKIP_HIDDEN):
            raise SystemExit(f"ERROR: --skip-hidden must be in [1, {MAX_SKIP_HIDDEN}], got {args.skip_hidden}")
        if args.train.is_symlink():
            raise SystemExit(f"ERROR: refusing to write GHF1 through symlink: {args.train}")
        if args.taps_dir is not None:
            meta, hbar, ek_all, ev_all, ck_all, cv_all = load_taps_dir(args.taps_dir)
            dtype_tag = str(meta["dtype"])
            compress = int(meta["compress_factor"])
            win_tokens = int(meta["win_tokens"])
            k_early = int(meta["k_early_layers"])
        else:
            f_npz, _ = _open_regular_ro(args.taps_npz)
            with f_npz:
                with np.load(f_npz, allow_pickle=False) as data:
                    hbar = data["hbar_l2"]
                    ek_all = data["exact_k"]
                    ev_all = data["exact_v"]
                    ck_all = data["coarse_k"]
                    cv_all = data["coarse_v"]
            dtype_tag = "f32"
            compress = args.compress
            win_tokens = 8192
            k_early = 3
        if compress not in (4, 8):
            raise SystemExit(f"ERROR: compress_factor must be 4 or 8, got {compress}")
        if hbar.ndim != 2 or int(hbar.shape[1]) != HIDDEN_SIZE:
            raise SystemExit(f"ERROR: hbar_l2 hidden size must be {HIDDEN_SIZE}, got shape {hbar.shape}")
        N = int(hbar.shape[0])
        if N <= 0 or (N % compress) != 0:
            raise SystemExit(f"ERROR: hbar_l2 token count {N} must be positive multiple of {compress}")
        exp_exact_shape = (NUM_GLOBAL_LAYERS, N, KV_DIM)
        exp_coarse_shape = (NUM_GLOBAL_LAYERS, N // compress, KV_DIM)
        if ek_all.shape != exp_exact_shape or ev_all.shape != exp_exact_shape:
            raise SystemExit(
                f"ERROR: exact_k/exact_v must have shape {exp_exact_shape}, "
                f"got exact_k={ek_all.shape} exact_v={ev_all.shape}"
            )
        if ck_all.shape != exp_coarse_shape or cv_all.shape != exp_coarse_shape:
            raise SystemExit(
                f"ERROR: coarse_k/coarse_v must have shape {exp_coarse_shape}, "
                f"got coarse_k={ck_all.shape} coarse_v={cv_all.shape}"
            )
        hdr = Ghf1Header(
            tier_commit_hash=args.commit_hash,
            compress_factor=compress,
            skip_hidden_dim=args.skip_hidden,
            win_tokens=win_tokens,
            k_early_layers=k_early,
        )
        hdr.validate()
        layers = []
        for g in range(NUM_GLOBAL_LAYERS):
            lw, l0, l1 = distill_skip_layer_torch(
                hbar, ek_all[g], ev_all[g], ck_all[g], cv_all[g],
                compress, args.skip_hidden, steps=args.steps, lr=args.lr,
                device=args.device, dtype_tag=dtype_tag,
                batch_tokens=args.batch_tokens, win_tokens=win_tokens,
            )
            print(f"[train] global_layer={g:02d} loss {l0:.4f} -> {l1:.4f}")
            layers.append(lw)
        n = write_ghf1(args.train, hdr, layers)
        print(f"Wrote distilled GHF1: {args.train} ({n} B)")
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
