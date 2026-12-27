#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Standalone multithreaded packer for Qwen3.8-Flash-Next NVFP4 -> .neutr_nvfp4_cache.

Produces `<cache_dir>/{body.bin, ple.bin, manifest.json}` matching the exact schema
parsed by `zig/src/nvfp4_loader.zig` and consumed by `engines/qwen/strata_qwen38_flash.cu`.

Supported public Hugging Face sources:
  1. `Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata` (or
     `Maximilian228/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Strata`) via `--from-strata-pack`
     (auto-detected when `pack/experts.bin` and `pack/native_experts.txt` exist).
     Performs a lossless vectorized `block_nvfp4` -> 16B-aligned `GGML_NVFP4` bit repack
     with zero re-quantization of the 48x512 routed experts, splits Q2_0 MTP experts,
     passes dense Q8_0/BF16/F32/F16 GGUF tensors straight through, and converts
     `ple-fp8.gguf` (F8_E4M3) -> `ple.bin` (`GGML_NVFP4`, 96 B/row for `--ple-io nvme`).
  2. `nvidia/Qwen3.8-Flash-Next-NVFP4` (ModelOpt safetensors `model-00001..10.safetensors`
     plus `model-fp8-mtp-ple.safetensors` or pre-converted `ple_nvfp4/index.json`).
     Applies zero-centered RMSNorm `+1.0` (except `linear_attn.norm.weight`), GDN
     `(Hk, G) -> (G, Hk)` head permutation, ModelOpt NVFP4 -> 16B-aligned `GGML_NVFP4`
     expert packing, FP8 block-128 MTP expert conversion, and FP8 PLE -> `ple.bin`
     (`GGML_NVFP4`, 96 B/row for `--ple-io nvme`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

import numpy as np

# Canonical GGML type IDs -> (name, block_elements, type_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("F8_E4M3", 1, 1),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 16, 9),
    42: ("Q2_0", 64, 18),
}

GGML_NAME_TO_ID: dict[str, int] = {v[0]: k for k, v in GGML_TYPES.items()}
_STR_DTYPE_TO_GGML: dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q8_0": 8,
    "bf16": 30,
    "nvfp4": 40,
    "q2_0": 42,
}

_E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# Exact round-to-nearest midpoints between E2M1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6].
# Tie-breaking matches np.argmin(|x - LUT|) (prefers lower magnitude on exact midpoint).
_E2M1_THRESH = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sign * (mant * (2.0 ** -9))
        else:
            lut[b] = sign * (1.0 + mant * 0.125) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def nvfp4_row_layout(cols: int) -> tuple[int, int, int]:
    """Return (scale_off, s2_off, row_bytes) for a 16-byte-aligned GGML_NVFP4 row.

    Verified sizes:
      cols=2560 -> (1280, 1440, 1456)
      cols=640  -> (320,  360,  368)
      cols=160  -> (80,   92,   96)
    """
    if cols <= 0 or (cols % 16) != 0:
        raise ValueError(f"NVFP4 cols={cols} must be positive and divisible by 16")
    scale_off = cols >> 1
    s2_off = (scale_off + (cols >> 4) + 3) & ~3
    row_bytes = (s2_off + 4 + 15) & ~15
    return scale_off, s2_off, row_bytes


def ggml_row_bytes(qtype: int, cols: int) -> int:
    if qtype == 40:
        return nvfp4_row_layout(cols)[2]
    _, bs, tb = GGML_TYPES[qtype]
    if (cols % bs) != 0:
        raise ValueError(f"cols={cols} not divisible by block_size={bs} for qtype={qtype}")
    return (cols // bs) * tb


def _f32_to_fp8_e4m3_u8_vec(x: np.ndarray) -> np.ndarray:
    """Vectorized positive/signed FP32 -> F8_E4M3FN uint8 encoder (no inf, max 448.0)."""
    xf = np.asarray(x, dtype=np.float32)
    sign = np.where(xf < 0.0, np.uint8(0x80), np.uint8(0))
    ax = np.where(np.isfinite(xf), np.minimum(np.abs(xf), np.float32(448.0)), np.float32(0.0))

    out = np.zeros(ax.shape, dtype=np.uint8)
    # Subnormal range: (0, 2^-6)
    sub_mask = (ax > 0.0) & (ax < np.float32(2.0 ** -6))
    if np.any(sub_mask):
        m_sub = np.rint(ax[sub_mask] * np.float32(512.0)).astype(np.int32)
        out[sub_mask] = np.minimum(m_sub, 8).astype(np.uint8)

    # Normal range: [2^-6, 448.0] using IEEE-754 float32 exponent/mantissa extraction.
    norm_mask = ax >= np.float32(2.0 ** -6)
    if np.any(norm_mask):
        bits = ax[norm_mask].view(np.uint32)
        exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 127
        mant_f = (bits & np.uint32(0x007FFFFF)).astype(np.float32) * np.float32(8.0 / float(1 << 23))
        m_norm = np.rint(mant_f).astype(np.int32)
        carry = m_norm >= 8
        m_norm = np.where(carry, 0, m_norm)
        exp = exp + carry.astype(np.int32)
        e_bias = exp + 7
        sat = e_bias >= 15
        code = np.where(
            sat,
            (15 << 3) | 6,
            (e_bias << 3) | m_norm,
        )
        out[norm_mask] = code.astype(np.uint8)

    out = np.where(ax == 0.0, np.uint8(0), out | sign)
    return out


def _pack_modelopt_nvfp4_rows(q_u8: np.ndarray, sc_u8: np.ndarray, s2_val: float) -> tuple[np.ndarray, int]:
    """Pack ModelOpt W4A16_NVFP4 (q_u8 [R, C//2], sc_u8 [R, C//16], scalar s2) into GGML_NVFP4."""
    rows, half_cols = q_u8.shape
    cols = half_cols * 2
    sc_off, s2_off, rb = nvfp4_row_layout(cols)
    out = np.zeros((rows, rb), dtype=np.uint8)
    out[:, :half_cols] = q_u8
    out[:, sc_off : sc_off + (cols >> 4)] = sc_u8
    s2_bytes = np.frombuffer(struct.pack("<f", float(s2_val)), dtype=np.uint8)
    out[:, s2_off : s2_off + 4] = s2_bytes
    return out, rb


def _repack_ggml_block_nvfp4_rows(raw_u8: np.ndarray, cols: int, s2_val: float) -> tuple[np.ndarray, int]:
    """Losslessly repack Strata/ggml block_nvfp4 (64 elems = 36 B: d[4], qs[32]) to GGML_NVFP4.

    In ggml `block_nvfp4`, byte j (0..7) of each 16-elem sub-block packs element j in low nibble
    and element j+8 in high nibble. In NeuTR `GGML_NVFP4`, byte j packs element 2*j in low nibble
    and element 2*j+1 in high nibble. Pure vectorized bit repack: zero dequant or requant.
    """
    if (cols % 64) != 0:
        raise ValueError(f"block_nvfp4 cols={cols} must be divisible by 64")
    nb = cols // 64
    row_in = nb * 36
    rows = raw_u8.shape[0]
    b = raw_u8.reshape(rows, nb, 36)
    sc = b[:, :, :4].reshape(rows, cols >> 4)
    qs = b[:, :, 4:].reshape(rows, nb, 4, 8)
    lo = qs & np.uint8(0x0F)
    hi = qs >> np.uint8(4)
    out_qs = np.empty_like(qs)
    out_qs[:, :, :, :4] = lo[:, :, :, 0::2] | (lo[:, :, :, 1::2] << np.uint8(4))
    out_qs[:, :, :, 4:] = hi[:, :, :, 0::2] | (hi[:, :, :, 1::2] << np.uint8(4))

    sc_off, s2_off, rb = nvfp4_row_layout(cols)
    out = np.zeros((rows, rb), dtype=np.uint8)
    out[:, :sc_off] = out_qs.reshape(rows, cols >> 1)
    out[:, sc_off : sc_off + (cols >> 4)] = sc
    s2_bytes = np.frombuffer(struct.pack("<f", float(s2_val)), dtype=np.uint8)
    out[:, s2_off : s2_off + 4] = s2_bytes
    return out, rb


def _quantize_f32_to_nvfp4_rows(w: np.ndarray, *, per_row_s2: bool = True) -> tuple[np.ndarray, int]:
    """Vectorized FP32 [rows, cols] -> 16B-aligned GGML_NVFP4 bytes [rows, row_bytes]."""
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape
    sc_off, s2_off, rb = nvfp4_row_layout(cols)
    nb16 = cols >> 4
    blocks = wf.reshape(rows, nb16, 16)
    bmax = np.max(np.abs(blocks), axis=2)  # [rows, nb16]

    if per_row_s2:
        rmax = np.max(bmax, axis=1)  # [rows]
        s2 = np.where(rmax > 0.0, rmax / np.float32(6.0 * 448.0), np.float32(0.0)).astype(np.float32)
        inv_s2 = np.where(s2 > 0.0, np.float32(1.0) / np.where(s2 > 0.0, s2, np.float32(1.0)), np.float32(0.0))
        target_sc = (bmax * np.float32(1.0 / 6.0)) * inv_s2[:, None]
        sc_u8 = _f32_to_fp8_e4m3_u8_vec(target_sc)
        denom = _FP8_E4M3_LUT[sc_u8] * s2[:, None]
    else:
        amax = float(np.max(bmax)) if bmax.size else 0.0
        s2_val = np.float32(amax / (6.0 * 448.0)) if amax > 0.0 else np.float32(0.0)
        s2 = np.full((rows,), s2_val, dtype=np.float32)
        inv_s2 = (1.0 / float(s2_val)) if float(s2_val) > 0.0 else 0.0
        target_sc = bmax * np.float32((1.0 / 6.0) * inv_s2)
        sc_u8 = _f32_to_fp8_e4m3_u8_vec(target_sc)
        denom = _FP8_E4M3_LUT[sc_u8] * s2_val

    safe_denom = np.where(denom > 0.0, denom, np.float32(1.0))
    scaled = np.where(denom[:, :, None] > 0.0, blocks / safe_denom[:, :, None], np.float32(0.0))
    signs = np.where(scaled < 0.0, np.uint8(8), np.uint8(0))
    mags = np.abs(scaled)
    q_mag = np.zeros(mags.shape, dtype=np.uint8)
    for t in _E2M1_THRESH:
        q_mag += (mags > t).astype(np.uint8)
    nibs = (signs | q_mag).reshape(rows, cols)
    q_u8 = (nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)

    out = np.zeros((rows, rb), dtype=np.uint8)
    out[:, :sc_off] = q_u8
    out[:, sc_off : sc_off + nb16] = sc_u8
    out[:, s2_off : s2_off + 4] = s2.view(np.uint8).reshape(rows, 4)
    return out, rb


def _quantize_fp8_e4m3_rows_to_nvfp4(fp8_u8: np.ndarray, global_scale: float) -> tuple[np.ndarray, int]:
    """Convert FP8 E4M3 [rows, cols] * scalar global_scale -> GGML_NVFP4 with per-row s2."""
    w_f32 = _FP8_E4M3_LUT[fp8_u8] * np.float32(global_scale)
    return _quantize_f32_to_nvfp4_rows(w_f32, per_row_s2=True)


def _dequant_gguf_rows_to_f32(raw: bytes, qtype: int, rows: int, cols: int, row_bytes: int) -> np.ndarray:
    """Dequantize GGUF Q8_0 / F16 / BF16 / F32 rows into contiguous float32 [rows, cols]."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, row_bytes)
    if qtype == 8:  # GGML_Q8_0: 32 elems -> 2B f16 scale + 32B int8
        if (cols % 32) != 0 or row_bytes != (cols // 32) * 34:
            raise ValueError(f"Invalid Q8_0 shape rows={rows} cols={cols} row_bytes={row_bytes}")
        blk = arr.reshape(rows, cols // 32, 34)
        d = np.ascontiguousarray(blk[:, :, :2]).view(np.float16).reshape(rows, cols // 32).astype(np.float32)
        qs = blk[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * d[:, :, None]).reshape(rows, cols)
    if qtype == 1:  # F16
        return np.ascontiguousarray(arr[:, : cols * 2]).view(np.float16).astype(np.float32)
    if qtype == 30:  # BF16
        u16 = np.ascontiguousarray(arr[:, : cols * 2]).view(np.uint16).astype(np.uint32)
        return (u16 << np.uint32(16)).view(np.float32)
    if qtype == 0:  # F32
        return np.ascontiguousarray(arr[:, : cols * 4]).view(np.float32)
    raise ValueError(f"Unsupported qtype={qtype} for --nvfp4-lm-head quantization (expected Q8_0/F16/BF16/F32)")


def _quantize_gguf_matrix_to_nvfp4_bytes(
    raw: bytes, qtype: int, rows: int, cols: int, row_bytes: int, chunk_rows: int = 4096, *, per_row_s2: bool = True
) -> tuple[bytes, int]:
    """Chunked dequant -> GGML_NVFP4 packer (keeps peak RAM <= ~45 MiB for 248K x 2560)."""
    if (cols % 16) != 0:
        raise ValueError(f"NVFP4 cols={cols} must be divisible by 16")
    sc_off, s2_off, rb_nv = nvfp4_row_layout(cols)
    out = np.empty((rows, rb_nv), dtype=np.uint8)
    if per_row_s2:
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            sub_raw = raw[r0 * row_bytes : r1 * row_bytes]
            w_f32 = _dequant_gguf_rows_to_f32(sub_raw, qtype, r1 - r0, cols, row_bytes)
            out[r0:r1], _ = _quantize_f32_to_nvfp4_rows(w_f32, per_row_s2=True)
        return out.tobytes(), rb_nv
    # Two-pass exact per-matrix uniform s2 (unlocks Planar-P6 & cublasLt FP4 prefill!)
    amax = 0.0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub_raw = raw[r0 * row_bytes : r1 * row_bytes]
        w_f32 = _dequant_gguf_rows_to_f32(sub_raw, qtype, r1 - r0, cols, row_bytes)
        if w_f32.size:
            amax = max(amax, float(np.max(np.abs(w_f32))))
    s2_val = np.float32(amax / (6.0 * 448.0)) if amax > 0.0 else np.float32(0.0)
    inv_s2 = np.float32(1.0 / float(s2_val)) if float(s2_val) > 0.0 else np.float32(0.0)
    nb16 = cols >> 4
    s2_bytes = np.array([s2_val], dtype=np.float32).view(np.uint8)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub_raw = raw[r0 * row_bytes : r1 * row_bytes]
        w_f32 = _dequant_gguf_rows_to_f32(sub_raw, qtype, r1 - r0, cols, row_bytes)
        blocks = w_f32.reshape(r1 - r0, nb16, 16)
        bmax = np.max(np.abs(blocks), axis=2)
        sc_u8 = _f32_to_fp8_e4m3_u8_vec(bmax * np.float32((1.0 / 6.0) * float(inv_s2)))
        denom = _FP8_E4M3_LUT[sc_u8] * s2_val
        safe_denom = np.where(denom > 0.0, denom, np.float32(1.0))
        scaled = np.where(denom[:, :, None] > 0.0, blocks / safe_denom[:, :, None], np.float32(0.0))
        signs = np.where(scaled < 0.0, np.uint8(8), np.uint8(0))
        mags = np.abs(scaled)
        q_mag = np.zeros(mags.shape, dtype=np.uint8)
        for t in _E2M1_THRESH:
            q_mag += (mags > t).astype(np.uint8)
        nibs = (signs | q_mag).reshape(r1 - r0, cols)
        out[r0:r1, :sc_off] = (nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
        out[r0:r1, sc_off : sc_off + nb16] = sc_u8
        out[r0:r1, s2_off : s2_off + 4] = s2_bytes
        if s2_off + 4 < rb_nv:
            out[r0:r1, s2_off + 4 :] = 0
    return out.tobytes(), rb_nv


def _tensor_spec(shard_idx: int, qtype: int, rows: int, cols: int, row_bytes: int, offset: int, nbytes: int, n_exp: int = 1) -> dict[str, Any]:
    return {
        "shard_idx": int(shard_idx),
        "qtype": int(qtype),
        "rows": int(rows),
        "cols": int(cols),
        "n_experts": int(n_exp),
        "row_bytes": int(row_bytes),
        "file_offset": int(offset),
        "nbytes": int(nbytes),
    }


def _bf16_scalar_to_f32(raw_u16: np.ndarray) -> float:
    return float((raw_u16.reshape(-1)[:1].astype(np.uint32) << np.uint32(16)).view(np.float32)[0])


# -----------------------------------------------------------------------------
# Thread-safe zero-dependency SafeTensors & GGUF v2/v3 readers
# -----------------------------------------------------------------------------

class _RawSafeTensorsFile:
    """Zero-dependency safetensors reader supporting concurrent `os.pread` reads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._lock = threading.Lock()
        hdr_len = struct.unpack("<Q", self._pread_exact(0, 8))[0]
        self._header: dict[str, Any] = json.loads(self._pread_exact(8, hdr_len).decode("utf-8"))
        self._data_base = 8 + hdr_len

    def _pread_exact(self, off: int, nbytes: int) -> bytes:
        if hasattr(os, "pread"):
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            done = 0
            while done < nbytes:
                chunk = os.pread(self._fd, nbytes - done, off + done)
                if not chunk:
                    raise EOFError(f"Short pread in {self.path} at {off + done} (need {nbytes - done})")
                mv[done : done + len(chunk)] = chunk
                done += len(chunk)
            return bytes(buf)
        with self._lock:
            os.lseek(self._fd, off, os.SEEK_SET)
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            done = 0
            while done < nbytes:
                chunk = os.read(self._fd, nbytes - done)
                if not chunk:
                    raise EOFError(f"Short read in {self.path} at {off + done}")
                mv[done : done + len(chunk)] = chunk
                done += len(chunk)
            return bytes(buf)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def keys(self) -> list[str]:
        return [k for k in self._header.keys() if k != "__metadata__"]

    def meta(self, name: str) -> dict[str, Any]:
        return self._header[name]

    def read_raw(self, name: str) -> tuple[bytes, list[int], str]:
        m = self._header[name]
        b0, b1 = int(m["data_offsets"][0]), int(m["data_offsets"][1])
        return self._pread_exact(self._data_base + b0, b1 - b0), [int(x) for x in m["shape"]], str(m["dtype"])

    def read_slice_bytes(self, name: str, byte_off: int, nbytes: int) -> bytes:
        m = self._header[name]
        b0, b1 = int(m["data_offsets"][0]), int(m["data_offsets"][1])
        if byte_off < 0 or byte_off + nbytes > (b1 - b0):
            raise ValueError(f"Slice out of bounds for {name}: {byte_off}+{nbytes} > {b1 - b0}")
        return self._pread_exact(self._data_base + b0 + byte_off, nbytes)

    def read_u8(self, name: str) -> np.ndarray:
        raw, shape, _ = self.read_raw(name)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return arr.reshape(shape) if shape else arr

    def read_f32(self, name: str) -> np.ndarray:
        raw, shape, dtype = self.read_raw(name)
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(f"Unsupported float dtype {dtype!r} for {name}")
        return arr.reshape(shape) if shape else arr

    def read_i64(self, name: str) -> np.ndarray:
        raw, shape, dtype = self.read_raw(name)
        if dtype == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).copy()
        elif dtype == "I32":
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.int64)
        else:
            raise ValueError(f"Unsupported int dtype {dtype!r} for {name}")
        return arr.reshape(shape) if shape else arr


@dataclass(frozen=True)
class GgufTensorInfo:
    name: str
    dims: tuple[int, ...]  # GGML order: (ne0=cols, ne1=rows, [ne2=experts])
    qtype: int
    file_offset: int
    nbytes: int

    @property
    def cols(self) -> int:
        return self.dims[0]

    @property
    def rows(self) -> int:
        return self.dims[1] if len(self.dims) >= 2 else 1

    @property
    def n_experts(self) -> int:
        return self.dims[2] if len(self.dims) >= 3 else 1

    @property
    def row_bytes(self) -> int:
        return ggml_row_bytes(self.qtype, self.cols)


def _read_gguf_metadata(path: Path) -> tuple[dict[str, Any], dict[str, GgufTensorInfo]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path} (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2:
            raise ValueError(f"Unsupported GGUF version {ver} in {path}")

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        scalar_fmt = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h",
            4: "<I", 5: "<i", 6: "<f", 7: "<B",
            10: "<Q", 11: "<q", 12: "<d",
        }
        scalar_sz = {k: struct.calcsize(v) for k, v in scalar_fmt.items()}

        def read_val(t: int) -> Any:
            if t == 7:
                return bool(struct.unpack("<B", f.read(1))[0])
            if t in scalar_fmt:
                return struct.unpack(scalar_fmt[t], f.read(scalar_sz[t]))[0]
            if t == 8:
                return read_str()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if cnt > 128:
                    if et == 8:
                        for _ in range(cnt):
                            n = struct.unpack("<Q", f.read(8))[0]
                            f.seek(n, 1)
                    else:
                        f.seek(cnt * scalar_sz[et], 1)
                    return None
                if et == 8:
                    return [read_str() for _ in range(cnt)]
                if et == 7:
                    return [bool(b) for b in f.read(cnt)]
                fmt = scalar_fmt[et]
                raw = f.read(cnt * scalar_sz[et])
                return list(struct.unpack(f"<{cnt}{fmt[1]}", raw))
            raise ValueError(f"Unknown GGUF value type {t}")

        kvs: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            kvs[k] = read_val(t)

        alignment = int(kvs.get("general.alignment", 32) or 32)
        raw_tensors = []
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            qt, rel_off = struct.unpack("<IQ", f.read(12))
            raw_tensors.append((name, dims, qt, rel_off))

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

        tensors: dict[str, GgufTensorInfo] = {}
        for name, dims, qt, rel_off in raw_tensors:
            if qt not in GGML_TYPES:
                raise ValueError(f"Unsupported GGML type {qt} on tensor {name} in {path}")
            _, bs, tb = GGML_TYPES[qt]
            nelem = 1
            for d in dims:
                nelem *= d
            nbytes = (nelem // bs) * tb
            tensors[name] = GgufTensorInfo(
                name=name,
                dims=dims,
                qtype=qt,
                file_offset=data_start + rel_off,
                nbytes=nbytes,
            )
        return kvs, tensors


def _pread_file_exact(fd: int, off: int, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, off + done)
        if not chunk:
            raise EOFError(f"Short pread at {off + done} (need {nbytes - done})")
        mv[done : done + len(chunk)] = chunk
        done += len(chunk)
    return bytes(buf)


def _check_existing_cache(cdir: Path, force: bool, skip_ple: bool) -> bool:
    if force:
        return False
    man_path = cdir / "manifest.json"
    body_path = cdir / "body.bin"
    ple_path = cdir / "ple.bin"
    if not (man_path.is_file() and body_path.is_file()):
        return False
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if man.get("schema_version") != "neutr_nvfp4_cache_v1":
            return False
        if skip_ple or man.get("ple_layer_id", -1) < 0 or ple_path.is_file():
            return True
    except (OSError, json.JSONDecodeError):
        return False
    return False


class _BodyWriter:
    def __init__(self, path: Path):
        self.path = path
        self.fp = open(path, "wb")
        self.pos = 0

    def write(self, data: bytes | memoryview, qtype: int, rows: int, cols: int, row_bytes: int, n_exp: int = 1) -> dict[str, Any]:
        pad = (-self.pos) & 255
        if pad:
            self.fp.write(b"\x00" * pad)
            self.pos += pad
        off = self.pos
        self.fp.write(data)
        nb = len(data)
        self.pos += nb
        return _tensor_spec(0, qtype, rows, cols, row_bytes, off, nb, n_exp=n_exp)

    def write_f32_arr(self, arr: np.ndarray) -> dict[str, Any]:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if a.ndim == 1:
            rows, cols = 1, int(a.shape[0])
        else:
            rows, cols = int(a.shape[0]), int(a.shape[1])
        return self.write(memoryview(a).cast("B"), GGML_NAME_TO_ID["F32"], rows, cols, cols * 4)

    def close(self) -> None:
        if self.fp is not None:
            self.fp.flush()
            self.fp.close()
            self.fp = None


def _write_manifest_atomic(cdir: Path, manifest: dict[str, Any]) -> None:
    tmp = cdir / f"manifest.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(tmp, cdir / "manifest.json")


def _convert_fp8_ple_to_nvfp4(
    ple_tmp: Path,
    total_rows: int,
    head_dim: int,
    ple_scale: float,
    read_chunk_fn: Any,
    *,
    chunk_rows: int = 262144,
    workers: int = 8,
    t_start: float = 0.0,
) -> dict[str, Any]:
    """Stream FP8 E4M3 PLE rows -> contiguous `ple.bin` (`GGML_NVFP4`, 96 B/row) with bounded RAM."""
    ple_rb = nvfp4_row_layout(head_dim)[2]
    n_chunks = (total_rows + chunk_rows - 1) // chunk_rows
    eff_workers = max(1, min(workers, n_chunks))

    def process_chunk(ci: int) -> bytes:
        r0 = ci * chunk_rows
        rc = min(chunk_rows, total_rows - r0)
        raw_fp8 = read_chunk_fn(r0, rc)
        u8 = np.frombuffer(raw_fp8, dtype=np.uint8).reshape(rc, head_dim)
        packed, rb = _quantize_fp8_e4m3_rows_to_nvfp4(u8, ple_scale)
        if rb != ple_rb:
            raise AssertionError(f"PLE row_bytes mismatch: {rb} != {ple_rb}")
        return packed.tobytes()

    print(
        f"[NVFP4-PACK] Converting FP8 PLE ({total_rows} x {head_dim}, scale={ple_scale:.6g}) "
        f"-> GGML_NVFP4 ({ple_rb} B/row, workers={eff_workers}) ...",
        flush=True,
    )
    written_rows = 0
    with open(ple_tmp, "wb") as f_ple:
        if eff_workers == 1:
            for ci in range(n_chunks):
                buf = process_chunk(ci)
                f_ple.write(buf)
                written_rows += len(buf) // ple_rb
                if (ci + 1) % 64 == 0 or ci == n_chunks - 1:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"[NVFP4-PACK] PLE {written_rows}/{total_rows} rows "
                        f"({written_rows * ple_rb / (1024 ** 3):.2f} GiB, {elapsed:.1f}s)",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as ex:
                inflight: list[Any] = []
                next_ci = 0
                max_q = eff_workers * 2
                while next_ci < min(n_chunks, max_q):
                    inflight.append((next_ci, ex.submit(process_chunk, next_ci)))
                    next_ci += 1
                while inflight:
                    ci, fut = inflight.pop(0)
                    buf = fut.result()
                    f_ple.write(buf)
                    written_rows += len(buf) // ple_rb
                    if next_ci < n_chunks:
                        inflight.append((next_ci, ex.submit(process_chunk, next_ci)))
                        next_ci += 1
                    if (ci + 1) % 64 == 0 or ci == n_chunks - 1:
                        elapsed = time.perf_counter() - t_start
                        print(
                            f"[NVFP4-PACK] PLE {written_rows}/{total_rows} rows "
                            f"({written_rows * ple_rb / (1024 ** 3):.2f} GiB, {elapsed:.1f}s)",
                            flush=True,
                        )

    if written_rows != total_rows:
        raise AssertionError(f"PLE row count mismatch: {written_rows} != {total_rows}")
    return _tensor_spec(1, GGML_NAME_TO_ID["NVFP4"], total_rows, head_dim, ple_rb, 0, total_rows * ple_rb)


# -----------------------------------------------------------------------------
# Mode A: Strata Pack (`Maximilian228/*-Strata`) lossless fast repack
# -----------------------------------------------------------------------------

def _parse_native_experts_txt(path: Path) -> list[tuple[int, int, int, int, int, int, int, int]]:
    """Return list of (layer, gu_type, d_type, offset, blob_bytes, gate_off, up_off, down_off)."""
    rows = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        layer = int(parts[0])
        gu_type = int(parts[1])
        d_type = int(parts[2])
        offset = int(parts[3])
        blob_bytes = int(parts[4])
        if len(parts) >= 8:
            g_off, u_off, d_off = int(parts[5]), int(parts[6]), int(parts[7])
        else:
            g_off, u_off, d_off = -1, -1, -1
        rows.append((layer, gu_type, d_type, offset, blob_bytes, g_off, u_off, d_off))
    rows.sort(key=lambda r: r[0])
    return rows


def _parse_mtp_dense_txt(path: Path) -> dict[str, tuple[int, int, int, int, int]]:
    """Return name -> (qtype, rows, cols, offset, nbytes)."""
    out: dict[str, tuple[int, int, int, int, int]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, dt_s, r_s, c_s, off_s, nb_s = line.split()
        qt = _STR_DTYPE_TO_GGML[dt_s.lower()]
        out[name] = (qt, int(r_s), int(c_s), int(off_s), int(nb_s))
    return out


def _find_strata_files(
    mpath: Path,
    dense_gguf: str | None,
    embd_gguf: str | None,
    ple_gguf: str | None,
) -> tuple[Path, Path | None, Path | None, Path, Path]:
    if dense_gguf:
        dpath = Path(dense_gguf)
    else:
        cands = sorted(mpath.glob("*-dense.gguf"))
        if not cands:
            raise FileNotFoundError(f"No *-dense.gguf found in {mpath}")
        dpath = cands[0]

    epath = Path(embd_gguf) if embd_gguf else (mpath / "token-embd-bf16.gguf")
    if not epath.is_file():
        epath = None

    ppath = Path(ple_gguf) if ple_gguf else (mpath / "ple-fp8.gguf")
    if not ppath.is_file():
        ppath = None

    exp_bin = mpath / "pack" / "experts.bin"
    exp_txt = mpath / "pack" / "native_experts.txt"
    if not exp_bin.is_file() or not exp_txt.is_file():
        raise FileNotFoundError(f"Expected {exp_bin} and {exp_txt} for --from-strata-pack")
    return dpath, epath, ppath, exp_bin, exp_txt


def _repack_strata_layer_experts(
    exp_fd: int,
    entry: tuple[int, int, int, int, int, int, int, int],
    n_experts: int,
    moe_inter: int,
    hidden: int,
) -> tuple[tuple[int, int, bytes], tuple[int, int, bytes], tuple[int, int, bytes]]:
    """Read one layer (n_experts blobs) from `pack/experts.bin` and split into gate/up/down arrays."""
    _, gu_type, d_type, layer_off, blob_bytes, g_off, u_off, d_off = entry
    gu_in_rb = ggml_row_bytes(gu_type, hidden) if gu_type != 40 else (hidden // 64) * 36
    dn_in_rb = ggml_row_bytes(d_type, moe_inter) if d_type != 40 else (moe_inter // 64) * 36
    g_bytes = moe_inter * gu_in_rb
    u_bytes = moe_inter * gu_in_rb
    d_bytes = hidden * dn_in_rb
    if g_off < 0:
        g_off = 0
        u_off = g_bytes
        d_off = g_bytes + u_bytes

    has_tail = (gu_type == 40) or (d_type == 40)
    tail_off = max(g_off + g_bytes, u_off + u_bytes, d_off + d_bytes)
    raw_layer = _pread_file_exact(exp_fd, layer_off, n_experts * blob_bytes)
    blobs = np.frombuffer(raw_layer, dtype=np.uint8).reshape(n_experts, blob_bytes)

    gate_in = blobs[:, g_off : g_off + g_bytes].reshape(n_experts, moe_inter, gu_in_rb)
    up_in = blobs[:, u_off : u_off + u_bytes].reshape(n_experts, moe_inter, gu_in_rb)
    down_in = blobs[:, d_off : d_off + d_bytes].reshape(n_experts, hidden, dn_in_rb)

    tails = (
        np.ascontiguousarray(blobs[:, tail_off : tail_off + 12]).view(np.float32).reshape(n_experts, 3)
        if has_tail
        else None
    )

    if gu_type == 40:
        rb_gu = nvfp4_row_layout(hidden)[2]
        gate_out = np.empty((n_experts, moe_inter, rb_gu), dtype=np.uint8)
        up_out = np.empty((n_experts, moe_inter, rb_gu), dtype=np.uint8)
        for e in range(n_experts):
            sg = float(tails[e, 0]) if tails is not None else 1.0
            su = float(tails[e, 1]) if tails is not None else 1.0
            gate_out[e], _ = _repack_ggml_block_nvfp4_rows(gate_in[e], hidden, sg)
            up_out[e], _ = _repack_ggml_block_nvfp4_rows(up_in[e], hidden, su)
    else:
        rb_gu = gu_in_rb
        gate_out = np.ascontiguousarray(gate_in)
        up_out = np.ascontiguousarray(up_in)

    if d_type == 40:
        rb_dn = nvfp4_row_layout(moe_inter)[2]
        down_out = np.empty((n_experts, hidden, rb_dn), dtype=np.uint8)
        for e in range(n_experts):
            sd = float(tails[e, 2]) if tails is not None else 1.0
            down_out[e], _ = _repack_ggml_block_nvfp4_rows(down_in[e], moe_inter, sd)
    else:
        rb_dn = dn_in_rb
        down_out = np.ascontiguousarray(down_in)

    return (
        (gu_type, rb_gu, gate_out.tobytes()),
        (gu_type, rb_gu, up_out.tobytes()),
        (d_type, rb_dn, down_out.tobytes()),
    )


_MIN_TOKENIZER_BYTES = 1024


def _tokenizer_json_problem(tok_path: Path) -> str | None:
    """Return a human-readable problem string if `tok_path` is a stub/invalid tokenizer.json."""
    try:
        sz = tok_path.stat().st_size
    except OSError as exc:
        return f"unreadable ({exc})"
    if sz < _MIN_TOKENIZER_BYTES:
        return f"file size {sz} B < {_MIN_TOKENIZER_BYTES} B stub threshold"
    try:
        data = json.loads(tok_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"invalid JSON ({exc})"
    if not isinstance(data, dict):
        return "JSON root is not an object"
    model = data.get("model")
    if not isinstance(model, dict) or not model.get("vocab"):
        return 'missing non-empty "model.vocab"'
    return None


def _validate_strata_tokenizer(mpath: Path, *, allow_stub: bool = False) -> None:
    """Reject Maximilian228-style stub tokenizer.json files unless overridden."""
    pack_tok = mpath / "pack" / "tokenizer" / "tokenizer.json"
    root_tok = mpath / "tokenizer.json"
    has_pack = pack_tok.is_file()
    has_root = root_tok.is_file()
    if not has_pack and not has_root:
        return

    pack_err = _tokenizer_json_problem(pack_tok) if has_pack else None
    root_err = _tokenizer_json_problem(root_tok) if has_root else None
    if has_root and root_err is None:
        if pack_err is not None:
            print(
                f"[NVFP4-PACK] Note: ignoring stub {pack_tok} ({pack_err}); using valid {root_tok}",
                file=sys.stderr,
                flush=True,
            )
        return
    if has_pack and pack_err is None and not has_root:
        return

    bad_path = pack_tok if pack_err is not None else root_tok
    bad_err = pack_err if pack_err is not None else (root_err or "invalid tokenizer")
    hint = (
        f"hf download nvidia/Qwen3.8-Flash-Next-NVFP4 "
        f"tokenizer.json tokenizer_config.json chat_template.jinja config.json "
        f"--local-dir {mpath}"
    )
    msg = (
        f"Invalid/stub tokenizer detected at {bad_path}: {bad_err}. "
        f"Fetch the real tokenizer files with:\n  {hint}\n"
        f"(or pass --allow-stub-tokenizer to override for offline/debug packing)"
    )
    if allow_stub:
        print(f"[NVFP4-PACK] WARNING: {msg}", file=sys.stderr, flush=True)
        return
    raise ValueError(msg)


def pack_from_strata_pack(
    model_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    dense_gguf: str | None = None,
    embd_gguf: str | None = None,
    ple_gguf: str | None = None,
    workers: int = 8,
    ple_workers: int = 12,
    ple_chunk_rows: int = 262144,
    include_mtp: bool = True,
    use_rt_tuned: bool = False,
    skip_ple: bool = False,
    force: bool = False,
    allow_stub_tokenizer: bool = False,
    nvfp4_lm_head: bool = False,
) -> Path:
    mpath = Path(model_dir)
    cdir = Path(cache_dir) if cache_dir is not None else (mpath / ".neutr_nvfp4_cache")
    if _check_existing_cache(cdir, force=force, skip_ple=skip_ple):
        return cdir

    _validate_strata_tokenizer(mpath, allow_stub=allow_stub_tokenizer)
    dpath, epath, ppath, exp_bin, exp_txt = _find_strata_files(mpath, dense_gguf, embd_gguf, ple_gguf)
    cdir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"[NVFP4-PACK] Strata fast repack: {mpath} -> {cdir}", flush=True)

    kv, ts = _read_gguf_metadata(dpath)
    emb_ts: dict[str, GgufTensorInfo] = {}
    emb_fd = -1
    if epath is not None:
        _, emb_ts = _read_gguf_metadata(epath)
        emb_fd = os.open(str(epath), os.O_RDONLY)
    dense_fd = os.open(str(dpath), os.O_RDONLY)
    exp_fd = os.open(str(exp_bin), os.O_RDONLY)
    ple_fd = -1

    body_tmp = cdir / f"body.bin.tmp.{os.getpid()}"
    ple_tmp = cdir / f"ple.bin.tmp.{os.getpid()}"
    bw = _BodyWriter(body_tmp)

    try:
        n_layers = int(kv["qwen4exp.block_count"])
        full_interval = int(kv.get("qwen4exp.full_attention_interval", 4))
        ple_layers = {int(x) for x in (kv.get("qwen4exp.ple.layers") or [])}
        ple_layer_id = min(ple_layers) if ple_layers else -1
        H = int(kv["qwen4exp.embedding_length"])
        n_experts = int(kv["qwen4exp.expert_count"])
        n_experts_used = int(kv["qwen4exp.expert_used_count"])
        moe_inter = int(kv["qwen4exp.expert_feed_forward_length"])
        shexp_inter = int(kv["qwen4exp.expert_shared_feed_forward_length"])

        def read_gguf_tensor(name: str) -> tuple[bytes, GgufTensorInfo]:
            if name in emb_ts:
                ti = emb_ts[name]
                return _pread_file_exact(emb_fd, ti.file_offset, ti.nbytes), ti
            ti = ts[name]
            return _pread_file_exact(dense_fd, ti.file_offset, ti.nbytes), ti

        def write_gguf_tensor(name: str) -> dict[str, Any]:
            raw, ti = read_gguf_tensor(name)
            return bw.write(raw, ti.qtype, ti.rows, ti.cols, ti.row_bytes, n_exp=ti.n_experts)

        tok_info = emb_ts.get("token_embd.weight") or ts["token_embd.weight"]
        vocab = int(tok_info.rows)

        lm_name = "output.weight" if "output.weight" in ts else "token_embd.weight"
        if nvfp4_lm_head:
            lm_raw, lm_ti = read_gguf_tensor(lm_name)
            if lm_ti.qtype == 40:
                lm_spec = bw.write(lm_raw, lm_ti.qtype, lm_ti.rows, lm_ti.cols, lm_ti.row_bytes, n_exp=lm_ti.n_experts)
            else:
                nv_bytes, nv_rb = _quantize_gguf_matrix_to_nvfp4_bytes(
                    lm_raw, lm_ti.qtype, lm_ti.rows, lm_ti.cols, lm_ti.row_bytes
                )
                print(
                    f"[NVFP4-PACK] Quantized globals.lm_head ({lm_name}) qtype={lm_ti.qtype} -> NVFP4 "
                    f"({len(lm_raw) / 1048576.0:.1f} -> {len(nv_bytes) / 1048576.0:.1f} MiB)",
                    flush=True,
                )
                lm_spec = bw.write(nv_bytes, 40, lm_ti.rows, lm_ti.cols, nv_rb, n_exp=1)
        else:
            lm_spec = write_gguf_tensor(lm_name)

        global_specs: dict[str, Any] = {
            "tok_embd": write_gguf_tensor("token_embd.weight"),
            "lm_head": lm_spec,
            "hc_head_norm": write_gguf_tensor("output_hc_norm.weight"),
            "hc_head_down": write_gguf_tensor("output_hc_down.weight"),
            "hc_head_up": write_gguf_tensor("output_hc_up.weight"),
        }

        entries = _parse_native_experts_txt(exp_txt)
        by_layer = {e[0]: e for e in entries}
        if len(by_layer) < n_layers:
            raise ValueError(f"native_experts.txt has {len(by_layer)} layers, expected {n_layers}")

        eff_workers = max(1, min(workers, n_layers))
        layers_man: list[dict[str, Any]] = []
        lin_idx = 0
        full_idx = 0

        def write_layer(il: int, packed_exps: Any) -> None:
            nonlocal lin_idx, full_idx
            is_full = ((il + 1) % full_interval) == 0
            p = f"blk.{il}."
            lm: dict[str, Any] = {
                "is_full": 1 if is_full else 0,
                "is_ple": 1 if il in ple_layers else 0,
                "state_index": full_idx if is_full else lin_idx,
            }
            if is_full:
                full_idx += 1
            else:
                lin_idx += 1

            lm["hc_attn_norm"] = write_gguf_tensor(p + "hc_attn_norm.weight")
            lm["hc_attn_down"] = write_gguf_tensor(p + "hc_attn_down.weight")
            lm["hc_attn_up"] = write_gguf_tensor(p + "hc_attn_up.weight")
            lm["hc_attn_inject"] = write_gguf_tensor(p + "hc_attn_inject.weight")
            lm["hc_ffn_norm"] = write_gguf_tensor(p + "hc_ffn_norm.weight")
            lm["hc_ffn_down"] = write_gguf_tensor(p + "hc_ffn_down.weight")
            lm["hc_ffn_up"] = write_gguf_tensor(p + "hc_ffn_up.weight")
            lm["hc_ffn_inject"] = write_gguf_tensor(p + "hc_ffn_inject.weight")

            if lm["is_ple"]:
                lm["ple_key"] = write_gguf_tensor(p + "ple_key.weight")
                lm["ple_value"] = write_gguf_tensor(p + "ple_value.weight")
                lm["ple_norm_key"] = write_gguf_tensor(p + "ple_norm_key.weight")
                lm["ple_norm_query"] = write_gguf_tensor(p + "ple_norm_query.weight")
                lm["ple_norm_conv"] = write_gguf_tensor(p + "ple_norm_conv.weight")
                raw_pc, ti_pc = read_gguf_tensor(p + "ple_conv1d.weight")
                if ti_pc.qtype == 1:
                    pc_f32 = np.frombuffer(raw_pc, dtype=np.float16).astype(np.float32).reshape(ti_pc.rows, ti_pc.cols)
                    lm["ple_conv1d"] = bw.write_f32_arr(pc_f32)
                elif ti_pc.qtype == 30:
                    pc_f32 = ((np.frombuffer(raw_pc, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(ti_pc.rows, ti_pc.cols)
                    lm["ple_conv1d"] = bw.write_f32_arr(pc_f32)
                else:
                    lm["ple_conv1d"] = write_gguf_tensor(p + "ple_conv1d.weight")

            if not is_full:
                lm["ssm_qkv"] = write_gguf_tensor(p + "attn_qkv.weight")
                lm["ssm_gate"] = write_gguf_tensor(p + "attn_gate.weight")
                lm["ssm_beta"] = write_gguf_tensor(p + "ssm_beta.weight")
                lm["ssm_alpha"] = write_gguf_tensor(p + "ssm_alpha.weight")
                lm["ssm_conv1d"] = write_gguf_tensor(p + "ssm_conv1d.weight")
                lm["ssm_dt"] = write_gguf_tensor(p + "ssm_dt.bias")
                lm["ssm_a"] = write_gguf_tensor(p + "ssm_a")
                lm["ssm_norm"] = write_gguf_tensor(p + "ssm_norm.weight")
                lm["ssm_out"] = write_gguf_tensor(p + "ssm_out.weight")
            else:
                lm["attn_q"] = write_gguf_tensor(p + "attn_q.weight")
                lm["attn_k"] = write_gguf_tensor(p + "attn_k.weight")
                lm["attn_v"] = write_gguf_tensor(p + "attn_v.weight")
                lm["attn_o"] = write_gguf_tensor(p + "attn_output.weight")
                lm["attn_q_norm"] = write_gguf_tensor(p + "attn_q_norm.weight")
                lm["attn_k_norm"] = write_gguf_tensor(p + "attn_k_norm.weight")

            (g_qt, rb_gu, g_buf), (u_qt, _, u_buf), (d_qt, rb_dn, d_buf) = packed_exps
            lm["ffn_gate_inp"] = write_gguf_tensor(p + "ffn_gate_inp.weight")
            lm["ffn_gate_exps"] = bw.write(g_buf, g_qt, moe_inter, H, rb_gu, n_exp=n_experts)
            lm["ffn_up_exps"] = bw.write(u_buf, u_qt, moe_inter, H, rb_gu, n_exp=n_experts)
            lm["ffn_down_exps"] = bw.write(d_buf, d_qt, H, moe_inter, rb_dn, n_exp=n_experts)
            raw_sg, ti_sg = read_gguf_tensor(p + "ffn_gate_inp_shexp.weight")
            if ti_sg.qtype == 30:
                sg_f32 = ((np.frombuffer(raw_sg, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(ti_sg.rows, ti_sg.cols)
                lm["ffn_gate_inp_shexp"] = bw.write_f32_arr(sg_f32)
            elif ti_sg.qtype == 1:
                sg_f32 = np.frombuffer(raw_sg, dtype=np.float16).astype(np.float32).reshape(ti_sg.rows, ti_sg.cols)
                lm["ffn_gate_inp_shexp"] = bw.write_f32_arr(sg_f32)
            else:
                lm["ffn_gate_inp_shexp"] = write_gguf_tensor(p + "ffn_gate_inp_shexp.weight")
            lm["ffn_gate_shexp"] = write_gguf_tensor(p + "ffn_gate_shexp.weight")
            lm["ffn_up_shexp"] = write_gguf_tensor(p + "ffn_up_shexp.weight")
            lm["ffn_down_shexp"] = write_gguf_tensor(p + "ffn_down_shexp.weight")
            layers_man.append(lm)

            if (il + 1) % 8 == 0 or il == n_layers - 1:
                print(
                    f"[NVFP4-PACK] Layer {il + 1}/{n_layers} repacked "
                    f"({bw.pos / (1024 ** 3):.2f} GiB, {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

        if eff_workers == 1:
            for il in range(n_layers):
                write_layer(il, _repack_strata_layer_experts(exp_fd, by_layer[il], n_experts, moe_inter, H))
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as ex:
                inflight = []
                nxt = 0
                while nxt < min(n_layers, eff_workers):
                    inflight.append((nxt, ex.submit(_repack_strata_layer_experts, exp_fd, by_layer[nxt], n_experts, moe_inter, H)))
                    nxt += 1
                while inflight:
                    il, fut = inflight.pop(0)
                    packed = fut.result()
                    write_layer(il, packed)
                    del packed
                    if nxt < n_layers:
                        inflight.append((nxt, ex.submit(_repack_strata_layer_experts, exp_fd, by_layer[nxt], n_experts, moe_inter, H)))
                        nxt += 1

        # Optional MTP head from `mtp/`
        mtp_man: dict[str, Any] | None = None
        mtp_dir = mpath / "mtp"
        if include_mtp and (mtp_dir / "dense.txt").is_file() and (mtp_dir / "experts.bin").is_file():
            rt_dir = mtp_dir / "rt-tuned"
            if use_rt_tuned and (rt_dir / "dense.txt").is_file() and (rt_dir / "dense.bin").is_file():
                m_txt = rt_dir / "dense.txt"
                m_bin = rt_dir / "dense.bin"
            else:
                m_txt = mtp_dir / "dense.txt"
                m_bin = mtp_dir / "dense.bin"
            md = _parse_mtp_dense_txt(m_txt)
            m_fd = os.open(str(m_bin), os.O_RDONLY)
            me_fd = os.open(str(mtp_dir / "experts.bin"), os.O_RDONLY)
            try:
                def read_m(name: str) -> tuple[bytes, int, int, int]:
                    qt, r, c, off, nb = md[name]
                    return _pread_file_exact(m_fd, off, nb), qt, r, c

                def write_m(name: str) -> dict[str, Any]:
                    raw, qt, r, c = read_m(name)
                    return bw.write(raw, qt, r, c, ggml_row_bytes(qt, c))

                def write_m_f32(name: str) -> dict[str, Any]:
                    raw, qt, r, c = read_m(name)
                    if qt == 30:
                        arr = ((np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(r, c)
                        return bw.write_f32_arr(arr)
                    if qt == 1:
                        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(r, c)
                        return bw.write_f32_arr(arr)
                    return bw.write(raw, qt, r, c, ggml_row_bytes(qt, c))

                emb_raw, emb_qt, er, ec = read_m("fc_embedding.weight")
                hid_raw, hid_qt, hr, hc_c = read_m("fc_hidden.weight")
                if emb_qt != hid_qt or er != hr or ec != hc_c:
                    raise ValueError("MTP fc_embedding and fc_hidden mismatch")
                emb_rb = ggml_row_bytes(emb_qt, ec)
                emb_mat = np.frombuffer(emb_raw, dtype=np.uint8).reshape(er, emb_rb)
                hid_mat = np.frombuffer(hid_raw, dtype=np.uint8).reshape(hr, emb_rb)
                eh_side = np.ascontiguousarray(np.concatenate([emb_mat, hid_mat], axis=1))

                # Split Q2_0 MTP experts: [gate | up | down] per expert -> contiguous [E, R, rb]
                q2_id = GGML_NAME_TO_ID["Q2_0"]
                q2_rb_gu = ggml_row_bytes(q2_id, H)
                q2_rb_dn = ggml_row_bytes(q2_id, moe_inter)
                g_sz = moe_inter * q2_rb_gu
                u_sz = moe_inter * q2_rb_gu
                d_sz = H * q2_rb_dn
                m_blob = g_sz + u_sz + d_sz
                raw_me = _pread_file_exact(me_fd, 0, n_experts * m_blob)
                me_arr = np.frombuffer(raw_me, dtype=np.uint8).reshape(n_experts, m_blob)
                mg_buf = np.ascontiguousarray(me_arr[:, :g_sz]).tobytes()
                mu_buf = np.ascontiguousarray(me_arr[:, g_sz : g_sz + u_sz]).tobytes()
                md_buf = np.ascontiguousarray(me_arr[:, g_sz + u_sz :]).tobytes()

                ml: dict[str, Any] = {
                    "is_full": 1,
                    "is_ple": 0,
                    "state_index": 0,
                    "hc_attn_norm": write_m("attn_hyper_connection.hc_norm.weight"),
                    "hc_attn_down": write_m("attn_hyper_connection.input_mix_weight_down.weight"),
                    "hc_attn_up": write_m("attn_hyper_connection.input_mix_weight_up.weight"),
                    "hc_attn_inject": write_m("attn_hyper_connection.block_inject_weight.weight"),
                    "hc_ffn_norm": write_m("mlp_hyper_connection.hc_norm.weight"),
                    "hc_ffn_down": write_m("mlp_hyper_connection.input_mix_weight_down.weight"),
                    "hc_ffn_up": write_m("mlp_hyper_connection.input_mix_weight_up.weight"),
                    "hc_ffn_inject": write_m("mlp_hyper_connection.block_inject_weight.weight"),
                    "attn_q": write_m("self_attn.q_proj.weight"),
                    "attn_k": write_m("self_attn.k_proj.weight"),
                    "attn_v": write_m("self_attn.v_proj.weight"),
                    "attn_o": write_m("self_attn.o_proj.weight"),
                    "attn_q_norm": write_m("self_attn.q_norm.weight"),
                    "attn_k_norm": write_m("self_attn.k_norm.weight"),
                    "ffn_gate_inp": write_m("mlp.gate.weight"),
                    "ffn_gate_exps": bw.write(mg_buf, q2_id, moe_inter, H, q2_rb_gu, n_exp=n_experts),
                    "ffn_up_exps": bw.write(mu_buf, q2_id, moe_inter, H, q2_rb_gu, n_exp=n_experts),
                    "ffn_down_exps": bw.write(md_buf, q2_id, H, moe_inter, q2_rb_dn, n_exp=n_experts),
                    "ffn_gate_inp_shexp": write_m_f32("mlp.shared_expert_gate.weight"),
                    "ffn_gate_shexp": write_m("mlp.shared_expert.gate_proj.weight"),
                    "ffn_up_shexp": write_m("mlp.shared_expert.up_proj.weight"),
                    "ffn_down_shexp": write_m("mlp.shared_expert.down_proj.weight"),
                }
                mtp_man = {
                    "mtp_enorm": write_m("pre_fc_norm_embedding.weight"),
                    "mtp_hnorm": write_m("pre_fc_norm_hidden.weight"),
                    "mtp_eh_proj": bw.write(memoryview(eh_side).cast("B"), emb_qt, er, 2 * ec, 2 * emb_rb),
                    "mtp_hc_head_norm": write_m("hyper_connection_mixer.hc_norm.weight"),
                    "mtp_hc_head_down": write_m("hyper_connection_mixer.input_mix_weight_down.weight"),
                    "mtp_hc_head_up": write_m("hyper_connection_mixer.input_mix_weight_up.weight"),
                    "mtp_layer": ml,
                }
                print(
                    f"[NVFP4-PACK] MTP layer packed from {m_bin} "
                    f"({bw.pos / (1024 ** 3):.2f} GiB body, {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )
            finally:
                os.close(m_fd)
                os.close(me_fd)

        bw.close()
        os.replace(body_tmp, cdir / "body.bin")

        ple_meta: dict[str, Any] = {}
        ple_table_spec: dict[str, Any] | None = None
        ple_head_dim = int(kv.get("qwen4exp.embedding_length_per_layer_input", 160))
        if ple_layer_id >= 0:
            ple_meta = {
                "multipliers": [int(x) if 0 <= int(x) < (1 << 63) else str(int(x) & 0xFFFFFFFFFFFFFFFF) for x in kv["qwen4exp.ple.layer_multipliers"]],
                "head_offsets": [int(x) for x in kv["qwen4exp.ple.head_offsets"]],
                "head_vocab_sizes": [int(x) for x in kv["qwen4exp.ple.head_vocab_sizes"]],
            }
            if not skip_ple:
                if ppath is None:
                    raise FileNotFoundError(f"Missing ple-fp8.gguf in {mpath} (pass --ple-gguf or --skip-ple)")
                pkv, pts = _read_gguf_metadata(ppath)
                pti = pts["per_layer_token_embd.weight"]
                ple_head_dim = int(pti.cols)
                ple_total_rows = int(pti.rows)
                ple_scale = float(pkv["strata.ple.scale"])
                if pti.qtype != GGML_NAME_TO_ID["F8_E4M3"]:
                    raise ValueError(f"Expected F8_E4M3 (24) in {ppath}, got qtype={pti.qtype}")
                ple_fd = os.open(str(ppath), os.O_RDONLY)

                def read_ple_chunk(r0: int, rc: int) -> bytes:
                    return _pread_file_exact(ple_fd, pti.file_offset + r0 * ple_head_dim, rc * ple_head_dim)

                ple_table_spec = _convert_fp8_ple_to_nvfp4(
                    ple_tmp,
                    ple_total_rows,
                    ple_head_dim,
                    ple_scale,
                    read_ple_chunk,
                    chunk_rows=ple_chunk_rows,
                    workers=ple_workers,
                    t_start=t_start,
                )
                os.replace(ple_tmp, cdir / "ple.bin")

        shards = ["body.bin", "ple.bin"] if ple_table_spec is not None else ["body.bin"]
        manifest = {
            "schema_version": "neutr_nvfp4_cache_v1",
            "source_format": "strata_pack",
            "shards": shards,
            "n_layers": n_layers,
            "n_linear": lin_idx,
            "n_full": full_idx,
            "hidden": H,
            "vocab": vocab,
            "hc_count": int(kv["qwen4exp.hyper_connection.count"]),
            "hc_lowrank": int(kv["qwen4exp.hyper_connection.low_rank"]),
            "n_heads": int(kv["qwen4exp.attention.head_count"]),
            "n_kv_heads": int(kv["qwen4exp.attention.head_count_kv"]),
            "head_dim": int(kv["qwen4exp.attention.key_length"]),
            "rotary_dim": int(kv["qwen4exp.rope.dimension_count"]),
            "rope_theta": float(kv["qwen4exp.rope.freq_base"]),
            "rms_eps": float(kv["qwen4exp.attention.layer_norm_rms_epsilon"]),
            "gdn_key_heads": int(kv["qwen4exp.ssm.group_count"]),
            "gdn_value_heads": int(kv["qwen4exp.ssm.time_step_rank"]),
            "gdn_key_dim": int(kv["qwen4exp.ssm.state_size"]),
            "gdn_value_dim": int(kv["qwen4exp.ssm.state_size"]),
            "gdn_conv_kernel": int(kv["qwen4exp.ssm.conv_kernel"]),
            "n_experts": n_experts,
            "n_experts_used": n_experts_used,
            "moe_inter": moe_inter,
            "shexp_inter": shexp_inter,
            "ple_layer_id": ple_layer_id,
            "ple_ngram_size": int(kv.get("qwen4exp.ple.ngram_size", 3)),
            "ple_heads_per_ngram": int(kv.get("qwen4exp.ple.heads_per_ngram", 8)),
            "ple_head_dim": ple_head_dim,
            "ple_conv_kernel": int(kv.get("qwen4exp.ple.conv_kernel", 4)),
            "ple_eos_token_id": int(kv.get("qwen4exp.ple.eos_token_id", 248044)),
            "ple_meta": ple_meta,
            "ple_table": ple_table_spec,
            "globals": global_specs,
            "layers": layers_man,
            "mtp": mtp_man,
        }
        _write_manifest_atomic(cdir, manifest)
        print(f"[NVFP4-PACK] Complete in {time.perf_counter() - t_start:.1f}s -> {cdir}", flush=True)
        return cdir
    finally:
        bw.close()
        for fd in (dense_fd, emb_fd, exp_fd, ple_fd):
            if fd >= 0:
                os.close(fd)
        if body_tmp.exists():
            body_tmp.unlink(missing_ok=True)
        if ple_tmp.exists():
            ple_tmp.unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# Mode B: HuggingFace ModelOpt NVFP4 Safetensors (`nvidia/Qwen3.8-Flash-Next-NVFP4`)
# -----------------------------------------------------------------------------

def pack_from_hf_safetensors(
    model_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    workers: int = 8,
    ple_workers: int = 12,
    ple_chunk_rows: int = 262144,
    include_mtp: bool = True,
    skip_ple: bool = False,
    force: bool = False,
    quant_dense: str = "none",
    nvfp4_lm_head: bool = False,
) -> Path:
    mpath = Path(model_dir)
    cdir = Path(cache_dir) if cache_dir is not None else (mpath / ".neutr_nvfp4_cache")
    if _check_existing_cache(cdir, force=force, skip_ple=skip_ple):
        return cdir

    cdir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    cfg_raw = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    tc = cfg_raw.get("text_config", cfg_raw)
    idx_raw = json.loads((mpath / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx_raw["weight_map"]

    n_layers = int(tc["num_hidden_layers"])
    full_interval = int(tc.get("full_attention_interval", 4))
    H = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    hc = int(tc["hc_count"])
    hc_lr = int(tc["hc_lowrank"])
    Hq = int(tc["num_attention_heads"])
    Hkv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    rot_factor = float(tc.get("rope_parameters", {}).get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    rotary_dim = int(round(hd * rot_factor))
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000000.0)))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    Hk = int(tc["linear_num_key_heads"])
    Hv = int(tc["linear_num_value_heads"])
    dk = int(tc["linear_key_head_dim"])
    dv = int(tc["linear_value_head_dim"])
    G_gdn = Hv // Hk
    gdn_conv_k = int(tc.get("linear_conv_kernel_dim", 4))
    n_experts = int(tc["num_experts"])
    n_experts_used = int(tc["num_experts_per_tok"])
    moe_inter = int(tc["moe_intermediate_size"])
    shexp_inter = int(tc["shared_expert_intermediate_size"])

    ple_layer_id = -1
    for il in range(n_layers):
        if f"model.language_model.layers.{il}.ple.key_proj.weight" in wm:
            ple_layer_id = il
            break

    open_files: dict[str, _RawSafeTensorsFile] = {}
    open_lock = threading.Lock()

    def get_sf(key: str) -> _RawSafeTensorsFile:
        fn = wm[key]
        with open_lock:
            sf = open_files.get(fn)
            if sf is None:
                sf = _RawSafeTensorsFile(mpath / fn)
                open_files[fn] = sf
            return sf

    def read_f32(key: str) -> np.ndarray:
        return get_sf(key).read_f32(key)

    def read_u8(key: str) -> np.ndarray:
        return get_sf(key).read_u8(key)

    def read_raw(key: str) -> tuple[bytes, list[int], str]:
        return get_sf(key).read_raw(key)

    body_tmp = cdir / f"body.bin.tmp.{os.getpid()}"
    ple_tmp = cdir / f"ple.bin.tmp.{os.getpid()}"
    bw = _BodyWriter(body_tmp)

    def write_norm(key: str, *, add_one: bool = True) -> dict[str, Any]:
        arr = read_f32(key).reshape(-1)
        if add_one:
            arr = arr + np.float32(1.0)
        return bw.write_f32_arr(arr)

    def write_bf16_or_f32_mat(key: str) -> dict[str, Any]:
        raw, shape, dtype = read_raw(key)
        rows, cols = (1, int(shape[0])) if len(shape) == 1 else (int(shape[0]), int(shape[1]))
        if dtype == "BF16":
            return bw.write(raw, GGML_NAME_TO_ID["BF16"], rows, cols, cols * 2)
        if dtype == "F32":
            return bw.write(raw, GGML_NAME_TO_ID["F32"], rows, cols, cols * 4)
        if dtype == "F16":
            return bw.write(raw, GGML_NAME_TO_ID["F16"], rows, cols, cols * 2)
        raise ValueError(f"Unsupported matrix dtype {dtype!r} for {key}")

    def load_nvfp4_mat(prefix: str, *, perm_rows_hv: int = 0, perm_cols_hv: bool = False) -> tuple[np.ndarray, int, int, int]:
        q_u8 = read_u8(prefix + ".weight")
        sc_u8 = read_u8(prefix + ".weight_scale")
        s2_val = float(read_f32(prefix + ".weight_scale_2").reshape(-1)[0])
        rows, half_cols = q_u8.shape
        cols = half_cols * 2
        if perm_cols_hv:
            q_u8 = np.ascontiguousarray(q_u8.reshape(rows, Hk, G_gdn, dv // 2).transpose(0, 2, 1, 3).reshape(rows, half_cols))
            sc_u8 = np.ascontiguousarray(sc_u8.reshape(rows, Hk, G_gdn, dv // 16).transpose(0, 2, 1, 3).reshape(rows, cols // 16))
        packed, rb = _pack_modelopt_nvfp4_rows(q_u8, sc_u8, s2_val)
        if perm_rows_hv == 1:
            packed = np.ascontiguousarray(packed.reshape(Hk, G_gdn, dv, rb).transpose(1, 0, 2, 3).reshape(rows, rb))
        elif perm_rows_hv == 2:
            packed = np.ascontiguousarray(packed.reshape(Hk, G_gdn, rb).transpose(1, 0, 2).reshape(rows, rb))
        elif perm_rows_hv == 3:
            qk_rows = 2 * Hk * dk
            v_part = packed[qk_rows:].reshape(Hk, G_gdn, dv, rb).transpose(1, 0, 2, 3).reshape(Hv * dv, rb)
            packed = np.ascontiguousarray(np.vstack([packed[:qk_rows], v_part]))
        return packed, rows, cols, rb

    def load_fp8_block128_as_nvfp4(prefix: str) -> tuple[np.ndarray, int, int, int]:
        w_u8 = read_u8(prefix + ".weight")
        sc_inv = read_f32(prefix + ".weight_scale_inv")
        rows, cols = w_u8.shape
        r_blk = rows // sc_inv.shape[0]
        c_blk = cols // sc_inv.shape[1]
        scale_full = np.repeat(np.repeat(sc_inv, r_blk, axis=0), c_blk, axis=1)
        w_f32 = _FP8_E4M3_LUT[w_u8] * scale_full
        packed, rb = _quantize_f32_to_nvfp4_rows(w_f32, per_row_s2=False)
        return packed, rows, cols, rb

    def write_linear(
        prefix: str,
        *,
        perm_rows_hv: int = 0,
        perm_cols_hv: bool = False,
        allow_quant_dense: bool = False,
    ) -> dict[str, Any]:
        if (prefix + ".weight_scale") in wm:
            packed, rows, cols, rb = load_nvfp4_mat(prefix, perm_rows_hv=perm_rows_hv, perm_cols_hv=perm_cols_hv)
            return bw.write(memoryview(packed).cast("B"), GGML_NAME_TO_ID["NVFP4"], rows, cols, rb)
        if quant_dense == "nvfp4" and allow_quant_dense:
            arr = read_f32(prefix + ".weight")
            rows, cols = arr.shape
            if perm_cols_hv:
                arr = np.ascontiguousarray(arr.reshape(rows, Hk, G_gdn, dv).transpose(0, 2, 1, 3).reshape(rows, cols))
            if perm_rows_hv == 1:
                arr = np.ascontiguousarray(arr.reshape(Hk, G_gdn, dv, cols).transpose(1, 0, 2, 3).reshape(rows, cols))
            elif perm_rows_hv == 2:
                arr = np.ascontiguousarray(arr.reshape(Hk, G_gdn, cols).transpose(1, 0, 2).reshape(rows, cols))
            elif perm_rows_hv == 3:
                qk_rows = 2 * Hk * dk
                v_part = arr[qk_rows:].reshape(Hk, G_gdn, dv, cols).transpose(1, 0, 2, 3).reshape(Hv * dv, cols)
                arr = np.ascontiguousarray(np.vstack([arr[:qk_rows], v_part]))
            if (cols % 16) == 0:
                qdata, rb_nv = _quantize_f32_to_nvfp4_rows(arr, per_row_s2=False)
                return bw.write(memoryview(qdata).cast("B"), GGML_NAME_TO_ID["NVFP4"], rows, cols, rb_nv)
            return bw.write_f32_arr(arr)
        if perm_rows_hv or perm_cols_hv:
            raw, shape, dtype = read_raw(prefix + ".weight")
            rows, cols = int(shape[0]), int(shape[1])
            dt_np = np.uint16 if dtype in ("BF16", "F16") else np.float32
            arr = np.frombuffer(raw, dtype=dt_np).reshape(rows, cols)
            if perm_cols_hv:
                arr = np.ascontiguousarray(arr.reshape(rows, Hk, G_gdn, dv).transpose(0, 2, 1, 3).reshape(rows, cols))
            if perm_rows_hv == 1:
                arr = np.ascontiguousarray(arr.reshape(Hk, G_gdn, dv, cols).transpose(1, 0, 2, 3).reshape(rows, cols))
            elif perm_rows_hv == 2:
                arr = np.ascontiguousarray(arr.reshape(Hk, G_gdn, cols).transpose(1, 0, 2).reshape(rows, cols))
            elif perm_rows_hv == 3:
                qk_rows = 2 * Hk * dk
                v_part = arr[qk_rows:].reshape(Hk, G_gdn, dv, cols).transpose(1, 0, 2, 3).reshape(Hv * dv, cols)
                arr = np.ascontiguousarray(np.vstack([arr[:qk_rows], v_part]))
            rb = cols * (2 if dtype in ("BF16", "F16") else 4)
            return bw.write(memoryview(arr).cast("B"), GGML_NAME_TO_ID[dtype], rows, cols, rb)
        return write_bf16_or_f32_mat(prefix + ".weight")

    def pack_experts_stack(layer_prefix: str, proj_name: str, rows: int, cols: int) -> tuple[bytes, int]:
        rb = nvfp4_row_layout(cols)[2]
        out = np.empty((n_experts, rows, rb), dtype=np.uint8)
        eff_w = max(1, min(workers, n_experts))

        def do_one(e: int) -> None:
            ep = f"{layer_prefix}mlp.experts.{e}.{proj_name}"
            if (ep + ".weight_scale") in wm:
                packed, er, ec, erb = load_nvfp4_mat(ep)
            elif (ep + ".weight_scale_inv") in wm:
                packed, er, ec, erb = load_fp8_block128_as_nvfp4(ep)
            else:
                raise KeyError(f"Unsupported expert quant format for {ep}")
            if er != rows or ec != cols or erb != rb:
                raise AssertionError(f"Expert shape mismatch for {ep}: ({er},{ec},{erb}) != ({rows},{cols},{rb})")
            out[e] = packed

        if eff_w == 1:
            for e in range(n_experts):
                do_one(e)
        else:
            with ThreadPoolExecutor(max_workers=eff_w) as ex:
                list(ex.map(do_one, range(n_experts)))
        return out.tobytes(), rb

    try:
        print(f"[NVFP4-PACK] Packing HF safetensors {mpath} -> {cdir} (workers={workers}) ...", flush=True)
        global_specs = {
            "tok_embd": write_bf16_or_f32_mat("model.language_model.embed_tokens.weight"),
            "lm_head": (
                write_linear("lm_head", allow_quant_dense=False)
                if ("lm_head.weight_scale" in wm or not (nvfp4_lm_head or quant_dense == "nvfp4"))
                else (lambda raw, sh, dt: (
                    lambda qb, rb_nv: bw.write(qb, GGML_NAME_TO_ID["NVFP4"], int(sh[0]), int(sh[1]), rb_nv)
                )(*_quantize_gguf_matrix_to_nvfp4_bytes(
                    raw, GGML_NAME_TO_ID[dt], int(sh[0]), int(sh[1]),
                    int(sh[1]) * (2 if dt in ("BF16", "F16") else 4),
                    per_row_s2=False,
                )))(*read_raw("lm_head.weight"))
            ),
            "hc_head_norm": write_norm("model.language_model.hyper_connection_mixer.hc_norm.weight", add_one=True),
            "hc_head_down": write_bf16_or_f32_mat("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"),
            "hc_head_up": write_bf16_or_f32_mat("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"),
        }

        ple_meta: dict[str, Any] = {}
        layers_man: list[dict[str, Any]] = []
        moe_gu_in_s2: list[float] = [0.0] * n_layers
        moe_down_in_s2: list[float] = [0.0] * (n_layers * n_experts)
        lin_idx = 0
        full_idx = 0
        nvfp4_id = GGML_NAME_TO_ID["NVFP4"]

        for il in range(n_layers):
            is_full = ((il + 1) % full_interval) == 0
            p = f"model.language_model.layers.{il}."
            lm: dict[str, Any] = {
                "is_full": 1 if is_full else 0,
                "is_ple": 1 if il == ple_layer_id else 0,
                "state_index": full_idx if is_full else lin_idx,
            }
            if is_full:
                full_idx += 1
            else:
                lin_idx += 1

            lm["hc_attn_norm"] = write_norm(p + "attn_hyper_connection.hc_norm.weight", add_one=True)
            lm["hc_attn_down"] = write_bf16_or_f32_mat(p + "attn_hyper_connection.input_mix_weight_down.weight")
            lm["hc_attn_up"] = write_bf16_or_f32_mat(p + "attn_hyper_connection.input_mix_weight_up.weight")
            lm["hc_attn_inject"] = write_bf16_or_f32_mat(p + "attn_hyper_connection.block_inject_weight.weight")
            lm["hc_ffn_norm"] = write_norm(p + "mlp_hyper_connection.hc_norm.weight", add_one=True)
            lm["hc_ffn_down"] = write_bf16_or_f32_mat(p + "mlp_hyper_connection.input_mix_weight_down.weight")
            lm["hc_ffn_up"] = write_bf16_or_f32_mat(p + "mlp_hyper_connection.input_mix_weight_up.weight")
            lm["hc_ffn_inject"] = write_bf16_or_f32_mat(p + "mlp_hyper_connection.block_inject_weight.weight")

            if lm["is_ple"]:
                lm["ple_key"] = write_linear(p + "ple.key_proj")
                lm["ple_value"] = write_linear(p + "ple.value_proj")
                lm["ple_norm_key"] = write_norm(p + "ple.norm_key.weight", add_one=True)
                lm["ple_norm_query"] = write_norm(p + "ple.norm_query.weight", add_one=True)
                lm["ple_norm_conv"] = write_norm(p + "ple.norm_conv.weight", add_one=True)
                pc = read_f32(p + "ple.conv1d.weight").reshape(hc * H, int(tc.get("ple_conv_kernel_size", 4)))
                lm["ple_conv1d"] = bw.write_f32_arr(pc)
                for mk, sk in (
                    ("multipliers", p + "ple.ple_embedding.layer_multipliers"),
                    ("head_offsets", p + "ple.ple_embedding.ngram_heads_offsets"),
                    ("head_vocab_sizes", p + "ple.ple_embedding.ngram_heads_vocab_sizes"),
                ):
                    vals = get_sf(sk).read_i64(sk).reshape(-1)
                    if mk == "multipliers":
                        ple_meta[mk] = [int(x) if 0 <= int(x) < (1 << 63) else str(int(x) & 0xFFFFFFFFFFFFFFFF) for x in vals]
                    else:
                        ple_meta[mk] = [int(x) for x in vals]

            if not is_full:
                lm["ssm_qkv"] = write_linear(p + "linear_attn.in_proj_qkv", perm_rows_hv=3, allow_quant_dense=True)
                lm["ssm_gate"] = write_linear(p + "linear_attn.in_proj_z", perm_rows_hv=1, allow_quant_dense=True)
                lm["ssm_beta"] = write_linear(p + "linear_attn.in_proj_b", perm_rows_hv=2)
                lm["ssm_alpha"] = write_linear(p + "linear_attn.in_proj_a", perm_rows_hv=2)
                conv_f = read_f32(p + "linear_attn.conv1d.weight").reshape(2 * Hk * dk + Hv * dv, gdn_conv_k)
                qk_r = 2 * Hk * dk
                v_conv = conv_f[qk_r:].reshape(Hk, G_gdn, dv, gdn_conv_k).transpose(1, 0, 2, 3).reshape(Hv * dv, gdn_conv_k)
                lm["ssm_conv1d"] = bw.write_f32_arr(np.vstack([conv_f[:qk_r], v_conv]))
                dt_f = read_f32(p + "linear_attn.dt_bias").reshape(Hk, G_gdn).T.reshape(Hv)
                lm["ssm_dt"] = bw.write_f32_arr(dt_f)
                a_f = (-np.exp(read_f32(p + "linear_attn.A_log"))).reshape(Hk, G_gdn).T.reshape(Hv)
                lm["ssm_a"] = bw.write_f32_arr(a_f)
                # linear_attn.norm.weight is NOT zero-centered (must remain add_one=False).
                lm["ssm_norm"] = write_norm(p + "linear_attn.norm.weight", add_one=False)
                lm["ssm_out"] = write_linear(p + "linear_attn.out_proj", perm_cols_hv=True, allow_quant_dense=True)
            else:
                lm["attn_q"] = write_linear(p + "self_attn.q_proj", allow_quant_dense=True)
                lm["attn_k"] = write_linear(p + "self_attn.k_proj", allow_quant_dense=True)
                lm["attn_v"] = write_linear(p + "self_attn.v_proj", allow_quant_dense=True)
                lm["attn_o"] = write_linear(p + "self_attn.o_proj", allow_quant_dense=True)
                lm["attn_q_norm"] = write_norm(p + "self_attn.q_norm.weight", add_one=True)
                lm["attn_k_norm"] = write_norm(p + "self_attn.k_norm.weight", add_one=True)

            lm["ffn_gate_inp"] = write_bf16_or_f32_mat(p + "mlp.gate.weight")
            g_buf, rb_gu = pack_experts_stack(p, "gate_proj", moe_inter, H)
            u_buf, _ = pack_experts_stack(p, "up_proj", moe_inter, H)
            d_buf, rb_dn = pack_experts_stack(p, "down_proj", H, moe_inter)
            lm["ffn_gate_exps"] = bw.write(g_buf, nvfp4_id, moe_inter, H, rb_gu, n_exp=n_experts)
            lm["ffn_up_exps"] = bw.write(u_buf, nvfp4_id, moe_inter, H, rb_gu, n_exp=n_experts)
            lm["ffn_down_exps"] = bw.write(d_buf, nvfp4_id, H, moe_inter, rb_dn, n_exp=n_experts)
            # Capture calibrated ModelOpt per-expert input_scale (amax / 2688.0) when present
            gu_layer_max = 0.0
            for e in range(n_experts):
                ep = f"{p}mlp.experts.{e}."
                for gkey in (ep + "gate_proj.input_scale", ep + "up_proj.input_scale"):
                    if gkey in wm:
                        gu_scale_v = float(read_f32(gkey).reshape(-1)[0])
                        if math.isfinite(gu_scale_v) and 0.0 < gu_scale_v <= 64.0 and gu_scale_v > gu_layer_max:
                            gu_layer_max = gu_scale_v
                dkey = ep + "down_proj.input_scale"
                if dkey in wm:
                    dn_scale_v = float(read_f32(dkey).reshape(-1)[0])
                    if math.isfinite(dn_scale_v) and 0.0 < dn_scale_v <= 64.0:
                        moe_down_in_s2[il * n_experts + e] = dn_scale_v
            moe_gu_in_s2[il] = gu_layer_max
            lm["ffn_gate_inp_shexp"] = bw.write_f32_arr(read_f32(p + "mlp.shared_expert_gate.weight").reshape(H))
            lm["ffn_gate_shexp"] = write_linear(p + "mlp.shared_expert.gate_proj", allow_quant_dense=True)
            lm["ffn_up_shexp"] = write_linear(p + "mlp.shared_expert.up_proj", allow_quant_dense=True)
            lm["ffn_down_shexp"] = write_linear(p + "mlp.shared_expert.down_proj", allow_quant_dense=True)
            layers_man.append(lm)

            if (il + 1) % 8 == 0 or il == n_layers - 1:
                print(
                    f"[NVFP4-PACK] Layer {il + 1}/{n_layers} written "
                    f"({bw.pos / (1024 ** 3):.2f} GiB, {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

        # Pack MTP Layer 48 if present (handles both ModelOpt NVFP4 and FP8 block-128 experts)
        mtp_man: dict[str, Any] | None = None
        if include_mtp and "mtp.fc_embedding.weight" in wm:
            mtp_man = {
                "mtp_enorm": write_norm("mtp.pre_fc_norm_embedding.weight", add_one=True),
                "mtp_hnorm": write_norm("mtp.pre_fc_norm_hidden.weight", add_one=True),
            }
            if "mtp.fc_embedding.weight_scale" in wm:
                emb_p, er, ec, erb = load_nvfp4_mat("mtp.fc_embedding")
                hid_p, hr, hc_c, hrb = load_nvfp4_mat("mtp.fc_hidden")
                if (er, ec, erb) != (hr, hc_c, hrb):
                    raise ValueError("MTP NVFP4 fc_embedding/fc_hidden mismatch")
                eh_side = np.ascontiguousarray(np.concatenate([emb_p, hid_p], axis=1))
                mtp_man["mtp_eh_proj"] = bw.write(memoryview(eh_side).cast("B"), nvfp4_id, er, 2 * ec, 2 * erb)
            else:
                er_raw, e_sh, e_dt = read_raw("mtp.fc_embedding.weight")
                hr_raw, h_sh, h_dt = read_raw("mtp.fc_hidden.weight")
                if e_sh != h_sh or e_dt != h_dt:
                    raise ValueError("MTP dense fc_embedding/fc_hidden mismatch")
                dt_bytes = 2 if e_dt in ("BF16", "F16") else 4
                er, ec = int(e_sh[0]), int(e_sh[1])
                e_rb = ec * dt_bytes
                emb_m = np.frombuffer(er_raw, dtype=np.uint8).reshape(er, e_rb)
                hid_m = np.frombuffer(hr_raw, dtype=np.uint8).reshape(er, e_rb)
                eh_side = np.ascontiguousarray(np.concatenate([emb_m, hid_m], axis=1))
                mtp_man["mtp_eh_proj"] = bw.write(memoryview(eh_side).cast("B"), GGML_NAME_TO_ID[e_dt], er, 2 * ec, 2 * e_rb)

            mtp_man["mtp_hc_head_norm"] = write_norm("mtp.hyper_connection_mixer.hc_norm.weight", add_one=True)
            mtp_man["mtp_hc_head_down"] = write_bf16_or_f32_mat("mtp.hyper_connection_mixer.input_mix_weight_down.weight")
            mtp_man["mtp_hc_head_up"] = write_bf16_or_f32_mat("mtp.hyper_connection_mixer.input_mix_weight_up.weight")

            mp = "mtp.layers.0."
            ml: dict[str, Any] = {
                "is_full": 1,
                "is_ple": 0,
                "state_index": 0,
                "hc_attn_norm": write_norm(mp + "attn_hyper_connection.hc_norm.weight", add_one=True),
                "hc_attn_down": write_bf16_or_f32_mat(mp + "attn_hyper_connection.input_mix_weight_down.weight"),
                "hc_attn_up": write_bf16_or_f32_mat(mp + "attn_hyper_connection.input_mix_weight_up.weight"),
                "hc_attn_inject": write_bf16_or_f32_mat(mp + "attn_hyper_connection.block_inject_weight.weight"),
                "hc_ffn_norm": write_norm(mp + "mlp_hyper_connection.hc_norm.weight", add_one=True),
                "hc_ffn_down": write_bf16_or_f32_mat(mp + "mlp_hyper_connection.input_mix_weight_down.weight"),
                "hc_ffn_up": write_bf16_or_f32_mat(mp + "mlp_hyper_connection.input_mix_weight_up.weight"),
                "hc_ffn_inject": write_bf16_or_f32_mat(mp + "mlp_hyper_connection.block_inject_weight.weight"),
                "attn_q": write_linear(mp + "self_attn.q_proj"),
                "attn_k": write_linear(mp + "self_attn.k_proj"),
                "attn_v": write_linear(mp + "self_attn.v_proj"),
                "attn_o": write_linear(mp + "self_attn.o_proj"),
                "attn_q_norm": write_norm(mp + "self_attn.q_norm.weight", add_one=True),
                "attn_k_norm": write_norm(mp + "self_attn.k_norm.weight", add_one=True),
                "ffn_gate_inp": write_bf16_or_f32_mat(mp + "mlp.gate.weight"),
            }
            mg_buf, rb_gu = pack_experts_stack(mp, "gate_proj", moe_inter, H)
            mu_buf, _ = pack_experts_stack(mp, "up_proj", moe_inter, H)
            md_buf, rb_dn = pack_experts_stack(mp, "down_proj", H, moe_inter)
            ml["ffn_gate_exps"] = bw.write(mg_buf, nvfp4_id, moe_inter, H, rb_gu, n_exp=n_experts)
            ml["ffn_up_exps"] = bw.write(mu_buf, nvfp4_id, moe_inter, H, rb_gu, n_exp=n_experts)
            ml["ffn_down_exps"] = bw.write(md_buf, nvfp4_id, H, moe_inter, rb_dn, n_exp=n_experts)
            ml["ffn_gate_inp_shexp"] = bw.write_f32_arr(read_f32(mp + "mlp.shared_expert_gate.weight").reshape(H))
            ml["ffn_gate_shexp"] = write_linear(mp + "mlp.shared_expert.gate_proj")
            ml["ffn_up_shexp"] = write_linear(mp + "mlp.shared_expert.up_proj")
            ml["ffn_down_shexp"] = write_linear(mp + "mlp.shared_expert.down_proj")
            mtp_man["mtp_layer"] = ml
            print(
                f"[NVFP4-PACK] MTP layer written ({bw.pos / (1024 ** 3):.2f} GiB body, "
                f"{time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

        bw.close()
        os.replace(body_tmp, cdir / "body.bin")

        # Pack external PLE table -> contiguous `ple.bin` (`GGML_NVFP4`, 96 B/row)
        ple_table_spec: dict[str, Any] | None = None
        ple_head_dim = int(tc.get("ple_embed_dim", 2560)) // max(
            1, (int(tc.get("ngram_size", 3)) - 1) * int(tc.get("heads_per_ngram", 8))
        )
        if ple_layer_id >= 0 and not skip_ple:
            ple_nvfp4_idx = mpath / "ple_nvfp4" / "index.json"
            fp8_scale_key = f"model.language_model.layers.{ple_layer_id}.ple.ple_embedding.ngram_embedding.weight_scale"
            if ple_nvfp4_idx.is_file():
                ple_dir = mpath / "ple_nvfp4"
                ple_idx = json.loads(ple_nvfp4_idx.read_text(encoding="utf-8"))
                ple_s2 = float(ple_idx["weight_scale_2"])
                ple_head_dim = int(ple_idx["embedding_dim"])
                ple_total_rows = int(ple_idx["total_rows"])
                ple_rb = nvfp4_row_layout(ple_head_dim)[2]
                written_rows = 0
                print(f"[NVFP4-PACK] Packing {len(ple_idx['shards'])} pre-quantized PLE NVFP4 shards ...", flush=True)
                with open(ple_tmp, "wb") as f_ple:
                    for si, sh in enumerate(ple_idx["shards"]):
                        psf = _RawSafeTensorsFile(ple_dir / sh["file"])
                        try:
                            pq = psf.read_u8("weight")
                            psc = psf.read_u8("weight_scale")
                        finally:
                            psf.close()
                        packed_p, prb = _pack_modelopt_nvfp4_rows(pq, psc, ple_s2)
                        if prb != ple_rb:
                            raise AssertionError(f"PLE row_bytes mismatch: {prb} != {ple_rb}")
                        f_ple.write(memoryview(packed_p).cast("B"))
                        written_rows += packed_p.shape[0]
                if written_rows != ple_total_rows:
                    raise AssertionError(f"PLE row count mismatch: {written_rows} != {ple_total_rows}")
                os.replace(ple_tmp, cdir / "ple.bin")
                ple_table_spec = _tensor_spec(1, nvfp4_id, ple_total_rows, ple_head_dim, ple_rb, 0, ple_total_rows * ple_rb)
            elif fp8_scale_key in wm:
                sc_raw, _, sc_dt = read_raw(fp8_scale_key)
                if sc_dt == "BF16":
                    ple_scale = _bf16_scalar_to_f32(np.frombuffer(sc_raw, dtype=np.uint16))
                else:
                    ple_scale = float(read_f32(fp8_scale_key).reshape(-1)[0])
                prefix = f"model.language_model.layers.{ple_layer_id}.ple.ple_embedding.ngram_embedding.shard_"
                shard_items = []
                for k in wm:
                    if k.startswith(prefix) and k.endswith(".weight"):
                        si = int(k[len(prefix) : -len(".weight")])
                        shard_items.append((si, k))
                shard_items.sort(key=lambda x: x[0])
                if not shard_items:
                    raise FileNotFoundError(f"No PLE shard tensors found under {prefix}*")

                # Build cumulative row ranges across shards.
                shard_ranges: list[tuple[int, int, str]] = []
                total_rows = 0
                for _, k in shard_items:
                    m = get_sf(k).meta(k)
                    sr, sc = int(m["shape"][0]), int(m["shape"][1])
                    ple_head_dim = sc
                    shard_ranges.append((total_rows, total_rows + sr, k))
                    total_rows += sr

                def read_ple_chunk(r0: int, rc: int) -> bytes:
                    end = r0 + rc
                    parts = []
                    for s0, s1, sk in shard_ranges:
                        if s1 <= r0:
                            continue
                        if s0 >= end:
                            break
                        lo = max(r0, s0) - s0
                        hi = min(end, s1) - s0
                        parts.append(get_sf(sk).read_slice_bytes(sk, lo * ple_head_dim, (hi - lo) * ple_head_dim))
                    return parts[0] if len(parts) == 1 else b"".join(parts)

                ple_table_spec = _convert_fp8_ple_to_nvfp4(
                    ple_tmp,
                    total_rows,
                    ple_head_dim,
                    ple_scale,
                    read_ple_chunk,
                    chunk_rows=ple_chunk_rows,
                    workers=ple_workers,
                    t_start=t_start,
                )
                os.replace(ple_tmp, cdir / "ple.bin")
            else:
                raise FileNotFoundError(f"Neither ple_nvfp4/index.json nor {fp8_scale_key} found in {mpath}")

        shards = ["body.bin", "ple.bin"] if ple_table_spec is not None else ["body.bin"]
        manifest = {
            "schema_version": "neutr_nvfp4_cache_v1",
            "source_format": "hf_modelopt_safetensors",
            "shards": shards,
            "n_layers": n_layers,
            "n_linear": lin_idx,
            "n_full": full_idx,
            "hidden": H,
            "vocab": vocab,
            "hc_count": hc,
            "hc_lowrank": hc_lr,
            "n_heads": Hq,
            "n_kv_heads": Hkv,
            "head_dim": hd,
            "rotary_dim": rotary_dim,
            "rope_theta": rope_theta,
            "rms_eps": rms_eps,
            "gdn_key_heads": Hk,
            "gdn_value_heads": Hv,
            "gdn_key_dim": dk,
            "gdn_value_dim": dv,
            "gdn_conv_kernel": gdn_conv_k,
            "n_experts": n_experts,
            "n_experts_used": n_experts_used,
            "moe_inter": moe_inter,
            "shexp_inter": shexp_inter,
            "ple_layer_id": ple_layer_id,
            "ple_ngram_size": int(tc.get("ngram_size", 3)),
            "ple_heads_per_ngram": int(tc.get("heads_per_ngram", 8)),
            "ple_head_dim": ple_head_dim,
            "ple_conv_kernel": int(tc.get("ple_conv_kernel_size", 4)),
            "ple_eos_token_id": int(tc.get("eos_token_id", 248044)),
            "ple_meta": ple_meta,
            "ple_table": ple_table_spec,
            "globals": global_specs,
            "layers": layers_man,
            "mtp": mtp_man,
        }
        if write_moe_input_scales_bin(cdir / "moe_input_scales.bin", n_layers, n_experts, moe_gu_in_s2, moe_down_in_s2):
            pos_dn = [v for v in moe_down_in_s2 if v > 0.0]
            pos_gu = [v for v in moe_gu_in_s2 if v > 0.0]
            print(
                f"[NVFP4-PACK] Wrote calibrated moe_input_scales.bin "
                f"(down={len(pos_dn)}/{n_layers * n_experts}, gu={len(pos_gu)}/{n_layers})",
                flush=True,
            )
        _write_manifest_atomic(cdir, manifest)
        print(f"[NVFP4-PACK] Complete in {time.perf_counter() - t_start:.1f}s -> {cdir}", flush=True)
        return cdir
    finally:
        bw.close()
        for sf in open_files.values():
            sf.close()
        if body_tmp.exists():
            body_tmp.unlink(missing_ok=True)
        if ple_tmp.exists():
            ple_tmp.unlink(missing_ok=True)


_MOE_INPUT_SCALES_MAGIC = 0x53494D4E  # "NMIS"
_MOE_INPUT_SCALES_VERSION = 1


def write_moe_input_scales_bin(
    path: Path,
    n_layers: int,
    n_experts: int,
    gu_s2: list[float],
    down_s2: list[float],
) -> bool:
    """Atomically write calibrated per-expert MoE input_scale sidecar (<cache_dir>/moe_input_scales.bin)."""
    if n_layers <= 0 or n_experts <= 0:
        raise ValueError("n_layers and n_experts must be positive")
    if len(gu_s2) != n_layers or len(down_s2) != n_layers * n_experts:
        raise ValueError("input_scale array length mismatch")
    for v in gu_s2:
        if not math.isfinite(v) or v < 0.0 or v > 64.0:
            raise ValueError(f"invalid gu input_scale: {v}")
    for v in down_s2:
        if not math.isfinite(v) or v < 0.0 or v > 64.0:
            raise ValueError(f"invalid down input_scale: {v}")
    if not any(v > 0.0 for v in gu_s2) and not any(v > 0.0 for v in down_s2):
        return False
    tmp_path = path.with_name(path.name + ".tmp")
    hdr = struct.pack("<4I", _MOE_INPUT_SCALES_MAGIC, _MOE_INPUT_SCALES_VERSION, n_layers, n_experts)
    gu_arr = np.asarray(gu_s2, dtype="<f4")
    dn_arr = np.asarray(down_s2, dtype="<f4")
    try:
        with open(tmp_path, "wb") as fp:
            fp.write(hdr)
            fp.write(gu_arr.tobytes())
            fp.write(dn_arr.tobytes())
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return True


def read_moe_input_scales_bin(path: Path) -> tuple[int, int, list[float], list[float]]:
    """Read and validate a calibrated MoE input_scale sidecar written by write_moe_input_scales_bin."""
    raw = path.read_bytes()
    if len(raw) < 16:
        raise ValueError("moe_input_scales.bin truncated header")
    magic, version, n_layers, n_experts = struct.unpack("<4I", raw[:16])
    if magic != _MOE_INPUT_SCALES_MAGIC or version != _MOE_INPUT_SCALES_VERSION:
        raise ValueError(f"unsupported moe_input_scales.bin header: magic=0x{magic:08x} version={version}")
    expect_len = 16 + (n_layers + n_layers * n_experts) * 4
    if len(raw) != expect_len:
        raise ValueError(f"moe_input_scales.bin size mismatch: got {len(raw)}, expected {expect_len}")
    gu_off = 16
    dn_off = gu_off + n_layers * 4
    gu_s2 = np.frombuffer(raw[gu_off:dn_off], dtype="<f4").astype(float).tolist()
    down_s2 = np.frombuffer(raw[dn_off:], dtype="<f4").astype(float).tolist()
    return int(n_layers), int(n_experts), gu_s2, down_s2


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pack Qwen3.8-Flash-Next NVFP4 public HF weights into .neutr_nvfp4_cache.",
    )
    ap.add_argument("model_dir", type=Path, help="Downloaded HF repo directory")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Output cache dir (default: <model_dir>/.neutr_nvfp4_cache)")
    ap.add_argument("--from-strata-pack", action="store_true", help="Force Strata pack mode (Maximilian228/*-Strata)")
    ap.add_argument("--dense-gguf", default=None, help="Override *-dense.gguf path in Strata pack mode")
    ap.add_argument("--embd-gguf", default=None, help="Override token-embd-bf16.gguf path in Strata pack mode")
    ap.add_argument("--ple-gguf", default=None, help="Override ple-fp8.gguf path in Strata pack mode")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads for routed expert packing")
    ap.add_argument("--ple-workers", type=int, default=min(12, os.cpu_count() or 4), help="Worker threads for FP8 PLE -> NVFP4 conversion")
    ap.add_argument("--ple-chunk-rows", type=int, default=262144, help="Rows per PLE conversion chunk")
    ap.add_argument("--no-mtp", action="store_true", help="Skip packing MTP Layer 48")
    ap.add_argument("--rt-tuned", action="store_true", help="Use mtp/rt-tuned/dense.bin when present in Strata pack mode")
    ap.add_argument("--skip-ple", action="store_true", help="Skip generating ple.bin (metadata still written)")
    ap.add_argument("--allow-stub-tokenizer", action="store_true", help="Allow stub/missing-vocab tokenizer.json with a warning in Strata pack mode")
    ap.add_argument("--nvfp4-lm-head", action="store_true", help="Quantize globals.lm_head (Q8_0/F16/BF16/F32) to GGML_NVFP4 (~300-700 MiB VRAM savings)")
    ap.add_argument("--quant-dense", choices=("none", "nvfp4"), default="none", help="In HF safetensors mode, quantize unquantized BF16/F16/F32 dense/shexp/lm_head projections to GGML_NVFP4 (saves ~4.5 GiB on nvidia/Qwen4-35B-A3B-NVFP4)")
    ap.add_argument("--force", action="store_true", help="Rebuild cache even if manifest.json already exists")
    args = ap.parse_args()

    mpath = args.model_dir.resolve()
    auto_strata = (mpath / "pack" / "experts.bin").is_file() and (mpath / "pack" / "native_experts.txt").is_file()
    if args.from_strata_pack or auto_strata:
        pack_from_strata_pack(
            mpath,
            cache_dir=args.cache_dir,
            dense_gguf=args.dense_gguf,
            embd_gguf=args.embd_gguf,
            ple_gguf=args.ple_gguf,
            workers=args.workers,
            ple_workers=args.ple_workers,
            ple_chunk_rows=args.ple_chunk_rows,
            include_mtp=not args.no_mtp,
            use_rt_tuned=args.rt_tuned,
            skip_ple=args.skip_ple,
            force=args.force,
            allow_stub_tokenizer=args.allow_stub_tokenizer,
            nvfp4_lm_head=args.nvfp4_lm_head,
        )
    else:
        pack_from_hf_safetensors(
            mpath,
            cache_dir=args.cache_dir,
            workers=args.workers,
            ple_workers=args.ple_workers,
            ple_chunk_rows=args.ple_chunk_rows,
            include_mtp=not args.no_mtp,
            skip_ple=args.skip_ple,
            force=args.force,
            quant_dense=args.quant_dense,
            nvfp4_lm_head=args.nvfp4_lm_head,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
