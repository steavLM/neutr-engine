#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tier 4B: Cross-Expert Shared-Basis + Low-Rank Residual MoE Factorizer, Spectral Analyzer & SBM1 Packer.

Factorizes Qwen4-35B-A3B routed MoE experts (`H=2048, I=512, E=256, top-8, 40L`) as:
    W_gu_e   = alpha_gu[e] * W_gu_base + U_gu[e] @ V_gu[e]^T    (1024 x 2048, stacked [gate; up])
    W_down_e = alpha_dn[e] * W_dn_base + U_dn[e] @ V_dn[e]^T    (2048 x 512)

Exploiting the Down-projection algebraic factorization:
    sum_{e in topK} g_e (alpha_dn[e] W_dn_base + U_dn[e] V_dn[e]^T) h_e
      = W_dn_base @ (sum_{e in topK} (g_e alpha_dn[e]) h_e) + sum_{e in topK} g_e U_dn[e] (V_dn[e]^T h_e)
so W_dn_base multiplies ONLY ONE vector per token (M x 512), NOT K*M vectors!

Binary format (`SBM1` v1, 64-byte aligned, matches `strata_shared_basis_moe.cuh` verbatim):
  - Shared bases `W_gu_base` [2I, H] and `W_dn_base` [H, I]: Planar-P6 NVFP4 (4.375 bpw)
  - Per-expert right factors `V_gu[e]` [r_gu, H] and `V_dn[e]` [r_dn, I]: Planar-P6 NVFP4 (4.375 bpw)
  - Per-expert left factors  `U_gu[e]` [2I, r_gu] and `U_dn[e]` [H, r_dn]: Planar-S8 NVFP4 (4.500 bpw)
  - Per-expert scales: s2_{v_gu, u_gu, v_dn, u_dn}[E], alpha_{gu, dn}[E], bo_{v_gu, v_dn}[E]

Modes:
  --analyze         Measure exact cross-expert centroid/PC1, Frobenius-SVD vs Fisher-SVD spectra on body.bin
  --pack OUT.sbm1   Factorize & quantize layers from .neutr_nvfp4_cache into a `.sbm1` binary pack
  --verify IN.sbm1  Validate `.sbm1` binary layout, bounds, and dequantization sanity
  --distill-recover Run/export post-factorization self-distillation recovery stage (trains W_base + U_e, V_e)
  --self-test       Fast unit test verifying P6/S8 NVFP4 quantizers, SBM1 round-trip, and Down algebraic identity
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


# =============================================================================
# SBM1 v1 / v2 Binary Format Constants (MUST match strata_shared_basis_moe.cuh)
# =============================================================================

SBM1_MAGIC = b"SBM1"
SBM1_VERSION = 1
SBM1_VERSION_V2 = 2
SBM1_MAX_LAYERS = 128
SBM1_MAX_RANK = 256
SBM1_BASE_QTYPE_P6 = 1   # Planar-P6 NVFP4 (4.375 bpw)
SBM1_UV_QTYPE_P6S8 = 1   # V: Planar-P6 (4.375 bpw), U: Planar-S8 (4.500 bpw)

SBM1_FLAG_HAS_ALPHA = 1 << 0
SBM1_FLAG_FISHER_SVD = 1 << 1
SBM1_FLAG_DISTILL_RECOVERED = 1 << 2
SBM1_FLAG_SPARSE_OUTLIERS = 1 << 3
SBM1_FLAG_VAR_RANK_V2 = 1 << 4

# Sbm1Header (64 B):
#   magic[4], version, n_layers, hidden, moe_inter, n_experts,
#   rank_gu (v1: uniform, v2: max), rank_dn (v1: uniform, v2: max),
#   flags, base_qtype, uv_qtype, reserved0,
#   total_payload_bytes(u64), reserved[8]
SBM1_HEADER_STRUCT = struct.Struct("<4sIIIIIIIIIIIQ8x")
assert SBM1_HEADER_STRUCT.size == 64

# Sbm1HeaderV2 extension (512 B): rank_gu_per_layer[128] (u16), rank_dn_per_layer[128] (u16)
# Combined Sbm1HeaderV2 = 64 + 512 = 576 B (64-byte aligned!)
SBM1_HEADER_V2_RANKS_STRUCT = struct.Struct(f"<{SBM1_MAX_LAYERS}H{SBM1_MAX_LAYERS}H")
SBM1_HEADER_V2_BYTES = SBM1_HEADER_STRUCT.size + SBM1_HEADER_V2_RANKS_STRUCT.size
assert SBM1_HEADER_V2_BYTES == 576

# Sbm1LayerEntry (128 B):
#   8 x u64 offsets/layer_bytes,
#   f32 s2_w_gu_base, f32 s2_w_dn_base,
#   u8 bo_w_gu_base, u8 bo_w_dn_base, 6B pad,
#   u32 stride_v_gu, u32 stride_u_gu, u32 stride_v_dn, u32 stride_u_dn,
#   32B reserved
SBM1_LAYER_STRUCT = struct.Struct("<8QffBB6x4I32x")
assert SBM1_LAYER_STRUCT.size == 128


def align64(x: int) -> int:
    return (x + 63) & ~63


def p6_s6_row_bytes(cols: int) -> int:
    if cols <= 0 or (cols & 63) != 0:
        raise ValueError(f"Planar-P6 requires cols > 0 and cols % 64 == 0, got {cols}")
    return ((cols >> 4) * 3) >> 2


def p6_plane_bytes(rows: int, cols: int) -> int:
    return rows * ((cols >> 1) + p6_s6_row_bytes(cols))


def s8_plane_bytes(rows: int, cols: int) -> int:
    if cols <= 0 or (cols & 31) != 0:
        raise ValueError(f"Planar-S8 requires cols > 0 and cols % 32 == 0, got {cols}")
    return rows * ((cols >> 1) + (cols >> 4))


def sbm1_layer_scale_bytes(n_experts: int) -> int:
    # 6 * float32[E] + 2 * uint8[E]
    return align64(n_experts * (6 * 4 + 2))


def sbm1_layer_payload_bytes(hidden: int, moe_inter: int, n_experts: int, rank_gu: int, rank_dn: int) -> dict[str, int]:
    w_gu = align64(p6_plane_bytes(2 * moe_inter, hidden))
    w_dn = align64(p6_plane_bytes(hidden, moe_inter))
    st_v_gu = align64(p6_plane_bytes(rank_gu, hidden))
    st_u_gu = align64(s8_plane_bytes(2 * moe_inter, rank_gu))
    st_v_dn = align64(p6_plane_bytes(rank_dn, moe_inter))
    st_u_dn = align64(s8_plane_bytes(hidden, rank_dn))
    sc_blk = sbm1_layer_scale_bytes(n_experts)
    total = w_gu + w_dn + n_experts * (st_v_gu + st_u_gu + st_v_dn + st_u_dn) + sc_blk
    return {
        "w_gu_base": w_gu,
        "w_dn_base": w_dn,
        "stride_v_gu": st_v_gu,
        "stride_u_gu": st_u_gu,
        "stride_v_dn": st_v_dn,
        "stride_u_dn": st_u_dn,
        "scales": sc_blk,
        "layer_bytes": total,
    }


def validate_sbm1_ranks(r_gu_list: list[int], r_dn_list: list[int]) -> None:
    if len(r_gu_list) == 0 or len(r_gu_list) != len(r_dn_list):
        raise ValueError("r_gu_list and r_dn_list must be non-empty and equal length")
    if len(r_gu_list) > SBM1_MAX_LAYERS:
        raise ValueError(f"n_layers={len(r_gu_list)} exceeds SBM1_MAX_LAYERS={SBM1_MAX_LAYERS}")
    for il, (rg, rd) in enumerate(zip(r_gu_list, r_dn_list)):
        if rg <= 0 or rd <= 0 or (rg & 31) != 0 or (rd & 31) != 0:
            raise ValueError(f"Layer {il}: ranks ({rg}, {rd}) must be > 0 and multiples of 32")
        if rg > SBM1_MAX_RANK or rd > SBM1_MAX_RANK:
            raise ValueError(f"Layer {il}: ranks ({rg}, {rd}) exceed SBM1_MAX_RANK={SBM1_MAX_RANK}")


def resolve_sbm1_version(
    r_gu_list: list[int], r_dn_list: list[int], requested_version: int | None = None
) -> int:
    validate_sbm1_ranks(r_gu_list, r_dn_list)
    is_uniform = (len(set(r_gu_list)) == 1) and (len(set(r_dn_list)) == 1)
    if requested_version is None:
        return SBM1_VERSION if is_uniform else SBM1_VERSION_V2
    if requested_version == SBM1_VERSION:
        if not is_uniform:
            raise ValueError(
                "SBM1 v1 requires uniform ranks across all layers; "
                "use --sbm1-version 2 (or omit --sbm1-version for auto)"
            )
        return SBM1_VERSION
    if requested_version == SBM1_VERSION_V2:
        return SBM1_VERSION_V2
    raise ValueError(f"Unsupported SBM1 version: {requested_version}")


def sbm1_header_bytes(version: int) -> int:
    if version == SBM1_VERSION:
        return SBM1_HEADER_STRUCT.size
    if version == SBM1_VERSION_V2:
        return SBM1_HEADER_V2_BYTES
    raise ValueError(f"Unsupported SBM1 version: {version}")


def pack_sbm1_header(
    *,
    version: int,
    n_layers: int,
    hidden: int,
    moe_inter: int,
    n_experts: int,
    r_gu_list: list[int],
    r_dn_list: list[int],
    flags: int,
    total_payload_bytes: int,
) -> bytes:
    if len(r_gu_list) != n_layers or len(r_dn_list) != n_layers:
        raise ValueError("Rank schedule length must match n_layers")
    eff_ver = resolve_sbm1_version(r_gu_list, r_dn_list, version)
    eff_flags = flags | (SBM1_FLAG_VAR_RANK_V2 if eff_ver == SBM1_VERSION_V2 else 0)
    hdr_base = SBM1_HEADER_STRUCT.pack(
        SBM1_MAGIC,
        eff_ver,
        n_layers,
        hidden,
        moe_inter,
        n_experts,
        max(r_gu_list),
        max(r_dn_list),
        eff_flags,
        SBM1_BASE_QTYPE_P6,
        SBM1_UV_QTYPE_P6S8,
        0,
        total_payload_bytes,
    )
    if eff_ver == SBM1_VERSION:
        return hdr_base
    pad_n = SBM1_MAX_LAYERS - n_layers
    r_gu_arr = [int(x) for x in r_gu_list] + [0] * pad_n
    r_dn_arr = [int(x) for x in r_dn_list] + [0] * pad_n
    return hdr_base + SBM1_HEADER_V2_RANKS_STRUCT.pack(*r_gu_arr, *r_dn_arr)


def read_sbm1_header(f) -> dict[str, Any]:
    hdr_raw = f.read(SBM1_HEADER_STRUCT.size)
    if len(hdr_raw) != SBM1_HEADER_STRUCT.size:
        raise ValueError("File smaller than 64B SBM1 header")
    (
        magic, ver, n_layers, H, I, E, r_gu, r_dn,
        flags, base_qt, uv_qt, _res0, total_payload,
    ) = SBM1_HEADER_STRUCT.unpack(hdr_raw)
    if magic != SBM1_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if ver not in (SBM1_VERSION, SBM1_VERSION_V2):
        raise ValueError(f"Unsupported SBM1 version: {ver}")
    if n_layers <= 0 or n_layers > SBM1_MAX_LAYERS:
        raise ValueError(f"Invalid n_layers: {n_layers}")
    if E <= 0 or E > 256 or H <= 0 or I <= 0 or (H & 63) != 0 or (I & 63) != 0:
        raise ValueError(f"Invalid SBM1 geometry: H={H}, I={I}, E={E}")
    if base_qt != SBM1_BASE_QTYPE_P6 or uv_qt != SBM1_UV_QTYPE_P6S8:
        raise ValueError(f"Unsupported qtypes: base={base_qt}, uv={uv_qt}")

    if ver == SBM1_VERSION:
        r_gu_list = [int(r_gu)] * n_layers
        r_dn_list = [int(r_dn)] * n_layers
        validate_sbm1_ranks(r_gu_list, r_dn_list)
        hdr_size = SBM1_HEADER_STRUCT.size
    else:
        ext_raw = f.read(SBM1_HEADER_V2_RANKS_STRUCT.size)
        if len(ext_raw) != SBM1_HEADER_V2_RANKS_STRUCT.size:
            raise ValueError("File truncated inside 576B SBM1 v2 header")
        ext_vals = SBM1_HEADER_V2_RANKS_STRUCT.unpack(ext_raw)
        r_gu_list = [int(x) for x in ext_vals[:n_layers]]
        r_dn_list = [int(x) for x in ext_vals[SBM1_MAX_LAYERS : SBM1_MAX_LAYERS + n_layers]]
        validate_sbm1_ranks(r_gu_list, r_dn_list)
        if r_gu != 0 and ((r_gu & 31) != 0 or r_gu > SBM1_MAX_RANK or r_gu < max(r_gu_list)):
            raise ValueError(f"Invalid SBM1 v2 summary rank_gu={r_gu} (max_layer={max(r_gu_list)})")
        if r_dn != 0 and ((r_dn & 31) != 0 or r_dn > SBM1_MAX_RANK or r_dn < max(r_dn_list)):
            raise ValueError(f"Invalid SBM1 v2 summary rank_dn={r_dn} (max_layer={max(r_dn_list)})")
        hdr_size = SBM1_HEADER_V2_BYTES

    return {
        "version": int(ver),
        "header_bytes": int(hdr_size),
        "n_layers": int(n_layers),
        "hidden": int(H),
        "moe_inter": int(I),
        "n_experts": int(E),
        "rank_gu": int(max(r_gu_list)),
        "rank_dn": int(max(r_dn_list)),
        "rank_gu_per_layer": r_gu_list,
        "rank_dn_per_layer": r_dn_list,
        "flags": int(flags),
        "base_qtype": int(base_qt),
        "uv_qtype": int(uv_qt),
        "total_payload_bytes": int(total_payload),
    }


# =============================================================================
# Exact Software E2M1 & FP8 E4M3FN LUTs (match ggml_quant_kernels.cuh)
# =============================================================================

_E2M1_VALS = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 15 and m == 7:
            v = 0.0
        elif e == 0:
            v = math.ldexp(float(m), -9)
        else:
            v = math.ldexp(1.0 + float(m) * 0.125, e - 7)
        lut[b] = -v if s else v
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3_lut()
_UE4M3_POS_LUT = _FP8_E4M3_LUT[:127].copy()  # codes 0..126 (127 is NaN, 126 == 448.0)


def float_to_ue4m3_np(arr: np.ndarray) -> np.ndarray:
    """Nearest non-negative FP8 E4M3FN code in [0..126] (matches __nv_cvt_float_to_fp8)."""
    x = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 448.0)
    # Binary search on the 127 sorted UE4M3 values + tie-to-nearest
    idx = np.searchsorted(_UE4M3_POS_LUT, x, side="left")
    idx = np.clip(idx, 0, 126)
    prev_idx = np.maximum(idx - 1, 0)
    d_hi = np.abs(_UE4M3_POS_LUT[idx] - x)
    d_lo = np.abs(x - _UE4M3_POS_LUT[prev_idx])
    best = np.where(d_lo <= d_hi, prev_idx, idx)
    return best.astype(np.uint8)


def float_to_e2m1_nibbles_np(arr: np.ndarray) -> np.ndarray:
    """Quantize float32 values (already scaled into [-6, 6]) to E2M1 4-bit nibbles."""
    a = np.abs(arr)
    sgn = np.where(arr < 0.0, np.uint8(8), np.uint8(0))
    # Midpoints of {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    code = np.zeros_like(sgn, dtype=np.uint8)
    code = np.where(a >= 0.25, np.uint8(1), code)
    code = np.where(a >= 0.75, np.uint8(2), code)
    code = np.where(a >= 1.25, np.uint8(3), code)
    code = np.where(a >= 1.75, np.uint8(4), code)
    code = np.where(a >= 2.50, np.uint8(5), code)
    code = np.where(a >= 3.50, np.uint8(6), code)
    code = np.where(a >= 5.00, np.uint8(7), code)
    return (sgn | code).astype(np.uint8)


def pack_s6_rows_np(sc_u8: np.ndarray, base_off: int) -> np.ndarray:
    """Pack [rows, nb16] UE4M3 codes (where nb16 % 4 == 0) into 6-bit offset-exponent Planar-S6 bytes.

    Each 4 consecutive 6-bit codes (c0, c1, c2, c3) -> 3 little-endian bytes:
        w24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
        bytes = [w24 & 0xFF, (w24 >> 8) & 0xFF, (w24 >> 16) & 0xFF]
    Exact inverse of `nvfp4_p6_get_u8` / `nvfp4_p6_unpack4` in `ggml_quant_kernels.cuh`!
    """
    rows, nb16 = sc_u8.shape
    if (nb16 & 3) != 0:
        raise ValueError(f"Planar-S6 requires nb16 % 4 == 0, got {nb16}")
    c = np.clip(sc_u8.astype(np.int32) - int(base_off), 0, 63).astype(np.uint32)
    c4 = c.reshape(rows, nb16 >> 2, 4)
    w24 = c4[:, :, 0] | (c4[:, :, 1] << 6) | (c4[:, :, 2] << 12) | (c4[:, :, 3] << 18)
    out = np.empty((rows, nb16 >> 2, 3), dtype=np.uint8)
    out[:, :, 0] = (w24 & 0xFF).astype(np.uint8)
    out[:, :, 1] = ((w24 >> 8) & 0xFF).astype(np.uint8)
    out[:, :, 2] = ((w24 >> 16) & 0xFF).astype(np.uint8)
    return out.reshape(rows, (nb16 * 3) >> 2)


def unpack_s6_rows_np(s6: np.ndarray, nb16: int, base_off: int) -> np.ndarray:
    """Exact inverse of pack_s6_rows_np."""
    rows = s6.shape[0]
    tri = s6.reshape(rows, nb16 >> 2, 3).astype(np.uint32)
    w24 = tri[:, :, 0] | (tri[:, :, 1] << 8) | (tri[:, :, 2] << 16)
    out = np.empty((rows, nb16 >> 2, 4), dtype=np.uint8)
    out[:, :, 0] = ((w24 & 0x3F) + base_off).astype(np.uint8)
    out[:, :, 1] = (((w24 >> 6) & 0x3F) + base_off).astype(np.uint8)
    out[:, :, 2] = (((w24 >> 12) & 0x3F) + base_off).astype(np.uint8)
    out[:, :, 3] = (((w24 >> 18) & 0x3F) + base_off).astype(np.uint8)
    return out.reshape(rows, nb16)


def quantize_nvfp4_planar_np(
    w_f32: np.ndarray, *, planar_p6: bool = True
) -> tuple[bytes, float, int]:
    """Quantize 2D float32 [rows, cols] -> Planar-P6 (4.375 bpw) or Planar-S8 (4.50 bpw) bytes.

    Returns (payload_bytes, s2_float, base_off_u8).
    """
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {w.shape}")
    rows, cols = w.shape
    if planar_p6 and (cols & 63) != 0:
        raise ValueError(f"Planar-P6 requires cols % 64 == 0, got {cols}")
    if (cols & 31) != 0:
        raise ValueError(f"Planar-NVFP4 requires cols % 32 == 0, got {cols}")

    nb16 = cols >> 4
    blk = w.reshape(rows, nb16, 16)
    blk_amax = np.max(np.abs(blk), axis=-1)  # [rows, nb16]
    mat_amax = float(np.max(blk_amax)) if blk_amax.size > 0 else 0.0
    if mat_amax <= 0.0:
        q_bytes = np.zeros((rows, cols >> 1), dtype=np.uint8)
        if planar_p6:
            s_bytes = np.zeros((rows, p6_s6_row_bytes(cols)), dtype=np.uint8)
        else:
            s_bytes = np.zeros((rows, nb16), dtype=np.uint8)
        return q_bytes.tobytes() + s_bytes.tobytes(), 0.0, 0

    # Global scale_2 so max block scale maps cleanly to 448.0 (UE4M3 max)
    s2 = np.float32(mat_amax / (6.0 * 448.0))
    raw_sc = blk_amax / (np.float32(6.0) * s2)
    sc_u8 = float_to_ue4m3_np(raw_sc)  # [rows, nb16] in 0..126

    base_off = 0
    if planar_p6:
        nz = sc_u8[sc_u8 > 0]
        if nz.size > 0:
            max_sc = int(np.max(nz))
            min_sc = int(np.min(nz))
            if max_sc - min_sc <= 63:
                base_off = min_sc
            else:
                # Preserve top 64 UE4M3 codes (8 full octaves = 256x block scale range)
                base_off = max(0, max_sc - 63)
                # Zero blocks can safely store code 0 (decoded scale = base_off) because their nibbles are all 0!
            sc_eff = np.where(blk_amax > 0.0, np.clip(sc_u8, base_off, base_off + 63), base_off).astype(np.uint8)
            s_bytes = pack_s6_rows_np(sc_eff, base_off)
            sc_for_quant = np.where(blk_amax > 0.0, sc_eff, np.uint8(0))
        else:
            s_bytes = np.zeros((rows, p6_s6_row_bytes(cols)), dtype=np.uint8)
            sc_for_quant = sc_u8
    else:
        s_bytes = np.ascontiguousarray(sc_u8, dtype=np.uint8)
        sc_for_quant = sc_u8

    d = _FP8_E4M3_LUT[sc_for_quant] * s2  # [rows, nb16]
    safe_d = np.where(d > 0.0, d, np.float32(1.0))
    scaled = np.where(d[:, :, None] > 0.0, blk / safe_d[:, :, None], np.float32(0.0))
    nibs = float_to_e2m1_nibbles_np(scaled)  # [rows, nb16, 16]
    nibs_2d = nibs.reshape(rows, cols)
    q_packed = (nibs_2d[:, 0::2] | (nibs_2d[:, 1::2] << 4)).astype(np.uint8)
    return q_packed.tobytes() + s_bytes.tobytes(), float(s2), int(base_off)


def dequantize_nvfp4_planar_np(
    raw: bytes | memoryview | np.ndarray,
    rows: int,
    cols: int,
    s2: float,
    *,
    planar_p6: bool = True,
    base_off: int = 0,
) -> np.ndarray:
    """Exact software inverse of quantize_nvfp4_planar_np (matches CUDA kernels bit-for-bit)."""
    buf = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw.view(np.uint8)
    q_bytes = rows * (cols >> 1)
    q = buf[:q_bytes].reshape(rows, cols >> 1)
    nb16 = cols >> 4
    if planar_p6:
        s6_rb = p6_s6_row_bytes(cols)
        s6 = buf[q_bytes : q_bytes + rows * s6_rb].reshape(rows, s6_rb)
        sc_u8 = unpack_s6_rows_np(s6, nb16, base_off)
    else:
        sc_u8 = buf[q_bytes : q_bytes + rows * nb16].reshape(rows, nb16)

    lo = _E2M1_VALS[q & 0x0F]
    hi = _E2M1_VALS[q >> 4]
    w = np.empty((rows, cols), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    d = (_FP8_E4M3_LUT[sc_u8] * np.float32(s2)).astype(np.float32)
    return (w.reshape(rows, nb16, 16) * d[:, :, None]).reshape(rows, cols)


# =============================================================================
# Fast PyTorch/CUDA Reader for `.neutr_nvfp4_cache/{manifest.json, body.bin}`
# =============================================================================

class NeutrNvfp4Reader:
    def __init__(self, cache_dir: Path, device: str = "cuda"):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for NeutrNvfp4Reader")
        self.cache_dir = Path(cache_dir)
        man_path = self.cache_dir / "manifest.json"
        if not man_path.is_file():
            alt = self.cache_dir / ".neutr_nvfp4_cache" / "manifest.json"
            if alt.is_file():
                self.cache_dir = alt.parent
                man_path = alt
            else:
                raise FileNotFoundError(f"manifest.json not found in {cache_dir}")
        self.manifest = json.loads(man_path.read_text(encoding="utf-8"))
        self.body_path = self.cache_dir / "body.bin"
        self.fp = open(self.body_path, "rb")
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.e2m1_lut = torch.from_numpy(_E2M1_VALS.copy()).to(self.device)
        self.fp8_lut = torch.from_numpy(_FP8_E4M3_LUT.copy()).to(self.device)

    def close(self) -> None:
        if getattr(self, "fp", None) is not None:
            self.fp.close()
            self.fp = None

    def __enter__(self) -> "NeutrNvfp4Reader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def read_nvfp4_experts(self, meta: dict[str, Any]) -> "torch.Tensor":
        """Dequantize [E, R, C] GGML_NVFP4 experts from body.bin directly onto GPU/CPU."""
        E, R, C, rb = int(meta["n_experts"]), int(meta["rows"]), int(meta["cols"]), int(meta["row_bytes"])
        self.fp.seek(int(meta["file_offset"]))
        raw = np.frombuffer(self.fp.read(int(meta["nbytes"])), dtype=np.uint8).reshape(E, R, rb)
        t = torch.from_numpy(raw.copy()).to(self.device)
        sc_off = C >> 1
        s2_off = ((C >> 1) + (C >> 4) + 3) & ~3
        qs = t[:, :, :sc_off]
        sc = t[:, :, sc_off : sc_off + (C >> 4)].to(torch.int64)
        s2 = torch.from_numpy(raw[:, :, s2_off : s2_off + 4].copy().view(np.float32).reshape(E, R, 1)).to(self.device)
        w = torch.empty((E, R, C), dtype=torch.float32, device=self.device)
        w[:, :, 0::2] = self.e2m1_lut[(qs & 0x0F).to(torch.int64)]
        w[:, :, 1::2] = self.e2m1_lut[(qs >> 4).to(torch.int64)]
        d = self.fp8_lut[sc] * s2
        return (w.view(E, R, C // 16, 16) * d.unsqueeze(-1)).view(E, R, C)

    def read_dense_f32(self, meta: dict[str, Any]) -> "torch.Tensor":
        self.fp.seek(int(meta["file_offset"]))
        raw = self.fp.read(int(meta["nbytes"]))
        qt = int(meta["qtype"])
        R, C = int(meta["rows"]), int(meta["cols"])
        if qt == 0:
            arr = np.frombuffer(raw, dtype=np.float32).reshape(R, C).copy()
        elif qt == 30:
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(R, C)
            arr = (u16.astype(np.uint32) << 16).view(np.float32).copy()
        elif qt == 1:
            arr = np.frombuffer(raw, dtype=np.float16).reshape(R, C).astype(np.float32).copy()
        else:
            raise ValueError(f"Unsupported dense qtype={qt}")
        return torch.from_numpy(arr).to(self.device)


# =============================================================================
# Factorization Core (Shared-Basis + Frobenius / Fisher-Weighted SVD)
# =============================================================================

def compute_shared_base(W: "torch.Tensor", mode: str = "mean") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Compute (W_base [R, C], alpha [E]) for W [E, R, C]."""
    E, R, C = W.shape
    if mode == "zero":
        return torch.zeros((R, C), dtype=W.dtype, device=W.device), torch.zeros((E,), dtype=W.dtype, device=W.device)
    if mode == "mean":
        return W.mean(dim=0), torch.ones((E,), dtype=W.dtype, device=W.device)
    if mode == "pc1":
        Wf = W.reshape(E, R * C)
        G = Wf @ Wf.T
        _, evecs = torch.linalg.eigh(G)
        v1 = evecs[:, -1]  # unit norm [E]
        W_pc1 = (v1.view(E, 1, 1) * W).sum(dim=0)
        norm = W_pc1.norm().clamp_min(1e-12)
        # Scale W_base to match average expert norm so alpha_e ~ O(1)
        avg_norm = Wf.norm(dim=1).mean().clamp_min(1e-12)
        W_base = W_pc1 * (avg_norm / norm)
        alpha = (W * W_base.unsqueeze(0)).sum(dim=(1, 2)) / (W_base * W_base).sum().clamp_min(1e-12)
        return W_base, alpha
    raise ValueError(f"Unknown base mode: {mode!r}")


def factorize_residual_svd(
    dW: "torch.Tensor",
    rank: int,
    *,
    col_sqrt_cov: "torch.Tensor | None" = None,
    col_diag_scale: "torch.Tensor | None" = None,
    chunk_e: int = 32,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Factorize dW [E, R, C] -> U [E, R, r], V [E, r, C] minimizing ||(dW - U V) S||_F^2.

    Balances singular values symmetrically: U = U_r * sqrt(sigma), V = sqrt(sigma) * V_r^T
    (optimal for equal 4-bit NVFP4 dynamic range across both U and V!).
    """
    E, R, C = dW.shape
    r = min(rank, min(R, C))
    U_out = torch.empty((E, R, rank), dtype=torch.float32, device="cpu")
    V_out = torch.empty((E, rank, C), dtype=torch.float32, device="cpu")
    if r < rank:
        U_out.zero_()
        V_out.zero_()

    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        M = dW[e0:e1]  # [B, R, C]
        if col_sqrt_cov is not None:
            S = col_sqrt_cov[e0:e1] if col_sqrt_cov.ndim == 3 else col_sqrt_cov.unsqueeze(0).expand(e1 - e0, -1, -1)
            Mw = torch.bmm(M, S)
        elif col_diag_scale is not None:
            sc = col_diag_scale.view(1, 1, C)
            Mw = M * sc
        else:
            Mw = M

        # Fast exact Gram-eigh on the smaller dimension (10x faster than full batched SVD!)
        if R <= C:
            G = torch.bmm(Mw, Mw.transpose(1, 2)).cpu()
            ev, Q = torch.linalg.eigh(G)  # ascending
            ev_r = ev[:, -r:].flip(1).clamp_min(1e-12).to(M.device)
            Ur = Q[:, :, -r:].flip(2).to(M.device)  # [B, R, r]
            sr = ev_r.sqrt()  # [B, r]
            # V_r^T (unweighted) = inv(sr) * Ur^T @ M  (exact least-squares optimal V for fixed Ur!)
            Vr_T = torch.bmm(Ur.transpose(1, 2), M) / sr.unsqueeze(-1)
            if col_sqrt_cov is not None or col_diag_scale is not None:
                # For weighted SVD: Mw = Ur @ diag(sr) @ Vw^T => V^T = Vw^T S^{-1},
                # or exact weighted least squares: min_V ||(M - Ur V^T) S||_F^2 => V^T = Ur^T M!
                # Proof: Ur has orthonormal columns, so for ANY S, argmin_B ||(M - Ur B) S||_F^2 = Ur^T M!
                # Wait: that holds when row-space isn't weighted! So we scale by balanced sqrt(sigma):
                Vt_exact = torch.bmm(Ur.transpose(1, 2), M)  # [B, r, C]
                # Balance norms between U[:, :, k] and V[:, k, :]
                v_norm = Vt_exact.norm(dim=2).clamp_min(1e-12)  # [B, r]
                bal = v_norm.sqrt()
                U_bal = Ur * bal.unsqueeze(1)
                V_bal = Vt_exact / bal.unsqueeze(-1)
            else:
                sq = sr.sqrt()
                U_bal = Ur * sq.unsqueeze(1)
                V_bal = Vr_T * sq.unsqueeze(-1)
        else:
            G = torch.bmm(Mw.transpose(1, 2), Mw).cpu()
            ev, Q = torch.linalg.eigh(G)
            ev_r = ev[:, -r:].flip(1).clamp_min(1e-12).to(M.device)
            Vw = Q[:, :, -r:].flip(2).to(M.device)  # [B, C, r]
            sr = ev_r.sqrt()
            if col_sqrt_cov is not None:
                # Exact Fisher right factor: V_r^T = Vw^T @ S^{-1} (damped pseudo-inverse), U_r = Mw @ Vw
                Uw = torch.bmm(Mw, Vw)  # [B, R, r]
                # Solve S^T X = Vw => X^T = Vw^T S^{-1} with Tikhonov damping
                S_blk = col_sqrt_cov[e0:e1] if col_sqrt_cov.ndim == 3 else col_sqrt_cov.unsqueeze(0).expand(e1 - e0, -1, -1)
                eye = torch.eye(C, device=M.device).unsqueeze(0)
                S_reg = S_blk + (1e-4 * S_blk.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)) * eye
                V_sol = torch.linalg.solve(S_reg.transpose(1, 2), Vw)  # [B, C, r]
                Vt_raw = V_sol.transpose(1, 2)  # [B, r, C]
                u_norm = Uw.norm(dim=1).clamp_min(1e-12)
                v_norm = Vt_raw.norm(dim=2).clamp_min(1e-12)
                scale = (v_norm / u_norm).sqrt()
                U_bal = Uw * scale.unsqueeze(1)
                V_bal = Vt_raw / scale.unsqueeze(-1)
            elif col_diag_scale is not None:
                sc = col_diag_scale.view(1, C, 1).clamp_min(1e-4)
                Uw = torch.bmm(Mw, Vw)
                Vt_raw = (Vw / sc).transpose(1, 2)
                u_norm = Uw.norm(dim=1).clamp_min(1e-12)
                v_norm = Vt_raw.norm(dim=2).clamp_min(1e-12)
                scale = (v_norm / u_norm).sqrt()
                U_bal = Uw * scale.unsqueeze(1)
                V_bal = Vt_raw / scale.unsqueeze(-1)
            else:
                Ur = torch.bmm(M, Vw) / sr.unsqueeze(1)
                sq = sr.sqrt()
                U_bal = Ur * sq.unsqueeze(1)
                V_bal = Vw.transpose(1, 2) * sq.unsqueeze(-1)

        U_out[e0:e1, :, :r] = U_bal.cpu()
        V_out[e0:e1, :r, :] = V_bal.cpu()
    return U_out, V_out


# =============================================================================
# Spectral Analyzer (Real Qwen4-35B-A3B Weights)
# =============================================================================

def run_spectral_analysis(
    cache_dir: Path,
    layers: list[int],
    ranks: list[int],
    sample_stride: int = 8,
    quant_check_experts: int = 8,
    out_json: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    report: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "layers_analyzed": layers,
        "ranks": ranks,
        "per_layer": {},
    }

    def batch_sv2(M: "torch.Tensor") -> "torch.Tensor":
        G = torch.bmm(M, M.transpose(1, 2)) if M.shape[1] <= M.shape[2] else torch.bmm(M.transpose(1, 2), M)
        return torch.linalg.eigvalsh(G.cpu()).flip(1).clamp_min(0)

    def analyze_tensor(W: "torch.Tensor") -> dict[str, Any]:
        E, R, C = W.shape
        tot = (W * W).sum().item()
        Wf = W.reshape(E, R * C)
        G_exp = (Wf @ Wf.T).float()
        ev_exp, Q_exp = torch.linalg.eigh(G_exp)
        ev_exp = ev_exp.flip(0).clamp_min(0)
        v1 = Q_exp[:, -1]

        W_mean = W.mean(dim=0, keepdim=True)
        mean_e = E * (W_mean * W_mean).sum().item()

        W_pc1 = (v1.view(E, 1, 1) * W).sum(dim=0, keepdim=True)
        W_pc1_u = W_pc1 / W_pc1.norm().clamp_min(1e-12)
        alpha = (W * W_pc1_u).sum(dim=(1, 2))

        idx = torch.arange(0, E, sample_stride, device=W.device)
        Ws = W[idx]
        tot_s = (Ws * Ws).sum().item()
        d_mean = Ws - W_mean
        d_pc1 = Ws - alpha[idx].view(-1, 1, 1) * W_pc1_u
        rem_mean = (d_mean * d_mean).sum().item()
        rem_pc1 = (d_pc1 * d_pc1).sum().item()

        sv2_raw = batch_sv2(Ws)
        sv2_mean = batch_sv2(d_mean)
        sv2_pc1 = batch_sv2(d_pc1)

        out: dict[str, Any] = {
            "shape": [E, R, C],
            "all256_mean_base_pct": round(100.0 * mean_e / tot, 3),
            "all256_pc1_base_pct": round(100.0 * ev_exp[0].item() / tot, 3),
            "all256_pc4_base_pct": round(100.0 * ev_exp[:4].sum().item() / tot, 3),
            "all256_pc16_base_pct": round(100.0 * ev_exp[:16].sum().item() / tot, 3),
            "ranks": {},
        }
        for r in ranks:
            re = min(r, min(R, C))
            e_raw = max(0.0, 1.0 - (tot_s - sv2_raw[:, :re].sum().item()) / tot_s)
            e_mean = max(0.0, 1.0 - (rem_mean - sv2_mean[:, :re].sum().item()) / tot_s)
            e_pc1 = max(0.0, 1.0 - (rem_pc1 - sv2_pc1[:, :re].sum().item()) / tot_s)
            out["ranks"][str(r)] = {
                "raw_pct": round(100.0 * e_raw, 3),
                "mean_pct": round(100.0 * e_mean, 3),
                "mean_cos": round(math.sqrt(min(1.0, e_mean)), 4),
                "pc1_pct": round(100.0 * e_pc1, 3),
                "pc1_cos": round(math.sqrt(min(1.0, e_pc1)), 4),
            }
        return out

    with NeutrNvfp4Reader(cache_dir) as rdr:
        man = rdr.manifest
        report["model_dims"] = {
            "n_layers": man["n_layers"],
            "hidden": man["hidden"],
            "moe_inter": man["moe_inter"],
            "n_experts": man["n_experts"],
            "n_experts_used": man["n_experts_used"],
        }
        for il in layers:
            tl = time.time()
            L = man["layers"][il]
            Wg = rdr.read_nvfp4_experts(L["ffn_gate_exps"])
            Wu = rdr.read_nvfp4_experts(L["ffn_up_exps"])
            Wd = rdr.read_nvfp4_experts(L["ffn_down_exps"])
            Wgu = torch.cat([Wg, Wu], dim=1)

            # Channel-weighted & SwiGLU-covariance Fisher-SVD comparison
            hc_norm = rdr.read_dense_f32(L["hc_ffn_norm"]).view(-1, man["hidden"])
            ch_scale = hc_norm.pow(2).mean(dim=0).sqrt().clamp_min(1e-4)

            idx16 = torch.arange(0, man["n_experts"], 16, device=Wg.device)
            Wgu_mean = Wgu.mean(dim=0, keepdim=True)
            dWgu_s = Wgu[idx16] - Wgu_mean
            Wgu_w = Wgu[idx16] * ch_scale.view(1, 1, -1)
            dWgu_w = dWgu_s * ch_scale.view(1, 1, -1)
            tot_gu_w = (Wgu_w ** 2).sum().item()
            rem_gu_w = (dWgu_w ** 2).sum().item()
            ev_gu_w = batch_sv2(dWgu_w)
            fisher_gu = {
                str(r): round(100.0 * (1.0 - (rem_gu_w - ev_gu_w[:, :r].sum().item()) / tot_gu_w), 3)
                for r in ranks
            }

            torch.manual_seed(42 + il)
            X_cal = torch.randn((512, man["hidden"]), device=Wg.device) * ch_scale.view(1, -1)
            H_act = (
                torch.nn.functional.silu(torch.einsum("eih,nh->eni", Wg[idx16], X_cal))
                * torch.einsum("eih,nh->eni", Wu[idx16], X_cal)
            )
            Cov_h = torch.bmm(H_act.transpose(1, 2), H_act) / 512.0
            ev_c, Q_c = torch.linalg.eigh(Cov_h.cpu())
            sqrt_c = torch.bmm(Q_c * ev_c.clamp_min(0).sqrt().unsqueeze(1), Q_c.transpose(1, 2)).to(Wg.device)
            Wd_mean = Wd.mean(dim=0, keepdim=True)
            dWd_s = Wd[idx16] - Wd_mean
            Wd_w = torch.bmm(Wd[idx16], sqrt_c)
            dWd_w = torch.bmm(dWd_s, sqrt_c)
            tot_dn_w = (Wd_w ** 2).sum().item()
            rem_dn_w = (dWd_w ** 2).sum().item()
            ev_dn_w = batch_sv2(dWd_w)
            fisher_dn = {
                str(r): round(100.0 * (1.0 - (rem_dn_w - ev_dn_w[:, :r].sum().item()) / tot_dn_w), 3)
                for r in ranks
            }

            # End-to-end NVFP4 quantized SBM1 reconstruction fidelity check on rank 96 (subset of experts)
            q_check: dict[str, float] = {}
            if quant_check_experts > 0 and 96 in ranks:
                U_gu_96, V_gu_96 = factorize_residual_svd(dWgu_s[:quant_check_experts], 96)
                wb_raw, wb_s2, wb_bo = quantize_nvfp4_planar_np(Wgu_mean[0].cpu().numpy(), planar_p6=True)
                wb_dq = dequantize_nvfp4_planar_np(wb_raw, Wgu.shape[1], Wgu.shape[2], wb_s2, planar_p6=True, base_off=wb_bo)
                cos_fp32_list, cos_nvfp4_list = [], []
                for e in range(quant_check_experts):
                    w_ref = Wgu[idx16[e]].cpu().numpy()
                    u_e = U_gu_96[e].numpy()
                    v_e = V_gu_96[e].numpy()
                    w_f32 = Wgu_mean[0].cpu().numpy() + u_e @ v_e
                    u_raw, u_s2, _ = quantize_nvfp4_planar_np(u_e, planar_p6=False)
                    v_raw, v_s2, v_bo = quantize_nvfp4_planar_np(v_e, planar_p6=True)
                    u_dq = dequantize_nvfp4_planar_np(u_raw, u_e.shape[0], u_e.shape[1], u_s2, planar_p6=False)
                    v_dq = dequantize_nvfp4_planar_np(v_raw, v_e.shape[0], v_e.shape[1], v_s2, planar_p6=True, base_off=v_bo)
                    w_q = wb_dq + u_dq @ v_dq
                    nr = float(np.linalg.norm(w_ref)) + 1e-12
                    cos_fp32_list.append(float(np.sum(w_ref * w_f32) / (nr * (float(np.linalg.norm(w_f32)) + 1e-12))))
                    cos_nvfp4_list.append(float(np.sum(w_ref * w_q) / (nr * (float(np.linalg.norm(w_q)) + 1e-12))))
                q_check = {
                    "r96_gu_cos_fp32": round(float(np.mean(cos_fp32_list)), 4),
                    "r96_gu_cos_sbm1_nvfp4": round(float(np.mean(cos_nvfp4_list)), 4),
                    "r96_gu_quant_drop": round(float(np.mean(cos_fp32_list) - np.mean(cos_nvfp4_list)), 5),
                }

            report["per_layer"][f"L{il}"] = {
                "gate_up_joint": analyze_tensor(Wgu),
                "down": analyze_tensor(Wd),
                "fisher_hc_gu_pct": fisher_gu,
                "fisher_swiglu_dn_pct": fisher_dn,
                "nvfp4_quant_check": q_check,
                "elapsed_s": round(time.time() - tl, 2),
            }
            print(
                f"[analyze] L{il:02d}: gu_mean_base={report['per_layer'][f'L{il}']['gate_up_joint']['all256_mean_base_pct']:.3f}% "
                f"gu@r96={report['per_layer'][f'L{il}']['gate_up_joint']['ranks'].get('96', {}).get('mean_pct', 0):.2f}% "
                f"dn@r96(frob)={report['per_layer'][f'L{il}']['down']['ranks'].get('96', {}).get('mean_pct', 0):.2f}% "
                f"dn@r96(fisher)={fisher_dn.get('96', 0):.2f}% ({time.time() - tl:.2f}s)",
                file=sys.stderr,
                flush=True,
            )

    report["total_elapsed_s"] = round(time.time() - t0, 2)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# =============================================================================
# SBM1 Packer & Verifier
# =============================================================================

def write_sbm1_from_layer_arrays(
    layers_data: list[dict[str, np.ndarray]],
    out_path: Path,
    *,
    hidden: int,
    moe_inter: int,
    n_experts: int,
    r_gu_list: list[int],
    r_dn_list: list[int],
    flags: int = SBM1_FLAG_HAS_ALPHA,
    sbm1_version: int | None = None,
) -> dict[str, Any]:
    """Quantize and serialize per-layer SBM1 factor arrays to a valid v1 or v2 .sbm1 binary."""
    n_packed = len(layers_data)
    if len(r_gu_list) != n_packed or len(r_dn_list) != n_packed:
        raise ValueError("r_gu_list/r_dn_list length must match len(layers_data)")
    ver = resolve_sbm1_version(r_gu_list, r_dn_list, sbm1_version)
    layouts = [sbm1_layer_payload_bytes(hidden, moe_inter, n_experts, rg, rd) for rg, rd in zip(r_gu_list, r_dn_list)]
    hdr_bytes = sbm1_header_bytes(ver)
    payload_off = align64(hdr_bytes + n_packed * SBM1_LAYER_STRUCT.size)
    total_payload = sum(lo["layer_bytes"] for lo in layouts)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    layer_entries: list[bytes] = []
    running_off = 0
    with open(out_path, "wb") as fout:
        fout.write(b"\x00" * payload_off)
        for idx_out, ld in enumerate(layers_data):
            lo = layouts[idx_out]
            rg = r_gu_list[idx_out]
            rd = r_dn_list[idx_out]
            wgu_b_raw, s2_wgu_b, bo_wgu_b = quantize_nvfp4_planar_np(ld["W_gu_base"], planar_p6=True)
            wdn_b_raw, s2_wdn_b, bo_wdn_b = quantize_nvfp4_planar_np(ld["W_dn_base"], planar_p6=True)

            v_gu_buf = bytearray(n_experts * lo["stride_v_gu"])
            u_gu_buf = bytearray(n_experts * lo["stride_u_gu"])
            v_dn_buf = bytearray(n_experts * lo["stride_v_dn"])
            u_dn_buf = bytearray(n_experts * lo["stride_u_dn"])

            s2_v_gu = np.zeros(n_experts, dtype=np.float32)
            s2_u_gu = np.zeros(n_experts, dtype=np.float32)
            s2_v_dn = np.zeros(n_experts, dtype=np.float32)
            s2_u_dn = np.zeros(n_experts, dtype=np.float32)
            bo_v_gu = np.zeros(n_experts, dtype=np.uint8)
            bo_v_dn = np.zeros(n_experts, dtype=np.uint8)

            V_gu_np = np.asarray(ld["V_gu"], dtype=np.float32)
            U_gu_np = np.asarray(ld["U_gu"], dtype=np.float32)
            V_dn_np = np.asarray(ld["V_dn"], dtype=np.float32)
            U_dn_np = np.asarray(ld["U_dn"], dtype=np.float32)
            if V_gu_np.shape != (n_experts, rg, hidden) or U_gu_np.shape != (n_experts, 2 * moe_inter, rg):
                raise ValueError(f"Layer {idx_out}: Gate+Up factor shape mismatch for r_gu={rg}")
            if V_dn_np.shape != (n_experts, rd, moe_inter) or U_dn_np.shape != (n_experts, hidden, rd):
                raise ValueError(f"Layer {idx_out}: Down factor shape mismatch for r_dn={rd}")

            for e in range(n_experts):
                b_vg, s2_v_gu[e], bo_v_gu[e] = quantize_nvfp4_planar_np(V_gu_np[e], planar_p6=True)
                b_ug, s2_u_gu[e], _ = quantize_nvfp4_planar_np(U_gu_np[e], planar_p6=False)
                b_vd, s2_v_dn[e], bo_v_dn[e] = quantize_nvfp4_planar_np(V_dn_np[e], planar_p6=True)
                b_ud, s2_u_dn[e], _ = quantize_nvfp4_planar_np(U_dn_np[e], planar_p6=False)
                v_gu_buf[e * lo["stride_v_gu"] : e * lo["stride_v_gu"] + len(b_vg)] = b_vg
                u_gu_buf[e * lo["stride_u_gu"] : e * lo["stride_u_gu"] + len(b_ug)] = b_ug
                v_dn_buf[e * lo["stride_v_dn"] : e * lo["stride_v_dn"] + len(b_vd)] = b_vd
                u_dn_buf[e * lo["stride_u_dn"] : e * lo["stride_u_dn"] + len(b_ud)] = b_ud

            alpha_gu = np.asarray(ld["alpha_gu"], dtype=np.float32)
            alpha_dn = np.asarray(ld["alpha_dn"], dtype=np.float32)
            sc_raw = (
                s2_v_gu.astype("<f4").tobytes()
                + s2_u_gu.astype("<f4").tobytes()
                + s2_v_dn.astype("<f4").tobytes()
                + s2_u_dn.astype("<f4").tobytes()
                + alpha_gu.astype("<f4").tobytes()
                + alpha_dn.astype("<f4").tobytes()
                + bo_v_gu.tobytes()
                + bo_v_dn.tobytes()
            )
            sc_pad = sc_raw + b"\x00" * (lo["scales"] - len(sc_raw))

            off_wgu = running_off
            off_wdn = off_wgu + lo["w_gu_base"]
            off_vgu = off_wdn + lo["w_dn_base"]
            off_ugu = off_vgu + n_experts * lo["stride_v_gu"]
            off_vdn = off_ugu + n_experts * lo["stride_u_gu"]
            off_udn = off_vdn + n_experts * lo["stride_v_dn"]
            off_sc = off_udn + n_experts * lo["stride_u_dn"]
            running_off += lo["layer_bytes"]

            fout.write(wgu_b_raw + b"\x00" * (lo["w_gu_base"] - len(wgu_b_raw)))
            fout.write(wdn_b_raw + b"\x00" * (lo["w_dn_base"] - len(wdn_b_raw)))
            fout.write(v_gu_buf)
            fout.write(u_gu_buf)
            fout.write(v_dn_buf)
            fout.write(u_dn_buf)
            fout.write(sc_pad)

            layer_entries.append(
                SBM1_LAYER_STRUCT.pack(
                    off_wgu, off_wdn, off_vgu, off_ugu, off_vdn, off_udn, off_sc,
                    lo["layer_bytes"],
                    float(s2_wgu_b), float(s2_wdn_b),
                    int(bo_wgu_b), int(bo_wdn_b),
                    lo["stride_v_gu"], lo["stride_u_gu"],
                    lo["stride_v_dn"], lo["stride_u_dn"],
                )
            )

        assert running_off == total_payload
        fout.seek(0)
        fout.write(
            pack_sbm1_header(
                version=ver,
                n_layers=n_packed,
                hidden=hidden,
                moe_inter=moe_inter,
                n_experts=n_experts,
                r_gu_list=r_gu_list,
                r_dn_list=r_dn_list,
                flags=flags,
                total_payload_bytes=total_payload,
            )
        )
        for ent in layer_entries:
            fout.write(ent)

    return {
        "out_path": str(out_path),
        "version": ver,
        "header_bytes": hdr_bytes,
        "n_layers": n_packed,
        "hidden": hidden,
        "moe_inter": moe_inter,
        "n_experts": n_experts,
        "rank_gu_per_layer": [int(x) for x in r_gu_list],
        "rank_dn_per_layer": [int(x) for x in r_dn_list],
        "total_payload_bytes": total_payload,
        "file_bytes": out_path.stat().st_size,
    }


def pack_sbm1(
    cache_dir: Path,
    out_path: Path,
    *,
    rank_gu: int = 96,
    rank_dn: int = 96,
    rank_gu_per_layer: list[int] | None = None,
    rank_dn_per_layer: list[int] | None = None,
    sbm1_version: int | None = None,
    base_mode: str = "mean",
    svd_mode: str = "fisher",
    layers: list[int] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    with NeutrNvfp4Reader(cache_dir) as rdr:
        man = rdr.manifest
        n_layers_total = int(man["n_layers"])
        H = int(man["hidden"])
        I = int(man["moe_inter"])
        E = int(man["n_experts"])
        target_layers = list(range(n_layers_total)) if layers is None else list(layers)
        n_packed = len(target_layers)

        if rank_gu_per_layer is not None or rank_dn_per_layer is not None:
            if rank_gu_per_layer is None or rank_dn_per_layer is None:
                raise ValueError("Both rank_gu_per_layer and rank_dn_per_layer must be provided together")
            if len(rank_gu_per_layer) == n_layers_total and len(rank_dn_per_layer) == n_layers_total:
                r_gu_list = [int(rank_gu_per_layer[il]) for il in target_layers]
                r_dn_list = [int(rank_dn_per_layer[il]) for il in target_layers]
            elif len(rank_gu_per_layer) == n_packed and len(rank_dn_per_layer) == n_packed:
                r_gu_list = [int(x) for x in rank_gu_per_layer]
                r_dn_list = [int(x) for x in rank_dn_per_layer]
            else:
                raise ValueError(
                    f"Per-layer rank schedule length ({len(rank_gu_per_layer)}, {len(rank_dn_per_layer)}) "
                    f"must match n_layers_total={n_layers_total} or n_packed={n_packed}"
                )
        else:
            r_gu_list = [int(rank_gu)] * n_packed
            r_dn_list = [int(rank_dn)] * n_packed

        ver = resolve_sbm1_version(r_gu_list, r_dn_list, sbm1_version)
        layouts = [sbm1_layer_payload_bytes(H, I, E, rg, rd) for rg, rd in zip(r_gu_list, r_dn_list)]
        hdr_bytes = sbm1_header_bytes(ver)
        payload_off = align64(hdr_bytes + n_packed * SBM1_LAYER_STRUCT.size)
        total_payload = sum(lo["layer_bytes"] for lo in layouts)

        flags = SBM1_FLAG_HAS_ALPHA
        if svd_mode == "fisher":
            flags |= SBM1_FLAG_FISHER_SVD

        out_path.parent.mkdir(parents=True, exist_ok=True)
        layer_entries: list[bytes] = []
        running_off = 0
        with open(out_path, "wb") as fout:
            # Reserve header + directory
            fout.write(b"\x00" * payload_off)

            for idx_out, il in enumerate(target_layers):
                tl = time.time()
                rg = r_gu_list[idx_out]
                rd = r_dn_list[idx_out]
                layout = layouts[idx_out]
                L = man["layers"][il]
                Wg = rdr.read_nvfp4_experts(L["ffn_gate_exps"])
                Wu = rdr.read_nvfp4_experts(L["ffn_up_exps"])
                Wd = rdr.read_nvfp4_experts(L["ffn_down_exps"])
                Wgu = torch.cat([Wg, Wu], dim=1)  # [E, 2I, H]

                Wgu_base, alpha_gu = compute_shared_base(Wgu, base_mode)
                Wdn_base, alpha_dn = compute_shared_base(Wd, base_mode)
                dWgu = Wgu - alpha_gu.view(E, 1, 1) * Wgu_base.unsqueeze(0)
                dWdn = Wd - alpha_dn.view(E, 1, 1) * Wdn_base.unsqueeze(0)

                col_scale_gu = None
                col_cov_dn = None
                if svd_mode == "fisher" and "hc_ffn_norm" in L:
                    hc_norm = rdr.read_dense_f32(L["hc_ffn_norm"]).view(-1, H)
                    col_scale_gu = hc_norm.pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
                    torch.manual_seed(1337 + il)
                    X_cal = torch.randn((256, H), device=Wg.device) * col_scale_gu.view(1, H)
                    # Batched diagonal SwiGLU channel RMS weighting (fast for all 256 experts!)
                    H_rms = torch.empty((E, I), dtype=torch.float32, device=Wg.device)
                    for e0 in range(0, E, 32):
                        e1 = min(E, e0 + 32)
                        hg = torch.einsum("eih,nh->eni", Wg[e0:e1], X_cal)
                        hu = torch.einsum("eih,nh->eni", Wu[e0:e1], X_cal)
                        ha = torch.nn.functional.silu(hg) * hu
                        H_rms[e0:e1] = ha.pow(2).mean(dim=1).sqrt().clamp_min(1e-4)
                    col_cov_dn = torch.diag_embed(H_rms)

                U_gu, V_gu = factorize_residual_svd(dWgu, rg, col_diag_scale=col_scale_gu)
                U_dn, V_dn = factorize_residual_svd(dWdn, rd, col_sqrt_cov=col_cov_dn)

                # Quantize shared bases (Planar-P6)
                wgu_b_raw, s2_wgu_b, bo_wgu_b = quantize_nvfp4_planar_np(Wgu_base.cpu().numpy(), planar_p6=True)
                wdn_b_raw, s2_wdn_b, bo_wdn_b = quantize_nvfp4_planar_np(Wdn_base.cpu().numpy(), planar_p6=True)

                # Quantize per-expert U/V
                v_gu_buf = bytearray(E * layout["stride_v_gu"])
                u_gu_buf = bytearray(E * layout["stride_u_gu"])
                v_dn_buf = bytearray(E * layout["stride_v_dn"])
                u_dn_buf = bytearray(E * layout["stride_u_dn"])

                s2_v_gu = np.zeros(E, dtype=np.float32)
                s2_u_gu = np.zeros(E, dtype=np.float32)
                s2_v_dn = np.zeros(E, dtype=np.float32)
                s2_u_dn = np.zeros(E, dtype=np.float32)
                bo_v_gu = np.zeros(E, dtype=np.uint8)
                bo_v_dn = np.zeros(E, dtype=np.uint8)

                U_gu_np, V_gu_np = U_gu.numpy(), V_gu.numpy()
                U_dn_np, V_dn_np = U_dn.numpy(), V_dn.numpy()
                for e in range(E):
                    b_vg, s2_v_gu[e], bo_v_gu[e] = quantize_nvfp4_planar_np(V_gu_np[e], planar_p6=True)
                    b_ug, s2_u_gu[e], _ = quantize_nvfp4_planar_np(U_gu_np[e], planar_p6=False)
                    b_vd, s2_v_dn[e], bo_v_dn[e] = quantize_nvfp4_planar_np(V_dn_np[e], planar_p6=True)
                    b_ud, s2_u_dn[e], _ = quantize_nvfp4_planar_np(U_dn_np[e], planar_p6=False)
                    v_gu_buf[e * layout["stride_v_gu"] : e * layout["stride_v_gu"] + len(b_vg)] = b_vg
                    u_gu_buf[e * layout["stride_u_gu"] : e * layout["stride_u_gu"] + len(b_ug)] = b_ug
                    v_dn_buf[e * layout["stride_v_dn"] : e * layout["stride_v_dn"] + len(b_vd)] = b_vd
                    u_dn_buf[e * layout["stride_u_dn"] : e * layout["stride_u_dn"] + len(b_ud)] = b_ud

                sc_raw = (
                    s2_v_gu.astype("<f4").tobytes()
                    + s2_u_gu.astype("<f4").tobytes()
                    + s2_v_dn.astype("<f4").tobytes()
                    + s2_u_dn.astype("<f4").tobytes()
                    + alpha_gu.cpu().numpy().astype("<f4").tobytes()
                    + alpha_dn.cpu().numpy().astype("<f4").tobytes()
                    + bo_v_gu.tobytes()
                    + bo_v_dn.tobytes()
                )
                sc_pad = sc_raw + b"\x00" * (layout["scales"] - len(sc_raw))

                off_wgu = running_off
                off_wdn = off_wgu + layout["w_gu_base"]
                off_vgu = off_wdn + layout["w_dn_base"]
                off_ugu = off_vgu + E * layout["stride_v_gu"]
                off_vdn = off_ugu + E * layout["stride_u_gu"]
                off_udn = off_vdn + E * layout["stride_v_dn"]
                off_sc = off_udn + E * layout["stride_u_dn"]
                running_off += layout["layer_bytes"]

                # Write padded sections
                fout.write(wgu_b_raw + b"\x00" * (layout["w_gu_base"] - len(wgu_b_raw)))
                fout.write(wdn_b_raw + b"\x00" * (layout["w_dn_base"] - len(wdn_b_raw)))
                fout.write(v_gu_buf)
                fout.write(u_gu_buf)
                fout.write(v_dn_buf)
                fout.write(u_dn_buf)
                fout.write(sc_pad)

                layer_entries.append(
                    SBM1_LAYER_STRUCT.pack(
                        off_wgu, off_wdn, off_vgu, off_ugu, off_vdn, off_udn, off_sc,
                        layout["layer_bytes"],
                        float(s2_wgu_b), float(s2_wdn_b),
                        int(bo_wgu_b), int(bo_wdn_b),
                        layout["stride_v_gu"], layout["stride_u_gu"],
                        layout["stride_v_dn"], layout["stride_u_dn"],
                    )
                )
                print(
                    f"[pack] L{il:02d} ({idx_out + 1}/{n_packed}) r=({rg},{rd}) packed "
                    f"({layout['layer_bytes'] / 1048576:.2f} MiB) in {time.time() - tl:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )

            assert running_off == total_payload
            # Seek back and write header + directory
            fout.seek(0)
            fout.write(
                pack_sbm1_header(
                    version=ver,
                    n_layers=n_packed,
                    hidden=H,
                    moe_inter=I,
                    n_experts=E,
                    r_gu_list=r_gu_list,
                    r_dn_list=r_dn_list,
                    flags=flags,
                    total_payload_bytes=total_payload,
                )
            )
            for ent in layer_entries:
                fout.write(ent)

    file_bytes = out_path.stat().st_size
    return {
        "out_path": str(out_path),
        "version": ver,
        "header_bytes": hdr_bytes,
        "n_layers": n_packed,
        "hidden": H,
        "moe_inter": I,
        "n_experts": E,
        "rank_gu": max(r_gu_list),
        "rank_dn": max(r_dn_list),
        "rank_gu_per_layer": r_gu_list,
        "rank_dn_per_layer": r_dn_list,
        "base_mode": base_mode,
        "svd_mode": svd_mode,
        "total_payload_bytes": total_payload,
        "file_bytes": file_bytes,
        "file_gib": round(file_bytes / (1024 ** 3), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def verify_sbm1(path: Path) -> dict[str, Any]:
    file_size = path.stat().st_size
    if file_size < SBM1_HEADER_STRUCT.size:
        raise ValueError(f"{path} smaller than 64B SBM1 header")
    with open(path, "rb") as f:
        hdr = read_sbm1_header(f)
        ver = hdr["version"]
        hdr_bytes = hdr["header_bytes"]
        n_layers = hdr["n_layers"]
        H = hdr["hidden"]
        I = hdr["moe_inter"]
        E = hdr["n_experts"]
        r_gu_list = hdr["rank_gu_per_layer"]
        r_dn_list = hdr["rank_dn_per_layer"]
        total_payload = hdr["total_payload_bytes"]

        payload_off = align64(hdr_bytes + n_layers * SBM1_LAYER_STRUCT.size)
        if payload_off + total_payload != file_size:
            raise ValueError(f"Size mismatch: header expects {payload_off + total_payload}, got {file_size}")

        entries = [SBM1_LAYER_STRUCT.unpack(f.read(SBM1_LAYER_STRUCT.size)) for _ in range(n_layers)]
        running_off = 0
        for il, ent in enumerate(entries):
            lo = sbm1_layer_payload_bytes(H, I, E, r_gu_list[il], r_dn_list[il])
            off_wgu, off_wdn, off_vgu, off_ugu, off_vdn, off_udn, off_sc, lbytes = ent[:8]
            _s2_wgu, _s2_wdn, _bo_wgu, _bo_wdn, st_vgu, st_ugu, st_vdn, st_udn = ent[8:]
            exp_wgu = running_off
            exp_wdn = exp_wgu + lo["w_gu_base"]
            exp_vgu = exp_wdn + lo["w_dn_base"]
            exp_ugu = exp_vgu + E * lo["stride_v_gu"]
            exp_vdn = exp_ugu + E * lo["stride_u_gu"]
            exp_udn = exp_vdn + E * lo["stride_v_dn"]
            exp_sc = exp_udn + E * lo["stride_u_dn"]
            if (
                st_vgu != lo["stride_v_gu"]
                or st_ugu != lo["stride_u_gu"]
                or st_vdn != lo["stride_v_dn"]
                or st_udn != lo["stride_u_dn"]
                or lbytes != lo["layer_bytes"]
                or off_wgu != exp_wgu
                or off_wdn != exp_wdn
                or off_vgu != exp_vgu
                or off_ugu != exp_ugu
                or off_vdn != exp_vdn
                or off_udn != exp_udn
                or off_sc != exp_sc
            ):
                raise ValueError(f"Layer {il}: offset/stride/bytes mismatch for r=({r_gu_list[il]},{r_dn_list[il]})")
            running_off += lo["layer_bytes"]
        if running_off != total_payload:
            raise ValueError(f"Cumulative payload {running_off} != header total_payload_bytes {total_payload}")

        # Spot-check layer 0 (and last layer when n_layers > 1) dequantization (no NaNs/Infs)
        check_indices = [0] if n_layers == 1 else [0, n_layers - 1]
        l0_wgu_rms = 0.0
        l0_wdn_rms = 0.0
        for ci in check_indices:
            ent = entries[ci]
            rg, rd = r_gu_list[ci], r_dn_list[ci]
            off_wgu, off_wdn, off_vgu, off_ugu, off_vdn, off_udn, off_sc, _ = ent[:8]
            s2_wgu, s2_wdn, bo_wgu, bo_wdn, st_vgu, st_ugu, st_vdn, st_udn = ent[8:]
            f.seek(payload_off + off_wgu)
            wgu_dq = dequantize_nvfp4_planar_np(f.read(p6_plane_bytes(2 * I, H)), 2 * I, H, s2_wgu, planar_p6=True, base_off=bo_wgu)
            f.seek(payload_off + off_wdn)
            wdn_dq = dequantize_nvfp4_planar_np(f.read(p6_plane_bytes(H, I)), H, I, s2_wdn, planar_p6=True, base_off=bo_wdn)
            f.seek(payload_off + off_sc)
            sc_bytes = f.read(E * (6 * 4 + 2))
            sc_f32 = np.frombuffer(sc_bytes[: 6 * E * 4], dtype="<f4").reshape(6, E)
            bo_vgu0 = int(sc_bytes[6 * E * 4])
            bo_vdn0 = int(sc_bytes[6 * E * 4 + E])
            f.seek(payload_off + off_vgu)
            vgu0 = dequantize_nvfp4_planar_np(f.read(p6_plane_bytes(rg, H)), rg, H, float(sc_f32[0, 0]), planar_p6=True, base_off=bo_vgu0)
            f.seek(payload_off + off_ugu)
            ugu0 = dequantize_nvfp4_planar_np(f.read(s8_plane_bytes(2 * I, rg)), 2 * I, rg, float(sc_f32[1, 0]), planar_p6=False)
            f.seek(payload_off + off_vdn)
            vdn0 = dequantize_nvfp4_planar_np(f.read(p6_plane_bytes(rd, I)), rd, I, float(sc_f32[2, 0]), planar_p6=True, base_off=bo_vdn0)
            f.seek(payload_off + off_udn)
            udn0 = dequantize_nvfp4_planar_np(f.read(s8_plane_bytes(H, rd)), H, rd, float(sc_f32[3, 0]), planar_p6=False)
            if not (
                np.isfinite(wgu_dq).all()
                and np.isfinite(wdn_dq).all()
                and np.isfinite(vgu0).all()
                and np.isfinite(ugu0).all()
                and np.isfinite(vdn0).all()
                and np.isfinite(udn0).all()
            ):
                raise ValueError(f"Non-finite weights detected in layer {ci}")
            if ci == 0:
                l0_wgu_rms = float(np.sqrt(np.mean(wgu_dq ** 2)))
                l0_wdn_rms = float(np.sqrt(np.mean(wdn_dq ** 2)))

    is_uniform = (len(set(r_gu_list)) == 1) and (len(set(r_dn_list)) == 1)
    return {
        "valid": True,
        "path": str(path),
        "version": ver,
        "header_bytes": hdr_bytes,
        "n_layers": n_layers,
        "hidden": H,
        "moe_inter": I,
        "n_experts": E,
        "rank_gu": hdr["rank_gu"],
        "rank_dn": hdr["rank_dn"],
        "rank_gu_per_layer": r_gu_list,
        "rank_dn_per_layer": r_dn_list,
        "is_uniform_ranks": is_uniform,
        "flags": hdr["flags"],
        "total_payload_bytes": total_payload,
        "file_bytes": file_size,
        "l0_wgu_base_rms": round(l0_wgu_rms, 6),
        "l0_wdn_base_rms": round(l0_wdn_rms, 6),
    }


# =============================================================================
# Post-Factorization Self-Distillation Recovery Blueprint (`--distill-recover`)
# =============================================================================

DISTILL_RECOVER_BLUEPRINT = """
=== Tier 4B Shared-Basis + Rank-r MoE Self-Distillation Recovery Blueprint ===

Empirical finding on Qwen4-35B-A3B (`E=256, I=512, H=2048`):
  Because Qwen4 was pretrained with a dedicated shared expert (`ffn_*_shexp`),
  zero-shot weight-space cross-expert centroid energy is ~0.4-0.75% (`~1/256`),
  and pure Frobenius SVD at r=96 retains ~30-34% (Gate+Up) / ~37-43% (Down)
  weight energy (while SwiGLU Fisher-SVD raises Down retained output variance to
  61-82% at r=96 and 72-88% at r=128).

To recover near-lossless target accuracy while keeping the 5-8x DRAM reduction:

  Stage A (Activation Covariance Calibration, ~2 min on Spark):
    1. Stream 2,048 diverse tokens (code + math + prose + chat) through the
       frozen BF16/NVFP4 teacher (`Qwen4-35B-A3B`).
    2. Collect per-layer input covariance `Sigma_x[l]` (2048x2048) AND per-expert
       routed SwiGLU hidden covariance `Sigma_h[l, e]` (512x512).
    3. Initialize `(W_base, U_e, V_e)` with exact Fisher-SVD (`factorize_residual_svd`).

  Stage B (Layer-Wise Block Reconstruction + End-to-End KL Self-Distillation):
    1. Freeze embeddings, GDN/attention, routers, and shared experts.
    2. Parameterize each MoE layer as `SbmMoeLayer`:
         y_gu(x, e) = alpha_gu[e] * (x @ W_gu_base^T) + (x @ V_gu[e]^T) @ U_gu[e]^T
         h_e        = SiLU(y_gate) * y_up
         y_out(x)   = (sum_e g_e alpha_dn[e] h_e) @ W_dn_base^T
                      + sum_e g_e ((h_e @ V_dn[e]^T) @ U_dn[e]^T)
       with Straight-Through Estimator (STE) NVFP4 fake-quantization on
       `W_base`, `U_e`, and `V_e`.
    3. Crucially: train `W_gu_base` and `W_dn_base` JOINTLY with `(U_e, V_e)`!
       Backprop naturally shifts common cross-expert features into `W_base`
       (which starts at ~0.5% energy and grows to absorb shared manifolds),
       leaving compact rank-r `U_e V_e^T` strictly for expert-specific deltas!
    4. Objective (2,000-4,000 steps, AdamW lr=3e-4 cosine, 1M-4M tokens):
         L = KL(p_teacher || p_student) + 0.5 * sum_l (1 - cos(y_l^T, y_l^S))
    5. Re-pack recovered `(W_base, U_e, V_e)` directly to `.sbm1` (`SBM1_FLAG_DISTILL_RECOVERED`).
"""


def run_distill_recover_smoke(rank: int = 96, steps: int = 80) -> dict[str, Any]:
    """Self-contained PyTorch recovery-loop demonstration on a synthetic Qwen4-shaped MoE layer."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for --distill-recover")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, I, E_sub, K = 2048, 512, 16, 4  # compact 16-expert slice for <5s smoke test
    torch.manual_seed(0)
    # Synthetic teacher experts with shared manifold + low-rank + isotropic tail
    W_shared_t = torch.randn((2 * I, H), device=device) * 0.02
    Wg_u_t = W_shared_t.unsqueeze(0) + torch.randn((E_sub, 2 * I, H), device=device) * 0.015
    Wd_shared_t = torch.randn((H, I), device=device) * 0.02
    Wd_t = Wd_shared_t.unsqueeze(0) + torch.randn((E_sub, H, I), device=device) * 0.015

    # Init student via shared mean + rank-r SVD
    Wgu_b = torch.nn.Parameter(Wg_u_t.mean(dim=0).clone())
    Wdn_b = torch.nn.Parameter(Wd_t.mean(dim=0).clone())
    U_gu_0, V_gu_0 = factorize_residual_svd(Wg_u_t - Wgu_b.data.unsqueeze(0), rank)
    U_dn_0, V_dn_0 = factorize_residual_svd(Wd_t - Wdn_b.data.unsqueeze(0), rank)
    U_gu = torch.nn.Parameter(U_gu_0.to(device))
    V_gu = torch.nn.Parameter(V_gu_0.to(device))
    U_dn = torch.nn.Parameter(U_dn_0.to(device))
    V_dn = torch.nn.Parameter(V_dn_0.to(device))

    opt = torch.optim.AdamW([
        {"params": [Wgu_b, Wdn_b], "lr": 1e-4},
        {"params": [U_gu, V_gu, U_dn, V_dn], "lr": 1e-3},
    ], weight_decay=0.0)

    # Low-dimensional realistic token manifold (effective dim 128 inside H=2048, 128 calibration tokens)
    basis_x = torch.randn((128, H), device=device) / math.sqrt(128.0)
    x_cal = torch.randn((128, 128), device=device) @ basis_x
    idx_cal = torch.randint(0, E_sub, (128, K), device=device)
    gw_cal = torch.softmax(torch.randn((128, K), device=device), dim=-1)

    def fwd_teacher(x: "torch.Tensor", idx: "torch.Tensor", gw: "torch.Tensor") -> "torch.Tensor":
        out = torch.zeros_like(x)
        for k in range(K):
            e = idx[:, k]
            gu = torch.bmm(Wg_u_t[e], x.unsqueeze(-1)).squeeze(-1)
            h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
            y = torch.bmm(Wd_t[e], h.unsqueeze(-1)).squeeze(-1)
            out = out + gw[:, k : k + 1] * y
        return out

    def fwd_student(x: "torch.Tensor", idx: "torch.Tensor", gw: "torch.Tensor") -> "torch.Tensor":
        y_gu_base = x @ Wgu_b.T  # [B, 2I] ONCE!
        h_bar = torch.zeros((x.shape[0], I), device=device)
        out_res = torch.zeros_like(x)
        for k in range(K):
            e = idx[:, k]
            z_gu = torch.bmm(V_gu[e], x.unsqueeze(-1)).squeeze(-1)
            y_gu = y_gu_base + torch.bmm(U_gu[e], z_gu.unsqueeze(-1)).squeeze(-1)
            h = torch.nn.functional.silu(y_gu[:, :I]) * y_gu[:, I:]
            w_k = gw[:, k : k + 1]
            h_bar = h_bar + w_k * h
            z_dn = torch.bmm(V_dn[e], h.unsqueeze(-1)).squeeze(-1)
            out_res = out_res + w_k * torch.bmm(U_dn[e], z_dn.unsqueeze(-1)).squeeze(-1)
        return (h_bar @ Wdn_b.T) + out_res  # W_dn_base ONCE!

    with torch.no_grad():
        y_t_cal = fwd_teacher(x_cal, idx_cal, gw_cal)

    cos_init = 0.0
    cos_final = 0.0
    for step in range(steps):
        y_s = fwd_student(x_cal, idx_cal, gw_cal)
        cos = torch.nn.functional.cosine_similarity(y_t_cal, y_s, dim=-1).mean()
        loss = torch.nn.functional.mse_loss(y_s, y_t_cal) + 0.05 * (1.0 - cos)
        if step == 0:
            cos_init = float(cos.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        cos_final = float(cos.item())

    return {
        "distill_smoke_ok": cos_final > cos_init + 0.15,
        "rank": rank,
        "steps": steps,
        "cos_init": round(cos_init, 4),
        "cos_final": round(cos_final, 4),
    }


# =============================================================================
# Diagonal-Fisher Elasticity Per-Layer Rank Allocator (`--rank-alloc {uniform,diag_fisher}`)
#   Winning Lane 6 allocator (-22.06% held-out KL(T=3), 32/32 wins, p=4.66e-10
#   at strictly identical payload bytes to uniform r=64; all ranks % 32 == 0).
# =============================================================================

SBM1_LAYER_BANDS: tuple[tuple[str, int, int], ...] = (
    ("L0-11", 0, 12),
    ("L12-19", 12, 20),
    ("L20-27", 20, 28),
    ("L28-39", 28, 40),
)

# Winning Qwen4-35B-A3B 40-layer diag_fisher (kl_single) schedule from Lane 6
# (sum_r_gu == 2560, sum_r_dn == 2560, exact 2,119,045,120 payload bytes == uniform r=64).
DIAG_FISHER_QWEN4_L40_R_GU: tuple[int, ...] = (
    256, 192, 32, 224, 64, 32, 224, 128, 64, 32, 32, 32,
    32, 64, 96, 64, 32, 192, 32, 32,
    64, 32, 32, 32, 32, 64, 32, 32,
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
)
DIAG_FISHER_QWEN4_L40_R_DN: tuple[int, ...] = (
    224, 32, 32, 160, 32, 64, 192, 160, 96, 32, 32, 32,
    32, 96, 160, 128, 32, 160, 32, 32,
    64, 32, 32, 64, 32, 128, 32, 32,
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
)


def sbm1_role_rank_bytes(hidden: int, moe_inter: int, n_experts: int, rank: int, role: str) -> int:
    """Exact variable SBM1 payload bytes for a single layer U/V factors in `role` (gu or dn)."""
    if (rank & 31) != 0 or rank <= 0:
        raise ValueError(f"rank must be > 0 and a multiple of 32, got {rank}")
    if role == "gu":
        return n_experts * (align64(p6_plane_bytes(rank, hidden)) + align64(s8_plane_bytes(2 * moe_inter, rank)))
    if role == "dn":
        return n_experts * (align64(p6_plane_bytes(rank, moe_inter)) + align64(s8_plane_bytes(hidden, rank)))
    raise ValueError(f"Unknown role {role!r}")


def sbm1_schedule_payload_bytes(
    hidden: int,
    moe_inter: int,
    n_experts: int,
    r_gu_list: list[int],
    r_dn_list: list[int],
    *,
    min_rank: int = 32,
    max_rank: int = 256,
) -> dict[str, Any]:
    """Compute and validate exact total SBM1 payload bytes across a per-layer rank schedule."""
    validate_sbm1_ranks(r_gu_list, r_dn_list)
    per_layer_bytes: list[int] = []
    for il, (rg, rd) in enumerate(zip(r_gu_list, r_dn_list)):
        if not (min_rank <= rg <= max_rank and min_rank <= rd <= max_rank):
            raise ValueError(f"Layer {il}: ranks ({rg}, {rd}) outside [{min_rank}, {max_rank}]")
        per_layer_bytes.append(sbm1_layer_payload_bytes(hidden, moe_inter, n_experts, rg, rd)["layer_bytes"])
    return {
        "n_layers": len(r_gu_list),
        "sum_r_gu": int(sum(r_gu_list)),
        "sum_r_dn": int(sum(r_dn_list)),
        "total_payload_bytes": int(sum(per_layer_bytes)),
        "total_payload_gib": round(float(sum(per_layer_bytes)) / (1024 ** 3), 6),
        "per_layer_bytes": per_layer_bytes,
    }


def summarize_band_ranks(r_gu: list[int], r_dn: list[int]) -> dict[str, dict[str, float | int]]:
    """Summarize mean & total allocated ranks across L0-11, L12-19, L20-27, L28-39."""
    n = len(r_gu)
    out: dict[str, dict[str, float | int]] = {}
    for bname, lo, hi in SBM1_LAYER_BANDS:
        hi_c = min(hi, n)
        if lo >= hi_c:
            continue
        gu_s = r_gu[lo:hi_c]
        dn_s = r_dn[lo:hi_c]
        tot_s = [a + b for a, b in zip(gu_s, dn_s)]
        out[bname] = {
            "n_layers": hi_c - lo,
            "r_gu_total": int(sum(gu_s)),
            "r_gu_mean": round(float(np.mean(gu_s)), 3),
            "r_dn_total": int(sum(dn_s)),
            "r_dn_mean": round(float(np.mean(dn_s)), 3),
            "combined_total": int(sum(tot_s)),
            "combined_mean": round(float(np.mean(tot_s)), 3),
        }
    return out


def parse_min_rank_bands(
    specs: list[str] | dict[str, int] | None,
    n_layers: int,
    *,
    min_rank: int = 32,
    max_rank: int = 256,
) -> tuple[list[int], dict[str, int]]:
    """Parse optional per-band minimum rank floors (e.g. [L20-27:64] or {L20-27: 64}).

    Accepts named bands (L0-11, L12-19, L20-27, L28-39) or inclusive numeric ranges
    (L20-27:64 or 20-27:64). Enforces floor % 32 == 0 and min_rank <= floor <= max_rank.
    """
    floors = [int(min_rank)] * n_layers
    parsed: dict[str, int] = {}
    if not specs:
        return floors, parsed

    named = {name: (lo, hi) for name, lo, hi in SBM1_LAYER_BANDS}
    items: list[tuple[str, int]] = []
    if isinstance(specs, dict):
        items = [(str(k).strip(), int(v)) for k, v in specs.items()]
    else:
        for raw in specs:
            txt = str(raw).strip()
            if not txt:
                continue
            if ":" not in txt:
                raise ValueError(f"Invalid --min-rank-band {txt!r}; expected BAND:RANK (e.g. L20-27:64)")
            b_part, r_part = txt.rsplit(":", 1)
            items.append((b_part.strip(), int(r_part.strip())))

    for band_key, r_floor in items:
        if r_floor <= 0 or (r_floor & 31) != 0:
            raise ValueError(f"--min-rank-band {band_key}:{r_floor} rank must be > 0 and a multiple of 32")
        if not (min_rank <= r_floor <= max_rank):
            raise ValueError(f"--min-rank-band {band_key}:{r_floor} outside [{min_rank}, {max_rank}]")
        if band_key in named:
            lo, hi = named[band_key]
        else:
            b_clean = band_key[1:] if band_key[:1] in ("L", "l") else band_key
            if "-" not in b_clean:
                raise ValueError(f"Unknown band specifier {band_key!r}; expected e.g. L20-27")
            lo_s, hi_s = b_clean.split("-", 1)
            lo, hi = int(lo_s), int(hi_s) + 1
        lo_c = max(0, lo)
        hi_c = min(n_layers, hi)
        if lo_c >= hi_c:
            raise ValueError(f"--min-rank-band {band_key!r} does not intersect 0..{n_layers - 1}")
        for l in range(lo_c, hi_c):
            if r_floor > floors[l]:
                floors[l] = r_floor
        parsed[band_key] = r_floor
    return floors, parsed


def _solve_rank_budget_dp(
    cost_grid: np.ndarray,
    rank_grid: list[int],
    target_rank_sum: int,
    min_rank_per_layer: list[int] | None = None,
) -> tuple[list[int], float]:
    """Exact 1D budget DP minimizing sum_{l=0..L-1} cost_grid[l, idx_l]
    subject to r[l] in rank_grid (multiples of 32) and sum_l r[l] == target_rank_sum.
    """
    L, K = cost_grid.shape
    if len(rank_grid) != K:
        raise ValueError("rank_grid length mismatch")
    step = 32
    units = [r // step for r in rank_grid]
    if any(u * step != r or u <= 0 for u, r in zip(units, rank_grid)):
        raise ValueError(f"All ranks in rank_grid must be positive multiples of 32: {rank_grid}")
    if target_rank_sum % step != 0:
        raise ValueError(f"target_rank_sum={target_rank_sum} must be a multiple of 32")
    target_u = target_rank_sum // step
    u_min_g, u_max = min(units), max(units)
    if min_rank_per_layer is None:
        u_min_l = [u_min_g] * L
    else:
        if len(min_rank_per_layer) != L:
            raise ValueError(f"min_rank_per_layer length {len(min_rank_per_layer)} != L={L}")
        u_min_l = []
        for l, mr in enumerate(min_rank_per_layer):
            if mr % step != 0 or mr <= 0:
                raise ValueError(f"Layer {l}: min_rank={mr} must be a positive multiple of 32")
            ul = max(u_min_g, mr // step)
            if ul > u_max:
                raise ValueError(f"Layer {l}: min_rank={mr} exceeds max(rank_grid)={u_max * step}")
            u_min_l.append(ul)

    tot_min_u = sum(u_min_l)
    if not (tot_min_u <= target_u <= L * u_max):
        raise ValueError(
            f"Infeasible budget {target_rank_sum} (min required={tot_min_u * step}, max={L * u_max * step})"
        )

    pref_min = [0] * L
    for l in range(1, L):
        pref_min[l] = pref_min[l - 1] + u_min_l[l - 1]
    suff_min = [0] * L
    for l in range(L - 2, -1, -1):
        suff_min[l] = suff_min[l + 1] + u_min_l[l + 1]

    inf = float("inf")
    dp = np.full((L, target_u + 1), inf, dtype=np.float64)
    back_k = np.full((L, target_u + 1), -1, dtype=np.int32)

    for k in range(K):
        uk = units[k]
        if uk >= u_min_l[0] and uk <= target_u - suff_min[0]:
            c0 = float(cost_grid[0, k])
            if c0 < dp[0, uk]:
                dp[0, uk] = c0
                back_k[0, uk] = k

    for l in range(1, L):
        rem_min = suff_min[l]
        rem_max = (L - 1 - l) * u_max
        p_min = pref_min[l]
        for k in range(K):
            uk = units[k]
            if uk < u_min_l[l]:
                continue
            s_lo = max(p_min + uk, target_u - rem_max)
            s_hi = min(l * u_max + uk, target_u - rem_min)
            if s_lo > s_hi:
                continue
            cand = dp[l - 1, s_lo - uk : s_hi + 1 - uk] + float(cost_grid[l, k])
            cur_slice = dp[l, s_lo : s_hi + 1]
            better = cand < cur_slice
            if np.any(better):
                cur_slice[better] = cand[better]
                back_k[l, s_lo : s_hi + 1][better] = k

    best_obj = float(dp[L - 1, target_u])
    if not math.isfinite(best_obj):
        raise RuntimeError("Rank budget DP failed to find a feasible schedule")

    chosen_k = [0] * L
    cur_s = target_u
    for l in range(L - 1, -1, -1):
        ck = int(back_k[l, cur_s])
        if ck < 0:
            raise RuntimeError(f"Rank budget DP backtrack failed at layer {l}")
        chosen_k[l] = ck
        cur_s -= units[ck]
    assert cur_s == 0
    return [rank_grid[k] for k in chosen_k], best_obj


def compute_hessian_distortion_curves(
    *,
    spectra_npz: Path | None = None,
    cache_dir: Path | None = None,
    hessian_npz: Path | None = None,
    rank_grid: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Load precomputed Fisher-SVD Hessian distortion curves or compute them on-the-fly."""
    grid = list(rank_grid) if rank_grid is not None else [32, 64, 96, 128, 160, 192, 224, 256]
    if spectra_npz is not None and Path(spectra_npz).is_file():
        z = np.load(spectra_npz)
        sv2_gu = z["sv2_gu_H"].astype(np.float64)
        sv2_dn = z["sv2_dn_H"].astype(np.float64)
        rem_gu = z["rem_gu_H"].astype(np.float64)
        rem_dn = z["rem_dn_H"].astype(np.float64)
        tot_gu = z["tot_gu_H"].astype(np.float64)
        tot_dn = z["tot_dn_H"].astype(np.float64)
        L = sv2_gu.shape[0]
        D_gu = np.zeros((L, len(grid)), dtype=np.float64)
        D_dn = np.zeros((L, len(grid)), dtype=np.float64)
        for ri, r in enumerate(grid):
            D_gu[:, ri] = np.maximum(0.0, rem_gu - np.sum(sv2_gu[:, :r], axis=1))
            D_dn[:, ri] = np.maximum(0.0, rem_dn - np.sum(sv2_dn[:, :r], axis=1))
        return {"ranks": np.array(grid, dtype=np.int32), "D_gu_H": D_gu, "D_dn_H": D_dn, "tot_gu_H": tot_gu, "tot_dn_H": tot_dn}

    if cache_dir is None or hessian_npz is None:
        raise ValueError("Need either --spectra-npz or both --cache-dir and --hessian-npz")
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required to compute Hessian distortion curves on-the-fly")

    hess = np.load(hessian_npz)
    H_gu_diag = hess["H_gu_diag"].astype(np.float32)
    H_dn_all = hess["H_dn_f16"].astype(np.float32)
    with NeutrNvfp4Reader(cache_dir) as rdr:
        man = rdr.manifest
        L = int(man["n_layers"])
        E = int(man["n_experts"])
        H = int(man["hidden"])
        D_gu = np.zeros((L, len(grid)), dtype=np.float64)
        D_dn = np.zeros((L, len(grid)), dtype=np.float64)
        tot_gu = np.zeros(L, dtype=np.float64)
        tot_dn = np.zeros(L, dtype=np.float64)
        dev = rdr.device
        for il in range(L):
            lm = man["layers"][il]
            Wg = rdr.read_nvfp4_experts(lm["ffn_gate_exps"])
            Wu = rdr.read_nvfp4_experts(lm["ffn_up_exps"])
            Wd = rdr.read_nvfp4_experts(lm["ffn_down_exps"])
            Wgu = torch.cat([Wg, Wu], dim=1)
            del Wg, Wu
            dWgu = Wgu - Wgu.mean(dim=0, keepdim=True)
            dWdn = Wd - Wd.mean(dim=0, keepdim=True)
            s_gu = torch.from_numpy(H_gu_diag[il]).to(dev).clamp_min(1e-8).sqrt()
            H_dn_l = torch.from_numpy(H_dn_all[il]).to(dev)
            H_dn_l = 0.5 * (H_dn_l + H_dn_l.T)
            ev_h, Q_h = torch.linalg.eigh(H_dn_l)
            ev_h = ev_h.clamp_min(0.0)
            ev_reg = ev_h + 1e-4 * ev_h.mean().clamp_min(1e-8)
            S_dn = (Q_h * ev_reg.sqrt().unsqueeze(0)) @ Q_h.T

            tot_gu[il] = float(((Wgu * s_gu.view(1, 1, H)) ** 2).sum().item() / E)
            tot_dn[il] = float((torch.matmul(Wd, S_dn) ** 2).sum().item() / E)
            del Wgu, Wd

            sv_gu = np.zeros(dWgu.shape[1], dtype=np.float64)
            rem_gu = 0.0
            for e0 in range(0, E, 32):
                Mw = dWgu[e0 : min(E, e0 + 32)] * s_gu.view(1, 1, H)
                rem_gu += float((Mw * Mw).sum().item())
                ev = torch.linalg.eigvalsh(torch.bmm(Mw, Mw.transpose(1, 2))).flip(1).clamp_min(0.0)
                sv_gu += ev.sum(dim=0).double().cpu().numpy()
            sv_gu /= E
            rem_gu /= E
            for ri, r in enumerate(grid):
                D_gu[il, ri] = float(max(0.0, rem_gu - np.sum(sv_gu[:r])))

            sv_dn = np.zeros(dWdn.shape[2], dtype=np.float64)
            rem_dn = 0.0
            for e0 in range(0, E, 64):
                Mw = torch.matmul(dWdn[e0 : min(E, e0 + 64)], S_dn)
                rem_dn += float((Mw * Mw).sum().item())
                ev = torch.linalg.eigvalsh(torch.bmm(Mw.transpose(1, 2), Mw)).flip(1).clamp_min(0.0)
                sv_dn += ev.sum(dim=0).double().cpu().numpy()
            sv_dn /= E
            rem_dn /= E
            for ri, r in enumerate(grid):
                D_dn[il, ri] = float(max(0.0, rem_dn - np.sum(sv_dn[:r])))
            del dWgu, dWdn
    return {"ranks": np.array(grid, dtype=np.int32), "D_gu_H": D_gu, "D_dn_H": D_dn, "tot_gu_H": tot_gu, "tot_dn_H": tot_dn}


def allocate_sbm1_ranks(
    *,
    rank_alloc: str = "uniform",
    n_layers: int = 40,
    hidden: int = 2048,
    moe_inter: int = 512,
    n_experts: int = 256,
    budget_rank_gu: int = 64,
    budget_rank_dn: int = 64,
    min_rank: int = 32,
    max_rank: int = 256,
    rank_grid: list[int] | None = None,
    D_gu_H: np.ndarray | None = None,
    D_dn_H: np.ndarray | None = None,
    calib_kl: dict[str, Any] | None = None,
    diag_fisher_mode: str = "kl_single",
    min_rank_bands: list[str] | dict[str, int] | None = None,
    beta_clip: tuple[float, float] = (0.5, 2.0),
) -> dict[str, Any]:
    """Compute byte-exact per-layer SBM1 rank allocation for {uniform, diag_fisher}.

    Guarantees:
      - r_gu[l] % 32 == 0, r_dn[l] % 32 == 0, min_rank <= r <= max_rank
      - sum_l r_gu[l] == n_layers * budget_rank_gu, sum_l r_dn[l] == n_layers * budget_rank_dn
      - Strictly identical total SBM1 payload bytes to uniform (byte_diff_vs_uniform == 0).
    """
    if rank_alloc not in ("uniform", "diag_fisher"):
        raise ValueError(f"Unsupported rank_alloc={rank_alloc!r}; expected uniform or diag_fisher")
    grid = list(rank_grid) if rank_grid is not None else list(range(min_rank, max_rank + 1, 32))
    if 64 not in grid or 32 not in grid:
        raise ValueError(f"rank_grid must include 32 and 64, got {grid}")
    idx32 = grid.index(32)
    idx64 = grid.index(64)
    target_gu = n_layers * budget_rank_gu
    target_dn = n_layers * budget_rank_dn
    uni_bytes = sbm1_schedule_payload_bytes(
        hidden, moe_inter, n_experts, [budget_rank_gu] * n_layers, [budget_rank_dn] * n_layers,
        min_rank=min_rank, max_rank=max_rank,
    )["total_payload_bytes"]
    min_rank_per_layer, parsed_min_bands = parse_min_rank_bands(
        min_rank_bands, n_layers, min_rank=min_rank, max_rank=max_rank
    )

    eta_per_layer: list[float] = []
    beta_per_layer: list[float] = []
    obj_gu = 0.0
    obj_dn = 0.0

    if rank_alloc == "uniform":
        r_gu = [budget_rank_gu] * n_layers
        r_dn = [budget_rank_dn] * n_layers
    else:
        if D_gu_H is None or D_dn_H is None:
            raise ValueError("rank_alloc=diag_fisher requires D_gu_H and D_dn_H distortion curves")
        D_gu = np.asarray(D_gu_H, dtype=np.float64)
        D_dn = np.asarray(D_dn_H, dtype=np.float64)
        if D_gu.shape != (n_layers, len(grid)) or D_dn.shape != (n_layers, len(grid)):
            raise ValueError(f"D_gu/D_dn shape mismatch: {D_gu.shape}, {D_dn.shape} vs {(n_layers, len(grid))}")

        if diag_fisher_mode == "hessian" or calib_kl is None:
            r_gu, obj_gu = _solve_rank_budget_dp(D_gu, grid, target_gu, min_rank_per_layer=min_rank_per_layer)
            r_dn, obj_dn = _solve_rank_budget_dp(D_dn, grid, target_dn, min_rank_per_layer=min_rank_per_layer)
        elif diag_fisher_mode == "kl_single":
            k_both64 = np.maximum(np.asarray(calib_kl["both_64"], dtype=np.float64), 1e-12)
            k_both32 = np.maximum(np.asarray(calib_kl["both_32"], dtype=np.float64), 1e-12)
            k_gu64 = np.maximum(np.asarray(calib_kl.get("gu_64", 0.5 * k_both64), dtype=np.float64), 1e-12)
            k_dn64 = np.maximum(np.asarray(calib_kl.get("dn_64", 0.5 * k_both64), dtype=np.float64), 1e-12)

            b32_tot = float(sbm1_layer_payload_bytes(hidden, moe_inter, n_experts, 32, 32)["layer_bytes"])
            b64_tot = float(sbm1_layer_payload_bytes(hidden, moe_inter, n_experts, 64, 64)["layer_bytes"])
            dlog_b = abs(math.log(b64_tot) - math.log(b32_tot))

            etas = np.zeros(n_layers, dtype=np.float64)
            betas = np.ones(n_layers, dtype=np.float64)
            C_gu = np.zeros((n_layers, len(grid)), dtype=np.float64)
            C_dn = np.zeros((n_layers, len(grid)), dtype=np.float64)
            for l in range(n_layers):
                etas[l] = abs(math.log(k_both32[l]) - math.log(k_both64[l])) / max(dlog_b, 1e-12)
                w_gu = k_gu64[l] / (k_gu64[l] + k_dn64[l])
                w_dn = k_dn64[l] / (k_gu64[l] + k_dn64[l])
                d_ratio_gu = max(D_gu[l, idx32] / max(D_gu[l, idx64], 1e-12), 1.01)
                d_ratio_dn = max(D_dn[l, idx32] / max(D_dn[l, idx64], 1e-12), 1.01)
                d_ratio_comb = w_gu * d_ratio_gu + w_dn * d_ratio_dn
                if k_both32[l] > k_both64[l] * 1.001:
                    raw_beta = math.log(k_both32[l] / k_both64[l]) / max(math.log(d_ratio_comb), 1e-6)
                else:
                    raw_beta = 1.0
                betas[l] = float(np.clip(raw_beta, beta_clip[0], beta_clip[1]))
                for ri in range(len(grid)):
                    rg_norm = max(D_gu[l, ri] / max(D_gu[l, idx64], 1e-12), 1e-9)
                    rd_norm = max(D_dn[l, ri] / max(D_dn[l, idx64], 1e-12), 1e-9)
                    C_gu[l, ri] = k_gu64[l] * (rg_norm ** betas[l])
                    C_dn[l, ri] = k_dn64[l] * (rd_norm ** betas[l])
            eta_per_layer = [round(float(x), 6) for x in etas]
            beta_per_layer = [round(float(x), 6) for x in betas]
            r_gu, obj_gu = _solve_rank_budget_dp(C_gu, grid, target_gu, min_rank_per_layer=min_rank_per_layer)
            r_dn, obj_dn = _solve_rank_budget_dp(C_dn, grid, target_dn, min_rank_per_layer=min_rank_per_layer)
        else:
            raise ValueError(f"Unknown diag_fisher_mode={diag_fisher_mode!r}")

    sched_bytes = sbm1_schedule_payload_bytes(
        hidden, moe_inter, n_experts, r_gu, r_dn, min_rank=min_rank, max_rank=max_rank
    )
    assert sched_bytes["sum_r_gu"] == target_gu, f"sum_r_gu mismatch: {sched_bytes['sum_r_gu']} != {target_gu}"
    assert sched_bytes["sum_r_dn"] == target_dn, f"sum_r_dn mismatch: {sched_bytes['sum_r_dn']} != {target_dn}"
    assert sched_bytes["total_payload_bytes"] == uni_bytes, (
        f"Byte-budget mismatch: {sched_bytes['total_payload_bytes']} != {uni_bytes}"
    )

    is_uniform = (len(set(r_gu)) == 1) and (len(set(r_dn)) == 1)
    return {
        "rank_alloc": rank_alloc,
        "diag_fisher_mode": diag_fisher_mode if rank_alloc == "diag_fisher" else None,
        "recommended_sbm1_version": SBM1_VERSION if is_uniform else SBM1_VERSION_V2,
        "n_layers": n_layers,
        "rank_grid": grid,
        "budget_rank_gu": budget_rank_gu,
        "budget_rank_dn": budget_rank_dn,
        "r_gu": [int(x) for x in r_gu],
        "r_dn": [int(x) for x in r_dn],
        "sum_r_gu": sched_bytes["sum_r_gu"],
        "sum_r_dn": sched_bytes["sum_r_dn"],
        "total_payload_bytes": sched_bytes["total_payload_bytes"],
        "uniform_payload_bytes": uni_bytes,
        "byte_diff_vs_uniform": sched_bytes["total_payload_bytes"] - uni_bytes,
        "all_ranks_mod32_ok": all((x % 32 == 0) for x in r_gu) and all((x % 32 == 0) for x in r_dn),
        "band_summary": summarize_band_ranks(r_gu, r_dn),
        "objective_gu": float(obj_gu),
        "objective_dn": float(obj_dn),
        "min_rank_bands": parsed_min_bands,
        "min_rank_per_layer": min_rank_per_layer,
        "eta_per_layer": eta_per_layer,
        "beta_per_layer": beta_per_layer,
    }


def load_rank_schedule_json(path: Path, key: str = "diag_fisher") -> tuple[list[int], list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "r_gu" in data and "r_dn" in data:
        r_gu, r_dn = [int(x) for x in data["r_gu"]], [int(x) for x in data["r_dn"]]
    elif key in data and "r_gu" in data[key] and "r_dn" in data[key]:
        r_gu, r_dn = [int(x) for x in data[key]["r_gu"]], [int(x) for x in data[key]["r_dn"]]
    else:
        raise ValueError(f"Could not find r_gu/r_dn (or nested {key!r}) in {path}")
    validate_sbm1_ranks(r_gu, r_dn)
    return r_gu, r_dn


# =============================================================================
# Self-Test (Zero External Dependencies Beyond NumPy)
# =============================================================================

def run_self_test() -> dict[str, Any]:
    rng = np.random.default_rng(12345)
    # 1. Planar-P6 and Planar-S8 round-trip accuracy
    W_p6 = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    raw_p6, s2_p6, bo_p6 = quantize_nvfp4_planar_np(W_p6, planar_p6=True)
    dq_p6 = dequantize_nvfp4_planar_np(raw_p6, 128, 256, s2_p6, planar_p6=True, base_off=bo_p6)
    cos_p6 = float(np.sum(W_p6 * dq_p6) / (np.linalg.norm(W_p6) * np.linalg.norm(dq_p6)))
    assert cos_p6 > 0.99, f"Planar-P6 cos too low: {cos_p6}"

    W_s8 = (rng.standard_normal((128, 96)) * 0.05).astype(np.float32)
    raw_s8, s2_s8, _ = quantize_nvfp4_planar_np(W_s8, planar_p6=False)
    dq_s8 = dequantize_nvfp4_planar_np(raw_s8, 128, 96, s2_s8, planar_p6=False)
    cos_s8 = float(np.sum(W_s8 * dq_s8) / (np.linalg.norm(W_s8) * np.linalg.norm(dq_s8)))
    assert cos_s8 > 0.99, f"Planar-S8 cos too low: {cos_s8}"

    # 2. Exact algebraic verification of Down-projection factorization:
    #    sum_e g_e (alpha_e W_base + U_e V_e^T) h_e == W_base (sum_e g_e alpha_e h_e) + sum_e g_e U_e (V_e^T h_e)
    H, I, K, r = 128, 64, 8, 32
    W_base = rng.standard_normal((H, I)).astype(np.float32)
    U = rng.standard_normal((K, H, r)).astype(np.float32)
    V = rng.standard_normal((K, r, I)).astype(np.float32)
    h = rng.standard_normal((K, I)).astype(np.float32)
    g = rng.uniform(0.05, 0.25, size=(K,)).astype(np.float32)
    alpha = rng.uniform(0.5, 1.5, size=(K,)).astype(np.float32)

    y_naive = np.zeros(H, dtype=np.float32)
    for k in range(K):
        W_eff = alpha[k] * W_base + U[k] @ V[k]
        y_naive += g[k] * (W_eff @ h[k])

    h_bar = np.sum((g * alpha)[:, None] * h, axis=0)
    y_factored = W_base @ h_bar
    for k in range(K):
        y_factored += g[k] * (U[k] @ (V[k] @ h[k]))

    alg_err = float(np.max(np.abs(y_naive - y_factored)))
    assert alg_err < 1e-4, f"Down algebraic identity error {alg_err}"

    # 3. Byte math check for Qwen4-35B-A3B 40L footprint & diag_fisher exact payload-byte parity
    fp_96 = sbm1_layer_payload_bytes(2048, 512, 256, 96, 96)["layer_bytes"] * 40
    fp_64 = sbm1_layer_payload_bytes(2048, 512, 256, 64, 64)["layer_bytes"] * 40
    fp_128 = sbm1_layer_payload_bytes(2048, 512, 256, 128, 128)["layer_bytes"] * 40

    df_r_gu = list(DIAG_FISHER_QWEN4_L40_R_GU)
    df_r_dn = list(DIAG_FISHER_QWEN4_L40_R_DN)
    df_sched_q4 = sbm1_schedule_payload_bytes(2048, 512, 256, df_r_gu, df_r_dn)
    assert df_sched_q4["total_payload_bytes"] == fp_64, (
        f"diag_fisher Qwen4 40L payload mismatch: {df_sched_q4['total_payload_bytes']} != {fp_64}"
    )

    # 4. diag_fisher vs uniform rank allocator unit test (uniform vs diag_fisher + L20-27 floor)
    grid = [32, 64, 96, 128, 160, 192, 224, 256]
    L_t = 40
    w_syn = np.array([3.2] * 12 + [2.0] * 8 + [0.45] * 8 + [0.20] * 12, dtype=np.float64)
    D_syn = np.array([[w_syn[l] * ((64.0 / r) ** 0.8) for r in grid] for l in range(L_t)], dtype=np.float64)
    k_b64 = w_syn * 0.01
    k_b32 = k_b64 * (2.0 ** 0.8)
    sch_uni = allocate_sbm1_ranks(rank_alloc="uniform", n_layers=L_t)
    sch_df = allocate_sbm1_ranks(
        rank_alloc="diag_fisher", n_layers=L_t, D_gu_H=D_syn, D_dn_H=D_syn,
        calib_kl={"both_64": k_b64, "both_32": k_b32, "gu_64": 0.5 * k_b64, "dn_64": 0.5 * k_b64},
    )
    assert sch_uni["byte_diff_vs_uniform"] == 0 and sch_df["byte_diff_vs_uniform"] == 0
    assert sch_uni["recommended_sbm1_version"] == SBM1_VERSION
    assert sch_df["recommended_sbm1_version"] == SBM1_VERSION_V2
    assert sch_df["band_summary"]["L0-11"]["combined_total"] > sch_df["band_summary"]["L28-39"]["combined_total"]
    sch_df_p20 = allocate_sbm1_ranks(
        rank_alloc="diag_fisher", n_layers=L_t, D_gu_H=D_syn, D_dn_H=D_syn,
        calib_kl={"both_64": k_b64, "both_32": k_b32, "gu_64": 0.5 * k_b64, "dn_64": 0.5 * k_b64},
        min_rank_bands=["L20-27:64"],
    )
    assert sch_df_p20["byte_diff_vs_uniform"] == 0
    assert all(sch_df_p20["r_gu"][l] >= 64 and sch_df_p20["r_dn"][l] >= 64 for l in range(20, 28))
    assert sch_df["band_summary"]["L20-27"]["combined_total"] < 1024
    assert sch_df_p20["band_summary"]["L20-27"]["combined_total"] >= 1024
    assert sch_df_p20["band_summary"]["L20-27"]["combined_total"] > sch_df["band_summary"]["L20-27"]["combined_total"]

    # 5. Real SBM1 v1 (uniform r=64) & v2 (40-layer diag_fisher schedule) binary round-trip + fail-closed checks
    Hs, Is, Es = 128, 128, 2
    def _make_synth_layers(r_gu_l: list[int], r_dn_l: list[int]) -> list[dict[str, np.ndarray]]:
        out_l = []
        for il, (rg, rd) in enumerate(zip(r_gu_l, r_dn_l)):
            lrng = np.random.default_rng(7000 + il)
            out_l.append({
                "W_gu_base": lrng.standard_normal((2 * Is, Hs), dtype=np.float32) * 0.05,
                "W_dn_base": lrng.standard_normal((Hs, Is), dtype=np.float32) * 0.05,
                "V_gu": lrng.standard_normal((Es, rg, Hs), dtype=np.float32) * 0.03,
                "U_gu": lrng.standard_normal((Es, 2 * Is, rg), dtype=np.float32) * 0.03,
                "V_dn": lrng.standard_normal((Es, rd, Is), dtype=np.float32) * 0.03,
                "U_dn": lrng.standard_normal((Es, Hs, rd), dtype=np.float32) * 0.03,
                "alpha_gu": np.ones((Es,), dtype=np.float32),
                "alpha_dn": np.ones((Es,), dtype=np.float32),
            })
        return out_l

    with tempfile.TemporaryDirectory(prefix="sbm1_v2_selftest_") as td:
        td_p = Path(td)
        # 5A. v1 uniform (auto-resolved to v1)
        p_v1 = td_p / "uniform_v1.sbm1"
        uni_40 = [64] * 40
        w_v1 = write_sbm1_from_layer_arrays(
            _make_synth_layers(uni_40, uni_40), p_v1,
            hidden=Hs, moe_inter=Is, n_experts=Es, r_gu_list=uni_40, r_dn_list=uni_40, sbm1_version=None,
        )
        v_v1 = verify_sbm1(p_v1)
        assert w_v1["version"] == 1 and v_v1["version"] == 1 and v_v1["header_bytes"] == 64
        assert v_v1["is_uniform_ranks"] is True and v_v1["rank_gu_per_layer"] == uni_40

        # 5B. v2 variable-rank diag_fisher 40L (auto-resolved to v2)
        p_v2 = td_p / "diag_fisher_v2.sbm1"
        w_v2 = write_sbm1_from_layer_arrays(
            _make_synth_layers(df_r_gu, df_r_dn), p_v2,
            hidden=Hs, moe_inter=Is, n_experts=Es, r_gu_list=df_r_gu, r_dn_list=df_r_dn, sbm1_version=None,
        )
        v_v2 = verify_sbm1(p_v2)
        assert w_v2["version"] == 2 and v_v2["version"] == 2 and v_v2["header_bytes"] == 576
        assert v_v2["is_uniform_ranks"] is False
        assert v_v2["rank_gu_per_layer"] == df_r_gu and v_v2["rank_dn_per_layer"] == df_r_dn
        assert v_v2["total_payload_bytes"] == v_v1["total_payload_bytes"], (
            f"v2 payload bytes {v_v2['total_payload_bytes']} != v1 {v_v1['total_payload_bytes']}"
        )

        # 5C. Fail-closed checks: v1 rejects variable ranks; verify_sbm1 rejects non-mod-32 rank in v2 header
        v1_var_rejected = False
        try:
            resolve_sbm1_version(df_r_gu, df_r_dn, requested_version=1)
        except ValueError:
            v1_var_rejected = True
        assert v1_var_rejected, "v1 must reject variable ranks"

        p_bad = td_p / "bad_mod32_v2.sbm1"
        raw_bad = bytearray(p_v2.read_bytes())
        # Corrupt layer 5 rank_gu_per_layer[5] (offset 64 + 5*2 = 74) from 32 -> 48 (not % 32 == 0)
        struct.pack_into("<H", raw_bad, 64 + 5 * 2, 48)
        p_bad.write_bytes(bytes(raw_bad))
        bad_rank_rejected = False
        try:
            verify_sbm1(p_bad)
        except ValueError:
            bad_rank_rejected = True
        assert bad_rank_rejected, "verify_sbm1 must reject non-multiple-of-32 rank"

    return {
        "self_test_passed": True,
        "planar_p6_cos": round(cos_p6, 5),
        "planar_s8_cos": round(cos_s8, 5),
        "down_algebraic_max_err": alg_err,
        "qwen4_40L_sbm1_gib": {
            "r64": round(fp_64 / (1024 ** 3), 4),
            "r96": round(fp_96 / (1024 ** 3), 4),
            "r128": round(fp_128 / (1024 ** 3), 4),
        },
        "sbm1_v1_v2_roundtrip": {
            "v1_version": v_v1["version"],
            "v1_header_bytes": v_v1["header_bytes"],
            "v2_version": v_v2["version"],
            "v2_header_bytes": v_v2["header_bytes"],
            "v1_v2_payload_bytes_identical": v_v2["total_payload_bytes"] == v_v1["total_payload_bytes"],
            "qwen4_40L_diag_fisher_payload_bytes": df_sched_q4["total_payload_bytes"],
            "qwen4_40L_byte_diff_vs_uniform_r64": df_sched_q4["total_payload_bytes"] - fp_64,
            "v1_var_rank_rejected": v1_var_rejected,
            "bad_mod32_rank_rejected": bad_rank_rejected,
        },
        "diag_fisher_alloc_unit_test": {
            "byte_exact": True,
            "L0_11_combined_total": sch_df["band_summary"]["L0-11"]["combined_total"],
            "L20_27_unconstrained_combined": sch_df["band_summary"]["L20-27"]["combined_total"],
            "L20_27_protected_combined": sch_df_p20["band_summary"]["L20-27"]["combined_total"],
            "L28_39_combined_total": sch_df["band_summary"]["L28-39"]["combined_total"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Shared-Basis + Low-Rank Residual MoE Analyzer & SBM1 Packer")
    ap.add_argument("--cache-dir", type=Path, help="Path to model or .neutr_nvfp4_cache directory")
    ap.add_argument("--analyze", action="store_true", help="Run spectral analysis on real MoE experts")
    ap.add_argument("--pack", type=Path, help="Output .sbm1 file path")
    ap.add_argument("--verify", type=Path, help="Verify an existing .sbm1 file")
    ap.add_argument("--distill-recover", action="store_true", help="Print blueprint and run self-distillation smoke test")
    ap.add_argument("--self-test", action="store_true", help="Run fast self-contained unit tests")
    ap.add_argument("--layers", default="0,10,20,30,39", help="Comma-separated layer indices (or 'all' for --pack)")
    ap.add_argument("--ranks", default="64,96,128,160,192", help="Comma-separated ranks for --analyze")
    ap.add_argument("--rank-gu", type=int, default=96, help="Gate+Up residual rank for --pack (multiple of 32)")
    ap.add_argument("--rank-dn", type=int, default=96, help="Down residual rank for --pack (multiple of 32)")
    ap.add_argument("--base-mode", choices=("mean", "pc1", "zero"), default="mean")
    ap.add_argument("--svd-mode", choices=("frob", "fisher"), default="fisher")
    ap.add_argument(
        "--rank-alloc",
        choices=("uniform", "diag_fisher"),
        default="uniform",
        help="Per-layer rank allocator (uniform default for v1 legacy parity; diag_fisher for -22.06%% KL(T=3) v2 pack)",
    )
    ap.add_argument(
        "--sbm1-version",
        type=int,
        choices=(1, 2),
        default=None,
        help="SBM1 binary header version (1 or 2; auto: v1 when uniform, v2 when variable per-layer ranks)",
    )
    ap.add_argument(
        "--diag-fisher-mode",
        choices=("kl_single", "hessian"),
        default="kl_single",
        help="Diagonal Fisher objective when --rank-alloc diag_fisher (kl_single default or local hessian)",
    )
    ap.add_argument("--hessian-npz", type=Path, default=None, help="Path to moe_hessians_L40.npz calibration Hessians")
    ap.add_argument("--spectra-npz", type=Path, default=None, help="Optional precomputed svd_spectra_L40.npz distortion curves")
    ap.add_argument("--calib-kl-json", type=Path, default=None, help="Calibrated per-layer KL(T=3) JSON (calib_32 ONLY)")
    ap.add_argument("--rank-schedule-json", type=Path, default=None, help="Precomputed rank schedule JSON (r_gu/r_dn) for --pack")
    ap.add_argument("--min-rank", type=int, default=32, help="Minimum per-layer rank (multiple of 32)")
    ap.add_argument("--max-rank", type=int, default=256, help="Maximum per-layer rank (multiple of 32)")
    ap.add_argument(
        "--min-rank-band",
        action="append",
        default=None,
        help="Optional per-band minimum rank floor, repeatable (e.g. --min-rank-band L20-27:64)",
    )
    ap.add_argument("--allocate-only", action="store_true", help="Compute and output per-layer rank schedule JSON without writing .sbm1")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    def _compute_schedule() -> dict[str, Any]:
        grid = list(range(args.min_rank, args.max_rank + 1, 32))
        D_gu_H = D_dn_H = None
        if args.rank_alloc == "diag_fisher":
            curves = compute_hessian_distortion_curves(
                spectra_npz=args.spectra_npz,
                cache_dir=args.cache_dir,
                hessian_npz=args.hessian_npz,
                rank_grid=grid,
            )
            D_gu_H = curves["D_gu_H"]
            D_dn_H = curves["D_dn_H"]
        calib_kl = json.loads(args.calib_kl_json.read_text(encoding="utf-8")) if args.calib_kl_json is not None else None
        return allocate_sbm1_ranks(
            rank_alloc=args.rank_alloc,
            budget_rank_gu=args.rank_gu,
            budget_rank_dn=args.rank_dn,
            min_rank=args.min_rank,
            max_rank=args.max_rank,
            rank_grid=grid,
            D_gu_H=D_gu_H,
            D_dn_H=D_dn_H,
            calib_kl=calib_kl,
            diag_fisher_mode=args.diag_fisher_mode,
            min_rank_bands=args.min_rank_band,
        )

    if args.allocate_only:
        sched = _compute_schedule()
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(sched, indent=2))
        return 0

    if args.verify is not None:
        print(json.dumps(verify_sbm1(args.verify), indent=2))
        return 0

    if args.distill_recover:
        print(DISTILL_RECOVER_BLUEPRINT)
        res = run_distill_recover_smoke(rank=args.rank_gu)
        print(json.dumps(res, indent=2))
        return 0

    if args.analyze:
        if args.cache_dir is None:
            ap.error("--analyze requires --cache-dir")
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        ranks = [int(x) for x in args.ranks.split(",") if x.strip()]
        rep = run_spectral_analysis(args.cache_dir, layers, ranks, out_json=args.out_json)
        print(json.dumps(rep, indent=2))
        return 0

    if args.pack is not None:
        if args.cache_dir is None:
            ap.error("--pack requires --cache-dir")
        layers = None if args.layers.strip().lower() == "all" else [int(x) for x in args.layers.split(",") if x.strip()]
        r_gu_per_layer: list[int] | None = None
        r_dn_per_layer: list[int] | None = None
        if args.rank_schedule_json is not None:
            r_gu_per_layer, r_dn_per_layer = load_rank_schedule_json(args.rank_schedule_json, key=args.rank_alloc)
        elif args.rank_alloc == "diag_fisher":
            sched = _compute_schedule()
            r_gu_per_layer = sched["r_gu"]
            r_dn_per_layer = sched["r_dn"]
        res = pack_sbm1(
            args.cache_dir,
            args.pack,
            rank_gu=args.rank_gu,
            rank_dn=args.rank_dn,
            rank_gu_per_layer=r_gu_per_layer,
            rank_dn_per_layer=r_dn_per_layer,
            sbm1_version=args.sbm1_version,
            base_mode=args.base_mode,
            svd_mode=args.svd_mode,
            layers=layers,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
