#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Synthetic round-trip unit test for tools/pack_qwen38_nvfp4.py."""
from __future__ import annotations

import io
from contextlib import redirect_stderr
import json
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pack_qwen38_nvfp4 as P  # noqa: E402


REQUIRED_ROOT_KEYS = (
    "schema_version",
    "n_layers",
    "n_linear",
    "n_full",
    "hidden",
    "vocab",
    "hc_count",
    "hc_lowrank",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "rotary_dim",
    "rope_theta",
    "rms_eps",
    "gdn_key_heads",
    "gdn_value_heads",
    "gdn_key_dim",
    "gdn_value_dim",
    "gdn_conv_kernel",
    "n_experts",
    "n_experts_used",
    "moe_inter",
    "shexp_inter",
    "ple_layer_id",
    "ple_ngram_size",
    "ple_heads_per_ngram",
    "ple_head_dim",
    "ple_conv_kernel",
    "ple_eos_token_id",
    "ple_meta",
    "ple_table",
    "globals",
    "layers",
    "mtp",
)
TENSOR_KEYS = ("shard_idx", "qtype", "rows", "cols", "n_experts", "row_bytes", "file_offset", "nbytes")


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    off = 0
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _write_gguf(path: Path, kvs: dict[str, object], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    def p_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def p_val(v: object) -> bytes:
        if isinstance(v, str):
            return struct.pack("<I", 8) + p_str(v)
        if isinstance(v, float):
            return struct.pack("<If", 6, v)
        if isinstance(v, int):
            return struct.pack("<Ii", 5, v)
        if isinstance(v, list):
            if v and isinstance(v[0], int):
                return struct.pack("<IIQ", 9, 10, len(v)) + struct.pack(f"<{len(v)}Q", *[x & 0xFFFFFFFFFFFFFFFF for x in v])
            raise TypeError(f"Unsupported list type: {v}")
        raise TypeError(f"Unsupported value type: {type(v)}")

    meta = bytearray()
    meta += b"GGUF"
    meta += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, v in kvs.items():
        meta += p_str(k) + p_val(v)

    rel = 0
    blobs: list[bytes] = []
    for name, dims, qt, raw in tensors:
        meta += p_str(name)
        meta += struct.pack("<I", len(dims))
        meta += struct.pack(f"<{len(dims)}Q", *dims)
        meta += struct.pack("<IQ", qt, rel)
        pad = (-len(raw)) & 31
        blobs.append(raw + (b"\x00" * pad))
        rel += len(raw) + pad

    pad_hdr = (-len(meta)) & 31
    meta += b"\x00" * pad_hdr
    with open(path, "wb") as f:
        f.write(meta)
        for b in blobs:
            f.write(b)


def _dequant_neutr_nvfp4(packed: np.ndarray, cols: int) -> np.ndarray:
    sc_off, s2_off, _ = P.nvfp4_row_layout(cols)
    rows = packed.shape[0]
    qs = packed[:, :sc_off]
    sc = packed[:, sc_off : sc_off + (cols >> 4)]
    s2 = np.ascontiguousarray(packed[:, s2_off : s2_off + 4]).view(np.float32).reshape(rows, 1)
    out = np.empty((rows, cols), dtype=np.float32)
    out[:, 0::2] = P._E2M1_VALS[qs & 0x07] * np.where((qs & 0x08) != 0, -1.0, 1.0)
    out[:, 1::2] = P._E2M1_VALS[(qs >> 4) & 0x07] * np.where((qs & 0x80) != 0, -1.0, 1.0)
    d = P._FP8_E4M3_LUT[sc] * s2
    return (out.reshape(rows, cols >> 4, 16) * d[:, :, None]).reshape(rows, cols)


def _modelopt_to_ggml_block(q_u8: np.ndarray, sc_u8: np.ndarray) -> np.ndarray:
    """Inverse reference helper: ModelOpt (row-major 2j, 2j+1) -> ggml block_nvfp4 (64 elems = 36 B)."""
    rows, half_cols = q_u8.shape
    cols = half_cols * 2
    nb = cols // 64
    lo = q_u8 & 0x0F
    hi = q_u8 >> 4
    codes = np.empty((rows, cols), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    c = codes.reshape(rows, nb, 4, 16)
    qs = c[:, :, :, :8] | (c[:, :, :, 8:] << 4)
    d = sc_u8.reshape(rows, nb, 4)
    return np.concatenate([d, qs.reshape(rows, nb, 32)], axis=-1).reshape(rows, nb * 36)


def _validate_manifest(cache_dir: Path, expect_ple_rb: int = 96) -> dict[str, object]:
    man = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == "neutr_nvfp4_cache_v1"
    for k in REQUIRED_ROOT_KEYS:
        assert k in man, f"Missing root key {k}"
    shards = man["shards"]
    shard_sizes = [(cache_dir / s).stat().st_size for s in shards]

    def chk_spec(spec: dict[str, object] | None, label: str) -> None:
        assert isinstance(spec, dict), f"Missing TensorSpec {label}"
        for tk in TENSOR_KEYS:
            assert tk in spec, f"Missing {tk} in {label}"
        si = int(spec["shard_idx"])
        off = int(spec["file_offset"])
        nb = int(spec["nbytes"])
        assert 0 <= si < len(shard_sizes), f"Bad shard_idx {si} in {label}"
        assert (off & 255) == 0, f"Unaligned offset {off} in {label}"
        assert off + nb <= shard_sizes[si], f"OOB in {label}: {off}+{nb} > {shard_sizes[si]}"

    for gk in ("tok_embd", "lm_head", "hc_head_norm", "hc_head_down", "hc_head_up"):
        chk_spec(man["globals"][gk], f"globals.{gk}")
    chk_spec(man["ple_table"], "ple_table")
    assert man["ple_table"]["qtype"] == 40
    assert man["ple_table"]["row_bytes"] == expect_ple_rb
    assert man["ple_table"]["shard_idx"] == 1

    assert len(man["layers"]) == man["n_layers"]
    for il, lm in enumerate(man["layers"]):
        for k in (
            "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
            "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
            "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
            "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
        ):
            chk_spec(lm[k], f"layers[{il}].{k}")
        if lm["is_ple"]:
            for k in ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"):
                chk_spec(lm[k], f"layers[{il}].{k}")
        if lm["is_full"]:
            for k in ("attn_q", "attn_k", "attn_v", "attn_o", "attn_q_norm", "attn_k_norm"):
                chk_spec(lm[k], f"layers[{il}].{k}")
        else:
            for k in ("ssm_qkv", "ssm_gate", "ssm_beta", "ssm_alpha", "ssm_conv1d", "ssm_dt", "ssm_a", "ssm_norm", "ssm_out"):
                chk_spec(lm[k], f"layers[{il}].{k}")

    mo = man["mtp"]
    assert isinstance(mo, dict)
    for k in ("mtp_enorm", "mtp_hnorm", "mtp_eh_proj", "mtp_hc_head_norm", "mtp_hc_head_down", "mtp_hc_head_up"):
        chk_spec(mo[k], f"mtp.{k}")
    ml = mo["mtp_layer"]
    for k in (
        "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
        "attn_q", "attn_k", "attn_v", "attn_o", "attn_q_norm", "attn_k_norm",
        "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
        "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    ):
        chk_spec(ml[k], f"mtp.mtp_layer.{k}")
    return man


def test_layouts_and_bit_exact_repack() -> None:
    assert P.nvfp4_row_layout(2560) == (1280, 1440, 1456)
    assert P.nvfp4_row_layout(640) == (320, 360, 368)
    assert P.nvfp4_row_layout(160) == (80, 92, 96)

    rng = np.random.default_rng(42)
    q_u8 = rng.integers(0, 256, size=(16, 128), dtype=np.uint8)
    sc_u8 = rng.integers(0, 120, size=(16, 16), dtype=np.uint8)
    s2 = 0.0025
    packed_mo, rb_mo = P._pack_modelopt_nvfp4_rows(q_u8, sc_u8, s2)
    blk = _modelopt_to_ggml_block(q_u8, sc_u8)
    packed_gg, rb_gg = P._repack_ggml_block_nvfp4_rows(blk, 256, s2)
    assert rb_mo == rb_gg
    assert np.array_equal(packed_mo, packed_gg), "block_nvfp4 repack must be bit-exact"

    # FP8 E4M3 -> NVFP4 round-trip finite check
    fp8 = rng.integers(0, 120, size=(32, 160), dtype=np.uint8)
    p_ple, rb_ple = P._quantize_fp8_e4m3_rows_to_nvfp4(fp8, 0.00019931793212890625)
    assert rb_ple == 96
    dq = _dequant_neutr_nvfp4(p_ple, 160)
    assert np.all(np.isfinite(dq))


def test_synthetic_strata_pack_roundtrip() -> None:
    H, moe_inter, vocab, n_layers, n_exp = 256, 128, 32, 4, 2
    hc, hc_lr = 4, 32
    Hk, Hv, dk, dv = 2, 4, 32, 32
    Hq, Hkv, hd = 4, 2, 64
    ple_dim, ple_rows = 160, 16
    rng = np.random.default_rng(7)

    def f32_b(shape: tuple[int, ...], val: float = 0.5) -> bytes:
        return np.full(shape, val, dtype=np.float32).tobytes()

    def bf16_from_u16(arr: np.ndarray) -> np.ndarray:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)

    def bf16_b(shape: tuple[int, ...]) -> bytes:
        return rng.integers(0, 65536, size=shape, dtype=np.uint16).tobytes()

    ref_shexp_gate: list[np.ndarray] = []
    ref_ple_conv_f16 = np.linspace(-2.0, 2.0, hc * H * 4, dtype=np.float16)
    ref_mtp_shexp_gate_u16 = (
        np.linspace(-1.0, 1.0, H, dtype=np.float32).view(np.uint32) >> np.uint32(16)
    ).astype(np.uint16)

    def q8_b(rows: int, cols: int) -> bytes:
        return bytes((rows * (cols // 32) * 34))

    def q2_b(rows: int, cols: int) -> bytes:
        return bytes((rows * (cols // 64) * 18))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "pack").mkdir()
        (root / "mtp").mkdir()

        kvs: dict[str, object] = {
            "general.architecture": "qwen4exp",
            "general.alignment": 32,
            "qwen4exp.block_count": n_layers,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.embedding_length": H,
            "qwen4exp.hyper_connection.count": hc,
            "qwen4exp.hyper_connection.low_rank": hc_lr,
            "qwen4exp.attention.head_count": Hq,
            "qwen4exp.attention.head_count_kv": Hkv,
            "qwen4exp.attention.key_length": hd,
            "qwen4exp.rope.dimension_count": 16,
            "qwen4exp.rope.freq_base": 10000000.0,
            "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen4exp.ssm.group_count": Hk,
            "qwen4exp.ssm.time_step_rank": Hv,
            "qwen4exp.ssm.state_size": dk,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.expert_count": n_exp,
            "qwen4exp.expert_used_count": 1,
            "qwen4exp.expert_feed_forward_length": moe_inter,
            "qwen4exp.expert_shared_feed_forward_length": moe_inter,
            "qwen4exp.embedding_length_per_layer_input": ple_dim,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.ple.conv_kernel": 4,
            "qwen4exp.ple.eos_token_id": 31,
            "qwen4exp.ple.layer_multipliers": [1, 3, 5],
            "qwen4exp.ple.head_offsets": [0] * 16,
            "qwen4exp.ple.head_vocab_sizes": [1] * 16,
        }
        tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
            ("output.weight", (H, vocab), 8, q8_b(vocab, H)),
            ("output_hc_norm.weight", (hc * H,), 0, f32_b((hc * H,), 1.0)),
            ("output_hc_down.weight", (hc * H, hc_lr), 30, bf16_b((hc_lr, hc * H))),
            ("output_hc_up.weight", (hc_lr, hc * H), 30, bf16_b((hc * H, hc_lr))),
        ]
        for il in range(n_layers):
            p = f"blk.{il}."
            sg_u16 = (
                np.linspace(-0.5 * (il + 1), 0.5 * (il + 1), H, dtype=np.float32).view(np.uint32) >> np.uint32(16)
            ).astype(np.uint16).reshape(1, H)
            ref_shexp_gate.append(bf16_from_u16(sg_u16))
            tensors += [
                (p + "hc_attn_norm.weight", (hc * H,), 0, f32_b((hc * H,), 1.0)),
                (p + "hc_attn_down.weight", (hc * H, hc_lr), 30, bf16_b((hc_lr, hc * H))),
                (p + "hc_attn_up.weight", (hc_lr, hc * H), 30, bf16_b((hc * H, hc_lr))),
                (p + "hc_attn_inject.weight", (hc * H, hc), 30, bf16_b((hc, hc * H))),
                (p + "hc_ffn_norm.weight", (hc * H,), 0, f32_b((hc * H,), 1.0)),
                (p + "hc_ffn_down.weight", (hc * H, hc_lr), 30, bf16_b((hc_lr, hc * H))),
                (p + "hc_ffn_up.weight", (hc_lr, hc * H), 30, bf16_b((hc * H, hc_lr))),
                (p + "hc_ffn_inject.weight", (hc * H, hc), 30, bf16_b((hc, hc * H))),
                (p + "ffn_gate_inp.weight", (H, n_exp), 30, bf16_b((n_exp, H))),
                (p + "ffn_gate_inp_shexp.weight", (H, 1), 30, sg_u16.tobytes()),
                (p + "ffn_gate_shexp.weight", (H, moe_inter), 8, q8_b(moe_inter, H)),
                (p + "ffn_up_shexp.weight", (H, moe_inter), 8, q8_b(moe_inter, H)),
                (p + "ffn_down_shexp.weight", (moe_inter, H), 8, q8_b(H, moe_inter)),
            ]
            if il == 1:
                tensors += [
                    (p + "ple_key.weight", (H, hc * H), 30, bf16_b((hc * H, H))),
                    (p + "ple_value.weight", (H, H), 30, bf16_b((H, H))),
                    (p + "ple_norm_key.weight", (hc * H,), 0, f32_b((hc * H,), 1.0)),
                    (p + "ple_norm_query.weight", (hc * H,), 0, f32_b((hc * H,), 1.0)),
                    (p + "ple_norm_conv.weight", (hc * H,), 0, f32_b((hc * H,), 1.0)),
                    (p + "ple_conv1d.weight", (4, hc * H), 1, ref_ple_conv_f16.tobytes()),
                ]
            if (il + 1) % 4 == 0:
                tensors += [
                    (p + "attn_q.weight", (H, Hq * hd), 8, q8_b(Hq * hd, H)),
                    (p + "attn_k.weight", (H, Hkv * hd), 8, q8_b(Hkv * hd, H)),
                    (p + "attn_v.weight", (H, Hkv * hd), 8, q8_b(Hkv * hd, H)),
                    (p + "attn_output.weight", (Hq * hd, H), 8, q8_b(H, Hq * hd)),
                    (p + "attn_q_norm.weight", (hd,), 0, f32_b((hd,), 1.0)),
                    (p + "attn_k_norm.weight", (hd,), 0, f32_b((hd,), 1.0)),
                ]
            else:
                qkv_r = 2 * Hk * dk + Hv * dv
                tensors += [
                    (p + "attn_qkv.weight", (H, qkv_r), 8, q8_b(qkv_r, H)),
                    (p + "attn_gate.weight", (H, Hv * dv), 8, q8_b(Hv * dv, H)),
                    (p + "ssm_beta.weight", (H, Hv), 30, bf16_b((Hv, H))),
                    (p + "ssm_alpha.weight", (H, Hv), 30, bf16_b((Hv, H))),
                    (p + "ssm_conv1d.weight", (4, qkv_r), 0, f32_b((qkv_r, 4), 0.1)),
                    (p + "ssm_dt.bias", (Hv,), 0, f32_b((Hv,), 0.1)),
                    (p + "ssm_a", (Hv,), 0, f32_b((Hv,), -0.1)),
                    (p + "ssm_norm.weight", (dv,), 0, f32_b((dv,), 0.5)),
                    (p + "ssm_out.weight", (Hv * dv, H), 8, q8_b(H, Hv * dv)),
                ]
        _write_gguf(root / "qwen-test-dense.gguf", kvs, tensors)
        _write_gguf(root / "token-embd-bf16.gguf", {"general.alignment": 32}, [("token_embd.weight", (H, vocab), 30, bf16_b((vocab, H)))])
        _write_gguf(
            root / "ple-fp8.gguf",
            {"general.alignment": 32, "strata.ple.scale": 0.0002},
            [("per_layer_token_embd.weight", (ple_dim, ple_rows), 24, rng.integers(0, 120, size=(ple_rows, ple_dim), dtype=np.uint8).tobytes())],
        )

        # pack/experts.bin + native_experts.txt
        gu_in = moe_inter * (H // 64) * 36
        dn_in = H * (moe_inter // 64) * 36
        blob = gu_in * 2 + dn_in + 16
        exp_lines = ["# strata native experts v3"]
        ref_gate_l0_e0 = None
        with open(root / "pack" / "experts.bin", "wb") as fe:
            off = 0
            for il in range(n_layers):
                exp_lines.append(f"{il} 40 40 {off} {blob}")
                for e in range(n_exp):
                    gq = rng.integers(0, 256, size=(moe_inter, H // 2), dtype=np.uint8)
                    gs = rng.integers(0, 120, size=(moe_inter, H // 16), dtype=np.uint8)
                    gblk = _modelopt_to_ggml_block(gq, gs)
                    if il == 0 and e == 0:
                        ref_gate_l0_e0, _ = P._pack_modelopt_nvfp4_rows(gq, gs, 0.001)
                    fe.write(gblk.tobytes())
                    fe.write(gblk.tobytes())
                    dq = rng.integers(0, 256, size=(H, moe_inter // 2), dtype=np.uint8)
                    ds = rng.integers(0, 120, size=(H, moe_inter // 16), dtype=np.uint8)
                    fe.write(_modelopt_to_ggml_block(dq, ds).tobytes())
                    fe.write(struct.pack("<ffff", 0.001, 0.001, 0.002, 0.0))
                    off += blob
        (root / "pack" / "native_experts.txt").write_text("\n".join(exp_lines) + "\n", encoding="utf-8")

        # mtp/dense.bin + dense.txt + experts.bin
        mtp_specs = [
            ("fc_embedding.weight", "q8_0", H, H, q8_b(H, H)),
            ("fc_hidden.weight", "q8_0", H, H, q8_b(H, H)),
            ("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc * H, f32_b((hc * H,), 1.0)),
            ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hc_lr, hc * H, bf16_b((hc_lr, hc * H))),
            ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hc * H, hc_lr, bf16_b((hc * H, hc_lr))),
            ("attn_hyper_connection.block_inject_weight.weight", "bf16", hc, hc * H, bf16_b((hc, hc * H))),
            ("attn_hyper_connection.hc_norm.weight", "f32", 1, hc * H, f32_b((hc * H,), 1.0)),
            ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", hc_lr, hc * H, bf16_b((hc_lr, hc * H))),
            ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", hc * H, hc_lr, bf16_b((hc * H, hc_lr))),
            ("mlp.gate.weight", "bf16", n_exp, H, bf16_b((n_exp, H))),
            ("mlp.shared_expert.down_proj.weight", "q8_0", H, moe_inter, q8_b(H, moe_inter)),
            ("mlp.shared_expert.gate_proj.weight", "q8_0", moe_inter, H, q8_b(moe_inter, H)),
            ("mlp.shared_expert.up_proj.weight", "q8_0", moe_inter, H, q8_b(moe_inter, H)),
            ("mlp.shared_expert_gate.weight", "bf16", 1, H, ref_mtp_shexp_gate_u16.tobytes()),
            ("mlp_hyper_connection.block_inject_weight.weight", "bf16", hc, hc * H, bf16_b((hc, hc * H))),
            ("mlp_hyper_connection.hc_norm.weight", "f32", 1, hc * H, f32_b((hc * H,), 1.0)),
            ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", hc_lr, hc * H, bf16_b((hc_lr, hc * H))),
            ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", hc * H, hc_lr, bf16_b((hc * H, hc_lr))),
            ("self_attn.k_norm.weight", "f32", 1, hd, f32_b((hd,), 1.0)),
            ("self_attn.k_proj.weight", "q8_0", Hkv * hd, H, q8_b(Hkv * hd, H)),
            ("self_attn.o_proj.weight", "q8_0", H, Hq * hd, q8_b(H, Hq * hd)),
            ("self_attn.q_norm.weight", "f32", 1, hd, f32_b((hd,), 1.0)),
            ("self_attn.q_proj.weight", "q8_0", Hq * hd, H, q8_b(Hq * hd, H)),
            ("self_attn.v_proj.weight", "q8_0", Hkv * hd, H, q8_b(Hkv * hd, H)),
            ("pre_fc_norm_embedding.weight", "f32", 1, H, f32_b((H,), 1.0)),
            ("pre_fc_norm_hidden.weight", "f32", 1, hc * H, f32_b((hc * H,), 1.0)),
        ]
        m_lines = []
        moff = 0
        with open(root / "mtp" / "dense.bin", "wb") as fm:
            for name, dt, r, c, raw in mtp_specs:
                fm.write(raw)
                m_lines.append(f"{name} {dt} {r} {c} {moff} {len(raw)}")
                moff += len(raw)
        (root / "mtp" / "dense.txt").write_text("\n".join(m_lines) + "\n", encoding="utf-8")
        with open(root / "mtp" / "experts.bin", "wb") as fme:
            for _ in range(n_exp):
                fme.write(q2_b(moe_inter, H))
                fme.write(q2_b(moe_inter, H))
                fme.write(q2_b(H, moe_inter))

        cdir = P.pack_from_strata_pack(root, workers=2, ple_workers=2, ple_chunk_rows=4, force=True)
        man = _validate_manifest(cdir)
        assert man["source_format"] == "strata_pack"
        assert man["mtp"]["mtp_eh_proj"]["cols"] == 2 * H
        assert man["mtp"]["mtp_layer"]["ffn_gate_exps"]["qtype"] == 42

        # Verify bit-exact layer 0 expert 0 gate repack in body.bin, plus F16->F32 ple_conv1d
        # and BF16->F32 ffn_gate_inp_shexp across all layers + mtp_layer.
        ge = man["layers"][0]["ffn_gate_exps"]
        with open(cdir / "body.bin", "rb") as fb:
            fb.seek(ge["file_offset"])
            got = np.frombuffer(fb.read(moe_inter * ge["row_bytes"]), dtype=np.uint8).reshape(moe_inter, ge["row_bytes"])
            assert np.array_equal(got, ref_gate_l0_e0)

            pc = man["layers"][1]["ple_conv1d"]
            assert pc["qtype"] == 0, f"Expected F32 (0) ple_conv1d, got {pc['qtype']}"
            assert pc["row_bytes"] == pc["cols"] * 4
            fb.seek(pc["file_offset"])
            got_pc = np.frombuffer(fb.read(pc["nbytes"]), dtype=np.float32)
            assert np.array_equal(got_pc, ref_ple_conv_f16.astype(np.float32))

            for il in range(n_layers):
                sg = man["layers"][il]["ffn_gate_inp_shexp"]
                assert sg["qtype"] == 0, f"Expected F32 (0) layers[{il}].ffn_gate_inp_shexp, got {sg['qtype']}"
                assert sg["row_bytes"] == sg["cols"] * 4
                fb.seek(sg["file_offset"])
                got_sg = np.frombuffer(fb.read(sg["nbytes"]), dtype=np.float32).reshape(1, H)
                assert np.array_equal(got_sg, ref_shexp_gate[il])

            msg = man["mtp"]["mtp_layer"]["ffn_gate_inp_shexp"]
            assert msg["qtype"] == 0, f"Expected F32 (0) mtp.mtp_layer.ffn_gate_inp_shexp, got {msg['qtype']}"
            assert msg["row_bytes"] == msg["cols"] * 4
            fb.seek(msg["file_offset"])
            got_msg = np.frombuffer(fb.read(msg["nbytes"]), dtype=np.float32)
            assert np.array_equal(got_msg, bf16_from_u16(ref_mtp_shexp_gate_u16))


def test_synthetic_hf_safetensors_roundtrip() -> None:
    H, moe_inter, vocab, n_layers, n_exp = 256, 128, 32, 4, 2
    hc, hc_lr = 4, 32
    Hk, Hv, dk, dv = 2, 4, 32, 32
    Hq, Hkv, hd = 4, 2, 64
    ple_dim, ple_rows_per_shard = 160, 8
    rng = np.random.default_rng(11)

    def bf16_t(shape: tuple[int, ...], val: float | None = None) -> tuple[str, tuple[int, ...], bytes]:
        if val is None:
            raw = rng.integers(0, 65536, size=shape, dtype=np.uint16).tobytes()
        else:
            u32 = np.full(shape, val, dtype=np.float32).view(np.uint32)
            raw = (u32 >> np.uint32(16)).astype(np.uint16).tobytes()
        return ("BF16", shape, raw)

    def f32_t(shape: tuple[int, ...], val: float = 0.0) -> tuple[str, tuple[int, ...], bytes]:
        return ("F32", shape, np.full(shape, val, dtype=np.float32).tobytes())

    def i64_t(vals: list[int]) -> tuple[str, tuple[int, ...], bytes]:
        return ("I64", (len(vals),), np.array(vals, dtype=np.int64).tobytes())

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cfg = {
            "text_config": {
                "num_hidden_layers": n_layers,
                "full_attention_interval": 4,
                "hidden_size": H,
                "vocab_size": vocab,
                "hc_count": hc,
                "hc_lowrank": hc_lr,
                "num_attention_heads": Hq,
                "num_key_value_heads": Hkv,
                "head_dim": hd,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
                "rms_norm_eps": 1e-6,
                "linear_num_key_heads": Hk,
                "linear_num_value_heads": Hv,
                "linear_key_head_dim": dk,
                "linear_value_head_dim": dv,
                "linear_conv_kernel_dim": 4,
                "num_experts": n_exp,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": moe_inter,
                "shared_expert_intermediate_size": moe_inter,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ple_embed_dim": 16 * ple_dim,
                "ple_conv_kernel_size": 4,
                "eos_token_id": 31,
            }
        }
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        t_main: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "model.language_model.embed_tokens.weight": bf16_t((vocab, H)),
            "lm_head.weight": bf16_t((vocab, H)),
            "model.language_model.hyper_connection_mixer.hc_norm.weight": bf16_t((hc * H,), 0.25),
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": bf16_t((hc_lr, hc * H)),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": bf16_t((hc * H, hc_lr)),
        }
        for il in range(n_layers):
            p = f"model.language_model.layers.{il}."
            t_main[p + "attn_hyper_connection.hc_norm.weight"] = bf16_t((hc * H,), 0.5)
            t_main[p + "attn_hyper_connection.input_mix_weight_down.weight"] = bf16_t((hc_lr, hc * H))
            t_main[p + "attn_hyper_connection.input_mix_weight_up.weight"] = bf16_t((hc * H, hc_lr))
            t_main[p + "attn_hyper_connection.block_inject_weight.weight"] = bf16_t((hc, hc * H))
            t_main[p + "mlp_hyper_connection.hc_norm.weight"] = bf16_t((hc * H,), 0.5)
            t_main[p + "mlp_hyper_connection.input_mix_weight_down.weight"] = bf16_t((hc_lr, hc * H))
            t_main[p + "mlp_hyper_connection.input_mix_weight_up.weight"] = bf16_t((hc * H, hc_lr))
            t_main[p + "mlp_hyper_connection.block_inject_weight.weight"] = bf16_t((hc, hc * H))
            if il == 1:
                t_main[p + "ple.key_proj.weight"] = bf16_t((hc * H, H))
                t_main[p + "ple.value_proj.weight"] = bf16_t((H, H))
                t_main[p + "ple.norm_key.weight"] = bf16_t((hc * H,), 0.0)
                t_main[p + "ple.norm_query.weight"] = bf16_t((hc * H,), 0.0)
                t_main[p + "ple.norm_conv.weight"] = bf16_t((hc * H,), 0.0)
                t_main[p + "ple.conv1d.weight"] = bf16_t((hc * H, 1, 4), 0.1)
                t_main[p + "ple.ple_embedding.layer_multipliers"] = i64_t([1, 3, 5])
                t_main[p + "ple.ple_embedding.ngram_heads_offsets"] = i64_t([0] * 16)
                t_main[p + "ple.ple_embedding.ngram_heads_vocab_sizes"] = i64_t([1] * 16)
            if (il + 1) % 4 == 0:
                t_main[p + "self_attn.q_proj.weight"] = bf16_t((Hq * hd, H))
                t_main[p + "self_attn.k_proj.weight"] = bf16_t((Hkv * hd, H))
                t_main[p + "self_attn.v_proj.weight"] = bf16_t((Hkv * hd, H))
                t_main[p + "self_attn.o_proj.weight"] = bf16_t((H, Hq * hd))
                t_main[p + "self_attn.q_norm.weight"] = bf16_t((hd,), 0.25)
                t_main[p + "self_attn.k_norm.weight"] = bf16_t((hd,), 0.25)
            else:
                qkv_r = 2 * Hk * dk + Hv * dv
                t_main[p + "linear_attn.in_proj_qkv.weight"] = bf16_t((qkv_r, H))
                t_main[p + "linear_attn.in_proj_z.weight"] = bf16_t((Hv * dv, H))
                t_main[p + "linear_attn.in_proj_b.weight"] = bf16_t((Hv, H))
                t_main[p + "linear_attn.in_proj_a.weight"] = bf16_t((Hv, H))
                t_main[p + "linear_attn.conv1d.weight"] = bf16_t((qkv_r, 1, 4), 0.1)
                t_main[p + "linear_attn.dt_bias"] = f32_t((Hv,), 0.1)
                t_main[p + "linear_attn.A_log"] = f32_t((Hv,), 0.0)
                t_main[p + "linear_attn.norm.weight"] = bf16_t((dv,), 0.5)
                t_main[p + "linear_attn.out_proj.weight"] = bf16_t((H, Hv * dv))
            t_main[p + "mlp.gate.weight"] = bf16_t((n_exp, H))
            t_main[p + "mlp.shared_expert_gate.weight"] = bf16_t((1, H))
            t_main[p + "mlp.shared_expert.gate_proj.weight"] = bf16_t((moe_inter, H))
            t_main[p + "mlp.shared_expert.up_proj.weight"] = bf16_t((moe_inter, H))
            t_main[p + "mlp.shared_expert.down_proj.weight"] = bf16_t((H, moe_inter))
            for e in range(n_exp):
                for pn, r, c in (("gate_proj", moe_inter, H), ("up_proj", moe_inter, H), ("down_proj", H, moe_inter)):
                    ep = f"{p}mlp.experts.{e}.{pn}"
                    t_main[ep + ".weight"] = ("U8", (r, c // 2), rng.integers(0, 256, size=(r, c // 2), dtype=np.uint8).tobytes())
                    t_main[ep + ".weight_scale"] = ("F8_E4M3", (r, c // 16), rng.integers(0, 120, size=(r, c // 16), dtype=np.uint8).tobytes())
                    t_main[ep + ".weight_scale_2"] = ("F32", (), struct.pack("<f", 0.001))
                    in_sc = (0.00744 + 0.01 * il) if pn == "down_proj" else (0.00158 + 0.001 * il)
                    t_main[ep + ".input_scale"] = ("F32", (), struct.pack("<f", in_sc))

        # MTP dense keys
        t_main["mtp.fc_embedding.weight"] = bf16_t((H, H))
        t_main["mtp.fc_hidden.weight"] = bf16_t((H, H))
        t_main["mtp.pre_fc_norm_embedding.weight"] = bf16_t((H,), 0.25)
        t_main["mtp.pre_fc_norm_hidden.weight"] = bf16_t((hc * H,), 0.25)
        t_main["mtp.hyper_connection_mixer.hc_norm.weight"] = bf16_t((hc * H,), 0.25)
        t_main["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = bf16_t((hc_lr, hc * H))
        t_main["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = bf16_t((hc * H, hc_lr))
        mp = "mtp.layers.0."
        t_main[mp + "attn_hyper_connection.hc_norm.weight"] = bf16_t((hc * H,), 0.25)
        t_main[mp + "attn_hyper_connection.input_mix_weight_down.weight"] = bf16_t((hc_lr, hc * H))
        t_main[mp + "attn_hyper_connection.input_mix_weight_up.weight"] = bf16_t((hc * H, hc_lr))
        t_main[mp + "attn_hyper_connection.block_inject_weight.weight"] = bf16_t((hc, hc * H))
        t_main[mp + "mlp_hyper_connection.hc_norm.weight"] = bf16_t((hc * H,), 0.25)
        t_main[mp + "mlp_hyper_connection.input_mix_weight_down.weight"] = bf16_t((hc_lr, hc * H))
        t_main[mp + "mlp_hyper_connection.input_mix_weight_up.weight"] = bf16_t((hc * H, hc_lr))
        t_main[mp + "mlp_hyper_connection.block_inject_weight.weight"] = bf16_t((hc, hc * H))
        t_main[mp + "self_attn.q_proj.weight"] = bf16_t((Hq * hd, H))
        t_main[mp + "self_attn.k_proj.weight"] = bf16_t((Hkv * hd, H))
        t_main[mp + "self_attn.v_proj.weight"] = bf16_t((Hkv * hd, H))
        t_main[mp + "self_attn.o_proj.weight"] = bf16_t((H, Hq * hd))
        t_main[mp + "self_attn.q_norm.weight"] = bf16_t((hd,), 0.25)
        t_main[mp + "self_attn.k_norm.weight"] = bf16_t((hd,), 0.25)
        t_main[mp + "mlp.gate.weight"] = bf16_t((n_exp, H))
        t_main[mp + "mlp.shared_expert_gate.weight"] = bf16_t((1, H))
        t_main[mp + "mlp.shared_expert.gate_proj.weight"] = bf16_t((moe_inter, H))
        t_main[mp + "mlp.shared_expert.up_proj.weight"] = bf16_t((moe_inter, H))
        t_main[mp + "mlp.shared_expert.down_proj.weight"] = bf16_t((H, moe_inter))

        t_fp8: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": bf16_t((1,), 0.0002),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                "F8_E4M3",
                (ple_rows_per_shard, ple_dim),
                rng.integers(0, 120, size=(ple_rows_per_shard, ple_dim), dtype=np.uint8).tobytes(),
            ),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": (
                "F8_E4M3",
                (ple_rows_per_shard, ple_dim),
                rng.integers(0, 120, size=(ple_rows_per_shard, ple_dim), dtype=np.uint8).tobytes(),
            ),
        }
        for e in range(n_exp):
            for pn, r, c in (("gate_proj", moe_inter, H), ("up_proj", moe_inter, H), ("down_proj", H, moe_inter)):
                ep = f"{mp}mlp.experts.{e}.{pn}"
                t_fp8[ep + ".weight"] = ("F8_E4M3", (r, c), rng.integers(0, 120, size=(r, c), dtype=np.uint8).tobytes())
                t_fp8[ep + ".weight_scale_inv"] = bf16_t((r // 128, c // 128), 0.01)

        _write_safetensors(root / "model-00001-of-00001.safetensors", t_main)
        _write_safetensors(root / "model-fp8-mtp-ple.safetensors", t_fp8)
        wm = {k: "model-00001-of-00001.safetensors" for k in t_main}
        wm.update({k: "model-fp8-mtp-ple.safetensors" for k in t_fp8})
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

        cdir = P.pack_from_hf_safetensors(root, workers=2, ple_workers=2, ple_chunk_rows=5, force=True)
        man = _validate_manifest(cdir)
        assert man["source_format"] == "hf_modelopt_safetensors"
        assert man["ple_table"]["rows"] == 2 * ple_rows_per_shard
        assert man["mtp"]["mtp_layer"]["ffn_gate_exps"]["qtype"] == 40
        mis_path = cdir / "moe_input_scales.bin"
        assert mis_path.is_file(), "Expected calibrated moe_input_scales.bin sidecar"
        rl, re, r_gu, r_dn = P.read_moe_input_scales_bin(mis_path)
        assert (rl, re) == (n_layers, n_exp)
        for il in range(n_layers):
            assert abs(r_gu[il] - (0.00158 + 0.001 * il)) < 1e-6
            for e in range(n_exp):
                assert abs(r_dn[il * n_exp + e] - (0.00744 + 0.01 * il)) < 1e-6

        # Verify RMSNorm +1.0 vs linear_attn.norm (NO +1.0)
        with open(cdir / "body.bin", "rb") as fb:
            spec_hc = man["layers"][0]["hc_attn_norm"]
            fb.seek(spec_hc["file_offset"])
            hc_n = np.frombuffer(fb.read(spec_hc["nbytes"]), dtype=np.float32)
            assert np.allclose(hc_n, 1.5), f"Expected hc_attn_norm=1.5, got {hc_n[0]}"

            spec_sn = man["layers"][0]["ssm_norm"]
            fb.seek(spec_sn["file_offset"])
            sn = np.frombuffer(fb.read(spec_sn["nbytes"]), dtype=np.float32)
            assert np.allclose(sn, 0.5), f"Expected ssm_norm=0.5 (no +1.0), got {sn[0]}"


def test_strata_stub_tokenizer_guard() -> None:
    valid_payload = json.dumps({"model": {"vocab": {f"tok_{i}": i for i in range(128)}}}).encode("utf-8")
    assert len(valid_payload) >= 1024

    def expect_rejected(mpath: Path, label: str) -> None:
        try:
            P._validate_strata_tokenizer(mpath, allow_stub=False)
        except ValueError as exc:
            msg = str(exc)
            assert "hf download nvidia/Qwen3.8-Flash-Next-NVFP4" in msg, f"{label}: missing hf download hint: {msg}"
            assert "--allow-stub-tokenizer" in msg, f"{label}: missing override flag hint: {msg}"
        else:
            raise AssertionError(f"{label}: expected ValueError for stub tokenizer")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tok_dir = root / "pack" / "tokenizer"
        tok_dir.mkdir(parents=True)
        tok_file = tok_dir / "tokenizer.json"

        # 1. 554-byte stub (matches community NVFP4 repo layout)
        stub_554 = (b'{"version":"1.0","model":{}}' + b" " * 554)[:554]
        assert len(stub_554) == 554
        tok_file.write_bytes(stub_554)
        expect_rejected(root, "554B stub")

        # 2. pack_from_strata_pack must fail fast before creating cache dir
        cache_dir = root / ".neutr_nvfp4_cache"
        try:
            P.pack_from_strata_pack(root, cache_dir=cache_dir)
        except ValueError as exc:
            assert "hf download nvidia/Qwen3.8-Flash-Next-NVFP4" in str(exc)
            assert not cache_dir.exists(), "cache dir must not be created when stub tokenizer is rejected"
        else:
            raise AssertionError("pack_from_strata_pack should reject 554B stub tokenizer")

        # 3. Override with allow_stub=True warns on stderr and succeeds
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            P._validate_strata_tokenizer(root, allow_stub=True)
        assert "WARNING:" in err_buf.getvalue()

        # 4. >= 1024 B JSON missing model/vocab still rejected
        tok_file.write_text(json.dumps({"padding": "x" * 1200}), encoding="utf-8")
        expect_rejected(root, "missing model/vocab")
        tok_file.write_text(json.dumps({"model": {"type": "BPE", "padding": "x" * 1200}}), encoding="utf-8")
        expect_rejected(root, "missing model.vocab")

        # 5. >= 1024 B invalid JSON rejected
        tok_file.write_bytes(b"{" + b"x" * 1200)
        expect_rejected(root, "invalid json")

        # 6. Valid root tokenizer.json overrides stub pack/tokenizer/tokenizer.json
        tok_file.write_bytes(stub_554)
        (root / "tokenizer.json").write_bytes(valid_payload)
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            P._validate_strata_tokenizer(root, allow_stub=False)
        assert "ignoring stub" in err_buf.getvalue()

        # 7. Valid pack/tokenizer/tokenizer.json alone passes cleanly
        (root / "tokenizer.json").unlink()
        tok_file.write_bytes(valid_payload)
        P._validate_strata_tokenizer(root, allow_stub=False)


def test_nvfp4_lm_head_q8_0_roundtrip() -> None:
    rng = np.random.default_rng(1234)
    rows, cols = 19, 64
    w = rng.normal(0.0, 0.5, size=(rows, cols)).astype(np.float32)
    # Encode synthetic Q8_0 (2B f16 scale + 32B int8 per 32 elems)
    nb = cols // 32
    rb_q8 = nb * 34
    raw_q8 = np.zeros((rows, nb, 34), dtype=np.uint8)
    blks = w.reshape(rows, nb, 32)
    amax = np.max(np.abs(blks), axis=2)
    d = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float16)
    safe_d = np.where(d.astype(np.float32) > 0.0, d.astype(np.float32), np.float32(1.0))
    qs = np.rint(np.clip(blks / safe_d[:, :, None], -127.0, 127.0)).astype(np.int8)
    raw_q8[:, :, :2] = d.view(np.uint8).reshape(rows, nb, 2)
    raw_q8[:, :, 2:] = qs.view(np.uint8)

    nv_bytes, nv_rb = P._quantize_gguf_matrix_to_nvfp4_bytes(
        raw_q8.tobytes(), 8, rows, cols, rb_q8, chunk_rows=7
    )
    assert nv_rb == P.nvfp4_row_layout(cols)[2]
    assert len(nv_bytes) == rows * nv_rb
    assert len(nv_bytes) < rows * rb_q8

    deq_q8 = P._dequant_gguf_rows_to_f32(raw_q8.tobytes(), 8, rows, cols, rb_q8)
    # Dequantize GGML_NVFP4 to verify cosine similarity > 0.98
    arr = np.frombuffer(nv_bytes, dtype=np.uint8).reshape(rows, nv_rb)
    sc_off, s2_off, _ = P.nvfp4_row_layout(cols)
    qs_nv = arr[:, :sc_off]
    sc_nv = P._FP8_E4M3_LUT[arr[:, sc_off : sc_off + (cols >> 4)]]
    s2_nv = np.ascontiguousarray(arr[:, s2_off : s2_off + 4]).view(np.float32).reshape(rows)
    e2m1_signed = np.concatenate([P._E2M1_VALS, -P._E2M1_VALS])
    nibs = np.empty((rows, cols), dtype=np.uint8)
    nibs[:, 0::2] = qs_nv & np.uint8(0x0F)
    nibs[:, 1::2] = qs_nv >> np.uint8(4)
    vals = e2m1_signed[nibs].reshape(rows, cols >> 4, 16)
    deq_nv = (vals * sc_nv[:, :, None] * s2_nv[:, None, None]).reshape(rows, cols)
    cos = float(np.sum(deq_q8 * deq_nv) / (np.linalg.norm(deq_q8) * np.linalg.norm(deq_nv)))
    assert cos > 0.98, f"Q8_0 -> NVFP4 lm_head cosine too low: {cos}"


def main() -> int:
    test_layouts_and_bit_exact_repack()
    test_synthetic_strata_pack_roundtrip()
    test_synthetic_hf_safetensors_roundtrip()
    test_strata_stub_tokenizer_guard()
    test_nvfp4_lm_head_q8_0_roundtrip()
    print("PASS: all pack_qwen38_nvfp4 round-trip tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
