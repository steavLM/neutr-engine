# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for calibrated ModelOpt MoE input_scale sidecar packing and validation."""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_PACK_PATH = Path(__file__).resolve().parents[2] / "tools" / "pack_qwen38_nvfp4.py"
_SPEC = importlib.util.spec_from_file_location("pack_qwen38_nvfp4", _PACK_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_PACK = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _PACK
_SPEC.loader.exec_module(_PACK)


class TestMoeInputScalesSidecar(unittest.TestCase):
    def test_roundtrip_calibrated_qwen4_scales(self) -> None:
        # Mirror observed nvidia/Qwen4-35B-A3B-NVFP4 scales across L00, L12, L39
        n_layers = 3
        n_experts = 4
        gu_s2 = [0.0015811012, 0.0015694755, 0.0092075896]
        down_s2 = [
            0.0074404762, 0.0074404762, 0.0074404762, 0.0074404762,
            0.0070219496, 0.0070219496, 0.0070219496, 0.0070219496,
            1.1904761791, 1.1904761791, 1.1904761791, 1.1904761791,
        ]
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "moe_input_scales.bin"
            wrote = _PACK.write_moe_input_scales_bin(out_path, n_layers, n_experts, gu_s2, down_s2)
            self.assertTrue(wrote)
            self.assertEqual(out_path.stat().st_size, 16 + (n_layers + n_layers * n_experts) * 4)

            rl, re, r_gu, r_dn = _PACK.read_moe_input_scales_bin(out_path)
            self.assertEqual((rl, re), (n_layers, n_experts))
            for a, b in zip(gu_s2, r_gu):
                self.assertAlmostEqual(a, b, places=6)
            for a, b in zip(down_s2, r_dn):
                self.assertAlmostEqual(a, b, places=6)

    def test_all_zero_skips_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "moe_input_scales.bin"
            wrote = _PACK.write_moe_input_scales_bin(out_path, 2, 4, [0.0, 0.0], [0.0] * 8)
            self.assertFalse(wrote)
            self.assertFalse(out_path.exists())

    def test_rejects_invalid_values_and_corrupt_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "moe_input_scales.bin"
            with self.assertRaises(ValueError):
                _PACK.write_moe_input_scales_bin(out_path, 1, 2, [math.nan], [0.01, 0.01])
            with self.assertRaises(ValueError):
                _PACK.write_moe_input_scales_bin(out_path, 1, 2, [0.01], [0.01, 100.0])
            with self.assertRaises(ValueError):
                _PACK.write_moe_input_scales_bin(out_path, 1, 2, [0.01], [0.01])

            bad_path = Path(td) / "bad.bin"
            bad_path.write_bytes(struct.pack("<4I", 0xDEADBEEF, 1, 1, 2) + b"\x00" * 12)
            with self.assertRaises(ValueError):
                _PACK.read_moe_input_scales_bin(bad_path)

            trunc_path = Path(td) / "trunc.bin"
            trunc_path.write_bytes(struct.pack("<4I", _PACK._MOE_INPUT_SCALES_MAGIC, 1, 1, 2) + b"\x00" * 4)
            with self.assertRaises(ValueError):
                _PACK.read_moe_input_scales_bin(trunc_path)


if __name__ == "__main__":
    unittest.main()
