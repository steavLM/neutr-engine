#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for tools/check_cabi_exports.py and real C ABI headers."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools" / "check_cabi_exports.py"

sys.path.insert(0, str(REPO_ROOT / "tools"))
import check_cabi_exports  # noqa: E402


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL_PATH), *args],
        check=False,
        capture_output=True,
        text=True,
    )


class TestCheckCabiExports(unittest.TestCase):
    def test_exact_match_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hdr = td / "sample.h"
            hdr.write_text(
                """
                #ifndef SAMPLE_H
                #define SAMPLE_H
                #include <stdint.h>
                #ifdef __cplusplus
                extern "C" {
                #endif
                typedef int32_t (*sample_cb_t)(int32_t);
                typedef struct SampleBox { int32_t x; } SampleBox;
                static inline int32_t strata_ignored_helper(void) { return 0; }
                int32_t strata_alpha(void);
                void*   strata_beta(const char* name, int32_t count);
                #ifdef __cplusplus
                }
                #endif
                #endif
                """,
                encoding="utf-8",
            )
            nm_txt = td / "nm.txt"
            nm_txt.write_text(
                "\n".join(
                    [
                        "0000000000001000 T strata_alpha",
                        "0000000000001100 W strata_beta@LIB_1.0",
                        "                 U malloc",
                        "0000000000002000 t strata_local_static",
                        "0000000000003000 D strata_global_data",
                        "0000000000004000 T _init",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            res = _run_cli(
                "--header", str(hdr),
                "--nm-text", str(nm_txt),
                "--prefix", "strata_",
                "--strict",
                "--json",
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            payload = json.loads(res.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["expected_count"], 2)
            self.assertEqual(payload["matched_count"], 2)
            self.assertEqual(payload["missing"], [])
            self.assertEqual(payload["extra"], [])

    def test_missing_symbol_fail_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hdr = td / "sample.h"
            hdr.write_text(
                'extern "C" {\nint strata_one(void);\nint strata_two(void);\n}\n',
                encoding="utf-8",
            )
            nm_txt = td / "nm.txt"
            nm_txt.write_text("0000000000001000 T strata_one\n", encoding="utf-8")

            strict_res = _run_cli(
                "--header", str(hdr),
                "--nm-text", str(nm_txt),
                "--prefix", "strata_",
                "--strict",
            )
            self.assertEqual(strict_res.returncode, 1)
            self.assertIn("strata_two", strict_res.stderr)

            report_res = _run_cli(
                "--header", str(hdr),
                "--nm-text", str(nm_txt),
                "--prefix", "strata_",
                "--report",
                "--json",
            )
            self.assertEqual(report_res.returncode, 0, msg=report_res.stderr)
            payload = json.loads(report_res.stdout)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["missing"], ["strata_two"])

    def test_extra_symbol_report_and_strict_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hdr = td / "sample.h"
            hdr.write_text(
                'extern "C" {\nint glimmer_a(void);\n}\n',
                encoding="utf-8",
            )
            nm_txt = td / "nm.txt"
            nm_txt.write_text(
                "\n".join(
                    [
                        "0000000000001000 T glimmer_a",
                        "0000000000001010 T glimmer_unexpected",
                        "0000000000001020 T unrelated_symbol",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            strict_res = _run_cli(
                "--header", str(hdr),
                "--nm-text", str(nm_txt),
                "--prefix", "glimmer_",
                "--strict",
            )
            self.assertEqual(strict_res.returncode, 1)
            self.assertIn("glimmer_unexpected", strict_res.stderr)
            self.assertNotIn("unrelated_symbol", strict_res.stderr)

            report_res = _run_cli(
                "--header", str(hdr),
                "--nm-text", str(nm_txt),
                "--prefix", "glimmer_",
                "--report",
                "--json",
            )
            self.assertEqual(report_res.returncode, 0, msg=report_res.stderr)
            payload = json.loads(report_res.stdout)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["extra"], ["glimmer_unexpected"])

    def test_missing_nm_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hdr = td / "sample.h"
            hdr.write_text('extern "C" { void strata_a(void); }\n', encoding="utf-8")
            fake_so = td / "fake.so"
            fake_so.write_bytes(b"placeholder")
            res = _run_cli(
                "--header", str(hdr),
                "--so", str(fake_so),
                "--nm", "definitely_nonexistent_nm_binary_xyz",
                "--strict",
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("definitely_nonexistent_nm_binary_xyz", res.stderr)

    def test_parse_real_glimmer_headers(self) -> None:
        g1 = REPO_ROOT / "engines" / "glimmer" / "glimmer_cabi.h"
        g2 = REPO_ROOT / "engines" / "glimmer" / "glimmer_wave8_cabi.h"
        syms = check_cabi_exports.parse_headers([g1, g2])
        self.assertGreaterEqual(len(syms), 59)
        self.assertTrue(all(s.startswith("glimmer_") for s in syms))
        for expected in (
            "glimmer_create",
            "glimmer_create_tp",
            "glimmer_slot_prefill_chunk_nosync",
            "glimmer_prefill_burst_sync",
            "glimmer_slot_set_prov_spans",
            "glimmer_get_wave5_telemetry",
            "glimmer_wave8_set_flags",
            "glimmer_wave8_move_slot_warp_pda",
            "glimmer_wave8_get_telemetry",
            "glimmer_wave11_mflash_configure",
            "glimmer_wave11_get_telemetry",
        ):
            self.assertIn(expected, syms)

        with tempfile.TemporaryDirectory() as tmp:
            nm_txt = Path(tmp) / "glimmer.nm"
            nm_txt.write_text(
                "".join(f"{0x1000 + i * 16:016x} T {s}\n" for i, s in enumerate(syms)),
                encoding="utf-8",
            )
            res = _run_cli(
                "--header", str(g1),
                "--header", str(g2),
                "--nm-text", str(nm_txt),
                "--prefix", "glimmer_",
                "--strict",
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

    def test_parse_real_qwen_header(self) -> None:
        qh = REPO_ROOT / "engines" / "qwen" / "qwen_cabi.h"
        syms = check_cabi_exports.parse_headers([qh])
        self.assertGreaterEqual(len(syms), 130)
        self.assertTrue(all(s.startswith("strata_") for s in syms))
        for expected in (
            "strata_create",
            "strata_create_distributed",
            "strata_slot_spec_devloop",
            "strata_slot_spec_devloop_batch",
            "strata_slot_prefix_state_bytes",
            "strata_devloop_create",
            "strata_devloop_finish",
            "strata_stream",
            "strata_get_hyperdrive_stats",
            "strata_load_w2_draft_lm_head_vmap_file",
        ):
            self.assertIn(expected, syms)

        with tempfile.TemporaryDirectory() as tmp:
            nm_txt = Path(tmp) / "qwen.nm"
            nm_txt.write_text(
                "".join(f"{0x2000 + i * 16:016x} T {s}\n" for i, s in enumerate(syms)),
                encoding="utf-8",
            )
            res = _run_cli(
                "--header", str(qh),
                "--nm-text", str(nm_txt),
                "--prefix", "strata_",
                "--strict",
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
