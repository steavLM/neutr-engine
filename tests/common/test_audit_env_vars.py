#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for tools/audit_env_vars.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "audit_env_vars.py"


def _run_audit(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _write(base: Path, rel: str, content: str) -> None:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


class AuditEnvVarsTest(unittest.TestCase):
    def test_unsafe_macro_detection_and_strict_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "engines/qwen/sample.cuh",
                "\n".join(
                    [
                        "// #ifdef STRATA_HAS_BLACKWELL_FP4",
                        "/* #if defined(STRATA_HAS_BLACKWELL_FP4) */",
                        "#if defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)",
                        "#endif",
                        "#if (!defined(STRATA_HAS_BLACKWELL_FP4) || (STRATA_HAS_BLACKWELL_FP4 == 0))",
                        "#endif",
                        "#if STRATA_HAS_BLACKWELL_FP4_ENABLED",
                        "#endif",
                        "#if defined(STRATA_HAS_BLACKWELL_FP4)",
                        "#endif",
                        "#ifdef STRATA_HAS_BLACKWELL_FP4",
                        "#endif",
                        "#ifndef STRATA_HAS_BLACKWELL_FP4",
                        "#endif",
                        "#if !defined(STRATA_HAS_BLACKWELL_FP4)",
                        "#endif",
                        "#if defined(STRATA_HAS_BLACKWELL_FP4) && \\",
                        "    defined(OTHER_FLAG)",
                        "#endif",
                    ]
                ),
            )
            proc = _run_audit("--root", str(root), "--format", "json", "--strict-macros")
            self.assertEqual(proc.returncode, 1)
            data = json.loads(proc.stdout)
            lines = [item["line"] for item in data["unsafe_macros"]]
            self.assertEqual(lines, [9, 11, 13, 15, 17])

    def test_dead_branch_detection_cuda_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "engines/qwen/kernel.cu",
                "\n".join(
                    [
                        "void f(bool ok) {",
                        "  // if (false && ok) return;",
                        '  const char* s = "if (false && ok)";',
                        "  if (false && ok) { return; }",
                        "  if(false&&ok) { return; }",
                        "  (void)s;",
                        "}",
                    ]
                ),
            )
            _write(
                root,
                "engines/common/host.cpp",
                "void g(bool ok) { if (false && ok) return; }\n",
            )
            _write(
                root,
                "zig/src/server.zig",
                "// if (false && ok)\n",
            )
            proc = _run_audit("--root", str(root), "--format", "json", "--strict-macros")
            self.assertEqual(proc.returncode, 0)
            data = json.loads(proc.stdout)
            dead = [(d["file"], d["line"]) for d in data["dead_branches"]]
            self.assertEqual(
                dead,
                [
                    ("engines/qwen/kernel.cu", 4),
                    ("engines/qwen/kernel.cu", 5),
                ],
            )

    def test_env_var_catalog_and_markdown_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "engines/common/a.h",
                "\n".join(
                    [
                        '// getenv("STRATA_IGNORED_COMMENT");',
                        'const char* p = getenv("STRATA_SHARED");',
                        'const char* q = getenv("HOME");',
                        'const char* r = std::getenv("NEUTR_MODE");',
                        'const bool b = strata_env_bool("STRATA_HELPER_B", false);',
                        'const int i = strata_env_int("NEUTR_HELPER_I", 1, 0, 8);',
                        'const float f = strata_env_float("GLIMMER_HELPER_F", 0.5f, 0.0f, 1.0f);',
                        'const char* sp = strata_env_str("GLIMMER_HELPER_S", nullptr);',
                        'setenv("GLIMMER_SET_ME", "1", 0);',
                        'unsetenv("GLIMMER_IGNORED_UNSET");',
                    ]
                ),
            )
            _write(
                root,
                "engines/glimmer/b.cuh",
                'const char* s = std::getenv("STRATA_SHARED");\n',
            )
            _write(
                root,
                "zig/src/c.zig",
                "\n".join(
                    [
                        'const a = std.posix.getenv("STRATA_SHARED");',
                        'const b = std.posix.getenv("STRATA_ZIG_ONLY");',
                        'const c = std.posix.getenv("ROCM_PATH");',
                        'const d = http_common.envBool("STRATA_ZIG_BOOL", false);',
                        'const e = http_common.envI32("NEUTR_ZIG_I32", 0);',
                        'const f = http_common.envF32("GLIMMER_ZIG_F32", 1.0);',
                        'const g = envStr("GLIMMER_ZIG_STR");',
                        'const h = envFlagTruthy("STRATA_ZIG_FLAG");',
                        'const ignored = parseEnvBool("STRATA_IGNORED_WRAPPER", false);',
                        '_ = setenv("NEUTR_ZIG_SET", "1", 1);',
                    ]
                ),
            )
            proc_json = _run_audit("--root", str(root), "--format", "json", "--strict-macros")
            self.assertEqual(proc_json.returncode, 0)
            data = json.loads(proc_json.stdout)
            s = data["summary"]
            self.assertEqual(s["files_scanned"], 3)
            self.assertEqual(s["unique_env_vars"], 14)
            self.assertEqual(s["total_env_var_refs"], 16)
            self.assertEqual(s["by_prefix"], {"STRATA_": 5, "NEUTR_": 4, "GLIMMER_": 5})
            self.assertEqual(
                s["by_api"],
                {
                    "getenv": 1,
                    "std::getenv": 2,
                    "std.posix.getenv": 2,
                    "strata_env_bool": 1,
                    "strata_env_int": 1,
                    "strata_env_float": 1,
                    "strata_env_str": 1,
                    "envBool": 1,
                    "envI32": 1,
                    "envF32": 1,
                    "envStr": 1,
                    "envFlagTruthy": 1,
                    "setenv": 2,
                },
            )
            shared = data["env_vars"]["STRATA_SHARED"]
            self.assertEqual(shared["occurrences"], 3)
            self.assertEqual(
                shared["apis"],
                ["getenv", "std.posix.getenv", "std::getenv"],
            )
            self.assertEqual(
                shared["files"],
                ["engines/common/a.h", "engines/glimmer/b.cuh", "zig/src/c.zig"],
            )
            self.assertNotIn("GLIMMER_IGNORED_UNSET", data["env_vars"])
            self.assertNotIn("STRATA_IGNORED_WRAPPER", data["env_vars"])
            self.assertEqual(data["env_vars"]["GLIMMER_HELPER_F"]["apis"], ["strata_env_float"])
            self.assertEqual(data["env_vars"]["STRATA_ZIG_FLAG"]["apis"], ["envFlagTruthy"])
            self.assertEqual(data["env_vars"]["NEUTR_ZIG_SET"]["apis"], ["setenv"])

            proc_md = _run_audit("--root", str(root), "--format", "md")
            self.assertEqual(proc_md.returncode, 0)
            self.assertIn("# Env-Var & Arch-Macro Audit", proc_md.stdout)
            self.assertIn("`STRATA_SHARED`", proc_md.stdout)
            self.assertIn("`NEUTR_MODE`", proc_md.stdout)
            self.assertIn("GLIMMER_: 5", proc_md.stdout)
            self.assertIn("`strata_env_bool`=1", proc_md.stdout)
            self.assertIn("`envFlagTruthy`=1", proc_md.stdout)
            self.assertIn("`setenv`=2", proc_md.stdout)
            self.assertNotIn("STRATA_IGNORED_COMMENT", proc_md.stdout)

    def test_check_docs_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(
                root,
                "engines/qwen/a.cuh",
                'const bool x = strata_env_bool("STRATA_DOC_PRESENT", false);\n'
                'const char* y = getenv("STRATA_DOC_MISSING");\n',
            )
            _write(
                root,
                "engines/qwen/build_cuda.sh",
                'ARCH="${STRATA_BUILD_VAR:-sm_120a}"\n',
            )
            _write(
                root,
                "docs/ENV_VARS.md",
                "| `STRATA_DOC_PRESENT` | default | lossless |\n"
                "| `STRATA_BUILD_VAR` | sm_120a | lossless |\n"
                "| `STRATA_TRULY_STALE` | 0 | debug |\n",
            )
            proc = _run_audit("--root", str(root), "--format", "json", "--check-docs", "docs/ENV_VARS.md")
            self.assertEqual(proc.returncode, 1)
            data = json.loads(proc.stdout)
            self.assertEqual(data["doc_sync"]["missing_in_docs"], ["STRATA_DOC_MISSING"])
            self.assertEqual(data["doc_sync"]["stale_in_docs"], ["STRATA_TRULY_STALE"])

            _write(
                root,
                "docs/ENV_VARS.md",
                "| `STRATA_DOC_PRESENT` | default | lossless |\n"
                "| `STRATA_DOC_MISSING` | default | debug |\n"
                "| `STRATA_BUILD_VAR` | sm_120a | lossless |\n",
            )
            proc_ok = _run_audit("--root", str(root), "--format", "json", "--check-docs", "docs/ENV_VARS.md")
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
            data_ok = json.loads(proc_ok.stdout)
            self.assertEqual(data_ok["doc_sync"]["missing_in_docs"], [])
            self.assertEqual(data_ok["doc_sync"]["stale_in_docs"], [])

    def test_repo_root_readonly(self) -> None:
        proc = _run_audit(
            "--root", str(REPO_ROOT), "--format", "json", "--strict-macros",
            "--check-docs", "docs/ENV_VARS.md",
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout[:500] + proc.stderr[:500])
        data = json.loads(proc.stdout)
        s = data["summary"]
        self.assertGreater(s["files_scanned"], 50)
        self.assertGreater(s["unique_env_vars"], 100)
        self.assertEqual(s["unsafe_macro_count"], 0)
        self.assertEqual(data["doc_sync"]["missing_in_docs"], [])
        self.assertEqual(data["doc_sync"]["stale_in_docs"], [])
        self.assertGreater(s["by_prefix"]["GLIMMER_"], 0)
        self.assertGreater(s["by_api"]["getenv"], 0)
        self.assertGreater(s["by_api"]["std::getenv"], 0)
        self.assertGreater(s["by_api"]["std.posix.getenv"], 0)
        self.assertGreater(s["by_api"]["strata_env_bool"], 0)
        self.assertGreater(s["by_api"]["strata_env_int"], 0)
        self.assertGreater(s["by_api"]["strata_env_float"], 0)
        self.assertGreater(s["by_api"]["strata_env_str"], 0)
        self.assertGreater(s["by_api"]["envStr"], 0)
        self.assertGreater(s["by_api"]["envFlagTruthy"], 0)
        self.assertGreater(s["by_api"]["setenv"], 0)
        self.assertEqual(s["dead_branch_count"], 0)


if __name__ == "__main__":
    unittest.main()
