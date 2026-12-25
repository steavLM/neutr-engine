#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Static auditor for STRATA_*/NEUTR_*/GLIMMER_* env vars, unsafe arch macros, and dead branches.

Scans `engines/qwen`, `engines/glimmer`, `engines/common`, and `zig/src` to:
  1. Catalog all `STRATA_*`, `NEUTR_*`, and `GLIMMER_*` env-var accesses across
     `getenv`, `std::getenv`, `std.posix.getenv`, `strata_env_{bool,int,float,str}`,
     Zig `envBool`/`envI32`/`envF32`/`envStr`/`envFlagTruthy`, and `setenv`
     (unique count, files, API usage).
  2. Flag unsafe preprocessor checks on `STRATA_HAS_BLACKWELL_FP4` that do not
     also check its value (`!= 0` or `== 0`), since `-DFLAG=0` satisfies `defined()`.
  3. Flag `if (false && ...)` dead branches in `.cu` and `.cuh` files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCAN_DIRS = (
    "engines/qwen",
    "engines/glimmer",
    "engines/common",
    "zig/src",
)

SOURCE_EXTS = {".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".cu", ".cuh", ".zig"}
MACRO_EXTS = {".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".cu", ".cuh"}
CUDA_EXTS = {".cu", ".cuh"}

API_NAMES = (
    "getenv",
    "std::getenv",
    "std.posix.getenv",
    "strata_env_bool",
    "strata_env_int",
    "strata_env_float",
    "strata_env_str",
    "envBool",
    "envI32",
    "envF32",
    "envStr",
    "envFlagTruthy",
    "setenv",
)

STD_POSIX_GETENV_RE = re.compile(
    r"\bstd\.posix\.getenv\s*\(\s*\"((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)\"\s*\)"
)
ZIG_ENV_HELPER_RE = re.compile(
    r"\b(?:http_common\.)?(envBool|envI32|envF32|envStr|envFlagTruthy)\s*\(\s*\"((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)\""
)
STD_GETENV_RE = re.compile(
    r"\bstd::getenv\s*\(\s*\"((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)\"\s*\)"
)
C_GETENV_RE = re.compile(
    r"(?<![:\w.])getenv\s*\(\s*\"((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)\"\s*\)"
)
STRATA_ENV_HELPER_RE = re.compile(
    r"\b(strata_env_(?:bool|int|float|str))\s*\(\s*\"((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)\""
)
SETENV_RE = re.compile(
    r"(?<![:\w.])(?:std::)?setenv\s*\(\s*\"((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)\""
)

PREPROC_DIR_RE = re.compile(r"^\s*#\s*(if|elif|ifdef|ifndef)\b(.*)$")
BLACKWELL_IDENT_RE = re.compile(r"\bSTRATA_HAS_BLACKWELL_FP4\b")
BLACKWELL_DEFINED_RE = re.compile(
    r"\bdefined\s*(?:\(\s*STRATA_HAS_BLACKWELL_FP4\s*\)|STRATA_HAS_BLACKWELL_FP4\b)"
)
BLACKWELL_VALUE_CHECK_RE = re.compile(r"\bSTRATA_HAS_BLACKWELL_FP4\s*(?:!=|==)\s*0\b")
DEAD_BRANCH_RE = re.compile(r"\bif\s*\(\s*false\s*&&")


def strip_comments(text: str, *, keep_strings: bool = True) -> str:
    """Strip C/C++/Zig comments while preserving newline positions.

    When keep_strings is False, string literal bodies are replaced with spaces
    so patterns inside quoted strings do not trigger code-branch checks.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch if keep_strings else " ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt_c = text[i + 1]
                    if keep_strings:
                        out.append(c)
                        out.append(nxt_c)
                    else:
                        out.append("\n" if nxt_c == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(c if keep_strings else " ")
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                else:
                    out.append(c if keep_strings else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def iter_logical_lines(text: str) -> list[tuple[int, str]]:
    """Join trailing-backslash line continuations, keeping the starting line number."""
    lines = text.splitlines()
    result: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        start_line = i + 1
        buf = lines[i]
        while buf.rstrip().endswith("\\") and i + 1 < len(lines):
            cut = buf.rfind("\\")
            buf = buf[:cut] + " " + lines[i + 1].lstrip()
            i += 1
        result.append((start_line, buf))
        i += 1
    return result


def line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def scan_repository(root: Path) -> dict[str, Any]:
    env_map: dict[str, dict[str, Any]] = {}
    api_totals = {api: 0 for api in API_NAMES}
    unsafe_macros: list[dict[str, Any]] = []
    dead_branches: list[dict[str, Any]] = []
    files_scanned = 0

    def record_env(name: str, api: str, rel: str) -> None:
        entry = env_map.get(name)
        if entry is None:
            entry = {
                "files": set(),
                "apis": set(),
                "api_counts": {k: 0 for k in API_NAMES},
                "occurrences": 0,
            }
            env_map[name] = entry
        entry["files"].add(rel)
        entry["apis"].add(api)
        entry["api_counts"][api] += 1
        entry["occurrences"] += 1
        api_totals[api] += 1

    for sub in SCAN_DIRS:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in SOURCE_EXTS:
                continue
            files_scanned += 1
            rel = path.relative_to(root).as_posix()
            raw = path.read_text(encoding="utf-8", errors="replace")
            code_with_strings = strip_comments(raw, keep_strings=True)

            # 1. Catalog STRATA_* / NEUTR_* / GLIMMER_* env vars.
            if ext == ".zig":
                for m in STD_POSIX_GETENV_RE.finditer(code_with_strings):
                    record_env(m.group(1), "std.posix.getenv", rel)
                for m in ZIG_ENV_HELPER_RE.finditer(code_with_strings):
                    record_env(m.group(2), m.group(1), rel)
                for m in SETENV_RE.finditer(code_with_strings):
                    record_env(m.group(1), "setenv", rel)
            else:
                for m in STD_GETENV_RE.finditer(code_with_strings):
                    record_env(m.group(1), "std::getenv", rel)
                for m in C_GETENV_RE.finditer(code_with_strings):
                    record_env(m.group(1), "getenv", rel)
                for m in STRATA_ENV_HELPER_RE.finditer(code_with_strings):
                    record_env(m.group(2), m.group(1), rel)
                for m in SETENV_RE.finditer(code_with_strings):
                    record_env(m.group(1), "setenv", rel)

            # 2. Detect unsafe #if defined(STRATA_HAS_BLACKWELL_FP4) checks.
            if ext in MACRO_EXTS:
                for start_ln, logical in iter_logical_lines(code_with_strings):
                    dm = PREPROC_DIR_RE.match(logical)
                    if not dm:
                        continue
                    kind, expr = dm.group(1), dm.group(2)
                    if not BLACKWELL_IDENT_RE.search(expr):
                        continue
                    snippet = " ".join(logical.split())[:160]
                    if kind in ("ifdef", "ifndef"):
                        unsafe_macros.append(
                            {
                                "file": rel,
                                "line": start_ln,
                                "directive": snippet,
                                "reason": f"#{kind} ignores -DSTRATA_HAS_BLACKWELL_FP4=0; use STRATA_HAS_BLACKWELL_FP4_ENABLED",
                            }
                        )
                    elif BLACKWELL_DEFINED_RE.search(expr) and not BLACKWELL_VALUE_CHECK_RE.search(expr):
                        unsafe_macros.append(
                            {
                                "file": rel,
                                "line": start_ln,
                                "directive": snippet,
                                "reason": "defined(STRATA_HAS_BLACKWELL_FP4) without != 0 / == 0 value check",
                            }
                        )

            # 3. Detect `if (false && ...)` dead branches in .cu / .cuh files.
            if ext in CUDA_EXTS:
                code_no_strings = strip_comments(raw, keep_strings=False)
                raw_lines = raw.splitlines()
                for m in DEAD_BRANCH_RE.finditer(code_no_strings):
                    ln = line_number_at(code_no_strings, m.start())
                    snip = raw_lines[ln - 1].strip()[:140] if 1 <= ln <= len(raw_lines) else ""
                    dead_branches.append(
                        {
                            "file": rel,
                            "line": ln,
                            "snippet": snip,
                        }
                    )

    env_vars_out: dict[str, dict[str, Any]] = {}
    prefix_counts: dict[str, int] = defaultdict(int)
    for name in sorted(env_map):
        info = env_map[name]
        if name.startswith("STRATA_"):
            prefix_counts["STRATA_"] += 1
        elif name.startswith("NEUTR_"):
            prefix_counts["NEUTR_"] += 1
        elif name.startswith("GLIMMER_"):
            prefix_counts["GLIMMER_"] += 1
        env_vars_out[name] = {
            "files": sorted(info["files"]),
            "apis": sorted(info["apis"]),
            "api_counts": info["api_counts"],
            "occurrences": info["occurrences"],
        }

    return {
        "scan_dirs": list(SCAN_DIRS),
        "summary": {
            "files_scanned": files_scanned,
            "unique_env_vars": len(env_vars_out),
            "total_env_var_refs": sum(api_totals.values()),
            "by_prefix": {
                "STRATA_": prefix_counts["STRATA_"],
                "NEUTR_": prefix_counts["NEUTR_"],
                "GLIMMER_": prefix_counts["GLIMMER_"],
            },
            "by_api": api_totals,
            "unsafe_macro_count": len(unsafe_macros),
            "dead_branch_count": len(dead_branches),
        },
        "unsafe_macros": unsafe_macros,
        "dead_branches": dead_branches,
        "env_vars": env_vars_out,
    }


def format_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    api_summary = ", ".join(f"`{k}`={s['by_api'][k]}" for k in API_NAMES)
    lines: list[str] = [
        "# Env-Var & Arch-Macro Audit",
        "",
        "## Summary",
        "",
        f"- Scanned directories: {', '.join(f'`{d}`' for d in report['scan_dirs'])}",
        f"- Files scanned: {s['files_scanned']}",
        (
            f"- Unique env vars: {s['unique_env_vars']} "
            f"(STRATA_: {s['by_prefix']['STRATA_']}, "
            f"NEUTR_: {s['by_prefix']['NEUTR_']}, "
            f"GLIMMER_: {s['by_prefix']['GLIMMER_']})"
        ),
        f"- Total references: {s['total_env_var_refs']}",
        f"- By API: {api_summary}",
        f"- Unsafe `STRATA_HAS_BLACKWELL_FP4` macro checks: {s['unsafe_macro_count']}",
        f"- Dead `if (false && ...)` branches (`.cu`/`.cuh`): {s['dead_branch_count']}",
        "",
        "## Unsafe `STRATA_HAS_BLACKWELL_FP4` Macros",
        "",
    ]
    if report["unsafe_macros"]:
        lines.append("| File | Line | Reason | Directive |")
        lines.append("| --- | ---: | --- | --- |")
        for item in report["unsafe_macros"]:
            d = item["directive"].replace("|", "\\|")
            lines.append(f"| `{item['file']}` | {item['line']} | {item['reason']} | `{d}` |")
    else:
        lines.append("None.")

    lines.extend(["", "## Dead `if (false && ...)` Branches (`.cu`/`.cuh`)", ""])
    if report["dead_branches"]:
        lines.append("| File | Line | Snippet |")
        lines.append("| --- | ---: | --- |")
        for item in report["dead_branches"]:
            sn = item["snippet"].replace("|", "\\|")
            lines.append(f"| `{item['file']}` | {item['line']} | `{sn}` |")
    else:
        lines.append("None.")

    lines.extend(["", "## Env Vars", "", "| Env Var | Refs | APIs | Files |", "| --- | ---: | --- | --- |"])
    for name, info in report["env_vars"].items():
        apis = ", ".join(f"`{a}`" for a in info["apis"])
        files = ", ".join(f"`{f}`" for f in info["files"])
        lines.append(f"| `{name}` | {info['occurrences']} | {apis} | {files} |")
    lines.append("")
    return "\n".join(lines)


DOC_ENV_VAR_RE = re.compile(r"`((?:STRATA|NEUTR|GLIMMER)_[A-Z0-9_]+)`")
ALL_CODE_TEXT_EXTS = SOURCE_EXTS | {".sh"}


def check_docs_sync(root: Path, report: dict[str, Any], docs_path: Path) -> dict[str, list[str]]:
    """Verify docs_path covers every scanned env var and contains no stale deleted vars."""
    doc_text = docs_path.read_text(encoding="utf-8", errors="replace")
    doc_vars = set(DOC_ENV_VAR_RE.findall(doc_text))
    code_vars = set(report["env_vars"].keys())
    missing_in_docs = sorted(code_vars - doc_vars)

    # Check whether vars documented in docs_path but not matched by direct getenv APIs
    # still exist anywhere in engines/ (including .sh build scripts) or zig/src/.
    candidates = doc_vars - code_vars
    stale_in_docs: list[str] = []
    if candidates:
        found_anywhere: set[str] = set()
        cand_re = re.compile(r"\b(" + "|".join(re.escape(c) for c in sorted(candidates)) + r")\b")
        for sub in SCAN_DIRS:
            base = root / sub
            if not base.is_dir():
                continue
            for path in base.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in ALL_CODE_TEXT_EXTS:
                    continue
                txt = path.read_text(encoding="utf-8", errors="replace")
                for m in cand_re.finditer(txt):
                    found_anywhere.add(m.group(1))
                if len(found_anywhere) == len(candidates):
                    break
            if len(found_anywhere) == len(candidates):
                break
        stale_in_docs = sorted(candidates - found_anywhere)

    return {
        "missing_in_docs": missing_in_docs,
        "stale_in_docs": stale_in_docs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit STRATA_*/NEUTR_*/GLIMMER_* env vars, unsafe Blackwell FP4 macro checks, and dead CUDA branches."
    )
    ap.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root directory to scan (default: repo root).",
    )
    ap.add_argument(
        "--format",
        choices=("json", "md"),
        default="md",
        help="Output format: json or md (default: md).",
    )
    ap.add_argument(
        "--strict-macros",
        action="store_true",
        help="Exit with code 1 if any unsafe STRATA_HAS_BLACKWELL_FP4 macro check is found.",
    )
    ap.add_argument(
        "--check-docs",
        default="",
        help="Verify every scanned env var is documented in this Markdown file and flag stale entries.",
    )
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"[audit_env_vars] Root directory does not exist: {root}", file=sys.stderr)
        return 2

    report = scan_repository(root)
    doc_check: dict[str, list[str]] | None = None
    if args.check_docs:
        dp = Path(args.check_docs)
        if not dp.is_absolute():
            dp = (root / dp).resolve()
        if not dp.is_file():
            print(f"[audit_env_vars] Docs file does not exist: {dp}", file=sys.stderr)
            return 2
        doc_check = check_docs_sync(root, report, dp)
        report["doc_sync"] = {
            "docs_path": str(dp),
            "missing_in_docs_count": len(doc_check["missing_in_docs"]),
            "stale_in_docs_count": len(doc_check["stale_in_docs"]),
            **doc_check,
        }

    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=False))
    else:
        print(format_markdown(report), end="")

    rc = 0
    if args.strict_macros and report["summary"]["unsafe_macro_count"] > 0:
        rc = 1
    if doc_check is not None:
        if doc_check["missing_in_docs"]:
            print(
                f"[audit_env_vars] FAIL: {len(doc_check['missing_in_docs'])} undocumented env var(s) "
                f"missing from {args.check_docs}: {doc_check['missing_in_docs'][:25]}",
                file=sys.stderr,
            )
            rc = 1
        if doc_check["stale_in_docs"]:
            print(
                f"[audit_env_vars] FAIL: {len(doc_check['stale_in_docs'])} stale env var(s) "
                f"listed in {args.check_docs} but absent from code: {doc_check['stale_in_docs'][:25]}",
                file=sys.stderr,
            )
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
