#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Header-driven exact C ABI symbol export checker for shared libraries.

Parses function declarations inside `extern "C"` blocks across one or more
C/C++ header files and compares them against exported dynamic text symbols from
`nm -D --defined-only <so>` (or `--nm-text <file>` for offline unit tests).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

DEFAULT_PREFIXES = ("glimmer_", "strata_")
EXPORTED_NM_TYPES = {"T", "W", "I"}

EXTERN_C_BLOCK_RE = re.compile(r'\bextern\s+"C"\s*\{')
EXTERN_C_SINGLE_RE = re.compile(r'\bextern\s+"C"\s+([^;{]+;)')
STR_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
NM_LINE_RE = re.compile(r"^\s*(?:[0-9A-Fa-f]+\s+)?([A-Za-z])\s+([^\s@]+)(?:@.*)?\s*$")

SKIP_PREFIXES = (
    "typedef ",
    "struct ",
    "enum ",
    "union ",
    "class ",
    "namespace ",
    "using ",
    "static_assert",
    "_Static_assert",
    "static ",
    "inline ",
)

SKIP_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "return",
    "sizeof",
    "alignof",
    "_Alignof",
    "static_assert",
    "_Static_assert",
}


def strip_comments_and_pp(text: str) -> str:
    """Strip C/C++ comments and preprocessor lines while keeping string literals."""
    out_lines: list[str] = []
    in_block_comment = False
    in_pp_continuation = False

    for raw in text.splitlines():
        cleaned_chars: list[str] = []
        i = 0
        n = len(raw)
        in_quote: str | None = None
        while i < n:
            ch = raw[i]
            if in_block_comment:
                if raw[i : i + 2] == "*/":
                    in_block_comment = False
                    i += 2
                else:
                    i += 1
            elif in_quote is not None:
                cleaned_chars.append(ch)
                if ch == "\\" and i + 1 < n:
                    cleaned_chars.append(raw[i + 1])
                    i += 2
                elif ch == in_quote:
                    in_quote = None
                    i += 1
                else:
                    i += 1
            elif raw[i : i + 2] == "/*":
                in_block_comment = True
                i += 2
            elif raw[i : i + 2] == "//":
                break
            elif ch in ('"', "'"):
                in_quote = ch
                cleaned_chars.append(ch)
                i += 1
            else:
                cleaned_chars.append(ch)
                i += 1

        line = "".join(cleaned_chars)
        if in_pp_continuation:
            in_pp_continuation = line.rstrip().endswith("\\")
            continue
        if line.lstrip().startswith("#"):
            in_pp_continuation = line.rstrip().endswith("\\")
            continue
        out_lines.append(line)

    return "\n".join(out_lines)


def _strip_leading_qualifiers(stmt: str) -> str:
    """Remove leading linkage/visibility macros and compiler attributes."""
    s = stmt.strip()
    while s:
        if s.startswith("extern "):
            s = s[len("extern ") :].strip()
            continue
        if s.startswith("__attribute__"):
            m = re.match(r"__attribute__\s*\(\(.*?\)\)\s*", s)
            if m:
                s = s[m.end() :].strip()
                continue
        if s.startswith("__declspec"):
            m = re.match(r"__declspec\s*\(.*?\)\s*", s)
            if m:
                s = s[m.end() :].strip()
                continue
        m = re.match(r"^([A-Z][A-Z0-9_]*_API)\s+", s)
        if m:
            s = s[m.end() :].strip()
            continue
        break
    return s


def _extract_decl_name(stmt: str) -> str | None:
    """Extract function name from a top-level declaration inside extern \"C\"."""
    s = _strip_leading_qualifiers(" ".join(stmt.split()))
    if not s or s.startswith(SKIP_PREFIXES):
        return None
    if "(" not in s or ")" not in s:
        return None
    if re.search(r"\bstatic\s+inline\b", s):
        return None
    paren_idx = s.find("(")
    prefix = s[:paren_idx].strip()
    # Ignore variable-initialized expressions or function pointer declarations.
    if "=" in prefix:
        return None
    m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", prefix)
    if not m:
        return None
    name = m.group(1)
    if name in SKIP_KEYWORDS:
        return None
    # Require at least a return-type token before the function identifier.
    if len(prefix[: m.start()].strip()) == 0:
        return None
    return name


def extract_extern_c_functions(text: str) -> list[str]:
    """Return unique function names declared inside `extern \"C\"` in order."""
    cleaned = strip_comments_and_pp(text)
    found: list[str] = []
    seen: set[str] = set()

    def record(name: str | None) -> None:
        if name and name not in seen:
            seen.add(name)
            found.append(name)

    pos = 0
    block_ranges: list[tuple[int, int]] = []
    while True:
        m = EXTERN_C_BLOCK_RE.search(cleaned, pos)
        if not m:
            break
        open_idx = m.end() - 1
        depth = 0
        i = open_idx
        n = len(cleaned)
        in_quote: str | None = None
        while i < n:
            ch = cleaned[i]
            if in_quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = None
            elif ch in ('"', "'"):
                in_quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    block_ranges.append((open_idx + 1, i))
                    pos = i + 1
                    break
            i += 1
        else:
            raise ValueError("Unclosed extern \"C\" { block in header")

    for start, end in block_ranges:
        body = STR_LIT_RE.sub('""', cleaned[start:end])
        depth = 0
        buf: list[str] = []
        for ch in body:
            if depth == 0:
                if ch == ";":
                    record(_extract_decl_name("".join(buf)))
                    buf = []
                elif ch == "{":
                    # Handle inline/header definitions inside extern "C" cleanly.
                    record(_extract_decl_name("".join(buf)))
                    buf = []
                    depth = 1
                else:
                    buf.append(ch)
            else:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1

    # Also support single-line `extern "C" <decl>;` outside brace blocks.
    outside_chunks: list[str] = []
    cursor = 0
    for start, end in block_ranges:
        outside_chunks.append(cleaned[cursor:start])
        cursor = end
    outside_chunks.append(cleaned[cursor:])
    for chunk in outside_chunks:
        for m in EXTERN_C_SINGLE_RE.finditer(chunk):
            record(_extract_decl_name(m.group(1)))

    return found


def parse_headers(header_paths: Sequence[Path]) -> list[str]:
    """Parse one or more C/C++ headers and return sorted unique symbols."""
    symbols: set[str] = set()
    for path in header_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Header file not found: {path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        for sym in extract_extern_c_functions(text):
            symbols.add(sym)
    return sorted(symbols)


def parse_nm_output(text: str) -> set[str]:
    """Extract defined exported function symbols (T/W/I) from nm output."""
    exported: set[str] = set()
    for line in text.splitlines():
        m = NM_LINE_RE.match(line)
        if not m:
            continue
        sym_type, sym_name = m.group(1), m.group(2)
        if sym_type in EXPORTED_NM_TYPES:
            exported.add(sym_name)
    return exported


def run_nm(so_path: Path, nm_bin: str = "nm") -> str:
    """Invoke `nm -D --defined-only <so>` and fail loudly on any error."""
    if not so_path.is_file():
        raise FileNotFoundError(f"Shared library not found: {so_path}")
    cmd = [nm_bin, "-D", "--defined-only", str(so_path)]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Failed to execute '{nm_bin}': {exc}") from exc
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {err}")
    return proc.stdout


def compare_exports(
    expected: Sequence[str],
    exported: set[str],
    prefixes: Sequence[str],
) -> dict[str, list[str]]:
    """Compare expected header symbols against exported library symbols."""
    expected_set = set(expected)
    matched = sorted(expected_set & exported)
    missing = sorted(expected_set - exported)
    extra = sorted(
        sym
        for sym in (exported - expected_set)
        if not prefixes or any(sym.startswith(p) for p in prefixes)
    )
    return {
        "matched": matched,
        "missing": missing,
        "extra": extra,
    }


def _parse_prefixes(raw_prefixes: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_prefixes:
        return DEFAULT_PREFIXES
    out: list[str] = []
    for item in raw_prefixes:
        for part in item.split(","):
            p = part.strip()
            if p and p not in out:
                out.append(p)
    return tuple(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify shared library C ABI exports against extern \"C\" headers."
    )
    parser.add_argument(
        "--header",
        action="append",
        required=True,
        dest="headers",
        type=Path,
        help="Header file containing extern \"C\" declarations (repeatable).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--so",
        type=Path,
        help="Path to compiled shared library (.so) inspected via nm -D --defined-only.",
    )
    source.add_argument(
        "--nm-text",
        type=Path,
        help="Path to saved nm output text file (for offline testing).",
    )
    parser.add_argument(
        "--nm",
        default="nm",
        help="nm executable path (default: nm).",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        dest="prefixes",
        help=(
            "Symbol prefix(es) checked for unexpected extra exports "
            "(repeatable or comma-separated; default: glimmer_,strata_)."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any required symbol is missing or unexpected extra exists (default).",
    )
    mode.add_argument(
        "--report",
        action="store_true",
        help="Print matched/missing/extra summary and exit 0.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    strict = not args.report
    prefixes = _parse_prefixes(args.prefixes)

    try:
        expected = parse_headers(args.headers)
        if not expected:
            print(
                "[check_cabi_exports] ERROR: no extern \"C\" function declarations found in supplied headers",
                file=sys.stderr,
            )
            return 2

        if args.nm_text is not None:
            if not args.nm_text.is_file():
                raise FileNotFoundError(f"nm text file not found: {args.nm_text}")
            nm_out = args.nm_text.read_text(encoding="utf-8", errors="replace")
        else:
            nm_out = run_nm(args.so, nm_bin=args.nm)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[check_cabi_exports] ERROR: {exc}", file=sys.stderr)
        return 1

    exported = parse_nm_output(nm_out)
    diff = compare_exports(expected, exported, prefixes)
    missing = diff["missing"]
    extra = diff["extra"]
    matched = diff["matched"]
    ok = (len(missing) == 0) and (len(extra) == 0)

    if args.json:
        payload = {
            "ok": ok,
            "mode": "strict" if strict else "report",
            "prefixes": list(prefixes),
            "expected_count": len(expected),
            "matched_count": len(matched),
            "missing": missing,
            "extra": extra,
        }
        print(json.dumps(payload, sort_keys=True))
    else:
        status = "PASS" if ok else ("FAIL" if strict else "REPORT")
        target = str(args.so if args.so is not None else args.nm_text)
        print(
            f"[check_cabi_exports] {status}: target={target} "
            f"matched={len(matched)}/{len(expected)} missing={len(missing)} extra={len(extra)} "
            f"prefixes={','.join(prefixes)}"
        )
        if missing:
            print(f"[check_cabi_exports] Missing ({len(missing)}): {', '.join(missing)}", file=sys.stderr)
        if extra:
            print(f"[check_cabi_exports] Extra ({len(extra)}): {', '.join(extra)}", file=sys.stderr)

    if strict and not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
