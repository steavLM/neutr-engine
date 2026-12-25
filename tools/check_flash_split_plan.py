#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Verify the Qwen modular split invariants (schema v3/v2) or legacy monolith plan (schema v1).

Enforces structural architecture invariants without brittle per-file exact line
counts or magic C ABI symbol counts:
  1. Required split files exist, are non-empty, and the unity shim stays thin.
  2. Every quoted `#include` resolves within the file's directory or include_dirs.
  3. Unity shim includes all parallel TUs; device TU includes all domain files
     and guards HIP router includes under `#ifdef STRATA_HIP_AMD`.
  4. Header-driven exact C ABI set equality: `runtime_tu | extra_def_headers ==
     qwen_cabi.h`, with zero declarations in `runtime_tu` and zero unexpected
     `extern "C"` blocks in other split files.
  5. Dead-branch ratchet: `if (false ...)` count does not exceed the manifest
     ceiling and zero `if (false && ...)` branches exist.
  6. Layering ratchet: `engines/common/` inverted `#include`s resolving outside
     `engines/common/` do not exceed the manifest ceiling or introduce new sites.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

JSON_START = "<!-- FLASH_SPLIT_PLAN_JSON_START -->"
JSON_END = "<!-- FLASH_SPLIT_PLAN_JSON_END -->"

DEAD_BRANCH_RE = re.compile(r"\b(?:else\s+)?if\s*\(\s*(?:false|0)\s*(?:&&|\))")
DEAD_BRANCH_AND_RE = re.compile(r"\b(?:else\s+)?if\s*\(\s*false\s*&&")
EXTERN_C_OPEN_RE = re.compile(r'^extern\s+"C"\s*\{')
EXTERN_C_SINGLE_RE = re.compile(r'^extern\s+"C"\b')
FUNC_SIG_RE = re.compile(
    r"^(?:const\s+)?(?:unsigned\s+|long\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(?:\*+|\s+)\s*([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
INCLUDE_RE = re.compile(r'^\s*#include\s+([<"][^>"]+[>"])')
QUOTED_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"')
SKIP_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "memset"}


def load_manifest(doc_path: Path) -> dict:
    text = doc_path.read_text(encoding="utf-8")
    i = text.find(JSON_START)
    j = text.find(JSON_END)
    if i == -1 or j == -1 or j <= i:
        raise ValueError(f"Missing {JSON_START} ... {JSON_END} block in {doc_path}")
    block = text[i + len(JSON_START) : j]
    fence = re.search(r"```json\s*(.*?)\s*```", block, re.DOTALL)
    if not fence:
        raise ValueError("Missing fenced ```json block inside split plan sentinels")
    return json.loads(fence.group(1))


def load_cabi_parser():
    helper_path = Path(__file__).resolve().parent / "check_cabi_exports.py"
    if not helper_path.is_file():
        raise FileNotFoundError(f"Missing C ABI parser helper: {helper_path}")
    spec = importlib.util.spec_from_file_location("check_cabi_exports", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {helper_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_headers


def find_tu_for_line(ranges: list[dict], line_no: int) -> str | None:
    for entry in ranges:
        if entry["start"] <= line_no <= entry["end"]:
            return entry["tu"]
    return None


def strip_block_comments_line(raw: str, in_block_comment: bool) -> tuple[str, bool]:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        if in_block_comment:
            end_idx = raw.find("*/", i)
            if end_idx == -1:
                return "".join(out), True
            i = end_idx + 2
            in_block_comment = False
        else:
            start_idx = raw.find("/*", i)
            if start_idx == -1:
                out.append(raw[i:])
                break
            out.append(raw[i:start_idx])
            end_idx = raw.find("*/", start_idx + 2)
            if end_idx == -1:
                return "".join(out), True
            i = end_idx + 2
    return "".join(out), in_block_comment


def scan_extern_c(lines: list[str]) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    defs: list[tuple[int, str]] = []
    decls: list[tuple[int, str]] = []
    in_extern = False
    depth = 0
    total = len(lines)

    for idx, raw in enumerate(lines, 1):
        code = raw.split("//", 1)[0]
        s = code.strip()
        if EXTERN_C_OPEN_RE.match(s):
            in_extern = True
            depth = code.count("{") - code.count("}")
            continue
        if not in_extern and EXTERN_C_SINGLE_RE.match(s) and "{" not in s:
            m = FUNC_SIG_RE.match(re.sub(r'^extern\s+"C"\s+', "", s))
            if m and m.group(1) not in SKIP_KEYWORDS:
                defs.append((idx, m.group(1)))
            continue
        if in_extern:
            if depth == 1 and "(" in s and not s.startswith(("#", "static_assert", "struct ", "typedef ", "using ")):
                m = FUNC_SIG_RE.match(s)
                if m and m.group(1) not in SKIP_KEYWORDS:
                    buf = s
                    k = idx
                    while k < total and k < idx + 60 and "{" not in buf and ";" not in buf:
                        k += 1
                        buf += " " + lines[k - 1].split("//", 1)[0].strip()
                    if "{" in buf and (";" not in buf or buf.index("{") < buf.index(";")):
                        defs.append((idx, m.group(1)))
                    else:
                        decls.append((idx, m.group(1)))
            depth += code.count("{") - code.count("}")
            if depth <= 0:
                in_extern = False

    return defs, decls


def scan_dead_branches(lines: list[str]) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    in_block_comment = False
    for idx, raw in enumerate(lines, 1):
        s, in_block_comment = strip_block_comments_line(raw, in_block_comment)
        code = s.split("//", 1)[0]
        if DEAD_BRANCH_RE.search(code):
            hits.append((idx, code.strip()))
    return hits


def scan_duplicate_includes(lines: list[str]) -> list[tuple[str, list[int]]]:
    seen: dict[str, list[int]] = defaultdict(list)
    for idx, raw in enumerate(lines, 1):
        m = INCLUDE_RE.match(raw)
        if m:
            seen[m.group(1)].append(idx)
    return sorted((inc, lns) for inc, lns in seen.items() if len(lns) > 1)


def scan_quoted_includes(lines: list[str]) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    in_block_comment = False
    for idx, raw in enumerate(lines, 1):
        s, in_block_comment = strip_block_comments_line(raw, in_block_comment)
        code = s.split("//", 1)[0]
        m = QUOTED_INCLUDE_RE.match(code)
        if m:
            hits.append((idx, m.group(1)))
    return hits


def scan_guarded_hip_includes(lines: list[str]) -> set[str]:
    """Return quoted #include targets encountered inside an active STRATA_HIP_AMD branch."""
    guarded: set[str] = set()
    stack: list[bool] = []
    in_block_comment = False
    for raw in lines:
        s, in_block_comment = strip_block_comments_line(raw, in_block_comment)
        code = s.split("//", 1)[0].strip()
        if re.match(r"^#\s*if(?:def)?\b", code):
            is_pos_hip = (
                bool(re.search(r"\bSTRATA_HIP_AMD\b", code))
                and not re.match(r"^#\s*ifndef\s+STRATA_HIP_AMD\b", code)
                and not re.search(r"!\s*defined\s*\(\s*STRATA_HIP_AMD\s*\)", code)
            )
            stack.append(is_pos_hip)
        elif re.match(r"^#\s*elif\b", code):
            if stack:
                is_pos_hip = (
                    bool(re.search(r"\bSTRATA_HIP_AMD\b", code))
                    and not re.search(r"!\s*defined\s*\(\s*STRATA_HIP_AMD\s*\)", code)
                )
                stack[-1] = is_pos_hip
        elif re.match(r"^#\s*else\b", code):
            if stack:
                stack[-1] = False
        elif re.match(r"^#\s*endif\b", code):
            if stack:
                stack.pop()
        elif any(stack):
            m = QUOTED_INCLUDE_RE.match(code)
            if m:
                guarded.add(m.group(1))
    return guarded


def scan_common_inverted_includes(repo_root: Path) -> list[tuple[str, int, str]]:
    """Find quoted #includes inside engines/common/ that do not resolve within engines/common/."""
    common_root = (repo_root / "engines" / "common").resolve()
    if not common_root.is_dir():
        return []
    hits: list[tuple[str, int, str]] = []
    for path in sorted(common_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".h", ".hpp", ".cuh", ".cu", ".cpp"}:
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        rel = path.relative_to(repo_root).as_posix()
        for ln_no, inc in scan_quoted_includes(lines):
            cand_parent = (path.parent / inc).resolve()
            cand_common = (common_root / inc).resolve()
            in_common = (
                (cand_parent.is_file() and common_root in cand_parent.parents)
                or (cand_common.is_file() and common_root in cand_common.parents)
            )
            if not in_common:
                hits.append((rel, ln_no, inc))
    return hits


def verify_legacy_monolith(repo_root: Path, legacy: dict, source_override: Path | None) -> int:
    errors: list[str] = []
    source_path = source_override.resolve() if source_override else (repo_root / legacy["source"]).resolve()
    if not source_path.is_file():
        print(f"[check_flash_split_plan] ERROR: source file not found: {source_path}", file=sys.stderr)
        return 1

    lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
    actual_n = len(lines)
    declared_n = legacy.get("total_lines")
    if declared_n != actual_n:
        errors.append(f"[LINE_COUNT] manifest total_lines={declared_n} != actual={actual_n}")

    allowed_tus = set(legacy.get("allowed_tus", []))
    ranges = legacy.get("ranges", [])
    if not ranges:
        errors.append("[RANGES] manifest contains no ranges")

    tu_totals: Counter[str] = Counter()
    expected_next = 1
    prev_start = 0
    for i, entry in enumerate(ranges):
        start = entry.get("start")
        end = entry.get("end")
        tu = entry.get("tu")
        if not isinstance(start, int) or not isinstance(end, int) or not isinstance(tu, str):
            errors.append(f"[RANGE_SCHEMA] invalid entry #{i}: {entry}")
            continue
        if tu not in allowed_tus:
            errors.append(f"[RANGE_TU] entry #{i} (L{start}-L{end}) uses unknown TU '{tu}'")
        if start > end:
            errors.append(f"[RANGE_ORDER] entry #{i} has start={start} > end={end}")
            continue
        if start < prev_start:
            errors.append(f"[RANGE_SORT] entry #{i} (L{start}-L{end}) is out of sort order")
        prev_start = start
        if start > expected_next:
            errors.append(f"[RANGE_GAP] uncovered lines L{expected_next}-L{start - 1}")
        elif start < expected_next:
            errors.append(f"[RANGE_OVERLAP] entry #{i} (L{start}-L{end}) overlaps through L{expected_next - 1}")
        expected_next = max(expected_next, end + 1)
        tu_totals[tu] += end - start + 1

    if expected_next <= actual_n:
        errors.append(f"[RANGE_TAIL] uncovered tail lines L{expected_next}-L{actual_n}")
    elif expected_next > actual_n + 1:
        errors.append(f"[RANGE_BOUNDS] ranges exceed actual EOF ({expected_next - 1} > {actual_n})")

    policy = legacy.get("extern_c_policy", {})
    default_tu = policy.get("default_tu", "qwen_runtime.cu")
    exceptions: dict[str, str] = policy.get("exceptions", {})
    expected_defs = policy.get("expected_defs")
    expected_decls = policy.get("expected_decls")

    defs, decls = scan_extern_c(lines)
    if expected_defs is not None and len(defs) != expected_defs:
        errors.append(f"[EXTERN_C_COUNT] expected {expected_defs} defs, found {len(defs)}")
    if expected_decls is not None and len(decls) != expected_decls:
        errors.append(f"[EXTERN_C_DECLS] expected {expected_decls} decls, found {len(decls)}")

    def_names = {nm for _, nm in defs}
    for exc_name in sorted(set(exceptions) - def_names):
        errors.append(f"[EXTERN_C_STALE_EXC] exception '{exc_name}' not found among extern \"C\" defs")

    for line_no, sym in defs:
        actual_tu = find_tu_for_line(ranges, line_no)
        allowed_tu = exceptions.get(sym, default_tu)
        if actual_tu != allowed_tu:
            errors.append(
                f"[EXTERN_C_TU] {sym} at L{line_no} maps to '{actual_tu}', expected '{allowed_tu}'"
            )

    actual_dead = scan_dead_branches(lines)
    declared_dead_list = legacy.get("dead_branches", [])
    declared_dead = {int(item["line"]): item for item in declared_dead_list}
    actual_dead_map = dict(actual_dead)

    for line_no, snippet in actual_dead:
        if line_no not in declared_dead:
            errors.append(f"[DEAD_BRANCH_MISSED] L{line_no} not listed in dead_branches: {snippet[:100]}")
        else:
            mapped_tu = find_tu_for_line(ranges, line_no)
            declared_tu = declared_dead[line_no].get("tu")
            if mapped_tu != declared_tu:
                errors.append(
                    f"[DEAD_BRANCH_TU] L{line_no} declared in '{declared_tu}', range maps to '{mapped_tu}'"
                )

    for line_no in sorted(set(declared_dead) - set(actual_dead_map)):
        errors.append(f"[DEAD_BRANCH_STALE] L{line_no} listed in dead_branches but not found in source")

    dup_incs = scan_duplicate_includes(lines)
    hip_lines = sum(1 for ln in lines if "STRATA_HIP_AMD" in ln)

    print(f"[check_flash_split_plan] Mode: legacy-monolith ({legacy['source']}, {actual_n} lines)")
    print(f"[check_flash_split_plan] Ranges: {len(ranges)} entries covering 1..{actual_n}")
    for tu, count in sorted(tu_totals.items(), key=lambda kv: -kv[1]):
        pct = (100.0 * count / actual_n) if actual_n else 0.0
        print(f"  {tu:20s}: {count:6d} lines ({pct:5.1f}%)")
    print(
        f"[check_flash_split_plan] extern \"C\": {len(defs)} defs, {len(decls)} decls "
        f"(default_tu={default_tu}, exceptions={len(exceptions)})"
    )
    print(
        f"[check_flash_split_plan] Dead branches: {len(actual_dead)} found / "
        f"{len(declared_dead)} declared"
    )
    print(
        f"[check_flash_split_plan] Info: {len(dup_incs)} duplicate #include(s), "
        f"{hip_lines} lines mentioning STRATA_HIP_AMD"
    )
    for inc, lns in dup_incs:
        print(f"  dup #include {inc}: lines {lns}")

    if errors:
        print(f"[check_flash_split_plan] FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    print("[check_flash_split_plan] PASS (0 violations)")
    return 0


def verify_split_layout(repo_root: Path, manifest: dict) -> int:
    errors: list[str] = []
    schema = manifest.get("schema_version", 2)
    files_spec: list[dict] = manifest.get("files", [])
    if not files_spec:
        print("[check_flash_split_plan] ERROR: manifest 'files' list is empty", file=sys.stderr)
        return 1

    include_dirs = [repo_root / d for d in manifest.get("include_dirs", ["engines/qwen", "engines/qwen/hip", "engines/common"])]
    file_lines: dict[str, list[str]] = {}
    file_includes: dict[str, list[tuple[int, str]]] = {}
    total_actual_lines = 0
    total_quoted_includes = 0

    # 1. Verify every required split file exists, is non-empty, and satisfies any max_lines cap.
    for entry in files_spec:
        rel = entry.get("path")
        if not isinstance(rel, str):
            errors.append(f"[FILE_SCHEMA] invalid file entry: {entry}")
            continue
        full_path = (repo_root / rel).resolve()
        if not full_path.is_file():
            errors.append(f"[FILE_MISSING] required split file not found: {rel}")
            continue
        lines = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
        file_lines[rel] = lines
        actual_lines = len(lines)
        total_actual_lines += actual_lines
        if actual_lines == 0:
            errors.append(f"[FILE_EMPTY] {rel} is empty")
        max_lines = entry.get("max_lines")
        if isinstance(max_lines, int) and actual_lines > max_lines:
            errors.append(f"[MAX_LINES] {rel}: actual={actual_lines} exceeds structural cap max_lines={max_lines}")

        # 2. Verify every quoted #include exists in the file's parent or configured include_dirs.
        q_incs = scan_quoted_includes(lines)
        file_includes[rel] = q_incs
        total_quoted_includes += len(q_incs)
        search_roots = [full_path.parent, *include_dirs]
        for ln_no, inc in q_incs:
            if not any((root / inc).is_file() for root in search_roots):
                errors.append(f"[INCLUDE_MISSING] {rel}:{ln_no}: \"{inc}\" not found")

    # 3. Verify unity shim includes all parallel TUs and stays thin.
    unity_shim = manifest.get("unity_shim")
    parallel_tus: list[str] = manifest.get("parallel_tus", [])
    unity_max_lines = manifest.get("unity_shim_max_lines", 50)
    if unity_shim and unity_shim in file_includes:
        if len(file_lines[unity_shim]) > unity_max_lines:
            errors.append(
                f"[UNITY_SHIM_BLOAT] {unity_shim} has {len(file_lines[unity_shim])} lines (max {unity_max_lines})"
            )
        shim_targets = {inc for _, inc in file_includes[unity_shim]}
        for tu_rel in parallel_tus:
            tu_name = Path(tu_rel).name
            if tu_name not in shim_targets:
                errors.append(f"[UNITY_SHIM_MISSING_TU] {unity_shim} does not #include \"{tu_name}\"")
    elif unity_shim:
        errors.append(f"[UNITY_SHIM_MISSING] {unity_shim} not present in validated files")

    # 4. Verify device TU includes all required domain files and HIP router stays HIP-guarded.
    device_tu = manifest.get("device_tu")
    req_dev_incs: list[str] = manifest.get("required_device_tu_includes", [])
    if device_tu and device_tu in file_includes:
        dev_targets = {inc for _, inc in file_includes[device_tu]}
        for inc in req_dev_incs:
            if inc not in dev_targets:
                errors.append(f"[DEVICE_TU_MISSING_INC] {device_tu} does not #include \"{inc}\"")
        hip_guarded = scan_guarded_hip_includes(file_lines[device_tu])
        for hip_inc in manifest.get("hip_guarded_device_tu_includes", []):
            if hip_inc not in hip_guarded:
                errors.append(
                    f"[HIP_GUARD_MISSING] {device_tu}: \"{hip_inc}\" is not guarded by #ifdef STRATA_HIP_AMD"
                )
    elif device_tu:
        errors.append(f"[DEVICE_TU_MISSING] {device_tu} not present in validated files")

    # 5. Header-driven exact C ABI set equality against qwen_cabi.h (zero hardcoded symbol counts).
    cabi = manifest.get("cabi_contract", {})
    header_rel = cabi.get("header")
    runtime_rel = cabi.get("runtime_tu")
    expected_rt_decls = cabi.get("expected_runtime_decls", 0)
    extra_specs: list[dict] = cabi.get("extra_def_headers", [])

    header_syms: set[str] = set()
    rt_def_names: set[str] = set()
    extra_union: set[str] = set()
    rt_defs_count = 0
    rt_decls_count = 0

    if header_rel:
        header_path = (repo_root / header_rel).resolve()
        if not header_path.is_file():
            errors.append(f"[CABI_HEADER_MISSING] {header_rel} not found")
        else:
            parse_headers = load_cabi_parser()
            header_syms = set(parse_headers([header_path]))
            if not header_syms:
                errors.append(f"[CABI_HEADER_EMPTY] {header_rel}: parsed 0 symbols")

    if runtime_rel and runtime_rel in file_lines:
        rt_defs, rt_decls = scan_extern_c(file_lines[runtime_rel])
        rt_defs_count = len(rt_defs)
        rt_decls_count = len(rt_decls)
        rt_def_names = {nm for _, nm in rt_defs}
        if rt_defs_count != len(rt_def_names):
            dups = [nm for nm, c in Counter(nm for _, nm in rt_defs).items() if c > 1]
            errors.append(f"[CABI_RUNTIME_DUP] {runtime_rel}: duplicate extern \"C\" defs: {sorted(dups)}")
        if rt_decls_count != expected_rt_decls:
            errors.append(
                f"[CABI_RUNTIME_DECLS] {runtime_rel}: expected {expected_rt_decls} decls, found {rt_decls_count}"
            )
    elif runtime_rel:
        errors.append(f"[CABI_RUNTIME_MISSING] {runtime_rel} not present in validated files")

    for spec in extra_specs:
        erel = spec.get("path")
        if not isinstance(erel, str):
            errors.append(f"[CABI_EXTRA_SCHEMA] invalid extra_def_headers entry: {spec}")
            continue
        epath = (repo_root / erel).resolve()
        if not epath.is_file():
            errors.append(f"[CABI_EXTRA_MISSING] {erel} not found")
            continue
        edefs, _ = scan_extern_c(epath.read_text(encoding="utf-8", errors="replace").splitlines())
        enames = {nm for _, nm in edefs}
        if not enames:
            errors.append(f"[CABI_EXTRA_EMPTY] {erel}: found 0 extern \"C\" defs")
        overlap = extra_union & enames
        if overlap:
            errors.append(f"[CABI_EXTRA_OVERLAP] duplicate defs across extra headers: {sorted(overlap)}")
        extra_union |= enames

    # Confirm no other split file unexpectedly defines extern "C" symbols.
    for rel, lines in file_lines.items():
        if rel == runtime_rel:
            continue
        other_defs, other_decls = scan_extern_c(lines)
        if other_defs or other_decls:
            errors.append(
                f"[CABI_UNEXPECTED_EXTERN_C] {rel}: found {len(other_defs)} defs and {len(other_decls)} decls"
            )

    if header_syms and rt_def_names:
        overlap_rt_extra = rt_def_names & extra_union
        if overlap_rt_extra:
            errors.append(f"[CABI_OVERLAP] symbols defined in both runtime TU and extra header: {sorted(overlap_rt_extra)}")
        combined = rt_def_names | extra_union
        missing = sorted(header_syms - combined)
        extra = sorted(combined - header_syms)
        if missing:
            errors.append(f"[CABI_MISSING_DEFS] declared in {header_rel} but undefined: {missing}")
        if extra:
            errors.append(f"[CABI_EXTRA_DEFS] defined but undeclared in {header_rel}: {extra}")

    # 6. Structural dead-branch ratchet (no brittle line-number pins).
    actual_dead: list[tuple[str, int, str]] = []
    for rel, lines in file_lines.items():
        for ln_no, snip in scan_dead_branches(lines):
            actual_dead.append((rel, ln_no, snip))
            if DEAD_BRANCH_AND_RE.search(snip):
                errors.append(f"[DEAD_BRANCH_IF_FALSE_AND] {rel}:{ln_no}: forbidden `if (false && ...)` branch: {snip[:100]}")

    max_dead = manifest.get("max_dead_branches")
    if isinstance(max_dead, int) and len(actual_dead) > max_dead:
        errors.append(
            f"[DEAD_BRANCH_RATCHET] found {len(actual_dead)} dead branch(es), exceeds ceiling {max_dead}: "
            + ", ".join(f"{r}:{ln}" for r, ln, _ in actual_dead)
        )

    # 7. Layering ratchet: no new engines/common/ -> engines/{qwen,glimmer}/ inverted includes.
    inv_hits = scan_common_inverted_includes(repo_root)
    inv_policy = manifest.get("common_inverted_include_ratchet", {})
    max_inv = inv_policy.get("max_count")
    allowed_inv = {(item["file"], item["include"]) for item in inv_policy.get("allowed", [])}
    if isinstance(max_inv, int) and len(inv_hits) > max_inv:
        errors.append(
            f"[LAYERING_RATCHET] engines/common/ has {len(inv_hits)} inverted include(s) (max {max_inv})"
        )
    if allowed_inv:
        for rel, ln_no, inc in inv_hits:
            if (rel, inc) not in allowed_inv:
                errors.append(
                    f"[LAYERING_NEW_INVERTED_INCLUDE] {rel}:{ln_no} includes \"{inc}\" outside engines/common/"
                )

    print(
        f"[check_flash_split_plan] Mode: split-layout schema v{schema} ({len(file_lines)}/{len(files_spec)} files, "
        f"{total_actual_lines} lines)"
    )
    print(f"[check_flash_split_plan] Quoted #includes verified: {total_quoted_includes}")
    print(
        f"[check_flash_split_plan] Parallel TUs ({len(parallel_tus)}): "
        + ", ".join(Path(p).name for p in parallel_tus)
    )
    print(
        f"[check_flash_split_plan] extern \"C\": runtime={rt_defs_count} defs ({rt_decls_count} decls), "
        f"extra={len(extra_union)} unique defs, header={len(header_syms)} declared (EXACT MATCH)"
    )
    print(
        f"[check_flash_split_plan] Dead-branch ratchet: {len(actual_dead)} found"
        + (f" <= {max_dead} max" if isinstance(max_dead, int) else "")
    )
    print(
        f"[check_flash_split_plan] Common layering ratchet: {len(inv_hits)} inverted include(s)"
        + (f" <= {max_inv} max" if isinstance(max_inv, int) else "")
    )

    if errors:
        print(f"[check_flash_split_plan] FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    print("[check_flash_split_plan] PASS (0 violations)")
    return 0


def verify(doc_path: Path, source_override: Path | None) -> int:
    manifest = load_manifest(doc_path)
    repo_root = doc_path.resolve().parent.parent
    schema = manifest.get("schema_version", 1)

    if source_override is not None:
        if schema in (2, 3):
            legacy = manifest.get("legacy_monolith")
            if not isinstance(legacy, dict):
                raise ValueError(f"Manifest schema_version={schema} has no 'legacy_monolith' block for --source mode")
            return verify_legacy_monolith(repo_root, legacy, source_override)
        return verify_legacy_monolith(repo_root, manifest, source_override)

    if schema in (2, 3):
        return verify_split_layout(repo_root, manifest)
    if schema == 1:
        return verify_legacy_monolith(repo_root, manifest, None)
    raise ValueError(f"Unsupported split-plan schema_version={schema!r}")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--doc",
        type=Path,
        default=repo_root / "docs" / "ARCHITECTURE.md",
        help="Path to ARCHITECTURE.md containing the JSON split plan block",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional override path to legacy monolithic strata_qwen38_flash.cu (runs schema v1 checks)",
    )
    args = parser.parse_args()
    try:
        return verify(args.doc, args.source)
    except (OSError, ValueError, ImportError, json.JSONDecodeError) as exc:
        print(f"[check_flash_split_plan] FATAL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
