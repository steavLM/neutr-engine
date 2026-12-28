#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Repository hygiene, license, SPDX, path, slang, link, and secret gate for NeuTR Engine."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import sys
from pathlib import Path

REQUIRED_ROOT_FILES = (
    "LICENSE",
    "COMMERCIAL_LICENSE.md",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "SECURITY.md",
    "README.md",
    ".gitignore",
)

IGNORED_DIRS = {".git", ".zig-cache", "zig-out", "__pycache__", ".venv", "venv"}
IGNORED_REL_DIRS = {"cartridges/build"}

FORBIDDEN_FILE_GLOBS = (
    "*.so",
    "*.so.*",
    "*.o",
    "*.a",
    "*.ptx",
    "*.cubin",
    "*.pyc",
    "*.safetensors",
    "*.gguf",
    "*.bin",
    "*.pem",
    "*.key",
    ".env",
    ".env.*",
)

SPDX_REQUIRED_EXTS = {".cu", ".cuh", ".h", ".zig", ".sh", ".py", ".lean"}

# Construct sensitive regexes dynamically so this script never embeds literal markers.
PRIVATE_KEY_RE = re.compile(r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE\s+KEY-----")
TOKEN_RE = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|"
    r"sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b"
)
PERSONAL_PATH_RE = re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+/")
HOST_SCRATCH_PATH_RE = re.compile(r"(?:/root/|/workspace/)")
PROFANITY_RE = re.compile(
    r"\b(?:"
    + "fu" + "ck|"
    + "sh" + "it|"
    + "da" + "mn|"
    + "cr" + "ap|"
    + "w" + "tf|"
    + "bi" + "tch|"
    + "ass" + "hole|"
    + "bas" + "tard"
    + r")\w*\b",
    re.IGNORECASE,
)
DC_ARCH_RE = re.compile(
    r"\b(?:gfx(?:942|90a)|sm_(?:90|100|103)a?)\b",
    re.IGNORECASE,
)
DOC_PLACEHOLDER_RE = re.compile(r"\[verify\]", re.IGNORECASE)
COPYLEFT_SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*(?:[AL]?GPL)", re.IGNORECASE)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]"
)

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")

# Files that legitimately reference their own documentation of banned patterns or container mount roots.
PATH_CHECK_ALLOWLIST = {
    "Dockerfile",
    "AGENTS.md",
    "tools/check_repo_hygiene.py",
}

DC_ARCH_CHECK_ALLOWLIST = {
    "AGENTS.md",
    "engines/qwen/CMakeLists.txt",
    "tools/check_repo_hygiene.py",
}

CERTIFIED_SPLINE_SHA256 = {
    "splines/frozen_splines-003.npz": "f9232f8e10739b63a675bb3b8db58fae0c83f0c1ed9a2b2d2049cbb5a93ac525",
    "splines/frozen_splines-hybrid.npz": "6264770ac0cbecc373fc05508036a21769e3f63f0cba93b32dfdebf855c9fe24",
    "splines/frozen_splines-hybrid27.npz": "681095adf9b75a87ab81c3e5d0f32b2be85556fe2998974781d9c4f2ee374aee",
    "splines/frozen_splines-vision.npz": "4036dbe22a83af79e6f5b116691af571d628244b0b3048d9ed797c39f9cef3c3",
}

# Technical report media under docs/papers/ contain binary NUL bytes and are
# strictly SHA-256 pinned like splines (new or rebuilt PDFs fail until pinned).
CERTIFIED_PAPER_MEDIA_SHA256 = {
    "docs/papers/neutr-engine/NeuTR-Engine-report.pdf": "123234fb6133bb2b7077b7c0cc9d279f6792316af0cbebc5aa8a1b3407046f27",
    "docs/papers/neutr-single-graph/NeuTR-arxiv.pdf": "b91ed015525ba27592cc027b3b850804db98adfe8b496af6e34ffd7752ed4357",
    "docs/papers/neutr-single-graph/arxiv/figures/fig1_architecture.pdf": "ccaa1978390d6a385c495adf6652e8030a8672661be6ea22f40c14dfd35d503e",
    "docs/papers/neutr-single-graph/arxiv/figures/fig2_census_and_fp16.pdf": "e3a4529ccbfc95ba006cbfef9d998454da0bef0ad3af882c8e2ff380b50b167c",
    "docs/papers/neutr-single-graph/arxiv/figures/fig3_fastpath_prefill.pdf": "5243b25414849d8b58c124dc00f157ab7c86e5ab153dbe60eed855c06e7fcd06",
    "docs/papers/neutr-single-graph/arxiv/figures/fig4_27b_ondevice.pdf": "1edc5326e33e300d768b354c6615467a0516ad94538cf1396f062e3d25eb65da",
    "docs/papers/neutr-single-graph/arxiv/figures/fig5_verification_stack.pdf": "a750404f4ddc02b2561bfa7c0b1aa7230afaa78eb4c9bf0d2250206d9e926cbf",
    "docs/papers/neutr-single-graph/figures/fig1_architecture.png": "4949e95aba393bdb9cb766cee0871f1c135a6c01e30f3b0093c4db4b05d94dbd",
    "docs/papers/neutr-single-graph/figures/fig2_census_and_fp16.png": "67896d47ead144136c782a34fa882aa730b1b6bbf6c4a101115eb18d6403895a",
    "docs/papers/neutr-single-graph/figures/fig3_fastpath_prefill.png": "d458dae36d4b9a2392b5bc7b005e33acc823544ccb1c309547c407524fc68fb6",
    "docs/papers/neutr-single-graph/figures/fig4_27b_ondevice.png": "2b14027581109e125ce9d171a853e365dbd47ffa8b06340caeb1ae8a05fcf484",
    "docs/papers/neutr-single-graph/figures/fig5_verification_stack.png": "59924162de2362183463f8caeb7a1b7bbfe61c982e014917b58e2478341ce318",
    "docs/papers/non-evicting-kv-and-halting/arxiv/figures/fig1_kv_and_halting.png": "b901b6c9088aa2c90e55a8d32c7ad0e0483b474e206d55fce8cf5be76e20d871",
    "docs/papers/non-evicting-kv-and-halting/arxiv/figures/fig2_fisher_and_calibration.png": "4de08b4c113bd49d5a6faf189497667899b54348c57c2a24409122fba4be5ec2",
    "docs/papers/non-evicting-kv-and-halting/figures/fig1_kv_and_halting.png": "b901b6c9088aa2c90e55a8d32c7ad0e0483b474e206d55fce8cf5be76e20d871",
    "docs/papers/non-evicting-kv-and-halting/figures/fig2_fisher_and_calibration.png": "4de08b4c113bd49d5a6faf189497667899b54348c57c2a24409122fba4be5ec2",
    "docs/papers/non-evicting-kv-and-halting/non-evicting-kv-and-halting.pdf": "e4f220db527a89342a4152c849fce77226e02e7ee756cf2328470cab9a416c89",
    "docs/papers/provenance-attention/arxiv/figures/fig1_provenance.png": "072bd3ec4e5ba97f9fa74b8100820f1d665258bee7792714db62999ad6ad42fd",
    "docs/papers/provenance-attention/figures/fig1_provenance.png": "072bd3ec4e5ba97f9fa74b8100820f1d665258bee7792714db62999ad6ad42fd",
    "docs/papers/provenance-attention/provenance-attention.pdf": "d913a4cf81da8bddf438ea80ab587e307de1a480d14f9c7a928cdd3841e913e6",
    "docs/papers/sperling-deferred-kv/arxiv/figures/fig1_sperling.png": "2060ac8273ff6960634d6180ffe9f3d9fff94a83bbed91e53e74c26119e31577",
    "docs/papers/sperling-deferred-kv/figures/fig1_sperling.png": "2060ac8273ff6960634d6180ffe9f3d9fff94a83bbed91e53e74c26119e31577",
    "docs/papers/sperling-deferred-kv/sperling-deferred-kv.pdf": "2c48be9587d76167e033c658e26a6ce29ac752ab45c67e4de7921438d6819cad",
}


def is_compiled_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
        return magic in (
            b"\x7fELF",
            b"\xfe\xed\xfa\xce",
            b"\xfe\xed\xfa\xcf",
            b"\xce\xfa\xed\xfe",
            b"\xcf\xfa\xed\xfe",
        )
    except OSError:
        return False


def check_markdown_links(root: Path, full: Path, rel: str, lines: list[str]) -> list[str]:
    errs: list[str] = []
    in_fence = False
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in MD_LINK_RE.finditer(line):
            target = m.group(1).strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:", "file://")):
                continue
            target_no_frag = target.split("#", 1)[0].split("?", 1)[0]
            if not target_no_frag:
                continue
            resolved = (full.parent / target_no_frag).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                errs.append(f"[DOC_LINK_OUTSIDE_REPO] {rel}:{idx} -> {target!r}")
                continue
            if not resolved.exists():
                errs.append(f"[DOC_LINK_BROKEN] {rel}:{idx} -> {target!r}")
    return errs


def scan_repo(root: Path) -> list[str]:
    violations: list[str] = []
    if not root.is_dir():
        return [f"[FATAL] Root directory does not exist: {root}"]

    for req in REQUIRED_ROOT_FILES:
        p = root / req
        if not p.is_file() or p.stat().st_size == 0:
            violations.append(f"[ROOT_DOC] Missing or empty required file: {req}")

    lic = root / "LICENSE"
    if lic.is_file() and "PolyForm Noncommercial License 1.0.0" not in lic.read_text(encoding="utf-8", errors="replace"):
        violations.append("[LICENSE] LICENSE must contain PolyForm Noncommercial License 1.0.0")

    comm = root / "COMMERCIAL_LICENSE.md"
    if comm.is_file() and "nicholas@steav.io" not in comm.read_text(encoding="utf-8", errors="replace"):
        violations.append("[COMMERCIAL_LICENSE] Missing nicholas@steav.io commercial contact")

    readme = root / "README.md"
    if readme.is_file():
        rm_txt = readme.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\bopen[\s-]source\b", rm_txt, re.IGNORECASE):
            violations.append("[README] Use 'Source-Available' rather than 'Open Source' in README.md")

    for spline_rel, expected_sha in sorted(CERTIFIED_SPLINE_SHA256.items()):
        sp = root / spline_rel
        if not sp.is_file():
            violations.append(f"[SPLINE_MISSING] Required certified spline file missing: {spline_rel}")
        else:
            actual_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                violations.append(
                    f"[SPLINE_SHA256] {spline_rel} sha256={actual_sha} != expected={expected_sha}"
                )

    for media_rel, expected_sha in sorted(CERTIFIED_PAPER_MEDIA_SHA256.items()):
        mp = root / media_rel
        if not mp.is_file():
            violations.append(f"[PAPER_MEDIA_MISSING] Required certified paper media missing: {media_rel}")
        else:
            actual_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                violations.append(
                    f"[PAPER_MEDIA_SHA256] {media_rel} sha256={actual_sha} != expected={expected_sha}"
                )

    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        cur_rel = Path(dirpath).relative_to(root).as_posix()
        next_dirs = []
        for d in sorted(dirnames):
            if d in IGNORED_DIRS:
                continue
            d_rel = d if cur_rel == "." else f"{cur_rel}/{d}"
            if d_rel in IGNORED_REL_DIRS:
                continue
            next_dirs.append(d)
        dirnames[:] = next_dirs
        for fn in sorted(filenames):
            if fn == ".git":
                continue
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            scanned += 1

            fn_l = fn.lower()
            for pat in FORBIDDEN_FILE_GLOBS:
                if fnmatch.fnmatch(fn_l, pat.lower()):
                    violations.append(f"[FORBIDDEN_FILE] {rel} matched {pat}")
                    break

            if is_compiled_binary(full):
                violations.append(f"[FORBIDDEN_BINARY] Compiled executable found: {rel}")
                continue

            try:
                raw = full.read_bytes()
            except OSError as exc:
                violations.append(f"[READ_ERROR] {rel}: {exc}")
                continue

            if b"\x00" in raw:
                expected_sha = CERTIFIED_SPLINE_SHA256.get(rel)
                if expected_sha is not None and hashlib.sha256(raw).hexdigest() == expected_sha:
                    continue
                paper_sha = CERTIFIED_PAPER_MEDIA_SHA256.get(rel)
                if paper_sha is not None and hashlib.sha256(raw).hexdigest() == paper_sha:
                    latin = raw.decode("latin-1")
                    if PRIVATE_KEY_RE.search(latin):
                        violations.append(f"[SECRET:private_key] {rel}")
                    if TOKEN_RE.search(latin):
                        violations.append(f"[SECRET:token] {rel}")
                    if PERSONAL_PATH_RE.search(latin):
                        violations.append(f"[HYGIENE:personal_path] {rel}")
                    continue
                if rel.startswith("docs/papers/"):
                    violations.append(f"[BINARY_NUL] {rel}: paper media must be pinned in CERTIFIED_PAPER_MEDIA_SHA256")
                    continue
                violations.append(f"[BINARY_NUL] Unexpected NUL bytes in: {rel}")
                continue

            text = raw.decode("utf-8", errors="replace")
            lines = text.splitlines()

            for idx, line in enumerate(lines, 1):
                if PRIVATE_KEY_RE.search(line):
                    violations.append(f"[SECRET:private_key] {rel}:{idx}")
                if TOKEN_RE.search(line):
                    violations.append(f"[SECRET:token] {rel}:{idx}")
                if PERSONAL_PATH_RE.search(line):
                    # Dockerfile sets WORKDIR /home/neutr for the container's system user.
                    if not (rel == "Dockerfile" and "/home/neutr" in line):
                        violations.append(f"[HYGIENE:personal_path] {rel}:{idx} -> {line.strip()[:120]}")
                if rel not in PATH_CHECK_ALLOWLIST:
                    if HOST_SCRATCH_PATH_RE.search(line):
                        violations.append(f"[HYGIENE:host_path] {rel}:{idx} -> {line.strip()[:120]}")
                if PROFANITY_RE.search(line):
                    violations.append(f"[HYGIENE:profanity] {rel}:{idx} -> {line.strip()[:120]}")
                if rel not in DC_ARCH_CHECK_ALLOWLIST and DC_ARCH_RE.search(line):
                    violations.append(f"[HYGIENE:datacenter_arch] {rel}:{idx} -> {line.strip()[:120]}")
                if rel.startswith("docs/") and rel.endswith(".md") and DOC_PLACEHOLDER_RE.search(line):
                    violations.append(f"[DOCS:placeholder] {rel}:{idx} -> {line.strip()[:120]}")
                if COPYLEFT_SPDX_RE.search(line):
                    violations.append(f"[LICENSE:copyleft_spdx] {rel}:{idx} -> {line.strip()[:120]}")
                if EMOJI_RE.search(line):
                    violations.append(f"[STYLE:emoji] {rel}:{idx}")
                    break
                for m in re.finditer(r"[\w.+-]+@steav\.io\b", line, re.IGNORECASE):
                    if m.group(0).lower() != "nicholas@steav.io":
                        violations.append(f"[HYGIENE:email] {rel}:{idx} unexpected contact {m.group(0)!r}")

            ext = full.suffix.lower()
            if ext == ".md":
                violations.extend(check_markdown_links(root, full, rel, lines))
            if ext in SPDX_REQUIRED_EXTS:
                head = "\n".join(lines[:6])
                expected = "SPDX-License-Identifier: MIT" if rel == "engines/common/ggml_iq_tables.h" else "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0"
                if expected not in head:
                    violations.append(f"[SPDX] {rel} missing '{expected}' in lines 1-6")

    if scanned == 0:
        violations.append("[FATAL] Zero files scanned")

    print(f"[check_repo_hygiene] Scanned {scanned} files under {root}")
    return violations


def main() -> int:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    violations = scan_repo(target)
    if violations:
        print(f"[check_repo_hygiene] FAILED with {len(violations)} violation(s):", file=sys.stderr)
        for v in violations[:200]:
            print(f"  {v}", file=sys.stderr)
        return 1
    print("[check_repo_hygiene] PASS (0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
