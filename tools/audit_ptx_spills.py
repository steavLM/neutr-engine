#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CUDA PTX/SASS register-spill hygiene auditor for NeuTR Strata.

Parses `cuobjdump --dump-resource-usage <lib.so>` to audit register usage,
stack frame bytes, and local memory bytes across every compiled kernel.

Modes:
  (default)               Print summary & top spilling kernels (exit 0)
  --strict                Fail (exit 1) if ANY kernel has stack > 0 or local > 0
  --hot-only              With --strict, fail if any hot inference/MoE/GDN/NVFP4 kernel spills
  --ratchet <base.json>   Fail (exit 1) if any kernel regresses above baseline OR any NEW kernel spills > 0B
  --write-baseline <out>  Write current spill baseline JSON for CI ratcheting
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HOT_PATTERNS = (
    "nvfp4", "p6", "p5", "exact_logprob",
    "dream_", "shexp", "moe_", "gdn_", "qsa_", "gemv", "gemm", "rmsnorm",
    "swiglu", "rope", "softmax", "lm_head", "w2_", "dflash", "df2_",
)

def demangle(name: str) -> str:
    if not name.startswith("_Z"):
        return name
    cf = shutil.which("c++filt")
    if not cf:
        return name
    try:
        out = subprocess.check_output([cf, name], text=True, timeout=5).strip()
        return out or name
    except Exception:
        return name

def parse_cuobjdump(so_path: str, cuobjdump_bin: str):
    out = subprocess.check_output(
        [cuobjdump_bin, "--dump-resource-usage", so_path],
        stderr=subprocess.STDOUT,
        text=True,
    )
    kernels = {}
    cur = None
    for ln in out.splitlines():
        m = re.match(r"\s*Function\s+(.+?):", ln)
        if m:
            cur = m.group(1).strip()
            kernels.setdefault(cur, {"reg": 0, "stack": 0, "local": 0, "smem": 0})
            continue
        if cur and ("REG:" in ln or "STACK:" in ln or "LOCAL:" in ln or "SHARED:" in ln):
            def grab(key):
                mm = re.search(rf"{key}:(\d+)", ln)
                return int(mm.group(1)) if mm else 0
            k = kernels[cur]
            k["reg"] = max(k["reg"], grab("REG"))
            k["stack"] = max(k["stack"], grab("STACK"))
            k["local"] = max(k["local"], grab("LOCAL"))
            k["smem"] = max(k["smem"], grab("SHARED"))
    return kernels

def is_hot(fn: str) -> bool:
    low = fn.lower()
    return any(p in low for p in HOT_PATTERNS)

def main():
    ap = argparse.ArgumentParser(description="Audit CUDA kernel stack/lmem spills in NeuTR Strata")
    ap.add_argument("target", help="Path to libstrata_*.so")
    ap.add_argument("--cuobjdump", default="/usr/local/cuda/bin/cuobjdump")
    ap.add_argument("--strict", action="store_true", help="Fail if any kernel has stack>0 or local>0")
    ap.add_argument("--hot-only", action="store_true", help="Scope --strict to hot inference kernels")
    ap.add_argument("--ratchet", default="", help="Baseline JSON file; fail on any spill regression or new spilling kernel")
    ap.add_argument("--write-baseline", default="", help="Write baseline JSON")
    ap.add_argument("--top", type=int, default=20, help="Show top N spilling kernels")
    args = ap.parse_args()

    cuobj = args.cuobjdump if os.path.isfile(args.cuobjdump) else (shutil.which("cuobjdump") or args.cuobjdump)
    kernels = parse_cuobjdump(args.target, cuobj)
    spilling = {k: v for k, v in kernels.items() if (v["stack"] > 0 or v["local"] > 0)}
    max_spill = max((v["stack"] + v["local"] for v in spilling.values()), default=0)

    print(f"[audit-ptx] audited={len(kernels)} spilling={len(spilling)} max_lmem_stack={max_spill}B target={args.target}")
    ranked = sorted(spilling.items(), key=lambda kv: (kv[1]["stack"] + kv[1]["local"], kv[1]["reg"]), reverse=True)
    for fn, v in ranked[: args.top]:
        tag = "HOT " if is_hot(fn) else "COLD"
        short = demangle(fn).split("(")[0]
        print(f"  [{tag}] stack={v['stack']:5d}B local={v['local']:5d}B reg={v['reg']:3d}  {short[:90]}")

    if args.write_baseline:
        payload = {
            "total_kernels": len(kernels),
            "spilling_count": len(spilling),
            "max_spill_bytes": max_spill,
            "spilling": {k: {"stack": v["stack"], "local": v["local"], "reg": v["reg"]} for k, v in sorted(spilling.items())},
        }
        with open(args.write_baseline, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        print(f"[audit-ptx] wrote baseline -> {args.write_baseline}")

    if args.ratchet:
        base = json.load(open(args.ratchet))
        base_map = base.get("spilling", {})
        regressions = []
        improvements = []
        for fn, v in spilling.items():
            cur_b = v["stack"] + v["local"]
            if fn not in base_map:
                regressions.append((fn, 0, cur_b, "NEW_SPILL"))
            else:
                prev_b = base_map[fn]["stack"] + base_map[fn]["local"]
                if cur_b > prev_b:
                    regressions.append((fn, prev_b, cur_b, "GREW"))
        for fn, bv in base_map.items():
            prev_b = bv["stack"] + bv["local"]
            cur_v = spilling.get(fn)
            cur_b = (cur_v["stack"] + cur_v["local"]) if cur_v else 0
            if cur_b < prev_b:
                improvements.append((fn, prev_b, cur_b))
        if improvements:
            print(f"[audit-ptx] IMPROVEMENTS: {len(improvements)} kernel(s) reduced/eliminated spills!")
        if regressions:
            print(f"[audit-ptx] FAIL: {len(regressions)} spill regression(s) vs {args.ratchet}:", file=sys.stderr)
            for fn, prev_b, cur_b, kind in regressions[:25]:
                print(f"  [{kind}] {prev_b}B -> {cur_b}B  {demangle(fn).split('(')[0]}", file=sys.stderr)
            return 1
        print(f"[audit-ptx] RATCHET PASS (0 regressions, {len(improvements)} improved vs {args.ratchet})")
        return 0

    if args.strict:
        offenders = [(fn, v) for fn, v in ranked if (not args.hot_only or is_hot(fn))]
        if offenders:
            print(f"[audit-ptx] STRICT FAIL: {len(offenders)} spilling kernel(s) found!", file=sys.stderr)
            return 1
        print("[audit-ptx] STRICT PASS (0B spills!)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
