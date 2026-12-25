#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""
Offline Weitzman Pandora's Box per-pass halt_eps[t] calibrator for NeuTR Strata LoopPack.

Calibrates opt-in per-pass halt thresholds `halt_eps[2..7]` (corresponding to 0-based
pass_idx 1..6; Pass-1 / pass_idx=0 is strictly invariant at 0.0) using precedence-constrained
sequential Weitzman backward dynamic programming on a frozen calibration trajectory (.npz)
and per-pass marginal latency JSON.

Supported reward objectives (--objective):
  - kl     : R_t = delta_kl(p_{t+1} || p_t)
  - top1   : R_t = 1[argmax(p_{t+1}) != argmax(p_t)]
  - hybrid : R_t = delta_kl(p_{t+1} || p_t) + gamma * 1[argmax(p_{t+1}) != argmax(p_t)]

Example:
  python3 tools/calibrate_weitzman_halt_eps.py \
    --train-npz train_500.npz \
    --latency-json gb10_latency_c_t.json \
    --objective hybrid --gamma 0.5 --bellman-mode expected \
    --min-T 3 --target-kl 0.030 --emit-env
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def pava_weighted(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Density-weighted Pool Adjacent Violators Algorithm (non-decreasing projection)."""
    blocks: list[list[float]] = [[float(y[i]), float(w[i]), 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            tw = blocks[i][1] + blocks[i + 1][1]
            ty = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / max(tw, 1e-18)
            blocks[i] = [ty, tw, blocks[i][2] + blocks[i + 1][2]]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = np.empty(len(y), dtype=np.float64)
    idx = 0
    for val, _, cnt in blocks:
        c = int(cnt)
        out[idx : idx + c] = val
        idx += c
    return out


def build_reward_matrix(data: dict[str, np.ndarray], objective: str, gamma: float) -> np.ndarray:
    """Construct (N, 7) marginal reward matrix R_{t -> t+1} for t=1..7."""
    if objective == "kl":
        return data["delta_kl"].astype(np.float64)
    top1_flip = (data["top1_tok"][:, 1:] != data["top1_tok"][:, :-1]).astype(np.float64)
    if objective == "top1":
        return top1_flip
    if objective == "hybrid":
        return data["delta_kl"].astype(np.float64) + float(gamma) * top1_flip
    raise ValueError(f"Unsupported objective: {objective}")


class WeitzmanBackwardDP:
    """Precedence-constrained sequential Weitzman backward-DP over pass velocity v_core."""

    def __init__(
        self,
        v_core: np.ndarray,
        c_t: dict[int, float],
        bandwidth_mult: float = 0.5,
        n_grid: int = 2401,
        v_max: float = 1.2,
    ) -> None:
        self.v = v_core.astype(np.float64)
        self.c_t = c_t
        self.vg = np.linspace(0.0, v_max, n_grid)
        self.W_nw: dict[int, np.ndarray] = {}
        self.dens_nw: dict[int, np.ndarray] = {}
        for t in range(2, 8):
            x = self.v[:, t - 1]
            h = max(bandwidth_mult * float(np.std(x)), 1e-4)
            k = np.exp(-0.5 * ((self.vg[:, None] - x[None, :]) / h) ** 2)
            dens = k.sum(axis=1)
            self.dens_nw[t] = dens
            self.W_nw[t] = k / (dens[:, None] + 1e-12)

    def solve(self, lam: float, reward_mat: np.ndarray, bellman_mode: str = "expected") -> list[float]:
        """Return 6-float halt_eps[T=2..7] for Lagrange multiplier lam > 0."""
        n_samples = len(self.v)
        w_next = np.zeros(n_samples, dtype=np.float64)
        eps: dict[int, float] = {}
        for t in range(7, 1, -1):
            rhs = lam * self.c_t[t]
            target = reward_mat[:, t - 1] + w_next
            f_mono = pava_weighted(self.W_nw[t] @ target, self.dens_nw[t] + 1e-12)
            if f_mono[0] >= rhs:
                e = 0.0
            elif f_mono[-1] <= rhs:
                e = 10.0
            else:
                e = float(np.interp(rhs, f_mono, self.vg))
            eps[t] = e
            x = self.v[:, t - 1]
            if bellman_mode == "expected":
                w_next = np.maximum(0.0, np.interp(x, self.vg, f_mono) - rhs)
            elif bellman_mode == "sample_pos":
                w_next = np.where(x >= e, np.maximum(0.0, target - rhs), 0.0)
            else:
                raise ValueError(f"Unsupported bellman_mode: {bellman_mode}")
        return [eps[t] for t in range(2, 8)]


def evaluate_schedule(
    data: dict[str, np.ndarray],
    lat_T: np.ndarray,
    eps_2_to_7: list[float],
    min_T: int,
) -> dict[str, Any]:
    v = data["v_core"].astype(np.float64)
    n_samples = len(v)
    T_used = np.full(n_samples, 8, dtype=np.int32)
    eff_eps = [float(x) for x in eps_2_to_7]
    for t in range(2, min_T):
        eff_eps[t - 2] = 0.0
    for t in range(min_T, 8):
        e = eff_eps[t - 2]
        if e > 0.0:
            T_used[(T_used == 8) & (v[:, t - 1] < e)] = t
    idx = np.arange(n_samples)
    kl = data["kl_to_t8"][idx, T_used - 1].astype(np.float64)
    top1 = data["top1_match_t8"][idx, T_used - 1].astype(np.float64)
    ms = lat_T[T_used - 1]
    return {
        "mean_T": float(T_used.mean()),
        "std_T": float(T_used.std(ddof=1)),
        "mean_ms": float(ms.mean()),
        "mean_kl_to_t8": float(kl.mean()),
        "mean_top1_match_t8": float(top1.mean()),
        "eps_2_to_7": eff_eps,
    }


def load_latency(latency_json: Path | None) -> tuple[np.ndarray, dict[int, float]]:
    if latency_json is None:
        # Uniform unit marginal pass cost fallback
        lat_T = np.arange(1, 9, dtype=np.float64)
        c_t = {t: 1.0 for t in range(1, 8)}
        return lat_T, c_t
    raw = json.loads(latency_json.read_text())
    lat_T = np.array([float(raw["latency_by_T"][str(t)]["median_ms_per_tok"]) for t in range(1, 9)], dtype=np.float64)
    c_t = {t: float(raw["marginal_ms_per_extra_pass"][f"{t}_to_{t+1}"]) for t in range(1, 8)}
    return lat_T, c_t


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate Weitzman per-pass halt_eps[2..7] for NeuTR LoopPack.")
    p.add_argument("--train-npz", type=Path, required=True, help="Calibration trajectory .npz (v_core, delta_kl, kl_to_t8, top1_tok, top1_match_t8)")
    p.add_argument("--eval-npz", type=Path, default=None, help="Optional disjoint held-out evaluation .npz")
    p.add_argument("--latency-json", type=Path, default=None, help="Optional per-pass latency JSON (gb10_latency_c_t.json)")
    p.add_argument("--objective", choices=["kl", "top1", "hybrid"], default="hybrid", help="Backward-DP reward objective")
    p.add_argument("--gamma", type=float, default=0.5, help="Weight on 1[top-1 flip] when --objective=hybrid")
    p.add_argument("--bellman-mode", choices=["expected", "sample_pos"], default="expected", help="Bellman continuation update mode")
    p.add_argument("--min-T", type=int, default=3, choices=[2, 3, 4, 5, 6, 7], help="Earliest allowed halt pass (production CUDA graph floor = 3)")
    p.add_argument("--target-kl", type=float, default=None, help="Select minimum-T schedule with train kl_to_t8 <= target-kl")
    p.add_argument("--target-top1", type=float, default=None, help="Select minimum-T schedule with train top1_match_t8 >= target-top1")
    p.add_argument("--vel-scale-json", type=Path, default=None, help="Optional JSON mapping pass '2'..'7' -> live/offline velocity scale ratio")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path")
    p.add_argument("--emit-env", action="store_true", help="Print shell export line for NEUTR_WEITZMAN_HALT_EPS=1 and NEUTR_WEITZMAN_HALT_EPS_VEC")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.target_kl is None and args.target_top1 is None:
        args.target_kl = 0.030

    tr_npz = np.load(args.train_npz)
    tr = {k: tr_npz[k] for k in tr_npz.files}
    ev = None
    if args.eval_npz is not None:
        ev_npz = np.load(args.eval_npz)
        ev = {k: ev_npz[k] for k in ev_npz.files}

    lat_T, c_t = load_latency(args.latency_json)
    reward_mat = build_reward_matrix(tr, args.objective, args.gamma)
    dp = WeitzmanBackwardDP(tr["v_core"], c_t)

    lam_grid = np.unique(
        np.concatenate(
            [
                np.geomspace(1e-5, 0.003, 60),
                np.linspace(0.003, 0.015, 120),
                np.linspace(0.015, 0.045, 60),
                np.geomspace(0.045, 0.50, 50),
            ]
        )
    )

    candidates: list[dict[str, Any]] = []
    for lam in lam_grid:
        eps_vec = dp.solve(float(lam), reward_mat, bellman_mode=args.bellman_mode)
        tr_m = evaluate_schedule(tr, lat_T, eps_vec, args.min_T)
        candidates.append({"lambda": float(lam), "train": tr_m})

    feasible = candidates
    if args.target_kl is not None:
        feasible = [c for c in feasible if c["train"]["mean_kl_to_t8"] <= args.target_kl + 1e-12]
    if args.target_top1 is not None:
        feasible = [c for c in feasible if c["train"]["mean_top1_match_t8"] >= args.target_top1 - 1e-12]
    if not feasible:
        print("ERROR: No feasible schedule satisfies the requested train constraints.", file=sys.stderr)
        return 1

    best = min(feasible, key=lambda c: (c["train"]["mean_T"], c["train"]["mean_kl_to_t8"]))
    eps_6 = list(best["train"]["eps_2_to_7"])

    # Optional live-vs-offline d_tok_vel rescaling (keeps 0.0 and sentinel 10.0 untouched)
    eps_live_6 = list(eps_6)
    if args.vel_scale_json is not None:
        ratios = json.loads(args.vel_scale_json.read_text())
        for i, t in enumerate(range(2, 8)):
            v = eps_live_6[i]
            if 0.0 < v < 9.9 and str(t) in ratios:
                eps_live_6[i] = float(v) * float(ratios[str(t)])

    out: dict[str, Any] = {
        "objective": args.objective,
        "gamma": args.gamma if args.objective == "hybrid" else 0.0,
        "bellman_mode": args.bellman_mode,
        "min_T": args.min_T,
        "target_kl": args.target_kl,
        "target_top1": args.target_top1,
        "lambda": best["lambda"],
        "eps_2_to_7": eps_6,
        "eps_2_to_7_live_scaled": eps_live_6,
        "eps_0_to_7": [0.0] + eps_live_6 + [0.0],
        "train_metrics": best["train"],
    }
    if ev is not None:
        out["eval_metrics"] = evaluate_schedule(ev, lat_T, eps_6, args.min_T)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")

    if args.emit_env:
        vec_str = ",".join(f"{x:.6f}" for x in eps_live_6)
        print(f"NEUTR_WEITZMAN_HALT_EPS=1 NEUTR_WEITZMAN_HALT_EPS_VEC={vec_str}")
    else:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
