"""Gate risk-coverage / false-accept evaluation (paper metric).

Sweeps topology x beta x (optional) policy. For each cell:
  - oracle: MF max error vs micro ensemble (> 5x noise => 'should refuse')
  - gate: CommutationDetector / commutation_residual
  - outcomes: true_accept, false_accept, true_refuse, false_refuse

Also builds a risk-coverage style curve by sweeping detector threshold.

Usage:
    python gate_risk_coverage.py
    python gate_risk_coverage.py --fast
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from model_network import (
    commutation_residual,
    meanfield_run,
    network_micro_run,
)

OUT_JSON = Path(__file__).with_name("RESULTS_GATE_RISK_COVERAGE.json")
OUT_TXT = Path(__file__).with_name("RESULTS_GATE_RISK_COVERAGE.txt")


def _cfg(fast: bool) -> dict:
    if fast:
        return dict(
            n_truth=10_000,
            truth_seeds=list(range(1000, 1003)),
            n_probe=5_000,
            n_probe_seeds=3,
            t_steps=40,
            betas=[0.0, 0.5, 0.75, 1.0],
            topologies=("random", "ring"),
            thresholds=[1.0, 2.0, 3.0, 5.0, 8.0, 12.0],
        )
    return dict(
        n_truth=50_000,
        truth_seeds=list(range(1000, 1008)),
        n_probe=20_000,
        n_probe_seeds=5,
        t_steps=40,
        betas=[0.0, 0.25, 0.5, 0.75, 1.0],
        topologies=("random", "ring"),
        thresholds=[1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0],
    )


def oracle_cell(topology: str, beta: float, cfg: dict) -> dict:
    runs = np.array([
        network_micro_run(cfg["n_truth"], cfg["t_steps"], beta, s,
                          topology=topology)
        for s in cfg["truth_seeds"]
    ])
    truth = runs.mean(axis=0)
    noise = float(runs.std(axis=0, ddof=1).max()) + 1e-12
    mf = np.array(meanfield_run(cfg["t_steps"], beta))
    err = float(np.max(np.abs(mf - truth)))
    should_refuse = err > 5.0 * noise
    return {
        "err_mf_max": err,
        "noise_max": noise,
        "err_over_noise": err / noise,
        "oracle_should_refuse": bool(should_refuse),
    }


def sweep(cfg: dict) -> dict:
    rows = []
    print("=== Gate cells (threshold=3 default diagnostic) ===")
    for topology in cfg["topologies"]:
        for beta in cfg["betas"]:
            ora = oracle_cell(topology, beta, cfg)
            det = commutation_residual(
                beta, cfg["t_steps"], topology=topology,
                n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
            )
            gate_refuse = not det["commutation_ok"]
            if gate_refuse and ora["oracle_should_refuse"]:
                outcome = "true_refuse"
            elif (not gate_refuse) and (not ora["oracle_should_refuse"]):
                outcome = "true_accept"
            elif (not gate_refuse) and ora["oracle_should_refuse"]:
                outcome = "false_accept"
            else:
                outcome = "false_refuse"
            row = {
                "topology": topology,
                "beta": beta,
                **ora,
                "detector_ratio": float(det["ratio"]),
                "gate_refuse_thr3": bool(gate_refuse),
                "outcome_thr3": outcome,
            }
            rows.append(row)
            print(f"  {topology:6s} β={beta:.2f}  oracle_refuse={ora['oracle_should_refuse']}  "
                  f"r={det['ratio']:.1f}  → {outcome}")

    # Risk-coverage by sweeping threshold on stored ratios vs oracle
    print("\n=== Threshold sweep (risk = false_accept rate among accepts) ===")
    curve = []
    for thr in cfg["thresholds"]:
        fa = ta = fr = tr = 0
        for row in rows:
            refuse = row["detector_ratio"] > thr
            should = row["oracle_should_refuse"]
            if refuse and should:
                tr += 1
            elif (not refuse) and (not should):
                ta += 1
            elif (not refuse) and should:
                fa += 1
            else:
                fr += 1
        n = len(rows)
        n_accept = ta + fa
        coverage = n_accept / n  # fraction where we take the cheap view
        risk = (fa / n_accept) if n_accept else 0.0  # false accept among accepts
        false_accept_rate = fa / n
        curve.append({
            "threshold": thr,
            "coverage_accept": coverage,
            "risk_among_accepts": risk,
            "false_accept_rate": false_accept_rate,
            "true_accept": ta,
            "false_accept": fa,
            "true_refuse": tr,
            "false_refuse": fr,
        })
        print(f"  τ={thr:5.1f}  coverage={coverage:.2f}  "
              f"risk|accept={risk:.2f}  FAR={false_accept_rate:.2f}  "
              f"(TA={ta} FA={fa} TR={tr} FR={fr})")

    # Pick τ=3 summary
    at3 = next(c for c in curve if abs(c["threshold"] - 3.0) < 1e-9)
    return {
        "config": cfg,
        "cells": rows,
        "curve": curve,
        "summary_thr3": at3,
        "n_false_accept_thr3": at3["false_accept"],
        "pass_no_false_accept_thr3": at3["false_accept"] == 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    cfg = _cfg(args.fast)
    t0 = time.time()
    out = sweep(cfg)
    out["elapsed_seconds"] = time.time() - t0

    def _default(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))

    OUT_JSON.write_text(json.dumps(out, indent=2, default=_default), encoding="utf-8")
    lines = [
        "RESULTS_GATE_RISK_COVERAGE",
        f"elapsed={out['elapsed_seconds']:.1f}s fast={args.fast}",
        f"thr=3 false_accept={out['n_false_accept_thr3']}  "
        f"pass_no_FA={out['pass_no_false_accept_thr3']}",
        f"thr3 coverage={out['summary_thr3']['coverage_accept']:.2f} "
        f"risk|accept={out['summary_thr3']['risk_among_accepts']:.2f}",
        "",
        "curve:",
    ]
    for c in out["curve"]:
        lines.append(str(c))
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")
    print(f"Wrote {OUT_TXT}")


if __name__ == "__main__":
    main()
