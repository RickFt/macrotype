"""Health experiments E1–E4 (pre-registered: docs/08_HEALTH_EXPERIMENTS.md).

Usage (from macrotype/poc):
    python benchmark_icu.py

Writes RESULTS_ICU.txt next to this file.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from model_icu import (
    POLICIES,
    ClosureAliveOperator,
    commutation_residual,
    icu_micro_run,
    meanfield_alive,
    meanfield_ok,
)

T_STEPS = 40
N_TRUTH = 50_000
N_TRAIN = 20_000
TRUTH_SEEDS = list(range(1000, 1005))
TRAIN_SEEDS = [100, 101, 102]
BETAS = [0.0, 0.5, 1.0]
OUT = Path(__file__).with_name("RESULTS_ICU.txt")


def e1_frontier() -> list[dict]:
    """Primary observable = ok-fraction (stable); policy P0 stresses coupling."""
    rows = []
    policy = "P0"
    print("\n=== E1 — ICU commutation frontier on ok-rate (U1, policy=P0) ===")
    print(f"{'topo':>6} {'beta':>5} | {'ok_min':>9} | {'noiseMax':>8} | "
          f"{'MF max':>8} | {'ENR max':>8} | {'detector':>14}")
    for topology in ("random", "ring"):
        for beta in BETAS:
            runs = np.array([
                icu_micro_run(N_TRUTH, T_STEPS, beta, s,
                              topology=topology, policy=policy, series="ok")
                for s in TRUTH_SEEDS
            ])
            truth = runs.mean(axis=0)
            noise_max = float(runs.std(axis=0, ddof=1).max())
            mf = np.array(meanfield_ok(T_STEPS, beta, policy=policy))
            enr = np.array(
                ClosureAliveOperator(beta)
                .fit(N_TRAIN, T_STEPS, TRAIN_SEEDS,
                     topology=topology, policy=policy)
                .run(T_STEPS, series="ok")
            )
            det = commutation_residual(beta, T_STEPS, topology=topology,
                                       policy=policy, on="ok")
            row = {
                "exp": "E1",
                "series": "ok",
                "policy": policy,
                "topology": topology,
                "beta": beta,
                "ok_min": float(truth.min()),
                "noise_max": noise_max,
                "err_mf_max": float(np.max(np.abs(mf - truth))),
                "err_enr_max": float(np.max(np.abs(enr - truth))),
                "detector_ratio": det["ratio"],
                "detector_ok": det["commutation_ok"],
            }
            rows.append(row)
            print(f"{topology:>6} {beta:5.2f} | {row['ok_min']:9.4f} | "
                  f"{noise_max:8.4f} | {row['err_mf_max']:8.4f} | "
                  f"{row['err_enr_max']:8.4f} | "
                  f"{'OK' if det['commutation_ok'] else 'FORBIDDEN':>10} "
                  f"r={det['ratio']:.1f}")
    return rows


def e2_policies(topology: str = "ring", beta: float = 1.0) -> list[dict]:
    print("\n=== E2 — protocol comparison (U2) ===")
    policy_ids = ["P0", "P_late", "P_early", "P_staff"]
    micro_final = {}
    macro_final = {}
    path_used = {}
    for p in policy_ids:
        runs = np.array([
            icu_micro_run(N_TRUTH, T_STEPS, beta, 2000 + i,
                          topology=topology, policy=p)
            for i in range(len(TRUTH_SEEDS))
        ])
        micro_final[p] = float(runs.mean(axis=0)[-1])
        # Gate on ok-rate (where coupling breaks); rank on alive endpoint.
        det = commutation_residual(beta, T_STEPS, topology=topology,
                                   policy=p, on="ok")
        if det["commutation_ok"]:
            macro_final[p] = float(meanfield_alive(T_STEPS, beta, policy=p)[-1])
            path_used[p] = "view"
            print(f"  {p}: MF OK (r={det['ratio']:.1f})")
        else:
            enr = ClosureAliveOperator(beta).fit(
                N_TRAIN, T_STEPS, TRAIN_SEEDS, topology=topology, policy=p
            ).run(T_STEPS, series="alive")
            probes = np.array([
                icu_micro_run(N_TRAIN, T_STEPS, beta, 500 + s,
                              topology=topology, policy=p, series="alive")
                for s in range(3)
            ])
            noise = float(probes.std(axis=0, ddof=1).mean()) + 1e-12
            ratio = float(np.max(np.abs(np.array(enr) - probes.mean(axis=0)))) / noise
            if ratio <= 5.0:
                macro_final[p] = float(enr[-1])
                path_used[p] = "view_enriched"
            else:
                macro_final[p] = micro_final[p]
                path_used[p] = "materialize"
            print(f"  {p}: MF refused r={det['ratio']:.1f}; "
                  f"fallback={path_used[p]} (enrich_r={ratio:.1f})")

    micro_rank = sorted(policy_ids, key=lambda p: micro_final[p], reverse=True)
    macro_rank = sorted(policy_ids, key=lambda p: macro_final[p], reverse=True)
    match = micro_rank == macro_rank
    print(f"  micro rank: {micro_rank}")
    print(f"  macro rank: {macro_rank}  match={match}")
    print("  finals micro: " + ", ".join(
        f"{p}={micro_final[p]:.4f}" for p in policy_ids))
    rows = [{
        "exp": "E2",
        "policy": p,
        "topology": topology,
        "beta": beta,
        "alive_final_micro": micro_final[p],
        "alive_final_macro": macro_final[p],
        "path": path_used[p],
        "rank_match": match,
    } for p in policy_ids]
    rows.append({
        "exp": "E2_summary",
        "micro_rank": micro_rank,
        "macro_rank": macro_rank,
        "rank_match": match,
    })
    return rows


def e4_subgroup() -> list[dict]:
    print("\n=== E4 — subgroup scope (U4) ===")
    det_global = commutation_residual(
        0.0, T_STEPS, topology="random", policy="P_early", on="ok")
    det_sub = commutation_residual(
        1.0, T_STEPS, topology="ring", policy="P0", on="ok")
    print(f"  global-ish (random β=0): "
          f"{'OK' if det_global['commutation_ok'] else 'FORBIDDEN'} "
          f"r={det_global['ratio']:.1f}")
    print(f"  subgroup-ish (ring β=1, P0): "
          f"{'OK' if det_sub['commutation_ok'] else 'FORBIDDEN'} "
          f"r={det_sub['ratio']:.1f}")
    return [
        {"exp": "E4", "scope": "global_proxy",
         "detector_ok": det_global["commutation_ok"],
         "ratio": det_global["ratio"]},
        {"exp": "E4", "scope": "subgroup_proxy",
         "detector_ok": det_sub["commutation_ok"],
         "ratio": det_sub["ratio"]},
    ]


def write_results(blocks: list) -> None:
    lines = [
        "RESULTS_ICU — Chronos health experiments",
        "Protocol: docs/08_HEALTH_EXPERIMENTS.md",
        f"T={T_STEPS} N_truth={N_TRUTH} N_train={N_TRAIN} truth_seeds={TRUTH_SEEDS}",
        f"policies={list(POLICIES)}",
        "",
    ]
    for block in blocks:
        for row in block:
            lines.append(str(row))
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT}")


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("CHRONOS × HEALTH — experiments E1, E2, E4")
    print("=" * 72)
    write_results([e1_frontier(), e2_policies(), e4_subgroup()])
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
