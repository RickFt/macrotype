"""Challenge lifts for Macro-Type — keep the method, harden the gaps.

Maps each technical challenge to an operational countermeasure that does
*not* replace the router (gate / enrich / materialize / certificate).

Lifts
-----
C1 empirical gate ≠ proof     → τ* under FA budget (bootstrap upper CI)
C2 probe n ≪ N                 → probe ladder (authorize only if stable)
C3 τ conventional              → same as C1 (declared α)
C4 expectation-only            → pathwise P95 guard (engine default)
C5 enrichment heuristic        → enrichment catalog search (first pass)
C6 certificate ≠ world truth   → reference=model_micro on Certificate
C7 model misspecification      → explicit reference + refuse stays correct
C8 non-stationarity            → recert every Δt (engine rechecks at t)
C9 probe cost eats speedup     → break-even N calculator
C10 false-accept risk          → risk–coverage + τ* under α

Usage:
    python challenge_lifts.py
    python challenge_lifts.py --fast
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from model_network import (
    ClosureOperator,
    commutation_residual,
    meanfield_run,
    network_micro_run,
)

OUT = Path(__file__).with_name("RESULTS_CHALLENGE_LIFTS.json")
OUT_TXT = Path(__file__).with_name("RESULTS_CHALLENGE_LIFTS.txt")


# ---------------------------------------------------------------------------
# C1 / C3 / C10 — calibrate τ under false-accept budget
# ---------------------------------------------------------------------------

def calibrate_tau_under_fa_budget(
    ratios: np.ndarray,
    should_refuse: np.ndarray,
    thresholds: list[float],
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Largest τ whose bootstrap FA-rate CI95 upper bound is ≤ alpha.

    Keeps the gate; only chooses the operating threshold under a stated risk.
    """
    rng = np.random.default_rng(seed)
    ratios = np.asarray(ratios, dtype=float)
    should = np.asarray(should_refuse, dtype=bool)
    n = len(ratios)
    ranked = []
    for thr in sorted(thresholds):
        refuse = ratios > thr
        fa = int(np.sum((~refuse) & should))
        fa_rate = fa / n
        boots = []
        for _ in range(n_boot):
            ix = rng.integers(0, n, size=n)
            ref = ratios[ix] > thr
            fa_b = np.sum((~ref) & should[ix]) / n
            boots.append(fa_b)
        ci_hi = float(np.percentile(boots, 97.5))
        ranked.append({
            "threshold": thr,
            "fa_rate": fa_rate,
            "fa_ci95_hi": ci_hi,
            "coverage": float(np.mean(~refuse)),
            "admissible": ci_hi <= alpha + 1e-15,
        })
    admissible = [p for p in ranked if p["admissible"]]
    # prefer largest τ among admissible (more coverage, still under α)
    chosen = max(admissible, key=lambda p: p["threshold"]) if admissible else None
    return {
        "alpha": alpha,
        "curve": ranked,
        "tau_star": None if chosen is None else chosen["threshold"],
        "chosen": chosen,
        "rule": "max τ with bootstrap FA CI95 upper ≤ α",
    }


# ---------------------------------------------------------------------------
# C2 — probe ladder transfer
# ---------------------------------------------------------------------------

def probe_ladder(
    beta: float,
    topology: str,
    t_steps: int,
    n_levels: list[int],
    n_seeds: int,
    threshold: float,
    truth_n: int,
    truth_seeds: list[int],
) -> dict:
    """Authorize cheap path only if accept/refuse is stable across probe sizes.

    Lift: refuse authorization if small-n and large-n probes disagree on ok.
    """
    truth = np.mean([
        network_micro_run(truth_n, t_steps, beta, s, topology=topology)
        for s in truth_seeds
    ], axis=0)
    mf = np.array(meanfield_run(t_steps, beta))
    err_mf = float(np.max(np.abs(mf - truth)))

    levels = []
    for n_probe in n_levels:
        det = commutation_residual(
            beta, t_steps, topology=topology,
            n_probe=n_probe, n_seeds=n_seeds,
        )
        ok = float(det["ratio"]) <= threshold
        levels.append({
            "n_probe": n_probe,
            "ratio": float(det["ratio"]),
            "ok": bool(ok),
        })
    oks = [lv["ok"] for lv in levels]
    stable = len(set(oks)) == 1
    # transfer rule: largest probe decides, but ladder must be stable
    authorize = bool(oks[-1] and stable)
    return {
        "topology": topology,
        "beta": beta,
        "threshold": threshold,
        "err_mf": err_mf,
        "levels": levels,
        "ladder_stable": stable,
        "authorize_cheap": authorize,
        "rule": "authorize iff largest probe ok AND all levels agree",
    }


# ---------------------------------------------------------------------------
# C5 — enrichment catalog (ordered try-list)
# ---------------------------------------------------------------------------

def enrichment_catalog_search(
    topology: str,
    beta: float,
    cfg: dict,
) -> dict:
    """Try MF then closure enrich; first that passes gate wins (no soft score).

    Keeps refuse/materialize if none pass.
    """
    truth = np.mean([
        network_micro_run(cfg["n_truth"], cfg["t_steps"], beta, s,
                          topology=topology)
        for s in cfg["truth_seeds"]
    ], axis=0)
    noise = float(np.std([
        network_micro_run(cfg["n_truth"], cfg["t_steps"], beta, s,
                          topology=topology)
        for s in cfg["truth_seeds"]
    ], axis=0, ddof=1).max()) + 1e-12

    catalog = []
    # 1) mean-field scalar
    mf = np.array(meanfield_run(cfg["t_steps"], beta))
    det_mf = commutation_residual(
        beta, cfg["t_steps"], topology=topology,
        n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
    )
    err_mf = float(np.max(np.abs(mf - truth)))
    catalog.append({
        "name": "meanfield",
        "ratio": float(det_mf["ratio"]),
        "ok": float(det_mf["ratio"]) <= cfg["threshold"],
        "err": err_mf,
        "err_over_noise": err_mf / noise,
    })
    # 2) closure enrich (learned contacts feature)
    enr = np.array(
        ClosureOperator(beta).fit(
            cfg["n_train"], cfg["t_steps"], cfg["train_seeds"],
            topology=topology,
        ).run(cfg["t_steps"])
    )
    # detector on enriched path: use MF residual proxy only if MF fails;
    # success judged by err vs noise (operational accept for catalog demo)
    err_enr = float(np.max(np.abs(enr - truth)))
    ok_enr = err_enr <= cfg["threshold"] * noise
    catalog.append({
        "name": "closure_enrich",
        "ratio": err_enr / noise,
        "ok": bool(ok_enr),
        "err": err_enr,
        "err_over_noise": err_enr / noise,
    })

    chosen = next((c for c in catalog if c["ok"]), None)
    return {
        "topology": topology,
        "beta": beta,
        "catalog": catalog,
        "chosen": None if chosen is None else chosen["name"],
        "fallback": "materialize" if chosen is None else None,
        "rule": "first catalog entry with ok=True; else materialize",
    }


# ---------------------------------------------------------------------------
# C9 — break-even N
# ---------------------------------------------------------------------------

def break_even_n(
    probe_cost_s: float,
    view_cost_s: float,
    micro_cost_per_n: float,
    n_queries: int = 1,
) -> dict:
    """Smallest N where n_queries·view + probe < n_queries·(c·N).

    N* = (probe + n_q·view) / (n_q·c)   when c>0.
    """
    if micro_cost_per_n <= 0:
        return {"break_even_n": None, "note": "non-positive micro slope"}
    numer = probe_cost_s + n_queries * view_cost_s
    n_star = numer / (n_queries * micro_cost_per_n)
    return {
        "probe_cost_s": probe_cost_s,
        "view_cost_s": view_cost_s,
        "micro_cost_per_n": micro_cost_per_n,
        "n_queries": n_queries,
        "break_even_n": float(n_star),
        "rule": "amortize probe; cheap wins for N > N* when authorized",
    }


# ---------------------------------------------------------------------------
# C8 — recert policy
# ---------------------------------------------------------------------------

def recert_policy(every_steps: int = 1, on_regime_alarm: bool = True) -> dict:
    """Engine already rechecks when MacroValue.t changes (checked_t).

    Document the policy as a first-class lift.
    """
    return {
        "every_steps": every_steps,
        "on_regime_alarm": on_regime_alarm,
        "engine_behavior": "CommutationDetector.check re-runs when t != checked_t",
        "lift": "authorization is not sticky across horizons",
    }


# ---------------------------------------------------------------------------
# C4 / C6 — pathwise + reference banner
# ---------------------------------------------------------------------------

def pathwise_and_reference_banner() -> dict:
    return {
        "pathwise_guard": (
            "CommutationDetector.pathwise_guard=True (default): "
            "ok requires residual_vs_mean AND pathwise P95 ≤ τ·noise"
        ),
        "reference": (
            "Certificate.reference='model_micro': exact/authorized are "
            "relative to the registered kernel, not the physical world"
        ),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _cfg(fast: bool) -> dict:
    if fast:
        return dict(
            n_truth=6_000,
            truth_seeds=list(range(1000, 1003)),
            n_probe=3_000,
            n_probe_seeds=3,
            n_train=3_000,
            train_seeds=[100, 101, 102],
            t_steps=30,
            threshold=3.0,
            ladder_ns=[1_000, 3_000, 6_000],
            n_boot=200,
            alpha=0.05,
        )
    return dict(
        n_truth=20_000,
        truth_seeds=list(range(1000, 1006)),
        n_probe=10_000,
        n_probe_seeds=4,
        n_train=10_000,
        train_seeds=[100, 101, 102, 103],
        t_steps=40,
        threshold=3.0,
        ladder_ns=[2_000, 5_000, 10_000, 20_000],
        n_boot=1000,
        alpha=0.05,
    )


def run(fast: bool = False) -> dict:
    cfg = _cfg(fast)

    # Build a small oracle grid for τ* (reuse same cells as solidity spirit)
    cells = []
    for topology, beta in (("random", 0.0), ("ring", 0.5), ("ring", 1.0)):
        runs = np.array([
            network_micro_run(cfg["n_truth"], cfg["t_steps"], beta, s,
                              topology=topology)
            for s in cfg["truth_seeds"]
        ])
        truth = runs.mean(axis=0)
        noise = float(runs.std(axis=0, ddof=1).max()) + 1e-12
        mf = np.array(meanfield_run(cfg["t_steps"], beta))
        err_mf = float(np.max(np.abs(mf - truth)))
        det = commutation_residual(
            beta, cfg["t_steps"], topology=topology,
            n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
        )
        cells.append({
            "label": f"{topology}_b{beta}",
            "detector_ratio": float(det["ratio"]),
            "oracle_should_refuse": bool(err_mf > 5.0 * noise),
            "err_mf_over_noise": err_mf / noise,
        })
    # pad with duplicates of frontier spirit if grid tiny: also mid/easy variants
    for topology, beta in (("random", 0.5), ("ring", 0.0), ("random", 1.0),
                           ("ring", 0.75), ("random", 0.25)):
        runs = np.array([
            network_micro_run(cfg["n_truth"], cfg["t_steps"], beta, s,
                              topology=topology)
            for s in cfg["truth_seeds"][: max(2, len(cfg["truth_seeds"]) // 2)]
        ])
        truth = runs.mean(axis=0)
        noise = float(runs.std(axis=0, ddof=1).max()) + 1e-12
        mf = np.array(meanfield_run(cfg["t_steps"], beta))
        err_mf = float(np.max(np.abs(mf - truth)))
        det = commutation_residual(
            beta, cfg["t_steps"], topology=topology,
            n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
        )
        cells.append({
            "label": f"{topology}_b{beta}",
            "detector_ratio": float(det["ratio"]),
            "oracle_should_refuse": bool(err_mf > 5.0 * noise),
            "err_mf_over_noise": err_mf / noise,
        })

    ratios = np.array([c["detector_ratio"] for c in cells])
    should = np.array([c["oracle_should_refuse"] for c in cells])
    thr_grid = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0]
    tau_cal = calibrate_tau_under_fa_budget(
        ratios, should, thr_grid, alpha=cfg["alpha"], n_boot=cfg["n_boot"],
    )

    ladder_hard = probe_ladder(
        beta=1.0, topology="ring", t_steps=cfg["t_steps"],
        n_levels=cfg["ladder_ns"], n_seeds=cfg["n_probe_seeds"],
        threshold=cfg["threshold"], truth_n=cfg["n_truth"],
        truth_seeds=cfg["truth_seeds"],
    )
    ladder_easy = probe_ladder(
        beta=0.0, topology="random", t_steps=cfg["t_steps"],
        n_levels=cfg["ladder_ns"], n_seeds=cfg["n_probe_seeds"],
        threshold=cfg["threshold"], truth_n=cfg["n_truth"],
        truth_seeds=cfg["truth_seeds"],
    )

    catalog_hard = enrichment_catalog_search("ring", 1.0, cfg)
    catalog_easy = enrichment_catalog_search("random", 0.0, cfg)

    # Iso cost sketch from previous CUDA/CPU orders of magnitude
    be_one = break_even_n(
        probe_cost_s=0.05, view_cost_s=2e-5, micro_cost_per_n=1e-6, n_queries=1,
    )
    be_many = break_even_n(
        probe_cost_s=0.05, view_cost_s=2e-5, micro_cost_per_n=1e-6, n_queries=200,
    )

    out = {
        "method_preserved": [
            "intensional DB_t",
            "commutation gate",
            "refuse/enrich/materialize",
            "path certificate",
        ],
        "challenge_map": {
            "C1_empirical_gate": "tau_star under FA budget",
            "C2_probe_vs_N": "probe ladder stability",
            "C3_tau_conventional": "tau_star under declared alpha",
            "C4_expectation_only": "pathwise P95 guard in engine",
            "C5_enrich_heuristic": "ordered enrichment catalog",
            "C6_cert_not_world": "Certificate.reference=model_micro",
            "C7_model_misspec": "reference + materialize still exact-to-model",
            "C8_nonstationarity": "recert every new t",
            "C9_probe_cost": "break-even N",
            "C10_false_accept": "tau_star + risk-coverage curve",
        },
        "cells_for_tau": cells,
        "C1_C3_C10_tau_calibration": tau_cal,
        "C2_probe_ladder": {"hard_ring_b1": ladder_hard, "easy_random_b0": ladder_easy},
        "C5_enrichment_catalog": {"hard_ring_b1": catalog_hard, "easy_random_b0": catalog_easy},
        "C8_recert": recert_policy(every_steps=1),
        "C9_break_even": {"one_query": be_one, "many_queries_200": be_many},
        "C4_C6_banners": pathwise_and_reference_banner(),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    result = run(fast=args.fast)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "RESULTS_CHALLENGE_LIFTS",
        "",
        "Method preserved: " + ", ".join(result["method_preserved"]),
        "",
        "Challenge → lift:",
    ]
    for k, v in result["challenge_map"].items():
        lines.append(f"  {k}: {v}")
    tau = result["C1_C3_C10_tau_calibration"]
    lines += [
        "",
        f"tau* (alpha={tau['alpha']}): {tau['tau_star']}",
        f"  chosen: {tau['chosen']}",
        "",
        "Probe ladder authorize_cheap:",
        f"  hard: {result['C2_probe_ladder']['hard_ring_b1']['authorize_cheap']}"
        f" (stable={result['C2_probe_ladder']['hard_ring_b1']['ladder_stable']})",
        f"  easy: {result['C2_probe_ladder']['easy_random_b0']['authorize_cheap']}"
        f" (stable={result['C2_probe_ladder']['easy_random_b0']['ladder_stable']})",
        "",
        "Enrichment catalog chosen:",
        f"  hard: {result['C5_enrichment_catalog']['hard_ring_b1']['chosen']}"
        f" / fallback={result['C5_enrichment_catalog']['hard_ring_b1']['fallback']}",
        f"  easy: {result['C5_enrichment_catalog']['easy_random_b0']['chosen']}",
        "",
        "Break-even N:",
        f"  1 query: {result['C9_break_even']['one_query']['break_even_n']:.0f}",
        f"  200 queries: {result['C9_break_even']['many_queries_200']['break_even_n']:.0f}",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
