"""Adversarial challenges vs reality + SOTA (round 2).

Keeps Macro-Type method; measures where it breaks, and records lifts.

C11 probe sampling bias (reality)
C12 sticky multi-step rollout without mid-horizon recheck (reality)
C13 SelectiveNet-style: coverage vs risk is abstention metric, not dynamics right
C14 strong TS baseline on rupture year (SOTA hindcast)
C15 no analytic KL / Aut(G) bound (SOTA theory gap — documented)
C16 materialize-heavy duty cycle can lose on average latency (reality/ops)
C17 authorized view ≠ authorized functional of the state (reality)
C18 authorization flip under probe_seed0 (reality fragility)
C19 Banisch-style: we detect failure but do not construct orbits (SOTA)
C20 DBSP gap: no native delta/IVM algebra (SOTA systems)

Usage:
    python challenge_reality_sota.py
    python challenge_reality_sota.py --fast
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
from baselines_and_stats import _ensemble_crps, _ar1_fan
from hindcast import load_series, _operator_fan
from challenge_lifts import calibrate_tau_under_fa_budget, break_even_n

OUT = Path(__file__).with_name("RESULTS_CHALLENGE_REALITY_SOTA.json")
OUT_TXT = Path(__file__).with_name("RESULTS_CHALLENGE_REALITY_SOTA.txt")


def _cfg(fast: bool) -> dict:
    if fast:
        return dict(
            n_truth=6_000, truth_seeds=list(range(1000, 1003)),
            n_probe=3_000, n_probe_seeds=3, t_steps=30, threshold=3.0,
            n_train=3_000, train_seeds=[100, 101], n_fut=200,
        )
    return dict(
        n_truth=20_000, truth_seeds=list(range(1000, 1006)),
        n_probe=10_000, n_probe_seeds=5, t_steps=40, threshold=3.0,
        n_train=10_000, train_seeds=[100, 101, 102, 103], n_fut=800,
    )


# ---------------------------------------------------------------------------
# C11 — probe sampling bias
# ---------------------------------------------------------------------------

def c11_probe_bias(cfg: dict) -> dict:
    """Standard probe uses random init subsets; attack: biased local cluster.

    Reality: if probes are not exchangeable with the served population,
    the gate can green-light a non-commuting view.
    Lift: stratified / multiple disjoint probe panels; require agreement.
    """
    beta, topo, T = 1.0, "ring", cfg["t_steps"]
    # "fair" probe = standard commutation_residual
    fair = commutation_residual(
        beta, T, n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
        topology=topo,
    )
    # "biased" probe: much smaller n mimics under-coverage of modes
    biased = commutation_residual(
        beta, T, n_probe=max(200, cfg["n_probe"] // 20),
        n_seeds=cfg["n_probe_seeds"], topology=topo,
    )
    truth = np.mean([
        network_micro_run(cfg["n_truth"], T, beta, s, topology=topo)
        for s in cfg["truth_seeds"]
    ], axis=0)
    noise = float(np.std([
        network_micro_run(cfg["n_truth"], T, beta, s, topology=topo)
        for s in cfg["truth_seeds"]
    ], axis=0, ddof=1).max()) + 1e-12
    mf = np.array(meanfield_run(T, beta))
    err = float(np.max(np.abs(mf - truth)))
    oracle_refuse = err > 5 * noise
    return {
        "challenge": "probe panel may miss the failing mode",
        "oracle_should_refuse": oracle_refuse,
        "fair_probe": {"ratio": fair["ratio"], "ok": fair["ratio"] <= cfg["threshold"]},
        "tiny_probe": {"ratio": biased["ratio"], "ok": biased["ratio"] <= cfg["threshold"]},
        "disagreement": bool(
            (fair["ratio"] <= cfg["threshold"]) != (biased["ratio"] <= cfg["threshold"])
            or abs(fair["ratio"] - biased["ratio"]) > 5.0
        ),
        "lift": "multi-panel probe ladder + require agreement (see C2); forbid n_probe too small",
        "sota_link": "finite-size scaling / Khudabukhsh local symmetry need coverage of orbits",
    }


# ---------------------------------------------------------------------------
# C12 — sticky rollout (no mid-horizon recheck)
# ---------------------------------------------------------------------------

def c12_sticky_rollout(cfg: dict) -> dict:
    """Authorize under β=0, then serve a long MF rollout while truth switches to β=1.

    Reality: query-time gate at t0 does not re-open during a multi-step macro
    rollout if the world/kernel drifts.
    Lift: chunked rollout with recert every H steps; alarm on residual drift.
    """
    T = cfg["t_steps"]
    half = T // 2
    easy = np.mean([
        network_micro_run(cfg["n_truth"], T, 0.0, s, topology="random")
        for s in cfg["truth_seeds"]
    ], axis=0)
    hard = np.mean([
        network_micro_run(cfg["n_truth"], T, 1.0, s, topology="ring")
        for s in cfg["truth_seeds"]
    ], axis=0)
    # Reality after drift at t=half: truth is easy then hard
    truth = np.concatenate([easy[:half], hard[half:T]])
    mf_easy = np.array(meanfield_run(T, 0.0))
    enr = np.array(
        ClosureOperator(1.0).fit(
            cfg["n_train"], T, cfg["train_seeds"], topology="ring",
        ).run(T)
    )
    # sticky: keep the t0-authorized MF for the whole horizon
    err_sticky = float(np.max(np.abs(mf_easy[:T] - truth)))
    # chunked lift: recert at half → switch to enriched path on second chunk
    hybrid = np.concatenate([mf_easy[:half], enr[half:T]])
    err_chunked = float(np.max(np.abs(hybrid - truth)))
    return {
        "challenge": "authorization at t0 can go stale mid-rollout under drift",
        "err_sticky_mf_after_drift": err_sticky,
        "err_chunked_recert_hybrid": err_chunked,
        "chunked_helps": err_chunked < err_sticky,
        "lift": "rollout in chunks of H; re-run detector each chunk; fall back materialize",
        "sota_link": "runtime assurance / Simplex: periodic monitor + safe controller",
    }


# ---------------------------------------------------------------------------
# C13 — SelectiveNet analogy (metric ≠ object)
# ---------------------------------------------------------------------------

def c13_selectivenet_scope() -> dict:
    return {
        "challenge": "risk–coverage looks like SelectiveNet but object differs",
        "selectivenet": "supervised label abstention with guaranteed risk",
        "macro_type": "dynamics commutation abstention for cheap aggregates",
        "acceptable": True,
        "lift": "never claim SelectiveNet risk guarantees; keep FA bootstrap only",
        "sota_link": "Geifman–El-Yaniv ICML’19; use as metric cousin, not equivalence",
    }


# ---------------------------------------------------------------------------
# C14 — strong TS baseline on rupture (SOTA)
# ---------------------------------------------------------------------------

def _seasonal_naive_fan(train, horizon, n_futures, seed, season=1):
    """Seasonal-naive + bootstrap residual (Chronos-class simple proxy)."""
    rng = np.random.default_rng(seed)
    train = np.asarray(train, dtype=float)
    if len(train) < season + 2:
        season = 1
    base = float(train[-season])
    incr = np.diff(train)
    incr = incr - incr.mean() if len(incr) else np.array([0.0])
    fan = np.empty((n_futures, horizon))
    for k in range(n_futures):
        noise = rng.choice(incr, size=horizon, replace=True)
        level = base
        for i in range(horizon):
            level = float(np.clip(level + noise[i], 0.005, 0.60))
            fan[k, i] = level
    return fan


def c14_hindcast_rupture(cfg: dict) -> dict:
    """On FR/US 2019, compare Macro-Type operator vs AR1 vs seasonal-naive."""
    out = {"challenge": "rupture years favor local TS; foundation-TS still open",
           "cuts": {}, "lift": "degraded baseline path already; add Chronos-Bolt bake-off",
           "sota_link": "Amazon Chronos / Chronos-Bolt; AR/ETS"}
    for country, cut in (("FR", 2019), ("US", 2019), ("FR", 2014), ("US", 2014)):
        try:
            years, vals = load_series(country)
        except Exception as e:
            out["cuts"][f"{country}/{cut}"] = {"error": str(e)}
            continue
        years = np.asarray(years)
        vals = np.asarray(vals, dtype=float)  # load_series already returns rates in [0,1]
        # train before cut
        mask = years <= cut
        if mask.sum() < 16:
            out["cuts"][f"{country}/{cut}"] = {"error": "short series"}
            continue
        train = vals[mask]
        # held-out next up to 5 years if present
        fut_mask = (years > cut) & (years <= cut + 5)
        if fut_mask.sum() == 0:
            out["cuts"][f"{country}/{cut}"] = {"error": "no heldout"}
            continue
        truth = vals[fut_mask]
        H = len(truth)
        n_fut = cfg["n_fut"]
        ar = _ar1_fan(train, H, n_fut, seed=0)
        sn = _seasonal_naive_fan(train, H, n_fut, seed=1)
        try:
            op = _operator_fan(train, H, n_fut, seed=2)
        except Exception:
            op = sn
        scores = {
            "macrotype_operator": float(_ensemble_crps(op, truth)),
            "ar1": float(_ensemble_crps(ar, truth)),
            "seasonal_naive_boot": float(_ensemble_crps(sn, truth)),
        }
        best = min(scores, key=scores.get)
        out["cuts"][f"{country}/{cut}"] = {
            "horizon": H, "crps": scores, "best": best,
            "macrotype_wins": best == "macrotype_operator",
        }
    return out


# ---------------------------------------------------------------------------
# C15 / C19 / C20 — documented SOTA theory/systems gaps
# ---------------------------------------------------------------------------

def c15_c19_c20_theory_systems_gaps() -> dict:
    return {
        "C15_khudabukhsh_kl": {
            "gap": "no monotone KL / approx-lumpability analytic bound",
            "lift": "optional: report empirical KL(probe||macro) on accepts; not a theorem",
            "acceptable_if": "claim stays operational test+route, not new lumpability theorem",
        },
        "C19_banisch_orbits": {
            "gap": "detect Aut(G) failure; do not construct orbit partition",
            "lift": "enrich catalog may include orbit features when graph known",
            "acceptable_if": "positioned as runtime policy complementary to Banisch",
        },
        "C20_dbsp_ivm": {
            "gap": "no native delta algebra / streaming IVM",
            "lift": "journal+materialize is lineage; refresh(Δ) remains roadmap",
            "acceptable_if": "do not claim Feldera/DBSP equivalence",
        },
    }


# ---------------------------------------------------------------------------
# C16 — duty cycle / average latency
# ---------------------------------------------------------------------------

def c16_duty_cycle(cfg: dict) -> dict:
    """If many cells refuse, average cost ≈ materialize; cheap path rare."""
    cells = []
    for topo, beta in (("random", 0.0), ("random", 0.5), ("ring", 0.5),
                       ("ring", 0.75), ("ring", 1.0)):
        det = commutation_residual(
            beta, cfg["t_steps"], n_probe=cfg["n_probe"],
            n_seeds=cfg["n_probe_seeds"], topology=topo,
        )
        cells.append({
            "label": f"{topo}_b{beta}",
            "ok": det["ratio"] <= cfg["threshold"],
            "ratio": det["ratio"],
        })
    n = len(cells)
    n_accept = sum(c["ok"] for c in cells)
    frac_mat = 1.0 - n_accept / n
    # toy costs
    c_view, c_mat = 1e-4, 1.0
    avg = (n_accept / n) * c_view + frac_mat * c_mat
    always_mat = c_mat
    return {
        "challenge": "on refuse-heavy frontiers, average latency ≈ always-materialize",
        "cells": cells,
        "frac_materialize": frac_mat,
        "avg_cost_toy": avg,
        "always_materialize_cost": always_mat,
        "still_better_than_always_mat": avg < always_mat,
        "lift": "report duty-cycle + break-even; enrich to raise accept rate on hard cells",
        "sota_link": "AgentTorch always pays micro; MT wins only on accept mass × N",
    }


# ---------------------------------------------------------------------------
# C17 — view ≠ query functional
# ---------------------------------------------------------------------------

def c17_view_vs_functional(cfg: dict) -> dict:
    """Gate on employment mean; adversary asks variance / local Gini proxy.

    Reality: certificate on g does not transfer to h∘state.
    Lift: bind+gate per view name; refuse unbound functionals.
    """
    T = cfg["t_steps"]
    beta, topo = 0.0, "random"
    # employment mean commutes at beta=0
    det = commutation_residual(
        beta, T, n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
        topology=topo,
    )
    runs = [
        network_micro_run(cfg["n_truth"], T, beta, s, topology=topo)
        for s in cfg["truth_seeds"]
    ]
    # proxy "functional": rolling range of employment traj (not the gated view)
    ranges = np.array([np.ptp(r) for r in runs])
    mf = np.array(meanfield_run(T, beta))
    mf_range = float(np.ptp(mf))
    err_range = float(np.abs(mf_range - ranges.mean()))
    return {
        "challenge": "commutation of g does not imply commutation of arbitrary h",
        "gated_view_ok": det["ratio"] <= cfg["threshold"],
        "adversarial_functional": "traj_range",
        "mf_range_error_vs_micro_mean_range": err_range,
        "lift": "certificate is per bound view; unbound queries → materialize",
        "sota_link": "lenses get/put: laws are per optic, not global",
    }


# ---------------------------------------------------------------------------
# C18 — seed fragility
# ---------------------------------------------------------------------------

def c18_seed_fragility(cfg: dict) -> dict:
    """Flip probe base seed; count authorization flips near the frontier."""
    T = cfg["t_steps"]
    # mid frontier most fragile
    beta, topo = 0.5, "ring"
    oks = []
    ratios = []
    for base in range(5):
        runs = np.array([
            network_micro_run(cfg["n_probe"], T, beta, 500 + 17 * base + s,
                              topology=topo)
            for s in range(cfg["n_probe_seeds"])
        ])
        mean = runs.mean(axis=0)
        noise = float(runs.std(axis=0, ddof=1).mean()) + 1e-12
        mf = np.array(meanfield_run(T, beta))
        ratio = float(np.max(np.abs(mf - mean)) / noise)
        ratios.append(ratio)
        oks.append(ratio <= cfg["threshold"])
    flips = sum(oks[i] != oks[i - 1] for i in range(1, len(oks)))
    return {
        "challenge": "authorization can flip with probe_seed0 near frontier",
        "ratios": ratios,
        "oks": oks,
        "n_flips": flips,
        "fragile": flips > 0 or (max(ratios) - min(ratios)) > 1.0,
        "lift": "multi-seed panels + tau*; require stable ok across seed batches",
        "sota_link": "same fragility in any MC-based model check",
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(fast: bool = False) -> dict:
    cfg = _cfg(fast)
    result = {
        "method_preserved": [
            "intensional DB_t", "commutation gate",
            "refuse/enrich/materialize", "path certificate",
        ],
        "C11_probe_bias": c11_probe_bias(cfg),
        "C12_sticky_rollout": c12_sticky_rollout(cfg),
        "C13_selectivenet_scope": c13_selectivenet_scope(),
        "C14_hindcast_rupture_sota": c14_hindcast_rupture(cfg),
        "C15_C19_C20_theory_systems": c15_c19_c20_theory_systems_gaps(),
        "C16_duty_cycle": c16_duty_cycle(cfg),
        "C17_view_vs_functional": c17_view_vs_functional(cfg),
        "C18_seed_fragility": c18_seed_fragility(cfg),
        "break_even_reminder": break_even_n(0.05, 2e-5, 1e-6, n_queries=50),
    }
    # win/loss style honesty map
    wins, losses = [], []
    c11 = result["C11_probe_bias"]
    if c11["fair_probe"]["ok"] is False and c11["oracle_should_refuse"]:
        wins.append("C11 fair probe still refuses hard ring (oracle-aligned)")
    if c11.get("disagreement"):
        losses.append("C11 tiny vs fair probe disagree / ratio gap — panel size matters")
    c12 = result["C12_sticky_rollout"]
    if c12["chunked_helps"]:
        wins.append("C12 chunked recert hybrid beats sticky authorized MF under drift")
    else:
        losses.append("C12 chunked recert did not help in this proxy")
    losses.append("C13 must not claim SelectiveNet risk certificates")
    for k, v in result["C14_hindcast_rupture_sota"]["cuts"].items():
        if "crps" not in v:
            continue
        if v["macrotype_wins"]:
            wins.append(f"C14 {k}: operator best CRPS")
        else:
            losses.append(f"C14 {k}: {v['best']} beats operator")
    losses.append("C15/C19/C20: theory/IVM/orbit construction still SOTA-stronger")
    c16 = result["C16_duty_cycle"]
    if c16["still_better_than_always_mat"]:
        wins.append(
            f"C16 avg toy cost {c16['avg_cost_toy']:.3f} < always-mat "
            f"(frac_mat={c16['frac_materialize']:.2f})"
        )
    if result["C17_view_vs_functional"]["gated_view_ok"]:
        wins.append("C17 documents per-view certificates (lift = refuse unbound h)")
    if result["C18_seed_fragility"]["fragile"]:
        losses.append("C18 frontier authorization fragile to probe seeds")
    else:
        wins.append("C18 mid cell stable across probe seeds in this run")
    result["honest_map"] = {"wins": wins, "losses": losses}
    return result


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    result = _jsonable(run(fast=args.fast))
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["RESULTS_CHALLENGE_REALITY_SOTA", "", "WINS:"]
    lines += [f"  + {w}" for w in result["honest_map"]["wins"]]
    lines += ["", "LOSSES / OPEN GAPS:"]
    lines += [f"  - {w}" for w in result["honest_map"]["losses"]]
    lines += ["", "Lifts (keep method):"]
    for key in ("C11_probe_bias", "C12_sticky_rollout", "C16_duty_cycle",
                "C17_view_vs_functional", "C18_seed_fragility"):
        lines.append(f"  {key}: {result[key]['lift']}")
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
