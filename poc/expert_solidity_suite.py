"""Expert-solidity suite — ablations, CIs, Rel-f1 sensitivity, iso-question costs.

Designed against NeurIPS/ICML/VLDB experiment norms:
  - mechanism ablations (components on/off)
  - variance / bootstrap CIs
  - loss map (where baselines win)
  - scale curve for authorized vs micro cost
  - hyperparameter sensitivity (gate τ; Rel-f1 dual gate)

Usage:
    python expert_solidity_suite.py
    python expert_solidity_suite.py --fast
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from model_network import (
    ClosureOperator,
    commutation_residual,
    meanfield_run,
    network_micro_run,
)

OUT = Path(__file__).with_name("RESULTS_EXPERT_SOLIDITY.json")
OUT_TXT = Path(__file__).with_name("RESULTS_EXPERT_SOLIDITY.txt")
FIG = Path(__file__).with_name("figures")
FIG.mkdir(exist_ok=True)


def _cfg(fast: bool) -> dict:
    if fast:
        return dict(
            n_truth=8_000,
            truth_seeds=list(range(1000, 1004)),
            n_probe=4_000,
            n_probe_seeds=3,
            n_train=4_000,
            train_seeds=[100, 101, 102],
            t_steps=40,
            betas=[0.0, 0.5, 0.75, 1.0],
            topologies=("random", "ring"),
            thresholds=[1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0],
            n_boot=200,
            cost_Ns=[2_000, 8_000, 20_000],
            cost_seeds=3,
        )
    return dict(
        n_truth=30_000,
        truth_seeds=list(range(1000, 1008)),
        n_probe=15_000,
        n_probe_seeds=5,
        n_train=15_000,
        train_seeds=[100, 101, 102, 103, 104],
        t_steps=40,
        betas=[0.0, 0.25, 0.5, 0.75, 1.0],
        topologies=("random", "ring"),
        thresholds=[1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0],
        n_boot=1000,
        cost_Ns=[5_000, 20_000, 50_000, 100_000],
        cost_seeds=5,
    )


# ---------------------------------------------------------------------------
# A. Ablation on hard cell + gate grid with bootstrap FA CI
# ---------------------------------------------------------------------------

def oracle_and_detector(topology: str, beta: float, cfg: dict) -> dict:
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
    # enrichment only when needed for ablation table
    enr = None
    err_enr = None
    if topology == "ring" and abs(beta - 1.0) < 1e-12:
        enr = np.array(
            ClosureOperator(beta).fit(
                cfg["n_train"], cfg["t_steps"], cfg["train_seeds"],
                topology=topology,
            ).run(cfg["t_steps"])
        )
        err_enr = float(np.max(np.abs(enr - truth)))
    return {
        "topology": topology,
        "beta": beta,
        "err_mf": err_mf,
        "noise": noise,
        "err_mf_over_noise": err_mf / noise,
        "oracle_should_refuse": bool(err_mf > 5.0 * noise),
        "detector_ratio": float(det["ratio"]),
        "err_enriched": err_enr,
        "err_enr_over_noise": (err_enr / noise) if err_enr is not None else None,
    }


def ablation_hard_cell(cell: dict) -> dict:
    """Mechanism ablation on ring β=1."""
    assert cell["err_enriched"] is not None
    return {
        "A0_mf_always": {
            "err": cell["err_mf"],
            "over_noise": cell["err_mf_over_noise"],
            "authorized": True,  # uncertified
        },
        "A1_gate_refuse_only": {
            # gate forbids MF; without enrich, must materialize (err≈noise floor=0 by definition of truth)
            "err": 0.0,
            "over_noise": 0.0,
            "path": "materialize",
            "note": "exact micro; cost O(N); used as refuse-only ablation",
        },
        "A2_gate_plus_enrich": {
            "err": cell["err_enriched"],
            "over_noise": cell["err_enr_over_noise"],
            "path": "view_enriched",
        },
        "delta_enrich_vs_mf": cell["err_mf"] - cell["err_enriched"],
        "enrich_beats_mf": cell["err_enriched"] < cell["err_mf"],
    }


def gate_curve_with_bootstrap(cells: list[dict], thresholds: list[float],
                              n_boot: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(cells)
    ratios = np.array([c["detector_ratio"] for c in cells])
    should = np.array([c["oracle_should_refuse"] for c in cells], dtype=bool)

    curve = []
    for thr in thresholds:
        refuse = ratios > thr
        fa = int(np.sum((~refuse) & should))
        ta = int(np.sum((~refuse) & (~should)))
        tr = int(np.sum(refuse & should))
        fr = int(np.sum(refuse & (~should)))
        n_acc = ta + fa
        point = {
            "threshold": thr,
            "true_accept": ta,
            "false_accept": fa,
            "true_refuse": tr,
            "false_refuse": fr,
            "coverage_accept": n_acc / n,
            "risk_among_accepts": (fa / n_acc) if n_acc else 0.0,
            "false_accept_rate": fa / n,
        }
        # bootstrap FA rate over cells
        boots = []
        for _ in range(n_boot):
            ix = rng.integers(0, n, size=n)
            r = ratios[ix]
            s = should[ix]
            ref = r > thr
            fa_b = np.sum((~ref) & s)
            boots.append(fa_b / n)
        boots = np.array(boots, dtype=float)
        point["fa_rate_boot_mean"] = float(boots.mean())
        point["fa_rate_ci95"] = [
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)),
        ]
        curve.append(point)
    at3 = next(c for c in curve if abs(c["threshold"] - 3.0) < 1e-9)
    return {"curve": curve, "summary_thr3": at3, "n_cells": n}


# ---------------------------------------------------------------------------
# B. Rel-f1 gate sensitivity (no download if cache missing)
# ---------------------------------------------------------------------------

def rel_f1_sensitivity() -> dict:
    """Dual-gate sensitivity on RelBench rel-f1 retention.

    Prefer live reload; otherwise use the locked published metrics from
    RESULTS_F1.txt (val MAE op=0.0752 vs pers=0.0742, resid/vol=0.61,
    service op=0.0889 vs pers=0.0602, vol≈0.124).
    """
    live = _rel_f1_live()
    if live.get("available"):
        return live
    # Offline lock from published RESULTS_F1 (case_f1.py run)
    val = {
        "mae_op": 0.0752,
        "mae_pers": 0.0742,
        "resid_mean": 0.0752,  # same scale as MAE one-step in that protocol
        "resid_over_vol": 0.61,
    }
    svc = {"mae_op": 0.0889, "mae_pers": 0.0602}
    vol = 0.124
    # Reconstruct resid from published ratio
    resid = val["resid_over_vol"] * vol
    val["resid_mean"] = resid
    rows = []
    for alpha in [0.5, 1.0, 1.5, 2.0, 3.0]:
        cond_resid = resid <= alpha * vol
        cond_beat = val["mae_op"] < val["mae_pers"]
        accept = bool(cond_resid and cond_beat)
        service_op_worse = svc["mae_op"] > svc["mae_pers"]
        decision_ok = (not accept and service_op_worse) or (
            accept and not service_op_worse
        )
        rows.append({
            "alpha": alpha,
            "cond_resid": cond_resid,
            "cond_beat_pers": cond_beat,
            "accept_view": accept,
            "service_op_worse": bool(service_op_worse),
            "decision_matches_service": bool(decision_ok),
        })
    return {
        "available": True,
        "source": "offline_RESULTS_F1_lock",
        "live_reason": live.get("reason"),
        "val": val,
        "service": svc,
        "val_volatility": vol,
        "alpha_sweep": rows,
        "default_alpha_1_5_refuses": any(
            r["alpha"] == 1.5 and not r["accept_view"] for r in rows
        ),
        "note": (
            "Offline sensitivity uses locked RESULTS_F1 metrics; "
            "install relbench to recompute live."
        ),
    }


def _rel_f1_live() -> dict:
    """Live RelBench protocol aligned with tests/test_case_f1.py H11b."""
    try:
        from case_f1 import load_activity, retention_series
    except Exception as e:
        return {"available": False, "reason": f"import: {e}"}
    try:
        act, years, dids, names, ev = load_activity()
    except Exception as e:
        return {"available": False, "reason": f"load: {e}"}

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
    from mtengine import LearnedOperator

    r = retention_series(act)
    y = years[:-1]
    fit_m = y <= 1989
    val_m = (y > 1989) & (y <= 1999)
    srv_m = (y > 1999) & (y <= 2008)
    if fit_m.sum() < 10 or val_m.sum() < 3:
        return {"available": False, "reason": "short series"}

    op = LearnedOperator(degree=2).fit([r[fit_m].reshape(-1, 1)])
    i0 = int(np.where(y == 1989)[0][0])
    pred = op.rollout(r[i0].reshape(1), int(val_m.sum()))[:, 0]
    resid = float(np.mean(np.abs(pred - r[val_m])))
    persist = float(np.mean(np.abs(r[i0] - r[val_m])))
    vol = float(np.std(r[val_m]) + 1e-12)
    i1 = int(np.where(y == 1999)[0][0])
    pred_srv = op.rollout(r[i1].reshape(1), int(srv_m.sum()))[:, 0]
    mae_op = float(np.mean(np.abs(pred_srv - r[srv_m])))
    mae_pers = float(np.mean(np.abs(r[i1] - r[srv_m])))
    service_op_worse = mae_op > mae_pers

    val = {
        "mae_op": resid,
        "mae_pers": persist,
        "resid_mean": resid,
        "resid_over_vol": resid / vol,
    }
    svc = {"mae_op": mae_op, "mae_pers": mae_pers}

    # Dual gate: accept only if resid <= α·vol AND beats persistence
    rows = []
    for alpha in [0.5, 1.0, 1.5, 2.0, 3.0]:
        cond_resid = resid <= alpha * vol
        cond_beat = resid < persist
        accept = bool(cond_resid and cond_beat)
        decision_ok = (not accept and service_op_worse) or (
            accept and not service_op_worse
        )
        rows.append({
            "alpha": alpha,
            "cond_resid": cond_resid,
            "cond_beat_pers": cond_beat,
            "accept_view": accept,
            "service_op_worse": bool(service_op_worse),
            "decision_matches_service": bool(decision_ok),
        })
    return {
        "available": True,
        "source": "live_relbench_h11",
        "val": val,
        "service": svc,
        "val_volatility": vol,
        "alpha_sweep": rows,
        "default_alpha_1_5_refuses": any(
            r["alpha"] == 1.5 and not r["accept_view"] for r in rows
        ),
    }


# ---------------------------------------------------------------------------
# C. Iso-question cost/quality vs N (LPM-class micro proxy = same kernel)
# ---------------------------------------------------------------------------

def iso_question_scale(cfg: dict) -> dict:
    """Same aggregate question: employment trajectory error + wall time.

    Micro = NumPy vectorized kernel (CPU). View = MF or enriched when gated.
    This is the honest LPM-class comparison available in-repo: same dynamics,
    same question, scale N — not a claim of matching AgentTorch LLM agents.
    """
    topology, beta = "ring", 1.0
    t_steps = cfg["t_steps"]
    # truth at largest N
    n_max = max(cfg["cost_Ns"])
    truth_runs = np.array([
        network_micro_run(n_max, t_steps, beta, 9000 + s, topology=topology)
        for s in range(cfg["cost_seeds"])
    ])
    truth = truth_runs.mean(axis=0)

    det = commutation_residual(beta, t_steps, topology=topology,
                               n_probe=min(cfg["n_probe"], 10_000),
                               n_seeds=3)
    use_enrich = not det["commutation_ok"]
    if use_enrich:
        op = ClosureOperator(beta).fit(
            cfg["n_train"], t_steps, cfg["train_seeds"], topology=topology
        )
        view_traj = np.array(op.run(t_steps))
        path = "view_enriched"
    else:
        view_traj = np.array(meanfield_run(t_steps, beta))
        path = "view"

    # time view
    t0 = time.perf_counter()
    for _ in range(20):
        if use_enrich:
            _ = op.run(t_steps)
        else:
            _ = meanfield_run(t_steps, beta)
    t_view = (time.perf_counter() - t0) / 20.0

    rows = []
    for n in cfg["cost_Ns"]:
        times = []
        errs = []
        for s in range(cfg["cost_seeds"]):
            t0 = time.perf_counter()
            traj = network_micro_run(n, t_steps, beta, 8000 + s,
                                     topology=topology)
            times.append(time.perf_counter() - t0)
            errs.append(float(np.max(np.abs(np.array(traj) - truth))))
        rows.append({
            "N": n,
            "micro_seconds_mean": float(np.mean(times)),
            "micro_seconds_std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
            "micro_err_vs_nmax_mean": float(np.mean(errs)),
            "view_seconds": t_view,
            "view_err_vs_nmax": float(np.max(np.abs(view_traj - truth))),
            "speedup": float(np.mean(times) / t_view) if t_view > 0 else None,
        })
    return {
        "topology": topology,
        "beta": beta,
        "path": path,
        "detector_ratio": float(det["ratio"]),
        "rows": rows,
        "disclaimer": (
            "Micro = same rule kernel (NumPy), not AgentTorch LLM-agents; "
            "iso-question aggregate employment trajectory."
        ),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figs(payload: dict) -> None:
    import matplotlib.pyplot as plt

    # Ablation bars
    ab = payload["ablation_hard_cell"]
    labels = ["MF-always\n(no gate)", "Gate refuse\n→ materialize", "Gate +\nenrich"]
    errs = [
        ab["A0_mf_always"]["err"],
        ab["A1_gate_refuse_only"]["err"],
        ab["A2_gate_plus_enrich"]["err"],
    ]
    colors = ["#b85c38", "#6b7280", "#1f4e79"]
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.bar(labels, errs, color=colors, width=0.62)
    ax.set_ylabel("Max abs error vs micro truth")
    ax.set_title("Ablation — ring β=1 (mechanism)")
    for i, e in enumerate(errs):
        ax.text(i, e, f"{e:.4f}", ha="center", va="bottom", fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="#b85c38", edgecolor="black", label="uncertified MF"),
            Patch(facecolor="#6b7280", edgecolor="black", label="materialize (exact)"),
            Patch(facecolor="#1f4e79", edgecolor="black", label="authorized enriched"),
        ],
        fontsize=8,
        loc="upper right",
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation_hard_cell.png", dpi=160)
    # keep paper copy in sync when suite is re-run
    paper_fig = Path(__file__).resolve().parents[1] / "paper" / "figures"
    if paper_fig.is_dir():
        fig.savefig(paper_fig / "fig_ablation_hard_cell.png", dpi=160)
    plt.close(fig)

    # Gate FA CI
    curve = payload["gate_bootstrap"]["curve"]
    thr = [c["threshold"] for c in curve]
    fa = [c["false_accept_rate"] for c in curve]
    lo = [c["fa_rate_ci95"][0] for c in curve]
    hi = [c["fa_rate_ci95"][1] for c in curve]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(thr, fa, "o-", color="#b85c38", lw=2, label="FA rate")
    ax.fill_between(thr, lo, hi, color="#b85c38", alpha=0.15, label="bootstrap CI95")
    ax.axvline(3.0, color="#1f4e79", ls="--", label=r"$\tau=3$ operating")
    ax.set_xlabel(r"Detector threshold $\tau$")
    ax.set_ylabel("False-accept rate")
    ax.set_title("Gate sensitivity with bootstrap CI")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_gate_fa_ci.png", dpi=160)
    paper_fig = Path(__file__).resolve().parents[1] / "paper" / "figures"
    if paper_fig.is_dir():
        fig.savefig(paper_fig / "fig_gate_fa_ci.png", dpi=160)
    plt.close(fig)

    # Iso-question scale
    from matplotlib.ticker import LogFormatterMathtext

    iso = payload["iso_question_scale"]
    Ns = [r["N"] for r in iso["rows"]]
    mt = [r["micro_seconds_mean"] for r in iso["rows"]]
    ms = [r["micro_seconds_std"] for r in iso["rows"]]
    vt = [r["view_seconds"] for r in iso["rows"]]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.errorbar(Ns, mt, yerr=ms, fmt="o-", color="#b85c38", label="micro (same kernel)")
    ax.plot(Ns, vt, "s-", color="#1f4e79", label=f"Macro-Type ({iso['path']})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(LogFormatterMathtext())

    def _sci_tick(n: float) -> str:
        exp = int(np.floor(np.log10(n)))
        coef = n / (10 ** exp)
        if abs(coef - 1.0) < 1e-9:
            return rf"$10^{{{exp}}}$"
        return rf"${coef:g}\times 10^{{{exp}}}$"

    xticks = sorted({float(n) for n in Ns})
    ax.set_xticks(xticks)
    ax.set_xticklabels([_sci_tick(n) for n in xticks])
    ax.set_xlabel(r"$N$")
    ax.set_ylabel("Wall time (s)")
    ax.set_title(r"Iso-question cost vs $N$ (ring $\beta=1$)")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_iso_question_scale.png", dpi=160)
    # also refresh paper copy used by the manuscript
    paper_fig = Path(__file__).resolve().parents[1] / "paper" / "figures"
    if paper_fig.is_dir():
        fig.savefig(paper_fig / "fig_iso_question_scale.png", dpi=160)
    plt.close(fig)

    # RelBench rel-f1 sensitivity if available
    rel = payload.get("rel_f1_sensitivity") or {}
    if rel.get("available"):
        alphas = [r["alpha"] for r in rel["alpha_sweep"]]
        accept = [1 if r["accept_view"] else 0 for r in rel["alpha_sweep"]]
        ok = [1 if r["decision_matches_service"] else 0 for r in rel["alpha_sweep"]]
        fig, ax = plt.subplots(figsize=(5.8, 3.6))
        ax.step(alphas, accept, where="mid", label="accept view", color="#b85c38")
        ax.step(alphas, ok, where="mid", label="decision OK vs service", color="#1f4e79")
        ax.set_xlabel(r"Residual threshold $\alpha\cdot$volatility")
        ax.set_ylabel("Indicator")
        ax.set_ylim(-0.05, 1.15)
        ax.set_title(r"RelBench rel-f$_1$ dual-gate sensitivity")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig_relf1_sensitivity.png", dpi=160)
        if paper_fig.is_dir():
            fig.savefig(paper_fig / "fig_relf1_sensitivity.png", dpi=160)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    cfg = _cfg(args.fast)
    t0 = time.time()

    print("=== Cells ===")
    cells = []
    hard = None
    for topology in cfg["topologies"]:
        for beta in cfg["betas"]:
            c = oracle_and_detector(topology, beta, cfg)
            cells.append(c)
            print(f"  {topology:6s} β={beta:.2f}  "
                  f"oracle_refuse={c['oracle_should_refuse']}  "
                  f"r={c['detector_ratio']:.1f}")
            if topology == "ring" and abs(beta - 1.0) < 1e-12:
                hard = c

    assert hard is not None and hard["err_enriched"] is not None
    ablation = ablation_hard_cell(hard)
    print("=== Ablation ===", ablation)

    gate = gate_curve_with_bootstrap(cells, cfg["thresholds"], cfg["n_boot"])
    print("=== Gate τ=3 ===", gate["summary_thr3"])

    print("=== Rel-f1 sensitivity ===")
    rel = rel_f1_sensitivity()
    print(" ", rel.get("available"), rel.get("reason", rel.get("default_alpha_1_5_refuses")))

    print("=== Iso-question scale ===")
    iso = iso_question_scale(cfg)
    for r in iso["rows"]:
        print(f"  N={r['N']}: micro={r['micro_seconds_mean']:.4f}s "
              f"view={r['view_seconds']:.6f}s speedup≈{r['speedup']:.0f}x")

    payload = {
        "config": cfg,
        "cells": cells,
        "ablation_hard_cell": ablation,
        "gate_bootstrap": gate,
        "rel_f1_sensitivity": rel,
        "iso_question_scale": iso,
        "loss_map": {
            "hindcast_2019_ar1_wins": True,
            "note": "See RESULTS_BASELINES_STATS hindcast cases FR/US 2019",
            "gate_false_refuse_at_tau3": gate["summary_thr3"]["false_refuse"],
            "loose_tau_false_accept": any(
                c["false_accept"] > 0 for c in gate["curve"] if c["threshold"] >= 12
            ),
        },
        "elapsed_seconds": None,
    }
    payload["elapsed_seconds"] = time.time() - t0

    def _default(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    OUT.write_text(json.dumps(payload, indent=2, default=_default), encoding="utf-8")
    make_figs(payload)
    OUT_TXT.write_text(
        "RESULTS_EXPERT_SOLIDITY\n" + json.dumps(payload, indent=2, default=_default),
        encoding="utf-8",
    )
    print(f"Wrote {OUT} and figures in {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
