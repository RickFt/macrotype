"""Baselines + stats missing for the Macro-Type paper.

1) Phase B: MF-always vs gated (enrich) vs reduced-N aggregation baseline
2) Futures: Kendall τ (macro vs micro ranks) + bootstrap CI over seeds
3) Hindcast: AR(1) fan CRPS vs Chronos operator / persistence

Usage:
    python baselines_and_stats.py
    python baselines_and_stats.py --fast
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
from futures import (
    CHOICES,
    explore,
    make_population,
    micro_future,
    sample_futures,
)
from hindcast import (
    _operator_fan,
    load_series,
)


def _ensemble_crps(fan: np.ndarray, truth: np.ndarray) -> float:
    """Mean CRPS over horizons for an ensemble fan vs a held-out path."""
    scores = []
    for h in range(truth.size):
        s = np.sort(fan[:, h])
        y = float(truth[h])
        term1 = float(np.mean(np.abs(s - y)))
        term2 = 0.5 * float(np.mean(np.abs(s[:, None] - s[None, :])))
        scores.append(term1 - term2)
    return float(np.mean(scores))

OUT = Path(__file__).with_name("RESULTS_BASELINES_STATS.json")
OUT_TXT = Path(__file__).with_name("RESULTS_BASELINES_STATS.txt")


def kendall_tau(rank_a: list[str], rank_b: list[str]) -> float:
    """Kendall τ-a on two total orders given as ranked name lists (best first)."""
    pos_a = {n: i for i, n in enumerate(rank_a)}
    pos_b = {n: i for i, n in enumerate(rank_b)}
    names = rank_a
    n = len(names)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s_a = np.sign(pos_a[names[i]] - pos_a[names[j]])
            s_b = np.sign(pos_b[names[i]] - pos_b[names[j]])
            if s_a == s_b:
                conc += 1
            else:
                disc += 1
    return (conc - disc) / (conc + disc) if (conc + disc) else 1.0


# ---------------------------------------------------------------------------
# 1) Phase B baselines
# ---------------------------------------------------------------------------

def phase_b_baselines(fast: bool) -> dict:
    print("\n=== Phase B baselines (ring β=1 hard cell) ===")
    t_steps = 40
    beta = 1.0
    topology = "ring"
    n_truth = 20_000 if fast else 50_000
    seeds = list(range(1000, 1003 if fast else 1008))
    train_seeds = [100, 101, 102]
    n_train = 5_000 if fast else 20_000
    n_reduced = 1_000  # "super-individual" / coarse aggregation proxy

    truth_runs = np.array([
        network_micro_run(n_truth, t_steps, beta, s, topology=topology)
        for s in seeds
    ])
    truth = truth_runs.mean(axis=0)
    noise = float(truth_runs.std(axis=0, ddof=1).max()) + 1e-12

    mf = np.array(meanfield_run(t_steps, beta))
    err_mf = float(np.max(np.abs(mf - truth)))

    # gated: if detector forbids, use enriched; else MF
    det = commutation_residual(beta, t_steps, topology=topology)
    if det["commutation_ok"]:
        gated = mf
        path = "view"
    else:
        gated = np.array(
            ClosureOperator(beta).fit(n_train, t_steps, train_seeds,
                                      topology=topology).run(t_steps)
        )
        path = "view_enriched"
    err_gated = float(np.max(np.abs(gated - truth)))

    # reduced-N aggregation baseline: average several small-N micros as "macro"
    reduced = np.array([
        network_micro_run(n_reduced, t_steps, beta, 7000 + s, topology=topology)
        for s in range(5)
    ]).mean(axis=0)
    err_reduced = float(np.max(np.abs(reduced - truth)))

    out = {
        "topology": topology,
        "beta": beta,
        "err_mf_always": err_mf,
        "err_gated": err_gated,
        "err_reduced_N": err_reduced,
        "noise_max": noise,
        "gated_path": path,
        "detector_ratio": float(det["ratio"]),
        "mf_over_noise": err_mf / noise,
        "gated_over_noise": err_gated / noise,
        "reduced_over_noise": err_reduced / noise,
        "gated_beats_mf": err_gated < err_mf,
        "gated_beats_reduced": err_gated < err_reduced,
    }
    print(f"  MF-always err={err_mf:.4f} ({err_mf/noise:.1f}×noise)")
    print(f"  gated[{path}] err={err_gated:.4f} ({err_gated/noise:.1f}×noise)")
    print(f"  reduced-N={n_reduced} err={err_reduced:.4f} "
          f"({err_reduced/noise:.1f}×noise)")
    return out


# ---------------------------------------------------------------------------
# 2) Futures Kendall τ
# ---------------------------------------------------------------------------

def futures_kendall(fast: bool) -> dict:
    print("\n=== Futures Kendall τ (macro vs micro ranks) ===")
    n_fut = 30 if fast else 50
    n_micro = 5_000 if fast else 20_000
    n_boot = 20 if fast else 40
    # Multiple shared future-sets (seeds) for stability
    taus = []
    for seed in range(7, 7 + (3 if fast else 6)):
        futures = sample_futures(n_fut, seed=seed)
        macro_reports = explore(futures, CHOICES)
        # lower unemployment better → ascending E_final
        macro_names = [
            r.choice.name
            for r in sorted(macro_reports, key=lambda r: r.summary()["E_final"])
        ]

        pop = make_population(n_micro, seed=100 + seed)
        micro_scores = {}
        for c in CHOICES:
            outs = [micro_future(pop, p, c, seed=10_000 + seed * 50 + i)
                    for i, p in enumerate(futures)]
            micro_scores[c.name] = float(np.mean([o.final_unemp for o in outs]))
        micro_names = [n for n, _ in sorted(micro_scores.items(), key=lambda kv: kv[1])]
        tau = kendall_tau(macro_names, micro_names)
        taus.append(tau)
        print(f"  seed={seed} τ={tau:.3f}  macro={macro_names}  micro={micro_names}")

    taus = np.array(taus)
    # bootstrap CI on the mean τ across seeds
    rng = np.random.default_rng(0)
    boots = np.array([
        float(rng.choice(taus, size=taus.size, replace=True).mean())
        for _ in range(n_boot)
    ])
    out = {
        "taus": taus.tolist(),
        "mean_tau": float(taus.mean()),
        "std_tau": float(taus.std(ddof=1)) if taus.size > 1 else 0.0,
        "ci95": [float(np.percentile(boots, 2.5)),
                 float(np.percentile(boots, 97.5))],
        "all_perfect": bool(np.allclose(taus, 1.0)),
    }
    print(f"  mean τ={out['mean_tau']:.3f}  CI95={out['ci95']}")
    return out


# ---------------------------------------------------------------------------
# 3) Hindcast AR(1) baseline
# ---------------------------------------------------------------------------

def _ar1_fan(train: np.ndarray, horizon: int, n_futures: int, seed: int,
             clip=(0.005, 0.60)) -> np.ndarray:
    """Gaussian AR(1) on levels: x_{t+1} = a + b x_t + ε."""
    x = train[:-1]
    y = train[1:]
    b, a = np.polyfit(x, y, 1)  # y ≈ b x + a
    resid = y - (a + b * x)
    rng = np.random.default_rng(seed)
    fan = np.empty((n_futures, horizon))
    for k in range(n_futures):
        psi = train[-1]
        for i in range(horizon):
            eps = float(rng.choice(resid)) if resid.size else 0.0
            psi = float(np.clip(a + b * psi + eps, clip[0], clip[1]))
            fan[k, i] = psi
    return fan


def hindcast_baselines(fast: bool) -> dict:
    print("\n=== Hindcast baselines (operator vs AR1 vs persistence) ===")
    # Use cached countries; skip download if missing
    cases = [
        ("FR", 2014, 5),
        ("US", 2014, 5),
        ("FR", 2019, 5),
        ("US", 2019, 5),
    ]
    n_fut = 400 if fast else 2000
    rows = []
    for country, cut, horizon in cases:
        try:
            years, vals = load_series(country)
        except Exception as e:
            print(f"  skip {country}: {e}")
            continue
        if cut not in set(years.tolist()):
            # cut is year; find index
            pass
        idx = int(np.where(years == cut)[0][0]) if cut in years else None
        if idx is None or idx < 15:
            print(f"  skip {country}/{cut}: short series")
            continue
        train = vals[: idx + 1]
        # held-out as far as data allow
        held_n = min(horizon, vals.size - (idx + 1))
        if held_n < 2:
            continue
        held = vals[idx + 1: idx + 1 + held_n]
        H = held_n
        op = _operator_fan(train, H, n_fut, seed=0)[:, :H]
        ar = _ar1_fan(train, H, n_fut, seed=0)[:, :H]
        pers = np.tile(train[-1], (n_fut, H))

        row = {
            "country": country,
            "cut": cut,
            "horizon": H,
            "crps_operator": _ensemble_crps(op, held),
            "crps_ar1": _ensemble_crps(ar, held),
            "crps_persistence": _ensemble_crps(pers, held),
        }
        row["operator_beats_ar1"] = row["crps_operator"] < row["crps_ar1"]
        row["operator_beats_pers"] = row["crps_operator"] < row["crps_persistence"]
        rows.append(row)
        print(f"  {country}/{cut} H={H}: op={row['crps_operator']:.4f} "
              f"AR1={row['crps_ar1']:.4f} pers={row['crps_persistence']:.4f}")
    return {"cases": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    payload = {
        "phase_b_baselines": phase_b_baselines(args.fast),
        "futures_kendall": futures_kendall(args.fast),
        "hindcast_baselines": hindcast_baselines(args.fast),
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
    OUT_TXT.write_text(
        "RESULTS_BASELINES_STATS\n"
        + json.dumps(payload, indent=2, default=_default),
        encoding="utf-8",
    )
    print(f"\nWrote {OUT} in {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
