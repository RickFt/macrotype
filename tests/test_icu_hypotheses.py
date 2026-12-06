"""Minimal locks for health-paper hypotheses H-ICU1/2/4/7 (synthetic ICU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

POC = Path(__file__).resolve().parents[1] / "poc"
sys.path.insert(0, str(POC))

from model_icu import (  # noqa: E402
    ClosureAliveOperator,
    commutation_residual,
    icu_micro_run,
    meanfield_ok,
)

T = 40
N = 20_000


def test_h_icu1_frontier_ring_beta1_breaks():
    """On ring, β=1, MF error on ok-rate >> MC noise; β=0 stays small."""
    seeds = [1000, 1001, 1002]
    def truth(beta):
        runs = np.array([
            icu_micro_run(N, T, beta, s, topology="ring", policy="P0", series="ok")
            for s in seeds
        ])
        return runs.mean(axis=0), float(runs.std(axis=0, ddof=1).max())

    t0, n0 = truth(0.0)
    t1, n1 = truth(1.0)
    mf0 = np.array(meanfield_ok(T, 0.0, policy="P0"))
    mf1 = np.array(meanfield_ok(T, 1.0, policy="P0"))
    err0 = float(np.max(np.abs(mf0 - t0)))
    err1 = float(np.max(np.abs(mf1 - t1)))
    assert err0 <= 3.0 * n0 + 1e-3
    assert err1 > 5.0 * n1


def test_h_icu2_detector_without_grand_truth():
    ok = commutation_residual(0.0, T, topology="ring", policy="P0",
                              n_probe=N, n_seeds=3, on="ok")
    bad = commutation_residual(1.0, T, topology="ring", policy="P0",
                               n_probe=N, n_seeds=3, on="ok")
    assert ok["commutation_ok"] is True
    assert bad["commutation_ok"] is False


def test_h_icu3_enrich_beats_mf_when_broken():
    seeds = [100, 101, 102]
    truth = np.array([
        icu_micro_run(N, T, 1.0, s, topology="ring", policy="P0", series="ok")
        for s in [1000, 1001, 1002]
    ]).mean(axis=0)
    mf = np.array(meanfield_ok(T, 1.0, policy="P0"))
    enr = np.array(
        ClosureAliveOperator(1.0)
        .fit(N, T, seeds, topology="ring", policy="P0")
        .run(T, series="ok")
    )
    assert float(np.max(np.abs(enr - truth))) < float(np.max(np.abs(mf - truth))) / 3.0


def test_h_icu4_policy_ranking_alive():
    """P_staff ≥ P_early ≥ P_late ≥ P0 on final alive (paired seeds)."""
    finals = {}
    for i, p in enumerate(["P0", "P_late", "P_early", "P_staff"]):
        runs = [
            icu_micro_run(N, T, 1.0, 2000 + i * 10 + k,
                          topology="ring", policy=p, series="alive")
            for k in range(3)
        ]
        finals[p] = float(np.mean([r[-1] for r in runs]))
    assert finals["P_staff"] >= finals["P_early"] >= finals["P_late"] >= finals["P0"]


def test_h_icu7_subgroup_scope():
    g = commutation_residual(0.0, T, topology="random", policy="P_early",
                             n_probe=N, n_seeds=3, on="ok")
    s = commutation_residual(1.0, T, topology="ring", policy="P0",
                             n_probe=N, n_seeds=3, on="ok")
    assert g["commutation_ok"] is True
    assert s["commutation_ok"] is False
