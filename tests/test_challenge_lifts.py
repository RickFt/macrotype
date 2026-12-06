"""Locks for challenge lifts (method preserved, gaps hardened)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
POC = ROOT / "poc"
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(POC))


def test_calibrate_tau_under_fa_budget_prefers_safe_tau():
    from challenge_lifts import calibrate_tau_under_fa_budget

    # 2 cells that must refuse (high ratio + oracle), 8 that are fine
    ratios = np.array([0.5, 1.0, 1.2, 1.5, 2.0, 2.5, 30.0, 40.0, 1.1, 0.8])
    should = np.array([False, False, False, False, False, False, True, True, False, False])
    out = calibrate_tau_under_fa_budget(
        ratios, should,
        thresholds=[1.0, 2.0, 3.0, 5.0, 12.0, 50.0],
        alpha=0.05, n_boot=300, seed=0,
    )
    assert out["tau_star"] is not None
    # τ=50 would false-accept the two hard cells → not admissible
    assert out["tau_star"] < 50.0
    assert out["chosen"]["admissible"] is True


def test_break_even_n_amortizes_probe():
    from challenge_lifts import break_even_n

    one = break_even_n(0.05, 2e-5, 1e-6, n_queries=1)
    many = break_even_n(0.05, 2e-5, 1e-6, n_queries=200)
    assert one["break_even_n"] > many["break_even_n"]
    assert many["break_even_n"] < 1000


def test_certificate_challenge_fields_default():
    from mtengine import Certificate

    c = Certificate(
        path="view", exact=False, eps=0.01, confidence=0.95,
        detector_ratio=1.0, seconds=0.01, usd=1e-6,
    )
    assert c.reference == "model_micro"
    assert c.pathwise_p95 is None
    assert c.recert_horizon is None


def test_detector_report_pathwise_fields():
    from mtengine import DetectorReport

    r = DetectorReport(
        ratio=1.0, noise=0.01, ok=True, n_probe=100, n_seeds=3,
        residual_vs_mean=0.01, pathwise_p95=0.012, pathwise_max=0.02,
        ok_pathwise=True,
    )
    assert r.ok_pathwise and r.pathwise_p95 <= r.pathwise_max


@pytest.mark.slow
def test_challenge_lifts_artifacts_if_present():
    path = POC / "RESULTS_CHALLENGE_LIFTS.json"
    if not path.exists():
        pytest.skip("run poc/challenge_lifts.py first")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "method_preserved" in data
    assert data["C1_C3_C10_tau_calibration"]["tau_star"] is not None
    assert "C2_probe_ladder" in data
