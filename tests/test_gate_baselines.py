"""Smoke tests for gate risk-coverage + baselines helpers (no heavy compute)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

POC = Path(__file__).resolve().parents[1] / "poc"
sys.path.insert(0, str(POC))

from baselines_and_stats import kendall_tau, _ensemble_crps, _ar1_fan  # noqa: E402


def test_kendall_tau_perfect():
    a = ["a", "b", "c"]
    assert kendall_tau(a, a) == 1.0


def test_kendall_tau_reversed():
    a = ["a", "b", "c"]
    b = ["c", "b", "a"]
    assert kendall_tau(a, b) == -1.0


def test_ensemble_crps_persistence_zero_error():
    truth = np.array([0.1, 0.1, 0.1])
    fan = np.tile(0.1, (50, 3))
    assert _ensemble_crps(fan, truth) < 1e-12


def test_ar1_fan_shape():
    train = np.linspace(0.05, 0.12, 30)
    fan = _ar1_fan(train, horizon=5, n_futures=20, seed=0)
    assert fan.shape == (20, 5)
    assert np.all(fan > 0)
