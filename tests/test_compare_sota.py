"""Locks for RESULTS_COMPARE_SOTA win/loss honesty."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

POC = Path(__file__).resolve().parents[1] / "poc"


@pytest.mark.unit
def test_compare_sota_artifact():
    p = POC / "RESULTS_COMPARE_SOTA.json"
    assert p.exists(), "run poc/compare_sota.py"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert "win_loss" in d
    assert any("hard_ring" in w for w in d["win_loss"]["wins"])
    assert any("2019" in w or "ar1" in w.lower() for w in d["win_loss"]["losses"])
    assert d["C_futures"]["mean_tau_macrotype"] >= 0.99
    assert d["C_futures"]["mean_tau_adversarial"] <= -0.99
    rel = d["D_relf1"]
    assert rel.get("available") and rel.get("gate_refuses")


@pytest.mark.unit
def test_compare_figures():
    for name in (
        "fig_compare_network.png",
        "fig_compare_hindcast.png",
        "fig_compare_cost.png",
        "fig_compare_winloss.png",
    ):
        p = POC / "figures" / name
        assert p.exists() and p.stat().st_size > 500, name
