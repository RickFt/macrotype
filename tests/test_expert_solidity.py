"""Locks for expert-solidity RESULTS (ablations, CI, Rel-f1 sensitivity)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

POC = Path(__file__).resolve().parents[1] / "poc"


def _load() -> dict:
    p = POC / "RESULTS_EXPERT_SOLIDITY.json"
    assert p.exists(), "run poc/expert_solidity_suite.py first"
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.mark.unit
def test_ablation_enrich_beats_mf():
    ab = _load()["ablation_hard_cell"]
    assert ab["enrich_beats_mf"]
    assert ab["A2_gate_plus_enrich"]["err"] < ab["A0_mf_always"]["err"]
    assert ab["A2_gate_plus_enrich"]["over_noise"] < 3.0


@pytest.mark.unit
def test_gate_tau3_fa_zero_with_ci():
    s = _load()["gate_bootstrap"]["summary_thr3"]
    assert s["false_accept"] == 0
    assert s["fa_rate_ci95"][1] == 0.0


@pytest.mark.unit
def test_rel_f1_default_refuses_and_matches_service():
    rel = _load()["rel_f1_sensitivity"]
    assert rel["available"]
    assert rel["default_alpha_1_5_refuses"]
    row = next(r for r in rel["alpha_sweep"] if r["alpha"] == 1.5)
    assert not row["accept_view"]
    assert row["decision_matches_service"]


@pytest.mark.unit
def test_iso_question_view_faster_at_large_n():
    rows = _load()["iso_question_scale"]["rows"]
    last = rows[-1]
    assert last["view_seconds"] < last["micro_seconds_mean"]
    assert last["speedup"] > 1.0


@pytest.mark.unit
def test_loss_map_documented():
    lm = _load()["loss_map"]
    assert lm["hindcast_2019_ar1_wins"] is True
    assert lm["gate_false_refuse_at_tau3"] >= 1


@pytest.mark.unit
def test_expert_figures_exist():
    for name in (
        "fig_ablation_hard_cell.png",
        "fig_gate_fa_ci.png",
        "fig_iso_question_scale.png",
        "fig_relf1_sensitivity.png",
    ):
        p = POC / "figures" / name
        assert p.exists() and p.stat().st_size > 500, name
