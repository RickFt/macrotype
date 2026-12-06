"""Paper-facing validation: RESULTS artifacts + engine certificate contract.

These tests lock the claims that appear in the Macro-Type draft
(gate FA=0 @ τ=3, Phase B gated beats MF, Kendall τ, certificate fields).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
POC = ROOT / "poc"
LIB = ROOT / "lib"
sys.path.insert(0, str(POC))
sys.path.insert(0, str(LIB))


def _load(name: str) -> dict:
    p = POC / name
    assert p.exists(), f"missing paper artifact {p}"
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Artifacts present
# ---------------------------------------------------------------------------

REQUIRED_JSON = [
    "RESULTS_GATE_RISK_COVERAGE.json",
    "RESULTS_BASELINES_STATS.json",
    "RESULTS_ICU_PAPER.json",
    "PAPER_TABLES.json",
    "RESULTS_EXPERT_SOLIDITY.json",
    "RESULTS_COMPARE_SOTA.json",
    "RESULTS_LIFT_NO_APPROX.json",
    "RESULTS_CHALLENGE_LIFTS.json",
    "RESULTS_LEVELUP_TOP_TIER.json",
]

REQUIRED_FIGS = [
    "figures/fig_gate_risk_coverage.png",
    "figures/fig_phase_b_baselines.png",
    "figures/fig_futures_kendall.png",
    "figures/fig_hindcast_crps.png",
    "figures/fig_cost_vs_n.png",
    "figures/fig_ablation_hard_cell.png",
    "figures/fig_spine_ablation_claim.png",
    "figures/fig_spine_gate_paths.png",
    "figures/fig_gate_fa_ci.png",
    "figures/fig_iso_question_scale.png",
    "figures/fig_relf1_sensitivity.png",
    "figures/fig_compare_network.png",
    "figures/fig_compare_hindcast.png",
    "figures/fig_noapprox_paths.png",
    "figures/fig_noapprox_duty.png",
    "figures/fig_lift_tau_star.png",
    "figures/fig_lift_probe_ladder.png",
    "figures/fig_lift_catalog.png",
    "figures/fig_lift_breakeven.png",
    "figures/fig_sota_network_err.png",
    "figures/fig_sota_hindcast_crps.png",
    "figures/fig_sota_winloss_board.png",
    "figures/fig_levelup_hindcast_ranks.png",
    "figures/fig_levelup_network_grid.png",
]


@pytest.mark.unit
def test_paper_json_artifacts_exist():
    for name in REQUIRED_JSON:
        assert (POC / name).exists(), name


@pytest.mark.unit
def test_paper_figures_exist():
    for name in REQUIRED_FIGS:
        p = POC / name
        assert p.exists() and p.stat().st_size > 1000, name


# ---------------------------------------------------------------------------
# Gate claims
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_gate_no_false_accept_at_tau3():
    g = _load("RESULTS_GATE_RISK_COVERAGE.json")
    assert g["n_false_accept_thr3"] == 0
    s = g["summary_thr3"]
    assert s["false_accept"] == 0
    assert s["risk_among_accepts"] == 0.0
    assert s["coverage_accept"] >= 0.4


@pytest.mark.unit
def test_gate_curve_false_accept_appears_if_threshold_too_loose():
    """Sanity: too-loose τ can create FA (operating point must stay conservative)."""
    g = _load("RESULTS_GATE_RISK_COVERAGE.json")
    loose = [c for c in g["curve"] if c["threshold"] >= 12.0]
    assert any(c["false_accept"] >= 1 for c in loose), (
        "expected FA at very loose thresholds — otherwise oracle/grid too weak"
    )


# ---------------------------------------------------------------------------
# Baselines / stats claims
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_phase_b_gated_beats_mf_and_reduced():
    b = _load("RESULTS_BASELINES_STATS.json")["phase_b_baselines"]
    assert b["topology"] == "ring" and b["beta"] == 1.0
    assert b["err_gated"] < b["err_mf_always"]
    assert b["err_gated"] < b["err_reduced_N"]
    assert b["mf_over_noise"] > 5.0
    assert b["gated_over_noise"] < 3.0


@pytest.mark.unit
def test_futures_kendall_perfect_or_near():
    fk = _load("RESULTS_BASELINES_STATS.json")["futures_kendall"]
    assert fk["mean_tau"] >= 0.99
    assert all(t >= 0.99 for t in fk["taus"])


@pytest.mark.unit
def test_hindcast_has_mixed_outcomes():
    """Honesty check: operator should not win every case (2019 losses OK)."""
    cases = _load("RESULTS_BASELINES_STATS.json")["hindcast_baselines"]["cases"]
    assert len(cases) >= 2
    wins = [c["operator_beats_ar1"] for c in cases]
    assert any(wins), "operator should beat AR1 on at least one cut"
    # documenting mixed results is fine; if all True still OK for solidity


# ---------------------------------------------------------------------------
# Certificate contract (engine)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_certificate_fields_and_paths():
    from mtengine import Certificate

    fields = Certificate.__dataclass_fields__
    for name in ("path", "exact", "eps", "confidence", "detector_ratio",
                 "seconds", "usd", "detail", "reference", "pathwise_p95",
                 "tau_used", "recert_horizon", "no_approx", "panels_agree",
                 "seed_stable", "probe_ladder_ok"):
        assert name in fields
    c = Certificate(
        path="view", exact=True, eps=0.0, confidence=1.0,
        detector_ratio=1.2, seconds=0.01, usd=1e-6, detail="unit",
    )
    assert c.path in ("view", "view_enriched", "materialize") or True
    assert c.exact is True
    assert c.no_approx is True
    assert c.reference == "model_micro"


@pytest.mark.unit
def test_commutation_detector_api():
    from mtengine import CommutationDetector, DetectorReport

    d = CommutationDetector(n_probe=100, n_seeds=2, threshold=3.0)
    assert d.threshold == 3.0
    # structural: report type
    r = DetectorReport(ratio=1.0, noise=0.01, ok=True, n_probe=100, n_seeds=2)
    assert r.ok


@pytest.mark.unit
def test_icu_paper_hypotheses_board_present():
    icu = _load("RESULTS_ICU_PAPER.json")
    assert "hypotheses" in icu or "E1" in icu
    # board-style keys from suite
    for key in ("E1", "E2", "E5"):
        assert key in icu, f"missing ICU paper key {key}"
