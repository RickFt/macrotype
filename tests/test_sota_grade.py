"""SOTA-grade locks: numeric head-to-heads, not merely 'file exists'.

Aligned with NeurIPS/ICML/VLDB experiment norms for a methods paper:
  - named baselines present on every iso-question cell
  - explicit wins AND losses locked with magnitudes
  - ablation ordering
  - risk–coverage monotonicity + FA at loose τ
  - cost scaling direction
  - live smoke (engine) so claims are not JSON-only

This still does *not* claim AgentTorch-LLM or Chronos-Bolt bake-offs.
"""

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


def _compare() -> dict:
    p = POC / "RESULTS_COMPARE_SOTA.json"
    assert p.exists(), "run poc/compare_sota.py"
    return json.loads(p.read_text(encoding="utf-8"))


def _expert() -> dict:
    p = POC / "RESULTS_EXPERT_SOLIDITY.json"
    assert p.exists(), "run poc/expert_solidity_suite.py"
    return json.loads(p.read_text(encoding="utf-8"))


def _cell(label: str) -> dict:
    cells = {c["label"]: c for c in _compare()["A_network"]["cells"]}
    assert label in cells, label
    return cells[label]


REQUIRED_METHODS = (
    "macrotype_gated",
    "meanfield_always",
    "edmd_ungated",
    "markovflee_style_count_macro",
    "reduced_N_1k",
    "micro_noise_floor",
)


# ---------------------------------------------------------------------------
# Network iso-question vs alternatives
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_sota_every_cell_has_named_baselines():
    for c in _compare()["A_network"]["cells"]:
        for m in REQUIRED_METHODS:
            assert m in c["methods"], f"{c['label']} missing {m}"


@pytest.mark.unit
def test_sota_hard_ring_gated_enrich_beats_mf_edmd_reduced():
    c = _cell("hard_ring_b1")
    mt = c["methods"]["macrotype_gated"]
    assert mt["path"] == "view_enriched"
    assert c["best_method"] == "macrotype_gated"
    assert c["macrotype_rank_among_methods"] == 1
    assert mt["err"] < c["methods"]["meanfield_always"]["err"] * 0.2
    assert mt["err"] < c["methods"]["edmd_ungated"]["err"]
    assert mt["err"] < c["methods"]["reduced_N_1k"]["err"]
    # MF is catastrophically wrong on this cell
    assert c["methods"]["meanfield_always"]["err"] > 10 * c["noise"]


@pytest.mark.unit
def test_sota_mid_ring_honest_loss_to_edmd():
    c = _cell("mid_ring_b05")
    assert c["best_method"] == "edmd_ungated"
    assert c["macrotype_rank_among_methods"] >= 2
    assert (
        c["methods"]["edmd_ungated"]["err"]
        < c["methods"]["macrotype_gated"]["err"]
    )


@pytest.mark.unit
def test_sota_easy_cell_authorized_view():
    c = _cell("easy_random_b0")
    assert c["methods"]["macrotype_gated"]["path"] == "view"
    assert c["macrotype_rank_among_methods"] == 1


# ---------------------------------------------------------------------------
# Hindcast / futures / rel-f1
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_sota_hindcast_2014_win_2019_loss():
    cases = {c["case"]: c for c in _compare()["B_hindcast"]["cases"]}
    for key in ("FR/2014", "US/2014"):
        row = cases[key]
        assert row["best"] == "macrotype_operator"
        assert row["macrotype_rank"] == 1
        assert row["crps"]["macrotype_operator"] <= row["crps"]["ar1"]

    for key in ("FR/2019", "US/2019"):
        row = cases[key]
        assert row["best"] == "ar1"  # honest SOTA loss
        assert row["macrotype_rank"] >= 2
        assert row["crps"]["ar1"] < row["crps"]["macrotype_operator"]


@pytest.mark.unit
def test_sota_futures_vs_adversarial_control():
    fut = _compare()["C_futures"]
    assert fut["mean_tau_macrotype"] >= 0.99
    assert fut["mean_tau_adversarial"] <= -0.99


@pytest.mark.unit
def test_sota_relf1_refuse_beats_always_serve_logic():
    rel = _compare()["D_relf1"]
    assert rel["available"] and rel["gate_refuses"]
    assert rel["always_serve_worse_than_pers"] is True
    serve = rel["methods"]["always_serve_operator"]["service_mae"]
    pers = rel["methods"]["persistence"]["service_mae"]
    assert serve > pers
    assert rel["methods"]["macrotype_gate"]["action"] == "refuse"


@pytest.mark.unit
def test_sota_winloss_mentions_agenttorch_scope_limit():
    losses = " ".join(_compare()["win_loss"]["losses"]).lower()
    assert "agenttorch" in losses or "llm" in losses


@pytest.mark.unit
def test_sota_cost_scale_view_beats_numpy_at_large_n():
    rows = _compare()["A_network"]["cost_scale"]
    last = rows[-1]
    assert last["N"] >= 50_000
    assert last["speedup_vs_numpy"] > 10
    assert last["macrotype_view_s"] < last["micro_numpy_s"]


# ---------------------------------------------------------------------------
# Ablation + gate curve (expert suite)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_sota_ablation_three_way_ordering():
    ab = _expert()["ablation_hard_cell"]
    assert ab["A0_mf_always"]["err"] > ab["A2_gate_plus_enrich"]["err"]
    assert ab["A1_gate_refuse_only"]["path"] == "materialize"
    assert ab["A2_gate_plus_enrich"]["path"] == "view_enriched"
    assert ab["A2_gate_plus_enrich"]["over_noise"] < 2.0
    assert ab["A0_mf_always"]["over_noise"] > 10.0


@pytest.mark.unit
def test_sota_gate_fa_monotone_and_appears_when_loose():
    curve = _expert()["gate_bootstrap"]["curve"]
    fas = [p["false_accept"] for p in curve]
    # nondecreasing FA as τ grows
    assert all(fas[i] <= fas[i + 1] for i in range(len(fas) - 1))
    assert _expert()["gate_bootstrap"]["summary_thr3"]["false_accept"] == 0
    assert max(fas) >= 1  # loose τ admits FA (loss map)


@pytest.mark.unit
def test_sota_iso_speedup_grows_with_n():
    rows = _expert()["iso_question_scale"]["rows"]
    assert len(rows) >= 2
    assert rows[-1]["speedup"] > rows[0]["speedup"]
    assert rows[-1]["view_seconds"] <= rows[0]["view_seconds"] * 5 + 1e-3


# ---------------------------------------------------------------------------
# Live engine smoke (not JSON-only) — SOTA papers run code
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_sota_live_hard_cell_never_serves_raw_mf():
    """Live check: on ring β=1, gated query must not return uncertified MF path."""
    from lift_no_approx import employment_view, make_mv, mf_operator, T

    mv = make_mv(1.0, n=12_000, strict=True).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(1.0))
    ans = mv.query("employment", reduce=lambda p: float(p[0]),
                   enrich_on_refuse=True)
    # no-approx: either enriched authorized OR exact materialize — never plain view MF
    assert ans.certificate.path in ("view_enriched", "materialize")
    assert ans.certificate.path != "view"
    assert ans.certificate.no_approx is True


@pytest.mark.unit
def test_sota_live_easy_cheaper_path_exists():
    from lift_no_approx import employment_view, make_mv, mf_operator, T

    mv = make_mv(0.0, n=12_000, strict=True).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    ans = mv.query("employment", reduce=lambda p: float(p[0]))
    assert ans.certificate.path == "view"
    assert ans.certificate.exact is False  # authorized rewrite, model-relative
    assert ans.certificate.panels_agree is True


@pytest.mark.unit
def test_sota_new_figures_exist():
    for name in (
        "fig_noapprox_paths.png",
        "fig_noapprox_duty.png",
        "fig_lift_tau_star.png",
        "fig_lift_probe_ladder.png",
        "fig_lift_catalog.png",
        "fig_lift_breakeven.png",
        "fig_sota_network_err.png",
        "fig_sota_hindcast_crps.png",
        "fig_sota_winloss_board.png",
    ):
        p = POC / "figures" / name
        assert p.exists() and p.stat().st_size > 500, name
