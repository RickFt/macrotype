"""Locks for reality/SOTA adversarial challenges (round 2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POC = ROOT / "poc"
sys.path.insert(0, str(POC))


def test_c13_selectivenet_not_overclaimed():
    from challenge_reality_sota import c13_selectivenet_scope

    d = c13_selectivenet_scope()
    assert d["acceptable"] is True
    assert "SelectiveNet" in d["lift"] or "SelectiveNet" in d["sota_link"]


def test_c15_theory_gaps_documented():
    from challenge_reality_sota import c15_c19_c20_theory_systems_gaps

    g = c15_c19_c20_theory_systems_gaps()
    assert "C15_khudabukhsh_kl" in g
    assert "C19_banisch_orbits" in g
    assert "C20_dbsp_ivm" in g


@pytest.mark.slow
def test_reality_sota_artifacts_if_present():
    path = POC / "RESULTS_CHALLENGE_REALITY_SOTA.json"
    if not path.exists():
        pytest.skip("run poc/challenge_reality_sota.py first")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "honest_map" in data
    assert "C12_sticky_rollout" in data
