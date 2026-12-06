"""Locks for top-tier level-up: refresh IVM-lite + expanded empirics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "poc"))

from mtengine import AnalyticOperator, CommutationDetector, MacroValue, View
from model_network import INIT_UNEMP


class _IdKernel:
    def init(self, source, rng):
        return {"x": source["x"].astype(float).copy()}

    def step(self, state, t, rng):
        return {"x": state["x"]}


def _mean_view():
    return View("mean", lambda s: np.array([float(s["x"].mean())]))


@pytest.mark.unit
def test_refresh_delta_invalidates_and_materialize_sees_update():
    rng = np.random.default_rng(0)
    x = rng.random(200)
    mv = MacroValue({"x": x}, _IdKernel(), seed=0,
                    detector=CommutationDetector(n_probe=50, n_seeds=2,
                                                 multi_panel=1, seed_batches=1,
                                                 min_n_probe=10))
    mv.bind_view(_mean_view())
    mv.evolve(1)
    ans0 = mv.query("mean", reduce=lambda p: float(p[0]))
    assert abs(ans0.value - float(x.mean())) < 1e-9

    x2 = x.copy()
    x2[:50] = 0.0
    mv.refresh(delta={"x": x2})
    # authorization invalidated
    assert mv._bindings["mean"].checked_t == -1
    ans1 = mv.query("mean", reduce=lambda p: float(p[0]))
    assert abs(ans1.value - float(x2.mean())) < 1e-9
    assert ans1.certificate.path == "materialize"
    assert ans1.certificate.exact is True


@pytest.mark.unit
def test_refresh_append_grows_n():
    x = np.ones(100)
    mv = MacroValue({"x": x}, _IdKernel(), seed=1,
                    detector=CommutationDetector(n_probe=20, n_seeds=2,
                                                 multi_panel=1, seed_batches=1,
                                                 min_n_probe=5))
    assert mv.n == 100
    mv.refresh(append_rows={"x": np.zeros(25)})
    assert mv.n == 125
    state, cert = mv.materialize()
    assert state["x"].shape[0] == 125
    assert cert.exact


@pytest.mark.unit
def test_levelup_artifact_invariants_if_present():
    p = ROOT / "poc" / "RESULTS_LEVELUP_TOP_TIER.json"
    if not p.exists():
        pytest.skip("run poc/levelup_top_tier.py first")
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["network_grid"]["n_cells"] >= 7
    assert d["network_grid"]["false_accept_plain_view"] == 0
    assert d["hindcast"]["n_cases"] >= 4
    # ETS/ARIMA bake-off present on at least one case
    case0 = next(c for c in d["hindcast"]["cases"] if "crps" in c)
    assert "ets_holt" in case0["crps"] and "arima111" in case0["crps"]


@pytest.mark.unit
def test_levelup_figures_exist_if_generated():
    for name in (
        "fig_levelup_hindcast_ranks.png",
        "fig_levelup_network_grid.png",
    ):
        p = ROOT / "poc" / "figures" / name
        if not p.exists():
            pytest.skip("run levelup_top_tier.py to generate figures")
        assert p.stat().st_size > 500
