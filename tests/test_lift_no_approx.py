"""No-approximation lifts: doubt → materialize, never soft serve."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "poc"))

from mtengine import CommutationDetector, MacroValue
from lift_no_approx import (
    employment_view,
    make_mv,
    mf_operator,
    T,
)


@pytest.mark.unit
def test_easy_still_authorized_under_strict_panels():
    mv = make_mv(0.0, n=20_000, strict=True).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    ans = mv.query("employment", reduce=lambda p: float(p[0]))
    assert ans.certificate.path == "view"
    assert ans.certificate.no_approx is True
    assert ans.certificate.panels_agree is True
    assert ans.certificate.seed_stable is True


@pytest.mark.unit
def test_hard_mf_never_soft_served():
    mv = make_mv(1.0, n=20_000, strict=True).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(1.0))
    ans = mv.query("employment", reduce=lambda p: float(p[0]))
    # without enrich: must materialize (exact), not a soft MF number
    assert ans.certificate.path == "materialize"
    assert ans.certificate.exact is True
    assert ans.certificate.no_approx is True


@pytest.mark.unit
def test_chunked_hard_full_materialize():
    mv = make_mv(1.0, n=15_000, strict=True).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(1.0))
    ans = mv.query_chunked("employment", chunk_size=10,
                           reduce=lambda p: float(p[0]))
    assert ans.certificate.path == "materialize"
    assert ans.certificate.exact is True
    assert "no-approx" in ans.certificate.detail


@pytest.mark.unit
def test_unbound_view_raises_c17():
    mv = make_mv(0.0, n=5_000, strict=False).evolve(10)
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    with pytest.raises(KeyError, match="not bound"):
        mv.query("other_functional")


@pytest.mark.unit
def test_tiny_probe_refuses_c11():
    from model_network import INIT_UNEMP
    from lift_no_approx import RingKernel

    det = CommutationDetector(
        n_probe=50, min_n_probe=1000, multi_panel=1, seed_batches=1,
    )
    rng = np.random.default_rng(0)
    mv = MacroValue(
        {"employed": rng.random(3_000) > INIT_UNEMP},
        RingKernel(0.0), seed=0, detector=det,
    ).evolve(20)
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    ans = mv.query("employment", reduce=lambda p: float(p[0]))
    assert ans.certificate.path == "materialize"
    assert ans.certificate.exact is True


@pytest.mark.unit
def test_chunked_easy_stays_authorized():
    mv = make_mv(0.0, n=15_000, strict=True).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    ans = mv.query_chunked("employment", chunk_size=10,
                           reduce=lambda p: float(p[0]))
    assert ans.certificate.path == "view"
    assert ans.certificate.recert_horizon == 10
    assert ans.certificate.no_approx is True


@pytest.mark.unit
def test_duty_cycle_helper_counts_paths():
    d = MacroValue.duty_cycle(["view", "materialize", "view_enriched", "materialize"])
    assert d["frac_materialize"] == 0.5
    assert d["frac_authorized_view"] == 0.5


@pytest.mark.unit
def test_lift_no_approx_artifact_if_present():
    path = ROOT / "poc" / "RESULTS_LIFT_NO_APPROX.json"
    if not path.exists():
        pytest.skip("run poc/lift_no_approx.py first")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "no soft approximation" in data["contract"]
    assert data["cases"]["easy_beta0"]["path"] == "view"
    assert data["cases"]["c11_tiny_probe_refuses"]["path"] == "materialize"
