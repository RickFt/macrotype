"""Au-dela des limites : checkpoint moteur + auto-enrichissement.

1. Mur de materialisation — keep_checkpoint reprend sans rejouer DB0.
2. Couplage fort — si MF refuse, enrich_on_refuse tente une fermeture
   apprise ; le detecteur decide toujours (pas de soft number).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "poc"))

from mtengine import AnalyticOperator, CommutationDetector, MacroValue, View
from model_network import F0, INIT_UNEMP, RING_OFFSETS, delta_t

T = 40


class RingReferralKernel:
    def __init__(self, beta: float):
        self.beta = beta

    def init(self, source, rng):
        return {"employed": source["employed"].astype(bool)}

    def step(self, state, t, rng):
        emp = state["employed"]
        n = emp.size
        m = np.zeros(n)
        for o in RING_OFFSETS:
            m += np.roll(emp, o)
        m /= len(RING_OFFSETS)
        f = F0 * ((1.0 - self.beta) + self.beta * m)
        r = rng.random(n)
        sep = emp & (r < delta_t(float(t)))
        hired = ~emp & (r < f)
        return {"employed": (emp & ~sep) | hired}


def employment_view() -> View:
    def get(state):
        emp = state["employed"]
        m = np.zeros(emp.size)
        for o in RING_OFFSETS:
            m += np.roll(emp, o)
        m /= len(RING_OFFSETS)
        h = float(m[~emp].mean()) if (~emp).any() else 1.0
        return np.array([float(emp.mean()), h])
    return View("employment", get)


def mf_operator(beta: float) -> AnalyticOperator:
    def step(psi, t):
        e = psi[0]
        e2 = e * (1 - delta_t(float(t))) + (1 - e) * F0 * ((1 - beta) + beta * e)
        return np.array([e2, e2])
    return AnalyticOperator(step)


def make_value(beta: float, n: int = 40_000, seed: int = 7) -> MacroValue:
    rng = np.random.default_rng(seed)
    src = {"employed": rng.random(n) > INIT_UNEMP}
    return MacroValue(
        src, RingReferralKernel(beta), seed=seed,
        detector=CommutationDetector(n_probe=12_000, n_seeds=4),
    )


@pytest.mark.unit
def test_engine_checkpoint_resume_bit_identical():
    rng = np.random.default_rng(9)
    src = {"employed": rng.random(40_000) > INIT_UNEMP}
    ref = MacroValue(src, RingReferralKernel(1.0), seed=9).evolve(T + 8)
    s_ref, _ = ref.materialize()

    mv = MacroValue(src, RingReferralKernel(1.0), seed=9,
                    keep_checkpoint=True).evolve(T)
    s1, c1 = mv.materialize()
    assert "replayed=40" in c1.detail
    s2, c2 = mv.materialize()
    assert "replayed=0" in c2.detail
    assert np.array_equal(s1["employed"], s2["employed"])

    mv.evolve(8)
    s3, c3 = mv.materialize()
    assert "replayed=8" in c3.detail
    assert np.array_equal(s3["employed"], s_ref["employed"])

    before_clear = mv.nbytes()["checkpoint_cache"]
    assert before_clear > 0
    mv.clear_checkpoint()
    assert mv.nbytes()["checkpoint_cache"] == 0


@pytest.mark.unit
def test_auto_enrich_when_mf_refuses():
    """beta=1 anneau : MF refuse ; enrich_on_refuse doit tenter la fermeture.

    On accepte view_enriched OU materialize (si l'enrichi est aussi refuse) —
    l'important est le certificat explicite et l'absence de shortcut soft.
    """
    mv = make_value(1.0, n=40_000, seed=11).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(1.0))
    ans = mv.query(
        "employment",
        reduce=lambda p: float(p[0]),
        enrich_on_refuse=True,
        enrich_degree=2,
        enrich_time_features=lambda t: np.array([delta_t(float(t))]),
    )
    assert ans.certificate.path in ("view_enriched", "materialize")
    assert ans.certificate.usd >= 0.0
    if ans.certificate.path == "view_enriched":
        assert "fermeture apprise" in ans.certificate.detail
        assert "auto-enrich" in ans.certificate.detail
        truth = mv.query_rows(lambda s: float(s["employed"].mean()))
        assert abs(ans.value - truth.value) <= max(ans.certificate.eps, 0.05)
    else:
        assert ans.certificate.exact
        assert "commutation refusee" in ans.certificate.detail or "enrich" in ans.certificate.detail


@pytest.mark.unit
def test_auto_enrich_noop_when_mf_ok():
    mv = make_value(0.0, n=30_000, seed=12).evolve(T)
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    ans = mv.query("employment", reduce=lambda p: 1.0 - p[0],
                   enrich_on_refuse=True)
    assert ans.certificate.path == "view"
    assert "auto-enrich" not in ans.certificate.detail
