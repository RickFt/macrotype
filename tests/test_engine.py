"""Bloc IV — le moteur generique mtengine (H10 : generalite du type).

Le moteur doit faire tenir les lois H1/H2 pour un noyau ARBITRAIRE, router
correctement selon le jugement de commutation, et certifier chaque reponse.
On le valide en y branchant le modele reseau de la Phase B (le cas le plus
hostile connu) sans reutiliser une ligne du code PoC.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

from mtengine import (
    AnalyticOperator,
    CommutationDetector,
    MacroValue,
    View,
)
from model_network import F0, INIT_UNEMP, RING_OFFSETS, delta_t

T = 40


# --- adaptateur : le modele reseau Phase B comme Kernel generique -----------

class RingReferralKernel:
    """Cooptation sur anneau (cf. model_network) ecrite contre l'API Kernel."""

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
    """psi = [taux d'emploi e, couplage h (contacts employes des chomeurs)]."""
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
    """Champ moyen : e' = e(1-d) + (1-e) F0 (c0 + beta*e) ; h' := e' (MF)."""
    def step(psi, t):
        e = psi[0]
        e2 = e * (1 - delta_t(float(t))) + (1 - e) * F0 * ((1 - beta) + beta * e)
        return np.array([e2, e2])
    return AnalyticOperator(step)


def make_value(beta: float, n: int = 60_000, seed: int = 7) -> MacroValue:
    rng = np.random.default_rng(seed)
    src = {"employed": rng.random(n) > INIT_UNEMP}
    return MacroValue(src, RingReferralKernel(beta), seed=seed,
                      detector=CommutationDetector(n_probe=15_000, n_seeds=5))


# --- H10a : les lois du type tiennent pour un noyau arbitraire ---------------

@pytest.mark.unit
def test_h10a_lois_generiques():
    mv = make_value(1.0).evolve(T)
    before = mv.nbytes()
    s1, c1 = mv.materialize()
    s2, c2 = mv.materialize()
    assert np.array_equal(s1["employed"], s2["employed"])   # bit a bit
    assert c1.exact and c1.path == "materialize"
    assert mv.nbytes()["type_total"] == before["type_total"]  # memoire
    assert c1.usd > 0.0                                       # cout facture


# --- H10b : routage — la vue est autorisee quand la commutation tient --------

@pytest.mark.unit
def test_h10b_route_vue_quand_commutation_ok():
    mv = make_value(0.0).evolve(T)          # beta=0 : MF exact
    mv.bind_view(employment_view(), operator=mf_operator(0.0))
    ans = mv.query("employment", reduce=lambda p: 1.0 - p[0])
    assert ans.certificate.path == "view"
    assert ans.certificate.detector_ratio is not None
    # verite exacte pour controle
    truth = mv.query_rows(lambda s: 1.0 - s["employed"].mean())
    assert abs(ans.value - truth.value) <= ans.certificate.eps


@pytest.mark.unit
def test_h10b_route_materialize_quand_commutation_cassee():
    mv = make_value(1.0).evolve(T)          # beta=1 anneau : MF interdit
    mv.bind_view(employment_view(), operator=mf_operator(1.0))
    ans = mv.query("employment", reduce=lambda p: 1.0 - p[0])
    assert ans.certificate.path == "materialize"
    assert ans.certificate.exact
    assert "commutation refusee" in ans.certificate.detail


# --- H10c : la reparation apprise passe par le moteur generique --------------

@pytest.mark.slow
def test_h10c_operateur_appris_generique():
    """L'EDMD generique du moteur (degre 2 + retard + entree exogene delta_t),
    appris sur les sondes, doit battre nettement MF a beta=1 sur l'anneau."""
    mv = make_value(1.0, n=100_000).evolve(T)
    view = employment_view()
    mv.bind_view(view, learn=True, degree=2,
                 time_features=lambda t: np.array([delta_t(float(t))]))
    ans = mv.query("employment", reduce=lambda p: p[0])
    truth = mv.query_rows(lambda s: float(s["employed"].mean()))

    err_learned = abs(ans.value - truth.value)
    # reference MF au meme point
    e = 1.0 - INIT_UNEMP
    for t in range(T):
        e = e * (1 - delta_t(float(t))) + (1 - e) * F0 * e
    err_mf = abs(e - truth.value)
    assert err_learned < err_mf / 3.0, (err_learned, err_mf)
    # et le certificat doit dire quel chemin a ete pris, avec un cout
    assert ans.certificate.path in ("view", "view_enriched", "materialize")
    assert ans.certificate.usd >= 0.0
