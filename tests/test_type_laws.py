"""Bloc I — lois du type (H1, H2, H3, H6). Cf. docs/03_METHODOLOGIE.md.

Deterministes (graines fixees) : tout echec est un vrai echec, pas du bruit.
"""

import numpy as np
import pytest

from macro_type import ContractViolation, MacroType
from model import init_population

pytestmark = pytest.mark.unit

N = 50_000
T = 40


@pytest.fixture(scope="module")
def mt() -> MacroType:
    sector, employed = init_population(N, seed=7)
    return MacroType(sector, employed, seed=7, delta=0.05).evolve(T)


# --- H1 : bidirectionnalite stricte -----------------------------------------

def test_h1a_materialisation_bit_a_bit(mt):
    """Deux materialisations depuis le lignage sont identiques bit a bit."""
    m1 = mt.materialize()
    m2 = mt.materialize()
    assert np.array_equal(m1["sector"], m2["sector"])
    assert np.array_equal(m1["employed"], m2["employed"])
    assert np.array_equal(m1["spells"], m2["spells"])


def test_h1b_row_coherente_avec_materialisation(mt):
    """row(i) est exactement la ligne i de l'etat materialise."""
    m = mt.materialize()
    for i in (0, 123, N - 1):
        r = mt.row(i)
        assert r["sector"] == int(m["sector"][i])
        assert r["employed"] == bool(m["employed"][i])
        assert r["unemployment_spells"] == int(m["spells"][i])
        assert r["exact"] is True


# --- H2 : memoire invariante -------------------------------------------------

def test_h2_memoire_invariante():
    """evolve() ne change pas l'empreinte ; surcout du type < 0,1 %."""
    sector, employed = init_population(N, seed=11)
    m = MacroType(sector, employed, seed=11)
    before = m.nbytes()
    m.evolve(T)
    after = m.nbytes()
    assert before["type_total"] == after["type_total"]
    assert after["overhead_ratio"] < 1e-3


# --- H3 : loi GetPut a t=0 ----------------------------------------------------

def test_h3_vue_exacte_a_t0():
    """A t=0, la vue Psi EST la distribution empirique de la source."""
    from model import N_SECTORS
    sector, employed = init_population(N, seed=13)
    m = MacroType(sector, employed, seed=13)
    ref = np.zeros((N_SECTORS, 2))
    for s in range(N_SECTORS):
        mask = sector == s
        ref[s, 1] = (mask & employed.astype(bool)).sum()
        ref[s, 0] = (mask & ~employed.astype(bool)).sum()
    ref = (ref / N).ravel()
    assert np.allclose(m.psi, ref, atol=1e-12)


# --- H6 : routage sous contrat -------------------------------------------------

def test_h6_refus_puis_chemin_exact(mt):
    """Tolerance plus stricte que la garantie -> refus ; le chemin exact
    donne une valeur dans la borne annoncee par la vue."""
    with pytest.raises(ContractViolation):
        mt.view_unemployment(sector=0, max_eps=0.001)

    view = mt.view_unemployment(sector=0)
    stat = lambda sec, emp, spells: ((sec == 0) & ~emp).sum() / max((sec == 0).sum(), 1)
    exact = mt.query_exact(stat)
    assert abs(exact["value"] - view["value"]) <= view["eps_vs_realisation"]
