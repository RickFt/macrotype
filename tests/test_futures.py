"""Bloc VI — le moteur de futurs, Phase D (H13 : le use case cible).

H13a : les futurs macro sont les esperances exactes des futurs micro de la
       BDD (ecart <= bruit MC) — chomage, pic, budget.
H13b : LA DECISION est la meme : le choix optimal (et le classement) obtenu
       en explorant les futurs au niveau macro coincide avec celui du micro.
H13c : l'exploration est deterministe et reproductible (memes tirages,
       memes resultats).
"""

import numpy as np
import pytest

from futures import (
    CHOICES,
    macro_future,
    make_population,
    micro_future,
    sample_futures,
)


@pytest.mark.slow
def test_h13a_futurs_macro_egalent_micro():
    """3 scenarios (choix x futur), micro N=100k x 3 graines vs macro."""
    futures = sample_futures(10, seed=7)
    pop = make_population(100_000, seed=42)
    cases = [(CHOICES[0], futures[0]), (CHOICES[2], futures[3]),
             (CHOICES[4], futures[8])]
    for c, p in cases:
        ma = macro_future(p, c)
        finals, peaks, budgets = [], [], []
        for s in range(3):
            mi = micro_future(pop, p, c, seed=100 + s)
            finals.append(mi.final_unemp)
            peaks.append(mi.peak_unemp)
            budgets.append(mi.budget)
        std = max(float(np.std(finals, ddof=1)), 1e-4)
        assert abs(ma.final_unemp - np.mean(finals)) <= 3 * std + 5e-4, c.name
        assert abs(ma.peak_unemp - np.mean(peaks)) <= 3 * std + 1e-3, c.name
        assert abs(ma.budget - np.mean(budgets)) <= 0.02 * max(ma.budget, 0.1)


@pytest.mark.slow
def test_h13b_meme_decision_macro_et_micro():
    """Sur 30 futurs partages, le choix optimal macro == choix optimal micro,
    et P(crise) coincide au bruit binomial pres."""
    futures = sample_futures(30, seed=7)
    pop = make_population(20_000, seed=42)

    macro_ev, micro_ev = [], []
    macro_pc, micro_pc = [], []
    for c in CHOICES:
        ma = [macro_future(p, c) for p in futures]
        mi = [micro_future(pop, p, c, seed=200 + i)
              for i, p in enumerate(futures)]
        macro_ev.append(np.mean([o.final_unemp for o in ma]))
        micro_ev.append(np.mean([o.final_unemp for o in mi]))
        macro_pc.append(np.mean([o.crisis for o in ma]))
        micro_pc.append(np.mean([o.crisis for o in mi]))

    assert int(np.argmin(macro_ev)) == int(np.argmin(micro_ev)), \
        "le choix optimal differe entre macro et micro"
    # classement complet identique (les 5 politiques sont bien separees)
    assert list(np.argsort(macro_ev)) == list(np.argsort(micro_ev))
    for pm, pmi in zip(macro_pc, micro_pc):
        assert abs(pm - pmi) <= 0.15  # bruit binomial a 30 tirages


@pytest.mark.unit
def test_h13c_reproductibilite():
    f1 = sample_futures(50, seed=9)
    f2 = sample_futures(50, seed=9)
    assert f1 == f2
    o1 = macro_future(f1[0], CHOICES[3])
    o2 = macro_future(f2[0], CHOICES[3])
    assert (o1.final_unemp, o1.peak_unemp, o1.budget) == \
           (o2.final_unemp, o2.peak_unemp, o2.budget)
