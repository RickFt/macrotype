"""Bloc VII — hindcast v2 sur donnees reelles, Phase E (H14).

H14a : regime calme (FR/2014) : gate certifie, couverture 100 %, bat la
       persistance en CRPS.
H14b : rupture structurelle (COVID / reformes) : detectee — realite hors
       faisceau, rangs PIT extremes, alerte emise ; gate US/2019 refuse.
H14c : deterministe (donnees figees + graine fixee).
H14d : mode DEGRADE (durcissement v2.1) : quand le gate refuse (US/2014),
       le faisceau baseline servi reste calibre (couverture 100 %) et bat
       la persistance — un refus ne coute plus la prevision.
H14e : garde-fous : pas assez de donnees -> erreur explicite ; horizon
       au-dela des donnees -> mode prevision pure (pas de metriques).

Tests de non-regression sur cache fige data/wb_unemployment.json
(valeurs observees le 2026-07-12).
"""

from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parent.parent / "poc" / "data" / \
    "wb_unemployment.json"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DATA.exists(), reason="cache Banque mondiale absent"),
]


def _h(country, cutoff, horizon=5, **kw):
    from hindcast import hindcast
    return hindcast(country, cutoff, horizon, seed=0, **kw)


def test_h14a_regime_calme_valide():
    r = _h("FR", 2014)
    assert r.certified and r.mode == "operateur"
    assert r.coverage() == 1.0
    from hindcast import load_series
    years, vals = load_series("FR")
    last = float(vals[years <= 2014][-1])
    assert r.crps() < r.crps_persistence(last)


def test_h14b_rupture_detectee():
    # calibrate=False : verifie la detection brute des ruptures structurelles.
    # La calibration conforme elargit intentionnellement le faisceau ;
    # ce test mesure le comportement du modele RAW avant dilation.
    r_us = _h("US", 2019, calibrate=False)
    assert not r_us.certified
    assert r_us.pit_ranks()[0] >= 0.99
    assert any(a["year"] == 2020 and a["direction"] == "au-dessus"
               for a in r_us.alerts)
    r_fr = _h("FR", 2019, calibrate=False)
    assert np.all(r_fr.pit_ranks()[2:] <= 0.05)
    assert r_fr.coverage() < 0.6


def test_h14c_deterministe():
    r1 = _h("FR", 2014)
    r2 = _h("FR", 2014)
    assert np.array_equal(r1.fan, r2.fan)
    assert r1.certified == r2.certified


def test_h14d_mode_degrade_reste_utile():
    """US/2014 : gate refuse (fits traversant 2008 instables), mais le
    faisceau baseline sert une prevision calibree — l'echec v1 (refus sec)
    et l'echec v2.0 (marche centree hors tendance) sont couverts."""
    r = _h("US", 2014)
    assert not r.certified
    assert r.mode == "degrade (baseline)"
    assert r.coverage() == 1.0
    from hindcast import load_series
    years, vals = load_series("US")
    last = float(vals[years <= 2014][-1])
    assert r.crps() < r.crps_persistence(last)


def test_h14e_garde_fous():
    from hindcast import MIN_TRAIN
    # pas assez de donnees avant la coupure
    with pytest.raises(ValueError):
        _h("FR", 1991 + MIN_TRAIN - 2)
    # horizon au-dela des donnees connues -> prevision pure sans metriques
    r = _h("FR", 2023, horizon=6)
    assert r.fan.shape[1] == 6
    assert r.n_truth < 6           # la verite s'arrete aux donnees
    assert r.coverage() is not None or r.n_truth == 0
