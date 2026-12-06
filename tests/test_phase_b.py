"""Bloc III — frontiere de commutation et reparation, Phase B (H7, H8, H9).

Criteres pre-enregistres dans docs/03_METHODOLOGIE.md §2 AVANT execution.
Verite terrain : ensembles micro a graines fixees -> tests deterministes.
"""

import numpy as np
import pytest

from model_network import (
    ClosureOperator,
    commutation_residual,
    meanfield_run,
    network_micro_run,
)

T = 40
TRUTH_SEEDS = list(range(1000, 1010))
TRAIN_SEEDS = [100, 101, 102]   # disjointes de la verite terrain


def _truth(n: int, beta: float, topology: str):
    runs = np.array([network_micro_run(n, T, beta, s, topology=topology)
                     for s in TRUTH_SEEDS])
    return runs.mean(axis=0), runs.std(axis=0, ddof=1)


# --- H7 : la frontiere existe et est detectable ------------------------------

@pytest.mark.slow
def test_h7a_mf_casse_sur_anneau_beta1():
    """Sur l'anneau a beta=1, l'erreur MF a t=40 depasse 5x le bruit MC
    (et l'erreur max sur la trajectoire est catastrophique)."""
    truth, std = _truth(100_000, 1.0, "ring")
    mf = np.array(meanfield_run(T, 1.0))
    assert abs(mf[-1] - truth[-1]) > 5.0 * std[-1]
    assert np.max(np.abs(mf - truth)) > 20.0 * std.max()


@pytest.mark.slow
def test_h7b_mf_valide_a_beta0():
    """A beta=0 (aucun couplage local), MF est exact au bruit pres —
    retour au regime du Bloc II, sur les deux topologies."""
    for topology in ("ring", "random"):
        truth, std = _truth(100_000, 0.0, topology)
        mf = np.array(meanfield_run(T, 0.0))
        assert np.max(np.abs(mf - truth)) <= 3.0 * std.max(), topology


@pytest.mark.unit
def test_h7c_detecteur_route_sans_verite():
    """Le jugement de commutation empirique (probe N=20k, sans verite
    terrain externe) autorise MF a beta=0 et l'interdit a beta=1."""
    assert commutation_residual(0.0, T, topology="ring")["commutation_ok"]
    assert commutation_residual(0.0, T, topology="random")["commutation_ok"]
    assert not commutation_residual(1.0, T, topology="ring")["commutation_ok"]
    assert not commutation_residual(1.0, T, topology="random")["commutation_ok"]


# --- H8 : reparation par vue enrichie apprise ---------------------------------

@pytest.mark.slow
def test_h8_vue_enrichie_repare():
    """La vue enrichie (e,h) — fermeture apprise a N_train=20k, graines
    disjointes — bat MF d'un facteur >= 3 et revient a ~bruit MC a t=40,
    au pire cas (anneau, beta=1). Cout d'application independant de N."""
    truth, std = _truth(100_000, 1.0, "ring")
    mf = np.array(meanfield_run(T, 1.0))
    enr = np.array(ClosureOperator(1.0)
                   .fit(20_000, T, TRAIN_SEEDS, topology="ring").run(T))

    err_mf = abs(mf[-1] - truth[-1])
    err_enr = abs(enr[-1] - truth[-1])
    assert err_enr < err_mf / 3.0
    assert err_enr <= 5.0 * std[-1]
    # sur toute la trajectoire : reduction massive de l'erreur max
    assert np.max(np.abs(enr - truth)) < np.max(np.abs(mf - truth)) / 3.0


# --- H9 : la bidirectionnalite survit hors commutation ------------------------

@pytest.mark.unit
def test_h9_replay_bit_a_bit_en_reseau():
    """Meme quand la vue MF est interdite, la VALEUR reste exacte :
    deux replays du modele reseau sont bit a bit identiques."""
    t1, emp1, con1 = network_micro_run(20_000, T, 1.0, seed=7,
                                       topology="ring", return_state=True)
    t2, emp2, con2 = network_micro_run(20_000, T, 1.0, seed=7,
                                       topology="ring", return_state=True)
    assert t1 == t2
    assert np.array_equal(emp1, emp2)
    assert np.array_equal(con1, con2)
