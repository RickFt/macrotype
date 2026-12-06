"""Bloc II — commutation sous couplage global, Phase A (H4, H5).

H4 : la recursion macro pousse l'esperance exacte du processus micro.
H5 : cout macro independant de N ; micro au moins lineaire.
"""

import time

import numpy as np
import pytest

from model import macro_run, micro_run_vec

T = 40


@pytest.mark.unit
def test_h4_commutation_esperance():
    """|vue - moyenne(M=20 runs micro N=100k)| <= 3*sigma/sqrt(M)
    (critere pre-enregistre, docs/03 §2 H4)."""
    traj_macro, _ = macro_run(T)
    finals = np.array([micro_run_vec(100_000, T, 1000 + s)[-1]
                       for s in range(20)])
    sigma = finals.std(ddof=1)
    err = abs(traj_macro[-1] - finals.mean())
    assert err <= 3.0 * sigma / np.sqrt(20), \
        f"err={err:.5f} > 3*sigma/sqrt(M)={3 * sigma / np.sqrt(20):.5f}"


@pytest.mark.slow
def test_h5_cout_independant_de_n():
    """Macro : temps(N=10^6)/temps(N=10^4) < 3 (il ne voit meme pas N).
    Micro : ce ratio > 20 (croissance ~lineaire, ~100 attendu)."""
    def best_of(fn, k=3):
        return min(_timed(fn) for _ in range(k))

    def _timed(fn):
        t0 = time.perf_counter()
        fn()
        return time.perf_counter() - t0

    t_macro = best_of(lambda: macro_run(T))          # independant de N
    t_micro_small = best_of(lambda: micro_run_vec(10_000, T, 42))
    t_micro_big = _timed(lambda: micro_run_vec(1_000_000, T, 42))

    assert t_micro_big / t_micro_small > 20.0
    # le cout macro doit rester sous le micro a 10^4 deja
    assert t_macro < t_micro_small * 3
    # et etre ecrase par le micro a 10^6
    assert t_micro_big / t_macro > 100.0
