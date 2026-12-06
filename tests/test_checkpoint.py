"""Checkpoint de materialisation : meme bits, moins de pas rejoues.

Le cache est hors contrat memoire du type (H2 reste valide sans checkpoint).
"""

from __future__ import annotations

import numpy as np
import pytest

from macro_type import MacroType
from model import init_population

pytestmark = pytest.mark.unit

N = 20_000
T = 40


def test_checkpoint_bit_identical_to_full_replay():
    sector, employed = init_population(N, seed=21)
    ref = MacroType(sector, employed, seed=21).evolve(T).materialize()

    mt = MacroType(sector, employed, seed=21, keep_checkpoint=True).evolve(T)
    m1 = mt.materialize()
    m2 = mt.materialize()  # hit exact checkpoint

    assert m1["replayed_steps"] == T
    assert m2["from_checkpoint"] is True
    assert m2["replayed_steps"] == 0
    assert np.array_equal(m1["sector"], ref["sector"])
    assert np.array_equal(m1["employed"], ref["employed"])
    assert np.array_equal(m1["spells"], ref["spells"])
    assert np.array_equal(m2["sector"], ref["sector"])
    assert np.array_equal(m2["employed"], ref["employed"])
    assert np.array_equal(m2["spells"], ref["spells"])


def test_checkpoint_resume_after_extra_evolve():
    sector, employed = init_population(N, seed=22)
    full = MacroType(sector, employed, seed=22).evolve(T + 10).materialize()

    mt = MacroType(sector, employed, seed=22, keep_checkpoint=True).evolve(T)
    mid = mt.materialize()
    assert mid["replayed_steps"] == T

    mt.evolve(10)
    resumed = mt.materialize()
    assert resumed["replayed_steps"] == 10
    assert np.array_equal(resumed["sector"], full["sector"])
    assert np.array_equal(resumed["employed"], full["employed"])
    assert np.array_equal(resumed["spells"], full["spells"])


def test_clear_checkpoint_restores_footprint():
    sector, employed = init_population(N, seed=23)
    mt = MacroType(sector, employed, seed=23, keep_checkpoint=True).evolve(T)
    before = mt.nbytes()
    mt.materialize()
    with_cache = mt.nbytes()
    assert with_cache["checkpoint_cache"] > 0
    mt.clear_checkpoint()
    after = mt.nbytes()
    assert after["checkpoint_cache"] == 0
    assert after["type_total"] == before["type_total"]
