"""Paper-suite locks: C1–C5 / H1–H8 on synthetic ICU (fast cfg)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

POC = Path(__file__).resolve().parents[1] / "poc"
sys.path.insert(0, str(POC))

from paper_icu_suite import (  # noqa: E402
    _cfg,
    e1_frontier,
    e2_policies,
    e3_hindcast,
    e4_subgroup,
    e5_persistence_trap,
    e6_cost,
)


def test_paper_e1_h1_h2_h3():
    out = e1_frontier(_cfg(fast=True))
    assert out["H1"] and out["H2"] and out["H3"]


def test_paper_e2_h4_ranking():
    out = e2_policies(_cfg(fast=True))
    assert out["H4"] is True
    assert out["micro_rank"][0] == "P_staff"
    assert out["micro_rank"][-1] == "P0"


def test_paper_e3_h8_metrics_present():
    out = e3_hindcast(_cfg(fast=True))
    assert "coverage_p10_p90" in out and "crps" in out
    assert "rupture_alert" in out
    assert out["certificate"]["path"] in (
        "view", "refused_baseline", "view_with_rupture_alert",
    )
    assert out["H8"] is True


def test_paper_e4_h7_scope():
    assert e4_subgroup(_cfg(fast=True))["H7"] is True


def test_paper_e5_h6_refuses_empty():
    out = e5_persistence_trap(_cfg(fast=True))
    assert out["H6"] is True
    assert out["path"] == "refused_baseline"


def test_paper_e6_macro_cheaper():
    out = e6_cost(_cfg(fast=True))
    assert out["t_macro"] < out["t_micro_1e5"]
