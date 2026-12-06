"""Locks for Leo-facing DOJO + BODHI tests (fast cfg)."""

from __future__ import annotations

import sys
from pathlib import Path

POC = Path(__file__).resolve().parents[1] / "poc"
sys.path.insert(0, str(POC))

from leo_dojo_bodhi_tests import (  # noqa: E402
    _leo_cfg,
    l1_local_probe_catches_lie,
    l2_admit_doubt_vs_soft_dashboard,
    l3_surge_rupture,
    l4_adversarial_protocol_ranking,
    l5_refuse_empty_confidence,
)


def test_l1_dojo_local_probe():
    assert l1_local_probe_catches_lie(_leo_cfg(True))["pass"]


def test_l2_bodhi_admit_doubt():
    assert l2_admit_doubt_vs_soft_dashboard(_leo_cfg(True))["pass"]


def test_l3_bodhi_rupture():
    assert l3_surge_rupture(_leo_cfg(True))["pass"]


def test_l4_dojo_adversarial_rank():
    assert l4_adversarial_protocol_ranking(_leo_cfg(True))["pass"]


def test_l5_bodhi_refuse_empty():
    assert l5_refuse_empty_confidence(_leo_cfg(True))["pass"]
