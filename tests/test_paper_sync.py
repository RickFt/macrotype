"""Lock paper ↔ repo sync for the public preprint tree.

- Every \\includegraphics in paper/macrotype.tex exists under paper/figures/
- paper/figures/ contains exactly those manuscript figures (no orphans)
- Spine RESULTS_* JSON named in the appendix exist under poc/
- pytest freeze count stays truthful (111 at draft freeze; do not lower)
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper" / "macrotype.tex"
PAPER_FIG = ROOT / "paper" / "figures"
POC = ROOT / "poc"

FREEZE_PASSED = 111

SPINE_JSON = [
    "RESULTS_EXPERT_SOLIDITY.json",
    "RESULTS_COMPARE_SOTA.json",
    "RESULTS_LIFT_NO_APPROX.json",
    "RESULTS_LOCAL_MIT.json",
]


def _manuscript_figures() -> set[str]:
    tex = TEX.read_text(encoding="utf-8")
    return set(re.findall(r"\{figures/(fig_[a-z0-9_]+\.png)\}", tex))


@pytest.mark.unit
def test_tex_figures_exist_in_paper_dir():
    names = _manuscript_figures()
    assert names, "expected includegraphics figures in macrotype.tex"
    missing = [n for n in sorted(names) if not (PAPER_FIG / n).exists()]
    assert not missing, f"missing paper/figures: {missing}"


@pytest.mark.unit
def test_paper_figures_match_tex_exactly():
    names = _manuscript_figures()
    on_disk = {p.name for p in PAPER_FIG.glob("*.png")}
    assert on_disk == names, (
        f"orphans in paper/figures: {sorted(on_disk - names)}; "
        f"missing: {sorted(names - on_disk)}"
    )


@pytest.mark.unit
def test_spine_json_named_in_appendix_exist():
    for name in SPINE_JSON:
        assert (POC / name).exists(), name


@pytest.mark.unit
def test_freeze_count_in_tex():
    tex = TEX.read_text(encoding="utf-8")
    assert f"{FREEZE_PASSED} passed" in tex
    assert (ROOT / "tests").is_dir()
