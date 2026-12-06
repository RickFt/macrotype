"""Frozen repro: regenerate spine figures and build the PDF.

Usage (from repo root or poc/):
  python poc/build_paper.py
  python build_paper.py

Keeps paper/figures/ in sync with \\includegraphics in macrotype.tex
(extra poc charts stay under poc/figures/ only).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POC = ROOT / "poc"
PAPER = ROOT / "paper"
TEX = PAPER / "macrotype.tex"
PAPER_FIG = PAPER / "figures"
POC_FIG = POC / "figures"


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), f"(cwd={cwd})")
    subprocess.check_call(cmd, cwd=str(cwd))


def manuscript_figures() -> list[str]:
    tex = TEX.read_text(encoding="utf-8")
    return sorted(set(re.findall(r"\{figures/(fig_[a-z0-9_]+\.png)\}", tex)))


def sync_paper_figures() -> None:
    """Copy manuscript figures from poc/ → paper/; drop unused paper copies."""
    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    names = manuscript_figures()
    if not names:
        raise SystemExit("no figures referenced in macrotype.tex")
    for name in names:
        src = POC_FIG / name
        if not src.exists():
            raise SystemExit(f"missing poc figure for manuscript: {src}")
        shutil.copy2(src, PAPER_FIG / name)
    keep = set(names)
    for p in PAPER_FIG.glob("*.png"):
        if p.name not in keep:
            p.unlink()
            print("prune", p.relative_to(ROOT))
    print("synced", len(names), "manuscript figures → paper/figures/")


def main() -> None:
    py = sys.executable
    run([py, "make_spine_figures.py"], POC)
    # optional extras (do not fail the spine build if missing deps)
    for script in ("make_new_test_figures.py",):
        try:
            run([py, script], POC)
        except subprocess.CalledProcessError as e:
            print("warn: optional", script, e)
    sync_paper_figures()
    # LaTeX
    for _ in range(2):
        run(["pdflatex", "-interaction=nonstopmode", "macrotype.tex"], PAPER)
    try:
        run(["bibtex", "macrotype"], PAPER)
    except subprocess.CalledProcessError:
        print("warn: bibtex failed (citations may be unresolved)")
    run(["pdflatex", "-interaction=nonstopmode", "macrotype.tex"], PAPER)
    run(["pdflatex", "-interaction=nonstopmode", "macrotype.tex"], PAPER)
    pdf = PAPER / "macrotype.pdf"
    print("OK", pdf, "size", pdf.stat().st_size)


if __name__ == "__main__":
    main()
