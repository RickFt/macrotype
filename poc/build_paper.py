"""Frozen repro: regenerate spine figures and build the PDF.

Usage (from repo root or poc/):
  python poc/build_paper.py
  python build_paper.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POC = ROOT / "poc"
PAPER = ROOT / "paper"


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), f"(cwd={cwd})")
    subprocess.check_call(cmd, cwd=str(cwd))


def main() -> None:
    py = sys.executable
    run([py, "make_spine_figures.py"], POC)
    # optional extras (do not fail the spine build if missing deps)
    for script in ("make_new_test_figures.py",):
        try:
            run([py, script], POC)
        except subprocess.CalledProcessError as e:
            print("warn: optional", script, e)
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
