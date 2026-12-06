# Macro-Type paper (LaTeX)

Methods preprint: **certified aggregate rights via a typed router**.
Forecast bake-offs and denser grids live in the appendix / `poc/` artefacts.

**Public companion repo:** https://github.com/RickFt/macrotype

## Build (frozen, preferred)

From repo root (syncs `paper/figures/` to this `.tex`, then builds PDF + `.bbl`):

```bash
python poc/build_paper.py
```

Manual:

```bash
cd paper
pdflatex macrotype.tex && bibtex macrotype
pdflatex macrotype.tex && pdflatex macrotype.tex
```

## arXiv source zip (after deposit decision)

Upload at least:

- `macrotype.tex`, `refs.bib`, `macrotype.bbl` (or let arXiv run bibtex)
- `figures/*.png` (manuscript set only — kept in sync by `build_paper.py`)
- PDF optional (arXiv rebuilds)

Primary category suggestion: `cs.DB` (cross-list `cs.AI` if desired).

## Reading order (spine)

1. Intro research question + positioning
2. Method: detector, router diagram, claims
3. Q1 gate FA → Q2 ablation claim figures → Q3 futures → Q4 loss map / Rel-f1 → Q5 cost
4. Related work takeaway → limitations → conclusion

## Validation

```bash
python -m pytest tests/ -q
```

Includes `tests/test_paper_sync.py` (figures and spine JSON locked to the manuscript).
