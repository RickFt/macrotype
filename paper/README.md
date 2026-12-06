# Macro-Type paper (LaTeX)

Methods preprint: **certified aggregate rights via a typed router**.
Forecast bake-offs and denser grids live in the appendix / `poc/` artefacts.

## Build (frozen)

```bash
python poc/build_paper.py
```

Manual:

```bash
cd paper
pdflatex macrotype.tex && bibtex macrotype
pdflatex macrotype.tex && pdflatex macrotype.tex
```

## Reading order (spine)

1. Intro research question + positioning
2. Method: detector, router diagram, claims
3. Q1 gate FA → Q2 ablation claim figures → Q3 futures → Q4 loss map / Rel-f1 → Q5 cost
4. Related work takeaway → limitations → conclusion

## Validation

```bash
python -m pytest tests/ -q
```
