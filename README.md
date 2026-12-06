# Macro-Type

**Certified aggregate rights for large typed populations**

Methods preprint + reproducible spine (private until arXiv).

> Authorize a cheap macro view **only if** a commutation gate passes; otherwise enrich, refuse, or `materialize`. Every answer carries a **path certificate**. Never a soft uncertified number.

Author: Ricky Fingoue Tanko · Université de Rouen / Glauco AI · `ricky.fingoue-tanko@univ-rouen.fr`

## Paper

- Source: [`paper/macrotype.tex`](paper/macrotype.tex)
- PDF: [`paper/macrotype.pdf`](paper/macrotype.pdf)
- Build: `python poc/build_paper.py` (needs `pdflatex` / `bibtex`)

## Reproduce empirics

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q
```

Spine scripts (optional refresh):

```bash
cd poc
python make_spine_figures.py
python build_paper.py
```

## Layout

| Path | Role |
|------|------|
| `paper/` | LaTeX manuscript + figures |
| `lib/` | Engine (`mtengine.py`) |
| `poc/` | Suites, locks JSON, figure scripts |
| `tests/` | Executable locks (pytest) |

Not included in this release: demo frontend, server, research journal docs.

## License

MIT (code). The manuscript remains the author’s preprint until published elsewhere.
