# Macro-Type

**Certified aggregate rights for large typed populations**

Methods preprint + reproducible spine.

> Authorize a cheap macro view **only if** a commutation gate passes; otherwise enrich, refuse, or `materialize`. Every answer carries a **path certificate**. Never a soft uncertified number.

**Author:** Ricky Fingoue Tanko · Université de Rouen / Glauco AI · `ricky.fingoue-tanko@univ-rouen.fr`

**Paper:** [`paper/macrotype.pdf`](paper/macrotype.pdf) · source [`paper/macrotype.tex`](paper/macrotype.tex)  
**Code:** this repository · [github.com/RickFt/macrotype](https://github.com/RickFt/macrotype)

> After arXiv deposit, update [`CITATION.cff`](CITATION.cff) with the arXiv id and set this repo to **public**.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q
```

Rebuild figures + PDF (needs `pdflatex` / `bibtex`):

```bash
python poc/build_paper.py
```

`build_paper.py` regenerates spine charts and **syncs** `paper/figures/` to exactly the PNGs referenced in `macrotype.tex` (extra charts stay under `poc/figures/`).

## Layout

| Path | Role |
|------|------|
| `paper/` | Manuscript (`.tex`, `.bib`, `.bbl`, PDF) + manuscript figures |
| `lib/` | Engine (`mtengine.py`) |
| `poc/` | Suites, locked `RESULTS_*.json`, figure scripts |
| `tests/` | Executable locks (incl. paper↔repo sync) |

Not in this release: demo frontend, API server, research journal notes.

## Cite

Until the arXiv id is assigned, cite the PDF in this repo (see `CITATION.cff`).

## License

- **Code:** MIT (`LICENSE`)
- **Manuscript** (text + paper figures): © Ricky Fingoue Tanko — preprint; all rights reserved until a content license is chosen at publication
