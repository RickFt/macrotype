# Macro-Type

**Certified aggregate rights for large typed populations**

Methods preprint + reproducible spine.

> Authorize a cheap macro view **only if** a commutation gate passes; otherwise enrich, refuse, or `materialize`. Every answer carries a **path certificate**. Never an uncertified approximate aggregate.

**Author:** Ricky Fingoue Tanko · Université de Rouen / Glauco AI · `ricky.fingoue-tanko@univ-rouen.fr` · [ORCID](https://orcid.org/0009-0000-4649-5959)

**Preprint (Zenodo):** https://doi.org/10.5281/zenodo.24996358  
**Record:** https://zenodo.org/records/24996358  
**Paper (repo):** [`paper/macrotype.pdf`](paper/macrotype.pdf) · source [`paper/macrotype.tex`](paper/macrotype.tex)  
**Code:** [github.com/RickFt/macrotype](https://github.com/RickFt/macrotype)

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

```
Fingoue Tanko, R. (2026). Macro-Type: Certified Aggregate Rights for Large Typed Populations.
Zenodo. https://doi.org/10.5281/zenodo.24996358
```

See also [`CITATION.cff`](CITATION.cff).

## License

- **Code:** MIT (`LICENSE`)
- **Manuscript** (text + paper figures): CC BY 4.0 (Zenodo deposit)
