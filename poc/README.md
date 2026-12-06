# Macro-Type `poc/` artefacts

## Paper spine (what the manuscript argues)

Core claim: authorize cheap aggregate rollouts only under a commutation gate;
otherwise enrich / refuse / materialize (no soft uncertified numbers).

| Script / artefact | Role in paper |
|-------------------|---------------|
| `expert_solidity_suite.py` | Ablation, FA CI, Rel-f1, iso-cost |
| `compare_sota.py` | Iso-question vs MF / EDMD / reduced-N |
| `lift_no_approx.py` | No-approx path locks |
| `make_spine_figures.py` | Killer claim figures |
| `case_f1.py` | RelBench `rel-f1` dual gate |
| `local_mit_battery.py` | Local battery |
| `build_paper.py` | Frozen spine figures + PDF + **paper/figures sync** |

```bash
# from repo root
python poc/build_paper.py
```

`build_paper.py` copies only manuscript-referenced PNGs into `paper/figures/`
and removes orphans there. Full chart set remains under `poc/figures/`.

## Optional artefacts (useful, not the paper spine)

Appendix / repo extras so reviewers need not re-derive bake-offs:

| Script | What it is |
|--------|------------|
| `levelup_top_tier.py` | Multi-country hindcast + ETS/ARIMA + expanded grid |
| `challenge_lifts.py` / `challenge_reality_sota.py` | Challenge→lift maps |
| `make_new_test_figures.py` | Extra charts for those artefacts |
| Chronos-Bolt / AgentTorch LLM city / Feldera | Out of scope for this methods paper |

RelBench: manuscript spine uses **rel-f1** only; extra RelBench tasks optional.

## Locked JSON (spine)

- `RESULTS_EXPERT_SOLIDITY.json`
- `RESULTS_COMPARE_SOTA.json`
- `RESULTS_LIFT_NO_APPROX.json`
- `RESULTS_LOCAL_MIT.json`
