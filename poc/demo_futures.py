"""Demo Phase D — 'predire le futur' sur une BDD : choix, impacts, futurs probables.

  1. BDD : 1 000 000 d'agents (secteur, statut emploi).
  2. Incertain : 2 000 futurs tires du prior (amplitude/date du choc, rigidite).
  3. Choix : 5 politiques publiques.
  4. Le moteur explore 5 x 2000 = 10 000 futurs au niveau macro (secondes),
     chiffre les impacts de chaque choix, identifie les futurs probables.
  5. VALIDATION : les memes scenarios rejoues au niveau micro sur la vraie BDD
     — les predictions doivent coller et le classement des choix etre le meme.

Usage : python demo_futures.py
"""

from __future__ import annotations

import time

import numpy as np

from futures import (
    CHOICES,
    explore,
    macro_future,
    make_population,
    micro_future,
    sample_futures,
)


def main() -> None:
    print("=" * 84)
    print("MOTEUR DE FUTURS — BDD 1 000 000 agents, choc IA incertain, 5 choix")
    print("=" * 84)

    pop = make_population(1_000_000, seed=42)   # la BDD
    futures = sample_futures(2_000, seed=7)     # l'incertain (commun aux choix)

    t0 = time.perf_counter()
    reports = explore(futures)
    t_explore = time.perf_counter() - t0
    print(f"\n5 choix x 2 000 futurs = 10 000 trajectoires explorees en "
          f"{t_explore:.2f}s (macro, independant de N)\n")

    print(f"{'choix':<18} | {'E[chom.fin]':>11} | {'P10-P90':>15} | "
          f"{'E[pic]':>7} | {'P(crise)':>8} | {'CVaR10':>7} | {'coût k€/hab':>11}")
    print("-" * 84)
    for r in reports:
        s = r.summary()
        print(f"{r.choice.name:<18} | {s['E_final']:>10.2%} | "
              f"{s['P10_final']:>6.2%}-{s['P90_final']:>6.2%} | "
              f"{s['E_peak']:>6.2%} | {s['P_crise']:>7.1%} | "
              f"{s['CVaR10_final']:>6.2%} | {s['E_budget']:>11.2f}")

    print("\nFuturs les plus probables par choix :")
    for r in reports:
        modes = r.summary()["modes"]
        top = sorted(modes.items(), key=lambda kv: -kv[1])
        line = " ; ".join(f"{k} {v:.0%}" for k, v in top)
        print(f"  {r.choice.name:<18} : {line}")

    by_ev = min(reports, key=lambda r: r.summary()["E_final"])
    by_risk = min(reports, key=lambda r: r.summary()["CVaR10_final"])
    by_crisis = min(reports, key=lambda r: r.summary()["P_crise"])
    print(f"\nMeilleur choix (esperance)     : {by_ev.choice.name}")
    print(f"Meilleur choix (risque CVaR10) : {by_risk.choice.name}")
    print(f"Meilleur choix (P de crise)    : {by_crisis.choice.name}")

    # ----------------------------------------------------------------------
    print()
    print("=" * 84)
    print("VALIDATION CONTRE LA BDD REELLE (micro, memes scenarios)")
    print("=" * 84)

    # V1 : scenarios individuels sur la BDD complete (N=1M)
    rng = np.random.default_rng(3)
    picks = [(CHOICES[i % len(CHOICES)], futures[int(k)])
             for i, k in enumerate(rng.choice(len(futures), 4, replace=False))]
    print("\nV1 — 4 scenarios rejoues sur la BDD 1M :")
    print(f"{'choix':<18} | {'macro fin':>9} | {'micro fin':>9} | "
          f"{'macro pic':>9} | {'micro pic':>9} | {'budget M/m':>13}")
    max_gap = 0.0
    for c, p in picks:
        t0 = time.perf_counter()
        mi = micro_future(pop, p, c, seed=11)
        t_mi = time.perf_counter() - t0
        ma = macro_future(p, c)
        gap = abs(ma.final_unemp - mi.final_unemp)
        max_gap = max(max_gap, gap)
        print(f"{c.name:<18} | {ma.final_unemp:>8.2%} | {mi.final_unemp:>8.2%} | "
              f"{ma.peak_unemp:>8.2%} | {mi.peak_unemp:>8.2%} | "
              f"{ma.budget:>5.2f}/{mi.budget:<5.2f}  ({t_mi:.1f}s/scenario micro)")
    print(f"  ecart max macro vs micro (chomage final) : {max_gap:.4%} "
          f"(bruit MC a N=1M ~ 0.05%)")

    # V2 : coherence de la DECISION — classement des choix, macro vs micro
    print("\nV2 — classement des choix sur 50 futurs partages (micro N=20 000) :")
    sub = futures[:50]
    t0 = time.perf_counter()
    micro_ev = []
    small = make_population(20_000, seed=42)
    for c in CHOICES:
        vals = [micro_future(small, p, c, seed=100 + i).final_unemp
                for i, p in enumerate(sub)]
        micro_ev.append(float(np.mean(vals)))
    t_micro = time.perf_counter() - t0
    macro_ev = [float(np.mean([macro_future(p, c).final_unemp for p in sub]))
                for c in CHOICES]
    rank_macro = [CHOICES[i].name for i in np.argsort(macro_ev)]
    rank_micro = [CHOICES[i].name for i in np.argsort(micro_ev)]
    print(f"  macro : {' > '.join(rank_macro)}")
    print(f"  micro : {' > '.join(rank_micro)}  ({t_micro:.0f}s de calcul micro)")
    print(f"  meme decision ? {'OUI' if rank_macro[0] == rank_micro[0] else 'NON'}"
          f" | meme classement complet ? "
          f"{'OUI' if rank_macro == rank_micro else 'NON'}")


if __name__ == "__main__":
    main()
