"""Phase B — cartographie de la frontiere de commutation et reparation.

Pour chaque intensite de couplage local beta :
  - verite terrain : moyenne de 10 runs micro a N=100 000 (graines 1000+)
  - bruit MC       : ecart-type inter-runs (le micro lui-meme ne fait pas mieux)
  - vue MF         : recursion 1D (cout independant de N)
  - operateur appris (EDMD) : calibre sur 3 runs a N=20 000 (graines 100+,
    disjointes de l'evaluation), applique a cout independant de N
  - detecteur      : jugement de commutation empirique (n_probe=20 000)

Erreurs mesurees a t=T_STEPS (fin de trajectoire, apres choc et reprise).

Usage : python benchmark_phaseB.py
"""

from __future__ import annotations

import numpy as np

from model_network import (
    ClosureOperator,
    LearnedOperator,
    commutation_residual,
    meanfield_run,
    network_micro_run,
)

T_STEPS = 40
N_TRUTH = 100_000
N_TRAIN = 20_000
TRUTH_SEEDS = list(range(1000, 1010))
TRAIN_SEEDS = [100, 101, 102]
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def evaluate(beta: float, topology: str) -> dict:
    runs = np.array([network_micro_run(N_TRUTH, T_STEPS, beta, s,
                                       topology=topology)
                     for s in TRUTH_SEEDS])
    truth = runs.mean(axis=0)
    noise = float(runs.std(axis=0, ddof=1)[-1])
    noise_max = float(runs.std(axis=0, ddof=1).max())

    mf = np.array(meanfield_run(T_STEPS, beta))
    edmd = np.array(LearnedOperator(degree=3)
                    .fit(N_TRAIN, T_STEPS, beta, TRAIN_SEEDS,
                         topology=topology).run(T_STEPS))
    enriched = np.array(ClosureOperator(beta)
                        .fit(N_TRAIN, T_STEPS, TRAIN_SEEDS,
                             topology=topology).run(T_STEPS))

    det = commutation_residual(beta, T_STEPS, topology=topology)
    return {
        "topology": topology,
        "beta": beta,
        "unemp_peak": 1.0 - float(truth.min()),
        "noise": noise,
        "noise_max": noise_max,
        "err_mf": float(abs(mf[-1] - truth[-1])),
        "err_mf_max": float(np.max(np.abs(mf - truth))),
        "err_edmd_max": float(np.max(np.abs(edmd - truth))),
        "err_enriched": float(abs(enriched[-1] - truth[-1])),
        "err_enriched_max": float(np.max(np.abs(enriched - truth))),
        "detector_ratio": det["ratio"],
        "detector_ok": det["commutation_ok"],
    }


def main() -> None:
    print("=" * 78)
    print("PHASE B — frontiere de commutation (T=%d, verite: %d runs N=%s)"
          % (T_STEPS, len(TRUTH_SEEDS), f"{N_TRUTH:,}"))
    print("=" * 78)
    results = []
    for topology in ("random", "ring"):
        print(f"\n--- topologie : {topology} "
              f"({'localement arborescent, sans clustering' if topology == 'random' else 'anneau 1D, forte structure locale'}) ---")
        print(f"{'beta':>5} | {'chom.pic':>8} | {'bruitMax':>8} | "
              f"{'MF max':>8} | {'EDMD max':>8} | {'ENR max':>8} | "
              f"{'detecteur':>16}")
        print("-" * 78)
        for beta in BETAS:
            r = evaluate(beta, topology)
            results.append(r)
            verdict = ("commutation OK" if r["detector_ok"]
                       else "VUE MF INTERDITE")
            print(f"{r['beta']:>5.2f} | {r['unemp_peak']:>7.2%} | "
                  f"{r['noise_max']:>8.5f} | {r['err_mf_max']:>8.5f} | "
                  f"{r['err_edmd_max']:>8.5f} | {r['err_enriched_max']:>8.5f} | "
                  f"{verdict:>16} (r={r['detector_ratio']:.1f})")

    print("\nLecture (erreurs = max sur toute la trajectoire, vs verite N=100k) :")
    print("  - MF   : vue champ moyen 1D (e). Valide tant que ~< 3x bruit.")
    print("  - EDMD : operateur appris sur e avec retard (Takens).")
    print("  - ENR  : vue enrichie (e,h) — identite exacte sur e + fermeture")
    print("    apprise sur h (N_train=20k, graines disjointes de la verite).")
    print("  - detecteur : jugement de commutation empirique — decide du")
    print("    routage SANS connaitre la verite terrain a grand N.")
    return results


if __name__ == "__main__":
    main()
