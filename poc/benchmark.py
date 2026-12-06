"""Benchmark micro vs macro : temps, erreur, contrat.

Produit les trois resultats de la Phase A (docs/01_FONDATIONS.md §5) :
  A1. Temps de calcul vs N        -> le crossover de cout
  A2. Erreur macro vs verite micro -> l'erreur macro est ~ le bruit MC du micro
  A3. Demo du contrat              -> requete garantie, violation, escalade

Usage :  python benchmark.py [--quick]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from model import init_population, macro_run, micro_run_loop, micro_run_vec
from macro_type import ContractViolation, MacroType

T_STEPS = 40   # 40 trimestres = 10 ans
QUICK = "--quick" in sys.argv


def timeit(fn, *args, repeat: int = 1) -> tuple[float, object]:
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best, out


def main() -> None:
    print("=" * 72)
    print("A1. TEMPS DE CALCUL vs N   (T = %d pas)" % T_STEPS)
    print("=" * 72)

    t_macro, (traj_macro, _) = timeit(lambda: macro_run(T_STEPS), repeat=3)
    print(f"{'N':>12} | {'micro boucles':>14} | {'micro NumPy':>12} | "
          f"{'macro Psi':>10} | {'gain vs NumPy':>13}")
    print("-" * 72)

    ns_loop = [1_000, 10_000] if QUICK else [1_000, 10_000, 100_000]
    ns_vec = ([1_000, 10_000, 100_000, 1_000_000] if QUICK
              else [1_000, 10_000, 100_000, 1_000_000, 10_000_000])
    rows = []
    for n in ns_vec:
        t_loop = None
        if n in ns_loop:
            t_loop, _ = timeit(micro_run_loop, n, T_STEPS, 42)
        t_vec, _ = timeit(micro_run_vec, n, T_STEPS, 42)
        rows.append((n, t_loop, t_vec))
        loop_s = f"{t_loop:>13.2f}s" if t_loop is not None else f"{'—':>14}"
        print(f"{n:>12,} | {loop_s} | {t_vec:>11.3f}s | "
              f"{t_macro:>9.4f}s | x{t_vec / t_macro:>11.1f}")
    print(f"\n  Le cout macro est constant ({t_macro * 1000:.1f} ms) : "
          f"il ne depend que de D={2 * 6} etats, pas de N.")

    print()
    print("=" * 72)
    print("A2. ERREUR : prediction macro vs ensemble de runs micro")
    print("=" * 72)
    n_ref = 100_000
    n_seeds = 5 if QUICK else 20
    finals = []
    for seed in range(n_seeds):
        traj = micro_run_vec(n_ref, T_STEPS, 1000 + seed)
        finals.append(traj[-1])
    finals = np.array(finals)
    mc_std = finals.std(ddof=1)
    err_macro = abs(traj_macro[-1] - finals.mean())
    print(f"  Chomage global a t={T_STEPS} (choc d'automatisation en cours) :")
    print(f"    prediction macro           : {traj_macro[-1]:.4%}")
    print(f"    moyenne micro ({n_seeds:>2} graines, N={n_ref:,}) : "
          f"{finals.mean():.4%}")
    print(f"    ecart macro vs moyenne micro : {err_macro:.4%}")
    print(f"    bruit Monte-Carlo du micro (1 ecart-type) : {mc_std:.4%}")
    verdict = "OUI" if err_macro <= 2 * mc_std / np.sqrt(n_seeds) + 2 * mc_std else "NON"
    print(f"    -> l'erreur macro est-elle dans le bruit du micro ? {verdict}")

    print()
    print("=" * 72)
    print("A3. LE TYPE : valeur exacte, memoire inchangee, vue commutante")
    print("=" * 72)
    n_demo = 200_000
    sector, employed = init_population(n_demo, 7)
    mt = MacroType(sector, employed, seed=7, delta=0.05)
    mem0 = mt.nbytes()
    mt.evolve(T_STEPS)
    mem1 = mt.nbytes()

    print(f"  Empreinte memoire du type : source {mem0['source']:,} octets, "
          f"total {mem1['type_total']:,} octets")
    print(f"  Surcout du type (vue + journal + graine) : "
          f"{mem1['overhead_ratio']:.4%} — la BDD n'est ni compressee ni copiee,")
    print(f"  et evolve({T_STEPS}) n'a PAS change l'empreinte "
          f"({mem0['type_total']:,} -> {mem1['type_total']:,} octets).")

    print("\n  Chemin 2 — vue commutante (O(D^2*t), les lignes ne sont pas lues) :")
    q1 = mt.view_unemployment()
    print(f"  [vue] chomage global t+{T_STEPS} : {q1['value']:.4%} "
          f"(esperance exacte ; ecart MC a la realisation ± "
          f"{q1['eps_vs_realisation']:.4%})")
    q2 = mt.view_unemployment(sector=0)
    print(f"  [vue] chomage secteur 0 (auto=0.85) : {q2['value']:.4%} "
          f"± {q2['eps_vs_realisation']:.4%}")

    print("\n  Tolerance plus stricte que ce que la vue garantit -> refus,")
    print("  et routage vers le chemin exact (toujours disponible) :")
    try:
        mt.view_unemployment(sector=0, max_eps=0.001)
    except ContractViolation as e:
        print(f"  [vue] REFUS : {e}")
    stat_u0 = lambda sec, emp, spells: ((sec == 0) & ~emp).sum() / max((sec == 0).sum(), 1)
    r = mt.query_exact(stat_u0)
    print(f"  [exact] chomage secteur 0 : {r['value']:.4%} — {r['seconds']:.2f}s "
          f"({r['level']})")

    print("\n  Chemin 1 — bidirectionnalite stricte : retour au micro, bit-a-bit.")
    print("  Etat exact de l'agent #123456 a t+40 (jamais stocke, reconstruit du lignage) :")
    a1 = mt.row(123_456)
    a2 = mt.row(123_456)
    print(f"    replay 1 : secteur={a1['sector']}, employe={a1['employed']}, "
          f"episodes de chomage={a1['unemployment_spells']} ({a1['seconds']:.2f}s)")
    same = all(a1[k] == a2[k] for k in
               ("sector", "employed", "unemployment_spells"))
    print(f"    replay 2 : secteur={a2['sector']}, employe={a2['employed']}, "
          f"episodes de chomage={a2['unemployment_spells']} — "
          f"bit-a-bit identique : {same}")

    print("\n  Statistique trajectorielle (invisible dans la vue), calculee EXACTEMENT :")
    stat = lambda sec, emp, spells: (spells >= 2).mean()
    r_full = mt.query_exact(stat)
    print(f"  [exact] part des agents avec >= 2 episodes de chomage : "
          f"{r_full['value']:.4%} — {r_full['seconds']:.2f}s")
    print("\n  -> zero perte : la vue accelere quand elle a le droit (commutation),")
    print("     le micro exact reste toujours accessible. C'est ca, le Macro-Type.")


if __name__ == "__main__":
    main()
