"""Benchmark GPU — couts mesures en secondes ET en dollars.

Compare, sur la dynamique reseau (anneau, beta=1, le cas le plus hostile) :
  - micro NumPy (CPU)            : baseline vectorisee classique
  - micro torch CPU              : meme noyau, runtime torch
  - micro torch CUDA (RTX 4070)  : l'equivalent local d'AgentTorch
  - chemin vue (operateur macro) : cout independant de N

Conversion en dollars : tarifs cloud 2026 configures dans mtengine.CostModel
(vCPU c6i ~0.17$/h par coeur sature, GPU A10G/L4 ~1.00$/h). Les temps mesures
localement approximent les temps cloud a la classe de materiel pres —
simplification declaree, l'ordre de grandeur est le message.

Scenario industriel : CALIBRATION — S=200 jeux de parametres x E=10 graines.
C'est le regime reel (AgentTorch rapporte des gains de calibration x3000) :
le chemin vue n'y paie les sondes micro qu'UNE fois par point de frontiere,
puis chaque evaluation est un rollout en microsecondes.

Usage : python benchmark_gpu.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from mtengine import CostModel

from model_network import F0, INIT_UNEMP, RING_OFFSETS, delta_t, network_micro_run

T = 40
BETA = 1.0
COST = CostModel()


def micro_torch(n: int, device: str, seed: int = 0) -> float:
    """Noyau anneau beta=1 en torch. Retourne le taux d'emploi final."""
    g = torch.Generator(device=device).manual_seed(seed)
    emp = (torch.rand(n, generator=g, device=device) > INIT_UNEMP)
    for t in range(T):
        m = torch.zeros(n, device=device)
        for o in RING_OFFSETS:
            m += torch.roll(emp, o).float()
        m /= len(RING_OFFSETS)
        f = F0 * m  # beta = 1
        r = torch.rand(n, generator=g, device=device)
        sep = emp & (r < delta_t(float(t)))
        hired = ~emp & (r < f)
        emp = (emp & ~sep) | hired
    if device == "cuda":
        torch.cuda.synchronize()
    return float(emp.float().mean())


def timed(fn, *args, sync_cuda=False, repeat=1):
    best = float("inf")
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args)
        if sync_cuda:
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best, out


def view_rollout_seconds() -> float:
    """Cout d'un rollout de vue (recursion 2D apprise ou analytique)."""
    t0 = time.perf_counter()
    e = 1.0 - INIT_UNEMP
    h = e
    for t in range(T):
        e = e * (1 - delta_t(float(t))) + (1 - e) * F0 * h
        h = 0.9 * h + 0.1 * e  # forme du rollout : meme nombre d'operations
    return time.perf_counter() - t0


def main() -> None:
    assert torch.cuda.is_available(), "CUDA requis pour ce benchmark"
    gpu = torch.cuda.get_device_name(0)
    print("=" * 78)
    print(f"COUTS MESURES — anneau beta=1, T={T} | GPU : {gpu}")
    print("=" * 78)

    # echauffement CUDA (compilation des noyaux)
    micro_torch(100_000, "cuda")

    rows = []
    print(f"{'N':>13} | {'NumPy CPU':>12} | {'torch CPU':>12} | "
          f"{'torch CUDA':>12} | {'CUDA $':>10}")
    print("-" * 78)
    for n in (1_000_000, 10_000_000, 100_000_000):
        t_np = t_tc = None
        if n <= 10_000_000:
            t_np, _ = timed(lambda: network_micro_run(n, T, BETA, 0,
                                                      topology="ring"))
            t_tc, _ = timed(micro_torch, n, "cpu")
        t_cu, _ = timed(micro_torch, n, "cuda", sync_cuda=True)
        usd_cu = COST.usd(t_cu, "gpu")
        rows.append((n, t_np, t_tc, t_cu))
        np_s = f"{t_np:>11.2f}s" if t_np else f"{'—':>12}"
        tc_s = f"{t_tc:>11.2f}s" if t_tc else f"{'—':>12}"
        print(f"{n:>13,} | {np_s} | {tc_s} | {t_cu:>11.3f}s | "
              f"{usd_cu:>9.6f}$")

    t_view = min(view_rollout_seconds() for _ in range(50))
    print(f"\n  chemin vue (rollout 2D)     : {t_view * 1e6:>8.1f} µs "
          f"— independant de N ({COST.usd(t_view):.2e} $)")

    # ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("SCENARIO CALIBRATION : S=200 parametres x E=10 graines, N=10^7")
    print("=" * 78)
    n_cal = 10_000_000
    s_runs, e_runs = 200, 10
    t_one_cuda = [r for r in rows if r[0] == n_cal][0][3]
    micro_total = t_one_cuda * s_runs * e_runs
    # chemin vue : sondes micro (une fois, petit N) + rollouts
    t_probe, _ = timed(lambda: network_micro_run(20_000, T, BETA, 0,
                                                 topology="ring"))
    probes = t_probe * 8            # 5 sondes detecteur + 3 apprentissage
    view_total = probes + s_runs * t_view
    print(f"  micro GPU  : {s_runs}x{e_runs} runs x {t_one_cuda:.2f}s "
          f"= {micro_total / 60:>7.1f} min  -> {COST.usd(micro_total, 'gpu'):>8.4f} $")
    print(f"  chemin vue : sondes {probes:.2f}s + {s_runs} rollouts "
          f"= {view_total:>7.2f} s    -> {COST.usd(view_total):>8.6f} $")
    print(f"  rapport de cout : x{COST.usd(micro_total, 'gpu') / COST.usd(view_total):,.0f}")
    print("\n  NB : chaque reponse du chemin vue est routee par le jugement de")
    print("  commutation (certificat) ; les cas refuses repartent au micro GPU.")


if __name__ == "__main__":
    main()
