"""Macro-Type PoC — marche de l'emploi sous choc d'automatisation.

Trois implementations du MEME processus stochastique :
  1. micro_run_loop   : boucles Python pures (representatif du code metier naif)
  2. micro_run_vec    : NumPy vectorise (baseline forte, style AgentTorch CPU)
  3. macro_run        : evolution de la distribution Psi, cout independant de N

Etat d'un agent : (secteur s in [0, S), employe e in {0, 1}).
Dynamique par pas de temps (trimestre) :
  - separation : un employe du secteur s perd son emploi avec proba delta_s(t),
    qui croit avec l'intensite d'automatisation du secteur (choc sigmoide).
  - embauche   : un chomeur du secteur s retrouve un emploi avec proba
    f_s(Psi) = f0 / (1 + kappa * U_s)  ou U_s est le taux de chomage du
    secteur s -> couplage de champ moyen (interaction GLOBALE, non lineaire).
  - mobilite   : un chomeur non embauche change de secteur avec proba m
    (choix proportionnel aux embauches relatives des autres secteurs).

Les agents transitionnent independamment conditionnellement aux agregats,
donc la fermeture champ moyen est EXACTE : la recursion macro donne
l'esperance exacte du processus micro. Les runs micro s'en ecartent
uniquement par le bruit Monte-Carlo O(1/sqrt(N)).
"""

from __future__ import annotations

import math
import random

import numpy as np

# ---------------------------------------------------------------------------
# Parametres du modele
# ---------------------------------------------------------------------------

N_SECTORS = 6

# Intensite d'automatisation par secteur (0 = insensible, 1 = tres expose)
AUTOMATION = np.array([0.85, 0.60, 0.40, 0.25, 0.10, 0.05])

DELTA_BASE = 0.030   # taux de separation de base par trimestre
DELTA_AUTO = 0.060   # surcroit maximal de separation du au choc IA
SHOCK_T0 = 12.0      # centre du choc sigmoide (trimestres)
SHOCK_SCALE = 4.0    # raideur du choc

F0 = 0.35            # proba de retour a l'emploi de base
KAPPA = 8.0          # sensibilite de l'embauche au chomage sectoriel (champ moyen)
MOBILITY = 0.10      # proba qu'un chomeur non embauche change de secteur

D = 2 * N_SECTORS    # dimension de l'etat macro Psi (secteur x statut)


def delta_s(t: float) -> np.ndarray:
    """Taux de separation par secteur au temps t (choc d'automatisation)."""
    shock = 1.0 / (1.0 + np.exp(-(t - SHOCK_T0) / SHOCK_SCALE))
    return DELTA_BASE + DELTA_AUTO * AUTOMATION * shock


def f_s(unemp_rate: np.ndarray) -> np.ndarray:
    """Proba d'embauche par secteur, fonction du chomage sectoriel (champ moyen)."""
    return F0 / (1.0 + KAPPA * unemp_rate)


# ---------------------------------------------------------------------------
# Etat initial
# ---------------------------------------------------------------------------

SECTOR_SHARES = np.array([0.22, 0.20, 0.18, 0.16, 0.14, 0.10])
INIT_UNEMP = 0.07  # chomage initial uniforme


def init_population(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Tire une population micro (sector, employed) ~ distribution initiale."""
    rng = np.random.default_rng(seed)
    sector = rng.choice(N_SECTORS, size=n, p=SECTOR_SHARES)
    employed = (rng.random(n) > INIT_UNEMP).astype(np.int8)
    return sector, employed


def init_psi() -> np.ndarray:
    """Distribution initiale exacte Psi_0 sur les D etats (secteur, statut)."""
    psi = np.zeros((N_SECTORS, 2))
    psi[:, 1] = SECTOR_SHARES * (1 - INIT_UNEMP)   # employes
    psi[:, 0] = SECTOR_SHARES * INIT_UNEMP         # chomeurs
    return psi.ravel()  # ordre : (s0,U),(s0,E),(s1,U),(s1,E),...


def unemployment_by_sector(psi: np.ndarray) -> np.ndarray:
    """U_s = part de chomeurs dans chaque secteur (agregat de couplage)."""
    p = psi.reshape(N_SECTORS, 2)
    mass = p.sum(axis=1)
    return np.where(mass > 0, p[:, 0] / np.maximum(mass, 1e-12), 0.0)


# ---------------------------------------------------------------------------
# 1) Micro naif : boucles Python (code metier typique)
# ---------------------------------------------------------------------------

def micro_run_loop(n: int, t_steps: int, seed: int) -> list[float]:
    """Simulation agent par agent en Python pur. Retourne le chomage global par pas."""
    py_rng = random.Random(seed)
    rng = np.random.default_rng(seed)
    sector_a, employed_a = init_population(n, seed)
    sector = sector_a.tolist()
    employed = employed_a.tolist()

    traj = []
    for t in range(t_steps):
        # agregats (necessaires au couplage champ moyen)
        unemp_cnt = [0] * N_SECTORS
        tot_cnt = [0] * N_SECTORS
        for i in range(n):
            tot_cnt[sector[i]] += 1
            if employed[i] == 0:
                unemp_cnt[sector[i]] += 1
        u_rate = [unemp_cnt[s] / tot_cnt[s] if tot_cnt[s] else 0.0
                  for s in range(N_SECTORS)]

        dlt = delta_s(float(t))
        hire = [F0 / (1.0 + KAPPA * u_rate[s]) for s in range(N_SECTORS)]
        # poids de mobilite ~ embauches relatives
        hw_sum = sum(hire)
        mob_w = [h / hw_sum for h in hire]

        for i in range(n):
            s = sector[i]
            if employed[i] == 1:
                if py_rng.random() < dlt[s]:
                    employed[i] = 0
            else:
                if py_rng.random() < hire[s]:
                    employed[i] = 1
                elif py_rng.random() < MOBILITY:
                    # changement de secteur pondere par l'embauche
                    r = py_rng.random()
                    acc = 0.0
                    for s2 in range(N_SECTORS):
                        acc += mob_w[s2]
                        if r < acc:
                            sector[i] = s2
                            break
        traj.append(sum(1 for e in employed if e == 0) / n)
    _ = rng  # parite d'interface
    return traj


# ---------------------------------------------------------------------------
# 2) Micro vectorise : NumPy (baseline forte)
# ---------------------------------------------------------------------------

def micro_run_vec(n: int, t_steps: int, seed: int,
                  return_state: bool = False):
    """Meme processus, vectorise. Retourne chomage global par pas (+ etat final)."""
    rng = np.random.default_rng(seed)
    sector, employed = init_population(n, seed)
    employed = employed.astype(bool)

    traj = []
    for t in range(t_steps):
        u_rate = np.zeros(N_SECTORS)
        for s in range(N_SECTORS):
            mask = sector == s
            tot = mask.sum()
            u_rate[s] = ((mask & ~employed).sum() / tot) if tot else 0.0

        dlt = delta_s(float(t))
        hire = f_s(u_rate)
        mob_w = hire / hire.sum()

        r1 = rng.random(n)
        r2 = rng.random(n)
        # separations
        sep = employed & (r1 < dlt[sector])
        # embauches
        hired = ~employed & (r1 < hire[sector])
        # mobilite des chomeurs restants
        movers = ~employed & ~hired & (r2 < MOBILITY)
        employed = (employed & ~sep) | hired
        n_mov = movers.sum()
        if n_mov:
            sector[movers] = rng.choice(N_SECTORS, size=n_mov, p=mob_w)
        traj.append(float((~employed).mean()))

    if return_state:
        return traj, (sector, employed)
    return traj


# ---------------------------------------------------------------------------
# 3) Macro : evolution de Psi, cout independant de N
# ---------------------------------------------------------------------------

def macro_transition_matrix(psi: np.ndarray, t: float) -> np.ndarray:
    """Matrice de transition M(Psi, t) sur les D etats. Non lineaire en Psi
    via le couplage champ moyen (les taux d'embauche dependent de U_s(Psi))."""
    u_rate = unemployment_by_sector(psi)
    dlt = delta_s(t)
    hire = f_s(u_rate)
    mob_w = hire / hire.sum()

    m = np.zeros((D, D))
    for s in range(N_SECTORS):
        iu, ie = 2 * s, 2 * s + 1
        # employe -> chomeur (separation) / reste employe
        m[ie, iu] = dlt[s]
        m[ie, ie] = 1.0 - dlt[s]
        # chomeur -> employe (embauche)
        m[iu, ie] = hire[s]
        stay_u = (1.0 - hire[s])
        # chomeur non embauche : mobilite vers secteur s2 (etat chomeur de s2)
        for s2 in range(N_SECTORS):
            if s2 == s:
                continue
            m[iu, 2 * s2] += stay_u * MOBILITY * mob_w[s2]
        m[iu, iu] += stay_u * (1.0 - MOBILITY * (1.0 - mob_w[s]))
    return m


def macro_step(psi: np.ndarray, t: float) -> np.ndarray:
    return psi @ macro_transition_matrix(psi, t)


def macro_run(t_steps: int, psi0: np.ndarray | None = None) -> tuple[list[float], np.ndarray]:
    """Evolution macro. Retourne le chomage global par pas et Psi final.
    Cout : O(T * D^2) — independant de N."""
    psi = init_psi() if psi0 is None else psi0.copy()
    traj = []
    for t in range(t_steps):
        psi = macro_step(psi, float(t))
        traj.append(float(psi.reshape(N_SECTORS, 2)[:, 0].sum()))
    return traj, psi
