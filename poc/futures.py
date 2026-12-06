"""Phase D — le moteur de futurs : choix -> impacts -> futurs probables.

LE use case cible : une BDD massive (population), un avenir incertain
(parametres exogenes tires de distributions), un ensemble de CHOIX possibles
(politiques). Le moteur explore, pour chaque choix, la distribution des
futurs, chiffre les impacts, identifie les futurs les plus probables — et se
valide contre la simulation micro (meme processus, agents reels de la BDD).

Modele : marche de l'emploi a 6 secteurs sous choc d'automatisation.
  Etat agent : (secteur, employe). Couplage global (fermeture exacte).
  Incertain (tire par futur) : amplitude du choc, date du choc, rigidite
  de l'embauche kappa.
  Choix (politiques) :
    - laisser-faire
    - reconversion (rho% / trimestre des chomeurs des 2 secteurs les plus
      exposes migrent vers les 2 moins exposes ; cout par personne formee)
    - subvention a l'embauche (+s% sur la proba d'embauche ; cout par
      embauche subventionnee)
    - combinaisons.
  Impacts mesures par futur : chomage final, pic de chomage, cout budgetaire,
  crise (pic > seuil).

Deux chemins d'evaluation du MEME processus :
  macro : recursion sur Psi (D=12), ~micro-secondes par futur -> on peut
          explorer des MILLIERS de futurs par choix.
  micro : agents de la BDD, verite terrain pour la validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --- structure de la population ---------------------------------------------

N_SECTORS = 6
AUTOMATION = np.array([0.85, 0.60, 0.40, 0.25, 0.10, 0.05])
SECTOR_SHARES = np.array([0.22, 0.20, 0.18, 0.16, 0.14, 0.10])
INIT_UNEMP = 0.07
EXPOSED = (0, 1)      # secteurs sources de la reconversion
SAFE = (4, 5)         # secteurs cibles

DELTA_BASE = 0.030
F0 = 0.35
MOBILITY = 0.10
T_HORIZON = 40        # 10 ans
CRISIS_PEAK = 0.25    # crise := pic de chomage > 25 %

RETRAIN_COST = 8.0    # k€ par personne reconvertie
SUBSIDY_COST = 4.0    # k€ par embauche subventionnee


@dataclass(frozen=True)
class ModelConfig:
    """Toutes les constantes du modele, exposables comme parametres.
    Les defauts reproduisent exactement le comportement historique
    (les tests H13 restent bit-a-bit identiques)."""
    automation: tuple = tuple(AUTOMATION)
    sector_shares: tuple = tuple(SECTOR_SHARES)
    init_unemp: float = INIT_UNEMP
    delta_base: float = DELTA_BASE
    f0: float = F0
    mobility: float = MOBILITY
    crisis_peak: float = CRISIS_PEAK
    retrain_cost: float = RETRAIN_COST
    subsidy_cost: float = SUBSIDY_COST
    exposed: tuple = EXPOSED
    safe: tuple = SAFE


DEFAULT_CFG = ModelConfig()


# --- l'incertain : prior sur les parametres exogenes --------------------------

@dataclass(frozen=True)
class FutureParams:
    shock_ampl: float   # surcroit max de separations du au choc IA
    shock_t0: float     # date du pic du choc
    kappa: float        # rigidite de l'embauche au chomage sectoriel


def sample_futures(k: int, seed: int = 0,
                   ampl: tuple[float, float] = (0.005, 0.14),
                   t0: tuple[float, float] = (8.0, 18.0),
                   kappa: tuple[float, float] = (2.0, 12.0)
                   ) -> list[FutureParams]:
    """Tire k futurs du prior (bornes configurables). MEMES tirages pour tous
    les choix (variables communes) : la comparaison entre choix est appariee.
    Prior par defaut large : du choc quasi nul au choc severe — c'est cette
    dispersion qui cree des futurs qualitativement differents."""
    rng = np.random.default_rng(seed)
    return [FutureParams(shock_ampl=float(a), shock_t0=float(b),
                         kappa=float(c))
            for a, b, c in zip(rng.uniform(*ampl, k),
                               rng.uniform(*t0, k),
                               rng.uniform(*kappa, k))]


# --- les choix : politiques publiques -----------------------------------------

@dataclass(frozen=True)
class Choice:
    name: str
    retrain_rate: float = 0.0    # part des chomeurs exposes reconvertis / pas
    subsidy: float = 0.0         # bonus multiplicatif sur l'embauche


CHOICES = [
    Choice("laisser-faire"),
    Choice("reconversion 2%", retrain_rate=0.02),
    Choice("reconversion 5%", retrain_rate=0.05),
    Choice("subvention +20%", subsidy=0.20),
    Choice("combine 2% + 20%", retrain_rate=0.02, subsidy=0.20),
]


# --- dynamique (macro et micro appliquent EXACTEMENT les memes regles) --------

def _delta_s(t: float, p: FutureParams,
             cfg: ModelConfig = DEFAULT_CFG) -> np.ndarray:
    shock = 1.0 / (1.0 + np.exp(-(t - p.shock_t0) / 4.0))
    return cfg.delta_base + p.shock_ampl * np.asarray(cfg.automation) * shock


def _hire(u_rate: np.ndarray, p: FutureParams, c: Choice,
          cfg: ModelConfig = DEFAULT_CFG) -> np.ndarray:
    return np.minimum(cfg.f0 * (1.0 + c.subsidy) / (1.0 + p.kappa * u_rate),
                      0.95)


@dataclass
class Outcome:
    final_unemp: float
    peak_unemp: float
    budget: float          # k€ par habitant (cout cumule / N)
    crisis: bool


# --- chemin MACRO : recursion sur Psi, cout independant de N -------------------

def macro_future(p: FutureParams, c: Choice, t_horizon: int = T_HORIZON,
                 return_traj: bool = False,
                 schedule: list[tuple[int, Choice]] | None = None,
                 cfg: ModelConfig = DEFAULT_CFG):
    """schedule : politiques sequentielles [(t_debut, Choice), ...] —
    permet les decisions a plusieurs etages (arbre de branchement).
    Si None : politique unique c sur tout l'horizon.
    cfg : toutes les constantes du modele (parametrables par l'API)."""
    sched = sorted(schedule or [(0, c)], key=lambda x: x[0])
    shares = np.asarray(cfg.sector_shares)
    exposed = list(cfg.exposed)
    safe = list(cfg.safe)
    psi = np.zeros((len(shares), 2))
    psi[:, 1] = shares * (1 - cfg.init_unemp)
    psi[:, 0] = shares * cfg.init_unemp
    budget = 0.0
    peak = 0.0
    traj = []
    for t in range(t_horizon):
        for t_start, pol in sched:
            if t >= t_start:
                c = pol
        mass = psi.sum(axis=1)
        u_rate = np.where(mass > 0, psi[:, 0] / np.maximum(mass, 1e-12), 0.0)
        dlt = _delta_s(float(t), p, cfg)
        hire = _hire(u_rate, p, c, cfg)
        mob_w = hire / hire.sum()

        new = np.zeros_like(psi)
        # employes : separations
        new[:, 1] += psi[:, 1] * (1 - dlt)
        new[:, 0] += psi[:, 1] * dlt
        # chomeurs : reconversion d'abord (politique), puis embauche/mobilite
        u = psi[:, 0].copy()
        if c.retrain_rate > 0:
            moved = u[exposed] * c.retrain_rate
            u[exposed] -= moved
            for dst in safe:
                u[dst] += moved.sum() / len(safe)
            budget += moved.sum() * cfg.retrain_cost
        hired = u * hire
        if c.subsidy > 0:
            budget += hired.sum() * cfg.subsidy_cost
        stay_u = u - hired
        new[:, 1] += hired
        # mobilite des chomeurs restants
        new[:, 0] += stay_u * (1 - cfg.mobility)
        new[:, 0] += cfg.mobility * stay_u.sum() * mob_w
        psi = new
        u_now = float(psi[:, 0].sum())
        peak = max(peak, u_now)
        if return_traj:
            traj.append(u_now)
    out = Outcome(final_unemp=float(psi[:, 0].sum()), peak_unemp=peak,
                  budget=budget, crisis=peak > cfg.crisis_peak)
    return (out, traj) if return_traj else out


# --- chemin MICRO : les agents de la BDD (verite pour la validation) -----------

def make_population(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"sector": rng.choice(N_SECTORS, size=n, p=SECTOR_SHARES),
            "employed": rng.random(n) > INIT_UNEMP}


def micro_future(pop: dict[str, np.ndarray], p: FutureParams, c: Choice,
                 seed: int) -> Outcome:
    rng = np.random.default_rng(seed)
    sector = pop["sector"].copy()
    employed = pop["employed"].copy()
    n = sector.size
    budget = 0.0
    peak = 0.0
    for t in range(T_HORIZON):
        u_rate = np.zeros(N_SECTORS)
        for s in range(N_SECTORS):
            m = sector == s
            tot = m.sum()
            u_rate[s] = ((m & ~employed).sum() / tot) if tot else 0.0
        dlt = _delta_s(float(t), p)
        hire = _hire(u_rate, p, c)
        mob_w = hire / hire.sum()

        r = rng.random(n)
        # reconversion (avant embauche, comme au macro)
        if c.retrain_rate > 0:
            exposed_u = ~employed & np.isin(sector, EXPOSED)
            moved = exposed_u & (r < c.retrain_rate)
            n_mov = int(moved.sum())
            if n_mov:
                sector[moved] = rng.choice(SAFE, size=n_mov)
                budget += n_mov * RETRAIN_COST
        r2 = rng.random(n)
        sep = employed & (r2 < dlt[sector])
        hired = ~employed & (r2 < hire[sector])
        if c.subsidy > 0:
            budget += int(hired.sum()) * SUBSIDY_COST
        movers = ~employed & ~hired & (rng.random(n) < MOBILITY)
        employed = (employed & ~sep) | hired
        n_mv = int(movers.sum())
        if n_mv:
            sector[movers] = rng.choice(N_SECTORS, size=n_mv, p=mob_w)
        u_now = float((~employed).mean())
        peak = max(peak, u_now)
    return Outcome(final_unemp=float((~employed).mean()), peak_unemp=peak,
                   budget=budget / n, crisis=peak > CRISIS_PEAK)


# --- analyse : distribution des futurs et impacts des choix --------------------

MODES = [
    ("choc absorbe", lambda o: o.peak_unemp < 0.15),
    ("recession puis reprise", lambda o: 0.15 <= o.peak_unemp
     and o.final_unemp < 0.12),
    ("crise durable", lambda o: 0.15 <= o.peak_unemp
     and o.final_unemp >= 0.12),
]


@dataclass
class ChoiceReport:
    choice: Choice
    outcomes: list[Outcome] = field(default_factory=list)

    def stat(self, fn) -> np.ndarray:
        return np.array([fn(o) for o in self.outcomes])

    def summary(self) -> dict:
        fin = self.stat(lambda o: o.final_unemp)
        peak = self.stat(lambda o: o.peak_unemp)
        bud = self.stat(lambda o: o.budget)
        modes = {name: float(np.mean([cond(o) for o in self.outcomes]))
                 for name, cond in MODES}
        return {
            "E_final": float(fin.mean()),
            "P10_final": float(np.percentile(fin, 10)),
            "P90_final": float(np.percentile(fin, 90)),
            "E_peak": float(peak.mean()),
            "P_crise": float(np.mean([o.crisis for o in self.outcomes])),
            "E_budget": float(bud.mean()),
            "CVaR10_final": float(fin[fin >= np.percentile(fin, 90)].mean()),
            "modes": modes,
        }


def explore(futures: list[FutureParams],
            choices: list[Choice] = CHOICES) -> list[ChoiceReport]:
    """Exploration macro complete : |choices| x |futures| rollouts."""
    return [ChoiceReport(c, [macro_future(p, c) for p in futures])
            for c in choices]
