"""Phase B — marche de l'emploi EN RESEAU : la ou la commutation casse.

Chaque agent a k contacts fixes (graphe dirige aleatoire). Sa probabilite
d'embauche depend de la part m_i de ses contacts employes (cooptation) :

    f_i = F0 * (c0 + (1 - c0) * m_i)        beta = 1 - c0 : couplage local

  - beta = 0 : f_i = F0 constant -> aucun couplage, commutation triviale.
  - beta = 1 : f_i = F0 * m_i    -> cooptation pure ; un chomeur entoure de
    chomeurs est piege. Des poches de chomage correlees se forment : la vue
    champ moyen (qui remplace m_i par le taux global e) surestime l'embauche
    des pieges -> elle sous-estime le chomage. C'est l'echec attendu (H7).

Separation : employe -> chomeur avec proba DELTA + choc transitoire.
Le choc (pic de separations autour de t=SHOCK_T) cree du chomage frais et
revele la difference entre reprise homogene (MF) et reprise entravee par la
structure locale (verite micro).

Trois evaluations :
  1. network_micro_run : verite terrain, vectorisee (gather sur contacts).
  2. meanfield_run     : vue MF 1D, e_{t+1} = G(e_t) — cout independant de N.
  3. LearnedOperator   : EDMD a dictionnaire polynomial — un operateur macro
     appris sur des runs micro a PETIT N, applique a cout independant de N.
Plus :
  4. commutation_residual : le "jugement de commutation empirique" — mesure,
     sans verite terrain externe, si la vue MF a le droit d'etre utilisee.
"""

from __future__ import annotations

import numpy as np

# --- parametres du modele reseau -------------------------------------------

K_CONTACTS = 4      # contacts par agent
F0 = 0.50           # proba d'embauche max par trimestre
DELTA = 0.05        # separation de base
SHOCK_AMPL = 0.30   # surcroit de separation au pic du choc (crise severe)
SHOCK_T = 8.0       # centre du choc
SHOCK_W = 4.0       # largeur du choc
INIT_UNEMP = 0.07

# Topologies :
#  - "random" : k contacts tires au hasard -> graphe localement arborescent,
#    pas de clustering ; la theorie (et la Phase B, 1er run, cf. JOURNAL)
#    montre que le champ moyen y reste valide meme a beta=1.
#  - "ring"   : contacts = voisins +/-1, +/-2 sur un anneau -> forte structure
#    locale ; les poches de chomage ne guerissent que par leurs interfaces,
#    le champ moyen surestime la reprise. C'est la que la commutation casse.
RING_OFFSETS = (-2, -1, 1, 2)


def delta_t(t: float) -> float:
    """Taux de separation avec choc transitoire (gaussien) autour de SHOCK_T."""
    return DELTA + SHOCK_AMPL * float(np.exp(-((t - SHOCK_T) / SHOCK_W) ** 2))


# ---------------------------------------------------------------------------
# 1) verite micro : dynamique sur le reseau, vectorisee
# ---------------------------------------------------------------------------

def network_micro_run(n: int, t_steps: int, beta: float, seed: int,
                      topology: str = "ring", return_state: bool = False,
                      return_coupling: bool = False):
    """Simule la dynamique en reseau. Retourne l'emploi global e_t par pas.

    Deterministe a (n, beta, seed, topology) fixes -> la materialisation du
    Macro-Type reseau est bit-a-bit reproductible (H9).
    """
    rng = np.random.default_rng(seed)
    employed = rng.random(n) > INIT_UNEMP
    if topology == "random":
        contacts = rng.integers(0, n, size=(n, K_CONTACTS))  # graphe fixe
    elif topology == "ring":
        idx = np.arange(n)
        contacts = np.stack([(idx + o) % n for o in RING_OFFSETS], axis=1)
    else:
        raise ValueError(f"topologie inconnue : {topology}")

    c0 = 1.0 - beta
    traj = []
    coupling = []  # h_t = part moyenne de contacts employes CHEZ LES CHOMEURS
    for t in range(t_steps):
        m = employed[contacts].mean(axis=1)          # part de contacts employes
        n_unemp = int((~employed).sum())
        coupling.append(float(m[~employed].mean()) if n_unemp else 1.0)
        f = F0 * (c0 + beta * m)                     # proba d'embauche locale
        dlt = delta_t(float(t))
        r = rng.random(n)
        sep = employed & (r < dlt)
        hired = ~employed & (r < f)
        employed = (employed & ~sep) | hired
        traj.append(float(employed.mean()))
    if return_state:
        return traj, employed, contacts
    if return_coupling:
        return traj, coupling
    return traj


# ---------------------------------------------------------------------------
# 2) vue champ moyen : m_i remplace par e global -> recursion 1D
# ---------------------------------------------------------------------------

def meanfield_run(t_steps: int, beta: float,
                  e0: float = 1.0 - INIT_UNEMP) -> list[float]:
    """Vue MF : e_{t+1} = e(1-delta_t) + (1-e) * F0 * (c0 + beta*e).
    Cout O(t), independant de N. EXACTE ssi m_i est interchangeable avec e
    (pas de correlations locales) — c'est le jugement de commutation."""
    c0 = 1.0 - beta
    e = e0
    traj = []
    for t in range(t_steps):
        e = e * (1.0 - delta_t(float(t))) + (1.0 - e) * F0 * (c0 + beta * e)
        traj.append(e)
    return traj


# ---------------------------------------------------------------------------
# 3) operateur macro appris (EDMD, dictionnaire polynomial)
# ---------------------------------------------------------------------------

class LearnedOperator:
    """Operateur macro appris : EDMD a dictionnaire polynomial sur coordonnees
    RETARDEES (plongement de Takens). Apprend

        e_{t+1} = somme_j w_j * phi_j(e_t, e_{t-1}, delta_t)

    sur des runs micro a petit N, par moindres carres. Le retard e_{t-1} est
    necessaire quand e_t seul n'est pas markovien (cas anneau : la vitesse de
    reprise depend de la structure des poches de chomage, que le couple
    (e_t, e_t - e_{t-1}) resume mieux — cf. JOURNAL, iteration H8).
    Application : cout O(t), independant de N."""

    def __init__(self, degree: int = 3, delay: int = 1):
        self.degree = degree
        self.delay = delay
        self.w: np.ndarray | None = None

    def _features(self, e: np.ndarray, e_prev: np.ndarray,
                  t: np.ndarray) -> np.ndarray:
        dlt = np.array([delta_t(float(x)) for x in np.atleast_1d(t)])
        e = np.atleast_1d(e)
        e_prev = np.atleast_1d(e_prev)
        cols = [np.ones_like(e)]
        for p in range(1, self.degree + 1):
            cols.append(e ** p)
        if self.delay:
            cols.append(e_prev)
            cols.append(e_prev * e)
            cols.append(e - e_prev)          # vitesse (structure des poches)
            cols.append((e - e_prev) * e)
        cols.append(dlt)
        cols.append(dlt * e)
        return np.stack(cols, axis=1)

    def fit(self, n_train: int, t_steps: int, beta: float,
            seeds: list[int], topology: str = "ring") -> "LearnedOperator":
        xs, xps, ys, ts = [], [], [], []
        e0 = 1.0 - INIT_UNEMP
        for s in seeds:
            traj = network_micro_run(n_train, t_steps, beta, s,
                                     topology=topology)
            e = np.array([e0] + traj)
            e_prev = np.array([e0, e0] + traj[:-1])  # e_{-1} := e_0
            xs.append(e[:-1])
            xps.append(e_prev[:-1])
            ys.append(e[1:])
            ts.append(np.arange(t_steps, dtype=float))
        phi = self._features(np.concatenate(xs), np.concatenate(xps),
                             np.concatenate(ts))
        self.w, *_ = np.linalg.lstsq(phi, np.concatenate(ys), rcond=None)
        return self

    def run(self, t_steps: int, e0: float = 1.0 - INIT_UNEMP) -> list[float]:
        assert self.w is not None, "fit() d'abord"
        e, e_prev = e0, e0
        traj = []
        for t in range(t_steps):
            e_next = float((self._features(np.array([e]), np.array([e_prev]),
                                           np.array([float(t)])) @ self.w)[0])
            e, e_prev = e_next, e
            traj.append(e)
        return traj


# ---------------------------------------------------------------------------
# 3bis) vue ENRICHIE : fermeture de moments apprise sur (e, h)
# ---------------------------------------------------------------------------

class ClosureOperator:
    """Vue enrichie V = (e, h) ou h = part moyenne de contacts employes chez
    les chomeurs — l'observable qui pilote exactement l'embauche :

        e_{t+1} = e(1-delta_t) + (1-e) * F0 * (c0 + beta*h)   [IDENTITE exacte
                                                               en esperance]
        h_{t+1} = W . phi(e_t, h_t, h_{t-1}, delta_t)          [fermeture APPRISE]

    C'est une fermeture de moments dont le terme de fermeture est appris par
    moindres carres (EDMD sur l'observable de couplage) a partir de runs micro
    a petit N. Application : cout O(t), independant de N.
    A l'initialisation iid : h_0 = e_0 (aucune correlation locale au depart).
    """

    def __init__(self, beta: float, degree: int = 2):
        self.beta = beta
        self.degree = degree
        self.w: np.ndarray | None = None

    def _features(self, e: np.ndarray, h: np.ndarray, h_prev: np.ndarray,
                  t: np.ndarray) -> np.ndarray:
        dlt = np.array([delta_t(float(x)) for x in np.atleast_1d(t)])
        e, h, h_prev = (np.atleast_1d(a) for a in (e, h, h_prev))
        cols = [np.ones_like(e), e, h, h_prev, e * h, h - h_prev,
                dlt, dlt * h]
        if self.degree >= 2:
            cols += [e ** 2, h ** 2, (h - h_prev) * h]
        return np.stack(cols, axis=1)

    def fit(self, n_train: int, t_steps: int, seeds: list[int],
            topology: str = "ring") -> "ClosureOperator":
        e0 = 1.0 - INIT_UNEMP
        xs_e, xs_h, xs_hp, ys, ts = [], [], [], [], []
        for s in seeds:
            traj, hs = network_micro_run(n_train, t_steps, self.beta, s,
                                         topology=topology,
                                         return_coupling=True)
            e_states = np.array([e0] + traj[:-1])   # e_t (etat de debut de pas)
            h_states = np.array(hs)                 # h_t (meme etat)
            h_prev = np.array([hs[0]] + hs[:-1])    # h_{t-1}
            xs_e.append(e_states[:-1])
            xs_h.append(h_states[:-1])
            xs_hp.append(h_prev[:-1])
            ys.append(h_states[1:])
            ts.append(np.arange(t_steps - 1, dtype=float))
        phi = self._features(np.concatenate(xs_e), np.concatenate(xs_h),
                             np.concatenate(xs_hp), np.concatenate(ts))
        self.w, *_ = np.linalg.lstsq(phi, np.concatenate(ys), rcond=None)
        return self

    def run(self, t_steps: int, e0: float = 1.0 - INIT_UNEMP) -> list[float]:
        assert self.w is not None, "fit() d'abord"
        c0 = 1.0 - self.beta
        e, h, h_prev = e0, e0, e0   # init iid -> h_0 = e_0
        traj = []
        for t in range(t_steps):
            # identite exacte pour e ; fermeture apprise pour h
            e_next = e * (1.0 - delta_t(float(t))) \
                + (1.0 - e) * F0 * (c0 + self.beta * h)
            h_next = float((self._features(np.array([e]), np.array([h]),
                                           np.array([h_prev]),
                                           np.array([float(t)])) @ self.w)[0])
            h_next = min(max(h_next, 0.0), 1.0)
            e, h, h_prev = e_next, h_next, h
            traj.append(e)
        return traj


# ---------------------------------------------------------------------------
# 4) jugement de commutation empirique (detecteur, sans verite externe)
# ---------------------------------------------------------------------------

def commutation_residual(beta: float, t_steps: int = 40,
                         n_probe: int = 20_000, n_seeds: int = 5,
                         topology: str = "ring") -> dict:
    """Backtest interne : rejoue quelques micro a PETIT N (cout modeste, une
    fois) et mesure le residu max entre la vue MF et l'ensemble micro,
    normalise par le bruit MC inter-runs. residu >> 1 -> la vue MF n'a pas le
    droit d'etre utilisee (commutation cassee). C'est le mecanisme par lequel
    le TYPE decide du routage — sans connaitre la verite a grand N."""
    runs = np.array([network_micro_run(n_probe, t_steps, beta, 500 + s,
                                       topology=topology)
                     for s in range(n_seeds)])
    mean = runs.mean(axis=0)
    noise = runs.std(axis=0, ddof=1).mean() + 1e-9
    mf = np.array(meanfield_run(t_steps, beta))
    residual = float(np.max(np.abs(mf - mean)))
    return {"residual": residual, "noise": float(noise),
            "ratio": residual / noise,
            "commutation_ok": residual / noise <= 3.0}
