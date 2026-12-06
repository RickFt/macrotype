"""Le Macro-Type : la BDD entiere comme valeur de premiere classe.

Semantique (cf. docs/02_LE_TYPE.md) — la valeur au temps t est representee
INTENSIONNELLEMENT, sans perte et sans changer l'empreinte memoire :

    DB_t  ==  (DB_0, journal d'operateurs, graine sigma)

  - DB_0   : la source micro, intacte (memoire = |DB_0|, inchangee) ;
  - journal: les operateurs appliques (ici : t pas de la dynamique) ;
  - sigma  : la graine qui fixe la realisation canonique du processus
             stochastique -> toute materialisation est bit-a-bit reproductible.

Trois chemins d'evaluation, UNE seule semantique (exacte) :
  1. materialize()      : replay du lignage -> etat micro exact a t, O(N*t)
     (ou O(N*Delta) si un checkpoint de cache est actif — voir plus bas).
  2. vue commutante Psi : quand get_V o M_micro = M_macro o get_V, la vue
     evolue en O(D^2*t) SANS toucher les lignes. Ici la dynamique est a
     couplage global : au niveau esperance la commutation est exacte
     (fermeture de champ moyen) ; l'ecart a la realisation canonique est le
     bruit Monte-Carlo O(1/sqrt(N)) — quantifie, jamais cache.
  3. mode approche      : repondre depuis la vue avec borne (optionnel,
     l'utilisateur le demande explicitement via max_eps).

Checkpoint (optionnel, hors contrat memoire du type) :
  Le mur de materialisation O(N*T) est reel des qu'on demande l'etat micro.
  `keep_checkpoint=True` autorise un cache d'evaluation (etat + RNG a t_snap)
  pour reprendre le replay en O(N*(t - t_snap)) sans changer la semantique
  bit-a-bit. Ce cache n'est PAS la valeur du type : clear_checkpoint()
  restaure l'empreinte DB_0 + O(1). Couplage fort : le checkpoint n'ouvre
  PAS le raccourci macro ; il ne fait que rendre le chemin exact moins cher
  a re-interroger.

Aucune information n'est detruite : le chemin exact est toujours disponible.
"""

from __future__ import annotations

import math
import time

import numpy as np

from model import (
    D,
    MOBILITY,
    N_SECTORS,
    delta_s,
    f_s,
    macro_step,
)


class ContractViolation(Exception):
    """Le mode approche ne peut pas garantir la tolerance demandee."""


class MacroType:
    """Valeur = la base entiere. Les operations sont des morphismes DB -> DB."""

    def __init__(self, sector: np.ndarray, employed: np.ndarray,
                 seed: int = 0, delta: float = 0.05,
                 keep_checkpoint: bool = False):
        # --- DB_0 : la source, intacte. C'est LA valeur, pas un resume. ---
        self._sector0 = np.ascontiguousarray(sector)
        self._employed0 = np.ascontiguousarray(employed, dtype=bool)
        self.n = len(sector)

        # --- lignage : journal + graine (representation intensionnelle) ---
        self.t = 0            # nombre de pas d'evolution appliques
        self.seed = seed      # fixe la realisation canonique
        self.delta = delta    # confiance 1-delta du mode approche
        self.keep_checkpoint = bool(keep_checkpoint)
        # cache d'evaluation (hors valeur du type) : None | dict
        self._checkpoint = None

        # --- vue commutante Psi (derivee de DB_0, pas un remplacement) ---
        psi = np.zeros((N_SECTORS, 2))
        for s in range(N_SECTORS):
            mask = self._sector0 == s
            psi[s, 1] = (mask & self._employed0).sum()
            psi[s, 0] = (mask & ~self._employed0).sum()
        self.psi = (psi / self.n).ravel()

        # bruit MC de la realisation canonique autour de l'esperance (DKW)
        self.eps_mc = math.sqrt(math.log(2.0 / delta) / (2.0 * self.n))

    # ------------------------------------------------------------------
    # memoire : l'empreinte du type = la source + O(1)
    # ------------------------------------------------------------------

    def nbytes(self) -> dict:
        src = self._sector0.nbytes + self._employed0.nbytes
        overhead = self.psi.nbytes + 64  # vue (D floats) + journal/graine
        cache = 0
        if self._checkpoint is not None:
            cache = (self._checkpoint["sector"].nbytes
                     + self._checkpoint["employed"].nbytes
                     + self._checkpoint["spells"].nbytes)
        return {"source": src, "type_total": src + overhead,
                "overhead_ratio": overhead / src,
                "checkpoint_cache": cache}

    def clear_checkpoint(self) -> None:
        """Oublie le cache d'evaluation. L'empreinte redevient DB_0 + O(1)."""
        self._checkpoint = None

    # ------------------------------------------------------------------
    # operation d'evolution : n'evalue RIEN au niveau micro (paresseux)
    # ------------------------------------------------------------------

    def evolve(self, t_steps: int) -> "MacroType":
        """Applique t_steps operateurs au journal. La vue commutante Psi est
        mise a jour en O(D^2) par pas ; les N lignes ne sont pas touchees."""
        for _ in range(t_steps):
            self.psi = macro_step(self.psi, float(self.t))
            self.t += 1
        return self

    # ------------------------------------------------------------------
    # chemin 1 : materialisation exacte (replay du lignage)
    # ------------------------------------------------------------------

    def materialize(self) -> dict:
        """Reconstruit l'etat micro EXACT au temps t : replay deterministe de
        la realisation canonique (graine sigma). Deux appels donnent les memes
        bits.

        Si keep_checkpoint=True, un cache d'evaluation permet de reprendre
        depuis t_snap (O(N*(t-t_snap))) au lieu de DB_0 (O(N*t)). Le cache
        n'appartient pas a la valeur du type — cf. clear_checkpoint().
        """
        t0 = time.perf_counter()

        if (self._checkpoint is not None
                and self._checkpoint["t"] == self.t):
            elapsed = time.perf_counter() - t0
            return {
                "sector": self._checkpoint["sector"].copy(),
                "employed": self._checkpoint["employed"].copy(),
                "spells": self._checkpoint["spells"].copy(),
                "seconds": elapsed,
                "from_checkpoint": True,
                "replayed_steps": 0,
            }

        if (self._checkpoint is not None
                and self._checkpoint["t"] > self.t):
            # evolve ne recule jamais ; garde-fou si l'horloge a ete retouchee
            self._checkpoint = None

        if (self._checkpoint is not None
                and 0 < self._checkpoint["t"] < self.t):
            start_t = self._checkpoint["t"]
            sector = self._checkpoint["sector"].copy()
            employed = self._checkpoint["employed"].copy()
            spells = self._checkpoint["spells"].copy()
            rng = np.random.default_rng()
            rng.bit_generator.state = self._checkpoint["rng_state"]
        else:
            start_t = 0
            sector = self._sector0.copy()
            employed = self._employed0.copy()
            spells = np.zeros(self.n, dtype=np.int32)
            rng = np.random.default_rng(self.seed)

        for t in range(start_t, self.t):
            u_rate = np.zeros(N_SECTORS)
            for s in range(N_SECTORS):
                mask = sector == s
                tot = mask.sum()
                u_rate[s] = ((mask & ~employed).sum() / tot) if tot else 0.0
            dlt = delta_s(float(t))
            hire = f_s(u_rate)
            mob_w = hire / hire.sum()
            r1 = rng.random(self.n)
            r2 = rng.random(self.n)
            sep = employed & (r1 < dlt[sector])
            hired = ~employed & (r1 < hire[sector])
            movers = ~employed & ~hired & (r2 < MOBILITY)
            spells += sep.astype(np.int32)
            employed = (employed & ~sep) | hired
            n_mov = int(movers.sum())
            if n_mov:
                sector[movers] = rng.choice(N_SECTORS, size=n_mov, p=mob_w)

        elapsed = time.perf_counter() - t0
        if self.keep_checkpoint:
            self._checkpoint = {
                "t": self.t,
                "sector": sector.copy(),
                "employed": employed.copy(),
                "spells": spells.copy(),
                "rng_state": rng.bit_generator.state,
            }

        return {"sector": sector, "employed": employed, "spells": spells,
                "seconds": elapsed,
                "from_checkpoint": False,
                "replayed_steps": self.t - start_t}

    def row(self, i: int) -> dict:
        """Etat micro exact de la ligne i au temps t (via materialisation)."""
        st = self.materialize()
        return {"agent": i, "t": self.t,
                "sector": int(st["sector"][i]),
                "employed": bool(st["employed"][i]),
                "unemployment_spells": int(st["spells"][i]),
                "seconds": st["seconds"], "exact": True}

    def query_exact(self, statistic) -> dict:
        """Statistique arbitraire (y compris trajectorielle) sur la
        realisation canonique — EXACTE, via materialisation."""
        st = self.materialize()
        return {"value": float(statistic(st["sector"], st["employed"],
                                          st["spells"])),
                "level": "micro (materialisation exacte)",
                "seconds": st["seconds"], "exact": True}

    # ------------------------------------------------------------------
    # chemin 2 : vue commutante (exacte au niveau esperance, O(D^2*t))
    # ------------------------------------------------------------------

    def view_unemployment(self, sector: int | None = None,
                          max_eps: float | None = None) -> dict:
        """Repond depuis la vue Psi sans toucher les lignes.

        La recursion macro est la poussee EXACTE de l'esperance du processus
        (commutation de champ moyen). L'ecart a la realisation canonique est
        le bruit MC de celle-ci : eps_mc = sqrt(ln(2/delta)/2N). Si max_eps
        est plus strict que ce que la vue garantit -> ContractViolation :
        l'appelant route vers query_exact() (le chemin exact existe toujours).
        """
        p = self.psi.reshape(N_SECTORS, 2)
        if sector is None:
            value = float(p[:, 0].sum())
            eps = self.eps_mc
        else:
            mass = float(p[sector].sum())
            value = float(p[sector, 0] / mass)
            eps = self.eps_mc / mass  # filtre -> renormalisation
        if max_eps is not None and eps > max_eps:
            raise ContractViolation(
                f"la vue garantit ±{eps:.4f} vs la realisation canonique, "
                f"tolerance demandee {max_eps:.4f} -> router vers query_exact()")
        return {"value": value, "eps_vs_realisation": eps,
                "confidence": 1 - self.delta, "level": "vue commutante Psi",
                "exact_expectation": True}
