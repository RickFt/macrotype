"""mtengine — le moteur Macro-Type generique.

Semantique (docs/02_LE_TYPE.md) : la valeur est LA BASE ENTIERE, representee
intensionnellement (source + noyau + graine + horloge t). Zero perte, memoire
invariante. Les vues macro sont des observables ; chaque vue peut etre liee a
un operateur macro (analytique ou appris). Le ROUTEUR choisit, requete par
requete, le chemin d'evaluation le moins cher autorise :

    chemin "view"        : rollout de l'operateur macro, O(dim(V) * t),
                           independant de N — autorise seulement si le
                           JUGEMENT DE COMMUTATION (backtest a petit N) passe ;
    chemin "view" (enrichi) : si le MF / operateur lie est refuse, option
                           d'apprendre une fermeture (LearnedOperator) sur les
                           sondes et de re-tester le jugement — toujours sans
                           chiffre soft : soit ca passe, soit materialize ;
    chemin "materialize" : replay exact du lignage, O(N * t), toujours
                           disponible, bit-a-bit reproductible (reprise
                           O(N*Delta) si keep_checkpoint=True).

Chaque reponse porte un CERTIFICAT : chemin choisi, borne d'erreur, verdict du
detecteur, temps mesure et cout en dollars (modele de cout configurable).
C'est le contrat d'auditabilite qui n'existe dans aucun moteur actuel : Spark
materialise sans certifier, Feldera incremente sans notion de vue approchee,
AgentTorch simule sans algebre de routage.

Hypothese documentee du detecteur : le noyau doit etre constructible sur une
sous-population (kernel.init(sous-source)) — la sonde a petit N est un modele
reduit de la meme dynamique (finite-size scaling standard).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

Source = dict[str, np.ndarray]
State = dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Noyau de dynamique (le "M_micro" enregistre comme operateur du type)
# ---------------------------------------------------------------------------

class Kernel(Protocol):
    """Dynamique micro : init construit l'etat depuis une source (de taille
    quelconque), step avance d'un pas. Doit etre pur : tout l'aleatoire passe
    par rng (c'est ce qui rend le lignage rejouable bit a bit)."""

    def init(self, source: Source, rng: np.random.Generator) -> State: ...

    def step(self, state: State, t: int, rng: np.random.Generator) -> State: ...


# ---------------------------------------------------------------------------
# Vues et operateurs macro
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """Observable macro : get(state) -> vecteur psi de dimension fixe."""
    name: str
    get: Callable[[State], np.ndarray]


class ViewOperator(Protocol):
    """Operateur macro d'une vue : rollout(psi_0, t) -> trajectoire (t, dim).
    Cout attendu : independant de N."""

    def rollout(self, psi0: np.ndarray, t_steps: int) -> np.ndarray: ...


class AnalyticOperator:
    """Operateur macro donne en forme fermee : psi_{t+1} = step(psi_t, t)."""

    def __init__(self, step: Callable[[np.ndarray, int], np.ndarray]):
        self._step = step

    def rollout(self, psi0: np.ndarray, t_steps: int) -> np.ndarray:
        psi = np.asarray(psi0, dtype=float)
        out = np.empty((t_steps, psi.size))
        for t in range(t_steps):
            psi = np.asarray(self._step(psi, t), dtype=float)
            out[t] = psi
        return out


class LearnedOperator:
    """EDMD generique : psi_{t+1} = W . phi(psi_t, psi_{t-1}, u_t) appris par
    moindres carres (ridge) sur des trajectoires sondes fournies par le moteur.
    Dictionnaire : polynomes degre<=2 sur psi, retard (Takens), et entrees
    exogenes connues u_t (ex : taux de choc) via time_features."""

    def __init__(self, degree: int = 2,
                 time_features: Callable[[int], np.ndarray] | None = None,
                 ridge: float = 1e-8):
        self.degree = degree
        self.time_features = time_features or (lambda t: np.zeros(0))
        self.ridge = ridge
        self.w: np.ndarray | None = None
        self._dim: int | None = None

    def _phi(self, psi: np.ndarray, psi_prev: np.ndarray,
             t: int) -> np.ndarray:
        cols = [np.array([1.0]), psi, psi_prev, psi - psi_prev]
        if self.degree >= 2:
            cols.append(psi ** 2)
            outer = np.outer(psi, psi)[np.triu_indices(psi.size, k=1)]
            cols.append(outer.ravel())
        u = np.atleast_1d(self.time_features(t)).astype(float)
        cols.append(u)
        if u.size:
            cols.append(np.kron(u, psi))
        return np.concatenate(cols)

    def fit(self, trajectories: list[np.ndarray]) -> "LearnedOperator":
        """trajectories : liste de tableaux (t_steps, dim), psi_0 en tete."""
        xs, ys = [], []
        for traj in trajectories:
            self._dim = traj.shape[1]
            for t in range(1, traj.shape[0]):
                prev = traj[t - 2] if t >= 2 else traj[t - 1]
                xs.append(self._phi(traj[t - 1], prev, t - 1))
                ys.append(traj[t])
        phi = np.stack(xs)
        y = np.stack(ys)
        a = phi.T @ phi + self.ridge * np.eye(phi.shape[1])
        self.w = np.linalg.solve(a, phi.T @ y)
        return self

    def rollout(self, psi0: np.ndarray, t_steps: int) -> np.ndarray:
        assert self.w is not None, "fit() d'abord"
        psi = np.asarray(psi0, dtype=float)
        prev = psi.copy()
        out = np.empty((t_steps, psi.size))
        for t in range(t_steps):
            nxt = self._phi(psi, prev, t) @ self.w
            nxt = np.clip(nxt, 0.0, 1.0)  # vues = proportions dans le PoC
            prev, psi = psi, nxt
            out[t] = psi
        return out


# ---------------------------------------------------------------------------
# Cout : le certificat parle en secondes ET en dollars
# ---------------------------------------------------------------------------

@dataclass
class CostModel:
    """Tarifs par defaut ~ cloud 2026 : vCPU (c6i) et GPU (A10G/L4)."""
    cpu_usd_per_hour: float = 0.17
    gpu_usd_per_hour: float = 1.00

    def usd(self, seconds: float, device: str = "cpu") -> float:
        rate = self.gpu_usd_per_hour if device == "gpu" else self.cpu_usd_per_hour
        return seconds * rate / 3600.0


@dataclass
class Certificate:
    """Audit du *chemin d'evaluation* — pas une borne AQP universelle.

    Qui a repondu (path), exactitude sous commutation ou materialize,
    residu/bruit du detecteur, cout. Une surface peut enrichir eps via
    calibration (ex. conformal hindcast) ; le moteur ne pretend pas que
    eps soit toujours une garantie statistique.

    Champs optionnels (challenge lifts, defauts neutres) :
    reference=model_micro rappelle que 'exact' est relatif au noyau ;
    pathwise_p95 / probe_ladder_ok / tau_used / recert_horizon /
    probe_cost_s / break_even_n documentent le feu vert.
    """
    path: str                     # "view" | "view_enriched" | "materialize"
    exact: bool
    eps: float                    # ecart annonce (souvent 0 si exact; sinon heuristique / surface)
    confidence: float
    detector_ratio: float | None  # residu/bruit du jugement de commutation
    seconds: float
    usd: float
    detail: str = ""
    reference: str = "model_micro"
    pathwise_p95: float | None = None
    probe_ladder_ok: bool | None = None
    tau_used: float | None = None
    recert_horizon: int | None = None
    probe_cost_s: float | None = None
    break_even_n: float | None = None
    panels_agree: bool | None = None
    seed_stable: bool | None = None
    no_approx: bool = True  # contract: never serve soft uncertified numbers


@dataclass
class Answer:
    value: object
    certificate: Certificate


# ---------------------------------------------------------------------------
# Le detecteur : jugement de commutation empirique
# ---------------------------------------------------------------------------

@dataclass
class DetectorReport:
    ratio: float
    noise: float
    ok: bool
    n_probe: int
    n_seeds: int
    # challenge lifts (optional; defaults keep old call sites valid)
    residual_vs_mean: float = 0.0
    pathwise_p95: float = 0.0
    pathwise_max: float = 0.0
    ok_pathwise: bool = True
    panels_agree: bool = True
    seed_stable: bool = True
    ladder_ok: bool = True
    panel_ratios: tuple = ()


class CommutationDetector:
    """Backtest a petit N : l'operateur macro reproduit-il l'ensemble des
    sondes micro au bruit MC pres ? Decide du routage SANS verite terrain
    a grand N. threshold : ratio residu/bruit tolere (3 = conservateur).

    No-approximation contract: on doubt → ok=False → materialize/refuse.
    Never invents a soft number.

    Lifts (C4/C11/C18):
      pathwise_guard: P95 residus couples par graine
      multi_panel: plusieurs tailles de sonde doivent s'accorder
      seed_batches: plusieurs lots de graines doivent s'accorder
      min_n_probe: refuse si n_probe trop petit (biais de panel)
    """

    def __init__(self, n_probe: int = 20_000, n_seeds: int = 5,
                 threshold: float = 3.0, probe_seed0: int = 500,
                 pathwise_guard: bool = True,
                 pathwise_factor: float = 2.0,
                 multi_panel: int = 2,
                 seed_batches: int = 2,
                 min_n_probe: int = 1_000):
        self.n_probe = int(n_probe)
        self.n_seeds = int(n_seeds)
        self.threshold = float(threshold)
        self.probe_seed0 = int(probe_seed0)
        self.pathwise_guard = bool(pathwise_guard)
        self.pathwise_factor = float(pathwise_factor)
        self.multi_panel = max(1, int(multi_panel))
        self.seed_batches = max(1, int(seed_batches))
        self.min_n_probe = int(min_n_probe)

    def probe_trajectories(self, mv: "MacroValue", view: View,
                           t_steps: int, n_probe: int | None = None,
                           probe_seed0: int | None = None) -> list[np.ndarray]:
        n_probe = self.n_probe if n_probe is None else int(n_probe)
        seed0 = self.probe_seed0 if probe_seed0 is None else int(probe_seed0)
        trajs = []
        for s in range(self.n_seeds):
            st, psis = mv._replay_probe(view, t_steps, n_probe, seed0 + s)
            trajs.append(psis)
        return trajs

    def _check_one(self, mv: "MacroValue", view: View, op: ViewOperator,
                   t_steps: int, n_probe: int, probe_seed0: int) -> DetectorReport:
        trajs = np.stack(self.probe_trajectories(
            mv, view, t_steps, n_probe=n_probe, probe_seed0=probe_seed0))
        mean = trajs.mean(axis=0)
        noise = float(trajs.std(axis=0, ddof=1).mean()) + 1e-12
        psi0 = mv._probe_psi0(view, n_probe, probe_seed0)
        pred = op.rollout(psi0, t_steps)
        residual = float(np.max(np.abs(pred - mean)))
        ratio = residual / noise
        seed_res = []
        for s in range(self.n_seeds):
            psi0_s = mv._probe_psi0(view, n_probe, probe_seed0 + s)
            pred_s = op.rollout(psi0_s, t_steps)
            seed_res.append(float(np.max(np.abs(pred_s - trajs[s]))))
        seed_res_a = np.asarray(seed_res, dtype=float)
        p95 = float(np.percentile(seed_res_a, 95)) if len(seed_res_a) else residual
        pmax = float(np.max(seed_res_a)) if len(seed_res_a) else residual
        ok_mean = ratio <= self.threshold
        pw_thr = self.threshold * self.pathwise_factor
        ok_pw = (p95 / noise) <= pw_thr
        ok = bool(ok_mean and (ok_pw if self.pathwise_guard else True))
        return DetectorReport(
            ratio=ratio, noise=noise, ok=ok,
            n_probe=n_probe, n_seeds=self.n_seeds,
            residual_vs_mean=residual,
            pathwise_p95=p95, pathwise_max=pmax, ok_pathwise=ok_pw,
        )

    def check(self, mv: "MacroValue", view: View, op: ViewOperator,
              t_steps: int) -> DetectorReport:
        # C11: refuse undersized probes (no approx via lucky tiny panel)
        if self.n_probe < self.min_n_probe:
            return DetectorReport(
                ratio=float("inf"), noise=1.0, ok=False,
                n_probe=self.n_probe, n_seeds=self.n_seeds,
                panels_agree=False, seed_stable=False, ladder_ok=False,
            )

        # Panel sizes: full, and geometrically smaller (still ≥ min_n_probe)
        sizes = [self.n_probe]
        n = self.n_probe
        for _ in range(self.multi_panel - 1):
            n = max(self.min_n_probe, n // 2)
            if n not in sizes:
                sizes.append(n)

        # Seed batches: shifted probe_seed0 blocks (C18)
        batch_seeds = [
            self.probe_seed0 + b * (self.n_seeds + 7)
            for b in range(self.seed_batches)
        ]

        panel_ratios = []
        oks = []
        reports = []
        for n_probe in sizes:
            for seed0 in batch_seeds:
                rep = self._check_one(mv, view, op, t_steps, n_probe, seed0)
                reports.append(rep)
                panel_ratios.append(rep.ratio)
                oks.append(bool(rep.ok))

        primary = reports[0]
        panels_agree = len(set(oks)) == 1
        seed_stable = panels_agree  # same predicate across batches×sizes
        ladder_ok = panels_agree and all(oks)
        # No-approx: authorize only if EVERY panel/batch says ok
        ok = bool(ladder_ok)
        return DetectorReport(
            ratio=primary.ratio, noise=primary.noise, ok=ok,
            n_probe=self.n_probe, n_seeds=self.n_seeds,
            residual_vs_mean=primary.residual_vs_mean,
            pathwise_p95=primary.pathwise_p95,
            pathwise_max=primary.pathwise_max,
            ok_pathwise=primary.ok_pathwise,
            panels_agree=panels_agree,
            seed_stable=seed_stable,
            ladder_ok=ladder_ok,
            panel_ratios=tuple(float(x) for x in panel_ratios),
        )


# ---------------------------------------------------------------------------
# La valeur : MacroValue
# ---------------------------------------------------------------------------

@dataclass
class _ViewBinding:
    view: View
    operator: ViewOperator | None = None
    report: DetectorReport | None = None
    checked_t: int = -1
    enriched: bool = False
    enrich_attempted: bool = False


class MacroValue:
    """La BDD entiere comme valeur de premiere classe.

    Representation intensionnelle : (source, kernel, seed, t). La source n'est
    jamais modifiee ni copiee par evolve() ; materialize() reconstruit l'etat
    micro exact a t par replay deterministe.
    """

    def __init__(self, source: Source, kernel: Kernel, seed: int = 0,
                 delta: float = 0.05, cost: CostModel | None = None,
                 detector: CommutationDetector | None = None,
                 keep_checkpoint: bool = False):
        lens = {len(v) for v in source.values()}
        assert len(lens) == 1, "toutes les colonnes doivent avoir meme longueur"
        self._source = {k: np.ascontiguousarray(v) for k, v in source.items()}
        self.n = lens.pop()
        self.kernel = kernel
        self.seed = seed
        self.t = 0
        self.delta = delta
        self.cost = cost or CostModel()
        self.detector = detector or CommutationDetector()
        self.keep_checkpoint = bool(keep_checkpoint)
        self._checkpoint = None  # cache d'evaluation hors valeur du type
        self._bindings: dict[str, _ViewBinding] = {}
        # bruit MC de la realisation canonique (DKW, cf. doc 01 §3.3)
        self.eps_mc = math.sqrt(math.log(2.0 / delta) / (2.0 * self.n))

    # -- lois du type -------------------------------------------------------

    def nbytes(self) -> dict:
        src = sum(v.nbytes for v in self._source.values())
        cache = 0
        if self._checkpoint is not None:
            cache = sum(v.nbytes for v in self._checkpoint["state"].values())
        return {"source": src, "type_total": src + 128,
                "overhead_ratio": 128 / src, "checkpoint_cache": cache}

    def clear_checkpoint(self) -> None:
        """Oublie le cache d'evaluation. Empreinte -> source + O(1)."""
        self._checkpoint = None

    def evolve(self, t_steps: int) -> "MacroValue":
        """Paresseux : avance l'horloge du lignage. Aucun calcul micro."""
        self.t += t_steps
        # time advanced ⇒ prior view authorizations are stale
        for b in self._bindings.values():
            b.checked_t = -1
        return self

    def refresh(self, delta: Source | None = None,
                append_rows: Source | None = None) -> "MacroValue":
        """IVM-lite / DBSP-inspired *source* update (not a soft approx).

        - ``delta``: in-place column updates (same length, same keys subset)
        - ``append_rows``: concatenate new rows (all columns required)

        Invalidates checkpoints and view authorizations (must re-gate).
        Materialize remains bit-exact w.r.t. the new source + journal clock.
        """
        if delta is not None:
            for k, v in delta.items():
                if k not in self._source:
                    raise KeyError(f"refresh delta unknown column {k}")
                arr = np.asarray(v)
                if arr.shape != self._source[k].shape:
                    raise ValueError(
                        f"delta shape {arr.shape} != source {self._source[k].shape}"
                    )
                self._source[k] = np.ascontiguousarray(arr)
        if append_rows is not None:
            keys = set(self._source)
            if set(append_rows) != keys:
                raise ValueError("append_rows must provide all source columns")
            n_add = None
            for k in keys:
                col = np.asarray(append_rows[k])
                if n_add is None:
                    n_add = col.shape[0]
                elif col.shape[0] != n_add:
                    raise ValueError("append_rows columns length mismatch")
                self._source[k] = np.concatenate(
                    [self._source[k], np.ascontiguousarray(col)], axis=0)
            self.n = int(self._source[next(iter(keys))].shape[0])
            self.eps_mc = math.sqrt(math.log(2.0 / self.delta) / (2.0 * self.n))
        self.clear_checkpoint()
        for b in self._bindings.values():
            b.checked_t = -1
            b.report = None
        return self

    # -- replays ------------------------------------------------------------

    def _replay(self, source: Source, seed: int, t_steps: int,
                view: View | None = None,
                start_t: int = 0, start_state: State | None = None,
                rng_state=None):
        if start_state is not None and rng_state is not None and start_t > 0:
            rng = np.random.default_rng()
            rng.bit_generator.state = rng_state
            state = {k: v.copy() for k, v in start_state.items()}
        else:
            rng = np.random.default_rng(seed)
            state = self.kernel.init({k: v.copy() for k, v in source.items()}, rng)
            start_t = 0
        psis = []
        for t in range(start_t, t_steps):
            state = self.kernel.step(state, t, rng)
            if view is not None:
                psis.append(np.asarray(view.get(state), dtype=float))
        return state, (np.stack(psis) if psis else None), rng.bit_generator.state

    def _probe_source(self, n_probe: int, probe_seed: int) -> Source:
        idx = np.random.default_rng(probe_seed).choice(
            self.n, size=min(n_probe, self.n), replace=False)
        return {k: v[idx] for k, v in self._source.items()}

    def _replay_probe(self, view: View, t_steps: int, n_probe: int,
                      probe_seed: int):
        src = self._probe_source(n_probe, probe_seed)
        state, psis, _ = self._replay(src, probe_seed, t_steps, view)
        return state, psis

    def _probe_psi0(self, view: View, n_probe: int, probe_seed: int):
        src = self._probe_source(n_probe, probe_seed)
        rng = np.random.default_rng(probe_seed)
        state0 = self.kernel.init({k: v.copy() for k, v in src.items()}, rng)
        return np.asarray(view.get(state0), dtype=float)

    def materialize(self) -> tuple[State, Certificate]:
        """Chemin exact : etat micro complet a t, bit-a-bit reproductible.

        Avec keep_checkpoint=True, un cache d'evaluation (hors type) permet
        de reprendre depuis t_snap en O(N*(t-t_snap)).
        """
        t0 = time.perf_counter()
        if self._checkpoint is not None and self._checkpoint["t"] > self.t:
            self._checkpoint = None

        if self._checkpoint is not None and self._checkpoint["t"] == self.t:
            state = {k: v.copy() for k, v in self._checkpoint["state"].items()}
            sec = time.perf_counter() - t0
            cert = Certificate(
                path="materialize", exact=True, eps=0.0, confidence=1.0,
                detector_ratio=None, seconds=sec, usd=self.cost.usd(sec),
                detail=(f"checkpoint hit N={self.n:,} t={self.t} "
                        f"replayed=0"))
            return state, cert

        start_t = 0
        start_state = None
        rng_state = None
        if (self._checkpoint is not None
                and 0 < self._checkpoint["t"] < self.t):
            start_t = self._checkpoint["t"]
            start_state = self._checkpoint["state"]
            rng_state = self._checkpoint["rng_state"]

        state, _, new_rng_state = self._replay(
            self._source, self.seed, self.t,
            start_t=start_t, start_state=start_state, rng_state=rng_state)
        sec = time.perf_counter() - t0
        if self.keep_checkpoint:
            self._checkpoint = {
                "t": self.t,
                "state": {k: v.copy() for k, v in state.items()},
                "rng_state": new_rng_state,
            }
        cert = Certificate(
            path="materialize", exact=True, eps=0.0, confidence=1.0,
            detector_ratio=None, seconds=sec, usd=self.cost.usd(sec),
            detail=(f"replay lignage N={self.n:,} t={self.t} "
                    f"replayed={self.t - start_t}"))
        return state, cert

    # -- vues ---------------------------------------------------------------

    def bind_view(self, view: View, operator: ViewOperator | None = None,
                  learn: bool = False, degree: int = 2,
                  time_features=None) -> None:
        """Attache une vue ; operator analytique, ou appris sur les sondes
        du detecteur (learn=True), ou aucun (la vue passera par materialize)."""
        enriched = False
        if learn:
            op = LearnedOperator(degree=degree, time_features=time_features)
            # les sondes d'apprentissage utilisent des graines DISJOINTES de
            # celles du detecteur (probe_seed0 decale) pour la validation croisee
            train_det = CommutationDetector(
                n_probe=self.detector.n_probe,
                n_seeds=max(3, self.detector.n_seeds - 2),
                probe_seed0=self.detector.probe_seed0 + 1000)
            trajs = train_det.probe_trajectories(self, view, max(self.t, 1))
            psi0s = [self._probe_psi0(view, train_det.n_probe,
                                      train_det.probe_seed0 + s)
                     for s in range(train_det.n_seeds)]
            op.fit([np.vstack([p0[None, :], tr])
                    for p0, tr in zip(psi0s, trajs)])
            operator = op
            enriched = True
        prev = self._bindings.get(view.name)
        self._bindings[view.name] = _ViewBinding(
            view=view, operator=operator, enriched=enriched,
            enrich_attempted=bool(prev.enrich_attempted) if prev else False)

    def _cert_from_report(self, path: str, eps: float, sec: float,
                          report: DetectorReport, detail: str) -> Certificate:
        return Certificate(
            path=path, exact=False, eps=eps,
            confidence=1 - self.delta,
            detector_ratio=report.ratio, seconds=sec,
            usd=self.cost.usd(sec), detail=detail,
            reference="model_micro",
            pathwise_p95=report.pathwise_p95,
            probe_ladder_ok=report.ladder_ok,
            tau_used=self.detector.threshold,
            recert_horizon=0,
            panels_agree=report.panels_agree,
            seed_stable=report.seed_stable,
            no_approx=True,
        )

    def query(self, view_name: str, reduce: Callable[[np.ndarray], object]
              | None = None, tolerance: float | None = None,
              enrich_on_refuse: bool = False,
              enrich_degree: int = 2,
              enrich_time_features=None) -> Answer:
        """Route la requete de vue : chemin 'view' si un operateur est lie ET
        que le jugement de commutation passe ET que la borne tient dans la
        tolerance ; sinon chemin 'materialize' (exact).

        Contrat no-approx : jamais de chiffre soft non certifie. Sur doute
        (panels / seeds / pathwise / seuil) → materialize.

        C17 : seule une vue *bindée* peut etre querystee; reduce s'applique
        au psi de cette vue uniquement (pas une autre fonctionnelle).

        enrich_on_refuse=True : si refuse, tente UNE fois LearnedOperator sur
        la meme vue et re-teste. Sinon materialize.
        """
        if view_name not in self._bindings:
            raise KeyError(
                f"view '{view_name}' not bound — bind_view first "
                f"(C17: no unbound functional; use query_rows for exact micro)"
            )
        b = self._bindings[view_name]
        t0 = time.perf_counter()

        if b.operator is not None:
            if b.checked_t != self.t:  # (re)valider le droit d'usage a cet horizon
                b.report = self.detector.check(self, b.view, b.operator, self.t)
                b.checked_t = self.t
            eps = self.eps_mc + (b.report.ratio * b.report.noise)
            if b.report.ok and (tolerance is None or eps <= tolerance):
                psi0 = np.asarray(
                    b.view.get(self.kernel.init(
                        {k: v.copy() for k, v in self._source.items()},
                        np.random.default_rng(self.seed))), dtype=float)
                traj = b.operator.rollout(psi0, self.t)
                sec = time.perf_counter() - t0
                value = traj[-1] if reduce is None else reduce(traj[-1])
                path = "view_enriched" if b.enriched else "view"
                detail = (
                    f"rollout O(dim*t), detecteur r={b.report.ratio:.2f}"
                    + (f" panels_ok={b.report.panels_agree}"
                       f" seeds_ok={b.report.seed_stable}")
                    + (", fermeture apprise" if b.enriched else ""))
                return Answer(
                    value,
                    self._cert_from_report(path, eps, sec, b.report, detail),
                )

            # commutation refusee : tenter enrichissement automatique une fois
            if (enrich_on_refuse and not b.enrich_attempted
                    and not b.enriched and self.t > 0):
                b.enrich_attempted = True
                refused_r = b.report.ratio if b.report else float("nan")
                self.bind_view(
                    b.view, learn=True, degree=enrich_degree,
                    time_features=enrich_time_features)
                self._bindings[view_name].enrich_attempted = True
                ans = self.query(
                    view_name, reduce=reduce, tolerance=tolerance,
                    enrich_on_refuse=False)
                if ans.certificate.path.startswith("view"):
                    ans.certificate.detail += (
                        f" | auto-enrich after MF refuse (r={refused_r:.1f})")
                return ans

        # chemin exact — never approximate
        state, cert = self.materialize()
        psi = np.asarray(b.view.get(state), dtype=float)
        value = psi if reduce is None else reduce(psi)
        why = ("aucun operateur lie" if b.operator is None else
               (f"commutation refusee (r={b.report.ratio:.1f})"
                if b.report is not None and not b.report.ok else
                f"tolerance {tolerance} < eps garanti"))
        if b.report is not None and not b.report.panels_agree:
            why += " | panels disagree (no-approx refuse)"
        if b.report is not None and not b.report.seed_stable:
            why += " | seed batches disagree (no-approx refuse)"
        if b.enrich_attempted and not b.enriched:
            why += " | enrichissement aussi refuse"
        elif b.enrich_attempted and b.enriched and b.report is not None and not b.report.ok:
            why += " | enrichissement tente puis refuse"
        cert.detail += f" | route: {why}"
        cert.no_approx = True
        if b.report is not None:
            cert.panels_agree = b.report.panels_agree
            cert.seed_stable = b.report.seed_stable
            cert.probe_ladder_ok = b.report.ladder_ok
            cert.detector_ratio = b.report.ratio
            cert.tau_used = self.detector.threshold
        return Answer(value, cert)

    def query_chunked(self, view_name: str, chunk_size: int,
                      reduce: Callable[[np.ndarray], object] | None = None,
                      enrich_on_refuse: bool = False,
                      enrich_degree: int = 2,
                      enrich_time_features=None) -> Answer:
        """C12 lift: re-certify every ``chunk_size`` steps.

        No-approx policy: if *any* chunk fails the gate (after optional one
        enrich attempt on that horizon), the whole answer falls back to
        ``materialize`` (exact). Never stitches a soft hybrid trajectory.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if view_name not in self._bindings:
            raise KeyError(f"view '{view_name}' not bound")
        if self.t <= 0:
            return self.query(view_name, reduce=reduce)

        t0 = time.perf_counter()
        target_t = self.t
        # Probe authorization at each chunk horizon on a fork value
        horizons = list(range(chunk_size, target_t + 1, chunk_size))
        if horizons[-1] != target_t:
            horizons.append(target_t)

        for h in horizons:
            fork = MacroValue(
                {k: v.copy() for k, v in self._source.items()},
                self.kernel, seed=self.seed, delta=self.delta, cost=self.cost,
                detector=self.detector, keep_checkpoint=False,
            )
            # re-bind same view/operator (fresh checked_t)
            src_b = self._bindings[view_name]
            fork.bind_view(src_b.view, operator=src_b.operator)
            fork._bindings[view_name].enriched = src_b.enriched
            fork.evolve(h)
            ans = fork.query(
                view_name, reduce=reduce, enrich_on_refuse=enrich_on_refuse,
                enrich_degree=enrich_degree,
                enrich_time_features=enrich_time_features,
            )
            if not ans.certificate.path.startswith("view"):
                # any failed chunk → full exact materialize (no soft stitch)
                state, cert = self.materialize()
                b = self._bindings[view_name]
                psi = np.asarray(b.view.get(state), dtype=float)
                value = psi if reduce is None else reduce(psi)
                sec = time.perf_counter() - t0
                cert.seconds = sec
                cert.usd = self.cost.usd(sec)
                cert.detail += (
                    f" | chunked recert fail at h={h}/{target_t} "
                    f"→ full materialize (no-approx)"
                )
                cert.recert_horizon = chunk_size
                cert.no_approx = True
                return Answer(value, cert)

        # all chunks authorized → serve normal authorized query at target_t
        ans = self.query(
            view_name, reduce=reduce, enrich_on_refuse=enrich_on_refuse,
            enrich_degree=enrich_degree,
            enrich_time_features=enrich_time_features,
        )
        ans.certificate.recert_horizon = chunk_size
        ans.certificate.detail += (
            f" | chunked recert ok every {chunk_size} "
            f"({len(horizons)} checkpoints)"
        )
        ans.certificate.no_approx = True
        ans.certificate.seconds = time.perf_counter() - t0
        ans.certificate.usd = self.cost.usd(ans.certificate.seconds)
        return ans

    def query_rows(self, fn: Callable[[State], object]) -> Answer:
        """Requete micro arbitraire (lignes, trajectoires) — toujours exacte."""
        state, cert = self.materialize()
        cert.no_approx = True
        return Answer(fn(state), cert)

    @staticmethod
    def duty_cycle(paths: list[str]) -> dict:
        """C16: fraction of materialize vs authorized cheap paths (ops metric)."""
        n = len(paths) or 1
        n_mat = sum(1 for p in paths if p == "materialize")
        n_view = sum(1 for p in paths if p.startswith("view"))
        return {
            "n": len(paths),
            "frac_materialize": n_mat / n,
            "frac_authorized_view": n_view / n,
            "note": "no-approx: high frac_materialize is honesty, not failure",
        }
