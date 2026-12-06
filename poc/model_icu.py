"""Synthetic ICU ward — health stress-test for Macro-Type commutation.

Dynamics are intentionally isomorphic to Phase B employment-on-a-network
(docs/08_HEALTH_EXPERIMENTS.md), with clinical labels:

  ok[i]     ~ "stable alive"          (was: employed)
  critical  ~ alive and not ok        (was: unemployed)
  dead      ~ absorbing exit

Recovery of a critical patient depends on local care pressure:

    rec_i = R0 * (c0 + beta * stab_i)
    stab_i = fraction of k neighbors that are ok

Mean-field replaces stab_i by the global ok-rate e among the living-or-all
population (same closure as Phase B). At beta=0 the MF recursion is the
exact expectation (commutation holds). At beta=1 on a ring, clusters of
critical patients heal only at interfaces -> MF overestimates recovery
and the detector must FORBID the cheap view.

Policies (vasopressors / staffing) change recovery and death hazards.
NOT a physiological model — a commutation stress test with health use-cases.
"""

from __future__ import annotations

import numpy as np

K_CONTACTS = 4
R0 = 0.50                 # max recovery prob per step (critical -> ok)
DELTA = 0.05              # base ok -> critical
SHOCK_AMPL = 0.30         # surge acuity
SHOCK_T = 8.0
SHOCK_W = 4.0
INIT_CRITICAL = 0.07
DEATH = 0.03              # per-step death hazard while critical (base)
RING_OFFSETS = (-2, -1, 1, 2)

POLICIES = {
    # vaso_boost: added to recovery; death_mult: multiplies DEATH while "treated"
    # staff_boost: reduces effective beta during surge window
    "P0": {"vaso_thr_on": False, "vaso_boost": 0.0, "death_mult": 1.0, "staff_boost": 0.0},
    "P_late": {"vaso_thr_on": True, "thr": 0.0, "only_if_frac": 0.15,
               "vaso_boost": 0.08, "death_mult": 0.70, "staff_boost": 0.0},
    "P_early": {"vaso_thr_on": True, "thr": 0.0, "only_if_frac": 0.0,
                "vaso_boost": 0.12, "death_mult": 0.55, "staff_boost": 0.0},
    "P_staff": {"vaso_thr_on": True, "thr": 0.0, "only_if_frac": 0.0,
                "vaso_boost": 0.12, "death_mult": 0.55, "staff_boost": 0.40},
}


def delta_t(t: float) -> float:
    return DELTA + SHOCK_AMPL * float(np.exp(-((t - SHOCK_T) / SHOCK_W) ** 2))


def _contacts(n: int, topology: str, rng: np.random.Generator) -> np.ndarray:
    if topology == "random":
        return rng.integers(0, n, size=(n, K_CONTACTS))
    if topology == "ring":
        idx = np.arange(n)
        return np.stack([(idx + o) % n for o in RING_OFFSETS], axis=1)
    raise ValueError(f"unknown topology: {topology}")


def _policy_active(cfg: dict, critical_frac: float) -> bool:
    if not cfg.get("vaso_thr_on", False):
        return False
    # P_late waits until critical burden exceeds only_if_frac
    return critical_frac >= cfg.get("only_if_frac", 0.0)


def icu_micro_run(
    n: int,
    t_steps: int,
    beta: float,
    seed: int,
    topology: str = "ring",
    policy: str = "P_early",
    return_coupling: bool = False,
    return_views: bool = False,
    series: str = "alive",
):
    """Returns trajectory. series='alive' | 'ok' (default alive).

    'ok' is the Phase-B analogue (stable fraction) and is the primary
    commutation observable for E1; 'alive' is the clinical endpoint for E2.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    cfg = POLICIES[policy]
    rng = np.random.default_rng(seed)

    dead = np.zeros(n, dtype=bool)
    ok = rng.random(n) > INIT_CRITICAL   # among all; dead start False
    contacts = _contacts(n, topology, rng)

    traj_a, traj_e, traj_h = [], [], []
    for t in range(t_steps):
        alive = ~dead
        critical = alive & ~ok
        n_alive = int(alive.sum())
        crit_frac = float(critical.sum() / n_alive) if n_alive else 0.0
        treated = _policy_active(cfg, crit_frac)

        beta_t = beta
        if cfg["staff_boost"] > 0 and delta_t(float(t)) > DELTA + 0.05:
            beta_t = max(0.0, beta * (1.0 - cfg["staff_boost"]))
        c0 = 1.0 - beta_t

        stab = ok[contacts].mean(axis=1)  # includes dead neighbors as not-ok
        n_crit = int(critical.sum())
        h = float(stab[critical].mean()) if n_crit else float(ok.mean())

        boost = cfg["vaso_boost"] if treated else 0.0
        rec = np.clip(R0 * (c0 + beta_t * stab) + boost, 0.0, 1.0)
        dlt = delta_t(float(t))
        death_p = DEATH * (cfg["death_mult"] if treated else 1.0)

        r = rng.random(n)
        # critical -> dead
        die = critical & (r < death_p)
        dead = dead | die
        # critical -> ok (recovery)
        r2 = rng.random(n)
        recovered = critical & ~die & (r2 < rec)
        # ok -> critical (acuity / deterioration)
        r3 = rng.random(n)
        worsened = ok & ~dead & (r3 < dlt)

        ok = (ok & ~worsened & ~dead) | recovered
        ok = ok & ~dead

        alive_frac = float((~dead).mean())
        e = float(ok.mean())  # ok rate over full cohort (dead count as not-ok)
        traj_a.append(alive_frac)
        traj_e.append(e)
        traj_h.append(h)

    if return_views:
        return {"alive": traj_a, "ok": traj_e, "coupling": traj_h}
    if return_coupling:
        return traj_a, traj_h
    if series == "ok":
        return traj_e
    if series == "alive":
        return traj_a
    raise ValueError(f"unknown series: {series}")


def meanfield_alive(t_steps: int, beta: float, policy: str = "P_early") -> list[float]:
    """MF closure on (alive a, ok e): stab_i <- e / max(a, eps) proxy -> use e.

    Exact expectation when beta=0 (rec constant). Same structural role as
    meanfield_run in model_network.py.
    """
    cfg = POLICIES[policy]
    a = 1.0
    e = 1.0 - INIT_CRITICAL   # ok fraction
    out = []
    for t in range(t_steps):
        crit = max(0.0, a - e)
        crit_frac = crit / a if a > 1e-12 else 0.0
        treated = _policy_active(cfg, crit_frac)
        beta_t = beta
        if cfg["staff_boost"] > 0 and delta_t(float(t)) > DELTA + 0.05:
            beta_t = max(0.0, beta * (1.0 - cfg["staff_boost"]))
        c0 = 1.0 - beta_t
        boost = cfg["vaso_boost"] if treated else 0.0
        # MF: stab <- e (global ok rate); recovery applied to critical mass
        rec = min(1.0, R0 * (c0 + beta_t * e) + boost)
        death_p = DEATH * (cfg["death_mult"] if treated else 1.0)
        dlt = delta_t(float(t))

        die = crit * death_p
        recovered = crit * (1.0 - death_p) * rec
        worsened = e * dlt

        a = max(0.0, a - die)
        e = max(0.0, e - worsened + recovered)
        e = min(e, a)
        out.append(a)
    return out


def meanfield_ok(t_steps: int, beta: float, policy: str = "P_early") -> list[float]:
    """Same MF, return ok-fraction trajectory (closer to Phase B e_t)."""
    cfg = POLICIES[policy]
    a = 1.0
    e = 1.0 - INIT_CRITICAL
    out = []
    for t in range(t_steps):
        crit = max(0.0, a - e)
        crit_frac = crit / a if a > 1e-12 else 0.0
        treated = _policy_active(cfg, crit_frac)
        beta_t = beta
        if cfg["staff_boost"] > 0 and delta_t(float(t)) > DELTA + 0.05:
            beta_t = max(0.0, beta * (1.0 - cfg["staff_boost"]))
        c0 = 1.0 - beta_t
        boost = cfg["vaso_boost"] if treated else 0.0
        rec = min(1.0, R0 * (c0 + beta_t * e) + boost)
        death_p = DEATH * (cfg["death_mult"] if treated else 1.0)
        dlt = delta_t(float(t))
        die = crit * death_p
        recovered = crit * (1.0 - death_p) * rec
        worsened = e * dlt
        a = max(0.0, a - die)
        e = min(max(0.0, e - worsened + recovered), a)
        out.append(e)
    return out


def commutation_residual(
    beta: float,
    t_steps: int,
    topology: str = "ring",
    policy: str = "P_early",
    n_probe: int = 20_000,
    n_seeds: int = 5,
    threshold: float = 3.0,
    seed0: int = 500,
    on: str = "ok",
) -> dict:
    """Empirical commutation judgment (no grand-N truth).

    Default observable = ok-fraction (stable), where local coupling bites.
    """
    runs = np.array([
        icu_micro_run(n_probe, t_steps, beta, seed0 + s,
                      topology=topology, policy=policy, series=on)
        for s in range(n_seeds)
    ])
    mean = runs.mean(axis=0)
    noise = float(runs.std(axis=0, ddof=1).mean()) + 1e-12
    if on == "ok":
        mf = np.array(meanfield_ok(t_steps, beta, policy=policy))
    else:
        mf = np.array(meanfield_alive(t_steps, beta, policy=policy))
    residual = float(np.max(np.abs(mf - mean)))
    ratio = residual / noise
    return {
        "ratio": ratio,
        "noise": noise,
        "residual": residual,
        "commutation_ok": ratio <= threshold,
        "n_probe": n_probe,
        "n_seeds": n_seeds,
        "on": on,
    }


class ClosureAliveOperator:
    """Enriched view: exact-in-expectation alive/ok update using h; learn h's map.

    a_{t+1}, e_{t+1} use h like Phase B ClosureOperator; h_{t+1} = W·φ(...).
    """

    def __init__(self, beta: float, degree: int = 2):
        self.beta = beta
        self.degree = degree
        self.w: np.ndarray | None = None
        self._policy = "P_early"
        self._cfg = POLICIES["P_early"]

    def _features(self, e, h, h_prev, t):
        dlt = np.array([delta_t(float(x)) for x in np.atleast_1d(t)])
        e, h, h_prev = (np.atleast_1d(x) for x in (e, h, h_prev))
        cols = [np.ones_like(e), e, h, h_prev, e * h, h - h_prev, dlt, dlt * h]
        if self.degree >= 2:
            cols += [e ** 2, h ** 2, (h - h_prev) * h]
        return np.stack(cols, axis=1)

    def fit(self, n_train, t_steps, seeds, topology="ring", policy="P_early"):
        self._policy = policy
        self._cfg = POLICIES[policy]
        xs, hs, hps, ys, ts = [], [], [], [], []
        for s in seeds:
            views = icu_micro_run(
                n_train, t_steps, self.beta, s,
                topology=topology, policy=policy, return_views=True,
            )
            e = np.array(views["ok"])
            h = np.array(views["coupling"])
            # h_{t+1} targets
            for t in range(t_steps - 1):
                xs.append(e[t])
                hs.append(h[t])
                hps.append(h[t - 1] if t > 0 else h[0])
                ys.append(h[t + 1])
                ts.append(float(t))
        phi = self._features(np.array(xs), np.array(hs), np.array(hps), np.array(ts))
        self.w, *_ = np.linalg.lstsq(phi, np.array(ys), rcond=None)
        self._e0 = float(np.mean([
            icu_micro_run(n_train, 1, self.beta, s, topology=topology,
                          policy=policy, return_views=True)["ok"][0]
            for s in seeds
        ]))
        self._h0 = self._e0
        return self

    def run(self, t_steps: int, series: str = "alive") -> list[float]:
        assert self.w is not None
        cfg = self._cfg
        a, e, h = 1.0, self._e0, self._h0
        h_prev = h
        out = []
        for t in range(t_steps):
            crit = max(0.0, a - e)
            crit_frac = crit / a if a > 1e-12 else 0.0
            treated = _policy_active(cfg, crit_frac)
            beta_t = self.beta
            if cfg["staff_boost"] > 0 and delta_t(float(t)) > DELTA + 0.05:
                beta_t = max(0.0, self.beta * (1.0 - cfg["staff_boost"]))
            c0 = 1.0 - beta_t
            boost = cfg["vaso_boost"] if treated else 0.0
            rec = min(1.0, R0 * (c0 + beta_t * h) + boost)
            death_p = DEATH * (cfg["death_mult"] if treated else 1.0)
            dlt = delta_t(float(t))
            die = crit * death_p
            recovered = crit * (1.0 - death_p) * rec
            worsened = e * dlt
            a = max(0.0, a - die)
            e = min(max(0.0, e - worsened + recovered), a)
            h_next = float(np.asarray(
                self._features(
                    np.array([e]), np.array([h]), np.array([h_prev]),
                    np.array([float(t)]),
                ) @ self.w
            ).reshape(-1)[0])
            h_next = float(np.clip(h_next, 0.0, 1.0))
            h_prev, h = h, h_next
            out.append(e if series == "ok" else a)
        return out


# Back-compat alias used by first benchmark draft
EnrichedAliveOperator = ClosureAliveOperator
