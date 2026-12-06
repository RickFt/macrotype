"""Apply no-approximation challenge lifts end-to-end (keep Macro-Type router).

Policy: on doubt → enrich once → else materialize. Never serve soft numbers.

Demonstrates:
  C11/C18 multi-panel + seed batches (engine defaults)
  C12 query_chunked full-materialize fallback
  C16 duty_cycle reporting
  C17 unbound view KeyError / query_rows exact
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from mtengine import AnalyticOperator, CommutationDetector, MacroValue, View

from model_network import F0, INIT_UNEMP, RING_OFFSETS, delta_t

OUT = Path(__file__).with_name("RESULTS_LIFT_NO_APPROX.json")
OUT_TXT = Path(__file__).with_name("RESULTS_LIFT_NO_APPROX.txt")
T = 40


class RingKernel:
    def __init__(self, beta: float):
        self.beta = beta

    def init(self, source, rng):
        return {"employed": source["employed"].astype(bool)}

    def step(self, state, t, rng):
        emp = state["employed"]
        n = emp.size
        m = np.zeros(n)
        for o in RING_OFFSETS:
            m += np.roll(emp, o)
        m /= len(RING_OFFSETS)
        f = F0 * ((1.0 - self.beta) + self.beta * m)
        r = rng.random(n)
        sep = emp & (r < delta_t(float(t)))
        hired = ~emp & (r < f)
        return {"employed": (emp & ~sep) | hired}


def employment_view() -> View:
    def get(state):
        emp = state["employed"]
        m = np.zeros(emp.size)
        for o in RING_OFFSETS:
            m += np.roll(emp, o)
        m /= len(RING_OFFSETS)
        h = float(m[~emp].mean()) if (~emp).any() else 1.0
        return np.array([float(emp.mean()), h])
    return View("employment", get)


def mf_operator(beta: float) -> AnalyticOperator:
    def step(psi, t):
        e = psi[0]
        e2 = e * (1 - delta_t(float(t))) + (1 - e) * F0 * ((1 - beta) + beta * e)
        return np.array([e2, e2])
    return AnalyticOperator(step)


def make_mv(beta: float, n: int = 40_000, strict: bool = True) -> MacroValue:
    rng = np.random.default_rng(7)
    src = {"employed": rng.random(n) > INIT_UNEMP}
    det = CommutationDetector(
        n_probe=12_000, n_seeds=4, threshold=3.0,
        multi_panel=2 if strict else 1,
        seed_batches=2 if strict else 1,
        min_n_probe=1_000,
    )
    return MacroValue(src, RingKernel(beta), seed=7, detector=det)


def run() -> dict:
    paths = []
    cases = {}

    # Easy: must stay authorized (exact-under-commutation, not soft)
    mv0 = make_mv(0.0).evolve(T)
    mv0.bind_view(employment_view(), operator=mf_operator(0.0))
    a0 = mv0.query("employment", reduce=lambda p: float(p[0]))
    paths.append(a0.certificate.path)
    cases["easy_beta0"] = {
        "path": a0.certificate.path,
        "panels_agree": a0.certificate.panels_agree,
        "seed_stable": a0.certificate.seed_stable,
        "no_approx": a0.certificate.no_approx,
        "ratio": a0.certificate.detector_ratio,
    }

    # Hard: must materialize or enrich — never soft MF
    mv1 = make_mv(1.0).evolve(T)
    mv1.bind_view(employment_view(), operator=mf_operator(1.0))
    a1 = mv1.query("employment", reduce=lambda p: float(p[0]),
                   enrich_on_refuse=True)
    paths.append(a1.certificate.path)
    cases["hard_beta1_enrich"] = {
        "path": a1.certificate.path,
        "exact": a1.certificate.exact,
        "detail": a1.certificate.detail,
        "no_approx": a1.certificate.no_approx,
    }

    # C12 chunked: hard MF without enrich → any chunk fail → full materialize
    mv2 = make_mv(1.0).evolve(T)
    mv2.bind_view(employment_view(), operator=mf_operator(1.0))
    a2 = mv2.query_chunked("employment", chunk_size=10,
                           reduce=lambda p: float(p[0]))
    paths.append(a2.certificate.path)
    cases["chunked_hard"] = {
        "path": a2.certificate.path,
        "exact": a2.certificate.exact,
        "recert_horizon": a2.certificate.recert_horizon,
        "detail": a2.certificate.detail,
    }

    # C12 chunked easy: all chunks ok → view
    mv3 = make_mv(0.0).evolve(T)
    mv3.bind_view(employment_view(), operator=mf_operator(0.0))
    a3 = mv3.query_chunked("employment", chunk_size=10,
                           reduce=lambda p: float(p[0]))
    paths.append(a3.certificate.path)
    cases["chunked_easy"] = {
        "path": a3.certificate.path,
        "recert_horizon": a3.certificate.recert_horizon,
    }

    # C17 unbound
    unbound_ok = False
    try:
        mv0.query("not_bound")
    except KeyError:
        unbound_ok = True
    cases["c17_unbound_raises"] = unbound_ok

    # C11 undersized probe → refuse
    tiny = CommutationDetector(n_probe=100, min_n_probe=1000, multi_panel=1,
                               seed_batches=1)
    mv_t = MacroValue(
        {"employed": np.random.default_rng(0).random(5_000) > INIT_UNEMP},
        RingKernel(0.0), seed=0, detector=tiny,
    ).evolve(T)
    mv_t.bind_view(employment_view(), operator=mf_operator(0.0))
    at = mv_t.query("employment", reduce=lambda p: float(p[0]))
    cases["c11_tiny_probe_refuses"] = {
        "path": at.certificate.path,
        "exact": at.certificate.exact,
    }

    duty = MacroValue.duty_cycle(paths)
    out = {
        "contract": "no soft approximation — authorize / enrich / materialize only",
        "cases": cases,
        "duty_cycle": duty,
        "lifts_applied": [
            "multi_panel + seed_batches → refuse on disagreement",
            "min_n_probe → refuse undersized panels",
            "query_chunked → full materialize if any chunk fails",
            "unbound view → KeyError (use query_rows for exact micro)",
            "Certificate.no_approx=True",
        ],
    }
    return out


def main() -> None:
    result = run()
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "RESULTS_LIFT_NO_APPROX",
        "",
        result["contract"],
        "",
        f"easy path: {result['cases']['easy_beta0']['path']}",
        f"hard+enrich path: {result['cases']['hard_beta1_enrich']['path']}",
        f"chunked hard: {result['cases']['chunked_hard']['path']}",
        f"chunked easy: {result['cases']['chunked_easy']['path']}",
        f"C17 unbound raises: {result['cases']['c17_unbound_raises']}",
        f"C11 tiny probe: {result['cases']['c11_tiny_probe_refuses']['path']}",
        f"duty_cycle: {result['duty_cycle']}",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
