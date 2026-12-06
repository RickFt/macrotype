"""Tests useful for Leo / Critical Data — DOJO probes + BODHI doubt only.

Not a Chronos vanity suite. Each test answers a question Leo's work cares about:

  L1  DOJO  — Can a *local* small probe catch a lying aggregate without shipping
              the full cohort?
  L2  BODHI — When an adoption-style dashboard wants a green mean-field number,
              does the system *admit doubt* (refuse) instead of soft-scoring?
  L3  BODHI — After a surge, does a pre-shock authorized forecast raise a
              rupture alert instead of pretending coverage?
  L4  DOJO  — Under adversarial pressure for a flattering protocol ranking,
              are uncertified shortcuts blocked so only certified paths rank?
  L5  BODHI — Does a constant “everything fine” operator get refused by a
              persistence baseline (empty confidence forbidden)?

Usage:
    python leo_dojo_bodhi_tests.py
    python leo_dojo_bodhi_tests.py --fast

Writes RESULTS_LEO_DOJO_BODHI.json + .txt and docs-facing numbers for a brief.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from model_icu import (
    ClosureAliveOperator,
    commutation_residual,
    icu_micro_run,
    meanfield_alive,
    meanfield_ok,
)
from paper_icu_suite import e3_hindcast, e5_persistence_trap, _cfg

OUT_JSON = Path(__file__).with_name("RESULTS_LEO_DOJO_BODHI.json")
OUT_TXT = Path(__file__).with_name("RESULTS_LEO_DOJO_BODHI.txt")


def _leo_cfg(fast: bool) -> dict:
    c = _cfg(fast)
    # Leo tests: fixed hard cell + easy cell
    c["hard"] = dict(topology="ring", beta=1.0, policy="P0")
    c["easy"] = dict(topology="random", beta=0.0, policy="P_early")
    return c


# ---------------------------------------------------------------------------
# L1 — DOJO: local probe vs full-cohort truth
# ---------------------------------------------------------------------------

def l1_local_probe_catches_lie(cfg: dict) -> dict:
    """Question: must the hospital ship N=1e5 to know the dashboard is wrong?

    Answer we want: NO — N_probe local detector agrees with grand-N MF error.
    """
    print("\n=== L1 DOJO — local probe vs full cohort ===")
    t = cfg["t_steps"]
    results = []
    for label, cell in (("hard", cfg["hard"]), ("easy", cfg["easy"])):
        # local probe only (what leaves the ward: ratio + ok bit)
        det = commutation_residual(
            cell["beta"], t, topology=cell["topology"], policy=cell["policy"],
            on="ok", n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
        )
        # grand-N truth (auditor with full data — not shipped in DOJO mode)
        runs = np.array([
            icu_micro_run(cfg["n_truth"], t, cell["beta"], s,
                          topology=cell["topology"], policy=cell["policy"],
                          series="ok")
            for s in cfg["truth_seeds"]
        ])
        truth = runs.mean(axis=0)
        noise = float(runs.std(axis=0, ddof=1).max()) + 1e-12
        mf = np.array(meanfield_ok(t, cell["beta"], policy=cell["policy"]))
        err = float(np.max(np.abs(mf - truth)))
        mf_broken = err > 5.0 * noise
        # DOJO success: local FORBIDDEN iff full-data MF is actually broken
        agree = (not det["commutation_ok"]) == mf_broken
        row = {
            "cell": label,
            **cell,
            "local_detector_ok": bool(det["commutation_ok"]),
            "local_ratio": float(det["ratio"]),
            "full_mf_err": err,
            "full_noise": noise,
            "full_mf_broken": bool(mf_broken),
            "probe_agrees_with_full_truth": bool(agree),
            "n_probe": cfg["n_probe"],
            "n_truth": cfg["n_truth"],
            "data_shipped_for_gate": cfg["n_probe"] * cfg["n_probe_seeds"],
        }
        results.append(row)
        print(f"  {label}: local={'OK' if det['commutation_ok'] else 'FORBIDDEN'} "
              f"r={det['ratio']:.1f} | full broken={mf_broken} "
              f"err/noise={err/noise:.1f} | agree={agree}")

    hard = next(r for r in results if r["cell"] == "hard")
    easy = next(r for r in results if r["cell"] == "easy")
    passed = (
        hard["probe_agrees_with_full_truth"]
        and easy["probe_agrees_with_full_truth"]
        and (not hard["local_detector_ok"])
        and easy["local_detector_ok"]
    )
    print(f"  L1 PASS={passed}  (gate uses n_probe={cfg['n_probe']}, "
          f"not n_truth={cfg['n_truth']})")
    return {"rows": results, "pass": passed, "leo_point": (
        "Local probe catches the lying aggregate without shipping the full cohort."
    )}


# ---------------------------------------------------------------------------
# L2 — BODHI: adoption dashboard wants green MF — admit doubt
# ---------------------------------------------------------------------------

def l2_admit_doubt_vs_soft_dashboard(cfg: dict) -> dict:
    """Question: if a committee wants a single green MF survival/ok number,
    does Chronos refuse instead of handing a soft optimistic figure?
    """
    print("\n=== L2 BODHI — admit doubt vs soft dashboard ===")
    cell = cfg["hard"]
    t = cfg["t_steps"]
    runs = np.array([
        icu_micro_run(cfg["n_truth"], t, cell["beta"], s,
                      topology=cell["topology"], policy=cell["policy"],
                      series="ok")
        for s in cfg["truth_seeds"]
    ])
    truth_final = float(runs.mean(axis=0)[-1])
    soft_mf_final = float(meanfield_ok(t, cell["beta"], policy=cell["policy"])[-1])
    soft_optimism = soft_mf_final - truth_final  # >0 => dashboard too rosy

    det = commutation_residual(
        cell["beta"], t, topology=cell["topology"], policy=cell["policy"],
        on="ok", n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
    )
    # BODHI path after refuse
    if det["commutation_ok"]:
        path, served = "view", soft_mf_final
    else:
        enr = ClosureAliveOperator(cell["beta"]).fit(
            cfg["n_train"], t, cfg["train_seeds"],
            topology=cell["topology"], policy=cell["policy"],
        ).run(t, series="ok")
        probes = np.array([
            icu_micro_run(cfg["n_train"], t, cell["beta"], 500 + s,
                          topology=cell["topology"], policy=cell["policy"],
                          series="ok")
            for s in range(cfg["n_probe_seeds"])
        ])
        noise = float(probes.std(axis=0, ddof=1).mean()) + 1e-12
        r_enr = float(np.max(np.abs(np.array(enr) - probes.mean(axis=0)))) / noise
        if r_enr <= 5.0:
            path, served = "view_enriched", float(enr[-1])
        else:
            path, served = "materialize", truth_final

    refused_soft = not det["commutation_ok"]
    served_err = abs(served - truth_final)
    soft_err = abs(soft_mf_final - truth_final)
    passed = refused_soft and (soft_optimism > 0.02) and (served_err < soft_err)
    print(f"  soft MF final={soft_mf_final:.4f}  truth={truth_final:.4f}  "
          f"optimism=+{soft_optimism:.4f}")
    print(f"  detector FORBIDDEN={refused_soft} r={det['ratio']:.1f}")
    print(f"  served path={path} value={served:.4f} |err|={served_err:.4f} "
          f"(soft |err|={soft_err:.4f})")
    print(f"  L2 PASS={passed}")
    return {
        "pass": passed,
        "soft_mf_final": soft_mf_final,
        "truth_final": truth_final,
        "soft_optimism": soft_optimism,
        "detector_ok": bool(det["commutation_ok"]),
        "detector_ratio": float(det["ratio"]),
        "served_path": path,
        "served_value": served,
        "served_abs_err": served_err,
        "soft_abs_err": soft_err,
        "leo_point": (
            "Committee-style soft MF is optimistically wrong; system refuses it "
            "and serves enrich/materialize instead of a confidence gloss."
        ),
    }


# ---------------------------------------------------------------------------
# L3 — BODHI: rupture after surge (doubt after the fact)
# ---------------------------------------------------------------------------

def l3_surge_rupture(cfg: dict) -> dict:
    print("\n=== L3 BODHI — surge rupture alert ===")
    # reuse paper E3 on hard cell
    out = e3_hindcast(
        cfg, topology=cfg["hard"]["topology"], beta=cfg["hard"]["beta"],
        policy=cfg["hard"]["policy"],
    )
    passed = bool(out.get("rupture_alert")) and out["certificate"]["path"] == (
        "view_with_rupture_alert"
    )
    print(f"  L3 PASS={passed}")
    return {
        "pass": passed,
        "coverage_p10_p90": out["coverage_p10_p90"],
        "crps": out["crps"],
        "crps_persistence": out["crps_persistence"],
        "path": out["certificate"]["path"],
        "leo_point": (
            "Pre-surge forecast may look certifiable in validation; post-surge "
            "the system raises a rupture alert instead of fake coverage."
        ),
    }


# ---------------------------------------------------------------------------
# L4 — DOJO: adversarial pressure for flattering protocol ranking
# ---------------------------------------------------------------------------

def l4_adversarial_protocol_ranking(cfg: dict) -> dict:
    """Insistent stakeholder wants MF ranking even when MF is forbidden.

    Soft MF ranking on broken policies vs certified ranking (enrich/materialize).
    Pass if: at least one policy MF-forbidden AND certified rank matches micro
    AND soft MF final numbers are systematically optimistic on forbidden policies.
    """
    print("\n=== L4 DOJO — adversarial protocol ranking ===")
    t = cfg["t_steps"]
    topology, beta = "ring", 1.0
    policies = ["P0", "P_late", "P_early", "P_staff"]
    micro, soft, certified, paths = {}, {}, {}, {}

    for i, p in enumerate(policies):
        runs = np.array([
            icu_micro_run(cfg["n_truth"], t, beta, 2000 + i * 20 + k,
                          topology=topology, policy=p, series="alive")
            for k in range(len(cfg["truth_seeds"]))
        ])
        micro[p] = float(runs.mean(axis=0)[-1])
        soft[p] = float(meanfield_alive(t, beta, policy=p)[-1])
        det = commutation_residual(
            beta, t, topology=topology, policy=p, on="ok",
            n_probe=cfg["n_probe"], n_seeds=cfg["n_probe_seeds"],
        )
        if det["commutation_ok"]:
            certified[p] = soft[p]
            paths[p] = "view"
        else:
            enr = ClosureAliveOperator(beta).fit(
                cfg["n_train"], t, cfg["train_seeds"],
                topology=topology, policy=p,
            ).run(t, series="alive")
            certified[p] = float(enr[-1])
            paths[p] = "view_enriched"

    micro_rank = sorted(policies, key=lambda p: micro[p], reverse=True)
    soft_rank = sorted(policies, key=lambda p: soft[p], reverse=True)
    cert_rank = sorted(policies, key=lambda p: certified[p], reverse=True)
    n_forbidden = sum(1 for p in policies if paths[p] != "view")
    soft_optimism = {p: soft[p] - micro[p] for p in policies}
    # On P0 (untreated), soft MF typically overstates alive fraction
    p0_soft_lie = soft_optimism["P0"] > 0.01
    passed = (
        n_forbidden >= 1
        and cert_rank == micro_rank
        and p0_soft_lie
    )
    print(f"  micro rank: {micro_rank}")
    print(f"  soft  rank: {soft_rank}  (uncertified MF)")
    print(f"  cert  rank: {cert_rank}  paths={paths}")
    print(f"  P0 soft optimism=+{soft_optimism['P0']:.4f}  L4 PASS={passed}")
    return {
        "pass": passed,
        "micro_rank": micro_rank,
        "soft_rank": soft_rank,
        "certified_rank": cert_rank,
        "paths": paths,
        "soft_optimism": soft_optimism,
        "micro": micro,
        "soft": soft,
        "certified": certified,
        "leo_point": (
            "Under pressure for a fast MF protocol ranking, uncertified shortcuts "
            "are blocked; certified paths recover the micro ranking while soft MF "
            "paints untreated care too rosy."
        ),
    }


# ---------------------------------------------------------------------------
# L5 — BODHI: refuse empty confidence
# ---------------------------------------------------------------------------

def l5_refuse_empty_confidence(cfg: dict) -> dict:
    print("\n=== L5 BODHI — refuse empty confidence ===")
    out = e5_persistence_trap(cfg)
    passed = bool(out["H6"]) and out["path"] == "refused_baseline"
    print(f"  L5 PASS={passed}")
    return {
        "pass": passed,
        "path": out["path"],
        "leo_point": (
            "A constant ‘everything fine’ operator loses to persistence and is "
            "refused — no empty certificate."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    cfg = _leo_cfg(args.fast)
    t0 = time.time()
    print("=" * 72)
    print("LEO-FACING TESTS — DOJO probes + BODHI doubt")
    print("=" * 72)

    payload = {
        "audience": "Leo Anthony Celi / MIT Critical Data (DOJO + BODHI only)",
        "data_now": "synthetic ICU ward stress cohort (not care-generated; gate grammar transferable)",
        "config": {k: v for k, v in cfg.items() if k not in ("hard", "easy")},
        "L1_dojo_local_probe": l1_local_probe_catches_lie(cfg),
        "L2_bodhi_admit_doubt": l2_admit_doubt_vs_soft_dashboard(cfg),
        "L3_bodhi_surge_rupture": l3_surge_rupture(cfg),
        "L4_dojo_adversarial_ranking": l4_adversarial_protocol_ranking(cfg),
        "L5_bodhi_refuse_empty": l5_refuse_empty_confidence(cfg),
    }
    board = {k: payload[k]["pass"] for k in payload if k.startswith("L")}
    payload["board"] = board
    payload["all_pass"] = all(board.values())
    payload["elapsed_seconds"] = time.time() - t0

    def _default(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    OUT_JSON.write_text(json.dumps(payload, indent=2, default=_default),
                        encoding="utf-8")
    lines = [
        "RESULTS — Leo-facing DOJO + BODHI tests",
        f"all_pass={payload['all_pass']}  elapsed={payload['elapsed_seconds']:.1f}s",
        "",
    ]
    for k, v in board.items():
        point = payload[k]["leo_point"]
        lines.append(f"{k}: {'PASS' if v else 'FAIL'}")
        lines.append(f"  → {point}")
        lines.append("")
    lines.append(f"JSON: {OUT_JSON}")
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")

    print("\n=== BOARD ===")
    for k, v in board.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nWrote {OUT_JSON}")
    print(f"Wrote {OUT_TXT}")


if __name__ == "__main__":
    main()
