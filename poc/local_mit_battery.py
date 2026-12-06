"""Local MIT/Oxbridge battery: live Rel-f1 + CUDA iso-question + expert locks.

Writes RESULTS_LOCAL_MIT.json and refreshes key figures for the paper.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

POC = Path(__file__).resolve().parent
OUT = POC / "RESULTS_LOCAL_MIT.json"


def run_expert() -> dict:
    subprocess.check_call([sys.executable, str(POC / "expert_solidity_suite.py")],
                          cwd=str(POC))
    return json.loads((POC / "RESULTS_EXPERT_SOLIDITY.json").read_text(encoding="utf-8"))


def live_rel_f1() -> dict:
    from case_f1 import load_activity, retention_series
    from pathlib import Path as P
    sys.path.insert(0, str(P(__file__).resolve().parent.parent / "lib"))
    from mtengine import LearnedOperator

    act, years, dids, names, ev = load_activity()
    r = retention_series(act)
    y = years[:-1]
    fit_m = y <= 1989
    val_m = (y > 1989) & (y <= 1999)
    srv_m = (y > 1999) & (y <= 2008)
    op = LearnedOperator(degree=2).fit([r[fit_m].reshape(-1, 1)])
    i0 = int(np.where(y == 1989)[0][0])
    pred = op.rollout(r[i0].reshape(1), int(val_m.sum()))[:, 0]
    resid = float(np.mean(np.abs(pred - r[val_m])))
    persist = float(np.mean(np.abs(r[i0] - r[val_m])))
    i1 = int(np.where(y == 1999)[0][0])
    pred_srv = op.rollout(r[i1].reshape(1), int(srv_m.sum()))[:, 0]
    mae_op = float(np.mean(np.abs(pred_srv - r[srv_m])))
    mae_pers = float(np.mean(np.abs(r[i1] - r[srv_m])))
    refuse = resid >= persist
    justified = mae_op > mae_pers
    return {
        "n_drivers": int(act.shape[0]),
        "n_years": int(len(years)),
        "val_resid": resid,
        "val_persist": persist,
        "gate_refuses": refuse,
        "service_mae_op": mae_op,
        "service_mae_persist": mae_pers,
        "refuse_justified_on_service": justified,
        "pass": bool(refuse and justified),
    }


def cuda_iso() -> dict:
    import torch
    from benchmark_gpu import micro_torch, timed, view_rollout_seconds, T, BETA, COST
    from model_network import network_micro_run

    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0)
    micro_torch(100_000, "cuda")  # warmup
    clean = []
    for n in (1_000_000, 10_000_000):
        t_np, traj = timed(lambda n=n: network_micro_run(n, T, BETA, 0, topology="ring"))
        e_np = float(traj[-1])
        t_cu, e_cu = timed(micro_torch, n, "cuda", sync_cuda=True)
        clean.append({
            "N": n,
            "numpy_s": float(t_np),
            "cuda_s": float(t_cu),
            "e_numpy": e_np,
            "e_cuda": float(e_cu),
            "abs_diff": abs(float(e_cu) - e_np),
            "cuda_usd": COST.usd(t_cu, "gpu"),
        })
    t_view = min(view_rollout_seconds() for _ in range(30))
    # calibration scenario at N=1e7
    t_one = next(r["cuda_s"] for r in clean if r["N"] == 10_000_000)
    s_runs, e_runs = 200, 10
    micro_total = t_one * s_runs * e_runs
    t_probe, _ = timed(lambda: network_micro_run(20_000, T, BETA, 0, topology="ring"))
    probes = t_probe * 8
    view_total = probes + s_runs * t_view
    return {
        "gpu": gpu,
        "rows": clean,
        "view_seconds": float(t_view),
        "view_us": float(t_view * 1e6),
        "calibration": {
            "S": s_runs,
            "E": e_runs,
            "N": 10_000_000,
            "micro_gpu_min": micro_total / 60.0,
            "micro_gpu_usd": COST.usd(micro_total, "gpu"),
            "view_seconds": view_total,
            "view_usd": COST.usd(view_total),
            "cost_ratio": COST.usd(micro_total, "gpu") / max(COST.usd(view_total), 1e-18),
        },
        "pass_coherence": all(r["abs_diff"] < 0.02 for r in clean),
    }


def main() -> None:
    t0 = time.time()
    print("=== expert suite ===")
    expert = run_expert()
    print("=== live Rel-f1 ===")
    rel = live_rel_f1()
    print(rel)
    print("=== CUDA iso ===")
    cuda = cuda_iso()
    print({k: cuda[k] for k in ("gpu", "view_us", "calibration", "pass_coherence")})
    for r in cuda["rows"]:
        print(f"  N={r['N']}: np={r['numpy_s']:.3f}s cuda={r['cuda_s']:.3f}s "
              f"diff={r['abs_diff']:.4f}")

    payload = {
        "expert_summary": {
            "fa_tau3": expert["gate_bootstrap"]["summary_thr3"]["false_accept"],
            "enrich_err": expert["ablation_hard_cell"]["A2_gate_plus_enrich"]["err"],
            "mf_err": expert["ablation_hard_cell"]["A0_mf_always"]["err"],
            "speedup_1e5": expert["iso_question_scale"]["rows"][-1]["speedup"],
        },
        "rel_f1_live": rel,
        "cuda_iso": cuda,
        "all_pass": bool(
            expert["gate_bootstrap"]["summary_thr3"]["false_accept"] == 0
            and expert["ablation_hard_cell"]["enrich_beats_mf"]
            and rel["pass"]
            and cuda["pass_coherence"]
        ),
        "elapsed_seconds": time.time() - t0,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # copy figures for paper
    import shutil
    figdir = POC / "figures"
    paper_fig = POC.parent / "paper" / "figures"
    paper_fig.mkdir(exist_ok=True)
    for p in figdir.glob("*.png"):
        shutil.copy2(p, paper_fig / p.name)
    print(f"Wrote {OUT} all_pass={payload['all_pass']} in {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
