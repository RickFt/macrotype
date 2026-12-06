"""Paper figures from RESULTS_* JSON (no recompute).

Produces PNG under poc/figures/:
  fig_gate_risk_coverage.png
  fig_phase_b_baselines.png
  fig_futures_kendall.png
  fig_hindcast_crps.png

Usage:
    python make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

POC = Path(__file__).resolve().parent
FIG = POC / "figures"
FIG.mkdir(exist_ok=True)


def _load(name: str) -> dict | None:
    p = POC / name
    if not p.exists():
        print(f"  skip missing {name}")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fig_gate_risk_coverage(data: dict) -> Path:
    curve = data["curve"]
    thr = [c["threshold"] for c in curve]
    cov = [c["coverage_accept"] for c in curve]
    risk = [c["risk_among_accepts"] for c in curve]
    far = [c["false_accept_rate"] for c in curve]

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(cov, risk, "o-", color="#1f4e79", lw=2, ms=6, label="risk | accept")
    for c, r, t in zip(cov, risk, thr):
        ax.annotate(f"τ={t:g}", (c, r), textcoords="offset points",
                    xytext=(4, 4), fontsize=8, color="#444")
    ax.plot(cov, far, "s--", color="#b85c38", lw=1.5, ms=5, label="false-accept rate")
    ax.set_xlabel("Coverage (fraction of cells taking cheap view)")
    ax.set_ylabel("Risk")
    ax.set_title("Commutation gate — risk–coverage")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, max(0.55, max(risk + far) + 0.05))
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    out = FIG / "fig_gate_risk_coverage.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_phase_b_baselines(data: dict) -> Path:
    b = data["phase_b_baselines"]
    labels = ["MF-always", "Gated\n(Chronos)", "Reduced-N\naggregation"]
    errs = [b["err_mf_always"], b["err_gated"], b["err_reduced_N"]]
    colors = ["#b85c38", "#1f4e79", "#6b7280"]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    bars = ax.bar(labels, errs, color=colors, width=0.62)
    from matplotlib.patches import Patch
    noise_line = ax.axhline(b["noise_max"], color="#888", ls=":", lw=1.5)
    ax.set_ylabel("Max absolute error vs micro truth")
    ax.set_title(f"Phase B hard cell (ring, β={b['beta']})")
    ax.legend(
        handles=[
            Patch(facecolor="#b85c38", edgecolor="black", label="MF-always"),
            Patch(facecolor="#1f4e79", edgecolor="black", label="Gated (Chronos)"),
            Patch(facecolor="#6b7280", edgecolor="black", label="Reduced-N"),
            noise_line,
        ],
        labels=[
            "MF-always",
            "Gated (Chronos)",
            "Reduced-N",
            f"MC noise max ({b['noise_max']:.4f})",
        ],
        frameon=False,
        loc="upper right",
        fontsize=8,
    )
    for bar, e in zip(bars, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, e,
                f"{e:.3f}", ha="center", va="bottom", fontsize=9)
    out = FIG / "fig_phase_b_baselines.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_futures_kendall(data: dict) -> Path:
    fk = data["futures_kendall"]
    taus = fk["taus"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(range(1, len(taus) + 1), taus, "o-", color="#1f4e79", ms=7)
    ax.axhline(fk["mean_tau"], color="#1f4e79", ls="--", alpha=0.5,
               label=f"mean τ={fk['mean_tau']:.3f}")
    lo, hi = fk["ci95"]
    ax.fill_between([0.5, len(taus) + 0.5], [lo, lo], [hi, hi],
                    color="#1f4e79", alpha=0.12, label=f"bootstrap CI95 [{lo:.2f},{hi:.2f}]")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.5, len(taus) + 0.5)
    ax.set_xlabel("Future-set seed index")
    ax.set_ylabel("Kendall τ (macro vs micro ranks)")
    ax.set_title("Futures — ranking agreement")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)
    out = FIG / "fig_futures_kendall.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_hindcast_crps(data: dict) -> Path:
    cases = data["hindcast_baselines"]["cases"]
    if not cases:
        print("  no hindcast cases")
        return FIG / "fig_hindcast_crps.png"
    labels = [f"{c['country']}/{c['cut']}" for c in cases]
    x = np.arange(len(labels))
    w = 0.25
    op = [c["crps_operator"] for c in cases]
    ar = [c["crps_ar1"] for c in cases]
    pe = [c["crps_persistence"] for c in cases]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.bar(x - w, op, w, label="Chronos operator", color="#1f4e79")
    ax.bar(x, ar, w, label="AR(1)", color="#6b7280")
    ax.bar(x + w, pe, w, label="Persistence", color="#b85c38")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("CRPS (lower better)")
    ax.set_title("Hindcast — operator vs AR(1) vs persistence")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    out = FIG / "fig_hindcast_crps.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_cost_vs_n() -> Path:
    """From RESULTS_GPU.txt (hard-coded measured points)."""
    N = np.array([1e6, 1e7, 1e8])
    cuda_s = np.array([0.027, 0.479, 2.677])
    view_s = np.full_like(N, 35.3e-6)
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.loglog(N, cuda_s, "o-", color="#b85c38", lw=2, label="micro (torch CUDA)")
    ax.loglog(N, view_s, "s-", color="#1f4e79", lw=2, label="Macro-Type view (⊥ N)")
    ax.set_xlabel("Population size N")
    ax.set_ylabel("Wall time for T=40 (s)")
    ax.set_title("Cost vs N — ring β=1 (GPU RESULTS)")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.3)
    out = FIG / "fig_cost_vs_n.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    written = []
    gate = _load("RESULTS_GATE_RISK_COVERAGE.json")
    if gate:
        written.append(fig_gate_risk_coverage(gate))
    base = _load("RESULTS_BASELINES_STATS.json")
    if base:
        written.append(fig_phase_b_baselines(base))
        written.append(fig_futures_kendall(base))
        written.append(fig_hindcast_crps(base))
    written.append(fig_cost_vs_n())
    print("Wrote:")
    for p in written:
        print(f"  {p}")


if __name__ == "__main__":
    main()
