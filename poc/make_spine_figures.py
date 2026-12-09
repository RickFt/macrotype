"""Killer spine figures for the Macro-Type claim (not forecast bake-offs)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterMathtext

POC = Path(__file__).resolve().parent
FIG = POC / "figures"
PAPER = POC.parent / "paper" / "figures"
FIG.mkdir(exist_ok=True)
PAPER.mkdir(exist_ok=True)


def _save(fig, name: str) -> None:
    for d in (FIG, PAPER):
        fig.savefig(d / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_spine_ablation_claim() -> None:
    ab = json.loads((POC / "RESULTS_EXPERT_SOLIDITY.json").read_text(encoding="utf-8"))
    ab = ab["ablation_hard_cell"]
    labels = [
        r"$A_0$ MF-always" + "\n(uncertified)",
        r"$A_1$ Gate only" + "\n→ materialize",
        r"$A_2$ Gate+enrich" + "\n→ view_enriched",
    ]
    errs = [
        ab["A0_mf_always"]["err"],
        ab["A1_gate_refuse_only"]["err"],
        ab["A2_gate_plus_enrich"]["err"],
    ]
    overs = [
        ab["A0_mf_always"]["over_noise"],
        ab["A1_gate_refuse_only"]["over_noise"],
        ab["A2_gate_plus_enrich"]["over_noise"],
    ]
    colors = ["#e76f51", "#457b9d", "#2a9d8f"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(labels, errs, color=colors, edgecolor="black", linewidth=0.7)
    ax.set_ylabel("max abs trajectory error")
    ax.set_title(r"Ablation: enrichment enables the cheap accurate path (ring $\beta=1$)")
    for b, e, o in zip(bars, errs, overs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            e + max(errs) * 0.03,
            f"{e:.4f}\n({o:.1f}× noise)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(errs) * 1.35)
    # No color legend: x-tick labels already name the variants.
    _save(fig, "fig_spine_ablation_claim.png")


def fig_spine_gate_paths() -> None:
    """Easy authorize vs hard refuse/enrich — the rights story."""
    cmp = json.loads((POC / "RESULTS_COMPARE_SOTA.json").read_text(encoding="utf-8"))
    cells = {c["label"]: c for c in cmp["A_network"]["cells"]}
    order = ["easy_random_b0", "mid_ring_b05", "hard_ring_b1"]
    pretty = [r"easy random $\beta=0$", r"mid ring $\beta=0.5$", r"hard ring $\beta=1$"]
    mt_err = [cells[k]["methods"]["macrotype_gated"]["err"] for k in order]
    mf_err = [cells[k]["methods"]["meanfield_always"]["err"] for k in order]
    paths = [cells[k]["methods"]["macrotype_gated"]["path"] for k in order]
    path_pretty = {
        "view": "view",
        "view_enriched": "view_enriched",
        "materialize": "materialize",
    }
    x = np.arange(len(order))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(x - w / 2, mf_err, w, label="MF always (no gate)", color="#e76f51")
    ax.bar(x + w / 2, mt_err, w, label="Macro-Type gated", color="#2a9d8f")
    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_ylabel("max abs traj error (log)")
    ax.set_title(r"Gate stops silent MF failure; enrich when needed")
    ymax = max(mt_err) * 2.2
    for i, p in enumerate(paths):
        ax.text(
            i + w / 2,
            min(mt_err[i] * 1.35, ymax),
            path_pretty.get(p, p),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _save(fig, "fig_spine_gate_paths.png")


def main() -> None:
    fig_spine_ablation_claim()
    fig_spine_gate_paths()
    print("Wrote fig_spine_ablation_claim.png, fig_spine_gate_paths.png")


if __name__ == "__main__":
    main()
