"""Charts/schemas for new tests: no-approx, challenge lifts, SOTA-grade.

Writes PNGs to poc/figures/ and paper/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

POC = Path(__file__).resolve().parent
PAPER_FIG = POC.parent / "paper" / "figures"
FIG = POC / "figures"
FIG.mkdir(exist_ok=True)
PAPER_FIG.mkdir(exist_ok=True)


def _save(fig, name: str) -> None:
    for dest in (FIG / name, PAPER_FIG / name):
        fig.savefig(dest, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _load(name: str) -> dict:
    return json.loads((POC / name).read_text(encoding="utf-8"))


def fig_noapprox_paths() -> None:
    d = _load("RESULTS_LIFT_NO_APPROX.json")["cases"]
    labels = [
        "easy β=0",
        "hard+enrich",
        "chunked hard",
        "chunked easy",
        "tiny probe",
    ]
    paths = [
        d["easy_beta0"]["path"],
        d["hard_beta1_enrich"]["path"],
        d["chunked_hard"]["path"],
        d["chunked_easy"]["path"],
        d["c11_tiny_probe_refuses"]["path"],
    ]
    color = {
        "view": "#2a9d8f",
        "view_enriched": "#e9c46a",
        "materialize": "#e76f51",
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(labels))
    for i, (lab, p) in enumerate(zip(labels, paths)):
        ax.barh(i, 1.0, color=color.get(p, "#888"), edgecolor="black", linewidth=0.6)
        ax.text(0.5, i, p, ha="center", va="center", fontsize=10, fontweight="bold",
                color="white" if p == "materialize" else "black")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_title("Strict authorization: path taken (no uncertified aggregate)")
    ax.set_xlabel("path taken")
    ax.legend(
        handles=[
            Patch(facecolor="#2a9d8f", edgecolor="black", label="view (authorized)"),
            Patch(facecolor="#e9c46a", edgecolor="black", label="view_enriched"),
            Patch(facecolor="#e76f51", edgecolor="black", label="materialize (exact replay)"),
        ],
        fontsize=8,
        loc="lower right",
        frameon=True,
    )
    _save(fig, "fig_noapprox_paths.png")


def fig_noapprox_duty() -> None:
    d = _load("RESULTS_LIFT_NO_APPROX.json")["duty_cycle"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sizes = [d["frac_authorized_view"], d["frac_materialize"]]
    wedges, texts = ax.pie(
        sizes,
        labels=[f"{sizes[0]*100:.0f}%", f"{sizes[1]*100:.0f}%"],
        colors=["#2a9d8f", "#e76f51"],
        startangle=90,
        wedgeprops=dict(width=0.55, edgecolor="white"),
    )
    # Legend outside the donut to avoid overlapping center labels.
    ax.legend(
        wedges,
        ["authorized view", "exact replay (materialize)"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=1,
        fontsize=9,
        frameon=False,
    )
    ax.set_title(
        "Duty cycle under strict authorization\n"
        "(materialize share = exact-replay fallback rate)"
    )
    _save(fig, "fig_noapprox_duty.png")


def fig_lift_tau_star() -> None:
    cal = _load("RESULTS_CHALLENGE_LIFTS.json")["C1_C3_C10_tau_calibration"]
    thr = [p["threshold"] for p in cal["curve"]]
    cov = [p["coverage"] for p in cal["curve"]]
    fa_hi = [p["fa_ci95_hi"] for p in cal["curve"]]
    adm = [p["admissible"] for p in cal["curve"]]
    tau_star = cal["tau_star"]

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(thr, cov, "o-", color="#264653", label="coverage")
    ax.plot(thr, fa_hi, "s--", color="#e76f51", label="FA CI95 upper")
    ax.axhline(cal["alpha"], color="#e9c46a", ls=":", label=f"α={cal['alpha']}")
    if tau_star is not None:
        ax.axvline(tau_star, color="#2a9d8f", lw=2, label=f"τ*={tau_star:g}")
    for t, a in zip(thr, adm):
        if not a:
            ax.axvspan(t - 0.3, t + 0.3, color="#e76f51", alpha=0.08)
    ax.set_xlabel("τ")
    ax.set_ylabel("rate")
    ax.set_title(r"$\tau^\star$ under false-accept budget (no uncertified serve)")
    ax.legend(fontsize=8, loc="best")
    ax.set_ylim(-0.02, 1.05)
    _save(fig, "fig_lift_tau_star.png")


def fig_lift_probe_ladder() -> None:
    from matplotlib.ticker import LogFormatterMathtext

    lad = _load("RESULTS_CHALLENGE_LIFTS.json")["C2_probe_ladder"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for key, style, lab in (
        ("easy_random_b0", ("o-", "#2a9d8f"), r"easy random $\beta=0$"),
        ("hard_ring_b1", ("s-", "#e76f51"), r"hard ring $\beta=1$"),
    ):
        levels = lad[key]["levels"]
        ns = [lv["n_probe"] for lv in levels]
        rs = [lv["ratio"] for lv in levels]
        ax.plot(ns, rs, style[0], color=style[1], label=lab)
    ax.axhline(3.0, color="gray", ls="--", label=r"$\tau=3$")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_xlabel(r"$n_{\mathrm{probe}}$")
    ax.set_ylabel(r"detector ratio $\hat{r}$")
    ax.set_title("Probe ladder: authorize only if panels agree")
    ax.legend(fontsize=8)
    _save(fig, "fig_lift_probe_ladder.png")


def fig_lift_catalog() -> None:
    cat = _load("RESULTS_CHALLENGE_LIFTS.json")["C5_enrichment_catalog"]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3), sharey=True)
    for ax, key, title in (
        (axes[0], "easy_random_b0", "easy"),
        (axes[1], "hard_ring_b1", r"hard ring $\beta=1$"),
    ):
        rows = cat[key]["catalog"]
        names = [r["name"] for r in rows]
        errs = [r["err_over_noise"] for r in rows]
        oks = [r["ok"] for r in rows]
        cols = ["#2a9d8f" if o else "#e76f51" for o in oks]
        ax.bar(names, errs, color=cols, edgecolor="black", linewidth=0.5)
        ax.axhline(3.0, color="gray", ls="--", lw=1, label=r"$\tau=3$")
        ax.set_title(title)
        ax.set_ylabel(r"$\times$ noise" if ax is axes[0] else "")
        chosen = cat[key]["chosen"] or "materialize"
        ax.text(0.5, 0.92, f"chosen: {chosen}", transform=ax.transAxes,
                ha="center", fontsize=8)
    handles = [
        Patch(facecolor="#2a9d8f", edgecolor="black", label=r"ok ($\hat{r}\leq\tau$)"),
        Patch(facecolor="#e76f51", edgecolor="black", label=r"refuse ($\hat{r}>\tau$)"),
        plt.Line2D([0], [0], color="gray", ls="--", label=r"$\tau=3$"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("Enrichment catalog (first admissible; else materialize)", y=1.08)
    fig.tight_layout()
    _save(fig, "fig_lift_catalog.png")


def fig_lift_breakeven() -> None:
    be = _load("RESULTS_CHALLENGE_LIFTS.json")["C9_break_even"]
    labels = ["1 query", "200 queries"]
    vals = [
        be["one_query"]["break_even_n"],
        be["many_queries_200"]["break_even_n"],
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    cols = ["#457b9d", "#2a9d8f"]
    ax.bar(labels, vals, color=cols, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v, f"N*≈{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("break-even N")
    ax.set_title("Amortizing probe cost (C9)")
    ax.set_yscale("log")
    ax.legend(
        handles=[
            Patch(facecolor=cols[0], edgecolor="black", label="amortize over 1 query"),
            Patch(facecolor=cols[1], edgecolor="black", label="amortize over 200 queries"),
        ],
        fontsize=8,
        loc="upper right",
    )
    _save(fig, "fig_lift_breakeven.png")


def fig_sota_network() -> None:
    cells = _load("RESULTS_COMPARE_SOTA.json")["A_network"]["cells"]
    methods = [
        ("macrotype_gated", "Macro-Type"),
        ("meanfield_always", "MF always"),
        ("edmd_ungated", "EDMD"),
        ("reduced_N_1k", "reduced-N"),
    ]
    labels = [c["label"] for c in cells]
    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    for i, (key, name) in enumerate(methods):
        errs = [c["methods"][key]["err"] for c in cells]
        ax.bar(x + (i - 1.5) * width, errs, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("max abs traj error")
    ax.set_title("SOTA-grade network iso-question (locked by test_sota_grade)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_yscale("log")
    _save(fig, "fig_sota_network_err.png")


def fig_sota_hindcast() -> None:
    cases = _load("RESULTS_COMPARE_SOTA.json")["B_hindcast"]["cases"]
    labels = [c["case"] for c in cases]
    mt = [c["crps"]["macrotype_operator"] for c in cases]
    ar = [c["crps"]["ar1"] for c in cases]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.bar(x - w / 2, mt, w, label="Macro-Type op", color="#264653")
    ax.bar(x + w / 2, ar, w, label="AR(1)", color="#e9c46a")
    for i, c in enumerate(cases):
        ax.text(i, max(mt[i], ar[i]) * 1.02, f"best:{c['best'][:10]}",
                ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("CRPS")
    ax.set_title("SOTA-grade hindcast: 2014 win / 2019 AR(1) loss")
    ax.legend(fontsize=8)
    _save(fig, "fig_sota_hindcast_crps.png")


def fig_sota_winloss_board() -> None:
    wl = _load("RESULTS_COMPARE_SOTA.json")["win_loss"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    for ax, items, title, color in (
        (axes[0], wl["wins"], "Wins (locked)", "#2a9d8f"),
        (axes[1], wl["losses"], "Losses / limits (locked)", "#e76f51"),
    ):
        ax.axis("off")
        ax.set_title(title, color=color, fontweight="bold")
        text = "\n\n".join(f"• {w}" for w in items)
        ax.text(0.02, 0.98, text, va="top", ha="left", fontsize=8,
                wrap=True, transform=ax.transAxes,
                bbox=dict(boxstyle="round", facecolor=color, alpha=0.12))
    fig.suptitle("SOTA compare honest map (test_sota_grade)", y=1.02)
    fig.tight_layout()
    _save(fig, "fig_sota_winloss_board.png")


def main() -> None:
    # Manuscript appendix / SOTA charts (also under paper/figures via build_paper sync).
    # compare_* boards stay in poc/figures only (artefacts, not in macrotype.tex).
    fig_noapprox_paths()
    fig_noapprox_duty()
    fig_lift_tau_star()
    fig_lift_probe_ladder()
    fig_lift_catalog()
    fig_lift_breakeven()
    fig_sota_network()
    fig_sota_hindcast()
    fig_sota_winloss_board()
    print("Wrote new test figures to", FIG, "and", PAPER_FIG)


if __name__ == "__main__":
    main()
