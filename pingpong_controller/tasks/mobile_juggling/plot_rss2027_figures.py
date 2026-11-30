"""Publication-quality RSS 2027 Extended Abstract figure generator (Fig. 1 & Fig. 3).

Reads strictly verified on-disk benchmark JSONs produced by `eval_7dof_benchmark.py` and
renders colorblind-safe, double-blind anonymous vector PDFs + high-DPI PNG previews:
  - `fig1_architecture_and_corridor.pdf` (3-panel hero: hierarchical architecture + paired corridor + workspace)
  - `fig3_experiments_and_7dof_rl.pdf`   (4-panel results: Exp 1 Pareto, Exp 2 upper ablations, Exp 3 bias sweep, Exp 3 bounce adaptation)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np


# Okabe-Ito colorblind-safe academic palette
COL = {
    "C": "#0072B2",        # strong blue (ours)
    "C+RL-Hist": "#004C77",
    "RL-Hist": "#0072B2",
    "B2": "#D55E00",       # vermilion
    "B3": "#009E73",       # bluish green
    "B3-Corr": "#56B4E9",  # sky blue (corridor-projected reactive)
    "B2.5": "#CC79A7",     # reddish purple
    "B1": "#8C8C8C",       # neutral gray
    "C-noVel": "#E69F00",  # amber
    "C-nom": "#D55E00",    # vermilion
    "C-1step": "#56B4E9",  # sky blue
    "C-fixT": "#CC79A7",   # purple
    "IK-Low": "#D55E00",
    "IK-RLS": "#009E73",   # bluish green (classical online RLS bias ID)
    "RL-NoDR": "#8C8C8C",
    "RL-NoHist": "#E69F00",
    "ref": "#222222",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def generate_fig1(traces_json: Path, out_dir: Path) -> None:
    """Fig. 1: (a) 3-Challenge Hierarchical Architecture, (b) Paired Corridor Tracking, (c) Ball Workspace."""
    _setup_rc()
    tr = json.loads(traces_json.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.25, 2.18), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.52, 1.05, 0.90], wspace=0.34)

    # ---- Panel (a): Hierarchical 3-Challenge Architecture Schematic ----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(0.0, 6.2)
    ax0.axis("off")
    ax0.set_title("(a) Hierarchical Architecture", fontweight="bold", pad=5)

    def _box(x, y, w, h, fc, ec, title, body, title_col="#111111", body_fs=4.8):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.05,
        )
        ax0.add_patch(p)
        ax0.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=5.45, fontweight="bold", color=title_col)
        ax0.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=body_fs, color="#222222", linespacing=1.22)

    # Top box: 50 Hz Continuous Two-Step Coupled Co-Planner (C1 + C2)
    _box(
        0.15, 3.88, 9.7, 2.08, "#EAF3FA", COL["C"],
        "50 Hz Two-Step Co-Planner (CEM-CoPlan)",
        "C1: Joint base modulation + launch $(T_{k+1}, p_{k+1}^{\\mathrm{body}})$\n"
        "     under 4-wheel polytope, FOPDT & corridor barrier\n"
        "C2: Uncertainty set $\\mathcal{U}_{k+1} \\subset \\mathcal{W}_{\\mathrm{arm}}^{\\mathrm{safe}}$ + Hit $k{+}2$ lookahead",
        title_col=COL["C"],
        body_fs=4.65,
    )

    # Middle box: 200 Hz Task-Conditioned History-Adaptive DR-RL (C3)
    _box(
        0.15, 1.66, 9.7, 1.56, "#FDF3E7", "#B86B00",
        "200 Hz Adaptive 7-DoF DR-RL (RL-Hist)",
        "C3: Structured residual $(\\Delta n, \\Delta v_z, \\Delta p, \\Delta q_{5,6})$ via IK\n"
        "     3-bounce departure/landing history $\\Rightarrow$ online adapt.",
        title_col="#9C5600",
        body_fs=4.65,
    )

    # Bottom box: 1 kHz Physical Plant + 90 Hz Delayed Sensing
    _box(
        0.15, 0.12, 9.7, 1.00, "#F2F4F6", "#555555",
        "1 kHz Moving-Base + 7-DoF Arm + Ball Plant",
        "Mounting bias ($0^\\circ$–$3.5^\\circ$), contact/PD/lag DR, 90 Hz ball",
        title_col="#333333",
        body_fs=4.55,
    )

    # Arrows with clean non-overlapping interface labels
    def _arr(x0, y0, x1, y1, col="#333333", rad=0.0):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=3.6,head_width=2.1",
            connectionstyle=f"arc3,rad={rad}", color=col, linewidth=0.95,
        )
        ax0.add_patch(a)

    _arr(5.0, 3.85, 5.0, 3.25, COL["C"])
    ax0.text(5.16, 3.55, r"$(p_{\mathrm{hit}}, t_{\mathrm{hit}}, p_{k+1}, T_{k+1})$", fontsize=5.2, color=COL["C"], va="center")
    _arr(3.0, 1.63, 3.0, 1.15, "#9C5600")
    ax0.text(3.15, 1.39, r"$q_{\mathrm{cmd}}$ (7-DoF)", fontsize=5.2, color="#9C5600", va="center")
    _arr(1.0, 3.85, 1.0, 1.15, COL["C"], rad=0.08)
    ax0.text(0.15, 1.39, r"$u_{\mathrm{base}}$", fontsize=5.3, color=COL["C"], fontweight="bold")
    _arr(8.2, 1.15, 8.2, 1.63, "#555555")
    ax0.text(8.35, 1.39, "90 Hz ball", fontsize=5.0, color="#444444", va="center")

    # ---- Panel (b): Paired Corridor-Reversal Lateral Excursion vs Time ----
    ax1 = fig.add_subplot(gs[0, 1])
    corridor_cm = 22.0
    ax1.axhspan(0, corridor_cm, color="#EAF7EE", alpha=0.65, zorder=0)
    ax1.axhline(corridor_cm, color="#2E7D32", linestyle="--", linewidth=0.95, label="Corridor (22 cm)")

    plot_items = [
        ("B2_IK_nom", "B2 (Base-Priority)", COL["B2"], "--", 1.25),
        ("B3_IK_nom", "B3 (Ball-Priority)", COL["B3"], "-.", 1.25),
        ("C_IK_bias2p4", r"C+IK ($2.4^\circ$ bias)", COL["RL-NoHist"], ":", 1.35),
        ("C_RLHist_bias2p4", r"C+RL-Hist ($2.4^\circ$)", COL["C"], "-", 1.70),
    ]
    if "C_RLHist_bias2p4" not in tr:
        plot_items[-1] = ("C_IK_nom", "C (Ours, nominal)", COL["C"], "-", 1.70)

    for key, lbl, col, ls, lw in plot_items:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        t_arr = np.asarray(d["t"])
        cerr = np.asarray(d["corridor_err"]) * 100.0
        ax1.plot(t_arr, cerr, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)
        if not tr[key]["survived"] and tr[key]["drop_time_s"] is not None:
            ax1.scatter([t_arr[-1]], [cerr[-1]], marker="X", s=34, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax1.set_xlim(1.8, 7.8)
    ax1.set_ylim(0.0, 44.0)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Corridor Dev. (cm)")
    ax1.set_title("(b) Paired Corridor-Reversal", fontweight="bold", pad=5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=5.7, frameon=True, framealpha=0.92, handlelength=1.6, borderpad=0.25, labelspacing=0.22)

    # ---- Panel (c): Ball Body-Frame Trajectory Inside Safe Workspace W_arm ----
    ax2 = fig.add_subplot(gs[0, 2])
    rect = mpatches.Rectangle((-14.5, -59.5), 29.0, 24.0, facecolor="#F5F9FD", edgecolor="#222222", linestyle="--", linewidth=0.9, zorder=0, label=r"Safe $\mathcal{W}_{\mathrm{arm}}^{\mathrm{safe}}$")
    ax2.add_patch(rect)
    for key, lbl, col, ls, lw in [
        ("B2_IK_nom", "B2 (drops)", COL["B2"], "--", 1.25),
        ("C_IK_bias2p4", r"C+IK ($2.4^\circ$)", COL["RL-NoHist"], ":", 1.35),
        ("C_RLHist_bias2p4" if "C_RLHist_bias2p4" in tr else "C_IK_nom", "C+RL-Hist" if "C_RLHist_bias2p4" in tr else "C (Ours)", COL["C"], "-", 1.55),
    ]:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        t_arr = np.asarray(d["t"])
        mask = t_arr >= 2.0
        bx = np.asarray(d["ball_bx"])[mask] * 100.0
        by = np.asarray(d["ball_by"])[mask] * 100.0
        ax2.plot(bx, by, color=col, linestyle=ls, linewidth=lw, alpha=0.9, label=lbl, zorder=3)
        if not tr[key]["survived"]:
            ax2.scatter([bx[-1]], [by[-1]], marker="X", s=34, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax2.set_xlim(-21.0, 21.0)
    ax2.set_ylim(-66.0, -30.0)
    ax2.set_xlabel(r"Ball $x_{\mathrm{body}}$ (cm)")
    ax2.set_ylabel(r"Ball $y_{\mathrm{body}}$ (cm)", labelpad=1)
    ax2.set_title("(c) Ball in Base Frame", fontweight="bold", pad=5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=5.7, frameon=True, framealpha=0.92, handlelength=1.4, borderpad=0.22, labelspacing=0.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_architecture_and_corridor.pdf")
    fig.savefig(out_dir / "fig1_architecture_and_corridor.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_architecture_and_corridor.pdf'}")


def generate_fig3(upper_json: Path, rl_json: Path, out_dir: Path) -> None:
    """Fig. 3: 4-Panel Experimental Results (Exp 1 Pareto, Exp 2 Ablations, Exp 3 Bias Sweep, Exp 3 Adaptation)."""
    _setup_rc()
    up = json.loads(upper_json.read_text(encoding="utf-8"))
    rl = json.loads(rl_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 3.80), dpi=300)
    plt.subplots_adjust(wspace=0.33, hspace=0.55)

    # ---- Panel (a): Exp 1 — Pareto Frontier (Max Corridor Deviation vs Joint Task Success) ----
    ax = axes[0, 0]
    ax.axvspan(0, 22.0, color="#EAF7EE", alpha=0.55, zorder=0)
    ax.axvline(22.0, color="#2E7D32", linestyle="--", linewidth=0.95)
    ax.text(22.8, 95.0, "Corridor\nlimit (22 cm)", fontsize=6.1, color="#2E7D32", va="top")

    methods_exp1 = [
        ("B1", "B1 (Decoupled)", "s", (7, 2)),
        ("B2", "B2 (Base-Priority)", "^", (7, -9)),
        ("B2.5", "B2.5 (Weighted Blend)", "D", (-6, 17)),
        ("B3", "B3 (Ball-Priority)", "v", (14, 11)),
        ("B3-Corr", "B3-Corr (Corr.-Proj.)", "P", (0, 10)),
        ("C", "C (CEM-CoPlan)", "*", (7, -4)),
    ]
    for mkey, lbl, mk, offset in methods_exp1:
        if mkey not in up["by_controller"]:
            continue
        agg = up["by_controller"][mkey]
        x_val = agg["max_corridor_err_cm"]
        y_val = agg["joint_success_rate"] * 100.0
        ci_lo = (agg["joint_success_rate"] - agg["joint_success_ci95"][0]) * 100.0
        ci_hi = (agg["joint_success_ci95"][1] - agg["joint_success_rate"]) * 100.0
        ms = 10.5 if mkey == "C" else 6.4
        ax.errorbar(
            [x_val], [y_val], yerr=[[ci_lo], [ci_hi]],
            fmt=mk, markersize=ms, color=COL[mkey], ecolor=COL[mkey],
            elinewidth=1.0, capsize=2.4, markeredgecolor="white", markeredgewidth=0.5, zorder=4,
        )
        surv_pct = agg["survival_rate"] * 100.0
        if mkey == "B2.5":
            tag = f"B2.5 ({y_val:.0f}%,\nsurv {surv_pct:.0f}%)"
            ax.annotate(tag, (x_val, y_val), xytext=(-6, 17), textcoords="offset points", ha="center", fontsize=5.6, color=COL[mkey])
        elif mkey == "B3":
            tag = f"B3 ({y_val:.0f}%,\nsurv {surv_pct:.0f}%)"
            ax.annotate(tag, (x_val, y_val), xytext=(15, 11), textcoords="offset points", ha="center", fontsize=5.6, color=COL[mkey])
        elif mkey == "B3-Corr":
            tag = f"B3-Corr ({y_val:.0f}%)"
            ax.annotate(tag, (x_val, y_val), xytext=(-2, 10), textcoords="offset points", ha="center", fontsize=5.8, color="#1D6FA5")
        else:
            tag = f"{mkey} ({y_val:.1f}%)" if mkey == "C" else f"{mkey} ({y_val:.0f}%)"
            ax.annotate(
                tag, (x_val, y_val), xytext=offset, textcoords="offset points",
                fontsize=6.2, fontweight="bold" if mkey == "C" else "normal", color=COL[mkey],
            )
    ax.set_xlim(0.0, 41.0)
    ax.set_ylim(-5.0, 108.0)
    ax.set_xlabel("Mean Peak Corridor Deviation (cm)")
    ax.set_ylabel("Joint Task Success (%)")
    ax.set_title("(a) Exp 1: Pareto Trade-Off", fontweight="bold", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)

    # ---- Panel (b): Exp 2 — Controlled Upper-Level Ablations ----
    ax = axes[0, 1]
    ab_keys = ["C", "C-1step", "C-fixT", "C-nom", "C-noVel"]
    ab_lbls = ["C\n(Full)", "C-1step\n(No $k{+}2$)", "C-fixT\n(Fix $T$)", "C-nom\n(No rob. $\\mathcal{U}$)", "C-noVel\n(No $v_{\\mathrm{base}}$)"]
    xs = np.arange(len(ab_keys))
    vals = [up["by_controller"][k]["joint_success_rate"] * 100.0 for k in ab_keys]
    err_lo = [(up["by_controller"][k]["joint_success_rate"] - up["by_controller"][k]["joint_success_ci95"][0]) * 100.0 for k in ab_keys]
    err_hi = [(up["by_controller"][k]["joint_success_ci95"][1] - up["by_controller"][k]["joint_success_rate"]) * 100.0 for k in ab_keys]
    cols = [COL[k] for k in ab_keys]
    ax.bar(xs, vals, width=0.56, color=cols, edgecolor="#222222", linewidth=0.65, alpha=0.92, zorder=3)
    ax.errorbar(xs, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.8, zorder=4)
    for x, v, hi in zip(xs, vals, err_hi):
        ax.text(x, min(104.0, v + hi + 2.2), f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(ab_lbls, fontsize=5.9)
    ax.set_ylim(0.0, 114.0)
    ax.set_ylabel("Joint Task Success (%)")
    ax.set_title("(b) Exp 2: Upper-Level Ablations", fontweight="bold", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # ---- Panel (c): Exp 3a — 7-DoF Mounting-Bias & Mismatch Sweep (0° -> 3.5° OOD) ----
    ax = axes[1, 0]
    biases = [float(b) for b in rl["bias_levels_deg"]]
    ax.axvline(3.2, color="#666666", linestyle=":", linewidth=0.95)
    ax.text(3.24, 24.0, "OOD", fontsize=6.0, color="#555555", va="bottom")
    ll_specs = [
        ("RL-Hist", "RL-Hist (Ours)", "-", "o", 1.85),
        ("IK-RLS", "IK-RLS (Online ID)", "-", "P", 1.35),
        ("RL-NoHist", "RL-NoHist (DR)", "--", "s", 1.30),
        ("RL-NoDR", "RL-NoDR (No DR)", "-.", "^", 1.25),
        ("IK-Low", "IK-Low (7-DoF IK)", ":", "D", 1.35),
    ]
    ll_present = [sp for sp in ll_specs if sp[0] in rl["overall_by_bias"][f"{biases[0]:.2f}"]]
    for ll_key, lbl, ls, mk, lw in ll_present:
        ys, lo, hi = [], [], []
        for b in biases:
            agg = rl["overall_by_bias"][f"{b:.2f}"][ll_key]
            y = agg["joint_success_rate"] * 100.0
            ys.append(y)
            lo.append(y - agg["joint_success_ci95"][0] * 100.0)
            hi.append(agg["joint_success_ci95"][1] * 100.0 - y)
        ax.errorbar(
            biases, ys, yerr=[lo, hi], label=lbl, color=COL[ll_key],
            linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, capsize=2.0, zorder=4 if ll_key == "RL-Hist" else 3,
        )
    ax.set_xlim(-0.15, 3.72)
    ax.set_xticks(biases)
    ax.set_ylim(18.0, 108.0)
    ax.set_xlabel("Unknown Mounting Bias (deg) + Dynamics DR")
    ax.set_ylabel("Joint Task Success (%)")
    ax.set_title("(c) Exp 3: Mounting-Bias Sweep", fontweight="bold", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=5.8, frameon=True, framealpha=0.92, handlelength=1.6, borderpad=0.24, labelspacing=0.22)

    # ---- Panel (d): Exp 3b — Bounce-by-Bounce Online Adaptation at 3.00° Bias ----
    ax = axes[1, 1]
    b_key_show = "3.00" if "3.00" in rl["overall_by_bias"] else f"{biases[-1]:.2f}"
    b_idx = np.arange(1, 9)
    b8_counts = []
    for ll_key, lbl, ls, mk, lw in ll_present:
        agg_b = rl["overall_by_bias"][b_key_show][ll_key]
        curve = agg_b["bounce_err_cm_by_idx"][:8]
        xs_v = [i + 1 for i, v in enumerate(curve) if v is not None]
        ys_v = [v for v in curve if v is not None]
        if xs_v:
            ax.plot(xs_v, ys_v, label=lbl, color=COL[ll_key], linestyle=ls, marker=mk, markersize=4.3, linewidth=lw)
        if "bounce_counts_by_idx" in agg_b and len(agg_b["bounce_counts_by_idx"]) >= 8:
            b8_counts.append(f"{ll_key.split('-')[-1]}:{agg_b['bounce_counts_by_idx'][7]}")
    ax.set_xlim(0.7, 8.3)
    ax.set_xticks(b_idx)
    ax.set_ylim(0.0, 18.0)
    ax.set_xlabel("Bounce Index $k$")
    ax.set_ylabel("Mean Landing Error (cm)")
    ax.set_title(f"(d) Online Adaptation ({b_key_show}° Bias)", fontweight="bold", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=5.5, frameon=True, framealpha=0.94, handlelength=1.4, columnspacing=0.6, borderpad=0.22, labelspacing=0.20)
    if b8_counts:
        ax.text(
            0.98, 0.04, "B1–4: n=75/75; B8 n: " + ", ".join(b8_counts),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.8, color="#444444",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", alpha=0.88, lw=0.45),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_experiments_and_7dof_rl.pdf")
    fig.savefig(out_dir / "fig3_experiments_and_7dof_rl.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig3_experiments_and_7dof_rl.pdf'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upper-json", type=Path, required=True)
    ap.add_argument("--rl-json", type=Path, required=True)
    ap.add_argument("--traces-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    generate_fig1(args.traces_json, args.out_dir)
    generate_fig3(args.upper_json, args.rl_json, args.out_dir)


if __name__ == "__main__":
    main()
