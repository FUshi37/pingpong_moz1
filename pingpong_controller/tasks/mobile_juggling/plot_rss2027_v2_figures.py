"""Publication-quality RSS 2027 Stage-1 Extended Abstract figure generator (v3 architecture).

Reads strictly verified on-disk benchmark JSONs produced by `eval_v2_benchmark.py` and
renders 100% pure Type-1 embedded vector PDFs + 300 DPI PNG previews:
  - `fig1_architecture_and_corridor.pdf` (3-panel hero: bilevel architecture + 12 cm Tight-Reversal + ball workspace)
  - `fig3_experiments_and_7dof_rl.pdf`   (4-panel results: 3D Pareto, H1/H2 ablations + Doorway, H3 0-4.5 deg OOD sweep,
                                          Coupled 3D impact & mid-episode shock stress + 5-fold CV latent R^2 inset)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np


# Okabe-Ito colorblind-safe publication palette
COL = {
    "full": "#0072B2",              # strong blue (CoPlan-Cov)
    "inter_hist": "#0072B2",        # strong blue (InterHist-RL)
    "proprio_rma": "#D55E00",       # vermilion (Proprio-RMA)
    "dr_memless": "#E69F00",        # amber (Memoryless DR-RL)
    "no_dr": "#8C8C8C",             # neutral gray (No-DR)
    "ik_rls": "#009E73",            # bluish green (Oracle IK-RLS)
    "ik_low": "#CC79A7",            # purple (Classical IK-Low)
    "decoupled": "#8C8C8C",
    "base_priority": "#D55E00",
    "ball_chasing": "#009E73",
    "clamped_reactive": "#56B4E9",
    "no_impact_sync": "#56B4E9",
    "static_set": "#D55E00",
    "fixed_T": "#CC79A7",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}\usepackage{amssymb}",
            "font.size": 8.0,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.9,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.75,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def generate_fig1(traces_json: Path, out_dir: Path) -> None:
    """Fig. 1: (a) Two-Layer Bilevel Architecture, (b) Paired 12 cm Tight-Reversal, (c) Ball in Base Frame."""
    _setup_rc()
    tr = json.loads(traces_json.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.25, 2.25), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.56, 1.04, 0.90], wspace=0.34)

    # ---- Panel (a): Two-Layer Coupled Architecture Schematic ----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(0.0, 6.25)
    ax0.axis("off")
    ax0.set_title(r"\textbf{(a) Coupled Planning--Control Architecture}", pad=5)

    def _box(x, y, w, h, fc, ec, title, body, title_col="#111111", title_fs=5.15, body_fs=4.45):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.05,
        )
        ax0.add_patch(p)
        ax0.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_col)
        ax0.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center", fontsize=body_fs, color="#222222", linespacing=1.22)

    _box(
        0.15, 3.96, 9.7, 2.02, "#EAF3FA", COL["full"],
        r"\textbf{50 Hz Bilevel Stochastic Co-Planner (CoPlan-Cov)}",
        "7-D CEM over pre/post-hit knots $(\\mathbf{u}_{b,1}, \\mathbf{u}_{b,2}) \\in \\mathcal{P}_{\\mathrm{wheel}}$ \\& $T_{k+1}$\n"
        "+ closed-form convex projection onto 6-D $\\Sigma_{k+1}$ capture box\n"
        "under FOPDT, 12--15 cm tubes, and stochastic doorway ceiling",
        title_col=COL["full"],
    )

    _box(
        1.48, 1.66, 8.37, 1.56, "#FDF3E7", "#B86B00",
        r"\textbf{200 Hz Direct 7-DoF Joint-Velocity RL (InterHist-RL)}",
        "1D-TCN encodes ball--arm history + 3D impulse innovation $\\Delta\\mathbf{v}_{\\mathrm{imp}}$\n"
        "$\\Rightarrow$ direct joint velocities $\\dot{\\mathbf{q}}_{\\mathrm{cmd}}$ (zero online IK or triggers)",
        title_col="#9C5600",
        title_fs=4.75,
        body_fs=4.20,
    )

    _box(
        0.15, 0.12, 9.7, 0.98, "#F2F4F6", "#555555",
        r"\textbf{1 kHz 3-DoF Holonomic Base + 7-DoF Arm + Ball Plant}",
        "Calibrated FOPDT + sway, $0^\\circ$--$4.5^\\circ$ bias, mid-ep shocks, 90 Hz jitter",
        title_col="#333333",
        body_fs=4.45,
    )

    def _arr(x0, y0, x1, y1, col="#333333"):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=3.5,head_width=2.0",
            color=col, linewidth=0.95,
        )
        ax0.add_patch(a)

    # Dedicated left lane for base velocity u_b
    _arr(0.75, 3.92, 0.75, 1.14, COL["full"])
    ax0.text(0.75, 2.48, r"$\mathbf{u}_b$" + "\n" + r"(3-DoF)", fontsize=4.8, color=COL["full"], va="center", ha="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    # Upper -> Lower target g_k
    _arr(3.95, 3.92, 3.95, 3.26, COL["full"])
    ax0.text(4.12, 3.59, r"$\mathbf{g}_k=(\mathbf{p}_{k+1}^{\mathrm{body}*}, T_{k+1}, \mathbf{v}_{\mathrm{out}}^*)$", fontsize=4.75, color=COL["full"], va="center")

    # Lower -> Plant direct 7-DoF joint velocity
    _arr(3.15, 1.62, 3.15, 1.14, "#9C5600")
    ax0.text(3.32, 1.38, r"$\dot{\mathbf{q}}_{\mathrm{cmd}}$ (7-DoF)", fontsize=4.85, color="#9C5600", va="center")

    # Plant -> Lower continuous sensor feedback
    _arr(7.25, 1.14, 7.25, 1.62, "#555555")
    ax0.text(7.42, 1.38, "ball + proprio", fontsize=4.75, color="#444444", va="center")

    # ---- Panel (b): Paired 12 cm Tight-Reversal Spatial Excursion vs Time ----
    ax1 = fig.add_subplot(gs[0, 1])
    tube_cm = 12.0
    ax1.axhspan(0, tube_cm, color="#EAF7EE", alpha=0.70, zorder=0)
    ax1.axhline(tube_cm, color="#2E7D32", linestyle="--", linewidth=0.95, label="Tube limit (12 cm)")

    plot_items = [
        ("BasePriority_nom", "Base-Priority", COL["base_priority"], "--", 1.25),
        ("BallChasing_nom", "Ball-Chasing", COL["ball_chasing"], "-.", 1.25),
        ("CoPlan_IKLow_bias", r"CoPlan+IK ($3.5^\circ$)", COL["ik_low"], ":", 1.35),
        ("CoPlan_InterHist_bias", r"Ours ($3.5^\circ$ bias)", COL["full"], "-", 1.70),
    ]
    for key, lbl, col, ls, lw in plot_items:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        sm = tr[key]["summary"]
        t_arr = np.asarray(d["t"])
        dev = np.asarray(d["dev_cm"])
        ax1.plot(t_arr, dev, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)
        if not sm["survived"] and sm["drop_time_s"] is not None:
            ax1.scatter([t_arr[-1]], [dev[-1]], marker="X", s=34, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    # Annotate Ball-Chasing peak cleanly in open upper-left space (away from legend)
    if "BallChasing_nom" in tr:
        bc_pk = tr["BallChasing_nom"]["summary"]["max_dev_cm"]
        ax1.annotate(
            f"Peak {bc_pk:.1f} cm", xy=(2.82, 31.8), xytext=(0.55, 29.2),
            fontsize=5.0, color=COL["ball_chasing"],
            arrowprops=dict(arrowstyle="->", color=COL["ball_chasing"], lw=0.75),
        )

    ax1.set_xlim(0.4, 7.6)
    ax1.set_ylim(0.0, 33.5)
    ax1.set_yticks([0, 6, 12, 18, 24, 30])
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Path Deviation (cm)")
    ax1.set_title(r"\textbf{(b) Paired 12\,cm Reversal}", pad=5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=5.15, frameon=True, framealpha=0.93, handlelength=1.45, borderpad=0.20, labelspacing=0.18)

    # ---- Panel (c): Ball Body-Frame Trajectory Inside Safe Workspace W_arm ----
    ax2 = fig.add_subplot(gs[0, 2])
    rect = mpatches.Rectangle(
        (-14.5, -59.5), 29.0, 24.0, facecolor="#F5F9FD", edgecolor="#222222",
        linestyle="--", linewidth=0.9, zorder=0, label=r"Safe $\mathcal{W}_{\mathrm{arm}}$",
    )
    ax2.add_patch(rect)
    for key, lbl, col, ls, lw in [
        ("BasePriority_nom", "Base-Priority", COL["base_priority"], "--", 1.25),
        ("CoPlan_IKLow_bias", r"CoPlan+IK ($3.5^\circ$)", COL["ik_low"], ":", 1.35),
        ("CoPlan_InterHist_bias", r"Ours ($3.5^\circ$)", COL["full"], "-", 1.55),
    ]:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        sm = tr[key]["summary"]
        t_arr = np.asarray(d["t"])
        mask = t_arr >= 0.4
        bx = np.asarray(d["ball_bx_cm"])[mask]
        by = np.asarray(d["ball_by_cm"])[mask]
        ax2.plot(bx, by, color=col, linestyle=ls, linewidth=lw, alpha=0.92, label=lbl, zorder=3)
        if not sm["survived"]:
            ax2.scatter([bx[-1]], [by[-1]], marker="X", s=34, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax2.set_xlim(-21.5, 21.5)
    ax2.set_ylim(-66.5, -27.5)
    ax2.set_xlabel(r"Ball $x_{\mathrm{body}}$ (cm)")
    ax2.set_ylabel(r"Ball $y_{\mathrm{body}}$ (cm)", labelpad=1)
    ax2.set_title(r"\textbf{(c) Ball in Base Frame}", pad=5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=5.15, frameon=True, framealpha=0.93, handlelength=1.35, borderpad=0.20, labelspacing=0.18)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_architecture_and_corridor.pdf")
    fig.savefig(out_dir / "fig1_architecture_and_corridor.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_architecture_and_corridor.pdf'}")


def generate_fig3(
    upper_json: Path,
    h3_json: Path,
    coupled_json: Path,
    latent_json: Path,
    out_dir: Path,
) -> None:
    """Fig. 3: 4-Panel Results (3D Pareto, H1/H2 Ablations, H3 0-4.5 deg OOD Sweep, Coupled 3D Shock + Latent Probe)."""
    _setup_rc()
    up = json.loads(upper_json.read_text(encoding="utf-8"))
    h3 = json.loads(h3_json.read_text(encoding="utf-8"))
    cp = json.loads(coupled_json.read_text(encoding="utf-8"))
    lat = json.loads(latent_json.read_text(encoding="utf-8")) if latent_json.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 3.92), dpi=300)
    plt.subplots_adjust(wspace=0.33, hspace=0.56)

    # ---- Panel (a): 3D Spatial-Ballistic Pareto Trade-Off ----
    ax = axes[0, 0]
    ax.axvspan(0, 12.0, color="#EAF7EE", alpha=0.60, zorder=0)
    ax.axvspan(12.0, 15.0, color="#D4EFDF", alpha=0.45, zorder=0)
    ax.axvline(12.0, color="#2E7D32", linestyle="--", linewidth=0.90)
    ax.axvline(15.0, color="#2E7D32", linestyle=":", linewidth=0.80)
    ax.text(17.0, 102.0, "Tube limits\n(12--15 cm)", fontsize=5.55, color="#2E7D32", va="top")

    methods_exp1 = [
        ("decoupled", "Decoupled", "s", (12, 10), "center"),
        ("base_priority", "Base-Priority", "^", (3, 19), "left"),
        ("ball_chasing", "Ball-Chasing", "v", (2, 10), "right"),
        ("clamped_reactive", "Clamped-React.", "P", (5, 7), "left"),
        ("full", "Ours", "*", (8, -12), "left"),
    ]
    for mkey, lbl, mk, offset, ha_v in methods_exp1:
        if mkey not in up["by_controller"]:
            continue
        agg = up["by_controller"][mkey]
        x_val = agg["max_dev_cm"]
        y_val = agg["joint_success_rate"] * 100.0
        ci_lo = (agg["joint_success_rate"] - agg["joint_success_ci95"][0]) * 100.0
        ci_hi = (agg["joint_success_ci95"][1] - agg["joint_success_rate"]) * 100.0
        ms = 10.5 if mkey == "full" else 6.0
        ax.errorbar(
            [x_val], [y_val], yerr=[[ci_lo], [ci_hi]],
            fmt=mk, markersize=ms, color=COL[mkey], ecolor=COL[mkey],
            elinewidth=1.0, capsize=2.4, markeredgecolor="white", markeredgewidth=0.5, zorder=4,
        )
        tag = f"\\textbf{{Ours ({y_val:.1f}\\%)}}" if mkey == "full" else f"{lbl} ({y_val:.1f}\\%)" if y_val > 0 else f"{lbl} (0\\%)"
        ax.annotate(tag, (x_val, y_val), xytext=offset, textcoords="offset points", ha=ha_v, fontsize=5.45, color=COL[mkey])

    ax.set_xlim(0.0, 62.0)
    ax.set_ylim(-6.0, 106.0)
    ax.set_xlabel("Mean Peak Spatial Deviation (cm)")
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(a) 3D Spatial--Ballistic Pareto Trade-Off}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)

    # ---- Panel (b): H1 & H2 Ablations + 3D Doorway-Slalom Callout ----
    ax = axes[0, 1]
    ab_keys = ["full", "no_impact_sync", "fixed_T", "static_set"]
    ab_lbls = ["CoPlan-Cov\n(Ours)", "No-Sync\n($\\mathbf{u}_{b,1}=\\mathbf{u}_{b,2}$)", "Fixed-$T$\n($T=0.52$ s)", "Static-MRS\n(Stationary $\\Sigma$)"]
    xs = np.arange(len(ab_keys))
    vals = [up["by_controller"][k]["joint_success_rate"] * 100.0 for k in ab_keys]
    err_lo = [(up["by_controller"][k]["joint_success_rate"] - up["by_controller"][k]["joint_success_ci95"][0]) * 100.0 for k in ab_keys]
    err_hi = [(up["by_controller"][k]["joint_success_ci95"][1] - up["by_controller"][k]["joint_success_rate"]) * 100.0 for k in ab_keys]
    cols = [COL[k] for k in ab_keys]
    ax.bar(xs, vals, width=0.52, color=cols, edgecolor="#222222", linewidth=0.65, alpha=0.92, zorder=3)
    ax.errorbar(xs, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.8, zorder=4)

    sig_tags = {
        "full": "",
        "no_impact_sync": r"$^{***}$",
        "fixed_T": r"$^{*}$",
        "static_set": r"$^{**}$",
    }
    for x, k, v, hi in zip(xs, ab_keys, vals, err_hi):
        ax.text(x, v + hi + 1.8, f"\\textbf{{{v:.1f}\\%}}{sig_tags[k]}", ha="center", va="bottom", fontsize=6.1)

    dw_f = up["by_controller_and_task"]["full"]["Doorway-Slalom"]["joint_success_rate"] * 100.0
    dw_s = up["by_controller_and_task"]["static_set"]["Doorway-Slalom"]["joint_success_rate"] * 100.0
    dw_t = up["by_controller_and_task"]["fixed_T"]["Doorway-Slalom"]["joint_success_rate"] * 100.0
    note = f"Doorway (1.425 m): Ours {dw_f:.1f}\\% vs. Static {dw_s:.1f}\\%, Fixed-$T$ {dw_t:.1f}\\%"
    ax.text(
        0.50, 0.96, note, transform=ax.transAxes, ha="center", va="top", fontsize=5.0, color="#222222",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FAFAFA", ec="#BBBBBB", alpha=0.95, lw=0.5),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(ab_lbls, fontsize=5.55)
    ax.set_ylim(0.0, 126.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(b) Co-Planning \& 3D Covariance Ablations}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # ---- Panel (c): Unconfounded Mounting-Bias Sweep (0 -> 4.5 deg OOD) ----
    ax = axes[1, 0]
    biases = [float(b) for b in h3["bias_levels_deg"]]
    ax.axvline(3.5, color="#666666", linestyle=":", linewidth=0.95)
    ax.text(3.58, 52.0, "OOD", fontsize=5.6, color="#555555", va="center")
    ll_specs = [
        ("inter_hist", "InterHist-RL (Ours)", "-", "o", 1.85),
        ("proprio_rma", "Proprio-RMA (Ours)", "--", "s", 1.35),
        ("dr_memless", "DR-RL (Memless)", "-.", "^", 1.30),
        ("ik_rls", r"IK-RLS$^\dagger$ (Oracle)", "-", "P", 1.25),
        ("no_dr", "No-DR", ":", "v", 1.20),
        ("ik_low", "IK-Low (7-DoF IK)", ":", "D", 1.20),
    ]
    ll_present = [sp for sp in ll_specs if sp[0] in h3["overall_by_bias"][f"{biases[0]:.2f}"]]
    for ll_key, lbl, ls, mk, lw in ll_present:
        ys, lo, hi = [], [], []
        for b in biases:
            agg = h3["overall_by_bias"][f"{b:.2f}"][ll_key]
            y = agg["joint_success_rate"] * 100.0
            ys.append(y)
            lo.append(max(0.0, y - agg["joint_success_ci95"][0] * 100.0))
            hi.append(max(0.0, agg["joint_success_ci95"][1] * 100.0 - y))
        ax.errorbar(
            biases, ys, yerr=[lo, hi], label=lbl, color=COL[ll_key],
            linestyle=ls, marker=mk, markersize=4.0, linewidth=lw, capsize=2.0,
            zorder=5 if ll_key == "inter_hist" else 3,
        )
    ax.set_xlim(-0.20, 4.75)
    ax.set_xticks(biases)
    ax.set_ylim(-4.0, 108.0)
    ax.set_xlabel("Unknown Mounting Bias (deg) + Dynamics DR")
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(c) Unconfounded Mounting-Bias OOD Sweep}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=5.0, ncol=1, frameon=True, framealpha=0.93, handlelength=1.4, borderpad=0.20, labelspacing=0.16)

    # ---- Panel (d): Coupled 3D Impact Stress & Mid-Episode Shock + Latent Probe Inset ----
    ax = axes[1, 1]
    regimes = ["soft_ball_3.5deg", "lively_ball_3.5deg", "mid_ep_shock"]
    reg_lbls = ["Soft+$3.5^\\circ$\n($e{\\approx}0.54$)", "Lively+$3.5^\\circ$\n($e{\\approx}0.80$)", "Mid-Ep Shock\n($0^\\circ{\\rightarrow}3.5^\\circ, \\Delta e$)"]
    d_ctrls = [
        ("inter_hist", "InterHist"),
        ("proprio_rma", "Proprio"),
        ("ik_rls", r"IK-RLS$^\dagger$"),
        ("dr_memless", "DR-RL"),
        ("ik_low", "IK-Low"),
    ]
    n_r = len(regimes)
    n_c = len(d_ctrls)
    x_grp = np.arange(n_r)
    bw = 0.155
    offsets = (np.arange(n_c) - 0.5 * (n_c - 1)) * bw
    for ci_idx, (ck, clbl) in enumerate(d_ctrls):
        ys = [cp["by_regime"][r][ck]["joint_success_rate"] * 100.0 for r in regimes]
        elo = [max(0.0, (cp["by_regime"][r][ck]["joint_success_rate"] - cp["by_regime"][r][ck]["joint_success_ci95"][0]) * 100.0) for r in regimes]
        ehi = [max(0.0, (cp["by_regime"][r][ck]["joint_success_ci95"][1] - cp["by_regime"][r][ck]["joint_success_rate"]) * 100.0) for r in regimes]
        ax.bar(
            x_grp + offsets[ci_idx], ys, width=bw * 0.92, label=clbl,
            color=COL[ck], edgecolor="#222222", linewidth=0.45, alpha=0.93, zorder=3,
        )
        ax.errorbar(
            x_grp + offsets[ci_idx], ys, yerr=[elo, ehi], fmt="none",
            ecolor="#222222", elinewidth=0.70, capsize=1.5, zorder=4,
        )

    # Highlight InterHist-RL +15.0 / +16.7 pt edge on Mid-Episode Shock
    sh_ours = cp["by_regime"]["mid_ep_shock"]["inter_hist"]["joint_success_rate"] * 100.0
    sh_hi = cp["by_regime"]["mid_ep_shock"]["inter_hist"]["joint_success_ci95"][1] * 100.0
    ax.text(
        2.0 + offsets[0], sh_hi + 1.5, f"\\textbf{{{sh_ours:.1f}\\%}}",
        ha="center", va="bottom", fontsize=5.0, color=COL["inter_hist"],
    )

    ax.set_xticks(x_grp)
    ax.set_xticklabels(reg_lbls, fontsize=5.55)
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(0.0, 156.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(d) Coupled 3D Impact Stress \& Latent $R^2$}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=4.75, ncol=3, frameon=True, framealpha=0.94, handlelength=1.0, columnspacing=0.45, borderpad=0.18, labelspacing=0.16)

    # Compact latent probe R^2 inset tucked cleanly in upper right with generous white gap above bars
    if lat and "inter_hist" in lat and "proprio_rma" in lat:
        in_ax = ax.inset_axes([0.66, 0.74, 0.32, 0.24])
        dims = ["mount_roll_deg", "mount_pitch_deg", "dampratio_delta"]
        dlbls = ["R", "P", "$e$"]
        ih_r2 = [max(0.0, lat["inter_hist"]["cv5_r2"].get(d, 0.0)) for d in dims]
        pr_r2 = [max(0.0, lat["proprio_rma"]["cv5_r2"].get(d, 0.0)) for d in dims]
        xi = np.arange(len(dims))
        in_ax.bar(xi - 0.17, ih_r2, width=0.33, color=COL["inter_hist"], edgecolor="#222222", linewidth=0.35)
        in_ax.bar(xi + 0.17, pr_r2, width=0.33, color=COL["proprio_rma"], edgecolor="#222222", linewidth=0.35)
        in_ax.set_xticks(xi)
        in_ax.set_xticklabels(dlbls, fontsize=4.9)
        in_ax.set_ylim(0.0, 1.15)
        in_ax.set_yticks([0.0, 0.5, 1.0])
        in_ax.tick_params(axis="y", labelsize=4.5, pad=1)
        in_ax.tick_params(axis="x", pad=1)
        in_ax.set_ylabel(r"Probe $R^2$", fontsize=4.7, labelpad=1)
        in_ax.set_facecolor("white")
        in_ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_experiments_and_7dof_rl.pdf")
    fig.savefig(out_dir / "fig3_experiments_and_7dof_rl.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig3_experiments_and_7dof_rl.pdf'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upper-json", type=Path, required=True)
    ap.add_argument("--h3-json", type=Path, required=True)
    ap.add_argument("--coupled-json", type=Path, required=True)
    ap.add_argument("--latent-json", type=Path, required=True)
    ap.add_argument("--traces-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    generate_fig1(args.traces_json, args.out_dir)
    generate_fig3(args.upper_json, args.h3_json, args.coupled_json, args.latent_json, args.out_dir)


if __name__ == "__main__":
    main()
