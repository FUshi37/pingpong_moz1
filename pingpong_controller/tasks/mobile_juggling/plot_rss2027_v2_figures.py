"""Publication-quality RSS 2027 Stage-1 Extended Abstract figure generator (v2 architecture).

Reads strictly verified on-disk benchmark JSONs produced by `eval_v2_benchmark.py` and
renders 100% pure Type-1 embedded vector PDFs + 300 DPI PNG previews:
  - `fig1_architecture_and_corridor.pdf` (3-panel hero: 2-layer architecture + paired reversal + ball workspace)
  - `fig3_experiments_and_7dof_rl.pdf`   (4-panel results: Pareto, H1/H2 ablations, H3 bias sweep, adaptation + latent R^2 inset)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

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
    "ik_rls": "#009E73",            # bluish green (Classical IK-RLS)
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
    """Fig. 1: (a) Two-Layer Coupled Architecture, (b) Paired Narrow-Reversal, (c) Ball in Base Frame."""
    _setup_rc()
    tr = json.loads(traces_json.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.25, 2.22), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.54, 1.04, 0.90], wspace=0.34)

    # ---- Panel (a): Two-Layer Coupled Architecture Schematic ----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(0.0, 6.25)
    ax0.axis("off")
    ax0.set_title(r"\textbf{(a) Coupled Planning--Control Architecture}", pad=5)

    def _box(x, y, w, h, fc, ec, title, body, title_col="#111111", title_fs=5.30, body_fs=4.60):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.05,
        )
        ax0.add_patch(p)
        ax0.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_col)
        ax0.text(x + w / 2, y + h / 2 - 0.17, body, ha="center", va="center", fontsize=body_fs, color="#222222", linespacing=1.22)

    _box(
        0.15, 3.96, 9.7, 2.02, "#EAF3FA", COL["full"],
        r"\textbf{50 Hz Impact-Synchronized Co-Planner (CoPlan-Cov)}",
        "Jointly optimizes pre/post-hit base knots $(\\mathbf{u}_{b,1}, \\mathbf{u}_{b,2}) \\in \\mathcal{P}_{\\mathrm{wheel}}$\n"
        "and next bounce $\\mathbf{g}_k = (\\mathbf{p}_{k+1}^{\\mathrm{body}}, T_{k+1})$ under FOPDT, spatial tube,\n"
        "and hybrid Jacobian chance set $\\Sigma_{k+1}(\\mathbf{a}_b, T_{k+1})$",
        title_col=COL["full"],
    )

    _box(
        1.48, 1.66, 8.37, 1.56, "#FDF3E7", "#B86B00",
        r"\textbf{200 Hz Direct 7-DoF Joint-Velocity RL (InterHist-RL)}",
        "1D-TCN encodes continuous ball--arm history $\\mathcal{H}_t$ (no trigger)\n"
        "$\\Rightarrow$ direct joint velocities $\\dot{\\mathbf{q}}_{\\mathrm{cmd}}$ (zero online IK or freeze)",
        title_col="#9C5600",
        title_fs=4.85,
        body_fs=4.25,
    )

    _box(
        0.15, 0.12, 9.7, 0.98, "#F2F4F6", "#555555",
        r"\textbf{1 kHz 3-DoF Holonomic Base + 7-DoF Arm + Ball Plant}",
        "Calibrated FOPDT + chassis sway, $0^\\circ$--$3.5^\\circ$ mounting bias, 90 Hz ball",
        title_col="#333333",
        body_fs=4.55,
    )

    def _arr(x0, y0, x1, y1, col="#333333"):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=3.5,head_width=2.0",
            color=col, linewidth=0.95,
        )
        ax0.add_patch(a)

    # Clean dedicated left lane for base velocity u_b (never crosses orange RL box!)
    _arr(0.75, 3.92, 0.75, 1.14, COL["full"])
    ax0.text(0.75, 2.48, r"$\mathbf{u}_b$" + "\n" + r"(3-DoF)", fontsize=4.8, color=COL["full"], va="center", ha="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    # Upper -> Lower target g_k
    _arr(3.95, 3.92, 3.95, 3.26, COL["full"])
    ax0.text(4.12, 3.59, r"$\mathbf{g}_k=(\mathbf{p}_{k+1}^{\mathrm{body}}, T_{k+1}, \mathbf{v}_{\mathrm{out}}^*)$", fontsize=4.85, color=COL["full"], va="center")

    # Lower -> Plant direct 7-DoF joint velocity
    _arr(3.15, 1.62, 3.15, 1.14, "#9C5600")
    ax0.text(3.32, 1.38, r"$\dot{\mathbf{q}}_{\mathrm{cmd}}$ (7-DoF)", fontsize=4.9, color="#9C5600", va="center")

    # Plant -> Lower continuous sensor feedback
    _arr(7.25, 1.14, 7.25, 1.62, "#555555")
    ax0.text(7.42, 1.38, "ball + proprio", fontsize=4.75, color="#444444", va="center")

    # ---- Panel (b): Paired Narrow-Reversal Spatial Excursion vs Time ----
    ax1 = fig.add_subplot(gs[0, 1])
    tube_cm = 22.0
    ax1.axhspan(0, tube_cm, color="#EAF7EE", alpha=0.65, zorder=0)
    ax1.axhline(tube_cm, color="#2E7D32", linestyle="--", linewidth=0.95, label="Spatial limit (22 cm)")

    plot_items = [
        ("BasePriority_nom", "Base-Priority", COL["base_priority"], "--", 1.25),
        ("BallChasing_nom", "Ball-Chasing", COL["ball_chasing"], "-.", 1.25),
        ("CoPlan_IKLow_bias", r"CoPlan+IK ($3^\circ$)", COL["dr_memless"], ":", 1.35),
        ("CoPlan_InterHist_bias", r"Ours ($3^\circ$ bias)", COL["full"], "-", 1.70),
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

    ax1.set_xlim(1.8, 7.6)
    ax1.set_ylim(0.0, 36.0)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Path Deviation (cm)")
    ax1.set_title(r"\textbf{(b) Paired Reversal Excursion}", pad=5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=5.5, frameon=True, framealpha=0.92, handlelength=1.5, borderpad=0.22, labelspacing=0.20)

    # ---- Panel (c): Ball Body-Frame Trajectory Inside Safe Workspace W_arm ----
    ax2 = fig.add_subplot(gs[0, 2])
    rect = mpatches.Rectangle(
        (-14.5, -59.5), 29.0, 24.0, facecolor="#F5F9FD", edgecolor="#222222",
        linestyle="--", linewidth=0.9, zorder=0, label=r"Safe $\mathcal{W}_{\mathrm{arm}}$",
    )
    ax2.add_patch(rect)
    for key, lbl, col, ls, lw in [
        ("BasePriority_nom", "Base-Priority", COL["base_priority"], "--", 1.25),
        ("CoPlan_IKLow_bias", r"CoPlan+IK ($3^\circ$)", COL["dr_memless"], ":", 1.35),
        ("CoPlan_InterHist_bias", r"Ours ($3^\circ$)", COL["full"], "-", 1.55),
    ]:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        sm = tr[key]["summary"]
        t_arr = np.asarray(d["t"])
        mask = t_arr >= 2.0
        bx = np.asarray(d["ball_bx_cm"])[mask]
        by = np.asarray(d["ball_by_cm"])[mask]
        ax2.plot(bx, by, color=col, linestyle=ls, linewidth=lw, alpha=0.9, label=lbl, zorder=3)
        if not sm["survived"]:
            ax2.scatter([bx[-1]], [by[-1]], marker="X", s=34, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax2.set_xlim(-21.0, 21.0)
    ax2.set_ylim(-66.0, -28.0)
    ax2.set_xlabel(r"Ball $x_{\mathrm{body}}$ (cm)")
    ax2.set_ylabel(r"Ball $y_{\mathrm{body}}$ (cm)", labelpad=1)
    ax2.set_title(r"\textbf{(c) Ball in Base Frame}", pad=5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=5.5, frameon=True, framealpha=0.92, handlelength=1.4, borderpad=0.22, labelspacing=0.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_architecture_and_corridor.pdf")
    fig.savefig(out_dir / "fig1_architecture_and_corridor.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_architecture_and_corridor.pdf'}")


def generate_fig3(upper_json: Path, h3_json: Path, latent_json: Path, out_dir: Path) -> None:
    """Fig. 3: 4-Panel Results (Pareto, H1/H2 Ablations, H3 Bias Sweep, Online Adaptation + Latent R^2)."""
    _setup_rc()
    up = json.loads(upper_json.read_text(encoding="utf-8"))
    h3 = json.loads(h3_json.read_text(encoding="utf-8"))
    lat = json.loads(latent_json.read_text(encoding="utf-8")) if latent_json.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 3.85), dpi=300)
    plt.subplots_adjust(wspace=0.33, hspace=0.55)

    # ---- Panel (a): Spatial-Ballistic Pareto Trade-Off ----
    ax = axes[0, 0]
    ax.axvspan(0, 22.0, color="#EAF7EE", alpha=0.55, zorder=0)
    ax.axvline(22.0, color="#2E7D32", linestyle="--", linewidth=0.95)
    ax.text(23.5, 98.0, "Spatial\nlimit (22 cm)", fontsize=5.8, color="#2E7D32", va="top")

    methods_exp1 = [
        ("decoupled", "Decoupled", "s", (4, 6), "left"),
        ("base_priority", "Base-Priority", "^", (0, 12), "center"),
        ("ball_chasing", "Ball-Chasing", "v", (4, 9), "right"),
        ("clamped_reactive", "Clamped-React.", "P", (2, 16), "left"),
        ("full", "Ours", "*", (0, -16), "center"),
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
        tag = f"\\textbf{{Ours ({y_val:.1f}\\%)}}" if mkey == "full" else f"{lbl} ({y_val:.0f}\\%)"
        ax.annotate(tag, (x_val, y_val), xytext=offset, textcoords="offset points", ha=ha_v, fontsize=5.6, color=COL[mkey])

    ax.set_xlim(0.0, 62.0)
    ax.set_ylim(-6.0, 108.0)
    ax.set_xlabel("Mean Peak Spatial Deviation (cm)")
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(a) Spatial--Ballistic Pareto Trade-Off}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)

    # ---- Panel (b): H1 & H2 Ablations + Emergent Flight-Time Shortening ----
    ax = axes[0, 1]
    ab_keys = ["full", "no_impact_sync", "fixed_T", "static_set"]
    ab_lbls = ["CoPlan-Cov\n(Full)", "No-Sync\n($\\mathbf{u}_{b,1}=\\mathbf{u}_{b,2}$)", "Fixed-$T$\n($T=0.52$ s)", "Static-MRS\n(Stationary $\\Sigma$)"]
    xs = np.arange(len(ab_keys))
    vals = [up["by_controller"][k]["joint_success_rate"] * 100.0 for k in ab_keys]
    err_lo = [(up["by_controller"][k]["joint_success_rate"] - up["by_controller"][k]["joint_success_ci95"][0]) * 100.0 for k in ab_keys]
    err_hi = [(up["by_controller"][k]["joint_success_ci95"][1] - up["by_controller"][k]["joint_success_rate"]) * 100.0 for k in ab_keys]
    cols = [COL[k] for k in ab_keys]
    ax.bar(xs, vals, width=0.52, color=cols, edgecolor="#222222", linewidth=0.65, alpha=0.92, zorder=3)
    ax.errorbar(xs, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.8, zorder=4)
    for x, v, hi in zip(xs, vals, err_hi):
        ax.text(x, v + hi + 2.0, f"\\textbf{{{v:.1f}\\%}}", ha="center", va="bottom", fontsize=6.3)
    f_agg = up["by_controller"]["full"]
    s_agg = up["by_controller"]["static_set"]
    if f_agg.get("T_low_accel_s") and f_agg.get("T_high_accel_s") and s_agg.get("T_high_accel_s"):
        note = (
            f"High-accel $T_{{k+1}}$: Ours {f_agg['T_low_accel_s']:.2f}$\\rightarrow${f_agg['T_high_accel_s']:.2f} s "
            f"vs. Static-MRS {s_agg['T_low_accel_s']:.2f}$\\rightarrow${s_agg['T_high_accel_s']:.2f} s"
        )
        ax.text(
            0.50, 0.96, note, transform=ax.transAxes, ha="center", va="top", fontsize=5.15, color="#222222",
            bbox=dict(boxstyle="round,pad=0.20", fc="#FAFAFA", ec="#BBBBBB", alpha=0.95, lw=0.5),
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(ab_lbls, fontsize=5.7)
    ax.set_ylim(0.0, 126.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(b) Co-Planning \& Covariance Ablations}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # ---- Panel (c): Unconfounded Mounting-Bias Sweep (0 -> 3.5 deg OOD) ----
    ax = axes[1, 0]
    biases = [float(b) for b in h3["bias_levels_deg"]]
    ax.axvline(3.2, color="#666666", linestyle=":", linewidth=0.95)
    ax.text(3.24, 6.0, "OOD", fontsize=5.8, color="#555555", va="bottom")
    ll_specs = [
        ("inter_hist", "InterHist-RL (Ours)", "-", "o", 1.85),
        ("proprio_rma", "Proprio-RMA", "--", "s", 1.35),
        ("dr_memless", "DR-RL (Memless)", "-.", "^", 1.30),
        ("ik_rls", "IK-RLS (Online ID)", "-", "P", 1.25),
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
            lo.append(y - agg["joint_success_ci95"][0] * 100.0)
            hi.append(agg["joint_success_ci95"][1] * 100.0 - y)
        ax.errorbar(
            biases, ys, yerr=[lo, hi], label=lbl, color=COL[ll_key],
            linestyle=ls, marker=mk, markersize=4.2, linewidth=lw, capsize=2.0,
            zorder=5 if ll_key == "inter_hist" else 3,
        )
    ax.set_xlim(-0.15, 3.72)
    ax.set_xticks(biases)
    ax.set_ylim(-2.0, 108.0)
    ax.set_xlabel("Unknown Mounting Bias (deg) + Dynamics DR")
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(c) Unconfounded Mounting-Bias Sweep}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=5.2, ncol=2, frameon=True, framealpha=0.93, handlelength=1.4, columnspacing=0.6, borderpad=0.22, labelspacing=0.18)

    # ---- Panel (d): Bounce-by-Bounce Adaptation + Latent R^2 Inset ----
    ax = axes[1, 1]
    b_key_show = "3.00" if "3.00" in h3["overall_by_bias"] else f"{biases[-1]:.2f}"
    b_idx = np.arange(1, 9)
    d_specs = [
        ("inter_hist", "InterHist-RL (Ours)", "-", "o", 1.80),
        ("proprio_rma", "Proprio-RMA", "--", "s", 1.30),
        ("dr_memless", "DR-RL (Memless)", "-.", "^", 1.25),
        ("ik_low", "IK-Low (7-DoF IK)", ":", "D", 1.25),
    ]
    for ll_key, lbl, ls, mk, lw in d_specs:
        agg_b = h3["overall_by_bias"][b_key_show][ll_key]
        curve = agg_b["bounce_err_cm_by_idx"][:8]
        xs_v = [i + 1 for i, v in enumerate(curve) if v is not None]
        ys_v = [v for v in curve if v is not None]
        if xs_v:
            ax.plot(xs_v, ys_v, label=lbl, color=COL[ll_key], linestyle=ls, marker=mk, markersize=4.0, linewidth=lw)
    ax.set_xlim(0.7, 8.3)
    ax.set_xticks(b_idx)
    ax.set_ylim(0.0, 26.5)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Bounce Index $k$")
    ax.set_ylabel("Mean Landing Error (cm)")
    ax.set_title(f"\\textbf{{(d) Online Adaptation ({float(b_key_show):.1f}$^\\circ$) \\& Latent Probe}}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=4.95, frameon=True, framealpha=0.94, handlelength=1.3, borderpad=0.18, labelspacing=0.16)

    # Inset: 5-fold CV ridge R^2 decoding mounting roll/pitch & restitution from 1D-TCN latent
    if lat and "inter_hist" in lat and "proprio_rma" in lat:
        in_ax = ax.inset_axes([0.55, 0.62, 0.42, 0.34])
        dims = ["mount_roll_deg", "mount_pitch_deg", "dampratio_delta"]
        dlbls = ["Roll", "Pitch", "$e$"]
        ih_r2 = [max(0.0, lat["inter_hist"]["cv5_r2"].get(d, 0.0)) for d in dims]
        pr_r2 = [max(0.0, lat["proprio_rma"]["cv5_r2"].get(d, 0.0)) for d in dims]
        xi = np.arange(len(dims))
        in_ax.bar(xi - 0.17, ih_r2, width=0.33, color=COL["inter_hist"], edgecolor="#222222", linewidth=0.35, label="InterHist")
        in_ax.bar(xi + 0.17, pr_r2, width=0.33, color=COL["proprio_rma"], edgecolor="#222222", linewidth=0.35, label="Proprio")
        in_ax.set_xticks(xi)
        in_ax.set_xticklabels(dlbls, fontsize=5.1)
        in_ax.set_ylim(0.0, 1.12)
        in_ax.set_yticks([0.0, 0.5, 1.0])
        in_ax.tick_params(axis="y", labelsize=4.8)
        in_ax.set_ylabel(r"Probe $R^2$", fontsize=5.1, labelpad=1)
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
    ap.add_argument("--latent-json", type=Path, required=True)
    ap.add_argument("--traces-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    generate_fig1(args.traces_json, args.out_dir)
    generate_fig3(args.upper_json, args.h3_json, args.latent_json, args.out_dir)


if __name__ == "__main__":
    main()
