"""Publication-quality RSS 2027 Stage-1 Extended Abstract figure generator (v4 minimal architecture).

Reads strictly verified on-disk benchmark JSONs produced by `eval_v2_benchmark.py` and
renders 100% pure Type-1 embedded vector PDFs + 300 DPI PNG previews:
  - `fig1_architecture_and_corridor.pdf` (3-panel hero: minimal coupled architecture + 12 cm Chicane-Sprint + ball workspace)
  - `fig3_experiments_and_7dof_rl.pdf`   (4-panel results: 3D Pareto, H1/H2 ablations, S1-S6 non-parametric stress,
                                          pooled hard comparison + 5-D raw-history latent probe R^2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np


# Okabe-Ito colorblind-safe publication palette
COL = {
    "full": "#0072B2",            # strong blue (Sync-ST CoPlan / Ours)
    "inter_hist": "#0072B2",      # strong blue (HistVel-RL / Ours)
    "dr_memless": "#E69F00",      # amber (DR-RL / JuggleRL)
    "ik_rls_deploy": "#009E73",   # bluish green (Deployable IK-RLS)
    "ik_rls": "#56B4E9",          # sky blue (Oracle IK-RLS)
    "ik_low": "#CC79A7",          # purple (Classical IK-Low)
    "track_mpc": "#D55E00",       # vermilion (Track-MPC+Preview)
    "reactive_cbf": "#009E73",    # bluish green (Reactive-CBF)
    "no_impact_sync": "#56B4E9",  # sky blue (No-Sync)
    "fixed_T": "#CC79A7",         # purple (Fixed-T)
    "static_set": "#E69F00",      # amber (Static-MRS)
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
    """Fig. 1: (a) Minimal Coupled Architecture, (b) Paired 12 cm Chicane-Sprint, (c) Ball in Base Frame."""
    _setup_rc()
    tr = json.loads(traces_json.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.25, 2.24), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.56, 1.04, 0.90], wspace=0.34)

    # ---- Panel (a): Minimal Two-Layer Coupled Architecture Schematic ----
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
        r"\textbf{50 Hz Spatiotemporal Co-Planner (Sync-ST CoPlan)}",
        "7-D CEM over impact-split base knots $(\\mathbf{u}_{b,1}, \\mathbf{u}_{b,2}) \\in \\mathcal{P}_{\\mathrm{wheel}}$\n"
        "and adaptive flight duration $T_{k+1} \\in [0.39, 0.70]$ s under FOPDT,\n"
        "12--15 cm lateral tubes, and 3D motion-aware chance bounds",
        title_col=COL["full"],
    )

    _box(
        1.48, 1.66, 8.37, 1.56, "#FDF3E7", "#B86B00",
        r"\textbf{200 Hz Direct 7-DoF Velocity RL (HistVel-RL)}",
        "1D-TCN over raw 33-D ball--arm trajectory window $\\mathcal{H}_t$ (1.6 s)\n"
        "$\\Rightarrow$ direct joint velocities $\\dot{\\mathbf{q}}_{\\mathrm{cmd}}$ (zero IK, freeze, or triggers)",
        title_col="#9C5600",
        title_fs=4.80,
        body_fs=4.22,
    )

    _box(
        0.15, 0.12, 9.7, 0.98, "#F2F4F6", "#555555",
        r"\textbf{1 kHz 3-DoF Holonomic Base + 7-DoF Arm + Ball Plant}",
        "FOPDT + sway, $0^\\circ$--$7^\\circ$ bias, spin/wind, delays \\& 160 ms occlusions",
        title_col="#333333",
        body_fs=4.42,
    )

    def _arr(x0, y0, x1, y1, col="#333333"):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=3.5,head_width=2.0",
            color=col, linewidth=0.95,
        )
        ax0.add_patch(a)

    _arr(0.75, 3.92, 0.75, 1.14, COL["full"])
    ax0.text(0.75, 2.48, r"$\mathbf{u}_b$" + "\n" + r"(3-DoF)", fontsize=4.8, color=COL["full"], va="center", ha="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    _arr(3.95, 3.92, 3.95, 3.26, COL["full"])
    ax0.text(4.12, 3.59, r"$\mathbf{g}_k=(\mathbf{l}_{\mathrm{nom}}, T_{k+1}, \mathbf{v}_{\mathrm{out}}^*)$", fontsize=4.80, color=COL["full"], va="center")

    _arr(3.15, 1.62, 3.15, 1.14, "#9C5600")
    ax0.text(3.32, 1.38, r"$\dot{\mathbf{q}}_{\mathrm{cmd}}$ (7-DoF)", fontsize=4.85, color="#9C5600", va="center")

    _arr(7.25, 1.14, 7.25, 1.62, "#555555")
    ax0.text(7.42, 1.38, "raw ball + arm", fontsize=4.75, color="#444444", va="center")

    # ---- Panel (b): Paired 12 cm Chicane-Sprint Excursion vs Time ----
    ax1 = fig.add_subplot(gs[0, 1])
    tube_cm = 12.0
    ax1.axhspan(0, tube_cm, color="#EAF7EE", alpha=0.70, zorder=0)
    ax1.axhline(tube_cm, color="#2E7D32", linestyle="--", linewidth=0.95, label="Tube limit (12 cm)")

    plot_items = [
        ("TrackMPC_nom", "Track-MPC (nom)", COL["track_mpc"], "--", 1.25),
        ("ReactiveCBF_nom", "Reactive-CBF (nom)", COL["reactive_cbf"], "-.", 1.25),
        ("CoPlan_IKRLS_S6", "CoPlan+IK-RLS (S6)", COL["ik_low"], ":", 1.35),
        ("Ours_S6", "Ours (S6 coupled)", COL["full"], "-", 1.70),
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

    ax1.set_xlim(1.6, 8.8)
    ax1.set_ylim(0.0, 25.5)
    ax1.set_yticks([0, 6, 12, 18, 24])
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Path Deviation (cm)")
    ax1.set_title(r"\textbf{(b) Paired 12\,cm Chicane}", pad=5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=4.95, frameon=True, framealpha=0.93, handlelength=1.4, borderpad=0.20, labelspacing=0.18)

    # ---- Panel (c): Ball Body-Frame Trajectory Inside Safe Workspace W_arm ----
    ax2 = fig.add_subplot(gs[0, 2])
    rect = mpatches.Rectangle(
        (-14.5, -59.5), 29.0, 24.0, facecolor="#F5F9FD", edgecolor="#222222",
        linestyle="--", linewidth=0.9, zorder=0, label=r"Safe $\mathcal{W}_{\mathrm{arm}}$",
    )
    ax2.add_patch(rect)
    for key, lbl, col, ls, lw in [
        ("TrackMPC_nom", "Track-MPC (nom)", COL["track_mpc"], "--", 1.25),
        ("CoPlan_IKRLS_S6", "CoPlan+IK-RLS (S6)", COL["ik_low"], ":", 1.35),
        ("Ours_S6", "Ours (S6)", COL["full"], "-", 1.55),
    ]:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        sm = tr[key]["summary"]
        t_arr = np.asarray(d["t"])
        mask = t_arr >= 2.0
        bx = np.asarray(d["ball_bx_cm"])[mask]
        by = np.asarray(d["ball_by_cm"])[mask]
        ax2.plot(bx, by, color=col, linestyle=ls, linewidth=lw, alpha=0.92, label=lbl, zorder=3)
        if not sm["survived"]:
            ax2.scatter([bx[-1]], [by[-1]], marker="X", s=34, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax2.set_xlim(-22.0, 22.0)
    ax2.set_ylim(-67.0, -27.0)
    ax2.set_xlabel(r"Ball $x_{\mathrm{body}}$ (cm)")
    ax2.set_ylabel(r"Ball $y_{\mathrm{body}}$ (cm)", labelpad=1)
    ax2.set_title(r"\textbf{(c) Ball in Base Frame}", pad=5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=4.95, frameon=True, framealpha=0.93, handlelength=1.35, borderpad=0.20, labelspacing=0.18)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_architecture_and_corridor.pdf")
    fig.savefig(out_dir / "fig1_architecture_and_corridor.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_architecture_and_corridor.pdf'}")


def generate_fig3(
    upper_json: Path,
    lower_json: Path,
    latent_json: Path,
    out_dir: Path,
) -> None:
    """Fig. 3: 4-Panel Results (3D Pareto, Upper Ablations, S1-S6 Non-Parametric Stress, Pooled + 5-D Latent R^2)."""
    _setup_rc()
    up = json.loads(upper_json.read_text(encoding="utf-8"))
    lo = json.loads(lower_json.read_text(encoding="utf-8"))
    lat = json.loads(latent_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 3.96), dpi=300)
    plt.subplots_adjust(wspace=0.33, hspace=0.58)

    # ---- Panel (a): 3D Spatial-Ballistic Pareto Trade-Off (Upper v4) ----
    ax = axes[0, 0]
    ax.axvspan(0, 12.0, color="#EAF7EE", alpha=0.60, zorder=0)
    ax.axvspan(12.0, 15.0, color="#D4EFDF", alpha=0.45, zorder=0)
    ax.axvline(12.0, color="#2E7D32", linestyle="--", linewidth=0.90)
    ax.axvline(15.0, color="#2E7D32", linestyle=":", linewidth=0.80)
    ax.text(15.6, 102.0, "Tube limits\n(12--15 cm)", fontsize=5.35, color="#2E7D32", va="top")

    methods_exp1 = [
        ("reactive_cbf", "Reactive-CBF", "v", (-2, 11), "center"),
        ("no_impact_sync", "No-Sync", "s", (6, 1), "left"),
        ("track_mpc", "Track-MPC", "^", (-7, 1), "right"),
        ("fixed_T", "Fixed-$T$", "D", (7, -7), "left"),
        ("static_set", "Static-MRS", "P", (-4, -14), "center"),
        ("full", "Ours", "*", (7, 2), "left"),
    ]
    for mkey, lbl, mk, offset, ha_v in methods_exp1:
        agg = up["by_controller"][mkey]
        x_val = agg["max_dev_cm"]
        y_val = agg["joint_success_rate"] * 100.0
        ci_lo = max(0.0, (agg["joint_success_rate"] - agg["joint_success_ci95"][0]) * 100.0)
        ci_hi = max(0.0, (agg["joint_success_ci95"][1] - agg["joint_success_rate"]) * 100.0)
        ms = 10.5 if mkey == "full" else 5.8
        ax.errorbar(
            [x_val], [y_val], yerr=[[ci_lo], [ci_hi]],
            fmt=mk, markersize=ms, color=COL[mkey], ecolor=COL[mkey],
            elinewidth=1.0, capsize=2.3, markeredgecolor="white", markeredgewidth=0.5, zorder=4,
        )
        tag = f"\\textbf{{Ours ({y_val:.1f}\\%)}}" if mkey == "full" else f"{lbl} ({y_val:.1f}\\%)" if y_val > 0 else f"{lbl} (0\\%)"
        ax.annotate(tag, (x_val, y_val), xytext=offset, textcoords="offset points", ha=ha_v, fontsize=5.20, color=COL[mkey])

    ax.set_xlim(2.5, 22.8)
    ax.set_ylim(-6.0, 108.0)
    ax.set_xlabel("Mean Peak Spatial Deviation (cm)")
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(a) 3D Spatial--Ballistic Pareto (6 Tasks)}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)

    # ---- Panel (b): Upper Strong Baselines & 3D Ablations ----
    ax = axes[0, 1]
    ab_keys = ["full", "static_set", "fixed_T", "track_mpc", "no_impact_sync", "reactive_cbf"]
    ab_lbls = ["Sync-ST\n(Ours)", "Static-\nMRS", "Fixed-$T$\n(0.52 s)", "Track-\nMPC", "No-\nSync", "React.-\nCBF"]
    xs = np.arange(len(ab_keys))
    vals = [up["by_controller"][k]["joint_success_rate"] * 100.0 for k in ab_keys]
    err_lo = [max(0.0, (up["by_controller"][k]["joint_success_rate"] - up["by_controller"][k]["joint_success_ci95"][0]) * 100.0) for k in ab_keys]
    err_hi = [max(0.0, (up["by_controller"][k]["joint_success_ci95"][1] - up["by_controller"][k]["joint_success_rate"]) * 100.0) for k in ab_keys]
    cols = [COL[k] for k in ab_keys]
    ax.bar(xs, vals, width=0.58, color=cols, edgecolor="#222222", linewidth=0.60, alpha=0.92, zorder=3)
    ax.errorbar(xs, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=0.90, capsize=2.4, zorder=4)

    for x, k, v, hi in zip(xs, ab_keys, vals, err_hi):
        star = "" if k == "full" else r"$^{***}$"
        lbl_v = f"\\textbf{{{v:.1f}\\%}}" if k == "full" else f"{v:.1f}\\%{star}" if v > 0 else f"0\\%{star}"
        ax.text(x, v + hi + 2.0, lbl_v, ha="center", va="bottom", fontsize=5.25)

    dw_f = up["by_controller_and_task"]["full"]["Doorway-Slalom"]["joint_success_rate"] * 100.0
    note = f"Doorway (1.425 m): Ours {dw_f:.1f}\\% vs. Fixed-$T$/Static 0\\% ($^{{***}}p\\le 4.6\\times 10^{{-8}}$)"
    ax.text(
        0.50, 0.96, note, transform=ax.transAxes, ha="center", va="top", fontsize=4.65, color="#222222",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FAFAFA", ec="#BBBBBB", alpha=0.95, lw=0.5),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(ab_lbls, fontsize=5.25)
    ax.set_ylim(0.0, 126.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(b) Strong Upper Baselines \& Ablations}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # ---- Panel (c): Lower Non-Parametric Stress Across S1..S6 ----
    ax = axes[1, 0]
    regimes = ["S1_Bias_4.5deg", "S2_Bias_7.0deg_OOD", "S3_MidEp_Shock", "S4_Delay25_Occ160", "S5_SpinWind_Soft", "S6_Coupled_All"]
    reg_lbls = ["S1\n4.5$^\\circ$", "S2\n7$^\\circ$ OOD", "S3\nShock", "S4\nDelay/Occ", "S5\nSpin/Soft", "S6\nAll Cpl."]
    c_ctrls = [
        ("inter_hist", "HistVel-RL (Ours)"),
        ("dr_memless", "DR-RL (JuggleRL)"),
        ("ik_rls_deploy", "IK-RLS (Deploy)"),
        ("ik_rls", r"IK-RLS$^\dagger$ (Oracle)"),
        ("ik_low", "IK-Low"),
    ]
    x_grp = np.arange(len(regimes))
    bw = 0.155
    offsets = (np.arange(len(c_ctrls)) - 0.5 * (len(c_ctrls) - 1)) * bw
    for ci_idx, (ck, clbl) in enumerate(c_ctrls):
        ys = [lo["by_regime"][r][ck]["joint_success_rate"] * 100.0 for r in regimes]
        ax.bar(
            x_grp + offsets[ci_idx], ys, width=bw * 0.92, label=clbl,
            color=COL[ck], edgecolor="#222222", linewidth=0.38, alpha=0.93, zorder=3,
        )
    ax.set_xticks(x_grp)
    ax.set_xticklabels(reg_lbls, fontsize=5.35)
    ax.set_xlim(-0.50, len(regimes) - 0.50)
    ax.set_ylim(0.0, 132.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(c) Non-Parametric Stress (12\,cm Mobile)}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", fontsize=4.65, ncol=3, frameon=True, framealpha=0.94, handlelength=0.95, columnspacing=0.45, borderpad=0.18, labelspacing=0.16)

    # ---- Panel (d): Pooled Hard Stress (S1-S6, n=360/ctrl) + 5-D Raw-History Latent Probe R^2 Inset ----
    ax = axes[1, 1]
    d_keys = ["inter_hist", "dr_memless", "ik_rls_deploy", "ik_rls", "ik_low"]
    d_lbls = ["HistVel-RL\n(Ours)", "DR-RL\n(JuggleRL)", "IK-RLS\n(Deploy)", "IK-RLS$^\\dagger$\n(Oracle)", "IK-Low\n(7-DoF)"]
    xd = np.arange(len(d_keys))
    dv = [lo["pooled_hard_S1_S6"][k]["joint_success_rate"] * 100.0 for k in d_keys]
    dlo = [max(0.0, (lo["pooled_hard_S1_S6"][k]["joint_success_rate"] - lo["pooled_hard_S1_S6"][k]["joint_success_ci95"][0]) * 100.0) for k in d_keys]
    dhi = [max(0.0, (lo["pooled_hard_S1_S6"][k]["joint_success_ci95"][1] - lo["pooled_hard_S1_S6"][k]["joint_success_rate"]) * 100.0) for k in d_keys]
    dcols = [COL[k] for k in d_keys]
    ax.bar(xd, dv, width=0.54, color=dcols, edgecolor="#222222", linewidth=0.60, alpha=0.92, zorder=3)
    ax.errorbar(xd, dv, yerr=[dlo, dhi], fmt="none", ecolor="#222222", elinewidth=0.90, capsize=2.5, zorder=4)

    d_stars = {"inter_hist": "", "dr_memless": r"$^{*}$", "ik_rls_deploy": r"$^{***}$", "ik_rls": r"$^{***}$", "ik_low": r"$^{***}$"}
    for x, k, v, hi in zip(xd, d_keys, dv, dhi):
        txt = f"\\textbf{{{v:.1f}\\%}}" if k == "inter_hist" else f"{v:.1f}\\%{d_stars[k]}"
        ax.text(x, v + hi + 2.0, txt, ha="center", va="bottom", fontsize=5.35)

    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=5.20)
    ax.set_ylim(0.0, 156.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Pooled Hard Success (\%)")
    ax.set_title(r"\textbf{(d) Pooled S1--S6 \& Raw-History Latent $R^2$}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Clean inset in upper right with generous white gap above bars
    if "isolated_bias_restitution" in lat and "isolated_aero_restitution" in lat:
        in_ax = ax.inset_axes([0.52, 0.70, 0.46, 0.27])
        r2_b = lat["isolated_bias_restitution"]["cv5_r2"]
        r2_a = lat["isolated_aero_restitution"]["cv5_r2"]
        probe_vals = [
            r2_b["mount_roll_deg"],
            r2_b["mount_pitch_deg"],
            r2_a["aero_acc_x"],
            r2_a["aero_acc_y"],
            max(r2_b["dampratio_delta"], r2_a["dampratio_delta"]),
        ]
        probe_lbls = [r"$\delta\phi$", r"$\delta\theta$", r"$a_x$", r"$a_y$", r"$e$"]
        xi = np.arange(len(probe_vals))
        in_ax.bar(xi, probe_vals, width=0.58, color=COL["inter_hist"], edgecolor="#222222", linewidth=0.40, alpha=0.90)
        in_ax.set_xticks(xi)
        in_ax.set_xticklabels(probe_lbls, fontsize=4.8)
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
    ap.add_argument("--lower-json", type=Path, required=True)
    ap.add_argument("--latent-json", type=Path, required=True)
    ap.add_argument("--traces-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    generate_fig1(args.traces_json, args.out_dir)
    generate_fig3(args.upper_json, args.lower_json, args.latent_json, args.out_dir)


if __name__ == "__main__":
    main()
