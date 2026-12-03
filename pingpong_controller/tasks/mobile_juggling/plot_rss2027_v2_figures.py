"""Publication-quality RSS 2027 Stage-1 Extended Abstract figure generator (v5 BiSync-CoPlan).

Reads strictly verified on-disk benchmark JSONs produced by `eval_v2_benchmark.py` and
renders 100% pure Type-1 embedded vector PDFs + 300 DPI PNG previews:
  - `fig1_architecture_and_corridor.pdf` (3-panel hero: bidirectional closed-loop architecture +
                                          paired 12 cm Chicane-Sprint + ball workspace)
  - `fig3_experiments_and_7dof_rl.pdf`   (4-panel results: 3D perturbed Pareto, 7-planner ablations,
                                          S1-S6 non-parametric stress across 6 controllers,
                                          pooled S1-S6 hard comparison + simultaneous 5-D coupled decoder R^2)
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
    "full_bidir": "#0072B2",          # strong blue (BiSync-CoPlan / Ours)
    "inter_hist_bidir": "#0072B2",    # strong blue (BiSync + HistVel-RL / Ours)
    "full": "#56B4E9",                # sky blue (One-Way Sync-ST ablation)
    "inter_hist_oneway": "#56B4E9",   # sky blue (One-Way + HistVel-RL ablation)
    "dr_memless": "#E69F00",          # amber (DR-RL / JuggleRL)
    "ik_rls_deploy": "#009E73",       # bluish green (Deployable IK-RLS)
    "ik_rls": "#CC79A7",              # reddish purple (Oracle IK-RLS)
    "ik_low": "#888888",              # neutral gray (Classical IK-Low)
    "track_mpc": "#D55E00",           # vermilion (Track-MPC+Preview)
    "reactive_cbf": "#009E73",        # bluish green (Reactive-CBF)
    "no_impact_sync": "#888888",      # neutral gray (No-Sync)
    "fixed_T": "#CC79A7",             # reddish purple (Fixed-T)
    "static_set": "#E69F00",          # amber (Static-MRS)
    "upward": "#C62828",              # crisp crimson accent for upward physics feedback arrow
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


def _p_stars(p: float) -> str:
    if p < 1e-3:
        return r"$^{***}$"
    if p < 1e-2:
        return r"$^{**}$"
    if p < 5e-2:
        return r"$^{*}$"
    return ""


def generate_fig1(traces_json: Path, out_dir: Path) -> None:
    """Fig. 1: (a) Bidirectional Closed-Loop Architecture, (b) Paired 12 cm Chicane-Sprint, (c) Ball in Base Frame."""
    _setup_rc()
    tr = json.loads(traces_json.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.25, 2.30), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.62, 1.02, 0.88], wspace=0.33)

    # ---- Panel (a): Bidirectional Closed-Loop Architecture Schematic ----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(0.0, 6.45)
    ax0.axis("off")
    ax0.set_title(r"\textbf{(a) Bidirectional Closed-Loop Architecture}", pad=5)

    def _box(x, y, w, h, fc, ec, title, body, title_col="#111111", title_fs=4.95, body_fs=4.22):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.09,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.05,
        )
        ax0.add_patch(p)
        ax0.text(x + w / 2, y + h - 0.11, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_col)
        ax0.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center", fontsize=body_fs, color="#222222", linespacing=1.20)

    _box(
        0.14, 4.18, 9.72, 2.02, "#EAF3FA", COL["full_bidir"],
        r"\textbf{50 Hz Bidirectional Co-Planner (BiSync-CoPlan)}",
        "Impact-split knots $(\\mathbf{u}_{b,1}, \\mathbf{u}_{b,2}) \\in \\mathcal{P}_{\\mathrm{wheel}}$ \\& $T_{k+1}$ (Prop. 1)\n"
        "Curved ballistics $\\ddot{\\mathbf{p}}(\\hat{\\mathbf{a}}_{\\mathrm{aero}})$ \\& restitution-aware impact\n"
        "3D motion- \\& disturbance-aware viability $\\mathcal{V}_{3\\mathrm{D}}(\\mathbf{a}_b, T_{k+1}, \\hat{\\boldsymbol{\\theta}}_t)$",
        title_col=COL["full_bidir"],
        title_fs=4.92,
        body_fs=4.15,
    )

    _box(
        1.42, 1.66, 8.44, 1.64, "#FDF3E7", "#B86B00",
        r"\textbf{200 Hz Direct Velocity RL + Linear Physics Decoder}",
        "1D-TCN $f_\\phi(\\mathcal{H}_t)\\!\\to\\!\\hat{\\mathbf{z}}_t\\!\\to\\!\\dot{\\mathbf{q}}_{\\mathrm{cmd}}$ (zero IK, freezes, or triggers)\n"
        "Rank-4 coupled head $\\hat{\\boldsymbol{\\theta}}_t = g_\\omega(\\hat{\\mathbf{z}}_t) = (\\delta\\hat{\\mathbf{n}}, \\hat{\\mathbf{a}}_{\\mathrm{aero}}, \\hat{e})$ (Prop. 2)",
        title_col="#9C5600",
        title_fs=4.68,
        body_fs=4.08,
    )

    _box(
        0.14, 0.12, 9.72, 0.96, "#F2F4F6", "#555555",
        r"\textbf{1 kHz 3-DoF Holonomic Base + 7-DoF Arm + Ball Plant}",
        "FOPDT + sway, $0^\\circ$--$7^\\circ$ bias, spin/wind, soft rubber, 160 ms occlusions",
        title_col="#333333",
        title_fs=4.80,
        body_fs=4.15,
    )

    def _arr(x0, y0, x1, y1, col="#333333", lw=0.95):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=3.5,head_width=2.0",
            color=col, linewidth=lw,
        )
        ax0.add_patch(a)

    # Downward base velocity u_b
    _arr(0.70, 4.14, 0.70, 1.12, COL["full_bidir"], lw=1.00)
    ax0.text(0.70, 2.52, r"$\mathbf{u}_b$" + "\n" + r"(3-DoF)", fontsize=4.55, color=COL["full_bidir"], va="center", ha="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))

    # Downward target g_k
    _arr(2.05, 4.14, 2.05, 3.34, COL["full_bidir"], lw=1.00)
    ax0.text(2.18, 3.74, r"$\mathbf{g}_k=(\mathbf{l}_{\mathrm{nom}}, T_{k+1}, \mathbf{v}_{\mathrm{out}}^*)$", fontsize=4.45, color=COL["full_bidir"], va="center", ha="left")

    # Prominent UPWARD latent physics feedback channel theta_hat (Route 1!)
    _arr(6.40, 3.34, 6.40, 4.14, COL["upward"], lw=1.25)
    ax0.text(6.54, 3.74, r"\textbf{$\hat{\boldsymbol{\theta}}_t = g_\omega(\hat{\mathbf{z}}_t)$ (50 Hz)}", fontsize=4.45, color=COL["upward"], va="center", ha="left")

    # Arm command & raw sensor stream
    _arr(2.85, 1.62, 2.85, 1.12, "#9C5600", lw=0.95)
    ax0.text(3.00, 1.37, r"$\dot{\mathbf{q}}_{\mathrm{cmd}}$ (7-DoF)", fontsize=4.55, color="#9C5600", va="center")

    _arr(6.95, 1.12, 6.95, 1.62, "#555555", lw=0.95)
    ax0.text(7.10, 1.37, "raw ball + arm", fontsize=4.50, color="#444444", va="center")

    # ---- Panel (b): Paired 12 cm Chicane-Sprint Excursion vs Time ----
    ax1 = fig.add_subplot(gs[0, 1])
    tube_cm = 12.0
    ax1.axhspan(0, tube_cm, color="#EAF7EE", alpha=0.70, zorder=0)
    ax1.axhline(tube_cm, color="#2E7D32", linestyle="--", linewidth=0.90, label="Tube limit (12 cm)")

    plot_items = [
        ("TrackMPC_nom", "Track-MPC (nom)", COL["track_mpc"], "--", 1.15),
        ("ReactiveCBF_nom", "Reactive-CBF (nom)", COL["reactive_cbf"], "-.", 1.15),
        ("CoPlan_IKRLS_S6", "One-Way+IK-RLS (S6)", COL["ik_rls"], ":", 1.30),
        ("OneWay_S6", "One-Way Sync-ST (S6)", COL["full"], "--", 1.25),
        ("BiSync_S6", "BiSync (Ours, S6)", COL["full_bidir"], "-", 1.70),
    ]
    for key, lbl, col, ls, lw in plot_items:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        sm = tr[key]["summary"]
        t_arr = np.asarray(d["t"])
        dev = np.asarray(d["dev_cm"])
        ax1.plot(t_arr, dev, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3 if key != "BiSync_S6" else 4)
        if not sm["survived"] and sm["drop_time_s"] is not None:
            ax1.scatter([t_arr[-1]], [dev[-1]], marker="X", s=30, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax1.set_xlim(0.8, 8.8)
    ax1.set_ylim(0.0, 44.5)
    ax1.set_yticks([0, 12, 24, 36])
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Path Deviation (cm)")
    ax1.set_title(r"\textbf{(b) Paired 12\,cm Chicane}", pad=5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=4.55, frameon=True, framealpha=0.93, handlelength=1.35, borderpad=0.18, labelspacing=0.16)

    # ---- Panel (c): Ball Body-Frame Trajectory Inside Safe Workspace W_arm ----
    ax2 = fig.add_subplot(gs[0, 2])
    rect = mpatches.Rectangle(
        (-14.5, -59.5), 29.0, 24.0, facecolor="#F5F9FD", edgecolor="#222222",
        linestyle="--", linewidth=0.85, zorder=0, label=r"Safe $\mathcal{W}_{\mathrm{arm}}$",
    )
    ax2.add_patch(rect)
    for key, lbl, col, ls, lw in [
        ("TrackMPC_nom", "Track-MPC (nom)", COL["track_mpc"], "--", 1.15),
        ("CoPlan_IKRLS_S6", "IK-RLS (S6)", COL["ik_rls"], ":", 1.30),
        ("OneWay_S6", "One-Way (S6)", COL["full"], "--", 1.25),
        ("BiSync_S6", "BiSync (S6)", COL["full_bidir"], "-", 1.60),
    ]:
        if key not in tr:
            continue
        d = tr[key]["trace"]
        sm = tr[key]["summary"]
        t_arr = np.asarray(d["t"])
        mask = (t_arr >= 2.0) if np.any(t_arr >= 2.0) else (t_arr >= 0.0)
        bx = np.asarray(d["ball_bx_cm"])[mask]
        by = np.asarray(d["ball_by_cm"])[mask]
        ax2.plot(bx, by, color=col, linestyle=ls, linewidth=lw, alpha=0.92, label=lbl, zorder=3 if key != "BiSync_S6" else 4)
        if not sm["survived"] and len(bx) > 0:
            ax2.scatter([bx[-1]], [by[-1]], marker="X", s=30, color=col, edgecolor="white", linewidth=0.5, zorder=5)

    ax2.set_xlim(-22.0, 22.0)
    ax2.set_ylim(-67.0, -25.0)
    ax2.set_xlabel(r"Ball $x_{\mathrm{body}}$ (cm)")
    ax2.set_ylabel(r"Ball $y_{\mathrm{body}}$ (cm)", labelpad=1)
    ax2.set_title(r"\textbf{(c) Ball in Base Frame}", pad=5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=4.55, frameon=True, framealpha=0.93, handlelength=1.25, borderpad=0.18, labelspacing=0.16)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig1_architecture_and_corridor.pdf")
    fig.savefig(out_dir / "fig1_architecture_and_corridor.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_architecture_and_corridor.pdf'}")


def generate_fig3(
    upper_json: Path,
    lower_json: Path,
    coupled_id_json: Path,
    out_dir: Path,
) -> None:
    """Fig. 3: 4-Panel v5 Results (3D Pareto, Upper Ablations, S1-S6 Stress, Pooled Hard + 5-D Coupled Decoder R^2)."""
    _setup_rc()
    up = json.loads(upper_json.read_text(encoding="utf-8"))
    lo = json.loads(lower_json.read_text(encoding="utf-8"))
    cid = json.loads(coupled_id_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.02), dpi=300)
    plt.subplots_adjust(wspace=0.33, hspace=0.58)

    # ---- Panel (a): 3D Perturbed Spatial-Ballistic Pareto Trade-Off (Upper v5) ----
    ax = axes[0, 0]
    ax.axvspan(0, 12.0, color="#EAF7EE", alpha=0.60, zorder=0)
    ax.axvspan(12.0, 15.0, color="#D4EFDF", alpha=0.45, zorder=0)
    ax.axvline(12.0, color="#2E7D32", linestyle="--", linewidth=0.90)
    ax.axvline(15.0, color="#2E7D32", linestyle=":", linewidth=0.80)
    ax.text(15.5, 98.0, "Tube limits\n(12--15 cm)", fontsize=5.15, color="#2E7D32", va="top")

    methods_exp1 = [
        ("reactive_cbf", "Reactive-CBF", "v", (0, 11), "center"),
        ("track_mpc", "Track-MPC", "^", (-7, -2), "right"),
        ("no_impact_sync", "No-Sync", "s", (7, 3), "left"),
        ("fixed_T", "Fixed-$T$", "D", (-8, -4), "right"),
        ("static_set", "Static-MRS", "P", (-9, 2), "right"),
        ("full", "One-Way", "o", (10, -3), "left"),
        ("full_bidir", "BiSync (Ours)", "*", (-11, 1), "right"),
    ]
    for mkey, lbl, mk, offset, ha_v in methods_exp1:
        agg = up["by_controller"][mkey]
        x_val = agg["max_dev_cm"]
        y_val = agg["joint_success_rate"] * 100.0
        ci_lo = max(0.0, (agg["joint_success_rate"] - agg["joint_success_ci95"][0]) * 100.0)
        ci_hi = max(0.0, (agg["joint_success_ci95"][1] - agg["joint_success_rate"]) * 100.0)
        ms = 10.5 if mkey == "full_bidir" else 5.4
        ax.errorbar(
            [x_val], [y_val], yerr=[[ci_lo], [ci_hi]],
            fmt=mk, markersize=ms, color=COL[mkey], ecolor=COL[mkey],
            elinewidth=0.95, capsize=2.2, markeredgecolor="white", markeredgewidth=0.5, zorder=5 if mkey == "full_bidir" else 4,
        )
        tag = f"\\textbf{{BiSync ({y_val:.1f}\\%)}}" if mkey == "full_bidir" else f"{lbl} ({y_val:.1f}\\%)"
        ax.annotate(tag, (x_val, y_val), xytext=offset, textcoords="offset points", ha=ha_v, fontsize=4.85, color=COL[mkey])

    ax.set_xlim(2.5, 21.5)
    ax.set_ylim(-6.0, 109.0)
    ax.set_xlabel("Mean Peak Spatial Deviation (cm)")
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(a) 3D Perturbed Pareto (6 Tasks)}", pad=4)
    ax.grid(True, linestyle=":", alpha=0.45)

    # ---- Panel (b): Upper Strong Baselines & BiSync Controlled Ablation ----
    ax = axes[0, 1]
    ab_keys = ["full_bidir", "full", "static_set", "fixed_T", "no_impact_sync", "track_mpc", "reactive_cbf"]
    ab_lbls = ["BiSync\n(Ours)", "One-Way\nSync-ST", "Static-\nMRS", "Fixed-$T$\n(0.52 s)", "No-\nSync", "Track-\nMPC", "React.-\nCBF"]
    xs = np.arange(len(ab_keys))
    vals = [up["by_controller"][k]["joint_success_rate"] * 100.0 for k in ab_keys]
    err_lo = [max(0.0, (up["by_controller"][k]["joint_success_rate"] - up["by_controller"][k]["joint_success_ci95"][0]) * 100.0) for k in ab_keys]
    err_hi = [max(0.0, (up["by_controller"][k]["joint_success_ci95"][1] - up["by_controller"][k]["joint_success_rate"]) * 100.0) for k in ab_keys]
    cols = [COL[k] for k in ab_keys]
    ax.bar(xs, vals, width=0.60, color=cols, edgecolor="#222222", linewidth=0.55, alpha=0.92, zorder=3)
    ax.errorbar(xs, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.1, zorder=4)

    p_map = up.get("mcnemar_vs_bidir_p_holm", {})
    for x, k, v, hi in zip(xs, ab_keys, vals, err_hi):
        star = "" if k == "full_bidir" else _p_stars(p_map.get(k, 1.0))
        lbl_v = f"\\textbf{{{v:.1f}\\%}}" if k == "full_bidir" else f"{v:.1f}\\%{star}"
        ax.text(x, v + hi + 2.0, lbl_v, ha="center", va="bottom", fontsize=4.75)

    err_u_bi = up["by_controller"]["full_bidir"]["mean_land_err_cm"]
    err_u_ow = up["by_controller"]["full"]["mean_land_err_cm"]
    delta_pts = (up["by_controller"]["full_bidir"]["joint_success_rate"] - up["by_controller"]["full"]["joint_success_rate"]) * 100.0
    p_ow_holm = p_map.get("full", 1.0)
    if p_ow_holm < 1e-3:
        exp_ow = int(np.floor(np.log10(max(p_ow_holm, 1e-30))))
        mant_ow = p_ow_holm / (10.0 ** exp_ow)
        p_ow_str = f"{mant_ow:.1f}{{\\times}}10^{{{exp_ow}}}"
    else:
        p_ow_str = f"{p_ow_holm:.3f}"
    p_eu = up.get("paired_err_oneway_vs_bidir", {}).get("sign_test_p", 1.0)
    exp_eu = int(np.floor(np.log10(max(p_eu, 1e-300))))
    mant_eu = p_eu / (10.0 ** exp_eu)
    note = f"vs. One-Way: {delta_pts:+.1f} pts ($p_{{\\mathrm{{Holm}}}}{{=}}{p_ow_str}$), Err {err_u_bi:.2f} vs. {err_u_ow:.2f}\\,cm ($p{{=}}{mant_eu:.1f}{{\\times}}10^{{{exp_eu}}}$)"
    ax.text(
        0.50, 0.96, note, transform=ax.transAxes, ha="center", va="top", fontsize=4.35, color="#222222",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FAFAFA", ec="#BBBBBB", alpha=0.95, lw=0.5),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(ab_lbls, fontsize=4.85)
    ax.set_ylim(0.0, 126.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(b) Upper Baselines \& BiSync Ablation}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # ---- Panel (c): Lower Non-Parametric Stress Across S1..S6 (6 controllers) ----
    ax = axes[1, 0]
    regimes = [
        "S1_Bias_4.5deg",
        "S2_Bias_7.0deg_OOD",
        "S3_MidEp_Shock",
        "S4_Delay25_Occ160",
        "S5_ExtremeWind_Soft",
        "S6_Coupled_All",
    ]
    reg_lbls = ["S1\n4.5$^\\circ$", "S2\n7$^\\circ$ OOD", "S3\nShock", "S4\nDelay/Occ", "S5\nWind/Soft", "S6\nAll Cpl."]
    c_ctrls = [
        ("inter_hist_bidir", "BiSync+HistVel (Ours)"),
        ("inter_hist_oneway", "One-Way+HistVel"),
        ("dr_memless", "DR-RL (JuggleRL)"),
        ("ik_rls_deploy", "IK-RLS (Deploy)"),
        ("ik_rls", r"IK-RLS$^\dagger$ (Oracle)"),
        ("ik_low", "IK-Low"),
    ]
    x_grp = np.arange(len(regimes))
    bw = 0.132
    offsets = (np.arange(len(c_ctrls)) - 0.5 * (len(c_ctrls) - 1)) * bw
    for ci_idx, (ck, clbl) in enumerate(c_ctrls):
        ys = [lo["by_regime"][r][ck]["joint_success_rate"] * 100.0 for r in regimes]
        ax.bar(
            x_grp + offsets[ci_idx], ys, width=bw * 0.90, label=clbl,
            color=COL[ck], edgecolor="#222222", linewidth=0.35, alpha=0.93, zorder=3,
        )
    ax.set_xticks(x_grp)
    ax.set_xticklabels(reg_lbls, fontsize=5.25)
    ax.set_xlim(-0.50, len(regimes) - 0.50)
    ax.set_ylim(0.0, 134.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Joint Task Success (\%)")
    ax.set_title(r"\textbf{(c) Non-Parametric Stress (12\,cm Mobile)}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", fontsize=4.35, ncol=3, frameon=True, framealpha=0.94, handlelength=0.85, columnspacing=0.42, borderpad=0.16, labelspacing=0.15)

    # ---- Panel (d): Pooled Hard Stress (S1-S6, n=360/ctrl) + Simultaneous 5-D Coupled Linear Decoder R^2 Inset ----
    ax = axes[1, 1]
    d_keys = ["inter_hist_bidir", "inter_hist_oneway", "dr_memless", "ik_rls_deploy", "ik_rls", "ik_low"]
    d_lbls = ["BiSync\n(Ours)", "One-Way\nHistVel", "DR-RL\n(JuggleRL)", "IK-RLS\n(Deploy)", "IK-RLS$^\\dagger$\n(Oracle)", "IK-Low\n(7-DoF)"]
    xd = np.arange(len(d_keys))
    dv = [lo["pooled_hard_S1_S6"][k]["joint_success_rate"] * 100.0 for k in d_keys]
    dlo = [max(0.0, (lo["pooled_hard_S1_S6"][k]["joint_success_rate"] - lo["pooled_hard_S1_S6"][k]["joint_success_ci95"][0]) * 100.0) for k in d_keys]
    dhi = [max(0.0, (lo["pooled_hard_S1_S6"][k]["joint_success_ci95"][1] - lo["pooled_hard_S1_S6"][k]["joint_success_rate"]) * 100.0) for k in d_keys]
    dcols = [COL[k] for k in d_keys]
    ax.bar(xd, dv, width=0.58, color=dcols, edgecolor="#222222", linewidth=0.55, alpha=0.92, zorder=3)
    ax.errorbar(xd, dv, yerr=[dlo, dhi], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.2, zorder=4)

    p_lo = lo.get("mcnemar_hard_vs_bidir_p_holm", {})
    for x, k, v, hi in zip(xd, d_keys, dv, dhi):
        star = "" if k == "inter_hist_bidir" else _p_stars(p_lo.get(k, 1.0))
        txt = f"\\textbf{{{v:.1f}\\%}}" if k == "inter_hist_bidir" else f"{v:.1f}\\%{star}"
        ax.text(x, v + hi + 2.0, txt, ha="center", va="bottom", fontsize=4.85)

    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=4.85)
    ax.set_ylim(0.0, 158.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"Pooled Hard Success (\%)")
    ax.set_title(r"\textbf{(d) Pooled S1--S6 \& 5-D Coupled ID $R^2$}", pad=4)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Clean paired landing-error badge in open upper-left
    err_bi = lo["pooled_hard_S1_S6"]["inter_hist_bidir"]["mean_land_err_cm"]
    err_ow = lo["pooled_hard_S1_S6"]["inter_hist_oneway"]["mean_land_err_cm"]
    p_err = lo.get("paired_err_oneway_vs_bidir", {}).get("sign_test_p", 1.0)
    exp_e = int(np.floor(np.log10(max(p_err, 1e-300))))
    mant_e = p_err / (10.0 ** exp_e)
    ax.text(
        0.025, 0.96,
        f"Err: {err_bi:.2f} vs. {err_ow:.2f}\\,cm\n($p{{=}}{mant_e:.1f}{{\\times}}10^{{{exp_e}}}$)",
        transform=ax.transAxes, ha="left", va="top", fontsize=4.35, color="#222222",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FAFAFA", ec="#BBBBBB", alpha=0.95, lw=0.45),
    )

    # Clean inset in upper right: Simultaneous 5-D Coupled Linear Decoder g_omega(z_t) R^2 (ZERO post-hoc regression!)
    if "simultaneous_5d_coupled" in cid:
        in_ax = ax.inset_axes([0.50, 0.69, 0.48, 0.28])
        r2_d = cid["simultaneous_5d_coupled"]["direct_linear_head_r2"]
        probe_vals = [
            r2_d["mount_roll_deg"],
            r2_d["mount_pitch_deg"],
            r2_d["aero_acc_x"],
            r2_d["aero_acc_y"],
            r2_d["dampratio_delta"],
        ]
        probe_lbls = [r"$\delta\phi$", r"$\delta\theta$", r"$a_x$", r"$a_y$", r"$e$"]
        xi = np.arange(len(probe_vals))
        in_ax.bar(xi, probe_vals, width=0.58, color=COL["full_bidir"], edgecolor="#222222", linewidth=0.38, alpha=0.90)
        in_ax.set_xticks(xi)
        in_ax.set_xticklabels(probe_lbls, fontsize=4.8)
        in_ax.set_ylim(0.0, 1.15)
        in_ax.set_yticks([0.0, 0.5, 1.0])
        in_ax.tick_params(axis="y", labelsize=4.4, pad=1)
        in_ax.tick_params(axis="x", pad=1)
        in_ax.set_ylabel(r"Coupled $R^2$", fontsize=4.55, labelpad=1)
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
