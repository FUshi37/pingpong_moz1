"""Full 1 kHz 7-DoF MuJoCo Closed-Loop Benchmark Suite for RSS 2027.

Evaluates any pairing of:
  - 50 Hz Upper Planner: `B1`, `B2`, `B2.5`, `B3`, `C`, `C-noVel`, `C-nom`, `C-1step`, `C-fixT`
  - 200 Hz 7-DoF Low-Level Controller: `IK-Low` or deployed NumPy RL (`RL-Hist`, `RL-NoHist`, `RL-NoDR`)

inside the genuine 1 kHz moving-base + 7-DoF right-arm MuJoCo simulator (`moz1_pd_1ms_v98.xml`)
with real hardware-identified base FOPDT + asymmetric clamps + 4-wheel speed polytope,
2.2 Hz chassis tilt sway, 90 Hz delayed noisy ball observations, and physical rubber mounting bias.

Supports:
  - `--suite upper`: Exp 1 (Baselines B1/B2/B2.5/B3 vs C) + Exp 2 (Upper Ablations) across 4 corridor tasks.
  - `--suite rl_stress`: Exp 3 (7-DoF Mounting-Bias & Mismatch Stress Test + Bounce-by-Bounce Adaptation).
  - `--suite fig1_traces`: Saves paired high-resolution time-series trajectories for Fig. 1.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import mujoco as mj
import numpy as np

from .config import MobileJugglingConfig, load_verified_config
from .coplanner import BaseState, CorridorScenario, make_upper_controller
from .low_level_ik import HitCommand, IKLowLevelController
from .model import apply_mounting_bias_quat, build_mobile_7dof_model
from .rl_policy import ClassicalRLSBias7DoFController, DeployableRL7DoFController


# ---------------------------------------------------------------------------
# Wilson 95% CI & Paired Statistics
# ---------------------------------------------------------------------------


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z = 1.959963984540054
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hw = (z / den) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, ctr - hw), min(1.0, ctr + hw)


# ---------------------------------------------------------------------------
# Benchmark Scenarios (4 Corridor / Multi-Maneuver Mobile Juggling Tasks)
# ---------------------------------------------------------------------------


def build_benchmark_scenarios() -> List[CorridorScenario]:
    """4 challenging mobile manipulation scenarios with explicit corridor clearance & budgets."""
    return [
        CorridorScenario(
            name="Corridor-Reversal",
            group="reversal",
            kind="corridor_reversal",
            params={"v_cmd": 0.52, "a_cmd": 2.30, "angle_rad": 0.5 * math.pi, "n_legs": 2, "cruise_s": 0.85},
            corridor_half_width_m=0.22,
            pre_juggle_s=2.0,
            settle_after_s=3.0,
        ),
        CorridorScenario(
            name="Multi-Pivot",
            group="pivot",
            kind="multi_pivot",
            params={"w_cmd": 1.20, "alpha_cmd": 4.20, "angle_deg": 180.0, "n_turns": 2, "v_fwd": 0.0},
            corridor_half_width_m=0.22,
            pre_juggle_s=2.0,
            settle_after_s=3.0,
        ),
        CorridorScenario(
            name="Agile-Slalom",
            group="slalom",
            kind="agile_slalom",
            params={"v_cmd": 0.40, "lat_amp_m": 0.48, "n_waves": 2.0, "yaw_amp_rad": 0.95, "duration_s": 3.2, "known_ahead": False},
            corridor_half_width_m=0.22,
            pre_juggle_s=2.0,
            settle_after_s=3.0,
        ),
        CorridorScenario(
            name="Sudden-Disturbance",
            group="disturbance",
            kind="sudden_disturbance",
            params={"v_cmd": 0.55, "a_cmd": 2.45, "mode": "reversal", "angle_rad": 0.5 * math.pi},
            corridor_half_width_m=0.22,
            pre_juggle_s=2.0,
            settle_after_s=3.0,
        ),
    ]


def build_stationary_scenario(duration_s: float = 8.0) -> CorridorScenario:
    return CorridorScenario(
        name="Stationary-7DoF",
        group="stationary",
        kind="corridor_reversal",
        params={"v_cmd": 0.0, "a_cmd": 1.0, "angle_rad": 0.0, "n_legs": 1, "cruise_s": 1.0},
        corridor_half_width_m=0.25,
        pre_juggle_s=2.0,
        settle_after_s=max(2.5, duration_s - 3.0),
    )


# ---------------------------------------------------------------------------
# Single-Episode 1 kHz 7-DoF Closed-Loop Rollout
# ---------------------------------------------------------------------------


@dataclass
class EpisodeMismatch:
    mount_roll_deg: float = 0.0
    mount_pitch_deg: float = 0.0
    dampratio_delta: float = 0.0
    friction_delta: float = 0.0
    pd_scale: float = 1.0
    arm_lag_steps: int = 1  # 5 ms at 200 Hz (matches RL env nominal)
    sway_scale: float = 1.0
    obs_bias_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)


def run_7dof_episode(
    *,
    scenario: CorridorScenario,
    upper_name: str,
    low_level_kind: str = "IK-Low",
    rl_ckpt_path: Optional[Path] = None,
    seed: int = 0,
    mismatch: Optional[EpisodeMismatch] = None,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """Run one complete 1 kHz 7-DoF MuJoCo closed-loop episode."""
    mm = mismatch or EpisodeMismatch()
    cfg = load_verified_config(
        mounting_bias_roll_deg=mm.mount_roll_deg,
        mounting_bias_pitch_deg=mm.mount_pitch_deg,
        arm_cmd_delay_steps=mm.arm_lag_steps,
    )
    model, ids = build_mobile_7dof_model(cfg)
    # Apply physical DR mismatch cleanly to MuJoCo model (invisible to nominal FK!)
    if abs(mm.dampratio_delta) > 1e-9:
        model.pair_solref[0, 1] = float(cfg.ball.pair_solref_dampratio + mm.dampratio_delta)
    if abs(mm.friction_delta) > 1e-9:
        fr = float(max(0.05, cfg.ball.pair_friction[0] + mm.friction_delta))
        model.pair_friction[0, 0] = fr
        model.pair_friction[0, 1] = fr
    if abs(mm.pd_scale - 1.0) > 1e-9:
        arm_act = ids["arm_act"]
        model.actuator_gainprm[arm_act, 0] *= float(mm.pd_scale)
        model.actuator_biasprm[arm_act, 1] *= float(mm.pd_scale)
        model.actuator_biasprm[arm_act, 2] *= float(mm.pd_scale)

    data = mj.MjData(model)
    rng = np.random.default_rng(100003 + int(seed) * 97)

    # Initialize base, arm, and ball cleanly above nominal paddle center
    q_prep = np.asarray(cfg.arm.right_prepare_rad, dtype=np.float64)
    data.qpos[:] = 0.0
    data.qpos[ids["arm_q"]] = q_prep
    bx0 = cfg.arm.nom_x_m + float(rng.uniform(-0.025, 0.025))
    by0 = cfg.arm.nom_y_m + float(rng.uniform(-0.025, 0.025))
    bz0 = float(rng.uniform(1.38, 1.44))
    bq = int(ids["ball_q"])
    bdq = int(ids["ball_dq"])
    data.qpos[bq : bq + 3] = [bx0, by0, bz0]
    data.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    data.ctrl[ids["base_act"]] = 0.0
    data.ctrl[ids["arm_act"]] = q_prep
    mj.mj_forward(model, data)

    upper = make_upper_controller(upper_name)
    upper.reset(cfg, seed=seed)

    if low_level_kind == "IK-Low":
        ik_low: Optional[IKLowLevelController] = IKLowLevelController(model, ids, cfg.arm)
        rl_low: Any = None
        ik_low.reset(q_prep)
    elif low_level_kind == "IK-RLS":
        ik_low = None
        rl_low = ClassicalRLSBias7DoFController(model, ids, cfg, name="IK-RLS")
        rl_low.reset(q_prep)
    else:
        assert rl_ckpt_path is not None
        ik_low = None
        rl_low = DeployableRL7DoFController(rl_ckpt_path, model, ids, cfg, name=low_level_kind)
        rl_low.reset(q_prep)

    base = BaseState()
    dt_sim = cfg.ball.sim_dt_s  # 0.001 s
    n_steps_total = int(math.ceil(scenario.total_duration_s / dt_sim))
    arm_period = int(round(cfg.arm.control_dt_s / dt_sim))     # 5 (200 Hz)
    upper_period = int(round(cfg.base.control_dt_s / dt_sim))  # 20 (50 Hz)
    obs_period = max(1, int(round((1.0 / cfg.dist.obs_rate_hz) / dt_sim)))  # 11 (~90 Hz)

    # Base hardware FOPDT command delay rings (exact identified delays ~40-43 ms)
    d_vx = deque([0.0] * max(1, int(round(cfg.base.delay_vx_s / dt_sim))), maxlen=max(1, int(round(cfg.base.delay_vx_s / dt_sim))))
    d_vy = deque([0.0] * max(1, int(round(cfg.base.delay_vy_s / dt_sim))), maxlen=max(1, int(round(cfg.base.delay_vy_s / dt_sim))))
    d_wz = deque([0.0] * max(1, int(round(cfg.base.delay_wz_s / dt_sim))), maxlen=max(1, int(round(cfg.base.delay_wz_s / dt_sim))))
    u_base_cmd = (0.0, 0.0, 0.0)

    # Low-level arm command delay ring (200 Hz ticks)
    lag_k = max(0, min(2, int(mm.arm_lag_steps)))
    arm_ring = deque([q_prep.copy() for _ in range(3)], maxlen=3)
    q_exec = q_prep.copy()

    # Delayed 90 Hz ball observation queue
    obs_bias = np.asarray(mm.obs_bias_xyz, dtype=np.float64)
    obs_queue: List[Tuple[float, np.ndarray, np.ndarray, float]] = []
    obs_p = data.qpos[bq : bq + 3].copy()
    obs_v = data.qvel[bdq : bdq + 3].copy()
    obs_t = 0.0

    # Chassis sway 2nd-order dynamics + idle broadband jitter
    wn = 2.0 * math.pi * cfg.dist.sway_freq_hz
    zeta = cfg.dist.sway_damping_ratio
    rad_mps2 = math.radians(cfg.dist.sway_gain_deg_per_mps2)
    rad_rps2 = math.radians(cfg.dist.sway_gain_deg_per_radps2)
    idle_sig = math.radians(cfg.dist.idle_tilt_rms_deg)
    sw_a = np.zeros(2, dtype=np.float64)
    sw_v = np.zeros(2, dtype=np.float64)

    # Initial nominal HitCommand
    u_base_cmd, cur_cmd, first_ms = upper.step(
        t=0.0, base=base, obs_ball_p=obs_p, obs_ball_v=obs_v, obs_t=0.0, scenario=scenario
    )
    solve_ms_list = [first_ms]

    # Contact & metric bookkeeping
    in_contact = False
    last_hit_step = -1000
    hit_times: List[float] = []
    post_maneuver_hits = 0
    prev_target_body_xy: Optional[np.ndarray] = None
    bounce_land_errs_cm: List[float] = []
    impulses_done = [False] * len(scenario.impulse_events)

    pos_err_sq: List[float] = []
    yaw_err_sq: List[float] = []
    max_corridor_err = 0.0
    time_ok_achieved = False
    survived = True
    drop_time: Optional[float] = None
    drop_reason = ""

    trace = {
        "t": [], "bx": [], "by": [], "bpsi": [], "rx": [], "ry": [], "rpsi": [],
        "ball_x": [], "ball_y": [], "ball_z": [], "ball_bx": [], "ball_by": [],
        "corridor_err": [], "hit_times": [],
    } if record_trace else None

    ball_body = int(ids["ball_body"])
    base_act = ids["base_act"]
    arm_act = ids["arm_act"]
    arm_q = ids["arm_q"]
    arm_dq = ids["arm_dq"]
    cd = cfg.ball.drag_coeff_inv_m
    m_ball = cfg.ball.mass_kg
    bcfg = cfg.base
    acfg = cfg.arm
    z_ball_c = acfg.nom_z_m + cfg.ball.radius_m + acfg.racket_half_thickness_m

    ctrl_tick = 0
    for step in range(n_steps_total):
        t = step * dt_sim

        # 0. Apply any scenario mid-flight ball impulse
        for idx_imp, (t_imp, dv_imp) in enumerate(scenario.impulse_events):
            if (not impulses_done[idx_imp]) and t >= t_imp:
                data.qvel[bdq : bdq + 3] += dv_imp
                impulses_done[idx_imp] = True

        # 1. Sample 90 Hz delayed noisy ball observation
        if step % obs_period == 0:
            bp_true = data.qpos[bq : bq + 3].copy()
            bv_true = data.qvel[bdq : bdq + 3].copy()
            p_n = bp_true + obs_bias + rng.normal(0.0, cfg.dist.obs_pos_noise_std_m, size=3)
            v_n = bv_true + rng.normal(0.0, 0.025, size=3)
            dly = max(0.002, cfg.dist.obs_delay_mean_s + float(rng.uniform(-cfg.dist.obs_delay_jitter_s, cfg.dist.obs_delay_jitter_s)))
            obs_queue.append((t + dly, p_n, v_n, t))
        while obs_queue and obs_queue[0][0] <= t + 1e-9:
            _, obs_p, obs_v, obs_t = obs_queue.pop(0)

        # 2. 50 Hz Upper Co-Planner update (freeze HitCommand final 45 ms before contact & 80 ms post-contact!)
        if step % upper_period == 0:
            u_new, cand_cmd, ms = upper.step(
                t=t, base=base, obs_ball_p=obs_p, obs_ball_v=obs_v, obs_t=obs_t, scenario=scenario
            )
            u_base_cmd = u_new
            solve_ms_list.append(ms)
            since_hit_ms = step - last_hit_step
            ttg_prev = cur_cmd.t_hit - t
            can_replan = (
                (since_hit_ms > 80)
                and ((ttg_prev > 0.045) or (ttg_prev < -0.04))
                and ((obs_p[2] > z_ball_c + 0.03) or (obs_v[2] < -0.1))
            )
            if can_replan:
                cur_cmd = cand_cmd

            # Record locomotion tracking & corridor compliance at 50 Hz
            ref_now = scenario.sample(t)
            cerr = math.hypot(base.x - ref_now.x, base.y - ref_now.y)
            yerr = math.atan2(math.sin(base.psi - ref_now.psi), math.cos(base.psi - ref_now.psi))
            pos_err_sq.append(cerr * cerr)
            yaw_err_sq.append(math.degrees(yerr) ** 2)
            if cerr > max_corridor_err:
                max_corridor_err = cerr
            if scenario.maneuver_end_s <= t <= scenario.maneuver_end_s + 0.65:
                if cerr <= 0.16 and abs(math.degrees(yerr)) <= 12.0:
                    time_ok_achieved = True
            if trace is not None:
                bp_tr = data.qpos[bq : bq + 3]
                b_body = base.world_to_body_xy(bp_tr[:2])
                trace["t"].append(round(t, 4))
                trace["bx"].append(round(base.x, 4)); trace["by"].append(round(base.y, 4)); trace["bpsi"].append(round(base.psi, 4))
                trace["rx"].append(round(ref_now.x, 4)); trace["ry"].append(round(ref_now.y, 4)); trace["rpsi"].append(round(ref_now.psi, 4))
                trace["ball_x"].append(round(float(bp_tr[0]), 4)); trace["ball_y"].append(round(float(bp_tr[1]), 4)); trace["ball_z"].append(round(float(bp_tr[2]), 4))
                trace["ball_bx"].append(round(float(b_body[0]), 4)); trace["ball_by"].append(round(float(b_body[1]), 4))
                trace["corridor_err"].append(round(cerr, 4))

        # 3. 200 Hz 7-DoF Low-Level Arm Control
        if step % arm_period == 0:
            q_arm_m = data.qpos[arm_q].copy()
            dq_arm_m = data.qvel[arm_dq].copy()
            if ik_low is not None:
                q_cmd = ik_low.step(q_arm_m, cur_cmd, t, float(obs_v[2]))
            else:
                assert rl_low is not None
                q_cmd = rl_low.step(
                    step_idx=ctrl_tick,
                    q_arm_meas=q_arm_m,
                    dq_arm_meas=dq_arm_m,
                    base=base,
                    obs_ball_p=obs_p,
                    obs_ball_v=obs_v,
                    cmd=cur_cmd,
                    t_now=t,
                )
            arm_ring.append(q_cmd)
            q_exec = arm_ring[2 - lag_k]
            ctrl_tick += 1

        # 4. 1 kHz Base FOPDT + Chassis Sway + MuJoCo Physics Step
        d_vx.append(u_base_cmd[0])
        d_vy.append(u_base_cmd[1])
        d_wz.append(u_base_cmd[2])
        ux_d, uy_d, uw_d = d_vx[0], d_vy[0], d_wz[0]
        ax = float(np.clip((ux_d * bcfg.gain_vx - base.vx) / bcfg.tc_vx_s, -bcfg.a_brake_x_m_s2, bcfg.a_acc_x_m_s2))
        ay = float(np.clip((uy_d * bcfg.gain_vy - base.vy) / bcfg.tc_vy_s, -bcfg.a_brake_y_m_s2, bcfg.a_acc_y_m_s2))
        az = float(np.clip((uw_d * bcfg.gain_wz - base.wz) / bcfg.tc_wz_s, -bcfg.alpha_brake_rad_s2, bcfg.alpha_acc_rad_s2))
        base.ax, base.ay, base.az = ax, ay, az
        base.vx += ax * dt_sim
        base.vy += ay * dt_sim
        base.wz += az * dt_sim
        cp, sp = math.cos(base.psi), math.sin(base.psi)
        base.x += (cp * base.vx - sp * base.vy) * dt_sim
        base.y += (sp * base.vx + cp * base.vy) * dt_sim
        base.psi += base.wz * dt_sim

        exc = mm.sway_scale * np.array(
            [rad_mps2 * ay + 0.75 * rad_rps2 * az, -rad_mps2 * ax + 0.75 * rad_rps2 * az],
            dtype=np.float64,
        )
        sw_acc = (wn * wn) * (exc - sw_a) - 2.0 * zeta * wn * sw_v + rng.normal(0.0, idle_sig * wn * 0.35, size=2)
        sw_v += sw_acc * dt_sim
        sw_a = np.clip(sw_a + sw_v * dt_sim, -0.06, 0.06)

        vx_w_b = cp * base.vx - sp * base.vy
        vy_w_b = sp * base.vx + cp * base.vy
        data.ctrl[base_act] = [
            base.x + 0.03125 * vx_w_b,
            base.y + 0.03125 * vy_w_b,
            sw_a[0] + 0.03 * sw_v[0],
            sw_a[1] + 0.03 * sw_v[1],
            base.psi + 0.03 * base.wz,
        ]
        data.ctrl[arm_act] = q_exec
        bv_now = data.qvel[bdq : bdq + 3]
        spd = float(np.linalg.norm(bv_now))
        data.xfrc_applied[ball_body, :3] = -m_ball * cd * spd * bv_now
        mj.mj_step(model, data)

        # 5. Detect Ball-Paddle Impact via Exact MuJoCo Contact Solver
        con_now = data.ncon > 0 and any(data.contact[c].dist < 1e-4 for c in range(data.ncon))
        if con_now and (not in_contact) and (step - last_hit_step > 150):
            bp_c = data.qpos[bq : bq + 3]
            b_rel = base.world_to_body_xy(bp_c[:2])
            if prev_target_body_xy is not None:
                lerr = float(np.linalg.norm(b_rel - prev_target_body_xy)) * 100.0
                bounce_land_errs_cm.append(lerr)
            prev_target_body_xy = np.asarray(cur_cmd.p_next_body_xy, dtype=np.float64).copy()
            if rl_low is not None:
                rl_low.notify_contact(step_idx=ctrl_tick, base=base, obs_ball_p=obs_p, cmd=cur_cmd)
            hit_times.append(t)
            if t >= scenario.maneuver_end_s - 0.05:
                post_maneuver_hits += 1
            if trace is not None:
                trace["hit_times"].append(round(t, 4))
            last_hit_step = step
        in_contact = con_now

        # 6. Termination Check
        bp = data.qpos[bq : bq + 3]
        b_rel = base.world_to_body_xy(bp[:2])
        if bp[2] < 0.76:
            survived = False; drop_time = t; drop_reason = "ball_dropped_z"; break
        if bp[2] > 2.25:
            survived = False; drop_time = t; drop_reason = "ball_too_high"; break
        if (
            b_rel[0] < acfg.x_min_m - 0.06
            or b_rel[0] > acfg.x_max_m + 0.06
            or b_rel[1] < acfg.y_min_m - 0.06
            or b_rel[1] > acfg.y_max_m + 0.06
        ):
            survived = False; drop_time = t; drop_reason = "ball_left_workspace"; break

    corridor_ok = bool(max_corridor_err <= scenario.corridor_half_width_m)
    recovery_ok = bool(survived and post_maneuver_hits >= 5)
    # For stationary scenario, time_ok is trivially True
    if scenario.group == "stationary":
        time_ok_achieved = True
    joint_success = bool(survived and corridor_ok and recovery_ok and time_ok_achieved)

    out: Dict[str, Any] = {
        "scenario": scenario.name,
        "group": scenario.group,
        "upper": upper_name,
        "low_level": low_level_kind,
        "seed": int(seed),
        "survived": survived,
        "corridor_ok": corridor_ok,
        "recovery_ok": recovery_ok,
        "time_ok": bool(time_ok_achieved),
        "joint_success": joint_success,
        "hits": len(hit_times),
        "post_maneuver_hits": post_maneuver_hits,
        "pos_rmse_m": math.sqrt(float(np.mean(pos_err_sq))) if pos_err_sq else 0.0,
        "yaw_rmse_deg": math.sqrt(float(np.mean(yaw_err_sq))) if yaw_err_sq else 0.0,
        "max_corridor_err_m": float(max_corridor_err),
        "mean_land_err_cm": float(np.mean(bounce_land_errs_cm)) if bounce_land_errs_cm else float("nan"),
        "mean_period_s": float(np.mean(np.diff(hit_times))) if len(hit_times) >= 2 else float("nan"),
        "bounce_land_errs_cm": [round(x, 3) for x in bounce_land_errs_cm],
        "solve_ms_median": float(np.median(solve_ms_list)),
        "solve_ms_p95": float(np.percentile(solve_ms_list, 95)),
        "drop_time_s": drop_time,
        "drop_reason": drop_reason,
        "mismatch": asdict(mm),
    }
    if trace is not None:
        out["trace"] = trace
    return out


def _worker_run(job: dict) -> Dict[str, Any]:
    return run_7dof_episode(**job)


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    n_surv = sum(1 for r in records if r["survived"])
    n_corr = sum(1 for r in records if r["corridor_ok"])
    n_rec = sum(1 for r in records if r["recovery_ok"])
    n_time = sum(1 for r in records if r["time_ok"])
    n_joint = sum(1 for r in records if r["joint_success"])
    land_vals = [r["mean_land_err_cm"] for r in records if math.isfinite(r["mean_land_err_cm"])]
    per_vals = [r["mean_period_s"] for r in records if "mean_period_s" in r and math.isfinite(r["mean_period_s"])]
    return {
        "n": n,
        "joint_success_rate": n_joint / max(n, 1),
        "joint_success_ci95": list(wilson_ci_95(n_joint, n)),
        "survival_rate": n_surv / max(n, 1),
        "survival_ci95": list(wilson_ci_95(n_surv, n)),
        "corridor_ok_rate": n_corr / max(n, 1),
        "recovery_ok_rate": n_rec / max(n, 1),
        "time_ok_rate": n_time / max(n, 1),
        "hits_mean": float(np.mean([r["hits"] for r in records])),
        "period_s_mean": float(np.mean(per_vals)) if per_vals else float("nan"),
        "pos_rmse_cm": float(np.mean([r["pos_rmse_m"] for r in records])) * 100.0,
        "yaw_rmse_deg": float(np.mean([r["yaw_rmse_deg"] for r in records])),
        "max_corridor_err_cm": float(np.mean([r["max_corridor_err_m"] for r in records])) * 100.0,
        "land_err_cm_mean": float(np.mean(land_vals)) if land_vals else float("nan"),
        "solve_ms_median": float(np.median([r["solve_ms_median"] for r in records])),
        "solve_ms_p95": float(np.percentile([r["solve_ms_p95"] for r in records], 95)),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint for Exp 1, Exp 2, Exp 3, and Fig. 1 Paired Traces
# ---------------------------------------------------------------------------


def run_upper_suite(out_dir: Path, seeds: int, workers: int) -> None:
    scenarios = build_benchmark_scenarios()
    controllers = ["B1", "B2", "B2.5", "B3", "C", "C-noVel", "C-nom", "C-1step", "C-fixT"]
    jobs = []
    for sc in scenarios:
        for ctrl in controllers:
            for s in range(seeds):
                # Mild realistic nominal jitter (0 deg bias — isolates upper co-planning!)
                rng_s = np.random.default_rng(7700 + s)
                mm = EpisodeMismatch(
                    mount_roll_deg=0.0,
                    mount_pitch_deg=0.0,
                    dampratio_delta=float(rng_s.uniform(-0.008, 0.012)),
                    friction_delta=float(rng_s.uniform(-0.03, 0.04)),
                    pd_scale=float(rng_s.uniform(0.96, 1.04)),
                    arm_lag_steps=1,
                    sway_scale=float(rng_s.uniform(0.85, 1.15)),
                    obs_bias_xyz=tuple(float(x) for x in rng_s.uniform(-0.0015, 0.0015, size=3)),
                )
                jobs.append({
                    "scenario": sc,
                    "upper_name": ctrl,
                    "low_level_kind": "IK-Low",
                    "rl_ckpt_path": None,
                    "seed": s,
                    "mismatch": mm,
                    "record_trace": False,
                })

    t0 = time.perf_counter()
    print(f"=== Running 7-DoF Upper Benchmark (Exp 1 & 2): {len(jobs)} episodes on {workers} workers ===", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_run, jobs))
    dt = time.perf_counter() - t0
    print(f"Completed {len(results)} full 7-DoF MuJoCo episodes in {dt:.1f}s!", flush=True)

    # Summarize per scenario and overall
    summary: Dict[str, Any] = {"seeds": seeds, "elapsed_s": round(dt, 1), "by_controller": {}, "by_scenario": {}}
    for ctrl in controllers:
        recs_c = [r for r in results if r["upper"] == ctrl]
        summary["by_controller"][ctrl] = aggregate_records(recs_c)
        agg = summary["by_controller"][ctrl]
        print(
            f"OVERALL {ctrl:8s} | Joint={agg['joint_success_rate']*100:5.1f}% "
            f"Surv={agg['survival_rate']*100:5.1f}% Corr={agg['corridor_ok_rate']*100:5.1f}% "
            f"Rec5={agg['recovery_ok_rate']*100:5.1f}% PosRMSE={agg['pos_rmse_cm']:4.1f}cm "
            f"YawRMSE={agg['yaw_rmse_deg']:4.1f}deg Solve={agg['solve_ms_median']:.2f}ms",
            flush=True,
        )
    for sc in scenarios:
        summary["by_scenario"][sc.name] = {}
        print(f"\n--- {sc.name} (corridor={sc.corridor_half_width_m*100:.0f}cm) ---", flush=True)
        for ctrl in controllers:
            recs = [r for r in results if r["scenario"] == sc.name and r["upper"] == ctrl]
            agg = aggregate_records(recs)
            summary["by_scenario"][sc.name][ctrl] = agg
            print(
                f"  {ctrl:8s} | Joint={agg['joint_success_rate']*100:5.1f}% "
                f"Surv={agg['survival_rate']*100:5.1f}% Corr={agg['corridor_ok_rate']*100:5.1f}% "
                f"MaxCorr={agg['max_corridor_err_cm']:4.1f}cm Pos={agg['pos_rmse_cm']:4.1f}cm Yaw={agg['yaw_rmse_deg']:4.1f}deg",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "upper_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "upper_benchmark_episodes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_rl_stress_suite(
    out_dir: Path,
    *,
    rl_hist_ckpt: Path,
    rl_nohist_ckpt: Path,
    rl_nodr_ckpt: Path,
    seeds: int,
    workers: int,
) -> None:
    """Exp 3: Paired 7-DoF Closed-Loop Mounting-Bias & Mismatch Sweep + Bounce Adaptation."""
    scenarios = [
        build_stationary_scenario(8.0),
        build_benchmark_scenarios()[0],  # Corridor-Reversal
        build_benchmark_scenarios()[1],  # Multi-Pivot
    ]
    bias_levels_deg = [0.0, 1.0, 2.0, 3.0, 3.5]
    low_levels = [
        ("IK-Low", None),
        ("IK-RLS", None),
        ("RL-NoDR", rl_nodr_ckpt),
        ("RL-NoHist", rl_nohist_ckpt),
        ("RL-Hist", rl_hist_ckpt),
    ]

    jobs = []
    for sc in scenarios:
        for bias_deg in bias_levels_deg:
            for s in range(seeds):
                rng_s = np.random.default_rng(91000 + int(round(bias_deg * 100)) * 100 + s)
                ang = float(rng_s.uniform(0.0, 2.0 * math.pi))
                # Identical dynamics-mismatch distribution across ALL five biases (0.0 deg through 3.5 deg)!
                mm = EpisodeMismatch(
                    mount_roll_deg=bias_deg * math.cos(ang),
                    mount_pitch_deg=bias_deg * math.sin(ang),
                    dampratio_delta=float(rng_s.uniform(-0.015, 0.035)),
                    friction_delta=float(rng_s.uniform(-0.05, 0.08)),
                    pd_scale=float(rng_s.uniform(0.90, 1.10)),
                    arm_lag_steps=int(rng_s.integers(0, 3)),
                    sway_scale=float(rng_s.uniform(0.75, 1.35)),
                    obs_bias_xyz=tuple(float(x) for x in rng_s.uniform(-0.002, 0.002, size=3)),
                )
                for ll_name, ckpt in low_levels:
                    jobs.append({
                        "scenario": sc,
                        "upper_name": "C",
                        "low_level_kind": ll_name,
                        "rl_ckpt_path": ckpt,
                        "seed": s,
                        "mismatch": mm,
                        "record_trace": False,
                    })

    t0 = time.perf_counter()
    print(f"=== Running 7-DoF RL Stress Benchmark (Exp 3): {len(jobs)} episodes on {workers} workers ===", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_run, jobs))
    dt = time.perf_counter() - t0
    print(f"Completed {len(results)} 7-DoF RL episodes in {dt:.1f}s!", flush=True)

    summary: Dict[str, Any] = {"seeds": seeds, "bias_levels_deg": bias_levels_deg, "elapsed_s": round(dt, 1), "by_scenario_bias": {}, "overall_by_bias": {}}
    for bdeg in bias_levels_deg:
        bkey = f"{bdeg:.2f}"
        summary["overall_by_bias"][bkey] = {}
        print(f"\n=== OVERALL Bias = {bdeg:.2f} deg ===", flush=True)
        for ll_name, _ in low_levels:
            recs = [
                r for r in results
                if r["low_level"] == ll_name
                and abs(math.hypot(r["mismatch"]["mount_roll_deg"], r["mismatch"]["mount_pitch_deg"]) - bdeg) < 0.05
            ]
            agg = aggregate_records(recs)
            # Also compute bounce-by-bounce mean landing error & exact survivor counts (Bounces 1..10)
            bounce_curve = []
            bounce_counts = []
            for bi in range(10):
                vals = [r["bounce_land_errs_cm"][bi] for r in recs if len(r["bounce_land_errs_cm"]) > bi]
                bounce_curve.append(round(float(np.mean(vals)), 2) if vals else None)
                bounce_counts.append(len(vals))
            agg["bounce_err_cm_by_idx"] = bounce_curve
            agg["bounce_counts_by_idx"] = bounce_counts
            summary["overall_by_bias"][bkey][ll_name] = agg
            print(
                f"  {ll_name:10s} | Joint={agg['joint_success_rate']*100:5.1f}% "
                f"Surv={agg['survival_rate']*100:5.1f}% Hits={agg['hits_mean']:4.1f} "
                f"LandErr={agg['land_err_cm_mean']:4.2f}cm B1..B5={bounce_curve[:5]}",
                flush=True,
            )

    for sc in scenarios:
        summary["by_scenario_bias"][sc.name] = {}
        for bdeg in bias_levels_deg:
            bkey = f"{bdeg:.2f}"
            summary["by_scenario_bias"][sc.name][bkey] = {}
            for ll_name, _ in low_levels:
                recs = [
                    r for r in results
                    if r["scenario"] == sc.name and r["low_level"] == ll_name
                    and abs(math.hypot(r["mismatch"]["mount_roll_deg"], r["mismatch"]["mount_pitch_deg"]) - bdeg) < 0.05
                ]
                agg = aggregate_records(recs)
                bounce_curve = []
                for bi in range(10):
                    vals = [r["bounce_land_errs_cm"][bi] for r in recs if len(r["bounce_land_errs_cm"]) > bi]
                    bounce_curve.append(round(float(np.mean(vals)), 2) if vals else None)
                agg["bounce_err_cm_by_idx"] = bounce_curve
                summary["by_scenario_bias"][sc.name][bkey][ll_name] = agg

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rl_stress_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "rl_stress_episodes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_fig1_traces(out_dir: Path, rl_hist_ckpt: Optional[Path]) -> None:
    """Save clean paired traces on Corridor-Reversal for Fig. 1 (B2 vs B3 vs C+RL-Hist)."""
    sc = build_benchmark_scenarios()[0]  # Corridor-Reversal
    mm = EpisodeMismatch(mount_roll_deg=2.2, mount_pitch_deg=-1.0, dampratio_delta=0.015, pd_scale=1.06, arm_lag_steps=1)
    mm_nom = EpisodeMismatch(mount_roll_deg=0.0, mount_pitch_deg=0.0, arm_lag_steps=1)
    traces = {}
    for label, upper, ll, ckpt, m_use in [
        ("B2_IK_nom", "B2", "IK-Low", None, mm_nom),
        ("B3_IK_nom", "B3", "IK-Low", None, mm_nom),
        ("C_IK_nom", "C", "IK-Low", None, mm_nom),
        ("C_IK_bias2p4", "C", "IK-Low", None, mm),
    ]:
        traces[label] = run_7dof_episode(
            scenario=sc, upper_name=upper, low_level_kind=ll, rl_ckpt_path=ckpt, seed=3, mismatch=m_use, record_trace=True
        )
    if rl_hist_ckpt is not None and rl_hist_ckpt.is_file():
        traces["C_RLHist_bias2p4"] = run_7dof_episode(
            scenario=sc, upper_name="C", low_level_kind="RL-Hist", rl_ckpt_path=rl_hist_ckpt, seed=3, mismatch=mm, record_trace=True
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fig1_paired_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    for k, v in traces.items():
        print(f"Trace {k:18s}: joint={v['joint_success']} surv={v['survived']} corr={v['corridor_ok']} max_cerr={v['max_corridor_err_m']*100:.1f}cm hits={v['hits']} drop={v['drop_time_s']}")


def run_upper_extra(out_dir: Path, *, rl_hist_ckpt: Optional[Path], seeds: int, workers: int) -> None:
    """Add corridor-projected reactive baseline `B3-Corr` and full integrated `C+RL-Hist` on exact Exp 1 seeds."""
    scenarios = build_benchmark_scenarios()
    entries: List[Tuple[str, str, str, Optional[Path]]] = [("B3-Corr", "B3-Corr", "IK-Low", None)]
    if rl_hist_ckpt is not None and rl_hist_ckpt.is_file():
        entries.append(("C+RL-Hist", "C", "RL-Hist", rl_hist_ckpt))

    jobs = []
    for sc in scenarios:
        for label, upper_name, ll_kind, ckpt in entries:
            for s in range(seeds):
                rng_s = np.random.default_rng(7700 + s)
                mm = EpisodeMismatch(
                    mount_roll_deg=0.0,
                    mount_pitch_deg=0.0,
                    dampratio_delta=float(rng_s.uniform(-0.008, 0.012)),
                    friction_delta=float(rng_s.uniform(-0.03, 0.04)),
                    pd_scale=float(rng_s.uniform(0.96, 1.04)),
                    arm_lag_steps=1,
                    sway_scale=float(rng_s.uniform(0.85, 1.15)),
                    obs_bias_xyz=tuple(float(x) for x in rng_s.uniform(-0.0015, 0.0015, size=3)),
                )
                jobs.append({
                    "scenario": sc,
                    "upper_name": upper_name,
                    "low_level_kind": ll_kind,
                    "rl_ckpt_path": ckpt,
                    "seed": s,
                    "mismatch": mm,
                    "record_trace": False,
                })

    t0 = time.perf_counter()
    print(f"=== Running Exp 1 Extra ({[e[0] for e in entries]}): {len(jobs)} episodes on {workers} workers ===", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        new_results = list(ex.map(_worker_run, jobs))
    for r in new_results:
        if r["upper"] == "C" and r["low_level"] == "RL-Hist":
            r["upper"] = "C+RL-Hist"
    dt = time.perf_counter() - t0
    print(f"Completed {len(new_results)} extra Exp 1 episodes in {dt:.1f}s!", flush=True)

    # Merge into existing upper_benchmark_episodes.json & upper_benchmark_summary.json
    ep_path = out_dir / "upper_benchmark_episodes.json"
    sum_path = out_dir / "upper_benchmark_summary.json"
    existing_eps = json.loads(ep_path.read_text(encoding="utf-8")) if ep_path.is_file() else []
    new_labels = {e[0] for e in entries}
    merged_eps = [r for r in existing_eps if r["upper"] not in new_labels] + new_results

    controllers = ["B1", "B2", "B2.5", "B3", "B3-Corr", "C", "C+RL-Hist", "C-noVel", "C-nom", "C-1step", "C-fixT"]
    controllers = [c for c in controllers if any(r["upper"] == c for r in merged_eps)]
    summary: Dict[str, Any] = {"seeds": seeds, "elapsed_s": round(dt, 1), "by_controller": {}, "by_scenario": {}}
    for ctrl in controllers:
        recs_c = [r for r in merged_eps if r["upper"] == ctrl]
        summary["by_controller"][ctrl] = aggregate_records(recs_c)
        agg = summary["by_controller"][ctrl]
        print(
            f"OVERALL {ctrl:10s} | Joint={agg['joint_success_rate']*100:5.1f}% "
            f"Surv={agg['survival_rate']*100:5.1f}% Corr={agg['corridor_ok_rate']*100:5.1f}% "
            f"Peak={agg['max_corridor_err_cm']:4.1f}cm Pos={agg['pos_rmse_cm']:4.1f}cm Yaw={agg['yaw_rmse_deg']:4.1f}deg",
            flush=True,
        )
    for sc in scenarios:
        summary["by_scenario"][sc.name] = {}
        print(f"\n--- {sc.name} ---", flush=True)
        for ctrl in controllers:
            recs = [r for r in merged_eps if r["scenario"] == sc.name and r["upper"] == ctrl]
            agg = aggregate_records(recs)
            summary["by_scenario"][sc.name][ctrl] = agg
            if ctrl in new_labels or ctrl == "C":
                print(
                    f"  {ctrl:10s} | Joint={agg['joint_success_rate']*100:5.1f}% "
                    f"Surv={agg['survival_rate']*100:5.1f}% Corr={agg['corridor_ok_rate']*100:5.1f}% "
                    f"Peak={agg['max_corridor_err_cm']:4.1f}cm",
                    flush=True,
                )

    ep_path.write_text(json.dumps(merged_eps, indent=2), encoding="utf-8")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["upper", "upper_extra", "rl_stress", "fig1_traces"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rl-hist", type=Path, default=None)
    ap.add_argument("--rl-nohist", type=Path, default=None)
    ap.add_argument("--rl-nodr", type=Path, default=None)
    args = ap.parse_args()

    if args.suite == "upper":
        run_upper_suite(args.out_dir, seeds=args.seeds, workers=args.workers)
    elif args.suite == "upper_extra":
        run_upper_extra(args.out_dir, rl_hist_ckpt=args.rl_hist, seeds=args.seeds, workers=args.workers)
    elif args.suite == "rl_stress":
        run_rl_stress_suite(
            args.out_dir,
            rl_hist_ckpt=args.rl_hist,
            rl_nohist_ckpt=args.rl_nohist,
            rl_nodr_ckpt=args.rl_nodr,
            seeds=args.seeds,
            workers=args.workers,
        )
    elif args.suite == "fig1_traces":
        run_fig1_traces(args.out_dir, rl_hist_ckpt=args.rl_hist)


if __name__ == "__main__":
    main()
