"""Unified 1 kHz Full-Physics MuJoCo Benchmark Suite for H1, H2, and H3.

Evaluates:
  - Upper Co-Planner (50 Hz, `coplanner_v2.py`):
      `full` (CoPlan-Cov), `no_vel_couple`, `static_set` (stationary MRS ablation), `fixed_T`,
      `decoupled`, `base_priority`, `ball_chasing`, `clamped_reactive`
  - Lower Arm Controller (200 Hz):
      Direct 7-DoF Joint-Velocity RL (`inter_hist`, `proprio_rma`, `dr_memless`, `no_dr`, ZERO IK!)
      and Classical Kinematics baselines (`ik_low`, `ik_rls`)
  - Diagnostics:
      * Exp 1 (H1 & H2): 4 spatially constrained agile scenarios x paired seeds + emergent T_{k+1} vs accel
      * Exp 2 (H3): Unconfounded mounting-bias sweep (0 -> 3.5 deg OOD) under uniform dynamics DR
      * Latent Probe: 5-fold CV ridge R^2 decoding (mount_roll, mount_pitch, restitution) from 1D-TCN z_hat
      * Paired Traces: High-res time series for Fig. 1
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import mujoco as mj
import numpy as np

from .config import MobileJugglingConfig, load_verified_config
from .coplanner_v2 import (
    BallisticTarget,
    BaseState,
    ImpactSynchronizedCoPlanner,
    InferredPhysics,
    SpatiallyConstrainedScenario,
    build_benchmark_scenarios,
)
from .low_level_ik import HitCommand, IKLowLevelController
from .model import apply_mounting_bias_quat, build_mobile_7dof_model
from .rl_juggle_v2_env import ACTOR_OBS_DIM, HIST_FEAT_DIM, HIST_LEN, HIST_STRIDE
from .rl_policy import ClassicalRLSBias7DoFController
from .train_rl_v2 import LATENT_DIM, NumpyDirectJointPolicy


# ---------------------------------------------------------------------------
# Statistics helpers (Wilson 95% CI, exact paired McNemar, Holm-Bonferroni, Cohen's h)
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


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s * (0.5 ** n))


def cohens_h(p1: float, p2: float) -> float:
    return 2.0 * (math.asin(math.sqrt(max(0.0, min(1.0, p1)))) - math.asin(math.sqrt(max(0.0, min(1.0, p2)))))


def holm_bonferroni(p_vals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


# ---------------------------------------------------------------------------
# Episode mismatch & result structures
# ---------------------------------------------------------------------------


@dataclass
class EpisodeMismatch:
    mount_roll_deg: float = 0.0
    mount_pitch_deg: float = 0.0
    dampratio_delta: float = 0.0
    friction_delta: float = 0.0
    pd_scale: float = 1.0
    arm_lag_steps: int = 1          # 5 ms at 200 Hz
    sway_scale: float = 1.0
    obs_bias_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    aero_acc_xy: Tuple[float, float] = (0.0, 0.0)  # unmodeled lateral spin/Magnus/gust accel [m/s^2]
    obs_delay_mean_ms: float = 10.0
    obs_delay_std_ms: float = 3.0
    obs_drop_prob: float = 0.03
    occlude_window_s: Optional[Tuple[float, float]] = None
    # Optional mid-episode non-stationary physical shock (e.g. slipping paddle clamp / ball swap)
    shock_time_s: Optional[float] = None
    shock_roll_deg: float = 0.0
    shock_pitch_deg: float = 0.0
    shock_dampratio_delta: float = 0.0
    shock_aero_acc_xy: Optional[Tuple[float, float]] = None


@dataclass
class EpisodeResult:
    scenario: str
    upper_mode: str
    lower_mode: str
    seed: int
    bias_deg: float
    survived: bool
    tube_compliant: bool
    maneuver_completed: bool
    post_maneuver_hits: int
    joint_success: bool
    total_hits: int
    drop_time_s: Optional[float]
    pos_rmse_cm: float
    yaw_rmse_deg: float
    max_dev_cm: float
    mean_land_err_cm: float
    mean_T_flight_s: float
    T_low_accel_s: Optional[float]
    T_high_accel_s: Optional[float]
    sigma_low_accel_cm: Optional[float]
    sigma_high_accel_cm: Optional[float]
    coplan_ms_med: float
    lower_ms_med: float
    bounce_err_cm: List[float]


# ---------------------------------------------------------------------------
# Direct 7-DoF Joint-Velocity CPU Runtime Wrapper (Exact match with MJX Env)
# ---------------------------------------------------------------------------


def _ballistic_intercept_np(p_b: np.ndarray, v_b: np.ndarray, z_nom: float, g: float, cd: float) -> Tuple[np.ndarray, float]:
    z0 = float(p_b[2]) - z_nom
    vz = float(v_b[2])
    disc = max(vz * vz + 2.0 * g * z0, 0.0)
    ttc = max(0.0, min(0.75, (vz + math.sqrt(disc)) / g))
    sp = float(np.linalg.norm(v_b))
    drag_f = 1.0 / (1.0 + 0.5 * cd * sp * ttc)
    px = max(-0.22, min(0.22, float(p_b[0]) + float(v_b[0]) * ttc * drag_f))
    py = max(-0.68, min(-0.28, float(p_b[1]) + float(v_b[1]) * ttc * drag_f))
    return np.array([px, py], dtype=np.float32), ttc


class DirectJointVelRunner:
    """200 Hz deployable CPU wrapper matching `DirectJointVelJuggleEnv` observation & velocity action."""

    def __init__(self, policy: NumpyDirectJointPolicy, cfg: MobileJugglingConfig, q_min: np.ndarray, q_max: np.ndarray) -> None:
        self.policy = policy
        self.cfg = cfg
        self.q_nom = np.asarray(cfg.arm.right_prepare_rad, dtype=np.float32)
        self.q_min = np.asarray(q_min, dtype=np.float32)
        self.q_max = np.asarray(q_max, dtype=np.float32)
        self.vmax = np.deg2rad(np.asarray(cfg.arm.vmax_deg_s, dtype=np.float32))
        self.max_ref_err = self.vmax * np.float32(0.025)
        self.nom_xyz = np.array([cfg.arm.nom_x_m, cfg.arm.nom_y_m, cfg.arm.nom_z_m], dtype=np.float32)
        self.g = float(cfg.ball.gravity_m_s2)
        self.cd = float(cfg.ball.drag_coeff_inv_m)
        self.dt = np.float32(0.005)
        self.reset(self.q_nom)

    def reset(self, q0: np.ndarray) -> None:
        self.q_ref = np.asarray(q0, dtype=np.float32).copy()
        self.prev_action = np.zeros(7, dtype=np.float32)
        self.hist_buf = np.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=np.float32)
        self.prev_hist_ball_v_w = np.zeros(3, dtype=np.float32)
        self._hist_inited = False
        self._tick = 0
        self.last_z = np.zeros(LATENT_DIM, dtype=np.float32)

    def step(
        self,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        p_pad_b: np.ndarray,
        v_pad_b: np.ndarray,
        n_pad_b: np.ndarray,
        p_ball_now_b: np.ndarray,
        v_ball_now_b: np.ndarray,
        v_ball_now_w: np.ndarray,
        base_psi: float,
        obs_age_s: float,
        v_base: np.ndarray,
        target: BallisticTarget,
    ) -> np.ndarray:
        q = np.asarray(q_meas, dtype=np.float32)
        dq = np.asarray(dq_meas, dtype=np.float32)
        p_hit_xy, ttc = _ballistic_intercept_np(p_ball_now_b, v_ball_now_b, float(self.nom_xyz[2]), self.g, self.cd)
        obs_age = float(np.clip(obs_age_s, 0.0, 0.20))
        v_out_shift = np.asarray(target.v_out_des_body, dtype=np.float32) - np.array([0.0, 0.0, 2.55], dtype=np.float32)

        actor_obs = np.concatenate(
            [
                q - self.q_nom,
                dq / self.vmax,
                (self.q_ref - q) * 10.0,
                self.prev_action,
                (p_pad_b - self.nom_xyz) * 5.0,
                np.clip(v_pad_b, -3.0, 3.0),
                (n_pad_b - np.array([0.0, 0.0, 1.0], dtype=np.float32)) * 5.0,
                (p_ball_now_b - self.nom_xyz) * 3.0,
                v_ball_now_b / 3.0,
                (p_ball_now_b - p_pad_b) * 5.0,
                np.array([obs_age / 0.15], dtype=np.float32),
                np.asarray(v_base, dtype=np.float32),
                (p_hit_xy - self.nom_xyz[:2]) * 5.0,
                np.array([ttc / 0.5], dtype=np.float32),
                (np.asarray(target.p_next_body_xy, dtype=np.float32) - self.nom_xyz[:2]) * 5.0,
                np.array([(float(target.t_flight_s) - 0.52) / 0.12], dtype=np.float32),
                v_out_shift,
            ]
        ).astype(np.float32)

        # Pure 33-D raw deployable trajectory history (matches DirectJointVelJuggleEnv v4!)
        hist_frame = np.concatenate(
            [
                (p_ball_now_b - self.nom_xyz) * 3.0,
                v_ball_now_b / 3.0,
                (p_pad_b - self.nom_xyz) * 5.0,
                (n_pad_b - np.array([0.0, 0.0, 1.0], dtype=np.float32)) * 5.0,
                q - self.q_nom,
                self.prev_action,
                np.asarray(v_base, dtype=np.float32),
                v_out_shift,
                np.array([obs_age / 0.15], dtype=np.float32),
            ]
        ).astype(np.float32)

        if not self._hist_inited:
            self.hist_buf[:] = hist_frame[None, :]
            self._hist_inited = True
            recomp = True
        elif (self._tick % HIST_STRIDE) == 0:
            self.hist_buf[:-1] = self.hist_buf[1:]
            self.hist_buf[-1] = hist_frame
            recomp = True
        else:
            recomp = False

        act = self.policy.act(actor_obs, self.hist_buf, recompute_z=recomp)
        if self.policy.use_history:
            self.last_z = self.policy._cached_z.copy()

        desired_dq = act * self.vmax
        q_ref_raw = self.q_ref + desired_dq * self.dt
        q_lo = np.maximum(self.q_min, q - self.max_ref_err)
        q_hi = np.minimum(self.q_max, q + self.max_ref_err)
        self.q_ref = np.clip(q_ref_raw, q_lo, q_hi).astype(np.float32)
        self.prev_action = act.copy()
        self._tick += 1
        return self.q_ref.copy()


# ---------------------------------------------------------------------------
# Single-Episode 1 kHz Full-Physics Rollout
# ---------------------------------------------------------------------------


def run_episode_v2(
    scenario: SpatiallyConstrainedScenario,
    upper_mode: str,
    lower_mode: str,
    seed: int,
    *,
    mismatch: Optional[EpisodeMismatch] = None,
    rl_ckpt_path: Optional[Path] = None,
    record_trace: bool = False,
    record_latent: bool = False,
) -> Tuple[EpisodeResult, Optional[Dict[str, Any]]]:
    cfg = load_verified_config()
    mm = mismatch or EpisodeMismatch()
    rng = np.random.default_rng(seed)

    model, ids = build_mobile_7dof_model(cfg)
    # Apply physical mounting bias on rubber mesh geom_quat (invisible to right_ee_site nominal FK!)
    if abs(mm.mount_roll_deg) > 1e-9 or abs(mm.mount_pitch_deg) > 1e-9:
        model.geom_quat[ids["racket_geom"]] = apply_mounting_bias_quat(
            ids["racket_geom_quat_nom"],
            math.radians(mm.mount_roll_deg),
            math.radians(mm.mount_pitch_deg),
        )
    # Apply contact & PD mismatch
    model.pair_solref[0, 1] = cfg.ball.pair_solref_dampratio + mm.dampratio_delta
    fric = max(0.04, cfg.ball.pair_friction[0] + mm.friction_delta)
    model.pair_friction[0, 0] = fric
    model.pair_friction[0, 1] = fric
    model.actuator_gainprm[ids["arm_act"], 0] *= mm.pd_scale
    model.actuator_biasprm[ids["arm_act"], 1] *= mm.pd_scale
    model.actuator_biasprm[ids["arm_act"], 2] *= mm.pd_scale

    data = mj.MjData(model)
    q0 = np.asarray(cfg.arm.right_prepare_rad, dtype=np.float64)
    data.qpos[ids["base_q"]] = 0.0
    data.qpos[ids["arm_q"]] = q0
    bx0 = cfg.arm.nom_x_m + float(rng.uniform(-0.025, 0.025))
    by0 = cfg.arm.nom_y_m + float(rng.uniform(-0.025, 0.025))
    bz0 = cfg.arm.nom_z_m + 0.34
    data.qpos[ids["ball_q"] : ids["ball_q"] + 3] = [bx0, by0, bz0]
    data.qpos[ids["ball_q"] + 3 : ids["ball_q"] + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    data.ctrl[ids["base_act"]] = 0.0
    data.ctrl[ids["arm_act"]] = q0
    mj.mj_forward(model, data)

    # Upper planner (50 Hz)
    planner = ImpactSynchronizedCoPlanner(cfg, mode=upper_mode, seed=seed + 1000)

    # Lower controller (200 Hz)
    rl_runner: Optional[DirectJointVelRunner] = None
    ik_ctrl = None
    if lower_mode in ("inter_hist", "proprio_rma", "dr_memless", "no_dr"):
        assert rl_ckpt_path is not None, f"Missing rl_ckpt_path for {lower_mode}"
        pol = NumpyDirectJointPolicy.from_checkpoint(rl_ckpt_path)
        rl_runner = DirectJointVelRunner(pol, cfg, ids["arm_qmin"], ids["arm_qmax"])
        rl_runner.reset(q0)
    elif lower_mode == "ik_low":
        ik_ctrl = IKLowLevelController(model, ids, cfg.arm)
        ik_ctrl.reset(q0)
    elif lower_mode in ("ik_rls", "ik_rls_deploy"):
        ik_ctrl = ClassicalRLSBias7DoFController(model, ids, cfg)
        ik_ctrl.reset(q0)
    else:
        raise ValueError(f"Unknown lower_mode: {lower_mode}")

    # Exact 1 ms base FOPDT rings & 2.2 Hz dynamic sway
    b = cfg.base
    d_vx = max(1, int(round(b.delay_vx_s / 0.001)))
    d_vy = max(1, int(round(b.delay_vy_s / 0.001)))
    d_wz = max(1, int(round(b.delay_wz_s / 0.001)))
    ring_vx = deque([0.0] * d_vx, maxlen=d_vx)
    ring_vy = deque([0.0] * d_vy, maxlen=d_vy)
    ring_wz = deque([0.0] * d_wz, maxlen=d_wz)

    base = BaseState()
    sw_ang = np.zeros(2, dtype=np.float64)
    sw_vel = np.zeros(2, dtype=np.float64)
    wn = 2.0 * math.pi * cfg.dist.sway_freq_hz
    zeta = cfg.dist.sway_damping_ratio
    k_sw = math.radians(cfg.dist.sway_gain_deg_per_mps2) * mm.sway_scale

    # Actuator lag ring (200 Hz ticks: 0..15 ms)
    arm_lag = max(0, min(3, int(mm.arm_lag_steps)))
    arm_ring = deque([q0.copy()] * (arm_lag + 1), maxlen=arm_lag + 1)

    # Delayed 90.9 Hz (every 11 ms) noisy ball observation queue + deployable vision trigger state
    obs_queue: deque = deque()
    obs_bias = np.asarray(mm.obs_bias_xyz, dtype=np.float64)
    p_ball_obs_w = data.qpos[ids["ball_q"] : ids["ball_q"] + 3].copy() + obs_bias
    v_ball_obs_w = np.zeros(3, dtype=np.float64)
    prev_obs_vz = 0.0
    last_vis_hit_ms = -500
    obs_t_s = 0.0
    aero_acc_now = np.array([mm.aero_acc_xy[0], mm.aero_acc_xy[1], 0.0], dtype=np.float64)

    # Bookkeeping
    u_base_cmd = (0.0, 0.0, 0.0)
    cur_target: Optional[BallisticTarget] = None
    cur_ik_cmd: Optional[HitCommand] = None
    t_plan_s = 0.0
    in_contact = False
    last_hit_ms = -500
    hit_count = 0
    post_maneuver_hits = 0
    hit_target_xy = np.array([cfg.arm.nom_x_m, cfg.arm.nom_y_m], dtype=np.float64)
    bounce_errs: List[float] = []
    flight_times: List[float] = []
    coplan_ms_list: List[float] = []
    lower_ms_list: List[float] = []
    T_low_acc: List[float] = []
    T_high_acc: List[float] = []
    sig_low_acc: List[float] = []
    sig_high_acc: List[float] = []

    pos_err_sq: List[float] = []
    yaw_err_sq: List[float] = []
    max_dev_m = 0.0
    survived = True
    drop_time_s: Optional[float] = None
    maneuver_completed = False

    trace_t, trace_dev, trace_bx, trace_by, trace_ball_bx, trace_ball_by, trace_T, trace_acc = [], [], [], [], [], [], [], []
    trace_ax_hat, trace_ay_hat = [], []
    latent_samples: List[np.ndarray] = []
    phys_hat_samples: List[List[float]] = []
    ik_dn_samples: List[List[float]] = []
    # Upward 50 Hz EMA-smoothed inferred physics channel for Bidirectional BiSync-CoPlan (`full_bidir`)
    ema_roll = 0.0
    ema_pitch = 0.0
    ema_ax_w = 0.0
    ema_ay_w = 0.0
    ema_e = float(cfg.ball.restitution_mean)

    total_ms = int(round(scenario.total_duration_s * 1000.0))
    man_end_ms = int(round(scenario.maneuver_end_s * 1000.0))
    a_cfg = cfg.arm
    g = cfg.ball.gravity_m_s2
    cd = cfg.ball.drag_coeff_inv_m
    m_ball = cfg.ball.mass_kg

    shock_applied = False
    for ms in range(total_ms):
        t_s = ms * 0.001

        # Optional mid-episode non-stationary physical shock (e.g. paddle clamp slip / ball swap / wind shift)
        if (not shock_applied) and (mm.shock_time_s is not None) and (t_s >= mm.shock_time_s):
            shock_applied = True
            model.geom_quat[ids["racket_geom"]] = apply_mounting_bias_quat(
                ids["racket_geom_quat_nom"],
                math.radians(mm.shock_roll_deg),
                math.radians(mm.shock_pitch_deg),
            )
            model.pair_solref[0, 1] = cfg.ball.pair_solref_dampratio + mm.shock_dampratio_delta
            if mm.shock_aero_acc_xy is not None:
                aero_acc_now = np.array([mm.shock_aero_acc_xy[0], mm.shock_aero_acc_xy[1], 0.0], dtype=np.float64)

        # 1. Sample 90.9 Hz noisy ball observation with configurable delay, drops & mid-flight occlusion
        occluded = (mm.occlude_window_s is not None) and (mm.occlude_window_s[0] <= t_s <= mm.occlude_window_s[1])
        if (ms % 11 == 0) and (not occluded) and (rng.random() >= mm.obs_drop_prob):
            p_true = data.qpos[ids["ball_q"] : ids["ball_q"] + 3].copy()
            v_true = data.qvel[ids["ball_dq"] : ids["ball_dq"] + 3].copy()
            p_n = p_true + obs_bias + rng.normal(0.0, cfg.dist.obs_pos_noise_std_m, 3)
            v_n = v_true + rng.normal(0.0, 0.025, 3)
            delay_ms = int(round(max(4.0, min(35.0, rng.normal(mm.obs_delay_mean_ms, mm.obs_delay_std_ms)))))
            obs_queue.append((ms + delay_ms, p_n, v_n, t_s))
        while obs_queue and obs_queue[0][0] <= ms:
            _, p_cand, v_cand, t_cand = obs_queue.popleft()
            if t_cand >= obs_t_s:
                if lower_mode == "ik_rls_deploy" and ik_ctrl is not None and cur_ik_cmd is not None:
                    if prev_obs_vz < -0.5 and float(v_cand[2]) > 1.0 and (ms - last_vis_hit_ms >= 250):
                        last_vis_hit_ms = ms
                        ik_ctrl.notify_contact(step_idx=ms // 5, base=base, obs_ball_p=p_cand, cmd=cur_ik_cmd)
                prev_obs_vz = float(v_cand[2])
                p_ball_obs_w, v_ball_obs_w, obs_t_s = p_cand, v_cand, t_cand

        # 2. Upper Co-Planner at 50 Hz (every 20 ms) — forward-compensate known camera timestamp age (up to 0.20 s)
        if ms % 20 == 0:
            obs_age_plan = max(0.0, min(0.20, t_s - obs_t_s))
            latent_phys_msg: Optional[InferredPhysics] = None
            ax_extrap, ay_extrap = 0.0, 0.0
            if upper_mode == "full_bidir" and rl_runner is not None and rl_runner.policy.use_history:
                dec = rl_runner.policy.decode_physics(rl_runner.last_z)
                c_u, s_u = math.cos(base.psi), math.sin(base.psi)
                ax_w_raw = c_u * dec["aero_body_x"] - s_u * dec["aero_body_y"]
                ay_w_raw = s_u * dec["aero_body_x"] + c_u * dec["aero_body_y"]
                alpha_ema = 0.22
                ema_roll = (1.0 - alpha_ema) * ema_roll + alpha_ema * dec["mount_roll_rad"]
                ema_pitch = (1.0 - alpha_ema) * ema_pitch + alpha_ema * dec["mount_pitch_rad"]
                ema_ax_w = (1.0 - alpha_ema) * ema_ax_w + alpha_ema * ax_w_raw
                ema_ay_w = (1.0 - alpha_ema) * ema_ay_w + alpha_ema * ay_w_raw
                ema_e = (1.0 - alpha_ema) * ema_e + alpha_ema * dec["e_eff"]
                # Proposition 2 block-triangular observability gates:
                # continuous aero curvature is observable after 0.20 s of flight; contact (bias, e) activates after Hit 1.
                conf_a = min(1.0, max(0.0, (t_s - 0.20) / 0.25))
                conf_c = 1.0 if hit_count >= 1 else 0.0
                latent_phys_msg = InferredPhysics(
                    mount_roll_rad=ema_roll,
                    mount_pitch_rad=ema_pitch,
                    aero_acc_w_xy=(ema_ax_w, ema_ay_w),
                    e_eff=ema_e,
                    obs_age_s=obs_age_plan,
                    confidence=conf_a,
                    contact_confidence=conf_c,
                )
                am_e = math.hypot(conf_a * ema_ax_w, conf_a * ema_ay_w)
                gate_e = min(1.0, max(0.0, (am_e - 0.26) / 0.20))
                ax_extrap = conf_a * ema_ax_w * gate_e
                ay_extrap = conf_a * ema_ay_w * gate_e
            sp_o = float(np.linalg.norm(v_ball_obs_w))
            a_o = np.array([ax_extrap - cd * sp_o * v_ball_obs_w[0], ay_extrap - cd * sp_o * v_ball_obs_w[1], -g - cd * sp_o * v_ball_obs_w[2]])
            p_ball_now_est = p_ball_obs_w + v_ball_obs_w * obs_age_plan + 0.5 * a_o * (obs_age_plan ** 2)
            v_ball_now_est = v_ball_obs_w + a_o * obs_age_plan
            out = planner.plan(t_s, base, p_ball_now_est, v_ball_now_est, scenario, latent_phys=latent_phys_msg)
            u_base_cmd = out.u_base_cmd
            cur_target = out.target
            t_plan_s = t_s
            # Classical IK baseline freezes its own HitCommand in the final 45 ms pre-contact & 80 ms post-contact
            if ik_ctrl is not None:
                z_bc = a_cfg.nom_z_m + cfg.ball.radius_m + a_cfg.racket_half_thickness_m
                c_i, s_i = math.cos(base.psi), math.sin(base.psi)
                n_w_i = np.array([
                    c_i * cur_target.n_nom_body[0] - s_i * cur_target.n_nom_body[1],
                    s_i * cur_target.n_nom_body[0] + c_i * cur_target.n_nom_body[1],
                    cur_target.n_nom_body[2],
                ], dtype=np.float64)
                cand_hc = HitCommand(
                    p_hit_body=cur_target.p_hit_pred_body.copy(),
                    t_hit=t_plan_s + float(cur_target.t_hit_s),
                    p_next_world_xy=cur_target.p_next_world_xy.copy(),
                    p_next_body_xy=cur_target.p_next_body_xy.copy(),
                    target_flight_time_s=float(cur_target.t_flight_s),
                    n_nom_world=n_w_i,
                    n_nom_body=cur_target.n_nom_body.copy(),
                    vz_nom_arm=float(cur_target.vz_arm_nom),
                )
                ttg_prev = (cur_ik_cmd.t_hit - t_s) if cur_ik_cmd is not None else 1.0
                can_replan_ik = (
                    (cur_ik_cmd is None)
                    or (
                        ((ms - last_hit_ms) > 80)
                        and ((ttg_prev > 0.045) or (ttg_prev < -0.04))
                        and ((p_ball_obs_w[2] > z_bc + 0.03) or (v_ball_obs_w[2] < -0.1))
                    )
                )
                if can_replan_ik:
                    cur_ik_cmd = cand_hc
            coplan_ms_list.append(out.solve_time_ms)
            acc_mag = math.hypot(base.ax, base.ay)
            if t_s >= scenario.pre_juggle_s:
                if acc_mag < 0.45:
                    T_low_acc.append(out.target.t_flight_s)
                    sig_low_acc.append(out.sigma_major_cm)
                elif acc_mag >= 1.35:
                    T_high_acc.append(out.target.t_flight_s)
                    sig_high_acc.append(out.sigma_major_cm)

        # 3. Lower 7-DoF Arm Controller at 200 Hz (every 5 ms)
        if ms % 5 == 0 and cur_target is not None:
            t_l0 = time.perf_counter()
            q_meas = data.qpos[ids["arm_q"]].copy()
            dq_meas = data.qvel[ids["arm_dq"]].copy()

            if rl_runner is not None:
                c, s = math.cos(base.psi), math.sin(base.psi)
                p_ee_w = data.site_xpos[ids["ee_site"]]
                R_ee_w = data.site_xmat[ids["ee_site"]].reshape(3, 3)
                n_ee_w = R_ee_w[:, 2]
                p_pad_b = np.array([c * (p_ee_w[0] - base.x) + s * (p_ee_w[1] - base.y), -s * (p_ee_w[0] - base.x) + c * (p_ee_w[1] - base.y), p_ee_w[2]], dtype=np.float32)
                n_pad_b = np.array([c * n_ee_w[0] + s * n_ee_w[1], -s * n_ee_w[0] + c * n_ee_w[1], n_ee_w[2]], dtype=np.float32)
                cvel_w = data.cvel[ids["racket_body"], 3:6]
                vpb_w = base.paddle_world_vel_from_base(p_pad_b[:2])
                dv_w = cvel_w - vpb_w
                v_pad_b = np.array([c * dv_w[0] + s * dv_w[1], -s * dv_w[0] + c * dv_w[1], dv_w[2]], dtype=np.float32)

                # Shared causal age-compensated ball estimate (exact match with DirectJointVelJuggleEnv!)
                obs_age_rl = max(0.0, min(0.20, t_s - obs_t_s))
                sp_r = float(np.linalg.norm(v_ball_obs_w))
                a_r = np.array([-cd * sp_r * v_ball_obs_w[0], -cd * sp_r * v_ball_obs_w[1], -g - cd * sp_r * v_ball_obs_w[2]], dtype=np.float64)
                p_ball_now_w = p_ball_obs_w + v_ball_obs_w * obs_age_rl + 0.5 * a_r * (obs_age_rl ** 2)
                v_ball_now_w = v_ball_obs_w + a_r * obs_age_rl

                dx_b = p_ball_now_w[0] - base.x
                dy_b = p_ball_now_w[1] - base.y
                p_ball_now_b = np.array([c * dx_b + s * dy_b, -s * dx_b + c * dy_b, p_ball_now_w[2]], dtype=np.float32)
                v_bw_rot = np.array([c * v_ball_now_w[0] + s * v_ball_now_w[1], -s * v_ball_now_w[0] + c * v_ball_now_w[1], v_ball_now_w[2]], dtype=np.float32)
                v_ball_now_b = v_bw_rot - np.array([base.vx - base.wz * p_ball_now_b[1], base.vy + base.wz * p_ball_now_b[0], 0.0], dtype=np.float32)

                q_cmd = rl_runner.step(
                    q_meas, dq_meas, p_pad_b, v_pad_b, n_pad_b,
                    p_ball_now_b, v_ball_now_b, v_ball_now_w, base.psi,
                    obs_age_rl,
                    np.array([base.vx, base.vy, base.wz], dtype=np.float32),
                    cur_target,
                )
                if record_latent and hit_count >= 3 and (ms % 100 == 0):
                    latent_samples.append(rl_runner.last_z.copy())
                    dec_l = rl_runner.policy.decode_physics(rl_runner.last_z)
                    c_l, s_l = math.cos(base.psi), math.sin(base.psi)
                    ax_wl = c_l * dec_l["aero_body_x"] - s_l * dec_l["aero_body_y"]
                    ay_wl = s_l * dec_l["aero_body_x"] + c_l * dec_l["aero_body_y"]
                    phys_hat_samples.append([
                        math.degrees(dec_l["mount_roll_rad"]),
                        math.degrees(dec_l["mount_pitch_rad"]),
                        dec_l["dampratio_delta"],
                        ax_wl,
                        ay_wl,
                    ])
            else:
                # Classical IK / IK-RLS baseline consumes properly held HitCommand
                assert cur_ik_cmd is not None
                if lower_mode == "ik_low":
                    q_cmd = ik_ctrl.step(q_meas, cur_ik_cmd, t_s, float(v_ball_obs_w[2]))
                else:
                    q_cmd = ik_ctrl.step(
                        step_idx=ms // 5, q_arm_meas=q_meas, dq_arm_meas=dq_meas, base=base,
                        obs_ball_p=p_ball_obs_w, obs_ball_v=v_ball_obs_w,
                        cmd=cur_ik_cmd, t_now=t_s,
                    )
                    if record_latent and hit_count >= 3 and (ms % 100 == 0):
                        # dn_hat = [dn_x, dn_y] ~= [pitch_rad, -roll_rad]
                        ik_dn_samples.append([
                            -math.degrees(float(ik_ctrl.dn_hat[1])),
                            math.degrees(float(ik_ctrl.dn_hat[0])),
                        ])
            lower_ms_list.append((time.perf_counter() - t_l0) * 1000.0)
            arm_ring.append(np.asarray(q_cmd, dtype=np.float64))

        # 4. Advance exact 1 kHz omnidirectional base FOPDT + dynamic sway
        ring_vx.append(u_base_cmd[0])
        ring_vy.append(u_base_cmd[1])
        ring_wz.append(u_base_cmd[2])
        uvx, uvy, uwz = ring_vx[0], ring_vy[0], ring_wz[0]

        dvx_r = (b.gain_vx * uvx - base.vx) / b.tc_vx_s
        dvy_r = (b.gain_vy * uvy - base.vy) / b.tc_vy_s
        dwz_r = (b.gain_wz * uwz - base.wz) / b.tc_wz_s
        ax = max(-b.a_brake_x_m_s2 if base.vx * dvx_r < 0 else -b.a_acc_x_m_s2, min(b.a_brake_x_m_s2 if base.vx * dvx_r < 0 else b.a_acc_x_m_s2, dvx_r))
        ay = max(-b.a_brake_y_m_s2 if base.vy * dvy_r < 0 else -b.a_acc_y_m_s2, min(b.a_brake_y_m_s2 if base.vy * dvy_r < 0 else b.a_acc_y_m_s2, dvy_r))
        aw = max(-b.alpha_brake_rad_s2 if base.wz * dwz_r < 0 else -b.alpha_acc_rad_s2, min(b.alpha_brake_rad_s2 if base.wz * dwz_r < 0 else b.alpha_acc_rad_s2, dwz_r))
        base.ax, base.ay, base.az = ax, ay, aw
        vx_n = base.vx + ax * 0.001
        vy_n = base.vy + ay * 0.001
        wz_n = base.wz + aw * 0.001
        psi_m = base.psi + 0.5 * (base.wz + wz_n) * 0.001
        cm, sm = math.cos(psi_m), math.sin(psi_m)
        base.x += (cm * 0.5 * (base.vx + vx_n) - sm * 0.5 * (base.vy + vy_n)) * 0.001
        base.y += (sm * 0.5 * (base.vx + vx_n) + cm * 0.5 * (base.vy + vy_n)) * 0.001
        base.psi += 0.5 * (base.wz + wz_n) * 0.001
        base.vx, base.vy, base.wz = vx_n, vy_n, wz_n

        u_sw = np.array([-k_sw * ay, k_sw * ax], dtype=np.float64)
        sw_acc = wn * wn * (u_sw - sw_ang) - 2.0 * zeta * wn * sw_vel
        sw_vel += sw_acc * 0.001
        sw_ang = np.clip(sw_ang + sw_vel * 0.001, -0.06, 0.06)

        # 5. Step 1 kHz MuJoCo with quadratic air drag + optional unmodeled lateral spin/wind force
        data.ctrl[ids["base_act"]] = [base.x, base.y, sw_ang[0], sw_ang[1], base.psi]
        data.ctrl[ids["arm_act"]] = arm_ring[0]
        vb = data.qvel[ids["ball_dq"] : ids["ball_dq"] + 3]
        sp = float(np.linalg.norm(vb))
        data.xfrc_applied[ids["ball_body"], :3] = -(m_ball * cd * sp) * vb + m_ball * aero_acc_now
        mj.mj_step(model, data)

        # 6. Check exact MuJoCo ball-paddle contact & ball/spatial-tube status
        p_bw = data.qpos[ids["ball_q"] : ids["ball_q"] + 3]
        contact_now = (data.ncon > 0) and any(data.contact[ci].dist < 1e-4 for ci in range(data.ncon))

        p_bb_xy = base.world_to_body_xy(p_bw)
        if contact_now and (not in_contact) and (ms - last_hit_ms >= 250):
            if hit_count > 0:
                dt_fl = (ms - last_hit_ms) * 0.001
                flight_times.append(dt_fl)
                bounce_errs.append(float(np.linalg.norm(p_bb_xy - hit_target_xy)) * 100.0)
            hit_count += 1
            if ms >= man_end_ms:
                post_maneuver_hits += 1
            last_hit_ms = ms
            if cur_target is not None:
                hit_target_xy = cur_target.p_next_body_xy.copy()
                if lower_mode == "ik_rls" and ik_ctrl is not None and cur_ik_cmd is not None:
                    ik_ctrl.notify_contact(step_idx=ms // 5, base=base, obs_ball_p=p_ball_obs_w, cmd=cur_ik_cmd)
        in_contact = contact_now

        # Tracking & spatial tube deviation
        ref = scenario.ref_at(t_s)
        dev = math.hypot(base.x - ref.x, base.y - ref.y)
        max_dev_m = max(max_dev_m, dev)
        epsi = math.atan2(math.sin(base.psi - ref.psi), math.cos(base.psi - ref.psi))
        if ms % 10 == 0:
            pos_err_sq.append(dev * dev)
            yaw_err_sq.append(epsi * epsi)
            if record_trace:
                trace_t.append(t_s)
                trace_dev.append(dev)
                trace_bx.append(base.x)
                trace_by.append(base.y)
                trace_ball_bx.append(float(p_bb_xy[0]))
                trace_ball_by.append(float(p_bb_xy[1]))
                trace_T.append(float(cur_target.t_flight_s) if cur_target else cfg.ball.nom_flight_time_s)
                trace_acc.append(math.hypot(base.ax, base.ay))
                trace_ax_hat.append(float(ema_ax_w))
                trace_ay_hat.append(float(ema_ay_w))

        # Check maneuver completion within 0.65 s of maneuver_end
        if man_end_ms <= ms <= man_end_ms + 650:
            ref_end = scenario.ref_at(scenario.maneuver_end_s)
            d_end = math.hypot(base.x - ref_end.x, base.y - ref_end.y)
            e_end = abs(math.atan2(math.sin(base.psi - ref_end.psi), math.cos(base.psi - ref_end.psi)))
            if d_end <= 0.16 and math.degrees(e_end) <= 12.0:
                maneuver_completed = True

        # Check ball survival & 3D spatial clearance bounds (overhead doorway ceiling + safe arm capture box)
        z_ceil_now = scenario.ceiling_at(t_s)
        if (
            p_bw[2] < 0.76
            or p_bw[2] > z_ceil_now
            or p_bb_xy[0] < a_cfg.x_min_m - 0.055
            or p_bb_xy[0] > a_cfg.x_max_m + 0.055
            or p_bb_xy[1] < a_cfg.y_min_m - 0.055
            or p_bb_xy[1] > a_cfg.y_max_m + 0.055
        ):
            survived = False
            drop_time_s = t_s
            break

    tube_compliant = max_dev_m <= scenario.tube_half_width_m
    if scenario.kind == "stationary":
        maneuver_completed = True
        joint_success = bool(survived and tube_compliant and (hit_count >= 10))
    else:
        joint_success = bool(survived and tube_compliant and maneuver_completed and (post_maneuver_hits >= 5))

    res = EpisodeResult(
        scenario=scenario.name,
        upper_mode=upper_mode,
        lower_mode=lower_mode,
        seed=seed,
        bias_deg=math.hypot(mm.mount_roll_deg, mm.mount_pitch_deg),
        survived=survived,
        tube_compliant=tube_compliant,
        maneuver_completed=maneuver_completed,
        post_maneuver_hits=post_maneuver_hits,
        joint_success=joint_success,
        total_hits=hit_count,
        drop_time_s=drop_time_s,
        pos_rmse_cm=math.sqrt(float(np.mean(pos_err_sq))) * 100.0 if pos_err_sq else 0.0,
        yaw_rmse_deg=math.degrees(math.sqrt(float(np.mean(yaw_err_sq)))) if yaw_err_sq else 0.0,
        max_dev_cm=max_dev_m * 100.0,
        mean_land_err_cm=float(np.mean(bounce_errs)) if bounce_errs else float("nan"),
        mean_T_flight_s=float(np.mean(flight_times)) if flight_times else float("nan"),
        T_low_accel_s=float(np.mean(T_low_acc)) if T_low_acc else None,
        T_high_accel_s=float(np.mean(T_high_acc)) if T_high_acc else None,
        sigma_low_accel_cm=float(np.mean(sig_low_acc)) if sig_low_acc else None,
        sigma_high_accel_cm=float(np.mean(sig_high_acc)) if sig_high_acc else None,
        coplan_ms_med=float(np.median(coplan_ms_list)) if coplan_ms_list else 0.0,
        lower_ms_med=float(np.median(lower_ms_list)) if lower_ms_list else 0.0,
        bounce_err_cm=bounce_errs[:10],
    )
    extra: Optional[Dict[str, Any]] = None
    if record_trace or record_latent:
        extra = {}
        if record_trace:
            extra["trace"] = {
                "t": trace_t, "dev_cm": [d * 100.0 for d in trace_dev],
                "bx": trace_bx, "by": trace_by,
                "ball_bx_cm": [x * 100.0 for x in trace_ball_bx],
                "ball_by_cm": [y * 100.0 for y in trace_ball_by],
                "T_cmd": trace_T, "acc": trace_acc,
                "ax_hat": trace_ax_hat, "ay_hat": trace_ay_hat,
            }
        if record_latent and (latent_samples or ik_dn_samples):
            if latent_samples:
                extra["z_mean"] = np.mean(latent_samples, axis=0).tolist()
            if phys_hat_samples:
                extra["phys_hat_mean"] = np.mean(phys_hat_samples, axis=0).tolist()
            if ik_dn_samples:
                extra["ik_tilt_hat_deg"] = np.mean(ik_dn_samples, axis=0).tolist()
            extra["true_phys"] = [
                mm.mount_roll_deg,
                mm.mount_pitch_deg,
                mm.dampratio_delta,
                mm.aero_acc_xy[0],
                mm.aero_acc_xy[1],
            ]
    return res, extra


def _worker_job(job: Tuple) -> Tuple[EpisodeResult, Optional[Dict[str, Any]]]:
    sc, up_m, lo_m, seed, mm, ckpt, rec_tr, rec_lat = job
    return run_episode_v2(
        sc, up_m, lo_m, seed, mismatch=mm, rl_ckpt_path=ckpt, record_trace=rec_tr, record_latent=rec_lat
    )


def aggregate_results(results: List[EpisodeResult]) -> Dict[str, Any]:
    n = len(results)
    k_j = sum(1 for r in results if r.joint_success)
    k_s = sum(1 for r in results if r.survived)
    k_c = sum(1 for r in results if r.tube_compliant)
    errs = [r.mean_land_err_cm for r in results if not math.isnan(r.mean_land_err_cm)]
    ts = [r.mean_T_flight_s for r in results if not math.isnan(r.mean_T_flight_s)]
    t_lo = [r.T_low_accel_s for r in results if r.T_low_accel_s is not None]
    t_hi = [r.T_high_accel_s for r in results if r.T_high_accel_s is not None]
    s_lo = [r.sigma_low_accel_cm for r in results if r.sigma_low_accel_cm is not None]
    s_hi = [r.sigma_high_accel_cm for r in results if r.sigma_high_accel_cm is not None]

    # Per-bounce curve (indices 0..7 -> Bounces 1..8)
    b_means, b_counts = [], []
    for bi in range(8):
        vals = [r.bounce_err_cm[bi] for r in results if len(r.bounce_err_cm) > bi]
        b_counts.append(len(vals))
        b_means.append(round(float(np.mean(vals)), 3) if vals else None)

    return {
        "n": n,
        "joint_success_rate": k_j / max(1, n),
        "joint_success_ci95": list(wilson_ci_95(k_j, n)),
        "survival_rate": k_s / max(1, n),
        "tube_compliance_rate": k_c / max(1, n),
        "pos_rmse_cm": float(np.mean([r.pos_rmse_cm for r in results])) if n else 0.0,
        "yaw_rmse_deg": float(np.mean([r.yaw_rmse_deg for r in results])) if n else 0.0,
        "max_dev_cm": float(np.mean([r.max_dev_cm for r in results])) if n else 0.0,
        "mean_land_err_cm": float(np.mean(errs)) if errs else float("nan"),
        "mean_T_flight_s": float(np.mean(ts)) if ts else float("nan"),
        "T_low_accel_s": float(np.mean(t_lo)) if t_lo else None,
        "T_high_accel_s": float(np.mean(t_hi)) if t_hi else None,
        "sigma_low_accel_cm": float(np.mean(s_lo)) if s_lo else None,
        "sigma_high_accel_cm": float(np.mean(s_hi)) if s_hi else None,
        "coplan_ms_med": float(np.median([r.coplan_ms_med for r in results])) if n else 0.0,
        "lower_ms_med": float(np.median([r.lower_ms_med for r in results])) if n else 0.0,
        "bounce_err_cm_by_idx": b_means,
        "bounce_counts_by_idx": b_counts,
    }


def _sample_uniform_dr_mismatch(seed: int, bias_deg: float) -> EpisodeMismatch:
    """Unconfounded dynamics DR: identical non-bias mismatch distribution at every bias including 0 deg."""
    rng = np.random.default_rng(seed * 997 + 13)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    return EpisodeMismatch(
        mount_roll_deg=bias_deg * math.cos(ang),
        mount_pitch_deg=bias_deg * math.sin(ang),
        dampratio_delta=float(rng.uniform(-0.015, 0.035)),
        friction_delta=float(rng.uniform(-0.05, 0.08)),
        pd_scale=float(rng.uniform(0.90, 1.10)),
        arm_lag_steps=int(rng.integers(0, 3)),
        sway_scale=float(rng.uniform(0.75, 1.35)),
        obs_bias_xyz=tuple(float(x) for x in rng.uniform(-0.002, 0.002, 3)),
    )


def run_latent_probe(ckpt_dir: Path, out_path: Path, n_episodes: int = 160, workers: int = 16) -> Dict[str, Any]:
    """5-fold CV ridge probe quantifying R^2 of decoding (mount_roll, mount_pitch, restitution) from 1D-TCN z_hat."""
    sc = build_benchmark_scenarios(hard_suite=True)[0]  # Narrow-Reversal (18 cm tube)
    out: Dict[str, Any] = {}
    for mode in ("inter_hist", "proprio_rma"):
        ckpt = ckpt_dir / f"{mode}_best.pkl"
        jobs = []
        for i in range(n_episodes):
            rng = np.random.default_rng(7000 + i)
            b_deg = float(math.sqrt(rng.uniform(0.0, 1.0)) * 3.5)
            mm = _sample_uniform_dr_mismatch(7000 + i, b_deg)
            # Span full physical restitution range e in [0.55, 0.79]
            mm.dampratio_delta = float(rng.uniform(-0.045, 0.075))
            jobs.append((sc, "full", mode, 7000 + i, mm, ckpt, False, True))
        X, Y = [], []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res, extra in ex.map(_worker_job, jobs):
                if extra and "z_mean" in extra:
                    X.append(extra["z_mean"])
                    Y.append(extra["true_phys"])
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.float64)
        # 5-fold cross-validated ridge regression R^2
        r2_by_dim = {}
        names = ["mount_roll_deg", "mount_pitch_deg", "dampratio_delta"]
        n_s = len(X_arr)
        if n_s >= 20:
            lam = 1.0
            preds = np.zeros_like(Y_arr)
            for fold in range(5):
                val_mask = (np.arange(n_s) % 5) == fold
                tr_mask = ~val_mask
                Xtr = np.hstack([X_arr[tr_mask], np.ones((np.sum(tr_mask), 1))])
                Xva = np.hstack([X_arr[val_mask], np.ones((np.sum(val_mask), 1))])
                reg = lam * np.eye(Xtr.shape[1])
                reg[-1, -1] = 0.0
                W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Y_arr[tr_mask])
                preds[val_mask] = Xva @ W
            for j, nm in enumerate(names):
                ss_res = float(np.sum((Y_arr[:, j] - preds[:, j]) ** 2))
                ss_tot = float(np.sum((Y_arr[:, j] - np.mean(Y_arr[:, j])) ** 2))
                r2_by_dim[nm] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)
        out[mode] = {"n_samples": n_s, "cv5_r2": r2_by_dim}
        print(f"[latent_probe] {mode:12s} (n={n_s}): R^2 = {r2_by_dim}", flush=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_latent_probe_v4(ckpt_dir: Path, out_path: Path, n_episodes: int = 200, workers: int = 16) -> Dict[str, Any]:
    """5-fold CV ridge probe decoding (roll, pitch, restitution, aero_x, aero_y) from raw-history 1D-TCN z_hat."""
    sc = build_benchmark_scenarios(hard_suite=True)[0]  # Tight-Reversal (12 cm tube)
    ckpt = ckpt_dir / "inter_hist_best.pkl"
    jobs = []
    for i in range(n_episodes):
        rng = np.random.default_rng(7500 + i)
        b_deg = float(math.sqrt(rng.uniform(0.0, 1.0)) * 5.0)
        mm = _sample_uniform_dr_mismatch(7500 + i, b_deg)
        mm.dampratio_delta = float(rng.uniform(-0.055, 0.085))
        ang_a = float(rng.uniform(0.0, 2.0 * math.pi))
        mag_a = float(math.sqrt(rng.uniform(0.0, 1.0)) * 0.95)
        mm.aero_acc_xy = (mag_a * math.cos(ang_a), mag_a * math.sin(ang_a))
        jobs.append((sc, "full", "inter_hist", 7500 + i, mm, ckpt, False, True))
    X, Y = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res, extra in ex.map(_worker_job, jobs):
            if extra and "z_mean" in extra:
                X.append(extra["z_mean"])
                Y.append(extra["true_phys"])
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    names = ["mount_roll_deg", "mount_pitch_deg", "dampratio_delta", "aero_acc_x", "aero_acc_y"]
    r2_by_dim = {}
    n_s = len(X_arr)
    if n_s >= 20:
        lam = 1.0
        preds = np.zeros_like(Y_arr)
        for fold in range(5):
            val_mask = (np.arange(n_s) % 5) == fold
            tr_mask = ~val_mask
            Xtr = np.hstack([X_arr[tr_mask], np.ones((np.sum(tr_mask), 1))])
            Xva = np.hstack([X_arr[val_mask], np.ones((np.sum(val_mask), 1))])
            reg = lam * np.eye(Xtr.shape[1])
            reg[-1, -1] = 0.0
            W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Y_arr[tr_mask])
            preds[val_mask] = Xva @ W
        for j, nm in enumerate(names):
            ss_res = float(np.sum((Y_arr[:, j] - preds[:, j]) ** 2))
            ss_tot = float(np.sum((Y_arr[:, j] - np.mean(Y_arr[:, j])) ** 2))
            r2_by_dim[nm] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)
    out = {"inter_hist": {"n_samples": n_s, "cv5_r2": r2_by_dim}}
    print(f"[latent_probe_v4] inter_hist (n={n_s}): R^2 = {r2_by_dim}", flush=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        choices=[
            "upper", "upper_sway", "h3_stress", "coupled_phys", "latent_probe", "fig1_traces",
            "upper_v4", "lower_stress_v4", "latent_probe_v4", "fig1_traces_v4",
            "upper_v5", "lower_stress_v5", "coupled_id_v5", "fig1_traces_v5",
        ],
        required=True,
    )
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "upper":
        scens = build_benchmark_scenarios(hard_suite=True)
        upper_modes = ["decoupled", "base_priority", "ball_chasing", "clamped_reactive", "full", "no_impact_sync", "static_set", "fixed_T"]
        ckpt_ours = args.ckpt_dir / "inter_hist_best.pkl"
        jobs = []
        for um in upper_modes:
            for sc in scens:
                for s in range(args.seeds):
                    # Realistic compliant-chassis mobile uncertainty (sway 1.2-2.0x, restitution scatter, friction, PD, lag, 2.0 deg bias)
                    mm = _sample_uniform_dr_mismatch(100 + s, 2.0)
                    rng_u = np.random.default_rng(10000 + s * 17)
                    mm.sway_scale = float(rng_u.uniform(1.3, 2.1))
                    mm.dampratio_delta = float(rng_u.uniform(-0.025, 0.045))
                    jobs.append((sc, um, "inter_hist", 100 + s, mm, ckpt_ours, False, False))
        t0 = time.perf_counter()
        raw: List[EpisodeResult] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_ctrl: Dict[str, Any] = {}
        by_ctrl_task: Dict[str, Dict[str, Any]] = {}
        for um in upper_modes:
            sub = [r for r in raw if r.upper_mode == um]
            by_ctrl[um] = aggregate_results(sub)
            by_ctrl_task[um] = {sc.name: aggregate_results([r for r in sub if r.scenario == sc.name]) for sc in scens}
        # Paired McNemar tests vs `full`
        full_map = {(r.scenario, r.seed): r.joint_success for r in raw if r.upper_mode == "full"}
        p_raw, h_vals = {}, {}
        for um in upper_modes:
            if um == "full":
                continue
            b_cnt = c_cnt = 0
            for r in raw:
                if r.upper_mode == um:
                    f_ok = full_map[(r.scenario, r.seed)]
                    if f_ok and not r.joint_success:
                        b_cnt += 1
                    elif r.joint_success and not f_ok:
                        c_cnt += 1
            p_raw[um] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[um] = cohens_h(by_ctrl["full"]["joint_success_rate"], by_ctrl[um]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        summary = {
            "seeds": args.seeds,
            "scenarios": [sc.name for sc in scens],
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "by_controller": by_ctrl,
            "by_controller_and_task": by_ctrl_task,
            "mcnemar_vs_full_p_holm": p_holm,
            "cohens_h_vs_full": h_vals,
        }
        (args.out_dir / "upper_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for um in upper_modes:
            c = by_ctrl[um]
            print(f"{um:18s} | Joint={c['joint_success_rate']*100:5.1f}% | Surv={c['survival_rate']*100:5.1f}% | Tube={c['tube_compliance_rate']*100:5.1f}% | Err={c['mean_land_err_cm']:4.2f}cm | p_Holm={p_holm.get(um, 1.0):.2e}")

    elif args.suite == "upper_sway":
        # Compliant-chassis elevated-sway stress (sway_scale=2.2) across 3 high-agility tasks + IK-Low check
        scens_all = build_benchmark_scenarios(hard_suite=True)
        scens = [scens_all[1], scens_all[4], scens_all[5]]  # Sharp-Pivot, Chicane-Sprint, Double-Reversal
        upper_modes = ["full", "static_set", "fixed_T", "no_impact_sync"]
        ckpt_ours = args.ckpt_dir / "inter_hist_best.pkl"
        jobs = []
        for um in upper_modes:
            for sc in scens:
                for s in range(args.seeds):
                    mm = _sample_uniform_dr_mismatch(300 + s, 2.0)
                    mm.sway_scale = 2.2
                    jobs.append((sc, um, "inter_hist", 300 + s, mm, ckpt_ours, False, False))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_ctrl, by_task = {}, {}
        for um in upper_modes:
            sub = [r for r in raw if r.upper_mode == um]
            by_ctrl[um] = aggregate_results(sub)
            by_task[um] = {sc.name: aggregate_results([r for r in sub if r.scenario == sc.name]) for sc in scens}
        full_map = {(r.scenario, r.seed): r.joint_success for r in raw if r.upper_mode == "full"}
        p_raw, h_vals = {}, {}
        for um in upper_modes:
            if um == "full":
                continue
            b_cnt = sum(1 for r in raw if r.upper_mode == um and full_map[(r.scenario, r.seed)] and not r.joint_success)
            c_cnt = sum(1 for r in raw if r.upper_mode == um and r.joint_success and not full_map[(r.scenario, r.seed)])
            p_raw[um] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[um] = cohens_h(by_ctrl["full"]["joint_success_rate"], by_ctrl[um]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        summary = {"seeds": args.seeds, "sway_scale": 2.2, "elapsed_s": round(time.perf_counter() - t0, 1),
                   "by_controller": by_ctrl, "by_controller_and_task": by_task,
                   "mcnemar_vs_full_p_holm": p_holm, "cohens_h_vs_full": h_vals}
        (args.out_dir / "upper_sway_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for um in upper_modes:
            c = by_ctrl[um]
            print(f"[sway=2.2] {um:15s} | Joint={c['joint_success_rate']*100:5.1f}% | Tube={c['tube_compliance_rate']*100:5.1f}% | Err={c['mean_land_err_cm']:4.2f}cm | p_Holm={p_holm.get(um, 1.0):.2e}")

    elif args.suite == "h3_stress":
        sc_all = build_benchmark_scenarios(hard_suite=True)
        scens = [
            SpatiallyConstrainedScenario("Stationary", "stationary", {"duration_s": 8.0}, tube_half_width_m=0.25),
            sc_all[0],  # Tight-Reversal (12 cm)
            sc_all[4],  # Chicane-Sprint (12 cm)
        ]
        biases = [0.0, 2.0, 3.0, 4.0, 4.5]
        lowers = ["inter_hist", "proprio_rma", "dr_memless", "no_dr", "ik_rls", "ik_low"]
        jobs = []
        for b_deg in biases:
            for lo in lowers:
                ckpt = args.ckpt_dir / f"{lo}_best.pkl" if lo in ("inter_hist", "proprio_rma", "dr_memless", "no_dr") else None
                for sc in scens:
                    for s in range(args.seeds):
                        mm = _sample_uniform_dr_mismatch(500 + s, b_deg)
                        jobs.append((sc, "full", lo, 500 + s, mm, ckpt, False, False))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        overall_by_bias: Dict[str, Dict[str, Any]] = {}
        for b_deg in biases:
            bk = f"{b_deg:.2f}"
            overall_by_bias[bk] = {}
            for lo in lowers:
                sub = [r for r in raw if abs(r.bias_deg - b_deg) < 0.1 and r.lower_mode == lo]
                overall_by_bias[bk][lo] = aggregate_results(sub)
        pooled_ge3: Dict[str, Any] = {}
        mobile_ge3: Dict[str, Any] = {}
        for lo in lowers:
            sub_all = [r for r in raw if r.bias_deg >= 2.9 and r.lower_mode == lo]
            sub_mob = [r for r in sub_all if r.scenario != "Stationary"]
            pooled_ge3[lo] = aggregate_results(sub_all)
            mobile_ge3[lo] = aggregate_results(sub_mob)
        ours_map = {(r.scenario, r.seed, round(r.bias_deg, 1)): r.joint_success for r in raw if r.bias_deg >= 2.9 and r.lower_mode == "inter_hist"}
        p_raw, h_vals = {}, {}
        for lo in lowers:
            if lo == "inter_hist":
                continue
            b_cnt = sum(1 for r in raw if r.bias_deg >= 2.9 and r.lower_mode == lo and ours_map[(r.scenario, r.seed, round(r.bias_deg, 1))] and not r.joint_success)
            c_cnt = sum(1 for r in raw if r.bias_deg >= 2.9 and r.lower_mode == lo and r.joint_success and not ours_map[(r.scenario, r.seed, round(r.bias_deg, 1))])
            p_raw[lo] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[lo] = cohens_h(pooled_ge3["inter_hist"]["joint_success_rate"], pooled_ge3[lo]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        summary = {
            "seeds": args.seeds,
            "bias_levels_deg": biases,
            "scenarios": [sc.name for sc in scens],
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "overall_by_bias": overall_by_bias,
            "pooled_ge3": pooled_ge3,
            "mobile_ge3": mobile_ge3,
            "mcnemar_ge3_vs_inter_hist_p_holm": p_holm,
            "cohens_h_ge3_vs_inter_hist": h_vals,
        }
        (args.out_dir / "h3_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for lo in lowers:
            pa = pooled_ge3[lo]["joint_success_rate"] * 100.0
            pm = mobile_ge3[lo]["joint_success_rate"] * 100.0
            p45 = overall_by_bias["4.50"][lo]["joint_success_rate"] * 100.0
            pe = pooled_ge3[lo]["mean_land_err_cm"]
            print(f"{lo:12s} | >=3.0deg All={pa:5.1f}% | 4.5deg OOD={p45:5.1f}% | Mob={pm:5.1f}% | Err={pe:4.2f}cm | p_Holm={p_holm.get(lo, 1.0):.2e}")

    elif args.suite == "coupled_phys":
        # Exp 2B/2C: Coupled 3D Impact-Physics Stress (Soft+3.5 deg, Lively+3.5 deg, Mid-Ep Clamp Shock)
        sc_all = build_benchmark_scenarios(hard_suite=True)
        scens = [sc_all[0], sc_all[4]]  # Tight-Reversal (12 cm), Chicane-Sprint (12 cm)
        lowers = ["inter_hist", "proprio_rma", "dr_memless", "no_dr", "ik_rls", "ik_low"]
        regimes = ["soft_ball_3.5deg", "lively_ball_3.5deg", "mid_ep_shock"]
        jobs = []
        meta = []
        for reg in regimes:
            for lo in lowers:
                ckpt = args.ckpt_dir / f"{lo}_best.pkl" if lo in ("inter_hist", "proprio_rma", "dr_memless", "no_dr") else None
                for sc in scens:
                    for s in range(args.seeds):
                        rng_r = np.random.default_rng(9000 + s * 31)
                        ang = float(rng_r.uniform(0.0, 2.0 * math.pi))
                        if reg == "soft_ball_3.5deg":
                            mm = _sample_uniform_dr_mismatch(800 + s, 3.5)
                            mm.dampratio_delta = 0.080   # dead/soft rubber: e ~ 0.54
                        elif reg == "lively_ball_3.5deg":
                            mm = _sample_uniform_dr_mismatch(800 + s, 3.5)
                            mm.dampratio_delta = -0.050  # lively hard rubber: e ~ 0.80
                        else:  # mid_ep_shock: abrupt clamp slip 0 -> 3.5 deg + restitution drop at t=3.2 s!
                            mm = _sample_uniform_dr_mismatch(800 + s, 0.0)
                            mm.dampratio_delta = 0.0
                            mm.shock_time_s = 3.2
                            mm.shock_roll_deg = 3.5 * math.cos(ang)
                            mm.shock_pitch_deg = 3.5 * math.sin(ang)
                            mm.shock_dampratio_delta = 0.065
                        jobs.append((sc, "full", lo, 800 + s, mm, ckpt, False, False))
                        meta.append((reg, lo, sc.name, 800 + s))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_regime: Dict[str, Dict[str, Any]] = {}
        for reg in regimes:
            by_regime[reg] = {}
            for lo in lowers:
                sub = [r for r, m in zip(raw, meta) if m[0] == reg and m[1] == lo]
                by_regime[reg][lo] = aggregate_results(sub)
        pooled: Dict[str, Any] = {}
        for lo in lowers:
            sub = [r for r, m in zip(raw, meta) if m[1] == lo]
            pooled[lo] = aggregate_results(sub)
        ours_map = {(m[0], m[2], m[3]): r.joint_success for r, m in zip(raw, meta) if m[1] == "inter_hist"}
        p_raw, h_vals = {}, {}
        for lo in lowers:
            if lo == "inter_hist":
                continue
            b_cnt = sum(1 for r, m in zip(raw, meta) if m[1] == lo and ours_map[(m[0], m[2], m[3])] and not r.joint_success)
            c_cnt = sum(1 for r, m in zip(raw, meta) if m[1] == lo and r.joint_success and not ours_map[(m[0], m[2], m[3])])
            p_raw[lo] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[lo] = cohens_h(pooled["inter_hist"]["joint_success_rate"], pooled[lo]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        summary = {
            "seeds": args.seeds,
            "regimes": regimes,
            "scenarios": [sc.name for sc in scens],
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "by_regime": by_regime,
            "pooled_coupled": pooled,
            "mcnemar_vs_inter_hist_p_holm": p_holm,
            "cohens_h_vs_inter_hist": h_vals,
        }
        (args.out_dir / "coupled_phys_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== COUPLED 3D IMPACT PHYSICS ({args.seeds} seeds x 2 mobile tasks x 3 regimes) ===")
        for lo in lowers:
            s_soft = by_regime["soft_ball_3.5deg"][lo]["joint_success_rate"] * 100
            s_live = by_regime["lively_ball_3.5deg"][lo]["joint_success_rate"] * 100
            s_shk = by_regime["mid_ep_shock"][lo]["joint_success_rate"] * 100
            s_all = pooled[lo]["joint_success_rate"] * 100
            err = pooled[lo]["mean_land_err_cm"]
            print(f"{lo:12s} | Pooled={s_all:5.1f}% | Soft+3.5°={s_soft:5.1f}% | Live+3.5°={s_live:5.1f}% | Shock={s_shk:5.1f}% | Err={err:4.2f}cm | p_Holm={p_holm.get(lo, 1.0):.2e}")

    elif args.suite == "latent_probe":
        run_latent_probe(args.ckpt_dir, args.out_dir / "latent_probe_v3.json", n_episodes=160, workers=args.workers)

    elif args.suite == "fig1_traces":
        sc = build_benchmark_scenarios(hard_suite=True)[0]  # Tight-Reversal (12 cm tube)
        mm_nom = EpisodeMismatch(arm_lag_steps=1, sway_scale=1.2)
        mm_bias = _sample_uniform_dr_mismatch(503, 3.5)
        configs = [
            ("BasePriority_nom", "base_priority", "inter_hist", mm_nom, args.ckpt_dir / "inter_hist_best.pkl"),
            ("BallChasing_nom", "ball_chasing", "inter_hist", mm_nom, args.ckpt_dir / "inter_hist_best.pkl"),
            ("CoPlan_IKLow_bias", "full", "ik_low", mm_bias, None),
            ("CoPlan_DRMemless_bias", "full", "dr_memless", mm_bias, args.ckpt_dir / "dr_memless_best.pkl"),
            ("CoPlan_InterHist_bias", "full", "inter_hist", mm_bias, args.ckpt_dir / "inter_hist_best.pkl"),
        ]
        traces = {}
        for key, um, lo, mm, ckpt in configs:
            res, extra = run_episode_v2(sc, um, lo, 503, mismatch=mm, rl_ckpt_path=ckpt, record_trace=True)
            traces[key] = {"summary": asdict(res), "trace": extra["trace"]}
            print(f"[trace] {key:24s} | surv={res.survived} | max_dev={res.max_dev_cm:.1f}cm | hits={res.total_hits} | err={res.mean_land_err_cm:.2f}cm")
        (args.out_dir / "fig1_v3_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")

    elif args.suite == "upper_v4":
        # Clean v4 Experiment 1: Strong Canonical Upper Baselines + Ablations (40 seeds x 6 tight 3D tasks = 1440 eps)
        scens = build_benchmark_scenarios(hard_suite=True)
        upper_modes = ["track_mpc", "reactive_cbf", "no_impact_sync", "fixed_T", "static_set", "full"]
        ckpt_ours = args.ckpt_dir / "inter_hist_best.pkl"
        jobs = []
        for um in upper_modes:
            for sc in scens:
                for s in range(args.seeds):
                    mm = _sample_uniform_dr_mismatch(100 + s, 2.0)
                    rng_u = np.random.default_rng(10000 + s * 17)
                    mm.sway_scale = float(rng_u.uniform(1.3, 2.1))
                    mm.dampratio_delta = float(rng_u.uniform(-0.025, 0.045))
                    jobs.append((sc, um, "inter_hist", 100 + s, mm, ckpt_ours, False, False))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_ctrl, by_ctrl_task = {}, {}
        for um in upper_modes:
            sub = [r for r in raw if r.upper_mode == um]
            by_ctrl[um] = aggregate_results(sub)
            by_ctrl_task[um] = {sc.name: aggregate_results([r for r in sub if r.scenario == sc.name]) for sc in scens}
        full_map = {(r.scenario, r.seed): r.joint_success for r in raw if r.upper_mode == "full"}
        p_raw, h_vals = {}, {}
        for um in upper_modes:
            if um == "full":
                continue
            b_cnt = sum(1 for r in raw if r.upper_mode == um and full_map[(r.scenario, r.seed)] and not r.joint_success)
            c_cnt = sum(1 for r in raw if r.upper_mode == um and r.joint_success and not full_map[(r.scenario, r.seed)])
            p_raw[um] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[um] = cohens_h(by_ctrl["full"]["joint_success_rate"], by_ctrl[um]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        summary = {
            "seeds": args.seeds,
            "scenarios": [sc.name for sc in scens],
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "by_controller": by_ctrl,
            "by_controller_and_task": by_ctrl_task,
            "mcnemar_vs_full_p_holm": p_holm,
            "cohens_h_vs_full": h_vals,
        }
        (args.out_dir / "upper_v4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== UPPER V4 ({args.seeds} seeds x 6 tasks = {args.seeds*6} eps/ctrl) ===")
        for um in upper_modes:
            c = by_ctrl[um]
            ts = " ".join(f"{sc.name[:4]}={by_ctrl_task[um][sc.name]['joint_success_rate']*100:4.0f}%" for sc in scens)
            print(f"{um:15s} | Joint={c['joint_success_rate']*100:5.1f}% | Tube={c['tube_compliance_rate']*100:5.1f}% | Err={c['mean_land_err_cm']:4.2f}cm | {c['coplan_ms_med']:4.2f}ms | {ts} | p={p_holm.get(um,1.0):.2e}")

    elif args.suite == "lower_stress_v4":
        # Clean v4 Experiment 2: Strong Canonical Lower Controllers across 6 Real-World Non-Parametric Regimes
        # (30 seeds x 2 tight 12cm mobile tasks = 60 eps/regime x 6 regimes = 360 eps/ctrl x 5 ctrls = 1800 eps)
        sc_all = build_benchmark_scenarios(hard_suite=True)
        scens = [sc_all[0], sc_all[4]]  # Tight-Reversal (12cm), Chicane-Sprint (12cm)
        lowers = ["ik_low", "ik_rls_deploy", "ik_rls", "dr_memless", "inter_hist"]
        regimes = [
            "S0_Nominal_DR",       # 0 deg + mild DR (verifies zero nominal degradation!)
            "S1_Bias_4.5deg",      # Static high bias 4.5 deg
            "S2_Bias_7.0deg_OOD",  # Extreme nonlinear OOD bias 7.0 deg
            "S3_MidEp_Shock",      # Abrupt clamp slip 0 -> 3.5 deg + restitution drop at t=3.2 s
            "S4_Delay25_Occ160",   # 25 ms delay + 15% drops + 160 ms mid-flight visual occlusion + 3.0 deg
            "S5_SpinWind_Soft",    # Unmodeled lateral aerodynamic spin/wind 0.95 m/s^2 + soft ball + 3.5 deg
            "S6_Coupled_All",      # Multi-perturbation real-world stress (bias + spin + soft + delay + occ + lag + PD)
        ]
        jobs, meta = [], []
        for reg in regimes:
            for lo in lowers:
                ckpt = args.ckpt_dir / f"{lo}_best.pkl" if lo in ("inter_hist", "dr_memless") else None
                for sc in scens:
                    for s in range(args.seeds):
                        rng_r = np.random.default_rng(9100 + s * 37)
                        ang_a = float(rng_r.uniform(0.0, 2.0 * math.pi))
                        ang_s = float(rng_r.uniform(0.0, 2.0 * math.pi))
                        t_occ_r = float(rng_r.uniform(2.8, 4.2))
                        if reg == "S0_Nominal_DR":
                            mm = _sample_uniform_dr_mismatch(600 + s, 0.0)
                        elif reg == "S1_Bias_4.5deg":
                            mm = _sample_uniform_dr_mismatch(600 + s, 4.5)
                        elif reg == "S2_Bias_7.0deg_OOD":
                            mm = _sample_uniform_dr_mismatch(600 + s, 7.0)
                        elif reg == "S3_MidEp_Shock":
                            mm = _sample_uniform_dr_mismatch(600 + s, 0.0)
                            mm.dampratio_delta = 0.0
                            mm.shock_time_s = 3.2
                            mm.shock_roll_deg = 3.5 * math.cos(ang_s)
                            mm.shock_pitch_deg = 3.5 * math.sin(ang_s)
                            mm.shock_dampratio_delta = 0.065
                        elif reg == "S4_Delay25_Occ160":
                            mm = _sample_uniform_dr_mismatch(600 + s, 3.0)
                            mm.obs_delay_mean_ms = 25.0
                            mm.obs_delay_std_ms = 5.0
                            mm.obs_drop_prob = 0.15
                            mm.occlude_window_s = (t_occ_r, t_occ_r + 0.16)
                        elif reg == "S5_SpinWind_Soft":
                            mm = _sample_uniform_dr_mismatch(600 + s, 3.5)
                            mm.dampratio_delta = 0.075
                            mm.aero_acc_xy = (0.95 * math.cos(ang_a), 0.95 * math.sin(ang_a))
                            mm.sway_scale = 1.5
                        else:  # S6_Coupled_All: multi-perturbation real-world stress
                            mm = _sample_uniform_dr_mismatch(600 + s, 3.5)
                            mm.dampratio_delta = 0.065
                            mm.arm_lag_steps = 2
                            mm.pd_scale = 0.80
                            mm.aero_acc_xy = (0.90 * math.cos(ang_a), 0.90 * math.sin(ang_a))
                            mm.sway_scale = 1.5
                            mm.obs_delay_mean_ms = 22.0
                            mm.obs_delay_std_ms = 5.0
                            mm.obs_drop_prob = 0.12
                            mm.occlude_window_s = (t_occ_r, t_occ_r + 0.16)
                        jobs.append((sc, "full", lo, 600 + s, mm, ckpt, False, False))
                        meta.append((reg, lo, sc.name, 600 + s))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_regime: Dict[str, Dict[str, Any]] = {}
        for reg in regimes:
            by_regime[reg] = {}
            for lo in lowers:
                sub = [r for r, m in zip(raw, meta) if m[0] == reg and m[1] == lo]
                by_regime[reg][lo] = aggregate_results(sub)
        # Pool all 6 hard stress regimes S1..S6 (excluding S0 nominal)
        hard_regs = set(regimes[1:])
        pooled_hard: Dict[str, Any] = {}
        for lo in lowers:
            sub = [r for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == lo]
            pooled_hard[lo] = aggregate_results(sub)
        ours_map = {(m[0], m[2], m[3]): r.joint_success for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == "inter_hist"}
        p_raw, h_vals = {}, {}
        for lo in lowers:
            if lo == "inter_hist":
                continue
            b_cnt = sum(1 for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == lo and ours_map[(m[0], m[2], m[3])] and not r.joint_success)
            c_cnt = sum(1 for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == lo and r.joint_success and not ours_map[(m[0], m[2], m[3])])
            p_raw[lo] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[lo] = cohens_h(pooled_hard["inter_hist"]["joint_success_rate"], pooled_hard[lo]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        # Also per-regime McNemar vs inter_hist
        p_by_reg: Dict[str, Dict[str, float]] = {}
        for reg in regimes[1:]:
            pr = {}
            om = {(m[2], m[3]): r.joint_success for r, m in zip(raw, meta) if m[0] == reg and m[1] == "inter_hist"}
            for lo in lowers:
                if lo == "inter_hist":
                    continue
                b_c = sum(1 for r, m in zip(raw, meta) if m[0] == reg and m[1] == lo and om[(m[2], m[3])] and not r.joint_success)
                c_c = sum(1 for r, m in zip(raw, meta) if m[0] == reg and m[1] == lo and r.joint_success and not om[(m[2], m[3])])
                pr[lo] = exact_mcnemar_p(b_c, c_c)
            p_by_reg[reg] = holm_bonferroni(pr)
        summary = {
            "seeds": args.seeds,
            "scenarios": [sc.name for sc in scens],
            "regimes": regimes,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "by_regime": by_regime,
            "pooled_hard_S1_S6": pooled_hard,
            "mcnemar_hard_vs_inter_hist_p_holm": p_holm,
            "cohens_h_hard_vs_inter_hist": h_vals,
            "mcnemar_by_regime_p_holm": p_by_reg,
        }
        (args.out_dir / "lower_v4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== LOWER V4 NON-PARAMETRIC STRESS ({args.seeds} seeds x 2 mobile tasks = {args.seeds*2} eps/regime) ===")
        hdr = f"{'Policy':14s} | {'Hard':>5s} | " + " | ".join(f"{r[:6]:>6s}" for r in regimes) + " |  Err |   ms | p_Holm"
        print(hdr)
        for lo in lowers:
            ph = pooled_hard[lo]
            rs = " | ".join(f"{by_regime[r][lo]['joint_success_rate']*100:5.1f}%" for r in regimes)
            print(f"{lo:14s} | {ph['joint_success_rate']*100:4.1f}% | {rs} | {ph['mean_land_err_cm']:4.2f} | {ph['lower_ms_med']:4.2f} | {p_holm.get(lo,1.0):.2e}")

    elif args.suite == "latent_probe_v4":
        run_latent_probe_v4(args.ckpt_dir, args.out_dir / "latent_probe_v4.json", n_episodes=200, workers=args.workers)

    elif args.suite == "fig1_traces_v4":
        sc = build_benchmark_scenarios(hard_suite=True)[0]  # Tight-Reversal (12 cm tube)
        mm_nom = EpisodeMismatch(arm_lag_steps=1, sway_scale=1.2)
        mm_hard = _sample_uniform_dr_mismatch(603, 3.5)
        mm_hard.dampratio_delta = 0.075
        mm_hard.aero_acc_xy = (0.75, -0.50)
        mm_hard.obs_delay_mean_ms = 22.0
        mm_hard.occlude_window_s = (3.4, 3.55)
        configs = [
            ("TrackMPC_nom", "track_mpc", "ik_rls_deploy", mm_nom, None),
            ("ReactiveCBF_nom", "reactive_cbf", "ik_rls_deploy", mm_nom, None),
            ("CoPlan_IKRLS_hard", "full", "ik_rls_deploy", mm_hard, None),
            ("CoPlan_DRRL_hard", "full", "dr_memless", mm_hard, args.ckpt_dir / "dr_memless_best.pkl"),
            ("Ours_hard", "full", "inter_hist", mm_hard, args.ckpt_dir / "inter_hist_best.pkl"),
        ]
        traces = {}
        for key, um, lo, mm, ckpt in configs:
            res, extra = run_episode_v2(sc, um, lo, 603, mismatch=mm, rl_ckpt_path=ckpt, record_trace=True)
            traces[key] = {"summary": asdict(res), "trace": extra["trace"]}
            print(f"[trace_v4] {key:20s} | surv={res.survived} | tube={res.tube_compliant} | max_dev={res.max_dev_cm:.1f}cm | hits={res.total_hits} | err={res.mean_land_err_cm:.2f}cm")
        (args.out_dir / "fig1_v4_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")

    elif args.suite == "upper_v5":
        # v5 Experiment 1: Strong Upper Baselines + One-Way Sync-ST vs Bidirectional BiSync-CoPlan (Ours)
        # (40 paired seeds x 6 tight 12-15cm 3D tasks = 240 eps/ctrl x 7 ctrls = 1,680 eps)
        # Includes realistic perturbed mobile dynamics (sway 1.3-2.1x, restitution [-0.045, +0.065], 2.5 deg bias, 0.90 m/s^2 wind)
        scens = build_benchmark_scenarios(hard_suite=True)
        upper_modes = ["track_mpc", "reactive_cbf", "no_impact_sync", "fixed_T", "static_set", "full", "full_bidir"]
        ckpt_ours = args.ckpt_dir / "inter_hist_best.pkl"
        jobs = []
        for um in upper_modes:
            for sc in scens:
                for s in range(args.seeds):
                    mm = _sample_uniform_dr_mismatch(200 + s, 2.5)
                    rng_u = np.random.default_rng(12000 + s * 19)
                    mm.sway_scale = float(rng_u.uniform(1.3, 2.1))
                    mm.dampratio_delta = float(rng_u.uniform(-0.045, 0.065))
                    ang_w = float(rng_u.uniform(0.0, 2.0 * math.pi))
                    mag_w = float(rng_u.uniform(0.65, 1.15))
                    mm.aero_acc_xy = (mag_w * math.cos(ang_w), mag_w * math.sin(ang_w))
                    jobs.append((sc, um, "inter_hist", 200 + s, mm, ckpt_ours, False, False))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_ctrl, by_ctrl_task = {}, {}
        for um in upper_modes:
            sub = [r for r in raw if r.upper_mode == um]
            by_ctrl[um] = aggregate_results(sub)
            by_ctrl_task[um] = {sc.name: aggregate_results([r for r in sub if r.scenario == sc.name]) for sc in scens}
        ours_map = {(r.scenario, r.seed): r.joint_success for r in raw if r.upper_mode == "full_bidir"}
        ours_surv_map = {(r.scenario, r.seed): r.survived for r in raw if r.upper_mode == "full_bidir"}
        p_raw, p_surv_raw, h_vals = {}, {}, {}
        for um in upper_modes:
            if um == "full_bidir":
                continue
            b_cnt = sum(1 for r in raw if r.upper_mode == um and ours_map[(r.scenario, r.seed)] and not r.joint_success)
            c_cnt = sum(1 for r in raw if r.upper_mode == um and r.joint_success and not ours_map[(r.scenario, r.seed)])
            p_raw[um] = exact_mcnemar_p(b_cnt, c_cnt)
            bs_cnt = sum(1 for r in raw if r.upper_mode == um and ours_surv_map[(r.scenario, r.seed)] and not r.survived)
            cs_cnt = sum(1 for r in raw if r.upper_mode == um and r.survived and not ours_surv_map[(r.scenario, r.seed)])
            p_surv_raw[um] = exact_mcnemar_p(bs_cnt, cs_cnt)
            h_vals[um] = cohens_h(by_ctrl["full_bidir"]["joint_success_rate"], by_ctrl[um]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        p_surv_holm = holm_bonferroni(p_surv_raw)
        # Paired landing-error comparison (BiSync vs One-Way on jointly surviving episodes)
        ow_err_map = {(r.scenario, r.seed): r.mean_land_err_cm for r in raw if r.upper_mode == "full" and r.survived and not math.isnan(r.mean_land_err_cm)}
        bi_err_map = {(r.scenario, r.seed): r.mean_land_err_cm for r in raw if r.upper_mode == "full_bidir" and r.survived and not math.isnan(r.mean_land_err_cm)}
        common_k = sorted(set(ow_err_map) & set(bi_err_map))
        diffs_err = np.array([ow_err_map[k] - bi_err_map[k] for k in common_k], dtype=np.float64)
        n_pos_err = int(np.sum(diffs_err > 0.0))
        n_neg_err = int(np.sum(diffs_err < 0.0))
        summary = {
            "seeds": args.seeds,
            "scenarios": [sc.name for sc in scens],
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "by_controller": by_ctrl,
            "by_controller_and_task": by_ctrl_task,
            "mcnemar_vs_bidir_p_holm": p_holm,
            "mcnemar_vs_bidir_p_raw": p_raw,
            "mcnemar_surv_vs_bidir_p_holm": p_surv_holm,
            "mcnemar_surv_vs_bidir_p_raw": p_surv_raw,
            "cohens_h_vs_bidir": h_vals,
            "paired_err_oneway_vs_bidir": {
                "n_common_survived": len(common_k),
                "mean_diff_cm": round(float(np.mean(diffs_err)), 3) if len(common_k) else None,
                "sign_test_p": exact_mcnemar_p(n_pos_err, n_neg_err),
                "n_bidir_lower": n_pos_err,
                "n_oneway_lower": n_neg_err,
            },
        }
        (args.out_dir / "upper_v5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== UPPER V5 PERTURBED 3D ({args.seeds} seeds x 6 tasks = {args.seeds*6} eps/ctrl) ===")
        for um in upper_modes:
            c = by_ctrl[um]
            ts = " ".join(f"{sc.name[:4]}={by_ctrl_task[um][sc.name]['joint_success_rate']*100:4.0f}%" for sc in scens)
            print(f"{um:15s} | Joint={c['joint_success_rate']*100:5.1f}% | Tube={c['tube_compliance_rate']*100:5.1f}% | Err={c['mean_land_err_cm']:4.2f}cm | {c['coplan_ms_med']:4.2f}ms | {ts} | p={p_holm.get(um,1.0):.2e}")

    elif args.suite == "lower_stress_v5":
        # v5 Experiment 2: Strong Lower Baselines + Controlled One-Way vs Bidirectional Ablation across S0..S6
        # (30 seeds x 2 tight 12cm mobile tasks = 60 eps/regime x 7 regimes x 6 ctrls = 2,520 eps)
        sc_all = build_benchmark_scenarios(hard_suite=True)
        scens = [sc_all[0], sc_all[4]]  # Tight-Reversal (12cm), Chicane-Sprint (12cm)
        ctrl_specs = [
            ("ik_low", "full", "ik_low", None),
            ("ik_rls_deploy", "full", "ik_rls_deploy", None),
            ("ik_rls", "full", "ik_rls", None),
            ("dr_memless", "full", "dr_memless", args.ckpt_dir / "dr_memless_best.pkl"),
            ("inter_hist_oneway", "full", "inter_hist", args.ckpt_dir / "inter_hist_best.pkl"),
            ("inter_hist_bidir", "full_bidir", "inter_hist", args.ckpt_dir / "inter_hist_best.pkl"),
        ]
        ctrl_keys = [k for k, _, _, _ in ctrl_specs]
        regimes = [
            "S0_Nominal_DR",
            "S1_Bias_4.5deg",
            "S2_Bias_7.0deg_OOD",
            "S3_MidEp_Shock",
            "S4_Delay25_Occ160",
            "S5_ExtremeWind_Soft",
            "S6_Coupled_All",
        ]
        jobs, meta = [], []
        for reg in regimes:
            for ckey, up_m, lo_m, ckpt in ctrl_specs:
                for sc in scens:
                    for s in range(args.seeds):
                        rng_r = np.random.default_rng(9200 + s * 41)
                        ang_a = float(rng_r.uniform(0.0, 2.0 * math.pi))
                        ang_s = float(rng_r.uniform(0.0, 2.0 * math.pi))
                        t_occ_r = float(rng_r.uniform(2.8, 4.2))
                        if reg == "S0_Nominal_DR":
                            mm = _sample_uniform_dr_mismatch(700 + s, 0.0)
                        elif reg == "S1_Bias_4.5deg":
                            mm = _sample_uniform_dr_mismatch(700 + s, 4.5)
                        elif reg == "S2_Bias_7.0deg_OOD":
                            mm = _sample_uniform_dr_mismatch(700 + s, 7.0)
                        elif reg == "S3_MidEp_Shock":
                            mm = _sample_uniform_dr_mismatch(700 + s, 0.0)
                            mm.dampratio_delta = 0.0
                            mm.shock_time_s = 3.2
                            mm.shock_roll_deg = 4.0 * math.cos(ang_s)
                            mm.shock_pitch_deg = 4.0 * math.sin(ang_s)
                            mm.shock_dampratio_delta = 0.065
                            mm.shock_aero_acc_xy = (0.95 * math.cos(ang_a), 0.95 * math.sin(ang_a))
                        elif reg == "S4_Delay25_Occ160":
                            mm = _sample_uniform_dr_mismatch(700 + s, 3.0)
                            mm.aero_acc_xy = (0.95 * math.cos(ang_a), 0.95 * math.sin(ang_a))
                            mm.obs_delay_mean_ms = 25.0
                            mm.obs_delay_std_ms = 5.0
                            mm.obs_drop_prob = 0.15
                            mm.occlude_window_s = (t_occ_r, t_occ_r + 0.16)
                        elif reg == "S5_ExtremeWind_Soft":
                            mm = _sample_uniform_dr_mismatch(700 + s, 3.5)
                            mm.dampratio_delta = 0.075
                            mm.aero_acc_xy = (1.55 * math.cos(ang_a), 1.55 * math.sin(ang_a))
                            mm.sway_scale = 1.5
                        else:  # S6_Coupled_All
                            mm = _sample_uniform_dr_mismatch(700 + s, 4.0)
                            mm.dampratio_delta = 0.070
                            mm.arm_lag_steps = 2
                            mm.pd_scale = 0.80
                            mm.aero_acc_xy = (1.40 * math.cos(ang_a), 1.40 * math.sin(ang_a))
                            mm.sway_scale = 1.5
                            mm.obs_delay_mean_ms = 22.0
                            mm.obs_delay_std_ms = 5.0
                            mm.obs_drop_prob = 0.12
                            mm.occlude_window_s = (t_occ_r, t_occ_r + 0.16)
                        jobs.append((sc, up_m, lo_m, 700 + s, mm, ckpt, False, False))
                        meta.append((reg, ckey, sc.name, 700 + s))
        t0 = time.perf_counter()
        raw = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, _ in ex.map(_worker_job, jobs):
                raw.append(res)
        by_regime: Dict[str, Dict[str, Any]] = {}
        for reg in regimes:
            by_regime[reg] = {}
            for ck in ctrl_keys:
                sub = [r for r, m in zip(raw, meta) if m[0] == reg and m[1] == ck]
                by_regime[reg][ck] = aggregate_results(sub)
        hard_regs = set(regimes[1:])
        pooled_hard: Dict[str, Any] = {}
        for ck in ctrl_keys:
            sub = [r for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == ck]
            pooled_hard[ck] = aggregate_results(sub)
        ours_map = {(m[0], m[2], m[3]): r.joint_success for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == "inter_hist_bidir"}
        p_raw, h_vals = {}, {}
        for ck in ctrl_keys:
            if ck == "inter_hist_bidir":
                continue
            b_cnt = sum(1 for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == ck and ours_map[(m[0], m[2], m[3])] and not r.joint_success)
            c_cnt = sum(1 for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == ck and r.joint_success and not ours_map[(m[0], m[2], m[3])])
            p_raw[ck] = exact_mcnemar_p(b_cnt, c_cnt)
            h_vals[ck] = cohens_h(pooled_hard["inter_hist_bidir"]["joint_success_rate"], pooled_hard[ck]["joint_success_rate"])
        p_holm = holm_bonferroni(p_raw)
        p_by_reg: Dict[str, Dict[str, float]] = {}
        for reg in regimes[1:]:
            pr = {}
            om = {(m[2], m[3]): r.joint_success for r, m in zip(raw, meta) if m[0] == reg and m[1] == "inter_hist_bidir"}
            for ck in ctrl_keys:
                if ck == "inter_hist_bidir":
                    continue
                b_c = sum(1 for r, m in zip(raw, meta) if m[0] == reg and m[1] == ck and om[(m[2], m[3])] and not r.joint_success)
                c_c = sum(1 for r, m in zip(raw, meta) if m[0] == reg and m[1] == ck and r.joint_success and not om[(m[2], m[3])])
                pr[ck] = exact_mcnemar_p(b_c, c_c)
            p_by_reg[reg] = holm_bonferroni(pr)
        # Paired landing-error sign test (BiSync vs One-Way on jointly surviving S1-S6 episodes)
        ow_e2 = {(m[0], m[2], m[3]): r.mean_land_err_cm for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == "inter_hist_oneway" and r.survived and not math.isnan(r.mean_land_err_cm)}
        bi_e2 = {(m[0], m[2], m[3]): r.mean_land_err_cm for r, m in zip(raw, meta) if m[0] in hard_regs and m[1] == "inter_hist_bidir" and r.survived and not math.isnan(r.mean_land_err_cm)}
        ck2 = sorted(set(ow_e2) & set(bi_e2))
        df2 = np.array([ow_e2[k] - bi_e2[k] for k in ck2], dtype=np.float64)
        np2 = int(np.sum(df2 > 0.0))
        nn2 = int(np.sum(df2 < 0.0))
        summary = {
            "seeds": args.seeds,
            "scenarios": [sc.name for sc in scens],
            "regimes": regimes,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "by_regime": by_regime,
            "pooled_hard_S1_S6": pooled_hard,
            "mcnemar_hard_vs_bidir_p_holm": p_holm,
            "cohens_h_hard_vs_bidir": h_vals,
            "mcnemar_by_regime_p_holm": p_by_reg,
            "paired_err_oneway_vs_bidir": {
                "n_common_survived": len(ck2),
                "mean_diff_cm": round(float(np.mean(df2)), 3) if len(ck2) else None,
                "sign_test_p": exact_mcnemar_p(np2, nn2),
                "n_bidir_lower": np2,
                "n_oneway_lower": nn2,
            },
        }
        (args.out_dir / "lower_v5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== LOWER V5 + BIDIRECTIONAL ABLATION ({args.seeds} seeds x 2 tasks = {args.seeds*2} eps/regime) ===")
        hdr = f"{'Controller':18s} | {'Hard':>5s} | " + " | ".join(f"{r[:6]:>6s}" for r in regimes) + " |  Err |   ms | p_Holm"
        print(hdr)
        for ck in ctrl_keys:
            ph = pooled_hard[ck]
            rs = " | ".join(f"{by_regime[r][ck]['joint_success_rate']*100:5.1f}%" for r in regimes)
            print(f"{ck:18s} | {ph['joint_success_rate']*100:4.1f}% | {rs} | {ph['mean_land_err_cm']:4.2f} | {ph['lower_ms_med']:4.2f} | {p_holm.get(ck,1.0):.2e}")

    elif args.suite == "coupled_id_v5":
        # v5 Experiment 3 (Proposition 2 Verification):
        # 1. Simultaneous 5-D coupled mobile identification accuracy of 85-param linear decoder g_omega(z_t) (n=240 runs)
        # 2. Direct Rank-2 confounding test: Deployable IK-RLS tilt error under 0 wind vs 1.1 m/s^2 wind (n=80 runs)
        scens = build_benchmark_scenarios(hard_suite=True)
        sc_tight = scens[0]
        ckpt = args.ckpt_dir / "inter_hist_best.pkl"
        jobs_rl = []
        for i in range(240):
            rng = np.random.default_rng(7800 + i)
            b_deg = float(math.sqrt(rng.uniform(0.0, 1.0)) * 5.0)
            mm = _sample_uniform_dr_mismatch(7800 + i, b_deg)
            mm.dampratio_delta = float(rng.uniform(-0.055, 0.085))
            ang_a = float(rng.uniform(0.0, 2.0 * math.pi))
            mag_a = float(math.sqrt(rng.uniform(0.0, 1.0)) * 1.25)
            mm.aero_acc_xy = (mag_a * math.cos(ang_a), mag_a * math.sin(ang_a))
            jobs_rl.append((sc_tight, "full_bidir", "inter_hist", 7800 + i, mm, ckpt, False, True))
        X_z, Y_true, Y_dec = [], [], []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, extra in ex.map(_worker_job, jobs_rl):
                if extra and "z_mean" in extra and "phys_hat_mean" in extra:
                    X_z.append(extra["z_mean"])
                    Y_true.append(extra["true_phys"])
                    Y_dec.append(extra["phys_hat_mean"])
        X_arr = np.asarray(X_z, dtype=np.float64)
        Yt = np.asarray(Y_true, dtype=np.float64)
        Yd = np.asarray(Y_dec, dtype=np.float64)
        names = ["mount_roll_deg", "mount_pitch_deg", "dampratio_delta", "aero_acc_x", "aero_acc_y"]
        direct_r2, direct_mae, cv5_r2 = {}, {}, {}
        n_s = len(X_arr)
        if n_s >= 20:
            for j, nm in enumerate(names):
                ss_res = float(np.sum((Yt[:, j] - Yd[:, j]) ** 2))
                ss_tot = float(np.sum((Yt[:, j] - np.mean(Yt[:, j])) ** 2))
                direct_r2[nm] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)
                direct_mae[nm] = round(float(np.mean(np.abs(Yt[:, j] - Yd[:, j]))), 4)
            preds = np.zeros_like(Yt)
            for fold in range(5):
                vm = (np.arange(n_s) % 5) == fold
                tm = ~vm
                Xtr = np.hstack([X_arr[tm], np.ones((np.sum(tm), 1))])
                Xva = np.hstack([X_arr[vm], np.ones((np.sum(vm), 1))])
                reg = np.eye(Xtr.shape[1]); reg[-1, -1] = 0.0
                W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Yt[tm])
                preds[vm] = Xva @ W
            for j, nm in enumerate(names):
                ss_res = float(np.sum((Yt[:, j] - preds[:, j]) ** 2))
                ss_tot = float(np.sum((Yt[:, j] - np.mean(Yt[:, j])) ** 2))
                cv5_r2[nm] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)

        # Proposition 2 empirical check: IK-RLS vs HistVel-RL tilt estimation error under 0 wind vs 1.1 m/s^2 wind
        prop2_out: Dict[str, Any] = {}
        for label, wmag in (("zero_wind", 0.0), ("wind_1.1mps2", 1.1)):
            jobs_ik, jobs_h = [], []
            for i in range(40):
                rng = np.random.default_rng(8400 + i)
                b_deg = float(math.sqrt(rng.uniform(0.0, 1.0)) * 3.5)
                mm = _sample_uniform_dr_mismatch(8400 + i, b_deg)
                ang_a = float(rng.uniform(0.0, 2.0 * math.pi))
                mm.aero_acc_xy = (wmag * math.cos(ang_a), wmag * math.sin(ang_a))
                jobs_ik.append((sc_tight, "full", "ik_rls_deploy", 8400 + i, mm, None, False, True))
                jobs_h.append((sc_tight, "full_bidir", "inter_hist", 8400 + i, mm, ckpt, False, True))
            ik_errs, h_errs = [], []
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res, extra in ex.map(_worker_job, jobs_ik):
                    if extra and "ik_tilt_hat_deg" in extra:
                        tp = extra["true_phys"]
                        ih = extra["ik_tilt_hat_deg"]
                        ik_errs.append(math.hypot(ih[0] - tp[0], ih[1] - tp[1]))
                for res, extra in ex.map(_worker_job, jobs_h):
                    if extra and "phys_hat_mean" in extra:
                        tp = extra["true_phys"]
                        ph = extra["phys_hat_mean"]
                        h_errs.append(math.hypot(ph[0] - tp[0], ph[1] - tp[1]))
            prop2_out[label] = {
                "ik_rls_n": len(ik_errs),
                "ik_rls_tilt_err_deg": round(float(np.mean(ik_errs)), 3) if ik_errs else None,
                "histvel_n": len(h_errs),
                "histvel_tilt_err_deg": round(float(np.mean(h_errs)), 3) if h_errs else None,
            }
        out = {
            "simultaneous_5d_coupled": {
                "n_samples": n_s,
                "direct_linear_head_r2": direct_r2,
                "direct_linear_head_mae": direct_mae,
                "cv5_ridge_r2": cv5_r2,
            },
            "prop2_wind_confounding": prop2_out,
        }
        (args.out_dir / "coupled_id_v5.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[coupled_id_v5] n={n_s} direct_R2={direct_r2} MAE={direct_mae}", flush=True)
        print(f"[prop2_confound] {prop2_out}", flush=True)

    elif args.suite == "fig1_traces_v5":
        sc = build_benchmark_scenarios(hard_suite=True)[4]  # Chicane-Sprint (12 cm tube)
        mm_nom = EpisodeMismatch(arm_lag_steps=1, sway_scale=1.2)
        mm_s6 = _sample_uniform_dr_mismatch(610, 4.0)
        mm_s6.dampratio_delta = 0.070
        mm_s6.arm_lag_steps = 2
        mm_s6.pd_scale = 0.80
        mm_s6.aero_acc_xy = (1.15, -0.60)
        mm_s6.sway_scale = 1.5
        mm_s6.obs_delay_mean_ms = 22.0
        mm_s6.obs_delay_std_ms = 5.0
        mm_s6.obs_drop_prob = 0.12
        mm_s6.occlude_window_s = (3.4, 3.56)
        ckpt_ours = args.ckpt_dir / "inter_hist_best.pkl"
        configs = [
            ("TrackMPC_nom", "track_mpc", "inter_hist", mm_nom, ckpt_ours),
            ("ReactiveCBF_nom", "reactive_cbf", "inter_hist", mm_nom, ckpt_ours),
            ("CoPlan_IKRLS_S6", "full", "ik_rls_deploy", mm_s6, None),
            ("OneWay_S6", "full", "inter_hist", mm_s6, ckpt_ours),
            ("BiSync_S6", "full_bidir", "inter_hist", mm_s6, ckpt_ours),
        ]
        traces = {}
        for key, um, lo, mm, ckpt in configs:
            res, extra = run_episode_v2(sc, um, lo, 610, mismatch=mm, rl_ckpt_path=ckpt, record_trace=True)
            traces[key] = {"summary": asdict(res), "trace": extra["trace"]}
            print(f"[trace_v5] {key:18s} | surv={res.survived} | tube={res.tube_compliant} | max_dev={res.max_dev_cm:.1f}cm | hits={res.total_hits} | err={res.mean_land_err_cm:.2f}cm")
        (args.out_dir / "fig1_v5_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
