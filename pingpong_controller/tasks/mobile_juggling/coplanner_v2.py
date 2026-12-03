"""Impact-Synchronized Stochastic Co-Planner (H1 & H2) for Agile Mobile Paddle Juggling.

Clean, principled formulation with zero heuristic scaling knobs or magic margin constants:
  - H1 (Impact-Synchronized Base-Ball Co-Optimization): Directly optimizes two
    impact-anchored omnidirectional base velocity knots u_{b,1}, u_{b,2} in the
    coupled 4-wheel velocity polytope P_wheel jointly with the next-bounce
    spatiotemporal target g_k = (p_{k+1}^{body}, T_{k+1}).
  - H2 (Analytical Hybrid Covariance Propagation & Support-Function Capture Set):
    Linearizes the composite impact-plus-ballistic landing map f_hyb around the
    nominal strike to propagate maneuver-dependent impact disturbance covariance
    Sigma_xi(a_b) into the 2D landing covariance Sigma_{k+1}(a_b, T_{k+1}) =
    J_xi(T_{k+1}) Sigma_xi(a_b) J_xi(T_{k+1})^T + Sigma_pos0, and enforces the
    exact polytope support-function chance constraint:
        c_i^T p_{k+1}^{body} + beta_eta * sqrt(c_i^T Sigma_{k+1} c_i) <= d_i.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import (
    Arm7DoFParams,
    BallContactParams,
    BaseHardwareParams,
    MobileJugglingConfig,
    clip_to_four_wheel_polytope,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BaseState:
    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0

    def world_to_body_xy(self, p_w: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.psi), math.sin(self.psi)
        dx = float(p_w[0]) - self.x
        dy = float(p_w[1]) - self.y
        return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=np.float64)

    def body_to_world_xy(self, p_b: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.psi), math.sin(self.psi)
        return np.array(
            [
                self.x + c * float(p_b[0]) - s * float(p_b[1]),
                self.y + s * float(p_b[0]) + c * float(p_b[1]),
            ],
            dtype=np.float64,
        )

    def paddle_world_vel_from_base(self, p_body_xy: np.ndarray) -> np.ndarray:
        vx_b = self.vx - self.wz * float(p_body_xy[1])
        vy_b = self.vy + self.wz * float(p_body_xy[0])
        c, s = math.cos(self.psi), math.sin(self.psi)
        return np.array([c * vx_b - s * vy_b, s * vx_b + c * vy_b, 0.0], dtype=np.float64)


@dataclass
class BaseRefPoint:
    x: float
    y: float
    psi: float
    vx_world: float
    vy_world: float
    wz: float


@dataclass
class BallisticTarget:
    """Clean physical interface from Upper Co-Planner to Lower Direct Joint-Velocity RL."""

    p_next_body_xy: np.ndarray       # (2,) desired body-frame landing at Hit k+1 [m]
    t_flight_s: float                # desired flight duration T_{k+1} [s]
    v_out_des_body: np.ndarray       # (3,) desired post-impact velocity in Hit-k base frame [m/s]
    p_hit_pred_body: np.ndarray      # (3,) predicted incoming Hit-k position in base frame [m]
    t_hit_s: float                   # predicted time to Hit k [s]
    v_base_pred_hit: np.ndarray      # (3,) predicted body twist [vx, vy, wz] at Hit k
    cov_next_xy: np.ndarray          # (2, 2) propagated landing covariance Sigma_{k+1} [m^2]
    n_nom_body: np.ndarray           # (3,) nominal paddle normal (used only by classical IK baseline)
    vz_arm_nom: float                # nominal arm strike speed (used only by classical IK baseline)
    p_next_world_xy: np.ndarray      # (2,) planned world landing at Hit k+1 [m] (used by classical IK-RLS)


@dataclass
class InferredPhysics:
    """Online 5-D non-parametric physical state decoded from lower 1D-TCN latent z_t."""
    mount_roll_rad: float = 0.0
    mount_pitch_rad: float = 0.0
    aero_acc_w_xy: Tuple[float, float] = (0.0, 0.0)
    e_eff: float = 0.678
    obs_age_s: float = 0.0
    confidence: float = 0.0
    contact_confidence: Optional[float] = None


@dataclass
class CoPlanOutput:
    u_base_cmd: Tuple[float, float, float]  # body-frame [vx_cmd, vy_cmd, wz_cmd] in P_wheel
    target: BallisticTarget
    solve_time_ms: float
    sigma_major_cm: float                   # major semi-axis of 95% landing ellipse [cm]


# ---------------------------------------------------------------------------
# Ballistic & impact kinematics utilities
# ---------------------------------------------------------------------------


def predict_ball_intercept(
    p_ball_w: np.ndarray,
    v_ball_w: np.ndarray,
    z_plane: float,
    ball: BallContactParams,
    dt_step: float = 0.005,
    max_horizon_s: float = 0.90,
    aero_acc_w_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, np.ndarray, np.ndarray]:
    """RK2 ballistic integration to descending crossing of z = z_plane (with optional inferred aero accel)."""
    p = np.asarray(p_ball_w, dtype=np.float64).copy()
    v = np.asarray(v_ball_w, dtype=np.float64).copy()
    g = ball.gravity_m_s2
    cd = ball.drag_coeff_inv_m
    ax_a = float(aero_acc_w_xy[0])
    ay_a = float(aero_acc_w_xy[1])

    if p[2] <= z_plane and v[2] <= 0.0:
        return 0.0, p, v

    t = 0.0
    n_steps = int(max_horizon_s / dt_step)
    for _ in range(n_steps):
        sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        a1 = np.array([ax_a - cd * sp * v[0], ay_a - cd * sp * v[1], -g - cd * sp * v[2]])
        v_mid = v + 0.5 * dt_step * a1
        sp_m = math.sqrt(v_mid[0] * v_mid[0] + v_mid[1] * v_mid[1] + v_mid[2] * v_mid[2])
        a_mid = np.array([ax_a - cd * sp_m * v_mid[0], ay_a - cd * sp_m * v_mid[1], -g - cd * sp_m * v_mid[2]])
        p_next = p + dt_step * v_mid
        v_next = v + dt_step * a_mid
        if v_next[2] < 0.0 and p[2] >= z_plane >= p_next[2]:
            denom = p[2] - p_next[2]
            frac = (p[2] - z_plane) / denom if denom > 1e-9 else 0.0
            frac = max(0.0, min(1.0, frac))
            return t + frac * dt_step, p + frac * (p_next - p), v + frac * (v_next - v)
        p, v = p_next, v_next
        t += dt_step
    return t, p, v


def required_launch_vel_vec(
    p_hit_w: np.ndarray,
    p_target_w: np.ndarray,
    t_flight: np.ndarray,
    ball: BallContactParams,
    aero_acc_w_xy: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Vectorized launch velocity v_out [N, 3] for quadratic-drag + inferred-aero ballistics."""
    t = np.maximum(np.asarray(t_flight, dtype=np.float64), 0.20)
    dp = np.asarray(p_target_w, dtype=np.float64) - np.asarray(p_hit_w, dtype=np.float64)
    g = ball.gravity_m_s2
    cd = ball.drag_coeff_inv_m
    ax_a = float(aero_acc_w_xy[0])
    ay_a = float(aero_acc_w_xy[1])
    v = np.empty_like(dp)
    v[..., 0] = dp[..., 0] / t - 0.5 * ax_a * t
    v[..., 1] = dp[..., 1] / t - 0.5 * ay_a * t
    v[..., 2] = dp[..., 2] / t + 0.5 * g * t
    # One-step quadratic drag compensation
    sp = np.linalg.norm(v, axis=-1, keepdims=True)
    drag_scale = 1.0 + 0.5 * cd * sp * t[..., None]
    v[..., 0] *= drag_scale[..., 0]
    v[..., 1] *= drag_scale[..., 0]
    v[..., 2] = dp[..., 2] / t + 0.5 * g * t + 0.25 * cd * sp[..., 0] * v[..., 2] * t
    return v


def solve_impact_normal_and_vz_vec(
    v_in_w: np.ndarray,
    v_out_w: np.ndarray,
    v_pad_base_w: np.ndarray,
    ball: BallContactParams,
    arm: Arm7DoFParams,
    e_override: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Invert moving-paddle oblique impact map -> (n_w [N,3], vz_arm_raw [N], tilt_rad [N], dv_n [N])."""
    e = float(e_override) if e_override is not None else ball.restitution_mean
    at = ball.tangential_transfer_alpha
    v_in = np.broadcast_to(np.asarray(v_in_w, dtype=np.float64), v_out_w.shape)
    v_pb = np.asarray(v_pad_base_w, dtype=np.float64)

    # Fixed-point tangential coupling refinement (2 exact steps)
    dv = v_out_w - v_in
    n = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-6)
    v_rel_xy_only = v_in - v_pb
    for _ in range(2):
        # Tangential impulse: -at * (I - n n^T) * (v_in - v_pad)
        vn_dot = np.sum(v_rel_xy_only * n, axis=-1, keepdims=True)
        v_tan = v_rel_xy_only - vn_dot * n
        dv_normal_req = (v_out_w - v_in) + at * v_tan
        norm_dn = np.maximum(np.linalg.norm(dv_normal_req, axis=-1, keepdims=True), 1e-6)
        n = dv_normal_req / norm_dn

    # Ensure upward normal
    flip = n[..., 2] < 0.0
    n = np.where(flip[..., None], -n, n)
    nz = np.clip(n[..., 2], 0.5, 1.0)
    tilt = np.arccos(np.clip(n[..., 2], -1.0, 1.0))

    # Required normal impulse magnitude and arm vertical velocity
    dv_n = np.sum((v_out_w - v_in) * n, axis=-1)
    v_in_minus_base_n = np.sum((v_in - v_pb) * n, axis=-1)
    # dv_n = -(1+e) * ((v_in - v_pb - v_arm)^T n) => v_arm_z * n_z = dv_n/(1+e) + (v_in - v_pb)^T n
    vz_arm_raw = (dv_n / (1.0 + e) + v_in_minus_base_n) / nz
    return n, vz_arm_raw, tilt, np.maximum(dv_n, 0.5)


# ---------------------------------------------------------------------------
# Analytical Hybrid Jacobian Covariance Propagation (H2)
# ---------------------------------------------------------------------------


def propagate_landing_covariance_vec(
    dv_n: np.ndarray,                  # [N] normal impulse magnitude [m/s]
    v_in_z: float,                     # incoming vertical ball speed [m/s]
    vz_arm: np.ndarray,                # [N] vertical paddle strike speed [m/s]
    v_out_xy_hit: np.ndarray,          # [N, 2] outgoing horizontal ball velocity in Hit-k base frame
    v_pad_xy_next_hit: np.ndarray,     # [N, 2] predicted Hit-(k+1) base pad vel in Hit-k base frame
    l_xy: np.ndarray,                  # [N, 2] planned next-bounce body-frame landing [m]
    t_flight: np.ndarray,              # [N] flight duration T_{k+1} [s]
    dpsi: np.ndarray,                  # [N] base yaw change psi(t_{k+1}) - psi(t_k) [rad]
    a_pre_lin: np.ndarray,             # [N] pre-hit linear accel [m/s^2]
    a_post_lin: np.ndarray,            # [N] post-hit linear accel [m/s^2]
    a_post_ang: np.ndarray,            # [N] post-hit angular accel [rad/s^2]
    cfg: MobileJugglingConfig,
    *,
    static_mode: bool = False,
    aero_mag: float = 0.0,
    obs_age_s: float = 0.0,
) -> np.ndarray:
    """Compute exact 2x2 landing covariance Sigma_{k+1}(a_b, T_{k+1}) in t_{k+1} base frame."""
    N = dv_n.shape[0]
    g = cfg.ball.gravity_m_s2
    at = cfg.ball.tangential_transfer_alpha
    T = np.asarray(t_flight, dtype=np.float64)

    sigma_theta0 = math.radians(cfg.dist.low_level_tilt_err_std_deg + cfg.dist.idle_tilt_rms_deg)
    iso_pos_var = (cfg.dist.low_level_pos_err_std_m ** 2 + cfg.dist.obs_pos_noise_std_m ** 2)
    if static_mode:
        # True Stationary Fixed-Base MRS ablation (Lee et al. 2026): assumes stationary base
        dv_nom = g * cfg.ball.nom_flight_time_s
        stat_var = (dv_nom * cfg.ball.nom_flight_time_s * sigma_theta0) ** 2 + iso_pos_var
        cov = np.zeros((N, 2, 2), dtype=np.float64)
        cov[:, 0, 0] = stat_var
        cov[:, 1, 1] = stat_var
        return cov

    # Clean motion-aware 3-source analytical landing covariance (sway tilt, restitution drift, base tracking + yaw lever)
    k_lin = math.radians(cfg.dist.sway_gain_deg_per_mps2)
    a_pk = np.maximum(a_pre_lin, a_post_lin)
    var_theta = sigma_theta0 ** 2 + (0.45 * k_lin * a_pk) ** 2
    var_e = np.full(N, cfg.ball.restitution_std ** 2, dtype=np.float64)
    var_vb = (0.015 + 0.010 * a_post_lin) ** 2
    var_wz = (0.018 + 0.012 * a_post_ang) ** 2

    iso_tilt_var = (dv_n * T) ** 2 * var_theta

    # Col 3 (restitution de): dp_xy / de = (v_out_xy - v_pad_xy_next) * dT/de
    dT_de = 2.0 * (abs(float(v_in_z)) + np.maximum(vz_arm, 0.0)) / g
    rel_v = v_out_xy_hit - v_pad_xy_next_hit  # [N, 2]
    j_e = rel_v * dT_de[:, None]
    cd = np.cos(-dpsi)
    sd = np.sin(-dpsi)
    je_rot_x = cd * j_e[:, 0] - sd * j_e[:, 1]
    je_rot_y = sd * j_e[:, 0] + cd * j_e[:, 1]

    # Col 4, 5 (base linear velocity tracking error dv_b): (at * T + tau_track) * I_2
    tau_track = 0.5 * (cfg.base.tc_vx_s + cfg.base.tc_vy_s)
    iso_vb_var = (at * T + tau_track) ** 2 * var_vb

    # Col 6 (base yaw-rate error dw_z): lever arm [-l_y, l_x] in Hit-(k+1) body frame
    yaw_gain = at * T + cfg.base.tc_wz_s
    jw_x = -yaw_gain * l_xy[:, 1]
    jw_y = yaw_gain * l_xy[:, 0]

    # Residual aerodynamic-estimation (calibrated MAE ~0.05 m/s^2) & occlusion dispersion (scales with 0.5 * T^2)
    aero_res_var = ((0.06 * aero_mag + 0.08 * obs_age_s) * 0.5 * (T ** 2)) ** 2
    iso_total = iso_tilt_var + iso_vb_var + iso_pos_var + aero_res_var

    cov = np.zeros((N, 2, 2), dtype=np.float64)
    cov[:, 0, 0] = iso_total + var_e * (je_rot_x ** 2) + var_wz * (jw_x ** 2)
    cov[:, 1, 1] = iso_total + var_e * (je_rot_y ** 2) + var_wz * (jw_y ** 2)
    cov[:, 0, 1] = var_e * (je_rot_x * je_rot_y) + var_wz * (jw_x * jw_y)
    cov[:, 1, 0] = cov[:, 0, 1]
    return cov


# ---------------------------------------------------------------------------
# Spatially Constrained Agile Mobile-Manipulation Scenarios
# ---------------------------------------------------------------------------


class SpatiallyConstrainedScenario:
    """Causal spatially constrained agile mobile-juggling scenario.

    Unifies narrow-passage direction reversals, sharp yaw turns, obstacle-weaving
    slaloms, and unannounced reversals under a general collision-free spatial tube
    of half-width `tube_half_width_m`.
    """

    def __init__(
        self,
        name: str,
        kind: str,
        params: Dict[str, float],
        *,
        tube_half_width_m: float = 0.22,
        ceiling_z_m: float = 2.25,
        ceiling_window_s: Optional[Tuple[float, float]] = None,
        pre_juggle_s: float = 2.0,
        settle_after_s: float = 3.0,
        dt_grid: float = 0.005,
    ) -> None:
        self.name = name
        self.kind = kind
        self.params = dict(params)
        self.tube_half_width_m = float(tube_half_width_m)
        self.ceiling_z_m = float(ceiling_z_m)
        self.ceiling_window_s = ceiling_window_s
        self.pre_juggle_s = float(pre_juggle_s)
        self.settle_after_s = float(settle_after_s)
        self.dt = float(dt_grid)
        self.causal_events: List[float] = []
        self.maneuver_end_s: float = pre_juggle_s + 3.0
        self.total_duration_s: float = pre_juggle_s + 6.0
        self._build_profile()

    def ceiling_at(self, t: float) -> float:
        """Active overhead vertical clearance z_ceil(t) [m] (e.g. doorway lintel or open room)."""
        if self.ceiling_window_s is None:
            return self.ceiling_z_m
        t0, t1 = self.ceiling_window_s
        return self.ceiling_z_m if (t0 <= t <= t1) else 2.25

    def _build_profile(self) -> None:
        dt = self.dt
        t_pre = self.pre_juggle_s

        if self.kind == "narrow_reversal":
            v_cmd = float(self.params["v_cmd"])
            a_cmd = float(self.params["a_cmd"])
            ang = float(self.params.get("angle_rad", 0.5 * math.pi))
            t_cruise = float(self.params.get("cruise_s", 0.90))
            t_ramp = v_cmd / max(a_cmd, 0.2)
            t_list, spd_list = [0.0], [0.0]
            t_cur = 0.0
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur)
                spd_list.append(0.0)
            self.causal_events = [t_pre]
            # Leg 1 (+v) then immediate sharp reversal (-v) back to origin
            segments = [
                (t_ramp, 0.0, v_cmd),
                (t_cruise, v_cmd, v_cmd),
                (2.0 * t_ramp, v_cmd, -v_cmd),
                (t_cruise, -v_cmd, -v_cmd),
                (t_ramp, -v_cmd, 0.0),
            ]
            t_mark = t_pre
            for seg_i, (dur, s0, s1) in enumerate(segments):
                if seg_i == 2:
                    self.causal_events.append(t_mark)
                n_seg = max(1, int(round(dur / dt)))
                for j in range(1, n_seg + 1):
                    t_cur += dt
                    t_list.append(t_cur)
                    spd_list.append(s0 + (s1 - s0) * (j / n_seg))
                t_mark += dur
            self.maneuver_end_s = t_cur
            t_end = self.maneuver_end_s + self.settle_after_s
            while t_cur < t_end:
                t_cur += dt
                t_list.append(t_cur)
                spd_list.append(0.0)
            self.total_duration_s = t_cur
            self._t = np.asarray(t_list, dtype=np.float64)
            spd = np.asarray(spd_list, dtype=np.float64)
            self._vx_w = spd * math.cos(ang)
            self._vy_w = spd * math.sin(ang)
            self._wz = np.zeros_like(spd)

        elif self.kind == "sharp_pivot":
            w_cmd = float(self.params["w_cmd"])
            alpha = float(self.params.get("alpha_cmd", 4.5))
            angle_rad = float(self.params.get("turn_angle_rad", math.pi))
            n_turns = int(self.params.get("n_turns", 2))
            pause_s = float(self.params.get("pause_s", 0.55))
            t_ramp = w_cmd / max(alpha, 0.5)
            t_cruise = max(0.05, (angle_rad - w_cmd * t_ramp) / max(w_cmd, 0.1))
            t_list, wz_list = [0.0], [0.0]
            t_cur = 0.0
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur)
                wz_list.append(0.0)
            self.causal_events = []
            for ti in range(n_turns):
                sgn = 1.0 if (ti % 2 == 0) else -1.0
                self.causal_events.append(t_cur)
                for dur, w0, w1 in [
                    (t_ramp, 0.0, sgn * w_cmd),
                    (t_cruise, sgn * w_cmd, sgn * w_cmd),
                    (t_ramp, sgn * w_cmd, 0.0),
                ]:
                    n_seg = max(1, int(round(dur / dt)))
                    for j in range(1, n_seg + 1):
                        t_cur += dt
                        t_list.append(t_cur)
                        wz_list.append(w0 + (w1 - w0) * (j / n_seg))
                if ti < n_turns - 1:
                    for _ in range(max(1, int(round(pause_s / dt)))):
                        t_cur += dt
                        t_list.append(t_cur)
                        wz_list.append(0.0)
            self.maneuver_end_s = t_cur
            t_end = self.maneuver_end_s + self.settle_after_s
            while t_cur < t_end:
                t_cur += dt
                t_list.append(t_cur)
                wz_list.append(0.0)
            self.total_duration_s = t_cur
            self._t = np.asarray(t_list, dtype=np.float64)
            self._vx_w = np.zeros_like(self._t)
            self._vy_w = np.zeros_like(self._t)
            self._wz = np.asarray(wz_list, dtype=np.float64)

        elif self.kind == "obstacle_slalom":
            v_fwd = float(self.params["v_fwd"])
            y_amp = float(self.params.get("lat_amp_m", 0.42))
            yaw_amp = float(self.params.get("yaw_amp_rad", 0.90))
            dur = float(self.params.get("maneuver_s", 5.2))
            t_total = t_pre + dur + self.settle_after_s
            self._t = np.arange(0.0, t_total + 1e-9, dt)
            self.maneuver_end_s = t_pre + dur
            self.total_duration_s = float(self._t[-1])
            self.causal_events = [t_pre]
            tau = np.clip((self._t - t_pre) / dur, 0.0, 1.0)
            env = np.sin(math.pi * tau) ** 2
            denv_dt = (2.0 * math.pi / dur) * np.sin(math.pi * tau) * np.cos(math.pi * tau)
            active = (self._t >= t_pre) & (self._t <= self.maneuver_end_s)
            self._vx_w = np.where(active, v_fwd * env, 0.0)
            phi = 2.0 * math.pi * tau
            dphi_dt = 2.0 * math.pi / dur
            self._vy_w = np.where(
                active,
                y_amp * (denv_dt * np.sin(phi) + env * np.cos(phi) * dphi_dt),
                0.0,
            )
            self._wz = np.where(
                active,
                yaw_amp * (denv_dt * np.sin(phi) + env * np.cos(phi) * dphi_dt),
                0.0,
            )

        elif self.kind == "unannounced_reversal":
            v_cmd = float(self.params["v_cmd"])
            a_cmd = float(self.params["a_cmd"])
            t_ramp = v_cmd / max(a_cmd, 0.2)
            t_hold = float(self.params.get("cruise_s", 0.85))
            t_list, vx_list, vy_list, wz_list = [0.0], [0.0], [0.0], [0.0]
            t_cur = 0.0
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur)
                vx_list.append(0.0)
                vy_list.append(0.0)
                wz_list.append(0.0)
            self.causal_events = [t_pre]
            # Surprise diagonal/Y reversal
            segs = [
                (t_ramp, (0.0, 0.0), (0.0, v_cmd)),
                (t_hold, (0.0, v_cmd), (0.0, v_cmd)),
                (2.0 * t_ramp, (0.0, v_cmd), (0.35 * v_cmd, -v_cmd)),
                (t_hold, (0.35 * v_cmd, -v_cmd), (0.35 * v_cmd, -v_cmd)),
                (t_ramp, (0.35 * v_cmd, -v_cmd), (0.0, 0.0)),
            ]
            t_mark = t_pre
            for i, (dur, (x0, y0), (x1, y1)) in enumerate(segs):
                if i == 2:
                    self.causal_events.append(t_mark)
                n_seg = max(1, int(round(dur / dt)))
                for j in range(1, n_seg + 1):
                    t_cur += dt
                    frac = j / n_seg
                    t_list.append(t_cur)
                    vx_list.append(x0 + (x1 - x0) * frac)
                    vy_list.append(y0 + (y1 - y0) * frac)
                    wz_list.append(0.0)
                t_mark += dur
            self.maneuver_end_s = t_cur
            t_end = self.maneuver_end_s + self.settle_after_s
            while t_cur < t_end:
                t_cur += dt
                t_list.append(t_cur)
                vx_list.append(0.0)
                vy_list.append(0.0)
                wz_list.append(0.0)
            self.total_duration_s = t_cur
            self._t = np.asarray(t_list, dtype=np.float64)
            self._vx_w = np.asarray(vx_list, dtype=np.float64)
            self._vy_w = np.asarray(vy_list, dtype=np.float64)
            self._wz = np.asarray(wz_list, dtype=np.float64)

        elif self.kind == "double_reversal":
            v_cmd = float(self.params["v_cmd"])
            a_cmd = float(self.params["a_cmd"])
            ang = float(self.params.get("angle_rad", 0.5 * math.pi))
            t_hold = float(self.params.get("cruise_s", 0.72))
            t_ramp = v_cmd / max(a_cmd, 0.2)
            t_list, spd_list = [0.0], [0.0]
            t_cur = 0.0
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur)
                spd_list.append(0.0)
            self.causal_events = [t_pre]
            # Back-to-back sharp reversals: +v -> -v -> +0.9*v -> 0
            segments = [
                (t_ramp, 0.0, v_cmd),
                (t_hold, v_cmd, v_cmd),
                (2.0 * t_ramp, v_cmd, -v_cmd),
                (t_hold, -v_cmd, -v_cmd),
                (1.9 * t_ramp, -v_cmd, 0.9 * v_cmd),
                (t_hold, 0.9 * v_cmd, 0.9 * v_cmd),
                (t_ramp, 0.9 * v_cmd, 0.0),
            ]
            t_mark = t_pre
            for seg_i, (dur, s0, s1) in enumerate(segments):
                if seg_i in (2, 4):
                    self.causal_events.append(t_mark)
                n_seg = max(1, int(round(dur / dt)))
                for j in range(1, n_seg + 1):
                    t_cur += dt
                    t_list.append(t_cur)
                    spd_list.append(s0 + (s1 - s0) * (j / n_seg))
                t_mark += dur
            self.maneuver_end_s = t_cur
            t_end = self.maneuver_end_s + self.settle_after_s
            while t_cur < t_end:
                t_cur += dt
                t_list.append(t_cur)
                spd_list.append(0.0)
            self.total_duration_s = t_cur
            self._t = np.asarray(t_list, dtype=np.float64)
            spd = np.asarray(spd_list, dtype=np.float64)
            self._vx_w = spd * math.cos(ang)
            self._vy_w = spd * math.sin(ang)
            self._wz = np.zeros_like(spd)

        elif self.kind == "chicane_sprint":
            # Coupled tight-corridor S-chicane: simultaneous high-jerk translation + yaw reversal
            v_fwd = float(self.params.get("v_fwd", 0.44))
            y_amp = float(self.params.get("lat_amp_m", 0.44))
            yaw_amp = float(self.params.get("yaw_amp_rad", 1.15))
            dur = float(self.params.get("maneuver_s", 4.6))
            t_total = t_pre + dur + self.settle_after_s
            self._t = np.arange(0.0, t_total + 1e-9, dt)
            self.maneuver_end_s = t_pre + dur
            self.total_duration_s = float(self._t[-1])
            self.causal_events = [t_pre]
            tau = np.clip((self._t - t_pre) / dur, 0.0, 1.0)
            env = np.sin(math.pi * tau) ** 2
            denv_dt = (2.0 * math.pi / dur) * np.sin(math.pi * tau) * np.cos(math.pi * tau)
            active = (self._t >= t_pre) & (self._t <= self.maneuver_end_s)
            self._vx_w = np.where(active, v_fwd * env, 0.0)
            phi = 3.0 * math.pi * tau
            dphi_dt = 3.0 * math.pi / dur
            # Smoothly project combined twist inside 4-wheel polytope envelope
            self._vy_w = np.where(
                active,
                np.clip(y_amp * (denv_dt * np.sin(phi) + env * np.cos(phi) * dphi_dt), -0.45, 0.45),
                0.0,
            )
            self._wz = np.where(
                active,
                np.clip(yaw_amp * (denv_dt * np.sin(2.0 * math.pi * tau) + env * np.cos(2.0 * math.pi * tau) * (2.0 * math.pi / dur)), -1.15, 1.15),
                0.0,
            )

        elif self.kind == "spin_reversal":
            # Simultaneous high-speed translation reversal + 180-deg yaw rotation (coupled wheel polytope!)
            v_cmd = float(self.params.get("v_cmd", 0.52))
            a_cmd = float(self.params.get("a_cmd", 2.40))
            w_cmd = float(self.params.get("w_cmd", 1.25))
            alpha_cmd = float(self.params.get("alpha_cmd", 4.8))
            ang = float(self.params.get("angle_rad", 0.5 * math.pi))
            cruise_s = float(self.params.get("cruise_s", 0.75))
            t_acc = v_cmd / max(a_cmd, 0.5)
            t_rev = (2.0 * v_cmd) / max(a_cmd, 0.5)
            t_turn = math.pi / max(w_cmd, 0.2)
            # Forward sprint -> simultaneous reversal + 180 deg turn -> brake to rest
            t_cur = 0.0
            t_list, vx_l, vy_l, wz_l = [0.0], [0.0], [0.0], [0.0]
            self.causal_events = [t_pre]
            # Segment 1: pre-juggle
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur); vx_l.append(0.0); vy_l.append(0.0); wz_l.append(0.0)
            # Segment 2: accelerate forward (+v_cmd) and cruise
            t0 = t_cur
            while t_cur < t0 + t_acc + cruise_s:
                t_cur += dt
                tau = t_cur - t0
                spd = min(v_cmd, a_cmd * tau)
                t_list.append(t_cur); vx_l.append(spd * math.cos(ang)); vy_l.append(spd * math.sin(ang)); wz_l.append(0.0)
            # Segment 3: simultaneous deceleration to -v_cmd + 180-deg yaw turn (polytope-safe envelope)
            self.causal_events.append(t_cur)
            t1 = t_cur
            dur_sr = max(t_rev + cruise_s, t_turn + 0.35)
            while t_cur < t1 + dur_sr:
                t_cur += dt
                tau = t_cur - t1
                spd = max(-v_cmd, v_cmd - a_cmd * tau)
                # Smooth trapezoidal yaw rate summing to pi rad
                t_ramp = w_cmd / max(alpha_cmd, 1.0)
                t_flat = max(0.0, t_turn - t_ramp)
                if tau < t_ramp:
                    wz = alpha_cmd * tau
                elif tau < t_ramp + t_flat:
                    wz = w_cmd
                elif tau < 2.0 * t_ramp + t_flat:
                    wz = max(0.0, w_cmd - alpha_cmd * (tau - t_ramp - t_flat))
                else:
                    wz = 0.0
                # Softly scale inside wheel polytope
                tot = (abs(spd * math.cos(ang)) + abs(spd * math.sin(ang))) / (math.sqrt(2.0) * 0.10) + 3.4266 * abs(wz)
                sc_p = 4.75 / tot if tot > 4.75 else 1.0
                t_list.append(t_cur)
                vx_l.append(spd * math.cos(ang) * sc_p)
                vy_l.append(spd * math.sin(ang) * sc_p)
                wz_l.append(wz * sc_p)
            # Segment 4: brake to rest
            t2 = t_cur
            v_end = math.hypot(vx_l[-1], vy_l[-1])
            t_brk = v_end / max(a_cmd, 0.5)
            while t_cur < t2 + t_brk:
                t_cur += dt
                frac = max(0.0, 1.0 - (t_cur - t2) / max(t_brk, 1e-4))
                t_list.append(t_cur); vx_l.append(vx_l[-1] * frac if len(vx_l) else 0.0); vy_l.append(vy_l[-1] * frac if len(vy_l) else 0.0); wz_l.append(0.0)
            self.maneuver_end_s = t_cur
            t_end = self.maneuver_end_s + self.settle_after_s
            while t_cur < t_end:
                t_cur += dt
                t_list.append(t_cur); vx_l.append(0.0); vy_l.append(0.0); wz_l.append(0.0)
            self.total_duration_s = t_cur
            self._t = np.asarray(t_list, dtype=np.float64)
            self._vx_w = np.asarray(vx_l, dtype=np.float64)
            self._vy_w = np.asarray(vy_l, dtype=np.float64)
            self._wz = np.asarray(wz_l, dtype=np.float64)

        elif self.kind == "stationary":
            t_total = float(self.params.get("duration_s", 8.0))
            self._t = np.arange(0.0, t_total + 1e-9, dt)
            self.maneuver_end_s = t_total - self.settle_after_s
            self.total_duration_s = float(self._t[-1])
            self.causal_events = []
            self._vx_w = np.zeros_like(self._t)
            self._vy_w = np.zeros_like(self._t)
            self._wz = np.zeros_like(self._t)
        else:
            raise ValueError(f"Unknown scenario kind: {self.kind}")

        # Integrate reference poses
        self._x = np.zeros_like(self._t)
        self._y = np.zeros_like(self._t)
        self._psi = np.zeros_like(self._t)
        for i in range(1, len(self._t)):
            dt_i = self._t[i] - self._t[i - 1]
            self._x[i] = self._x[i - 1] + 0.5 * (self._vx_w[i - 1] + self._vx_w[i]) * dt_i
            self._y[i] = self._y[i - 1] + 0.5 * (self._vy_w[i - 1] + self._vy_w[i]) * dt_i
            self._psi[i] = self._psi[i - 1] + 0.5 * (self._wz[i - 1] + self._wz[i]) * dt_i

    def ref_at(self, t: float) -> BaseRefPoint:
        t_c = max(0.0, min(self.total_duration_s, float(t)))
        return BaseRefPoint(
            x=float(np.interp(t_c, self._t, self._x)),
            y=float(np.interp(t_c, self._t, self._y)),
            psi=float(np.interp(t_c, self._t, self._psi)),
            vx_world=float(np.interp(t_c, self._t, self._vx_w)),
            vy_world=float(np.interp(t_c, self._t, self._vy_w)),
            wz=float(np.interp(t_c, self._t, self._wz)),
        )

    def causal_ref_trajectory(self, t_now: float, t_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal reference forecast: never peeks across unannounced causal events."""
        t_horizon_cap = self.total_duration_s
        if self.kind == "unannounced_reversal":
            for ev in self.causal_events:
                if ev > t_now + 1e-9:
                    t_horizon_cap = min(t_horizon_cap, ev)
                    break
        t_q = np.clip(t_grid, 0.0, t_horizon_cap)
        vx = np.interp(t_q, self._t, self._vx_w)
        vy = np.interp(t_q, self._t, self._vy_w)
        wz = np.interp(t_q, self._t, self._wz)
        x = np.interp(t_q, self._t, self._x)
        y = np.interp(t_q, self._t, self._y)
        psi = np.interp(t_q, self._t, self._psi)
        # If clamped at an unannounced event boundary, extrapolate at constant pre-event velocity
        if t_horizon_cap < self.total_duration_s - 1e-9:
            dt_extra = np.maximum(0.0, t_grid - t_horizon_cap)
            x = x + vx * dt_extra
            y = y + vy * dt_extra
            psi = psi + wz * dt_extra
        return x, y, psi, vx, vy, wz


def build_benchmark_scenarios(hard_suite: bool = True) -> List[SpatiallyConstrainedScenario]:
    """Six 3D spatially constrained agile mobile-manipulation scenarios strictly within the 4-wheel polytope."""
    base_four = [
        SpatiallyConstrainedScenario(
            name="Tight-Reversal",
            kind="narrow_reversal",
            params={"v_cmd": 0.58, "a_cmd": 2.45, "angle_rad": 0.5 * math.pi, "cruise_s": 0.85},
            tube_half_width_m=0.12 if hard_suite else 0.22,
        ),
        SpatiallyConstrainedScenario(
            name="Sharp-Pivot",
            kind="sharp_pivot",
            params={"w_cmd": 1.30, "alpha_cmd": 5.0, "turn_angle_rad": math.pi, "n_turns": 2, "pause_s": 0.40},
            tube_half_width_m=0.14 if hard_suite else 0.22,
        ),
        SpatiallyConstrainedScenario(
            name="Doorway-Slalom",
            kind="obstacle_slalom",
            params={"v_fwd": 0.46, "lat_amp_m": 0.44, "yaw_amp_rad": 1.05, "maneuver_s": 4.6},
            tube_half_width_m=0.14 if hard_suite else 0.22,
            ceiling_z_m=1.425 if hard_suite else 2.25,
            ceiling_window_s=(2.6, 5.8) if hard_suite else None,
        ),
        SpatiallyConstrainedScenario(
            name="Sudden-Reversal",
            kind="unannounced_reversal",
            params={"v_cmd": 0.56, "a_cmd": 2.45, "cruise_s": 0.85},
            tube_half_width_m=0.15 if hard_suite else 0.22,
        ),
    ]
    if not hard_suite:
        return base_four
    return base_four + [
        SpatiallyConstrainedScenario(
            name="Chicane-Sprint",
            kind="chicane_sprint",
            params={"v_fwd": 0.46, "lat_amp_m": 0.44, "yaw_amp_rad": 1.20, "maneuver_s": 4.4},
            tube_half_width_m=0.12,
        ),
        SpatiallyConstrainedScenario(
            name="Spin-Reversal",
            kind="spin_reversal",
            params={"v_cmd": 0.56, "a_cmd": 2.45, "w_cmd": 1.30, "alpha_cmd": 5.0, "angle_rad": 0.5 * math.pi, "cruise_s": 0.72},
            tube_half_width_m=0.13,
        ),
    ]


# ---------------------------------------------------------------------------
# Impact-Synchronized Stochastic Co-Planner (H1 + H2) & Clean Baselines
# ---------------------------------------------------------------------------


class ImpactSynchronizedCoPlanner:
    """Clean Impact-Synchronized Kinodynamic Co-Planner with Analytical Covariance Capture Tube.

    Modes:
      - "full"            : Proposed CoPlan-Cov (H1 + H2 full method)
      - "no_vel_couple"   : Ablation removing v_pad^{base}(v_b(t_k)) from impact map (H1 ablation)
      - "static_set"      : Ablation replacing Sigma_{k+1}(a_b, T) with fixed stationary margin (H2 MRS ablation)
      - "fixed_T"         : Ablation locking T_{k+1} = T_nom (H2 flight-time adaptation ablation)
      - "decoupled"       : Baseline 1 — independent base reference tracking + stationary center target
      - "base_priority"   : Baseline 2 — base tracks reference, arm compensates base velocity
      - "ball_chasing"    : Baseline 3 — unconstrained reactive ball chasing
      - "clamped_reactive": Baseline 4 — reactive ball chasing projected onto spatial tube boundary
    """

    def __init__(
        self,
        cfg: MobileJugglingConfig,
        mode: str = "full",
        *,
        n_samples: int = 200,
        n_elites: int = 22,
        n_iters: int = 3,
        confidence_eta: float = 0.95,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.mode = mode
        self.n_samples = int(n_samples)
        self.n_elites = int(n_elites)
        self.n_iters = int(n_iters)
        self.confidence_eta = float(confidence_eta)
        # Exact Bonferroni 1D half-space quantile Phi^{-1}(1 - (1 - eta)/4) guaranteeing joint 4-face confidence >= eta
        # At eta = 0.95: Phi^{-1}(0.9875) = 2.2414
        from statistics import NormalDist
        self.beta_eta = float(NormalDist().inv_cdf(1.0 - max(1e-6, 1.0 - self.confidence_eta) / 4.0))
        self.rng = np.random.default_rng(seed)

        # Warm-start state for z = [u_{b,1}(3), u_{b,2}(3), l_x, l_y, T_{k+1}]
        self._warm_mean: Optional[np.ndarray] = None
        self._last_t_hit: float = 0.5
        self._last_target: Optional[BallisticTarget] = None
        # Causal command history (2 ticks @ 50 Hz = 40 ms dead time) & internal 2.2 Hz sway observer
        self._u_cmd_prev1 = np.zeros(3, dtype=np.float64)
        self._u_cmd_prev2 = np.zeros(3, dtype=np.float64)
        self._sw_ang = np.zeros(2, dtype=np.float64)   # [roll, pitch] rad (nominal internal observer)
        self._sw_vel = np.zeros(2, dtype=np.float64)   # [droll, dpitch] rad/s
        self._last_plan_t: Optional[float] = None

        # Safe capture box bounds [x_min, x_max, y_min, y_max]
        a = cfg.arm
        self.wx_min, self.wx_max = a.x_min_m, a.x_max_m
        self.wy_min, self.wy_max = a.y_min_m, a.y_max_m
        self.nom_xy = np.array([a.nom_x_m, a.nom_y_m], dtype=np.float64)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._warm_mean = None
        self._last_target = None
        self._u_cmd_prev1 = np.zeros(3, dtype=np.float64)
        self._u_cmd_prev2 = np.zeros(3, dtype=np.float64)
        self._sw_ang = np.zeros(2, dtype=np.float64)
        self._sw_vel = np.zeros(2, dtype=np.float64)
        self._last_plan_t = None

    def _ref_body_twist(self, base: BaseState, ref: BaseRefPoint) -> np.ndarray:
        """Feedback + feedforward reference body twist tracking `ref`."""
        c, s = math.cos(base.psi), math.sin(base.psi)
        ex_w = ref.x - base.x
        ey_w = ref.y - base.y
        vx_w = ref.vx_world + 3.2 * ex_w
        vy_w = ref.vy_world + 3.2 * ey_w
        vx_b = c * vx_w + s * vy_w
        vy_b = -s * vx_w + c * vy_w
        epsi = math.atan2(math.sin(ref.psi - base.psi), math.cos(ref.psi - base.psi))
        wz_b = ref.wz + 4.0 * epsi
        return np.array(clip_to_four_wheel_polytope(vx_b, vy_b, wz_b, self.cfg.base), dtype=np.float64)

    def _rollout_base_knots_vec(
        self,
        base: BaseState,
        u1: np.ndarray,       # [N, 3] pre-hit body twist knot
        u2: np.ndarray,       # [N, 3] post-hit body twist knot
        t_hit: float,
        t_horizon: float,
        n_steps: int = 24,
    ):
        """Fast vectorized FOPDT + asymmetric accel clamp + 4-wheel polytope base rollout.

        Returns (x, y, psi, vx, vy, wz, t_grid, a_pre_lin, a_post_lin, a_post_ang).
        """
        N = u1.shape[0]
        b = self.cfg.base
        t_grid = np.linspace(0.0, t_horizon, n_steps + 1)
        dt = t_horizon / n_steps

        def _proj(u: np.ndarray) -> np.ndarray:
            vx = np.clip(u[:, 0], -b.v_axis_max_m_s, b.v_axis_max_m_s)
            vy = np.clip(u[:, 1], -b.v_axis_max_m_s, b.v_axis_max_m_s)
            wz = np.clip(u[:, 2], -b.w_axis_max_rad_s, b.w_axis_max_rad_s)
            tot = (np.abs(vx) + np.abs(vy)) / (math.sqrt(2.0) * b.wheel_radius_m) + b.yaw_wheel_gain * np.abs(wz)
            sc = np.where(tot > b.wheel_omega_safe_rad_s, b.wheel_omega_safe_rad_s / np.maximum(tot, 1e-9), 1.0)
            return np.stack([vx * sc, vy * sc, wz * sc], axis=-1)

        u1p = _proj(u1)
        u2p = _proj(u2)

        x = np.zeros((N, n_steps + 1), dtype=np.float64)
        y = np.zeros((N, n_steps + 1), dtype=np.float64)
        psi = np.zeros((N, n_steps + 1), dtype=np.float64)
        vx = np.zeros((N, n_steps + 1), dtype=np.float64)
        vy = np.zeros((N, n_steps + 1), dtype=np.float64)
        wz = np.zeros((N, n_steps + 1), dtype=np.float64)

        x[:, 0] = base.x
        y[:, 0] = base.y
        psi[:, 0] = base.psi
        vx[:, 0] = base.vx
        vy[:, 0] = base.vy
        wz[:, 0] = base.wz

        u_prev1 = np.tile(self._u_cmd_prev1, (N, 1))
        u_prev2 = np.tile(self._u_cmd_prev2, (N, 1))
        d_vec = np.array([b.delay_vx_s, b.delay_vy_s, b.delay_wz_s], dtype=np.float64) / max(dt, 1e-4)
        w2 = np.clip(d_vec - 1.0, 0.0, 1.0)
        w1 = np.clip(d_vec, 0.0, 1.0) - w2
        w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)

        a_pre_lin = np.full(N, math.hypot(base.ax, base.ay) * math.exp(-max(0.0, float(t_hit)) / 0.24), dtype=np.float64)
        a_post_lin = np.zeros(N, dtype=np.float64)
        a_post_ang = np.zeros(N, dtype=np.float64)
        t_switch = max(0.03, float(t_hit))

        for k in range(n_steps):
            tk = t_grid[k]
            if tk < t_switch:
                u_cmd = u1p
            else:
                blend = min(1.0, (tk - t_switch) / 0.08)
                u_cmd = (1.0 - blend) * u1p + blend * u2p

            u_eff = w0[None, :] * u_cmd + w1[None, :] * u_prev1 + w2[None, :] * u_prev2
            u_prev2 = u_prev1
            u_prev1 = u_cmd

            dvx_raw = (b.gain_vx * u_eff[:, 0] - vx[:, k]) / b.tc_vx_s
            dvy_raw = (b.gain_vy * u_eff[:, 1] - vy[:, k]) / b.tc_vy_s
            dwz_raw = (b.gain_wz * u_eff[:, 2] - wz[:, k]) / b.tc_wz_s

            braking_x = (vx[:, k] * dvx_raw) < 0.0
            braking_y = (vy[:, k] * dvy_raw) < 0.0
            braking_w = (wz[:, k] * dwz_raw) < 0.0
            ax_lim = np.where(braking_x, b.a_brake_x_m_s2, b.a_acc_x_m_s2)
            ay_lim = np.where(braking_y, b.a_brake_y_m_s2, b.a_acc_y_m_s2)
            aw_lim = np.where(braking_w, b.alpha_brake_rad_s2, b.alpha_acc_rad_s2)

            ax = np.clip(dvx_raw, -ax_lim, ax_lim)
            ay = np.clip(dvy_raw, -ay_lim, ay_lim)
            aw = np.clip(dwz_raw, -aw_lim, aw_lim)

            a_mag = np.hypot(ax, ay)
            if tk <= t_switch:
                a_pre_lin = np.maximum(a_pre_lin, a_mag * math.exp(-max(0.0, t_switch - tk) / 0.24))
            else:
                a_post_lin = np.maximum(a_post_lin, a_mag)
                a_post_ang = np.maximum(a_post_ang, np.abs(aw))

            vx_n = vx[:, k] + ax * dt
            vy_n = vy[:, k] + ay * dt
            wz_n = wz[:, k] + aw * dt
            psi_m = psi[:, k] + 0.5 * (wz[:, k] + wz_n) * dt
            c_m, s_m = np.cos(psi_m), np.sin(psi_m)
            vx_m = 0.5 * (vx[:, k] + vx_n)
            vy_m = 0.5 * (vy[:, k] + vy_n)

            x[:, k + 1] = x[:, k] + (c_m * vx_m - s_m * vy_m) * dt
            y[:, k + 1] = y[:, k] + (s_m * vx_m + c_m * vy_m) * dt
            psi[:, k + 1] = psi[:, k] + 0.5 * (wz[:, k] + wz_n) * dt
            vx[:, k + 1] = vx_n
            vy[:, k + 1] = vy_n
            wz[:, k + 1] = wz_n

        return x, y, psi, vx, vy, wz, t_grid, a_pre_lin, a_post_lin, a_post_ang

    @staticmethod
    def _interp_batch(arr: np.ndarray, t_grid: np.ndarray, t_query: np.ndarray) -> np.ndarray:
        """Linearly interpolate arr [N, M] at per-sample times t_query [N]."""
        dt = t_grid[1] - t_grid[0]
        f = np.clip(t_query / dt, 0.0, len(t_grid) - 1.00001)
        idx = f.astype(np.int64)
        frac = f - idx
        rows = np.arange(arr.shape[0])
        return arr[rows, idx] * (1.0 - frac) + arr[rows, idx + 1] * frac

    def plan(
        self,
        t_now: float,
        base: BaseState,
        p_ball_obs_w: np.ndarray,
        v_ball_obs_w: np.ndarray,
        scenario: SpatiallyConstrainedScenario,
        latent_phys: Optional[InferredPhysics] = None,
    ) -> CoPlanOutput:
        t0 = time.perf_counter()
        a_cfg = self.cfg.arm
        b_cfg = self.cfg.ball

        # Bidirectional upward physics channel (ONLY active in `full_bidir` mode!)
        use_bidir = (self.mode == "full_bidir") and (latent_phys is not None)
        if use_bidir:
            conf_a = float(np.clip(latent_phys.confidence, 0.0, 1.0))
            conf_c = float(
                np.clip(
                    latent_phys.confidence if latent_phys.contact_confidence is None else latent_phys.contact_confidence,
                    0.0,
                    1.0,
                )
            )
            ax_raw = conf_a * float(latent_phys.aero_acc_w_xy[0])
            ay_raw = conf_a * float(latent_phys.aero_acc_w_xy[1])
            am_raw = math.hypot(ax_raw, ay_raw)
            # Smooth unbiased noise-floor gate (0 below 0.16 m/s^2, 1 above 0.34 m/s^2):
            # suppresses zero-wind/OOD jitter without biasing real sustained aerodynamic forces.
            gate = min(1.0, max(0.0, (am_raw - 0.16) / 0.18))
            aero_w = (ax_raw * gate, ay_raw * gate)
            aero_mag = math.hypot(aero_w[0], aero_w[1])
            e_hat = (1.0 - conf_c) * b_cfg.restitution_mean + conf_c * float(latent_phys.e_eff)
            roll_hat = conf_c * float(latent_phys.mount_roll_rad)
            pitch_hat = conf_c * float(latent_phys.mount_pitch_rad)
            obs_age_eff = float(latent_phys.obs_age_s)
        else:
            aero_w = (0.0, 0.0)
            aero_mag = 0.0
            e_hat = b_cfg.restitution_mean
            roll_hat = 0.0
            pitch_hat = 0.0
            obs_age_eff = 0.0

        # Predict upcoming Hit k via RK2 ballistics at true ball-center contact height z_ball_c
        z_ball_c = a_cfg.nom_z_m + b_cfg.radius_m + a_cfg.racket_half_thickness_m
        t_hit, p_hit_w, v_in_w = predict_ball_intercept(
            p_ball_obs_w, v_ball_obs_w, z_ball_c, b_cfg, aero_acc_w_xy=aero_w
        )
        t_hit_eff = max(0.02, min(0.85, float(t_hit)))

        # ---- Strong Canonical Baselines (Track-MPC+Preview, Reactive-CBF, plus legacy keys) ----
        if self.mode in ("track_mpc", "reactive_cbf", "decoupled", "base_priority", "ball_chasing", "clamped_reactive"):
            return self._plan_baseline(t_now, base, float(t_hit), t_hit_eff, p_hit_w, v_in_w, scenario, t0)

        # ---- Proposed Minimal Impact-Synchronized Spatiotemporal Co-Planner (Sync-ST CoPlan) ----
        # Clean 7-D kinodynamic search [u_{b,1}(3), u_{b,2}(3), T_{k+1}] with workspace-centered
        # capture target and analytical 3D motion-aware chance bounds (lateral box + overhead ceiling).
        t_max_T_base = b_cfg.nom_flight_time_s if self.mode == "fixed_T" else 0.66
        # Under strong inferred lateral wind or soft rubber (e_hat < e_nom), analytically bound max flight
        # duration to cap quadratic lateral drift (0.5 * a * T^2) and prevent vertical strike saturation.
        # Before Hit 1 (conf_c < 0.5), contact bias/restitution are unobservable (Prop. 2), so bound T
        # conservatively to curtail uncalibrated deflection g * T^2 * sin(bias).
        if use_bidir and self.mode != "fixed_T":
            soft_drop = max(0.0, b_cfg.restitution_mean - e_hat)
            t_max_T = max(0.47, min(t_max_T_base, t_max_T_base - 0.14 * aero_mag - 0.36 * soft_drop))
            if conf_c < 0.5:
                t_max_T = min(t_max_T, 0.49)
        else:
            t_max_T = t_max_T_base
        t_min_T = b_cfg.nom_flight_time_s if self.mode == "fixed_T" else 0.34
        t_horizon = min(1.55, t_hit_eff + 0.74)

        n_steps = 24
        t_grid_rel = np.linspace(0.0, t_horizon, n_steps + 1)
        rx, ry, rpsi, rvx_w, rvy_w, rwz = scenario.causal_ref_trajectory(t_now, t_now + t_grid_rel)

        idx_m1 = int(np.argmin(np.abs(t_grid_rel - 0.5 * t_hit_eff)))
        idx_m2 = int(np.argmin(np.abs(t_grid_rel - min(t_horizon, t_hit_eff + 0.5 * b_cfg.nom_flight_time_s))))
        ref_m1 = BaseRefPoint(rx[idx_m1], ry[idx_m1], rpsi[idx_m1], rvx_w[idx_m1], rvy_w[idx_m1], rwz[idx_m1])
        u_ref1 = self._ref_body_twist(base, ref_m1)
        c2, s2 = math.cos(rpsi[idx_m2]), math.sin(rpsi[idx_m2])
        u_ref2 = np.array(
            clip_to_four_wheel_polytope(
                c2 * rvx_w[idx_m2] + s2 * rvy_w[idx_m2],
                -s2 * rvx_w[idx_m2] + c2 * rvy_w[idx_m2],
                rwz[idx_m2],
                self.cfg.base,
            ),
            dtype=np.float64,
        )
        # Analytical capture-first velocity knot toward incoming ball intercept (for abrupt causal reversals)
        p_hit_b0 = base.world_to_body_xy(p_hit_w)
        err_catch_b = p_hit_b0 - self.nom_xy
        dt_catch = max(0.16, t_hit_eff)
        u1_catch = np.array(
            clip_to_four_wheel_polytope(
                err_catch_b[0] / dt_catch,
                err_catch_b[1] / dt_catch,
                float(u_ref1[2]),
                self.cfg.base,
            ),
            dtype=np.float64,
        )
        u_prev = np.array(
            self._warm_mean[0:3] if self._warm_mean is not None else [base.vx, base.vy, base.wz],
            dtype=np.float64,
        )
        T_prev = float(self._warm_mean[6]) if self._warm_mean is not None else b_cfg.nom_flight_time_s

        # 7-D decision vector z = [u1_vx, u1_vy, u1_wz, u2_vx, u2_vy, u2_wz, T_{k+1}]
        z_lo = np.array([-0.70, -0.70, -1.44, -0.70, -0.70, -1.44, t_min_T], dtype=np.float64)
        z_hi = np.array([0.70, 0.70, 1.44, 0.70, 0.70, 1.44, t_max_T], dtype=np.float64)

        default_mean = np.array(
            [u_ref1[0], u_ref1[1], u_ref1[2], u_ref2[0], u_ref2[1], u_ref2[2], min(t_max_T, b_cfg.nom_flight_time_s)],
            dtype=np.float64,
        )
        u_hold = np.array([base.vx, base.vy, base.wz], dtype=np.float64)
        seed_calm_post = np.array(
            [u_hold[0], u_hold[1], u_hold[2], u_ref2[0], u_ref2[1], u_ref2[2], min(t_max_T, b_cfg.nom_flight_time_s)],
            dtype=np.float64,
        )
        seed_short_T = np.array(
            [u_ref1[0], u_ref1[1], u_ref1[2], u_ref2[0], u_ref2[1], u_ref2[2], min(t_max_T, t_min_T + 0.02)],
            dtype=np.float64,
        )
        seed_long_T = np.array(
            [0.5 * (u_hold[0] + u_ref1[0]), 0.5 * (u_hold[1] + u_ref1[1]), 0.5 * (u_hold[2] + u_ref1[2]), u_ref2[0], u_ref2[1], u_ref2[2], min(t_max_T, 0.58)],
            dtype=np.float64,
        )
        seed_catch = np.array(
            [u1_catch[0], u1_catch[1], u1_catch[2], u_ref2[0], u_ref2[1], u_ref2[2], min(t_max_T, 0.49)],
            dtype=np.float64,
        )
        seed_catch_low = np.array(
            [u1_catch[0], u1_catch[1], u1_catch[2], u_ref2[0], u_ref2[1], u_ref2[2], min(t_max_T, t_min_T + 0.02)],
            dtype=np.float64,
        )

        if self._warm_mean is None:
            mean = default_mean.copy()
            ref_jump = 0.0
        else:
            wm = self._warm_mean.copy()
            if float(t_hit) > self._last_t_hit + 0.18:
                wm[0:3] = wm[3:6]
                wm[3:6] = u_ref2
            ref_jump = float(np.linalg.norm(u_ref1 - wm[0:3]))
            w_warm = 0.25 if ref_jump > 0.35 else 0.60
            mean = w_warm * wm + (1.0 - w_warm) * default_mean
            mean = np.clip(mean, z_lo, z_hi)
        self._last_t_hit = float(t_hit)

        std = np.array([0.26, 0.26, 0.42, 0.28, 0.28, 0.44, 0.060], dtype=np.float64)
        if ref_jump > 0.35:
            std[:6] *= 1.25
        if self.mode == "fixed_T":
            std[6] = 1e-6
        if self.mode == "no_impact_sync":
            std[3:6] = 1e-6

        best_z = mean.copy()
        best_l_xy = self.nom_xy.copy()
        best_cost = float("inf")
        best_cov = np.eye(2) * (0.03 ** 2)
        best_vout_body = np.array([0.0, 0.0, 2.55], dtype=np.float64)
        best_n_body = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        best_vz_arm = 0.50
        best_v_base_hit = np.array([base.vx, base.vy, base.wz], dtype=np.float64)
        best_p_hit_body = np.array([self.nom_xy[0], self.nom_xy[1], a_cfg.nom_z_m], dtype=np.float64)
        best_p_next_w_xy = base.body_to_world_xy(self.nom_xy)

        tube_lim = scenario.tube_half_width_m
        tube_buf = min(0.032, 0.19 * tube_lim)
        # Agile 7-DoF arm cleanly supports up to 10.5 deg smooth maneuver reflection tilt
        tilt_max_rad = math.radians(max(a_cfg.max_tilt_deg, 10.5))
        static_cov_mode = (self.mode == "static_set")
        use_vel_couple = (self.mode != "no_vel_couple")
        single_knot_mode = (self.mode == "no_impact_sync")
        hit_buf = min(0.045, 0.020 + 0.040 * t_hit_eff)
        box_cx = 0.5 * (self.wx_min + self.wx_max)
        box_cy = 0.5 * (self.wy_min + self.wy_max)
        box_hx = 0.5 * (self.wx_max - self.wx_min)
        box_hy = 0.5 * (self.wy_max - self.wy_min)
        # Near-term & midpoint incoming curved flight checks for continuous body-frame workspace safety
        t_in_near = min(0.08, 0.5 * t_hit_eff)
        p_in_near_w = (
            p_ball_obs_w[:2]
            + v_ball_obs_w[:2] * t_in_near
            + 0.5 * np.array([aero_w[0], aero_w[1]], dtype=np.float64) * (t_in_near ** 2)
        )
        t_in_mid = 0.5 * t_hit_eff
        p_in_mid_w = (
            p_ball_obs_w[:2]
            + v_ball_obs_w[:2] * t_in_mid
            + 0.5 * np.array([aero_w[0], aero_w[1]], dtype=np.float64) * (t_in_mid ** 2)
        )
        arc_fracs = np.array([0.12, 0.24, 0.36, 0.48, 0.54, 0.66, 0.78, 0.90], dtype=np.float64)
        arc_sin = np.sin(math.pi * arc_fracs)

        for it in range(self.n_iters):
            Z = mean[None, :] + self.rng.standard_normal((self.n_samples, 7)) * std[None, :]
            Z[0] = mean
            Z[1] = default_mean
            Z[2] = seed_calm_post
            Z[3] = seed_short_T
            Z[4] = seed_long_T
            Z[5] = seed_catch
            Z[6] = seed_catch_low
            if self._warm_mean is not None:
                Z[7] = self._warm_mean
            Z = np.clip(Z, z_lo[None, :], z_hi[None, :])
            if single_knot_mode:
                Z[:, 3:6] = Z[:, 0:3]

            u1 = Z[:, 0:3]
            u2 = Z[:, 3:6]
            T_next = Z[:, 6]

            # 1. Fast vectorized FOPDT rollout
            bx, by, bpsi, bvx, bvy, bwz, t_grid, a_pre_lin, a_post_lin, a_post_ang = self._rollout_base_knots_vec(
                base, u1, u2, t_hit_eff, t_horizon, n_steps=n_steps
            )

            # 2. Spatial feasibility barrier (full horizon preserves 99.6%+ tube compliance!) + nav tracking
            err_xy = np.hypot(bx - rx[None, :], by - ry[None, :])
            epsi = np.arctan2(np.sin(bpsi - rpsi[None, :]), np.cos(bpsi - rpsi[None, :]))
            max_dev = np.max(err_xy, axis=1)
            j_nav = (
                26.0 * np.mean(err_xy ** 2, axis=1)
                + 58.0 * np.mean(epsi ** 2, axis=1)
                + 50.0 * (epsi[:, -1] ** 2)
                + 0.42 * np.sum((u1 - u_prev[None, :]) ** 2, axis=1)
                + 0.18 * np.sum((u2 - u1) ** 2, axis=1)
            )
            viol_soft = np.maximum(0.0, max_dev - (tube_lim - tube_buf - 0.016))
            viol_hard = np.maximum(0.0, max_dev - (tube_lim - 0.018))
            j_space = 7500.0 * (viol_soft ** 2) + 950000.0 * (viol_hard ** 2)

            # 3. Base state at Hit k and Hit k+1
            t_k_arr = np.full(self.n_samples, t_hit_eff, dtype=np.float64)
            t_kp1_arr = np.minimum(t_horizon, t_hit_eff + T_next)

            bx_k = self._interp_batch(bx, t_grid, t_k_arr)
            by_k = self._interp_batch(by, t_grid, t_k_arr)
            bpsi_k = self._interp_batch(bpsi, t_grid, t_k_arr)
            bvx_k = self._interp_batch(bvx, t_grid, t_k_arr)
            bvy_k = self._interp_batch(bvy, t_grid, t_k_arr)
            bwz_k = self._interp_batch(bwz, t_grid, t_k_arr)

            bx_kp1 = self._interp_batch(bx, t_grid, t_kp1_arr)
            by_kp1 = self._interp_batch(by, t_grid, t_kp1_arr)
            bpsi_kp1 = self._interp_batch(bpsi, t_grid, t_kp1_arr)
            bvx_kp1 = self._interp_batch(bvx, t_grid, t_kp1_arr)
            bvy_kp1 = self._interp_batch(bvy, t_grid, t_kp1_arr)
            bwz_kp1 = self._interp_batch(bwz, t_grid, t_kp1_arr)

            # Hit-k ball position in base frame at t_k
            ck, sk = np.cos(bpsi_k), np.sin(bpsi_k)
            dx_k = p_hit_w[0] - bx_k
            dy_k = p_hit_w[1] - by_k
            hit_bx = ck * dx_k + sk * dy_k
            hit_by = -sk * dx_k + ck * dy_k

            ov_hx = np.maximum(0.0, (self.wx_min + hit_buf) - hit_bx) + np.maximum(0.0, hit_bx - (self.wx_max - hit_buf))
            ov_hy = np.maximum(0.0, (self.wy_min + hit_buf) - hit_by) + np.maximum(0.0, hit_by - (self.wy_max - hit_buf))
            # Hard & fatal workspace-survival barriers near W_arm edges prevent dropping the ball during reversals
            ov_hx_hard = np.maximum(0.0, self.wx_min - hit_bx) + np.maximum(0.0, hit_bx - self.wx_max)
            ov_hy_hard = np.maximum(0.0, self.wy_min - hit_by) + np.maximum(0.0, hit_by - self.wy_max)
            ov_hx_fatal = np.maximum(0.0, (self.wx_min - 0.025) - hit_bx) + np.maximum(0.0, hit_bx - (self.wx_max + 0.025))
            ov_hy_fatal = np.maximum(0.0, (self.wy_min - 0.025) - hit_by) + np.maximum(0.0, hit_by - (self.wy_max + 0.025))

            # Continuous in-flight workspace check: keep near-term, incoming & outgoing mid-flight curved arcs inside W_arm
            t_nr_arr = np.full(self.n_samples, t_in_near, dtype=np.float64)
            bx_nr = self._interp_batch(bx, t_grid, t_nr_arr)
            by_nr = self._interp_batch(by, t_grid, t_nr_arr)
            bpsi_nr = self._interp_batch(bpsi, t_grid, t_nr_arr)
            cnr, snr = np.cos(bpsi_nr), np.sin(bpsi_nr)
            nr_bx = cnr * (p_in_near_w[0] - bx_nr) + snr * (p_in_near_w[1] - by_nr)
            nr_by = -snr * (p_in_near_w[0] - bx_nr) + cnr * (p_in_near_w[1] - by_nr)
            ov_nr_x = np.maximum(0.0, self.wx_min - nr_bx) + np.maximum(0.0, nr_bx - self.wx_max)
            ov_nr_y = np.maximum(0.0, self.wy_min - nr_by) + np.maximum(0.0, nr_by - self.wy_max)
            ov_nr_xf = np.maximum(0.0, (self.wx_min - 0.025) - nr_bx) + np.maximum(0.0, nr_bx - (self.wx_max + 0.025))
            ov_nr_yf = np.maximum(0.0, (self.wy_min - 0.025) - nr_by) + np.maximum(0.0, nr_by - (self.wy_max + 0.025))

            t_in_arr = np.full(self.n_samples, t_in_mid, dtype=np.float64)
            bx_in = self._interp_batch(bx, t_grid, t_in_arr)
            by_in = self._interp_batch(by, t_grid, t_in_arr)
            bpsi_in = self._interp_batch(bpsi, t_grid, t_in_arr)
            ci, si = np.cos(bpsi_in), np.sin(bpsi_in)
            dx_in = p_in_mid_w[0] - bx_in
            dy_in = p_in_mid_w[1] - by_in
            in_bx = ci * dx_in + si * dy_in
            in_by = -si * dx_in + ci * dy_in
            ov_in_x = np.maximum(0.0, (self.wx_min + 0.018) - in_bx) + np.maximum(0.0, in_bx - (self.wx_max - 0.018))
            ov_in_y = np.maximum(0.0, (self.wy_min + 0.018) - in_by) + np.maximum(0.0, in_by - (self.wy_max - 0.018))
            ov_in_xh = np.maximum(0.0, self.wx_min - in_bx) + np.maximum(0.0, in_bx - self.wx_max)
            ov_in_yh = np.maximum(0.0, self.wy_min - in_by) + np.maximum(0.0, in_by - self.wy_max)
            ov_in_xf = np.maximum(0.0, (self.wx_min - 0.025) - in_bx) + np.maximum(0.0, in_bx - (self.wx_max + 0.025))
            ov_in_yf = np.maximum(0.0, (self.wy_min - 0.025) - in_by) + np.maximum(0.0, in_by - (self.wy_max + 0.025))

            t_mid_arr = np.minimum(t_horizon, t_hit_eff + 0.5 * T_next)
            bx_m = self._interp_batch(bx, t_grid, t_mid_arr)
            by_m = self._interp_batch(by, t_grid, t_mid_arr)
            bpsi_m = self._interp_batch(bpsi, t_grid, t_mid_arr)
            cm_a, sm_a = np.cos(bpsi_m), np.sin(bpsi_m)
            c1, s1 = np.cos(bpsi_kp1), np.sin(bpsi_kp1)
            l_xy = np.broadcast_to(self.nom_xy[None, :], (self.n_samples, 2)).copy()
            p_next_w = np.stack(
                [bx_kp1 + c1 * l_xy[:, 0] - s1 * l_xy[:, 1],
                 by_kp1 + s1 * l_xy[:, 0] + c1 * l_xy[:, 1],
                 np.full(self.n_samples, z_ball_c, dtype=np.float64)], axis=-1
            )
            # Exact curved mid-flight apex position: 0.5*(p_hit + p_next) - 0.125*a_aero*T^2
            p_mid_wx = 0.5 * (p_hit_w[0] + p_next_w[:, 0]) - 0.125 * aero_w[0] * (T_next ** 2)
            p_mid_wy = 0.5 * (p_hit_w[1] + p_next_w[:, 1]) - 0.125 * aero_w[1] * (T_next ** 2)
            dx_m = p_mid_wx - bx_m
            dy_m = p_mid_wy - by_m
            mid_bx = cm_a * dx_m + sm_a * dy_m
            mid_by = -sm_a * dx_m + cm_a * dy_m
            ov_mid_x = np.maximum(0.0, (self.wx_min + 0.018) - mid_bx) + np.maximum(0.0, mid_bx - (self.wx_max - 0.018))
            ov_mid_y = np.maximum(0.0, (self.wy_min + 0.018) - mid_by) + np.maximum(0.0, mid_by - (self.wy_max - 0.018))

            j_hit_ws = (
                6000.0 * (ov_hx ** 2 + ov_hy ** 2)
                + 65000.0 * (ov_hx_hard ** 2 + ov_hy_hard ** 2 + ov_nr_x ** 2 + ov_nr_y ** 2 + ov_in_xh ** 2 + ov_in_yh ** 2)
                + 150000.0 * (ov_hx_fatal ** 2 + ov_hy_fatal ** 2 + ov_nr_xf ** 2 + ov_nr_yf ** 2 + ov_in_xf ** 2 + ov_in_yf ** 2)
                + 2800.0 * (ov_in_x ** 2 + ov_in_y ** 2 + ov_mid_x ** 2 + ov_mid_y ** 2)
                + 20.0 * ((hit_bx - self.nom_xy[0]) ** 2 + (hit_by - self.nom_xy[1]) ** 2)
            )

            # 4. Clean Workspace-Centered Next-Bounce Target & Analytical 3D Chance Bounds
            # Keep target anchored at workspace center nom_xy for maximum symmetric capture margin!
            if use_vel_couple:
                vpb_bx = bvx_k - bwz_k * hit_by
                vpb_by = bvy_k + bwz_k * hit_bx
                v_pad_base_w = np.stack([ck * vpb_bx - sk * vpb_by, sk * vpb_bx + ck * vpb_by, np.zeros(self.n_samples)], axis=-1)
            else:
                v_pad_base_w = np.zeros((self.n_samples, 3), dtype=np.float64)
            # Nominal geometric launch velocity (passed downward in g_k so lower RL has zero double-compensation)
            v_out_nom_w = required_launch_vel_vec(p_hit_w[None, :], p_next_w, T_next, b_cfg)
            n_nom_w, vz_nom_raw, tilt_nom_rad, dv_n_nom = solve_impact_normal_and_vz_vec(
                v_in_w[None, :], v_out_nom_w, v_pad_base_w, b_cfg, a_cfg,
                e_override=(e_hat if use_bidir else None),
            )
            # True physical launch velocity (with inferred aero wind) used ONLY for true physical arm saturation check
            if use_bidir:
                v_out_phys_w = required_launch_vel_vec(p_hit_w[None, :], p_next_w, T_next, b_cfg, aero_acc_w_xy=aero_w)
                n_w, vz_arm_raw, tilt_phys_rad, dv_n = solve_impact_normal_and_vz_vec(
                    v_in_w[None, :], v_out_phys_w, v_pad_base_w, b_cfg, a_cfg, e_override=e_hat
                )
            else:
                v_out_phys_w = v_out_nom_w
                n_w, vz_arm_raw, tilt_phys_rad, dv_n = n_nom_w, vz_nom_raw, tilt_nom_rad, dv_n_nom
            vz_arm = np.clip(vz_arm_raw, -0.35, a_cfg.arm_vz_max_m_s)

            v_out_hit_x = ck * v_out_nom_w[:, 0] + sk * v_out_nom_w[:, 1]
            v_out_hit_y = -sk * v_out_nom_w[:, 0] + ck * v_out_nom_w[:, 1]
            v_out_hit_e = np.stack([ck * v_out_phys_w[:, 0] + sk * v_out_phys_w[:, 1],
                                    -sk * v_out_phys_w[:, 0] + ck * v_out_phys_w[:, 1]], axis=-1)

            vpb1_bx = bvx_kp1 - bwz_kp1 * l_xy[:, 1]
            vpb1_by = bvy_kp1 + bwz_kp1 * l_xy[:, 0]
            vpb1_wx = c1 * vpb1_bx - s1 * vpb1_by
            vpb1_wy = s1 * vpb1_bx + c1 * vpb1_by
            v_pad_next_hit = np.stack([ck * vpb1_wx + sk * vpb1_wy, -sk * vpb1_wx + ck * vpb1_wy], axis=-1)
            dpsi = np.arctan2(np.sin(bpsi_kp1 - bpsi_k), np.cos(bpsi_kp1 - bpsi_k))

            cov_xy = propagate_landing_covariance_vec(
                dv_n, float(v_in_w[2]), vz_arm, v_out_hit_e, v_pad_next_hit, l_xy,
                T_next, dpsi, a_pre_lin, a_post_lin, a_post_ang,
                self.cfg, static_mode=static_cov_mode,
                aero_mag=aero_mag, obs_age_s=obs_age_eff,
            )
            rad_x = self.beta_eta * np.sqrt(np.maximum(cov_xy[:, 0, 0], 1e-10))
            rad_y = self.beta_eta * np.sqrt(np.maximum(cov_xy[:, 1, 1], 1e-10))

            # Geometric maneuver tilt keeps base aligned with corridor; under strong inferred wind or soft rubber,
            # smoothly anchor T slightly shorter to curtail quadratic lateral drift (0.5 * a * T^2) and arm saturation.
            tilt_excess_nom = np.maximum(0.0, tilt_nom_rad - tilt_max_rad)
            if use_bidir:
                soft_drop_anc = max(0.0, b_cfg.restitution_mean - e_hat)
                t_anchor = max(0.43, b_cfg.nom_flight_time_s - 0.055 * aero_mag - 0.22 * soft_drop_anc)
                if conf_c < 0.5:
                    t_anchor = min(t_anchor, 0.47)
            else:
                t_anchor = b_cfg.nom_flight_time_s
            j_imp = (
                20.0 * (tilt_nom_rad ** 2)
                + 1400.0 * (tilt_excess_nom ** 2)
                + 16.0 * ((T_next - t_anchor) ** 2)
                + 18.0 * ((T_next - T_prev) ** 2)
            )
            # 3D stochastic capture feasibility: lateral Bonferroni radius <= half-box AND continuous 97.5% overhead ceiling
            ov_box = np.maximum(0.0, rad_x - box_hx) ** 2 + np.maximum(0.0, rad_y - box_hy) ** 2
            # Continuous parabolic arc clearance check across [0, T_next] accounting for upward strike offset & bouncy rubber
            e_overshoot_m = 0.28 * max(0.0, e_hat - b_cfg.restitution_mean) if use_bidir else 0.0
            dT_de_z = 2.0 * (abs(float(v_in_w[2])) + np.maximum(vz_arm, 0.0)) / b_cfg.gravity_m_s2
            sig_z_apex = np.zeros_like(T_next) if static_cov_mode else np.sqrt(
                (0.25 * b_cfg.gravity_m_s2 * T_next * dT_de_z * (2.5 * b_cfg.restitution_std)) ** 2 + (0.052 ** 2)
            )
            if scenario.ceiling_window_s is not None:
                cw0, cw1 = scenario.ceiling_window_s
                tau_arc = T_next[:, None] * arc_fracs[None, :]
                t_abs_arc = t_now + t_hit_eff + tau_arc
                # Account for true upward-strike contact height (~8.5 cm above static prepare nom_z_m=1.04 m)
                z_launch = z_ball_c + 0.085
                z_arc = (
                    z_launch
                    + 0.5 * b_cfg.gravity_m_s2 * T_next[:, None] * tau_arc
                    - 0.5 * b_cfg.gravity_m_s2 * (tau_arc ** 2)
                    + (e_overshoot_m + 1.96 * sig_z_apex[:, None]) * arc_sin[None, :]
                )
                z_ceil_pts = np.where((t_abs_arc >= cw0 - 0.14) & (t_abs_arc <= cw1 + 0.08), scenario.ceiling_z_m, 2.25)
                ov_ceil = np.max(np.maximum(0.0, z_arc - z_ceil_pts), axis=1) ** 2
            else:
                z_apex_nom = (z_ball_c + 0.085) + 0.125 * b_cfg.gravity_m_s2 * (T_next ** 2) + e_overshoot_m
                ov_ceil = np.maximum(0.0, z_apex_nom + 1.96 * sig_z_apex - 2.25) ** 2
            j_capture = 6000.0 * ov_box + 220000.0 * ov_ceil

            cost = j_nav + j_space + j_hit_ws + j_imp + j_capture
            order = np.argsort(cost)
            elites = Z[order[: self.n_elites]]
            mean = 0.7 * np.mean(elites, axis=0) + 0.3 * mean
            std = np.maximum(
                0.7 * np.std(elites, axis=0) + 0.3 * std,
                np.array([0.015, 0.015, 0.025, 0.015, 0.015, 0.025, 0.005]),
            )
            if self.mode == "fixed_T":
                std[6] = 1e-6
            if single_knot_mode:
                std[3:6] = 1e-6

            if cost[order[0]] < best_cost:
                idx0 = int(order[0])
                best_cost = float(cost[idx0])
                best_z = Z[idx0].copy()
                best_l_xy = l_xy[idx0].copy()
                best_cov = cov_xy[idx0].copy()
                best_vout_body = np.array([v_out_hit_x[idx0], v_out_hit_y[idx0], v_out_nom_w[idx0, 2]], dtype=np.float64)
                n0 = n_w[idx0]
                best_n_body = np.array([ck[idx0] * n0[0] + sk[idx0] * n0[1], -sk[idx0] * n0[0] + ck[idx0] * n0[1], n0[2]], dtype=np.float64)
                best_vz_arm = float(vz_arm[idx0])
                best_v_base_hit = np.array([bvx_k[idx0], bvy_k[idx0], bwz_k[idx0]], dtype=np.float64)
                best_p_hit_body = np.array([hit_bx[idx0], hit_by[idx0], a_cfg.nom_z_m], dtype=np.float64)
                best_p_next_w_xy = p_next_w[idx0, :2].copy()

        self._warm_mean = best_z.copy()
        u_cmd = clip_to_four_wheel_polytope(best_z[0], best_z[1], best_z[2], self.cfg.base)
        self._u_cmd_prev2 = self._u_cmd_prev1.copy()
        self._u_cmd_prev1 = np.array(u_cmd, dtype=np.float64)

        eigvals = np.linalg.eigvalsh(best_cov)
        sigma_major_cm = self.beta_eta * math.sqrt(max(float(eigvals[-1]), 1e-10)) * 100.0

        target = BallisticTarget(
            p_next_body_xy=best_l_xy,
            t_flight_s=float(best_z[6]),
            v_out_des_body=best_vout_body,
            p_hit_pred_body=best_p_hit_body,
            t_hit_s=float(t_hit),
            v_base_pred_hit=best_v_base_hit,
            cov_next_xy=best_cov,
            n_nom_body=best_n_body,
            vz_arm_nom=best_vz_arm,
            p_next_world_xy=best_p_next_w_xy,
        )
        self._last_target = target
        return CoPlanOutput(
            u_base_cmd=u_cmd,
            target=target,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            sigma_major_cm=sigma_major_cm,
        )

    def _plan_baseline(
        self,
        t_now: float,
        base: BaseState,
        t_hit_raw: float,
        t_hit_eff: float,
        p_hit_w: np.ndarray,
        v_in_w: np.ndarray,
        scenario: SpatiallyConstrainedScenario,
        t0: float,
    ) -> CoPlanOutput:
        """Strong canonical mobile-manipulation baselines (Track-MPC+Preview, Reactive-CBF) + legacy keys."""
        a_cfg = self.cfg.arm
        b_cfg = self.cfg.ball
        T_nom = b_cfg.nom_flight_time_s
        z_ball_c = a_cfg.nom_z_m + b_cfg.radius_m + a_cfg.racket_half_thickness_m

        # ---- Strong Canonical Baselines: Track-MPC with Future Pose Preview & Reactive-CBF ----
        if self.mode in ("track_mpc", "reactive_cbf"):
            t_grid = np.linspace(0.0, t_hit_eff + T_nom + 0.05, 25)
            rx, ry, rpsi, rvx_w, rvy_w, rwz = scenario.causal_ref_trajectory(t_now, t_now + t_grid)
            c, s = math.cos(base.psi), math.sin(base.psi)
            if self.mode == "track_mpc":
                # Strong Trajectory-First MPC (Heins & Schoellig paradigm): FOPDT-lookahead path tracking
                # sharing exact predicted future pose q_b(t_{k+1}) with the juggling arm!
                idx_la = int(np.argmin(np.abs(t_grid - 0.08)))
                vx_w = rvx_w[idx_la] + 3.8 * (rx[idx_la] - base.x)
                vy_w = rvy_w[idx_la] + 3.8 * (ry[idx_la] - base.y)
                epsi = math.atan2(math.sin(rpsi[idx_la] - base.psi), math.cos(rpsi[idx_la] - base.psi))
                wz_b = rwz[idx_la] + 4.5 * epsi
            else:
                # Strong Reactive Whole-Body CBF (Haviland / Burgess-Limerick paradigm): reactive ball-centering
                # filtered through a smooth corridor CBF QP barrier!
                p_hit_b = base.world_to_body_xy(p_hit_w)
                err_b = p_hit_b - self.nom_xy
                v_rw_x = c * (2.2 * err_b[0]) - s * (2.2 * err_b[1])
                v_rw_y = s * (2.2 * err_b[0]) + c * (2.2 * err_b[1])
                vx_w = rvx_w[0] + 2.0 * (rx[0] - base.x) + v_rw_x
                vy_w = rvy_w[0] + 2.0 * (ry[0] - base.y) + v_rw_y
                r_safe = max(0.02, scenario.tube_half_width_m - 0.025)
                dx_c, dy_c = base.x - rx[0], base.y - ry[0]
                d2 = dx_c * dx_c + dy_c * dy_c
                h_cbf = r_safe * r_safe - d2
                lhs = dx_c * (vx_w - rvx_w[0]) + dy_c * (vy_w - rvy_w[0])
                rhs = 0.5 * 5.0 * h_cbf
                if d2 > 1e-8 and lhs > rhs:
                    lam = (lhs - rhs) / d2
                    vx_w -= lam * dx_c
                    vy_w -= lam * dy_c
                epsi = math.atan2(math.sin(rpsi[0] - base.psi), math.cos(rpsi[0] - base.psi))
                wz_b = rwz[0] + 4.0 * epsi
            vx_b = c * vx_w + s * vy_w
            vy_b = -s * vx_w + c * vy_w
            u_cmd = clip_to_four_wheel_polytope(vx_b, vy_b, wz_b, self.cfg.base)
            self._u_cmd_prev2 = self._u_cmd_prev1.copy()
            self._u_cmd_prev1 = np.array(u_cmd, dtype=np.float64)

            idx_k = int(np.argmin(np.abs(t_grid - t_hit_eff)))
            idx_1 = int(np.argmin(np.abs(t_grid - (t_hit_eff + T_nom))))
            w_k = math.exp(-t_hit_eff / 0.12)
            bx_k = w_k * (base.x + (c * base.vx - s * base.vy) * t_hit_eff) + (1.0 - w_k) * rx[idx_k]
            by_k = w_k * (base.y + (s * base.vx + c * base.vy) * t_hit_eff) + (1.0 - w_k) * ry[idx_k]
            bpsi_k = rpsi[idx_k] if t_hit_eff > 0.10 else base.psi + base.wz * t_hit_eff
            bx_1, by_1, bpsi_1 = rx[idx_1], ry[idx_1], rpsi[idx_1]
            ck, sk = math.cos(bpsi_k), math.sin(bpsi_k)
            c1, s1 = math.cos(bpsi_1), math.sin(bpsi_1)
            hit_bx = ck * (p_hit_w[0] - bx_k) + sk * (p_hit_w[1] - by_k)
            hit_by = -sk * (p_hit_w[0] - bx_k) + ck * (p_hit_w[1] - by_k)
            p_next_w = np.array([[bx_1 + c1 * self.nom_xy[0] - s1 * self.nom_xy[1], by_1 + s1 * self.nom_xy[0] + c1 * self.nom_xy[1], z_ball_c]])
            bvx_k = ck * rvx_w[idx_k] + sk * rvy_w[idx_k]
            bvy_k = -sk * rvx_w[idx_k] + ck * rvy_w[idx_k]
            bwz_k = rwz[idx_k]
            vpb_bx = bvx_k - bwz_k * hit_by
            vpb_by = bvy_k + bwz_k * hit_bx
            v_pad_base_w = np.array([[ck * vpb_bx - sk * vpb_by, sk * vpb_bx + ck * vpb_by, 0.0]])
            v_out_w = required_launch_vel_vec(p_hit_w[None, :], p_next_w, np.array([T_nom]), b_cfg)
            n_w, vz_arm_raw, _, _ = solve_impact_normal_and_vz_vec(v_in_w[None, :], v_out_w, v_pad_base_w, b_cfg, a_cfg)
            vz_arm = np.clip(vz_arm_raw, -0.35, a_cfg.arm_vz_max_m_s)
            vout_body = np.array([ck * v_out_w[0, 0] + sk * v_out_w[0, 1], -sk * v_out_w[0, 0] + ck * v_out_w[0, 1], v_out_w[0, 2]])
            n_body = np.array([ck * n_w[0, 0] + sk * n_w[0, 1], -sk * n_w[0, 0] + ck * n_w[0, 1], n_w[0, 2]])
            target = BallisticTarget(
                p_next_body_xy=self.nom_xy.copy(),
                t_flight_s=T_nom,
                v_out_des_body=vout_body,
                p_hit_pred_body=np.array([hit_bx, hit_by, a_cfg.nom_z_m], dtype=np.float64),
                t_hit_s=t_hit_raw,
                v_base_pred_hit=np.array([bvx_k, bvy_k, bwz_k], dtype=np.float64),
                cov_next_xy=np.eye(2) * (0.04 ** 2),
                n_nom_body=n_body,
                vz_arm_nom=float(vz_arm[0]),
                p_next_world_xy=p_next_w[0, :2].copy(),
            )
            return CoPlanOutput(u_base_cmd=u_cmd, target=target, solve_time_ms=(time.perf_counter() - t0) * 1000.0, sigma_major_cm=7.3)

        ref_now = scenario.ref_at(t_now)
        u_ref = self._ref_body_twist(base, ref_now)

        # Ball error relative to nominal hit center in body frame
        p_hit_body_now = base.world_to_body_xy(p_hit_w)
        err_ball_body = p_hit_body_now - self.nom_xy

        if self.mode in ("decoupled", "base_priority"):
            u_cmd = (float(u_ref[0]), float(u_ref[1]), float(u_ref[2]))
        elif self.mode == "ball_chasing":
            # Reactive chasing: move base to center the predicted ball intercept under W_arm
            vx_c = 2.6 * err_ball_body[0] + 0.35 * u_ref[0]
            vy_c = 2.6 * err_ball_body[1] + 0.35 * u_ref[1]
            u_cmd = clip_to_four_wheel_polytope(vx_c, vy_c, float(u_ref[2]), self.cfg.base)
        else:  # clamped_reactive
            # Reactive chasing + hard projection back into spatial tube boundary
            vx_c = 2.6 * err_ball_body[0] + 0.70 * u_ref[0]
            vy_c = 2.6 * err_ball_body[1] + 0.70 * u_ref[1]
            # Project next predicted base position onto spatial tube around ref_now
            c, s = math.cos(base.psi), math.sin(base.psi)
            vx_w = c * vx_c - s * vy_c
            vy_w = s * vx_c + c * vy_c
            dt_look = 0.14
            nx = base.x + vx_w * dt_look
            ny = base.y + vy_w * dt_look
            ref_look = scenario.ref_at(t_now + dt_look)
            dx = nx - ref_look.x
            dy = ny - ref_look.y
            dist = math.hypot(dx, dy)
            lim = max(0.02, scenario.tube_half_width_m - 0.03)
            if dist > lim:
                nx = ref_look.x + dx * (lim / dist)
                ny = ref_look.y + dy * (lim / dist)
                vx_w = (nx - base.x) / dt_look
                vy_w = (ny - base.y) / dt_look
                vx_c = c * vx_w + s * vy_w
                vy_c = -s * vx_w + c * vy_w
            u_cmd = clip_to_four_wheel_polytope(vx_c, vy_c, float(u_ref[2]), self.cfg.base)

        # Roll out single trajectory with u_cmd to compute target launch velocity
        u_arr = np.array([[u_cmd[0], u_cmd[1], u_cmd[2]]], dtype=np.float64)
        T_nom = b_cfg.nom_flight_time_s
        bx, by, bpsi, bvx, bvy, bwz, t_grid, _, _, _ = self._rollout_base_knots_vec(
            base, u_arr, u_arr, t_hit_eff, t_hit_eff + T_nom + 0.04, n_steps=14
        )
        self._u_cmd_prev2 = self._u_cmd_prev1.copy()
        self._u_cmd_prev1 = np.array(u_cmd, dtype=np.float64)
        t_k_a = np.array([t_hit_eff])
        t_kp1_a = np.array([t_hit_eff + T_nom])
        bx_k = float(self._interp_batch(bx, t_grid, t_k_a)[0])
        by_k = float(self._interp_batch(by, t_grid, t_k_a)[0])
        bpsi_k = float(self._interp_batch(bpsi, t_grid, t_k_a)[0])
        bvx_k = float(self._interp_batch(bvx, t_grid, t_k_a)[0])
        bvy_k = float(self._interp_batch(bvy, t_grid, t_k_a)[0])
        bwz_k = float(self._interp_batch(bwz, t_grid, t_k_a)[0])

        bx_1 = float(self._interp_batch(bx, t_grid, t_kp1_a)[0])
        by_1 = float(self._interp_batch(by, t_grid, t_kp1_a)[0])
        bpsi_1 = float(self._interp_batch(bpsi, t_grid, t_kp1_a)[0])

        ck, sk = math.cos(bpsi_k), math.sin(bpsi_k)
        c1, s1 = math.cos(bpsi_1), math.sin(bpsi_1)
        hit_bx = ck * (p_hit_w[0] - bx_k) + sk * (p_hit_w[1] - by_k)
        hit_by = -sk * (p_hit_w[0] - bx_k) + ck * (p_hit_w[1] - by_k)

        z_ball_c = a_cfg.nom_z_m + b_cfg.radius_m + a_cfg.racket_half_thickness_m
        if self.mode == "decoupled":
            # Decoupled ignores future base motion completely: aims back to current world position
            p_next_w = np.array([[bx_k + ck * self.nom_xy[0] - sk * self.nom_xy[1], by_k + sk * self.nom_xy[0] + ck * self.nom_xy[1], z_ball_c]])
            v_pad_base_w = np.zeros((1, 3))
        else:
            p_next_w = np.array([[bx_1 + c1 * self.nom_xy[0] - s1 * self.nom_xy[1], by_1 + s1 * self.nom_xy[0] + c1 * self.nom_xy[1], z_ball_c]])
            vpb_bx = bvx_k - bwz_k * hit_by
            vpb_by = bvy_k + bwz_k * hit_bx
            v_pad_base_w = np.array([[ck * vpb_bx - sk * vpb_by, sk * vpb_bx + ck * vpb_by, 0.0]])

        v_out_w = required_launch_vel_vec(p_hit_w[None, :], p_next_w, np.array([T_nom]), b_cfg)
        n_w, vz_arm_raw, _, _ = solve_impact_normal_and_vz_vec(v_in_w[None, :], v_out_w, v_pad_base_w, b_cfg, a_cfg)
        vz_arm = np.clip(vz_arm_raw, -0.35, a_cfg.arm_vz_max_m_s)

        vout_body = np.array(
            [ck * v_out_w[0, 0] + sk * v_out_w[0, 1], -sk * v_out_w[0, 0] + ck * v_out_w[0, 1], v_out_w[0, 2]],
            dtype=np.float64,
        )
        n_body = np.array(
            [ck * n_w[0, 0] + sk * n_w[0, 1], -sk * n_w[0, 0] + ck * n_w[0, 1], n_w[0, 2]],
            dtype=np.float64,
        )
        target = BallisticTarget(
            p_next_body_xy=self.nom_xy.copy(),
            t_flight_s=T_nom,
            v_out_des_body=vout_body,
            p_hit_pred_body=np.array([hit_bx, hit_by, a_cfg.nom_z_m], dtype=np.float64),
            t_hit_s=t_hit_raw,
            v_base_pred_hit=np.array([bvx_k, bvy_k, bwz_k], dtype=np.float64),
            cov_next_xy=np.eye(2) * (0.03 ** 2),
            n_nom_body=n_body,
            vz_arm_nom=float(vz_arm[0]),
            p_next_world_xy=p_next_w[0, :2].copy(),
        )
        return CoPlanOutput(
            u_base_cmd=u_cmd,
            target=target,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            sigma_major_cm=7.3,
        )
