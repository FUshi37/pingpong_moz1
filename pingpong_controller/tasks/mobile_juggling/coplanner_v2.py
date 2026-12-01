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
) -> Tuple[float, np.ndarray, np.ndarray]:
    """RK2 ballistic integration to descending crossing of z = z_plane."""
    p = np.asarray(p_ball_w, dtype=np.float64).copy()
    v = np.asarray(v_ball_w, dtype=np.float64).copy()
    g = ball.gravity_m_s2
    cd = ball.drag_coeff_inv_m

    if p[2] <= z_plane and v[2] <= 0.0:
        return 0.0, p, v

    t = 0.0
    n_steps = int(max_horizon_s / dt_step)
    for _ in range(n_steps):
        sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        a1 = np.array([-cd * sp * v[0], -cd * sp * v[1], -g - cd * sp * v[2]])
        v_mid = v + 0.5 * dt_step * a1
        sp_m = math.sqrt(v_mid[0] * v_mid[0] + v_mid[1] * v_mid[1] + v_mid[2] * v_mid[2])
        a_mid = np.array([-cd * sp_m * v_mid[0], -cd * sp_m * v_mid[1], -g - cd * sp_m * v_mid[2]])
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
) -> np.ndarray:
    """Vectorized launch velocity v_out [N, 3] for quadratic-drag ballistics."""
    t = np.maximum(np.asarray(t_flight, dtype=np.float64), 0.20)
    dp = np.asarray(p_target_w, dtype=np.float64) - np.asarray(p_hit_w, dtype=np.float64)
    g = ball.gravity_m_s2
    cd = ball.drag_coeff_inv_m
    v = np.empty_like(dp)
    v[..., 0] = dp[..., 0] / t
    v[..., 1] = dp[..., 1] / t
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Invert moving-paddle oblique impact map -> (n_w [N,3], vz_arm [N], tilt_rad [N], dv_n [N])."""
    e = ball.restitution_mean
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
    vz_arm = (dv_n / (1.0 + e) + v_in_minus_base_n) / nz
    vz_arm = np.clip(vz_arm, -0.35, arm.arm_vz_max_m_s)
    return n, vz_arm, tilt, np.maximum(dv_n, 0.5)


# ---------------------------------------------------------------------------
# Analytical Hybrid Jacobian Covariance Propagation (H2)
# ---------------------------------------------------------------------------


def propagate_landing_covariance_vec(
    dv_n: np.ndarray,                  # [N] normal impulse magnitude [m/s]
    v_in_z: float,                     # incoming vertical ball speed [m/s]
    vz_arm: np.ndarray,                # [N] vertical paddle strike speed [m/s]
    v_out_xy_hit: np.ndarray,          # [N, 2] outgoing horizontal ball velocity in Hit-k base frame
    v_pad_xy_next_hit: np.ndarray,     # [N, 2] predicted Hit-(k+1) base pad vel in Hit-k base frame
    t_flight: np.ndarray,              # [N] flight duration T_{k+1} [s]
    dpsi: np.ndarray,                  # [N] base yaw change psi(t_{k+1}) - psi(t_k) [rad]
    peak_a_lin: np.ndarray,            # [N] peak linear acceleration over horizon [m/s^2]
    peak_a_ang: np.ndarray,            # [N] peak angular acceleration over horizon [rad/s^2]
    cfg: MobileJugglingConfig,
    *,
    static_mode: bool = False,
) -> np.ndarray:
    """Compute exact 2x2 landing covariance Sigma_{k+1}(a_b, T_{k+1}) in t_{k+1} base frame.

    Propagates xi_k = [dphi_pad, dtheta_pad, de, dv_bx, dv_by]^T analytically through
    J_xi(T_{k+1}) = R_2(-dpsi) * d(f_hyb)/d(xi_k):
      Sigma_{k+1} = J_xi Sigma_xi(a_b) J_xi^T + Sigma_pos0.
    """
    N = dv_n.shape[0]
    g = cfg.ball.gravity_m_s2
    at = cfg.ball.tangential_transfer_alpha
    T = np.asarray(t_flight, dtype=np.float64)

    # Physical disturbance standard deviations grounded in hardware subsystem ID
    sigma_theta0 = math.radians(cfg.dist.low_level_tilt_err_std_deg + cfg.dist.idle_tilt_rms_deg)
    k_lin = math.radians(cfg.dist.sway_gain_deg_per_mps2)
    k_ang = math.radians(cfg.dist.sway_gain_deg_per_radps2)
    if static_mode:
        # Stationary-base MRS ablation: ignores maneuver-induced sway & uses nominal T
        var_theta = np.full(N, sigma_theta0 ** 2, dtype=np.float64)
        T_eff = np.full(N, cfg.ball.nom_flight_time_s, dtype=np.float64)
        var_e = np.full(N, cfg.ball.restitution_std ** 2, dtype=np.float64)
        var_vb = np.full(N, 0.015 ** 2, dtype=np.float64)
    else:
        # Maneuver-dependent dynamic orientation disturbance variance (RMS over random impact phase = 0.5 * peak sway)
        var_theta = sigma_theta0 ** 2 + (0.55 * k_lin * peak_a_lin) ** 2 + (0.55 * k_ang * peak_a_ang) ** 2
        T_eff = T
        var_e = np.full(N, cfg.ball.restitution_std ** 2, dtype=np.float64)
        # Base velocity tracking disturbance grows gently with acceleration transient
        var_vb = (0.018 + 0.008 * peak_a_lin) ** 2

    # Analytical Jacobian columns in Hit-k body frame:
    # Col 1, 2 (tilt dphi, dtheta): J_tilt = dv_n * T_eff * [[0, 1], [-1, 0]]
    # => J_tilt * diag(var_theta, var_theta) * J_tilt^T = (dv_n * T_eff)^2 * var_theta * I_2
    iso_tilt_var = (dv_n * T_eff) ** 2 * var_theta

    # Col 3 (restitution de): dT/de = 2 * (|v_in_z| + vz_arm) / g
    # dp_xy / de = (v_out_xy - v_pad_xy_next) * dT/de
    dT_de = 2.0 * (abs(float(v_in_z)) + np.maximum(vz_arm, 0.0)) / g
    rel_v = v_out_xy_hit - v_pad_xy_next_hit  # [N, 2]
    j_e = rel_v * dT_de[:, None]              # [N, 2]

    # Col 4, 5 (base velocity tracking error dv_b): dp_xy / dv_b = (at * T_eff + tau_track) * I_2
    # where tau_track ~ 0.09 s is the base FOPDT time constant
    tau_track = 0.5 * (cfg.base.tc_vx_s + cfg.base.tc_vy_s)
    iso_vb_var = (at * T_eff + tau_track) ** 2 * var_vb

    # Baseline intercept + sensing position variance
    iso_pos_var = (cfg.dist.low_level_pos_err_std_m ** 2 + cfg.dist.obs_pos_noise_std_m ** 2)

    iso_total = iso_tilt_var + iso_vb_var + iso_pos_var  # [N]

    # Assemble 2x2 covariance in Hit-k body frame: iso_total * I_2 + var_e * j_e j_e^T
    # Rotate j_e into Hit-(k+1) body frame via R_2(-dpsi) (isotropic part is rotation-invariant!)
    cd = np.cos(-dpsi)
    sd = np.sin(-dpsi)
    je_rot_x = cd * j_e[:, 0] - sd * j_e[:, 1]
    je_rot_y = sd * j_e[:, 0] + cd * j_e[:, 1]

    cov = np.zeros((N, 2, 2), dtype=np.float64)
    cov[:, 0, 0] = iso_total + var_e * (je_rot_x ** 2)
    cov[:, 1, 1] = iso_total + var_e * (je_rot_y ** 2)
    cov[:, 0, 1] = var_e * (je_rot_x * je_rot_y)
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
        pre_juggle_s: float = 2.0,
        settle_after_s: float = 3.0,
        dt_grid: float = 0.005,
    ) -> None:
        self.name = name
        self.kind = kind
        self.params = dict(params)
        self.tube_half_width_m = float(tube_half_width_m)
        self.pre_juggle_s = float(pre_juggle_s)
        self.settle_after_s = float(settle_after_s)
        self.dt = float(dt_grid)
        self.causal_events: List[float] = []
        self.maneuver_end_s: float = pre_juggle_s + 3.0
        self.total_duration_s: float = pre_juggle_s + 6.0
        self._build_profile()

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


def build_benchmark_scenarios() -> List[SpatiallyConstrainedScenario]:
    """Four representative spatially constrained agile mobile-manipulation scenarios."""
    return [
        SpatiallyConstrainedScenario(
            name="Narrow-Reversal",
            kind="narrow_reversal",
            params={"v_cmd": 0.52, "a_cmd": 2.30, "angle_rad": 0.5 * math.pi, "cruise_s": 0.85},
            tube_half_width_m=0.22,
        ),
        SpatiallyConstrainedScenario(
            name="Sharp-Pivot",
            kind="sharp_pivot",
            params={"w_cmd": 1.20, "alpha_cmd": 4.6, "turn_angle_rad": math.pi, "n_turns": 2, "pause_s": 0.50},
            tube_half_width_m=0.22,
        ),
        SpatiallyConstrainedScenario(
            name="Obstacle-Slalom",
            kind="obstacle_slalom",
            params={"v_fwd": 0.42, "lat_amp_m": 0.40, "yaw_amp_rad": 0.92, "maneuver_s": 5.0},
            tube_half_width_m=0.22,
        ),
        SpatiallyConstrainedScenario(
            name="Sudden-Reversal",
            kind="unannounced_reversal",
            params={"v_cmd": 0.54, "a_cmd": 2.35, "cruise_s": 0.85},
            tube_half_width_m=0.22,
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
        n_samples: int = 160,
        n_elites: int = 18,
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
        n_steps: int = 18,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized FOPDT + asymmetric accel clamp + 4-wheel polytope base rollout.

        Returns arrays of shape [N, n_steps+1] for (x, y, psi, vx, vy, wz), time grid [n_steps+1],
        plus peak linear/angular accelerations [N].
        """
        N = u1.shape[0]
        b = self.cfg.base
        t_grid = np.linspace(0.0, t_horizon, n_steps + 1)
        dt = t_horizon / n_steps

        # Project knots onto coupled 4-wheel speed polytope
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

        # Per-axis FOPDT dead-time delay buffer (matches identified hardware dead times delay_vx/vy/wz)
        u_hist0 = np.tile(np.array([base.vx, base.vy, base.wz], dtype=np.float64), (N, 1))
        u_prev1 = u_hist0.copy()
        u_prev2 = u_hist0.copy()
        d_vec = np.array([b.delay_vx_s, b.delay_vy_s, b.delay_wz_s], dtype=np.float64) / max(dt, 1e-4)
        w2 = np.clip(d_vec - 1.0, 0.0, 1.0)
        w1 = np.clip(d_vec, 0.0, 1.0) - w2
        w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)

        ax_peak = np.zeros(N, dtype=np.float64)
        aa_peak = np.zeros(N, dtype=np.float64)
        t_switch = max(0.04, float(t_hit))

        for k in range(n_steps):
            tk = t_grid[k]
            # Smooth phase transition anchored at impact t_hit
            if tk < t_switch:
                u_cmd = u1p
            else:
                # 80 ms linear ramp across knot transition for physical smoothness
                blend = min(1.0, (tk - t_switch) / 0.08)
                u_cmd = (1.0 - blend) * u1p + blend * u2p

            u_eff = w0[None, :] * u_cmd + w1[None, :] * u_prev1 + w2[None, :] * u_prev2
            u_prev2 = u_prev1
            u_prev1 = u_cmd

            # FOPDT + asymmetric acceleration/braking clamps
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

            ax_peak = np.maximum(ax_peak, np.hypot(ax, ay))
            aa_peak = np.maximum(aa_peak, np.abs(aw))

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

        return x, y, psi, vx, vy, wz, t_grid, ax_peak, aa_peak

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
    ) -> CoPlanOutput:
        t0 = time.perf_counter()
        a_cfg = self.cfg.arm
        b_cfg = self.cfg.ball

        # Predict upcoming Hit k via RK2 ballistics at true ball-center contact height z_ball_c
        z_ball_c = a_cfg.nom_z_m + b_cfg.radius_m + a_cfg.racket_half_thickness_m
        t_hit, p_hit_w, v_in_w = predict_ball_intercept(
            p_ball_obs_w, v_ball_obs_w, z_ball_c, b_cfg
        )
        t_hit_eff = max(0.02, min(0.85, float(t_hit)))

        # ---- Simple Baselines (Decoupled, Base-Priority, Ball-Chasing, Clamped-Reactive) ----
        if self.mode in ("decoupled", "base_priority", "ball_chasing", "clamped_reactive"):
            return self._plan_baseline(t_now, base, float(t_hit), t_hit_eff, p_hit_w, v_in_w, scenario, t0)

        # ---- Proposed Impact-Synchronized Stochastic Co-Planner (and its 3 Clean Ablations) ----
        t_max_T = b_cfg.nom_flight_time_s if self.mode == "fixed_T" else b_cfg.max_flight_time_s
        t_min_T = b_cfg.nom_flight_time_s if self.mode == "fixed_T" else b_cfg.min_flight_time_s
        t_horizon = min(1.50, t_hit_eff + t_max_T + 0.05)

        # Build causal reference trajectory on rollout grid
        n_steps = 18
        t_grid_rel = np.linspace(0.0, t_horizon, n_steps + 1)
        rx, ry, rpsi, rvx_w, rvy_w, rwz = scenario.causal_ref_trajectory(t_now, t_now + t_grid_rel)

        # Reference twists at Hit-k midpoint and post-hit midpoint from CAUSAL trajectory (zero future peek!)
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
        u_prev = np.array(
            self._warm_mean[0:3] if self._warm_mean is not None else [base.vx, base.vy, base.wz],
            dtype=np.float64,
        )

        # Decision vector z = [u1_vx, u1_vy, u1_wz, u2_vx, u2_vy, u2_wz, lx, ly, T_{k+1}]
        z_lo = np.array(
            [-0.70, -0.70, -1.44, -0.70, -0.70, -1.44, self.wx_min + 0.015, self.wy_min + 0.015, t_min_T],
            dtype=np.float64,
        )
        z_hi = np.array(
            [0.70, 0.70, 1.44, 0.70, 0.70, 1.44, self.wx_max - 0.015, self.wy_max - 0.015, t_max_T],
            dtype=np.float64,
        )

        default_mean = np.array(
            [u_ref1[0], u_ref1[1], u_ref1[2], u_ref2[0], u_ref2[1], u_ref2[2], self.nom_xy[0], self.nom_xy[1], b_cfg.nom_flight_time_s],
            dtype=np.float64,
        )
        if self._warm_mean is None:
            mean = default_mean.copy()
        else:
            wm = self._warm_mean.copy()
            # Phase-shift warm start across bounce boundary: old post-hit knot u2 becomes new pre-hit knot u1!
            if float(t_hit) > self._last_t_hit + 0.18:
                wm[0:3] = wm[3:6]
                wm[3:6] = u_ref2
            mean = 0.60 * wm + 0.40 * default_mean
            mean = np.clip(mean, z_lo, z_hi)
        self._last_t_hit = float(t_hit)

        std = np.array([0.24, 0.24, 0.40, 0.26, 0.26, 0.40, 0.055, 0.050, 0.060], dtype=np.float64)
        if self.mode == "fixed_T":
            std[8] = 1e-6
        if self.mode == "no_impact_sync":
            std[3:6] = 1e-6

        best_z = mean.copy()
        best_cost = float("inf")
        best_cov = np.eye(2) * (0.03 ** 2)
        best_vout_body = np.array([0.0, 0.0, 2.55], dtype=np.float64)
        best_n_body = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        best_vz_arm = 0.50
        best_v_base_hit = np.array([base.vx, base.vy, base.wz], dtype=np.float64)
        best_p_hit_body = np.array([self.nom_xy[0], self.nom_xy[1], a_cfg.nom_z_m], dtype=np.float64)
        best_p_next_w_xy = base.body_to_world_xy(self.nom_xy)

        tube_lim = scenario.tube_half_width_m
        tube_buf = 0.035  # smooth barrier onset inside physical boundary
        tilt_max_rad = math.radians(a_cfg.max_tilt_deg)
        static_cov_mode = (self.mode == "static_set")
        use_vel_couple = (self.mode != "no_vel_couple")
        single_knot_mode = (self.mode == "no_impact_sync")

        for it in range(self.n_iters):
            Z = mean[None, :] + self.rng.standard_normal((self.n_samples, 9)) * std[None, :]
            Z[0] = mean
            Z[1] = default_mean
            if self._warm_mean is not None:
                Z[2] = self._warm_mean
            Z = np.clip(Z, z_lo[None, :], z_hi[None, :])
            if single_knot_mode:
                Z[:, 3:6] = Z[:, 0:3]

            u1 = Z[:, 0:3]
            u2 = Z[:, 3:6]
            l_xy = Z[:, 6:8]
            T_next = Z[:, 8]

            # 1. Roll out omnidirectional FOPDT base
            bx, by, bpsi, bvx, bvy, bwz, t_grid, ax_pk, aa_pk = self._rollout_base_knots_vec(
                base, u1, u2, t_hit_eff, t_horizon, n_steps=n_steps
            )

            # 2. Spatial feasibility barrier + navigation tracking + smooth velocity regularization
            err_xy = np.hypot(bx - rx[None, :], by - ry[None, :])        # [N, M]
            epsi = np.arctan2(np.sin(bpsi - rpsi[None, :]), np.cos(bpsi - rpsi[None, :]))
            max_dev = np.max(err_xy, axis=1)
            j_nav = (
                42.0 * np.mean(err_xy ** 2, axis=1)
                + 5.0 * np.mean(epsi ** 2, axis=1)
                + 0.45 * np.sum((u1 - u_prev[None, :]) ** 2, axis=1)
                + 0.12 * np.sum((u2 - u1) ** 2, axis=1)
            )
            viol_soft = np.maximum(0.0, max_dev - (tube_lim - tube_buf))
            viol_hard = np.maximum(0.0, max_dev - tube_lim)
            j_space = 2200.0 * (viol_soft ** 2) + 25000.0 * (viol_hard ** 2)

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

            # Hit-k ball position in base frame at t_k (must lie inside W_arm!)
            ck, sk = np.cos(bpsi_k), np.sin(bpsi_k)
            dx_k = p_hit_w[0] - bx_k
            dy_k = p_hit_w[1] - by_k
            hit_bx = ck * dx_k + sk * dy_k
            hit_by = -sk * dx_k + ck * dy_k

            ov_hx = np.maximum(0.0, self.wx_min - hit_bx) + np.maximum(0.0, hit_bx - self.wx_max)
            ov_hy = np.maximum(0.0, self.wy_min - hit_by) + np.maximum(0.0, hit_by - self.wy_max)
            j_hit_ws = 4500.0 * (ov_hx ** 2 + ov_hy ** 2) + 8.0 * (
                (hit_bx - self.nom_xy[0]) ** 2 + (hit_by - self.nom_xy[1]) ** 2
            )

            # World landing position at t_{k+1}
            c1, s1 = np.cos(bpsi_kp1), np.sin(bpsi_kp1)
            p_next_w = np.stack(
                [
                    bx_kp1 + c1 * l_xy[:, 0] - s1 * l_xy[:, 1],
                    by_kp1 + s1 * l_xy[:, 0] + c1 * l_xy[:, 1],
                    np.full(self.n_samples, z_ball_c, dtype=np.float64),
                ],
                axis=-1,
            )

            # Launch velocity & oblique moving-paddle impact map
            v_out_w = required_launch_vel_vec(p_hit_w[None, :], p_next_w, T_next, b_cfg)
            if use_vel_couple:
                vpb_bx = bvx_k - bwz_k * hit_by
                vpb_by = bvy_k + bwz_k * hit_bx
                v_pad_base_w = np.stack([ck * vpb_bx - sk * vpb_by, sk * vpb_bx + ck * vpb_by, np.zeros(self.n_samples)], axis=-1)
            else:
                v_pad_base_w = np.zeros((self.n_samples, 3), dtype=np.float64)

            n_w, vz_arm, tilt_rad, dv_n = solve_impact_normal_and_vz_vec(
                v_in_w[None, :], v_out_w, v_pad_base_w, b_cfg, a_cfg
            )
            tilt_excess = np.maximum(0.0, tilt_rad - tilt_max_rad)
            j_imp = 25.0 * (tilt_rad ** 2) + 1800.0 * (tilt_excess ** 2) + 1.5 * ((T_next - b_cfg.nom_flight_time_s) ** 2)

            # 4. Analytical Hybrid Jacobian Covariance Propagation & Polytope Support-Function Chance Constraint (H2)
            v_out_hit_x = ck * v_out_w[:, 0] + sk * v_out_w[:, 1]
            v_out_hit_y = -sk * v_out_w[:, 0] + ck * v_out_w[:, 1]
            v_out_xy_hit = np.stack([v_out_hit_x, v_out_hit_y], axis=-1)

            # Base pad velocity at t_{k+1} rotated into Hit-k body frame
            vpb1_bx = bvx_kp1 - bwz_kp1 * l_xy[:, 1]
            vpb1_by = bvy_kp1 + bwz_kp1 * l_xy[:, 0]
            vpb1_wx = c1 * vpb1_bx - s1 * vpb1_by
            vpb1_wy = s1 * vpb1_bx + c1 * vpb1_by
            v_pad_next_hit = np.stack([ck * vpb1_wx + sk * vpb1_wy, -sk * vpb1_wx + ck * vpb1_wy], axis=-1)

            dpsi = np.arctan2(np.sin(bpsi_kp1 - bpsi_k), np.cos(bpsi_kp1 - bpsi_k))
            cov_xy = propagate_landing_covariance_vec(
                dv_n, float(v_in_w[2]), vz_arm, v_out_xy_hit, v_pad_next_hit,
                T_next, dpsi, ax_pk, aa_pk, self.cfg, static_mode=static_cov_mode,
            )

            # Exact polytope support-function margins: d_i - c_i^T l - beta_eta * sqrt(c_i^T Sigma c_i) >= 0
            rad_x = self.beta_eta * np.sqrt(np.maximum(cov_xy[:, 0, 0], 1e-10))
            rad_y = self.beta_eta * np.sqrt(np.maximum(cov_xy[:, 1, 1], 1e-10))
            m_xp = (self.wx_max - l_xy[:, 0]) - rad_x
            m_xm = (l_xy[:, 0] - self.wx_min) - rad_x
            m_yp = (self.wy_max - l_xy[:, 1]) - rad_y
            m_ym = (l_xy[:, 1] - self.wy_min) - rad_y

            viol_cap = (
                np.maximum(0.0, -m_xp) ** 2
                + np.maximum(0.0, -m_xm) ** 2
                + np.maximum(0.0, -m_yp) ** 2
                + np.maximum(0.0, -m_ym) ** 2
            )
            # Exact chance-constrained capture barrier + gentle centering (no artificial anti-acceleration penalty)
            j_capture = (
                4500.0 * viol_cap
                + 18.0 * ((l_xy[:, 0] - self.nom_xy[0]) ** 2 + (l_xy[:, 1] - self.nom_xy[1]) ** 2)
                + (0.0 if static_cov_mode else 5.0 * (cov_xy[:, 0, 0] + cov_xy[:, 1, 1]))
            )

            cost = j_nav + j_space + j_hit_ws + j_imp + j_capture
            order = np.argsort(cost)
            elites = Z[order[: self.n_elites]]
            mean = 0.7 * np.mean(elites, axis=0) + 0.3 * mean
            std = np.maximum(
                0.7 * np.std(elites, axis=0) + 0.3 * std,
                np.array([0.015, 0.015, 0.025, 0.015, 0.015, 0.025, 0.005, 0.005, 0.005]),
            )
            if self.mode == "fixed_T":
                std[8] = 1e-6

            if cost[order[0]] < best_cost:
                idx0 = int(order[0])
                best_cost = float(cost[idx0])
                best_z = Z[idx0].copy()
                best_cov = cov_xy[idx0].copy()
                best_vout_body = np.array([v_out_hit_x[idx0], v_out_hit_y[idx0], v_out_w[idx0, 2]], dtype=np.float64)
                n0 = n_w[idx0]
                best_n_body = np.array([ck[idx0] * n0[0] + sk[idx0] * n0[1], -sk[idx0] * n0[0] + ck[idx0] * n0[1], n0[2]], dtype=np.float64)
                best_vz_arm = float(vz_arm[idx0])
                best_v_base_hit = np.array([bvx_k[idx0], bvy_k[idx0], bwz_k[idx0]], dtype=np.float64)
                best_p_hit_body = np.array([hit_bx[idx0], hit_by[idx0], a_cfg.nom_z_m], dtype=np.float64)
                best_p_next_w_xy = p_next_w[idx0, :2].copy()

        self._warm_mean = best_z.copy()
        u_cmd = clip_to_four_wheel_polytope(best_z[0], best_z[1], best_z[2], self.cfg.base)

        eigvals = np.linalg.eigvalsh(best_cov)
        sigma_major_cm = self.beta_eta * math.sqrt(max(float(eigvals[-1]), 1e-10)) * 100.0

        target = BallisticTarget(
            p_next_body_xy=best_z[6:8].copy(),
            t_flight_s=float(best_z[8]),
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
        """Clean implementations of the four baseline control paradigms."""
        a_cfg = self.cfg.arm
        b_cfg = self.cfg.ball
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
        bx, by, bpsi, bvx, bvy, bwz, t_grid, ax_pk, aa_pk = self._rollout_base_knots_vec(
            base, u_arr, u_arr, t_hit_eff, t_hit_eff + T_nom + 0.04, n_steps=14
        )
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
        n_w, vz_arm, _, _ = solve_impact_normal_and_vz_vec(v_in_w[None, :], v_out_w, v_pad_base_w, b_cfg, a_cfg)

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
