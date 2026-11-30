"""Continuous Two-Step Coupled Base-Impact Co-Planner (CEM-MPC), Baselines & Ablations.

Implements:
  - Strict causal reference trajectories (`CorridorScenario`) with spatial corridor
    boundaries and maneuver completion time limits.
  - Continuous 3-iteration vectorized Cross-Entropy Method co-planner (`C`) optimizing
    two-stage continuous base trajectory modulation + Hit-k launch state (T_{k+1},
    body pre-positioning) subject to 4-wheel speed polytope, FOPDT dynamics, corridor
    clearance, base-velocity-coupled oblique impact map, calibrated capture set U_{k+1},
    and two-step recursive feasibility from the worst-case boundary of U_{k+1}.
  - Causal baselines: `B1` (Decoupled), `B2` (Base-Priority Lead-Ahead), `B2.5` (Tuned
    Weighted Blend of B2/B3), and `B3` (Ball-Priority Reactive Chasing).
  - Upper-level ablations: `C-noVel`, `C-nom`, `C-1step`, and `C-fixT`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
from .low_level_ik import HitCommand


# ---------------------------------------------------------------------------
# Base state & causal corridor scenario definitions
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
            [self.x + c * float(p_b[0]) - s * float(p_b[1]), self.y + s * float(p_b[0]) + c * float(p_b[1])],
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


class CorridorScenario:
    """Strictly causal mobile manipulation scenario with corridor clearance & time budget."""

    def __init__(
        self,
        name: str,
        group: str,
        kind: str,
        params: Dict[str, float],
        *,
        corridor_half_width_m: float = 0.22,
        pre_juggle_s: float = 2.2,
        settle_after_s: float = 2.8,
        dt_grid: float = 0.005,
    ) -> None:
        self.name = name
        self.group = group
        self.kind = kind
        self.params = dict(params)
        self.corridor_half_width_m = float(corridor_half_width_m)
        self.pre_juggle_s = float(pre_juggle_s)
        self.settle_after_s = float(settle_after_s)
        self.dt = float(dt_grid)
        self.causal_events: List[float] = []
        self.impulse_events: List[Tuple[float, np.ndarray]] = []
        self.maneuver_end_s: float = pre_juggle_s + 3.0
        self.total_duration_s: float = pre_juggle_s + 5.8
        self._build_profile()

    def _build_profile(self) -> None:
        dt = self.dt
        t_pre = self.pre_juggle_s

        if self.kind == "corridor_reversal":
            # Task 1: Consecutive multi-reversal linear shuttle along narrow +Y/-Y corridor!
            v_cmd = float(self.params["v_cmd"])
            a_cmd = float(self.params["a_cmd"])
            ang = float(self.params.get("angle_rad", 0.5 * math.pi))
            n_legs = int(self.params.get("n_legs", 2))  # 2 = forward then immediate reversal!
            t_cruise = float(self.params.get("cruise_s", 0.85))
            t_ramp = v_cmd / max(a_cmd, 0.2)

            # Build piecewise trapezoidal velocity profile with sharp reversals
            t_list, spd_list = [0.0], [0.0]
            t_cur = 0.0
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur); spd_list.append(0.0)
            self.causal_events = [t_pre]
            v_cur = 0.0
            for leg in range(n_legs):
                v_tgt = v_cmd if (leg % 2 == 0) else -v_cmd
                if leg > 0:
                    self.causal_events.append(t_cur)
                # Ramp from v_cur to v_tgt at a_cmd
                while abs(v_tgt - v_cur) > 1e-4:
                    step_v = math.copysign(min(a_cmd * dt, abs(v_tgt - v_cur)), v_tgt - v_cur)
                    v_cur += step_v
                    t_cur += dt
                    t_list.append(t_cur); spd_list.append(v_cur)
                # Cruise
                t_leg_end = t_cur + t_cruise
                while t_cur < t_leg_end:
                    t_cur += dt
                    t_list.append(t_cur); spd_list.append(v_cur)
            # Final brake to 0 (causal event)
            self.causal_events.append(t_cur)
            while abs(v_cur) > 1e-4:
                step_v = math.copysign(min(a_cmd * dt, abs(v_cur)), -v_cur)
                v_cur += step_v
                t_cur += dt
                t_list.append(t_cur); spd_list.append(v_cur)
            self.maneuver_end_s = t_cur
            self.total_duration_s = t_cur + self.settle_after_s
            while t_cur < self.total_duration_s + dt:
                t_cur += dt
                t_list.append(t_cur); spd_list.append(0.0)
            self._t = np.asarray(t_list, dtype=np.float64)
            spd = np.asarray(spd_list, dtype=np.float64)
            vx = spd * math.cos(ang)
            vy = spd * math.sin(ang)
            wz = np.zeros_like(spd)

        elif self.kind == "multi_pivot":
            # Task 2: Sharp 90/180-deg pivot or consecutive opposing yaw turns (with optional forward motion)
            w_cmd = float(self.params["w_cmd"])
            alpha_cmd = float(self.params["alpha_cmd"])
            ang_deg = float(self.params.get("angle_deg", 180.0))
            n_turns = int(self.params.get("n_turns", 1))
            v_fwd = float(self.params.get("v_fwd", 0.0))
            total_rad = math.radians(ang_deg)

            t_list, wz_list, vf_list = [0.0], [0.0], [0.0]
            t_cur = 0.0
            while t_cur < t_pre:
                t_cur += dt
                t_list.append(t_cur); wz_list.append(0.0); vf_list.append(0.0)
            self.causal_events = [t_pre]
            for ti in range(n_turns):
                sgn = 1.0 if (ti % 2 == 0) else -1.0
                if ti > 0:
                    # Brief 0.25 s pause then sharp opposing turn!
                    t_p = t_cur + 0.25
                    while t_cur < t_p:
                        t_cur += dt
                        t_list.append(t_cur); wz_list.append(0.0); vf_list.append(0.0)
                    self.causal_events.append(t_cur)
                t_ramp = min(w_cmd / max(alpha_cmd, 0.2), math.sqrt(total_rad / max(alpha_cmd, 0.2)))
                w_peak = min(w_cmd, alpha_cmd * t_ramp)
                rem = max(0.0, total_rad - alpha_cmd * t_ramp * t_ramp)
                t_cr = rem / max(w_peak, 1e-3)
                t0 = t_cur
                t1, t2, t3 = t0 + t_ramp, t0 + t_ramp + t_cr, t0 + 2.0 * t_ramp + t_cr
                while t_cur < t3:
                    t_cur += dt
                    if t_cur < t1:
                        w_val = sgn * alpha_cmd * (t_cur - t0)
                        vf = v_fwd * (t_cur - t0) / max(t_ramp, 1e-3)
                    elif t_cur < t2:
                        w_val = sgn * w_peak
                        vf = v_fwd
                    else:
                        w_val = sgn * max(0.0, w_peak - alpha_cmd * (t_cur - t2))
                        vf = v_fwd * max(0.0, (t3 - t_cur) / max(t_ramp, 1e-3))
                    t_list.append(t_cur); wz_list.append(w_val); vf_list.append(vf)
            self.maneuver_end_s = t_cur
            self.total_duration_s = t_cur + self.settle_after_s
            while t_cur < self.total_duration_s + dt:
                t_cur += dt
                t_list.append(t_cur); wz_list.append(0.0); vf_list.append(0.0)
            self._t = np.asarray(t_list, dtype=np.float64)
            wz = np.asarray(wz_list, dtype=np.float64)
            v_body_x = np.asarray(vf_list, dtype=np.float64)
            psi_tmp = np.cumsum(wz) * dt
            vx = v_body_x * np.cos(psi_tmp)
            vy = v_body_x * np.sin(psi_tmp)

        elif self.kind == "agile_slalom":
            # Task 3: High-agility narrow-corridor S-slalom / chicane (coupled translation + rapid heading/lateral shift)
            v_cmd = float(self.params["v_cmd"])
            lat_amp = float(self.params.get("lat_amp_m", 0.55))
            n_waves = float(self.params.get("n_waves", 1.5))
            yaw_amp = float(self.params.get("yaw_amp_rad", 0.85))
            dur = float(self.params.get("duration_s", 3.6))
            t_ramp = 0.35

            self.maneuver_end_s = t_pre + dur
            self.total_duration_s = self.maneuver_end_s + self.settle_after_s
            n = int(math.ceil(self.total_duration_s / dt)) + 2
            self._t = np.arange(n, dtype=np.float64) * dt
            vx = np.zeros(n, dtype=np.float64)
            vy = np.zeros(n, dtype=np.float64)
            wz = np.zeros(n, dtype=np.float64)
            omega_w = 2.0 * math.pi * n_waves / max(dur, 0.5)
            # Pre-planned corridor slalom (onset causal at t_pre, or known ahead for planned benchmark)
            known_ahead = bool(self.params.get("known_ahead", True))
            self.causal_events = [] if known_ahead else [t_pre]
            for i, t in enumerate(self._t):
                if t_pre <= t <= self.maneuver_end_s:
                    tau = t - t_pre
                    env = min(1.0, tau / t_ramp, (self.maneuver_end_s - t) / t_ramp)
                    # Smooth polytope-feasible coupled chicane
                    vx_raw = v_cmd * env
                    vy_raw = lat_amp * omega_w * math.cos(omega_w * tau) * env
                    wz_raw = yaw_amp * omega_w * math.cos(omega_w * tau) * env
                    # Ensure reference itself respects 4-wheel polytope!
                    vx_c, vy_c, wz_c = clip_to_four_wheel_polytope(vx_raw, vy_raw, wz_raw, BaseHardwareParams())
                    vx[i], vy[i], wz[i] = vx_c, vy_c, wz_c

        elif self.kind == "sudden_disturbance":
            # Task 4: Unannounced mid-cruise sharp reversal OR mid-flight lateral ball impulse inside corridor
            v_cmd = float(self.params["v_cmd"])
            a_cmd = float(self.params.get("a_cmd", 2.4))
            mode = str(self.params.get("mode", "reversal"))
            ang = float(self.params.get("angle_rad", 0.5 * math.pi))
            t_ramp = v_cmd / max(a_cmd, 0.2)
            t_trig = t_pre + t_ramp + 0.85
            if mode == "reversal":
                t_end = t_trig + 1.05 + 2.0 * t_ramp
                self.causal_events = [t_pre, t_trig, t_end - t_ramp]
            else:
                t_end = t_pre + 2.0 * t_ramp + 1.85
                dv_lat = float(self.params.get("impulse_dv_m_s", 0.55))
                self.impulse_events.append((t_trig, np.array([0.0, dv_lat, 0.0], dtype=np.float64)))
                self.causal_events = [t_pre, t_end - t_ramp]
            self.maneuver_end_s = t_end
            self.total_duration_s = t_end + self.settle_after_s
            n = int(math.ceil(self.total_duration_s / dt)) + 2
            self._t = np.arange(n, dtype=np.float64) * dt
            spd = np.zeros(n, dtype=np.float64)
            for i, t in enumerate(self._t):
                if mode == "reversal":
                    if t_pre <= t < t_pre + t_ramp:
                        spd[i] = a_cmd * (t - t_pre)
                    elif t_pre + t_ramp <= t < t_trig:
                        spd[i] = v_cmd
                    elif t_trig <= t < t_trig + 2.0 * t_ramp:
                        spd[i] = max(-v_cmd, v_cmd - a_cmd * (t - t_trig))
                    elif t_trig + 2.0 * t_ramp <= t < t_end - t_ramp:
                        spd[i] = -v_cmd
                    elif t_end - t_ramp <= t < t_end:
                        spd[i] = min(0.0, -v_cmd + a_cmd * (t - (t_end - t_ramp)))
                else:
                    if t_pre <= t < t_pre + t_ramp:
                        spd[i] = a_cmd * (t - t_pre)
                    elif t_pre + t_ramp <= t < t_end - t_ramp:
                        spd[i] = v_cmd
                    elif t_end - t_ramp <= t < t_end:
                        spd[i] = max(0.0, v_cmd - a_cmd * (t - (t_end - t_ramp)))
            vx = spd * math.cos(ang)
            vy = spd * math.sin(ang)
            wz = np.zeros(n, dtype=np.float64)
        else:
            raise ValueError(f"Unknown scenario kind: {self.kind}")

        self._vx = vx
        self._vy = vy
        self._wz = wz
        self._x = np.cumsum(vx) * dt
        self._y = np.cumsum(vy) * dt
        self._psi = np.cumsum(wz) * dt
        self._x -= self._x[0]
        self._y -= self._y[0]
        self._psi -= self._psi[0]

    def sample(self, t: float) -> BaseRefPoint:
        tc = float(np.clip(t, self._t[0], self._t[-1]))
        return BaseRefPoint(
            x=float(np.interp(tc, self._t, self._x)),
            y=float(np.interp(tc, self._t, self._y)),
            psi=float(np.interp(tc, self._t, self._psi)),
            vx_world=float(np.interp(tc, self._t, self._vx)),
            vy_world=float(np.interp(tc, self._t, self._vy)),
            wz=float(np.interp(tc, self._t, self._wz)),
        )

    def sample_causal(self, t_query: float, t_now: float) -> BaseRefPoint:
        """Strictly causal reference forecast: never peeks past unannounced future events."""
        t_horizon = None
        for te in self.causal_events:
            if te > t_now + 1e-6:
                t_horizon = te
                break
        if t_horizon is None or t_query <= t_horizon:
            return self.sample(t_query)
        r_now = self.sample(t_now)
        dt_ext = t_query - t_now
        return BaseRefPoint(
            x=r_now.x + r_now.vx_world * dt_ext,
            y=r_now.y + r_now.vy_world * dt_ext,
            psi=r_now.psi + r_now.wz * dt_ext,
            vx_world=r_now.vx_world,
            vy_world=r_now.vy_world,
            wz=r_now.wz,
        )

    def corridor_distance_xy(self, px: np.ndarray, py: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
        """Distance from (px, py) to the reference corridor centerline at corresponding timestamps."""
        rx = np.interp(np.clip(t_arr, self._t[0], self._t[-1]), self._t, self._x)
        ry = np.interp(np.clip(t_arr, self._t[0], self._t[-1]), self._t, self._y)
        return np.hypot(px - rx, py - ry)


# ---------------------------------------------------------------------------
# Ballistic, Impact & Vectorized FOPDT Rollout Primitives
# ---------------------------------------------------------------------------


def predict_ball_to_plane(
    p_obs: np.ndarray,
    v_obs: np.ndarray,
    t_obs: float,
    z_paddle_hit: float,
    ball: BallContactParams,
    racket_half_thick: float = 0.003,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """RK2 drag-corrected ballistic integration to exact ball-center contact height."""
    z_target = z_paddle_hit + ball.radius_m + racket_half_thick
    p = np.asarray(p_obs, dtype=np.float64).copy()
    v = np.asarray(v_obs, dtype=np.float64).copy()
    t = float(t_obs)
    g = ball.gravity_m_s2
    cd = ball.drag_coeff_inv_m
    dt = 0.005
    for _ in range(200):
        if p[2] <= z_target and v[2] < 0.0:
            break
        spd = float(np.linalg.norm(v))
        a1 = np.array([-cd * spd * v[0], -cd * spd * v[1], -g - cd * spd * v[2]])
        v_mid = v + 0.5 * dt * a1
        spd_m = float(np.linalg.norm(v_mid))
        a2 = np.array([-cd * spd_m * v_mid[0], -cd * spd_m * v_mid[1], -g - cd * spd_m * v_mid[2]])
        p_next = p + dt * v_mid
        v_next = v + dt * a2
        if p[2] > z_target and p_next[2] <= z_target and v_next[2] < 0.0:
            frac = (p[2] - z_target) / max(p[2] - p_next[2], 1e-9)
            return t + frac * dt, p + frac * (p_next - p), v + frac * (v_next - v)
        p, v, t = p_next, v_next, t + dt
    return t, p, v


def solve_ballistic_launch_vel(
    p_start_xy: np.ndarray,
    p_goal_xy: np.ndarray,
    flight_time_s: float,
    ball: BallContactParams,
) -> np.ndarray:
    T = max(0.35, float(flight_time_s))
    g = ball.gravity_m_s2
    cd = ball.drag_coeff_inv_m
    vz0 = 0.5 * g * T
    vz = vz0 * (1.0 + 0.165 * cd * vz0 * T)
    dxy = np.asarray(p_goal_xy, dtype=np.float64) - np.asarray(p_start_xy, dtype=np.float64)
    v_avg = math.hypot(float(np.linalg.norm(dxy)) / T, 0.55 * vz)
    drag_xy = math.exp(0.5 * cd * v_avg * T)
    return np.array([dxy[0] / T * drag_xy, dxy[1] / T * drag_xy, vz], dtype=np.float64)


def solve_inverse_impact(
    v_in_world: np.ndarray,
    v_out_des_world: np.ndarray,
    v_pad_base_world: np.ndarray,
    ball: BallContactParams,
    *,
    use_base_vel: bool = True,
) -> Tuple[np.ndarray, float, float]:
    e = ball.restitution_mean
    at = ball.tangential_transfer_alpha
    v_base = v_pad_base_world if use_base_vel else np.zeros(3, dtype=np.float64)
    dv = v_out_des_world - v_in_world
    n = dv / max(float(np.linalg.norm(dv)), 1e-9)
    v_rel_in = v_in_world - v_base
    for _ in range(2):
        vn_in = float(np.dot(v_rel_in, n))
        vt_in = v_rel_in - vn_in * n
        u = dv + at * vt_in
        n = u / max(float(np.linalg.norm(u)), 1e-9)
    vr_n_req = (float(np.dot(v_out_des_world, n)) + e * float(np.dot(v_in_world, n))) / (1.0 + e)
    vz_arm = (vr_n_req - float(np.dot(v_base, n))) / max(float(n[2]), 0.5)
    tilt_rad = math.acos(float(np.clip(n[2], -1.0, 1.0)))
    return n, float(vz_arm), tilt_rad


def ref_base_tracking_cmd(
    t: float,
    base: BaseState,
    scenario: CorridorScenario,
    cfg: MobileJugglingConfig,
    *,
    t_now: Optional[float] = None,
) -> Tuple[float, float, float]:
    t_obs = t if t_now is None else t_now
    ref_ff = scenario.sample_causal(t + 0.042, t_obs)
    ref_p = scenario.sample_causal(t, t_obs)
    ex = ref_p.x - base.x
    ey = ref_p.y - base.y
    epsi = math.atan2(math.sin(ref_p.psi - base.psi), math.cos(ref_p.psi - base.psi))
    vx_w = ref_ff.vx_world + 2.4 * ex
    vy_w = ref_ff.vy_world + 2.4 * ey
    wz = ref_ff.wz + 2.8 * epsi
    c, s = math.cos(base.psi), math.sin(base.psi)
    return clip_to_four_wheel_polytope(c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz, cfg.base)


def rollout_base_fopdt_batch(
    base0: BaseState,
    u_cmd_seq: np.ndarray,  # (N, K, 3)
    dt_step: float,
    bcfg: BaseHardwareParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_c, k_s, _ = u_cmd_seq.shape
    x = np.empty((n_c, k_s + 1), dtype=np.float64)
    y = np.empty((n_c, k_s + 1), dtype=np.float64)
    psi = np.empty((n_c, k_s + 1), dtype=np.float64)
    vx = np.empty((n_c, k_s + 1), dtype=np.float64)
    vy = np.empty((n_c, k_s + 1), dtype=np.float64)
    wz = np.empty((n_c, k_s + 1), dtype=np.float64)
    x[:, 0] = base0.x; y[:, 0] = base0.y; psi[:, 0] = base0.psi
    vx[:, 0] = base0.vx; vy[:, 0] = base0.vy; wz[:, 0] = base0.wz

    delay_steps = max(0, int(round(bcfg.delay_vx_s / dt_step)))
    sub = max(1, int(round(dt_step / 0.025)))
    dt_s = dt_step / sub
    for k in range(k_s):
        u_idx = max(0, k - delay_steps)
        ux = u_cmd_seq[:, u_idx, 0] * bcfg.gain_vx
        uy = u_cmd_seq[:, u_idx, 1] * bcfg.gain_vy
        uw = u_cmd_seq[:, u_idx, 2] * bcfg.gain_wz
        cx, cy, cp = x[:, k].copy(), y[:, k].copy(), psi[:, k].copy()
        cvx, cvy, cwz = vx[:, k].copy(), vy[:, k].copy(), wz[:, k].copy()
        for _ in range(sub):
            ax = np.clip((ux - cvx) / bcfg.tc_vx_s, -bcfg.a_brake_x_m_s2, bcfg.a_acc_x_m_s2)
            ay = np.clip((uy - cvy) / bcfg.tc_vy_s, -bcfg.a_brake_y_m_s2, bcfg.a_acc_y_m_s2)
            aw = np.clip((uw - cwz) / bcfg.tc_wz_s, -bcfg.alpha_brake_rad_s2, bcfg.alpha_acc_rad_s2)
            cvx += ax * dt_s; cvy += ay * dt_s; cwz += aw * dt_s
            c_p, s_p = np.cos(cp), np.sin(cp)
            cx += (c_p * cvx - s_p * cvy) * dt_s
            cy += (s_p * cvx + c_p * cvy) * dt_s
            cp += cwz * dt_s
        x[:, k + 1] = cx; y[:, k + 1] = cy; psi[:, k + 1] = cp
        vx[:, k + 1] = cvx; vy[:, k + 1] = cvy; wz[:, k + 1] = cwz
    return x, y, psi, vx, vy, wz


def workspace_margin_vec(p_body_xy: np.ndarray, acfg: Arm7DoFParams) -> np.ndarray:
    mx = np.minimum(p_body_xy[..., 0] - acfg.x_min_m, acfg.x_max_m - p_body_xy[..., 0])
    my = np.minimum(p_body_xy[..., 1] - acfg.y_min_m, acfg.y_max_m - p_body_xy[..., 1])
    return np.minimum(mx, my)


def _clip_polytope_vec(u: np.ndarray, bcfg: BaseHardwareParams) -> np.ndarray:
    out = u.copy()
    out[..., 0] = np.clip(out[..., 0], -bcfg.v_axis_max_m_s, bcfg.v_axis_max_m_s)
    out[..., 1] = np.clip(out[..., 1], -bcfg.v_axis_max_m_s, bcfg.v_axis_max_m_s)
    out[..., 2] = np.clip(out[..., 2], -bcfg.w_axis_max_rad_s, bcfg.w_axis_max_rad_s)
    tot = (np.abs(out[..., 0]) + np.abs(out[..., 1])) / (
        math.sqrt(2.0) * bcfg.wheel_radius_m
    ) + bcfg.yaw_wheel_gain * np.abs(out[..., 2])
    scale = np.where(tot > bcfg.wheel_omega_safe_rad_s, bcfg.wheel_omega_safe_rad_s / np.maximum(tot, 1e-9), 1.0)
    return out * scale[..., None]


def _world_to_body_vec(v_w: np.ndarray, psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([c * v_w[0] + s * v_w[1], -s * v_w[0] + c * v_w[1], v_w[2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Controllers: B1, B2, B2.5, B3, and Continuous CEM Co-Planner C (+ Ablations)
# ---------------------------------------------------------------------------


class UpperController:
    name: str = "base"

    def __init__(self) -> None:
        self.cfg: Optional[MobileJugglingConfig] = None

    def reset(self, cfg: MobileJugglingConfig, seed: int = 0) -> None:
        self.cfg = cfg

    def step(
        self,
        *,
        t: float,
        base: BaseState,
        obs_ball_p: np.ndarray,
        obs_ball_v: np.ndarray,
        obs_t: float,
        scenario: CorridorScenario,
    ) -> Tuple[Tuple[float, float, float], HitCommand, float]:
        raise NotImplementedError


class B1Decoupled(UpperController):
    name = "B1"

    def step(self, *, t, base, obs_ball_p, obs_ball_v, obs_t, scenario):
        assert self.cfg is not None
        t0 = time.perf_counter()
        acfg, ball = self.cfg.arm, self.cfg.ball
        u_base = ref_base_tracking_cmd(t, base, scenario, self.cfg, t_now=t)
        t_hit, p_hit_w, v_hit_w = predict_ball_to_plane(obs_ball_p, obs_ball_v, obs_t, acfg.nom_z_m, ball, acfg.racket_half_thickness_m)
        p_hit_b = base.world_to_body_xy(p_hit_w[:2])
        p_goal_b = np.array([acfg.nom_x_m, acfg.nom_y_m])
        p_goal_w = base.body_to_world_xy(p_goal_b)
        v_out = solve_ballistic_launch_vel(p_hit_w[:2], p_goal_w, ball.nom_flight_time_s, ball)
        n_w, vz_arm, _ = solve_inverse_impact(v_hit_w, v_out, np.zeros(3), ball, use_base_vel=False)
        cmd = HitCommand(
            p_hit_body=np.array([p_hit_b[0], p_hit_b[1], acfg.nom_z_m]),
            t_hit=t_hit,
            p_next_world_xy=p_goal_w,
            p_next_body_xy=p_goal_b,
            target_flight_time_s=ball.nom_flight_time_s,
            n_nom_world=n_w,
            n_nom_body=_world_to_body_vec(n_w, base.psi),
            vz_nom_arm=vz_arm,
        )
        return u_base, cmd, (time.perf_counter() - t0) * 1000.0


class B2BasePriorityLeadAhead(UpperController):
    """Strong causal single-step lead-ahead planner (Xu-style) with rigid reference tracking."""

    name = "B2"

    def step(self, *, t, base, obs_ball_p, obs_ball_v, obs_t, scenario):
        assert self.cfg is not None
        t0 = time.perf_counter()
        cfg, acfg, ball = self.cfg, self.cfg.arm, self.cfg.ball
        u_base = ref_base_tracking_cmd(t, base, scenario, cfg, t_now=t)
        t_hit, p_hit_w, v_hit_w = predict_ball_to_plane(obs_ball_p, obs_ball_v, obs_t, acfg.nom_z_m, ball, acfg.racket_half_thickness_m)

        dt_r, k_s = 0.07, 15
        b_sim = BaseState(base.x, base.y, base.psi, base.vx, base.vy, base.wz)
        xs, ys, psis, vxs, vys, wzs = [b_sim.x], [b_sim.y], [b_sim.psi], [b_sim.vx], [b_sim.vy], [b_sim.wz]
        u_one = np.zeros((1, 1, 3), dtype=np.float64)
        for k in range(k_s):
            u_one[0, 0] = ref_base_tracking_cmd(t + k * dt_r, b_sim, scenario, cfg, t_now=t)
            rx, ry, rpsi, rvx, rvy, rwz = rollout_base_fopdt_batch(b_sim, u_one, dt_r, cfg.base)
            b_sim = BaseState(float(rx[0, 1]), float(ry[0, 1]), float(rpsi[0, 1]), float(rvx[0, 1]), float(rvy[0, 1]), float(rwz[0, 1]))
            xs.append(b_sim.x); ys.append(b_sim.y); psis.append(b_sim.psi)
            vxs.append(b_sim.vx); vys.append(b_sim.vy); wzs.append(b_sim.wz)
        ts_g = t + np.arange(k_s + 1, dtype=np.float64) * dt_r

        def _base_at(tq: float) -> BaseState:
            tc = float(np.clip(tq, ts_g[0], ts_g[-1]))
            return BaseState(
                float(np.interp(tc, ts_g, xs)), float(np.interp(tc, ts_g, ys)), float(np.interp(tc, ts_g, psis)),
                float(np.interp(tc, ts_g, vxs)), float(np.interp(tc, ts_g, vys)), float(np.interp(tc, ts_g, wzs)),
            )

        b_hit = _base_at(t_hit)
        p_hit_b = np.clip(b_hit.world_to_body_xy(p_hit_w[:2]), [acfg.x_min_m, acfg.y_min_m], [acfg.x_max_m, acfg.y_max_m])
        v_pad_b = b_hit.paddle_world_vel_from_base(p_hit_b)
        p_ctr = np.array([0.0, 0.5 * (acfg.y_min_m + acfg.y_max_m)])
        max_t = math.radians(acfg.max_tilt_deg - 0.3)

        best_c, best_n, best_vz, best_T, best_pw, best_pb = 1e18, np.array([0.0, 0.0, 1.0]), 0.5, ball.nom_flight_time_s, p_hit_w[:2], p_ctr
        for Tc in np.linspace(0.45, 0.66, 7):
            bn = _base_at(t_hit + float(Tc))
            pw = bn.body_to_world_xy(p_ctr)
            v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, float(Tc), ball)
            n_w, vz_a, tilt = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)
            if tilt > max_t:
                frac = max_t / max(tilt, 1e-6)
                pw = p_hit_w[:2] + frac * (pw - p_hit_w[:2])
                v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, float(Tc), ball)
                n_w, vz_a, tilt = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)
            pb = bn.world_to_body_xy(pw)
            mrg = float(workspace_margin_vec(pb, acfg))
            cost = 12.0 * float(np.sum((pb - p_ctr) ** 2)) + 1.4 * (float(Tc) - ball.nom_flight_time_s) ** 2 + 2.2 * tilt * tilt + 250.0 * max(0.0, 0.025 - mrg) ** 2 + 50.0 * max(0.0, abs(vz_a) - acfg.arm_vz_max_m_s) ** 2
            if cost < best_c:
                best_c, best_n, best_vz, best_T, best_pw, best_pb = cost, n_w, vz_a, float(Tc), pw, pb

        cmd = HitCommand(
            p_hit_body=np.array([p_hit_b[0], p_hit_b[1], acfg.nom_z_m]),
            t_hit=t_hit,
            p_next_world_xy=best_pw,
            p_next_body_xy=best_pb,
            target_flight_time_s=best_T,
            n_nom_world=best_n,
            n_nom_body=_world_to_body_vec(best_n, b_hit.psi),
            vz_nom_arm=best_vz,
        )
        return u_base, cmd, (time.perf_counter() - t0) * 1000.0


class B3BallPriorityReactive(UpperController):
    """Ball-priority single-step reactive chasing (Hu / Haviland paradigm)."""

    name = "B3"

    def step(self, *, t, base, obs_ball_p, obs_ball_v, obs_t, scenario):
        assert self.cfg is not None
        t0 = time.perf_counter()
        cfg, acfg, ball = self.cfg, self.cfg.arm, self.cfg.ball
        t_hit, p_hit_w, v_hit_w = predict_ball_to_plane(obs_ball_p, obs_ball_v, obs_t, acfg.nom_z_m, ball, acfg.racket_half_thickness_m)
        p_ctr = np.array([0.0, 0.5 * (acfg.y_min_m + acfg.y_max_m)])
        c, s = math.cos(base.psi), math.sin(base.psi)
        r_nom_w = np.array([c * p_ctr[0] - s * p_ctr[1], s * p_ctr[0] + c * p_ctr[1]])
        e_ball = (p_hit_w[:2] - r_nom_w) - np.array([base.x, base.y])

        ref = scenario.sample_causal(t + 0.045, t)
        e_ref = np.array([ref.x - base.x, ref.y - base.y])
        e_psi = math.atan2(math.sin(ref.psi - base.psi), math.cos(ref.psi - base.psi))
        rw = max(0.06, 0.30 * math.exp(-float(np.linalg.norm(e_ball)) / 0.07))
        vx_w = 3.2 * e_ball[0] + rw * (ref.vx_world + 1.1 * e_ref[0])
        vy_w = 3.2 * e_ball[1] + rw * (ref.vy_world + 1.1 * e_ref[1])
        wz = rw * (ref.wz + 1.4 * e_psi)
        u_base = clip_to_four_wheel_polytope(c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz, cfg.base)

        p_hit_b = np.clip(base.world_to_body_xy(p_hit_w[:2]), [acfg.x_min_m, acfg.y_min_m], [acfg.x_max_m, acfg.y_max_m])
        v_pad_b = base.paddle_world_vel_from_base(p_hit_b)
        ref_n = scenario.sample_causal(t_hit + ball.nom_flight_time_s, t)
        cn, sn = math.cos(ref_n.psi), math.sin(ref_n.psi)
        p_ref_arm = np.array([ref_n.x + cn * p_ctr[0] - sn * p_ctr[1], ref_n.y + sn * p_ctr[0] + cn * p_ctr[1]])
        dg = p_ref_arm - p_hit_w[:2]
        dn = float(np.linalg.norm(dg))
        pw = p_hit_w[:2] + dg * min(1.0, 0.065 / max(dn, 1e-9))
        v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, ball.nom_flight_time_s, ball)
        n_w, vz_a, _ = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)
        cmd = HitCommand(
            p_hit_body=np.array([p_hit_b[0], p_hit_b[1], acfg.nom_z_m]),
            t_hit=t_hit,
            p_next_world_xy=pw,
            p_next_body_xy=p_ctr,
            target_flight_time_s=ball.nom_flight_time_s,
            n_nom_world=n_w,
            n_nom_body=_world_to_body_vec(n_w, base.psi),
            vz_nom_arm=vz_a,
        )
        return u_base, cmd, (time.perf_counter() - t0) * 1000.0


class B3CorridorProjectedReactive(UpperController):
    """Corridor-aware reactive baseline: full reference feedforward + ball centering projected onto the corridor.

    Combines B2's FOPDT base rollout, full yaw tracking, and flight-time search with B3's reactive
    ball-chasing, projected onto the explicit corridor disk `||p_b - p_ref|| <= w_corr - delta`.
    """

    name = "B3-Corr"

    def step(self, *, t, base, obs_ball_p, obs_ball_v, obs_t, scenario):
        assert self.cfg is not None
        t0 = time.perf_counter()
        cfg, acfg, ball = self.cfg, self.cfg.arm, self.cfg.ball
        t_hit, p_hit_w, v_hit_w = predict_ball_to_plane(
            obs_ball_p, obs_ball_v, obs_t, acfg.nom_z_m, ball, acfg.racket_half_thickness_m
        )
        p_ctr = np.array([0.0, 0.5 * (acfg.y_min_m + acfg.y_max_m)])
        c, s = math.cos(base.psi), math.sin(base.psi)
        r_nom_w = np.array([c * p_ctr[0] - s * p_ctr[1], s * p_ctr[0] + c * p_ctr[1]])
        e_ball = (p_hit_w[:2] - r_nom_w) - np.array([base.x, base.y])

        # Full causal reference tracking + reactive ball-centering in world XY
        ref = scenario.sample_causal(t + 0.045, t)
        e_ref = np.array([ref.x - base.x, ref.y - base.y])
        e_psi = math.atan2(math.sin(ref.psi - base.psi), math.cos(ref.psi - base.psi))
        vx_w = ref.vx_world + 1.8 * e_ref[0] + 2.4 * e_ball[0]
        vy_w = ref.vy_world + 1.8 * e_ref[1] + 2.4 * e_ball[1]
        wz = ref.wz + 2.4 * e_psi

        # Explicit lookahead corridor projection onto disk ||p_b(t+h) - p_ref(t+h)|| <= w_corr - 0.045 m
        h_look = 0.16
        ref_l = scenario.sample_causal(t + h_look, t)
        px_l = base.x + vx_w * h_look
        py_l = base.y + vy_w * h_look
        dx_l = px_l - ref_l.x
        dy_l = py_l - ref_l.y
        d_l = math.hypot(dx_l, dy_l)
        r_safe = max(0.05, scenario.corridor_half_width_m - 0.045)
        if d_l > r_safe:
            scale = r_safe / d_l
            px_proj = ref_l.x + dx_l * scale
            py_proj = ref_l.y + dy_l * scale
            vx_w = (px_proj - base.x) / h_look
            vy_w = (py_proj - base.y) / h_look

        u_base = clip_to_four_wheel_polytope(
            c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz, cfg.base
        )

        # FOPDT base rollout to Hit k and Hit k+1 with flight-time search (matching B2's fidelity)
        ttg = max(0.0, t_hit - t)
        u_arr = np.array([[[u_base[0], u_base[1], u_base[2]]]], dtype=np.float64)
        if ttg > 0.01:
            rx, ry, rpsi, rvx, rvy, rwz = rollout_base_fopdt_batch(base, u_arr, ttg, cfg.base)
            b_hit = BaseState(
                float(rx[0, 1]), float(ry[0, 1]), float(rpsi[0, 1]),
                float(rvx[0, 1]), float(rvy[0, 1]), float(rwz[0, 1]),
            )
        else:
            b_hit = base
        p_hit_b = np.clip(
            b_hit.world_to_body_xy(p_hit_w[:2]), [acfg.x_min_m, acfg.y_min_m], [acfg.x_max_m, acfg.y_max_m]
        )
        v_pad_b = b_hit.paddle_world_vel_from_base(p_hit_b)

        best_T = ball.nom_flight_time_s
        best_cost = 1e18
        best_res = None
        for T in (0.46, 0.49, 0.52, 0.56, 0.60):
            # Predict base at t_hit + T under causal reference tracking (clamped to corridor)
            ref_n = scenario.sample_causal(t_hit + T, t)
            bn = BaseState(ref_n.x, ref_n.y, ref_n.psi, 0.0, 0.0, ref_n.wz)
            pw = bn.body_to_world_xy(p_ctr)
            v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, T, ball)
            n_w, vz_a, tilt = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)
            cost = tilt + 0.15 * abs(T - ball.nom_flight_time_s)
            if cost < best_cost:
                best_cost = cost
                best_T = T
                best_res = (pw, p_ctr.copy(), n_w, vz_a, tilt)
        assert best_res is not None
        pw, pb, n_w, vz_a, tilt = best_res
        max_t = math.radians(acfg.max_tilt_deg - 0.3)
        if tilt > max_t:
            frac = max_t / max(tilt, 1e-6)
            pw = p_hit_w[:2] + frac * (pw - p_hit_w[:2])
            v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, best_T, ball)
            n_w, vz_a, _ = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)

        cmd = HitCommand(
            p_hit_body=np.array([p_hit_b[0], p_hit_b[1], acfg.nom_z_m]),
            t_hit=t_hit,
            p_next_world_xy=pw,
            p_next_body_xy=pb,
            target_flight_time_s=best_T,
            n_nom_world=n_w,
            n_nom_body=_world_to_body_vec(n_w, b_hit.psi),
            vz_nom_arm=vz_a,
        )
        return u_base, cmd, (time.perf_counter() - t0) * 1000.0


class B25WeightedBlend(UpperController):
    """Tuned heuristic weighted blend of B2 (reference tracking + lead-ahead) and B3 (ball centering).

    Directly tests whether continuous two-step co-planning (C) outperforms naive weighted blending!
    """

    name = "B2.5"

    def step(self, *, t, base, obs_ball_p, obs_ball_v, obs_t, scenario):
        assert self.cfg is not None
        t0 = time.perf_counter()
        cfg, acfg, ball = self.cfg, self.cfg.arm, self.cfg.ball
        t_hit, p_hit_w, v_hit_w = predict_ball_to_plane(obs_ball_p, obs_ball_v, obs_t, acfg.nom_z_m, ball, acfg.racket_half_thickness_m)
        p_ctr = np.array([0.0, 0.5 * (acfg.y_min_m + acfg.y_max_m)])
        p_hit_b_cur = base.world_to_body_xy(p_hit_w[:2])
        mrg_cur = float(workspace_margin_vec(p_hit_b_cur, acfg))

        # Smooth reactive blend weight alpha in [0.15, 0.85] based on current workspace margin
        alpha_ball = float(np.clip((0.065 - mrg_cur) / 0.065, 0.15, 0.85))
        u_ref = np.array(ref_base_tracking_cmd(t, base, scenario, cfg, t_now=t))
        c, s = math.cos(base.psi), math.sin(base.psi)
        r_nom_w = np.array([c * p_ctr[0] - s * p_ctr[1], s * p_ctr[0] + c * p_ctr[1]])
        e_ball = (p_hit_w[:2] - r_nom_w) - np.array([base.x, base.y])
        u_ball = np.array(clip_to_four_wheel_polytope(2.8 * (c * e_ball[0] + s * e_ball[1]), 2.8 * (-s * e_ball[0] + c * e_ball[1]), 0.0, cfg.base))
        u_mix = (1.0 - alpha_ball) * u_ref + alpha_ball * u_ball
        u_base = clip_to_four_wheel_polytope(float(u_mix[0]), float(u_mix[1]), float(u_mix[2]), cfg.base)

        # Single-step lead-ahead under blended base velocity (no 2-step feasibility or capture set!)
        ttg = max(0.0, t_hit - t)
        psi_h = base.psi + u_base[2] * ttg
        ch, sh = math.cos(psi_h), math.sin(psi_h)
        bx_h = base.x + (math.cos(base.psi + 0.5 * u_base[2] * ttg) * u_base[0] - math.sin(base.psi + 0.5 * u_base[2] * ttg) * u_base[1]) * ttg
        by_h = base.y + (math.sin(base.psi + 0.5 * u_base[2] * ttg) * u_base[0] + math.cos(base.psi + 0.5 * u_base[2] * ttg) * u_base[1]) * ttg
        b_hit = BaseState(bx_h, by_h, psi_h, u_base[0], u_base[1], u_base[2])
        p_hit_b = np.clip(b_hit.world_to_body_xy(p_hit_w[:2]), [acfg.x_min_m, acfg.y_min_m], [acfg.x_max_m, acfg.y_max_m])
        v_pad_b = b_hit.paddle_world_vel_from_base(p_hit_b)

        T = ball.nom_flight_time_s
        psi_n = psi_h + u_base[2] * T
        bx_n = bx_h + (math.cos(psi_h + 0.5 * u_base[2] * T) * u_base[0] - math.sin(psi_h + 0.5 * u_base[2] * T) * u_base[1]) * T
        by_n = by_h + (math.sin(psi_h + 0.5 * u_base[2] * T) * u_base[0] + math.cos(psi_h + 0.5 * u_base[2] * T) * u_base[1]) * T
        bn = BaseState(bx_n, by_n, psi_n, u_base[0], u_base[1], u_base[2])
        pw = bn.body_to_world_xy(p_ctr)
        v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, T, ball)
        n_w, vz_a, tilt = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)
        max_t = math.radians(acfg.max_tilt_deg - 0.3)
        if tilt > max_t:
            frac = max_t / max(tilt, 1e-6)
            pw = p_hit_w[:2] + frac * (pw - p_hit_w[:2])
            v_out = solve_ballistic_launch_vel(p_hit_w[:2], pw, T, ball)
            n_w, vz_a, _ = solve_inverse_impact(v_hit_w, v_out, v_pad_b, ball, use_base_vel=True)
        cmd = HitCommand(
            p_hit_body=np.array([p_hit_b[0], p_hit_b[1], acfg.nom_z_m]),
            t_hit=t_hit,
            p_next_world_xy=pw,
            p_next_body_xy=bn.world_to_body_xy(pw),
            target_flight_time_s=T,
            n_nom_world=n_w,
            n_nom_body=_world_to_body_vec(n_w, b_hit.psi),
            vz_nom_arm=vz_a,
        )
        return u_base, cmd, (time.perf_counter() - t0) * 1000.0


class ContinuousTwoStepCoPlanner(UpperController):
    """Continuous Two-Step Coupled Base-Impact Co-Planner via 3-Iteration Vectorized CEM-MPC.

    Continuous 9-D decision vector z:
      z[0]: s_v1 in [0.0, 1.15]    Stage-1 linear velocity scaling
      z[1]: s_w1 in [0.0, 1.15]    Stage-1 yaw rate scaling
      z[2]: k_cat in [0.0, 2.6]    Hit-k world-frame ball-capture assist gain
      z[3]: nud_y in [-0.22, 0.22] Stage-1 body-frame lateral Y clearance velocity offset [m/s]
      z[4]: s_v2 in [0.65, 1.25]   Stage-2 post-yield linear catch-up scaling
      z[5]: s_w2 in [0.65, 1.25]   Stage-2 post-yield yaw catch-up scaling
      z[6]: T_1  in [0.44, 0.66]   Adaptive Hit-k -> Hit-(k+1) flight duration [s]
      z[7]: lx   in [-0.115, 0.115] Hit-(k+1) body-frame X pre-positioning [m]
      z[8]: ly   in [-0.565, -0.385] Hit-(k+1) body-frame Y pre-positioning [m]
    """

    _Z_LO = np.array([0.00, 0.00, 0.00, -0.22, 0.65, 0.65, 0.42, -0.115, -0.565], dtype=np.float64)
    _Z_HI = np.array([1.15, 1.15, 2.60, +0.22, 1.25, 1.25, 0.68, +0.115, -0.385], dtype=np.float64)
    _Z_NOM = np.array([1.00, 1.00, 0.00, 0.00, 1.05, 1.05, 0.52, 0.000, -0.475], dtype=np.float64)
    _Z_STD0 = np.array([0.42, 0.42, 0.90, 0.10, 0.16, 0.16, 0.065, 0.065, 0.055], dtype=np.float64)

    def __init__(
        self,
        *,
        name: str = "C",
        use_base_vel: bool = True,
        use_robust_set: bool = True,
        use_two_step: bool = True,
        use_adaptive_T: bool = True,
        n_samples: int = 160,
        n_elites: int = 18,
        n_iters: int = 3,
    ) -> None:
        super().__init__()
        self.name = name
        self.use_base_vel = bool(use_base_vel)
        self.use_robust_set = bool(use_robust_set)
        self.use_two_step = bool(use_two_step)
        self.use_adaptive_T = bool(use_adaptive_T)
        self.n_samples = int(n_samples)
        self.n_elites = int(n_elites)
        self.n_iters = int(n_iters)
        self._z_prev = self._Z_NOM.copy()
        self._rng = np.random.default_rng(0)

    def reset(self, cfg: MobileJugglingConfig, seed: int = 0) -> None:
        super().reset(cfg, seed)
        self._z_prev = self._Z_NOM.copy()
        self._z_prev[6] = cfg.ball.nom_flight_time_s
        self._rng = np.random.default_rng(10007 + int(seed))

    def step(self, *, t, base, obs_ball_p, obs_ball_v, obs_t, scenario):
        assert self.cfg is not None
        t0 = time.perf_counter()
        cfg, acfg, bcfg, ball = self.cfg, self.cfg.arm, self.cfg.base, self.cfg.ball

        t_hit, p_hit_w, v_hit_w = predict_ball_to_plane(
            obs_ball_p, obs_ball_v, obs_t, acfg.nom_z_m, ball, acfg.racket_half_thickness_m
        )
        ttg = max(0.0, t_hit - t)
        p_ctr = np.array([0.0, 0.5 * (acfg.y_min_m + acfg.y_max_m)], dtype=np.float64)

        dt_r = 0.085
        k_s = 16  # 1.36 s two-hit horizon
        t_grid = t + np.arange(k_s + 1, dtype=np.float64) * dt_r
        ref_x = np.empty(k_s + 1, dtype=np.float64)
        ref_y = np.empty(k_s + 1, dtype=np.float64)
        ref_psi = np.empty(k_s + 1, dtype=np.float64)
        ref_vxw = np.empty(k_s, dtype=np.float64)
        ref_vyw = np.empty(k_s, dtype=np.float64)
        ref_wz = np.empty(k_s, dtype=np.float64)
        for k in range(k_s + 1):
            rf = scenario.sample_causal(float(t_grid[k]), t)
            ref_x[k], ref_y[k], ref_psi[k] = rf.x, rf.y, rf.psi
            if k < k_s:
                rfp = scenario.sample_causal(float(t_grid[k]) + 0.042, t)
                ref_vxw[k], ref_vyw[k], ref_wz[k] = rfp.vx_world, rfp.vy_world, rfp.wz

        c0, s0 = math.cos(base.psi), math.sin(base.psi)
        r_ws_w = np.array([c0 * p_ctr[0] - s0 * p_ctr[1], s0 * p_ctr[0] + c0 * p_ctr[1]])
        e_ball_w = (p_hit_w[:2] - r_ws_w) - np.array([base.x, base.y])
        ex0 = ref_x[0] - base.x
        ey0 = ref_y[0] - base.y
        epsi0 = math.atan2(math.sin(ref_psi[0] - base.psi), math.cos(ref_psi[0] - base.psi))

        t_rel = np.arange(k_s, dtype=np.float64) * dt_r
        w_cut = max(0.24, ttg + 0.30)
        blend1 = np.clip(1.0 - np.maximum(0.0, t_rel - w_cut) / 0.25, 0.0, 1.0)[None, :]  # (1, K)
        blend_hit0 = np.clip(1.0 - np.maximum(0.0, t_rel - max(0.08, ttg)) / 0.12, 0.0, 1.0)[None, :]
        decay = np.exp(-1.9 * t_rel)[None, :]
        corridor_w = scenario.corridor_half_width_m

        e = ball.restitution_mean
        at = ball.tangential_transfer_alpha
        g = ball.gravity_m_s2
        cd = ball.drag_coeff_inv_m
        max_tilt = math.radians(acfg.max_tilt_deg - 0.5)
        T2_nom = ball.nom_flight_time_s
        vz_out2 = 0.5 * g * T2_nom * (1.0 + 0.165 * cd * 0.5 * g * T2_nom * T2_nom)

        def _eval_batch(Z: np.ndarray):
            """Vectorized evaluation of N continuous 9-D candidates Z: (N, 9)."""
            n_c = Z.shape[0]
            sv1 = Z[:, 0:1]; sw1 = Z[:, 1:2]; kcat = Z[:, 2:3]; nudy = Z[:, 3:4]
            sv2 = Z[:, 4:5]; sw2 = Z[:, 5:6]
            T1 = Z[:, 6] if self.use_adaptive_T else np.full(n_c, ball.nom_flight_time_s, dtype=np.float64)
            lx = Z[:, 7]; ly = Z[:, 8]

            # Two-stage continuous base twist sequence (N, K, 3)
            lin_s = blend1 * sv1 + (1.0 - blend1) * sv2
            yaw_s = blend1 * sw1 + (1.0 - blend1) * sw2
            vx_w = lin_s * ref_vxw[None, :] + (2.4 * decay) * ex0 * lin_s + blend_hit0 * kcat * e_ball_w[0]
            vy_w = lin_s * ref_vyw[None, :] + (2.4 * decay) * ey0 * lin_s + blend_hit0 * kcat * e_ball_w[1]
            wz_c = yaw_s * ref_wz[None, :] + (2.8 * decay) * epsi0 * yaw_s

            psi_est = base.psi + (ref_psi[:-1][None, :] - ref_psi[0]) * yaw_s
            cp, sp = np.cos(psi_est), np.sin(psi_est)
            vx_b = cp * vx_w + sp * vy_w
            vy_b = -sp * vx_w + cp * vy_w + blend1 * nudy
            u_seq = _clip_polytope_vec(np.stack([vx_b, vy_b, wz_c], axis=-1), bcfg)

            bx, by, bpsi, bvx, bvy, bwz = rollout_base_fopdt_batch(base, u_seq, dt_r, bcfg)
            peak_alin = np.max(np.hypot(np.diff(bvx[:, :9], axis=1), np.diff(bvy[:, :9], axis=1)) / dt_r, axis=1)
            peak_aang = np.max(np.abs(np.diff(bwz[:, :9], axis=1)) / dt_r, axis=1)

            # Locomotion tracking & explicit spatial corridor clearance barrier!
            err_x = bx - ref_x[None, :]
            err_y = by - ref_y[None, :]
            dist_corr = np.hypot(err_x, err_y)
            err_psi = np.arctan2(np.sin(bpsi - ref_psi[None, :]), np.cos(bpsi - ref_psi[None, :]))
            corr_viol = np.maximum(0.0, dist_corr - (corridor_w - 0.048))
            corr_pen = 1150.0 * np.max(corr_viol * corr_viol, axis=1) + 180.0 * np.mean(corr_viol * corr_viol, axis=1)

            loco_cost = (
                12.5 * np.mean(err_x * err_x + err_y * err_y, axis=1)
                + 4.0 * np.mean(err_psi * err_psi, axis=1)
                + corr_pen
                + 0.20 * ((Z[:, 0] - self._z_prev[0]) ** 2 + (Z[:, 1] - self._z_prev[1]) ** 2)
            )

            # Vectorized interpolation at Hit k, Hit k+1 (per-candidate T1!), and Hit k+2
            idx_row = np.arange(n_c)

            def _interp_scalar(tq: float):
                fq = float(np.clip((tq - t) / dt_r, 0.0, k_s - 1e-6))
                j0 = int(fq); a1 = fq - j0; a0 = 1.0 - a1
                return (
                    a0 * bx[:, j0] + a1 * bx[:, j0 + 1],
                    a0 * by[:, j0] + a1 * by[:, j0 + 1],
                    a0 * bpsi[:, j0] + a1 * bpsi[:, j0 + 1],
                    a0 * bvx[:, j0] + a1 * bvx[:, j0 + 1],
                    a0 * bvy[:, j0] + a1 * bvy[:, j0 + 1],
                    a0 * bwz[:, j0] + a1 * bwz[:, j0 + 1],
                )

            def _interp_vec(tq_vec: np.ndarray):
                fq = np.clip((tq_vec - t) / dt_r, 0.0, k_s - 1e-6)
                j0 = fq.astype(np.int32); a1 = fq - j0; a0 = 1.0 - a1
                return (
                    a0 * bx[idx_row, j0] + a1 * bx[idx_row, j0 + 1],
                    a0 * by[idx_row, j0] + a1 * by[idx_row, j0 + 1],
                    a0 * bpsi[idx_row, j0] + a1 * bpsi[idx_row, j0 + 1],
                    a0 * bvx[idx_row, j0] + a1 * bvx[idx_row, j0 + 1],
                    a0 * bvy[idx_row, j0] + a1 * bvy[idx_row, j0 + 1],
                    a0 * bwz[idx_row, j0] + a1 * bwz[idx_row, j0 + 1],
                )

            bh_x, bh_y, bh_psi, bh_vx, bh_vy, bh_wz = _interp_scalar(t_hit)
            ch, sh = np.cos(bh_psi), np.sin(bh_psi)
            dxh = p_hit_w[0] - bh_x; dyh = p_hit_w[1] - bh_y
            ph_b = np.column_stack([ch * dxh + sh * dyh, -sh * dxh + ch * dyh])
            hit0_mrg = workspace_margin_vec(ph_b, acfg)
            ph_b_clip = np.column_stack([np.clip(ph_b[:, 0], acfg.x_min_m, acfg.x_max_m), np.clip(ph_b[:, 1], acfg.y_min_m, acfg.y_max_m)])

            if self.use_base_vel:
                vpb_bx = bh_vx - bh_wz * ph_b_clip[:, 1]
                vpb_by = bh_vy + bh_wz * ph_b_clip[:, 0]
                vpb_wx = ch * vpb_bx - sh * vpb_by
                vpb_wy = sh * vpb_bx + ch * vpb_by
            else:
                vpb_wx = np.zeros(n_c, dtype=np.float64)
                vpb_wy = np.zeros(n_c, dtype=np.float64)

            b1x, b1y, b1psi, b1vx, b1vy, b1wz = _interp_vec(t_hit + T1)
            b2x, b2y, b2psi, _, _, _ = _interp_vec(t_hit + T1 + T2_nom)
            c1, s1 = np.cos(b1psi), np.sin(b1psi)
            c2, s2 = np.cos(b2psi), np.sin(b2psi)

            p1_wx = b1x + c1 * lx - s1 * ly
            p1_wy = b1y + s1 * lx + c1 * ly
            p2_gx = b2x + c2 * p_ctr[0] - s2 * p_ctr[1]
            p2_gy = b2y + s2 * p_ctr[0] + c2 * p_ctr[1]

            vz0_1 = 0.5 * g * T1
            vz_out1 = vz0_1 * (1.0 + 0.165 * cd * vz0_1 * T1)
            dx1 = p1_wx - p_hit_w[0]; dy1 = p1_wy - p_hit_w[1]
            v_avg1 = np.hypot(np.hypot(dx1, dy1) / T1, 0.55 * vz_out1)
            drag_xy1 = np.exp(0.5 * cd * v_avg1 * T1)
            vx_out1 = (dx1 / T1) * drag_xy1; vy_out1 = (dy1 / T1) * drag_xy1

            dvx1 = vx_out1 - v_hit_w[0]; dvy1 = vy_out1 - v_hit_w[1]; dvz1 = vz_out1 - v_hit_w[2]
            dvn_mag = np.sqrt(dvx1 * dvx1 + dvy1 * dvy1 + dvz1 * dvz1)
            nx = dvx1 / np.maximum(dvn_mag, 1e-9); ny = dvy1 / np.maximum(dvn_mag, 1e-9); nz = dvz1 / np.maximum(dvn_mag, 1e-9)

            vrx_in = v_hit_w[0] - vpb_wx; vry_in = v_hit_w[1] - vpb_wy; vrz_in = v_hit_w[2]
            for _ in range(2):
                vn_in = vrx_in * nx + vry_in * ny + vrz_in * nz
                ux = dvx1 + at * (vrx_in - vn_in * nx)
                uy = dvy1 + at * (vry_in - vn_in * ny)
                uz = dvz1 + at * (vrz_in - vn_in * nz)
                un = np.sqrt(ux * ux + uy * uy + uz * uz)
                nx = ux / np.maximum(un, 1e-9); ny = uy / np.maximum(un, 1e-9); nz = uz / np.maximum(un, 1e-9)

            tilt1 = np.arccos(np.clip(nz, -1.0, 1.0))
            vout_dot_n = vx_out1 * nx + vy_out1 * ny + vz_out1 * nz
            vin_dot_n = v_hit_w[0] * nx + v_hit_w[1] * ny + v_hit_w[2] * nz
            vr_n_req = (vout_dot_n + e * vin_dot_n) / (1.0 + e)
            vz_arm1 = (vr_n_req - (vpb_wx * nx + vpb_wy * ny)) / np.maximum(nz, 0.5)

            # Calibrated Capture Set U_{k+1} radius (zeroed in C-nom!)
            if self.use_robust_set:
                tilt_bnd_deg = 0.30 + 0.35 * np.minimum(peak_alin, 3.0) + 0.22 * np.minimum(peak_aang, 6.0) + 1.65 * cfg.dist.low_level_tilt_err_std_deg
                r_tilt = dvn_mag * np.deg2rad(tilt_bnd_deg) * T1
                dT = 2.0 * (1.65 * ball.restitution_std * (abs(float(v_hit_w[2])) + 0.505)) / g
                v1_bx = b1vx - b1wz * ly; v1_by = b1vy + b1wz * lx
                r_time = np.hypot(vx_out1 - (c1 * v1_bx - s1 * v1_by), vy_out1 - (s1 * v1_bx + c1 * v1_by)) * dT
                r_u1 = np.hypot(r_tilt, r_time) + 0.032 * T1 + 2.0 * cfg.dist.low_level_pos_err_std_m
            else:
                r_u1 = np.zeros(n_c, dtype=np.float64)

            m1_nom = workspace_margin_vec(np.column_stack([lx, ly]), acfg)
            m1_rob = m1_nom - r_u1

            # Two-Step Recursive Feasibility from worst-case boundary of U_{k+1} (disabled in C-1step!)
            if self.use_two_step:
                dx2 = p2_gx - p1_wx; dy2 = p2_gy - p1_wy
                vz_in2 = -vz_out1 * 0.94
                drag_f = np.exp(-cd * 2.0 * T1)
                dv_xy2 = np.hypot((dx2 / T2_nom) * 1.08 - vx_out1 * drag_f, (dy2 / T2_nom) * 1.08 - vy_out1 * drag_f) + r_u1 / T2_nom
                tilt2_wc = np.arctan2(dv_xy2, np.maximum(vz_out2 - vz_in2, 1.0))
                rec2_pen = 360.0 * np.maximum(0.0, tilt2_wc - max_tilt) ** 2 + 2.2 * (tilt2_wc ** 2)
            else:
                rec2_pen = np.zeros(n_c, dtype=np.float64)

            safe_buf = 0.015 if self.use_robust_set else 0.002
            hit0_pen = 680.0 * np.maximum(0.0, safe_buf - hit0_mrg) ** 2
            tilt1_pen = 380.0 * np.maximum(0.0, tilt1 - max_tilt) ** 2
            vz1_pen = 85.0 * np.maximum(0.0, np.abs(vz_arm1) - acfg.arm_vz_max_m_s) ** 2
            rob1_pen = 680.0 * np.maximum(0.0, safe_buf - m1_rob) ** 2
            margin_cost = 20.0 * np.maximum(0.0, 0.085 - m1_rob) ** 2 if self.use_robust_set else 0.0

            score = (
                loco_cost
                + 2.5 * (tilt1 ** 2)
                + rec2_pen
                + 0.65 * (T1 - ball.nom_flight_time_s) ** 2
                + 0.25 * (T1 - self._z_prev[6]) ** 2
                + margin_cost
                + 0.65 * ((lx - p_ctr[0]) ** 2 + (ly - p_ctr[1]) ** 2)
                + hit0_pen + tilt1_pen + vz1_pen + rob1_pen
            )
            return score, u_seq[:, 0, :], nx, ny, nz, vz_arm1, ph_b_clip, bh_psi, p1_wx, p1_wy, lx, ly, T1

        # 3-Iteration Continuous Cross-Entropy Method (warm-started + multi-basin anchors)
        mu = 0.70 * self._z_prev + 0.30 * self._Z_NOM
        std = self._Z_STD0.copy()
        if not self.use_adaptive_T:
            mu[6] = ball.nom_flight_time_s; std[6] = 0.0

        # Anchor seeds in iteration 0 ensure zero basin-trapping on abrupt causal events (short/nom/long T1)
        anchors = np.array([
            self._z_prev,
            self._Z_NOM,
            [1.00, 1.00, 0.00, 0.00, 1.05, 1.05, 0.44, 0.00, -0.475],
            [0.65, 0.65, 0.80, 0.00, 1.15, 1.15, 0.62, 0.00, -0.475],
            [0.35, 0.35, 1.50, 0.00, 1.15, 1.15, 0.64, 0.00, -0.475],
            [0.10, 0.10, 2.20, -0.10, 1.15, 1.15, 0.65, 0.00, -0.475],
        ], dtype=np.float64)
        if not self.use_adaptive_T:
            anchors[:, 6] = ball.nom_flight_time_s

        best_z = self._z_prev.copy()
        best_score = 1e18
        best_pack = None

        for it in range(self.n_iters):
            n_rand = self.n_samples - (len(anchors) if it == 0 else 1)
            Z_rand = mu[None, :] + self._rng.standard_normal((n_rand, 9)) * std[None, :]
            Z = np.vstack([anchors, Z_rand]) if it == 0 else np.vstack([best_z[None, :], Z_rand])
            Z = np.clip(Z, self._Z_LO[None, :], self._Z_HI[None, :])
            if not self.use_adaptive_T:
                Z[:, 6] = ball.nom_flight_time_s

            res = _eval_batch(Z)
            scores = res[0]
            elite_idx = np.argpartition(scores, self.n_elites)[: self.n_elites]
            i_min = int(elite_idx[int(np.argmin(scores[elite_idx]))])
            if float(scores[i_min]) < best_score:
                best_score = float(scores[i_min])
                best_z = Z[i_min].copy()
                best_pack = tuple(arr[i_min] for arr in res[1:])

            elites = Z[elite_idx]
            mu = 0.75 * np.mean(elites, axis=0) + 0.25 * mu
            std = np.maximum(0.75 * np.std(elites, axis=0) + 0.25 * std, 0.08 * self._Z_STD0)

        self._z_prev = best_z
        assert best_pack is not None
        u0, nx, ny, nz, vz_a, ph_b, bh_psi, p1_wx, p1_wy, lx, ly, T1 = best_pack
        n_w = np.array([float(nx), float(ny), float(nz)], dtype=np.float64)
        cmd = HitCommand(
            p_hit_body=np.array([float(ph_b[0]), float(ph_b[1]), acfg.nom_z_m], dtype=np.float64),
            t_hit=t_hit,
            p_next_world_xy=np.array([float(p1_wx), float(p1_wy)], dtype=np.float64),
            p_next_body_xy=np.array([float(lx), float(ly)], dtype=np.float64),
            target_flight_time_s=float(T1),
            n_nom_world=n_w,
            n_nom_body=_world_to_body_vec(n_w, float(bh_psi)),
            vz_nom_arm=float(vz_a),
        )
        return (float(u0[0]), float(u0[1]), float(u0[2])), cmd, (time.perf_counter() - t0) * 1000.0


def make_upper_controller(name: str) -> UpperController:
    if name == "B1":
        return B1Decoupled()
    if name == "B2":
        return B2BasePriorityLeadAhead()
    if name == "B2.5":
        return B25WeightedBlend()
    if name == "B3":
        return B3BallPriorityReactive()
    if name == "B3-Corr":
        return B3CorridorProjectedReactive()
    if name == "C":
        return ContinuousTwoStepCoPlanner(name="C")
    if name == "C-noVel":
        return ContinuousTwoStepCoPlanner(name="C-noVel", use_base_vel=False)
    if name == "C-nom":
        return ContinuousTwoStepCoPlanner(name="C-nom", use_robust_set=False)
    if name == "C-1step":
        return ContinuousTwoStepCoPlanner(name="C-1step", use_two_step=False)
    if name == "C-fixT":
        return ContinuousTwoStepCoPlanner(name="C-fixT", use_adaptive_T=False)
    raise ValueError(f"Unknown upper controller: {name}")
