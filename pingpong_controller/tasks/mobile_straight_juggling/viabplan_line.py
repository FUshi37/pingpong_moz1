"""50 Hz Impact-Synchronized ViabPlan-Line planner for bounded (+/-X, +/-Y, <= 2.0 m) straight juggling.

Specializes our Disturbance-Aware Stochastic Viability Planning (ViabPlan) to
hardware-verified straight-line X/Y demos on MOZ1:
  - Hard hardware speed envelope: v_max <= 0.35 m/s, a_max <= 1.2 m/s^2, wz = 0
  - Hard spatial travel bound: ||p_base(t) - p_origin|| <= max_travel_m (2.0 m)
  - Calibrated FOPDT base model with true 42.6 ms pure delay and dead-time-aligned
    knot switch at tau = max(0, t_hit - tau_d)
  - Motion-aware 3D stochastic landing covariance & W2 chance-constrained capture set
  - Upward closed-loop physical adaptation from HistRL-S2R 5-D decoded physics
    (mount_roll, mount_pitch, aero_acc_xy, e_eff).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class StraightMission:
    """Bounded straight-line demo reference trajectory along +/-X, +/-Y, L-path, or diagonal."""

    kind: str = "x_out_and_back"  # x_out_and_back | y_out_and_back | xy_l_corridor | diag_out_and_back
    v_cruise_m_s: float = 0.25
    a_ramp_m_s2: float = 0.80
    leg_dist_m: float = 1.80
    pause_s: float = 0.80
    max_travel_m: float = 2.00
    tube_half_width_m: float = 0.15
    ceiling_z_m: float = 2.20
    direction_sign: float = 1.0

    def reference_at(self, t_mob_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pos_ref_xy [2], vel_ref_xy [2])`` strictly inside ``max_travel_m``."""
        if t_mob_s <= 0.0:
            return np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)

        v = min(max(float(self.v_cruise_m_s), 0.05), 0.35)
        a = min(max(float(self.a_ramp_m_s2), 0.20), 1.40)
        d_cap = float(self.max_travel_m) - 0.04
        if self.kind == "xy_l_corridor":
            dist = min(float(self.leg_dist_m), d_cap / math.sqrt(2.0))
        else:
            dist = min(float(self.leg_dist_m), d_cap)

        t_ramp = min(v / a, math.sqrt(dist / a))
        v_eff = a * t_ramp
        t_cruise = max(0.0, (dist - v_eff * t_ramp) / max(v_eff, 1e-6))
        t_leg = 2.0 * t_ramp + t_cruise
        t_seg = t_leg + float(self.pause_s)
        sgn = 1.0 if self.direction_sign >= 0.0 else -1.0

        def _trap_pos_vel(tau: float) -> tuple[float, float]:
            if tau <= 0.0:
                return 0.0, 0.0
            if tau >= t_leg:
                return dist, 0.0
            if tau < t_ramp:
                return 0.5 * a * tau * tau, a * tau
            if tau < t_ramp + t_cruise:
                tc = tau - t_ramp
                return 0.5 * a * t_ramp * t_ramp + v_eff * tc, v_eff
            td = tau - (t_ramp + t_cruise)
            d_before = 0.5 * a * t_ramp * t_ramp + v_eff * t_cruise
            return d_before + v_eff * td - 0.5 * a * td * td, max(0.0, v_eff - a * td)

        if self.kind == "xy_l_corridor":
            tau = t_mob_s % (4.0 * t_seg)
            seg = int(tau // t_seg)
            u = tau - seg * t_seg
            p, vel = _trap_pos_vel(u)
            if seg == 0:
                return np.array([sgn * p, 0.0]), np.array([sgn * vel, 0.0])
            if seg == 1:
                return np.array([sgn * dist, sgn * p]), np.array([0.0, sgn * vel])
            if seg == 2:
                return np.array([sgn * dist, sgn * (dist - p)]), np.array([0.0, -sgn * vel])
            return np.array([sgn * (dist - p), 0.0]), np.array([-sgn * vel, 0.0])

        # 2-leg out-and-back along X, Y, or 45-deg diagonal
        if self.kind == "y_out_and_back":
            axis = np.array([0.0, sgn], dtype=np.float64)
        elif self.kind == "diag_out_and_back":
            inv_s2 = 1.0 / math.sqrt(2.0)
            axis = np.array([sgn * inv_s2, sgn * inv_s2], dtype=np.float64)
        else:
            axis = np.array([sgn, 0.0], dtype=np.float64)

        tau = t_mob_s % (2.0 * t_seg)
        if tau < t_seg:
            p, vel = _trap_pos_vel(tau)
            return axis * p, axis * vel
        p, vel = _trap_pos_vel(tau - t_seg)
        return axis * (dist - p), -axis * vel


@dataclass
class DecodedPhysics:
    mount_roll_rad: float = 0.0
    mount_pitch_rad: float = 0.0
    aero_body_xy: tuple[float, float] = (0.0, 0.0)
    e_eff: float = 0.678
    confidence: float = 0.0


@dataclass
class FilteredPhysics:
    """50 Hz world-frame filtered physical estimates for upward ViabPlan coupling."""

    mount_roll_rad: float = 0.0
    mount_pitch_rad: float = 0.0
    aero_world_xy: tuple[float, float] = (0.0, 0.0)
    aero_body_xy: tuple[float, float] = (0.0, 0.0)
    e_eff: float = 0.678
    confidence: float = 0.0
    rebound_count: int = 0


class OnlinePhysicsFilter:
    """50 Hz online world-frame physics filter for upward HistRL -> ViabPlan coupling.

    Rotates body-frame decoded wind acceleration ``a_w^b`` into inertial world frame via
    ``base_yaw``, applies EMA smoothing with a smooth deadband gate (suppressing nominal-regime
    noise), and updates effective restitution ``e_eff`` gated strictly on observable vertical
    ball rebounds (zero simulation privilege).
    """

    def __init__(
        self,
        *,
        e_nom: float = 0.678,
        ema_aero: float = 0.22,
        ema_tilt: float = 0.20,
        ema_e: float = 0.28,
        aero_deadband_lo: float = 0.24,
        aero_deadband_hi: float = 0.44,
        e_deadband: float = 0.032,
        rebound_refractory_s: float = 0.22,
    ) -> None:
        self.e_nom = float(e_nom)
        self.ema_aero = float(ema_aero)
        self.ema_tilt = float(ema_tilt)
        self.ema_e = float(ema_e)
        self.aero_deadband_lo = float(aero_deadband_lo)
        self.aero_deadband_hi = float(aero_deadband_hi)
        self.e_deadband = float(e_deadband)
        self.rebound_refractory_s = float(rebound_refractory_s)
        self.reset()

    def reset(self) -> None:
        self._aero_w = np.zeros(2, dtype=np.float64)
        self._tilt_rp = np.zeros(2, dtype=np.float64)
        self._e_raw = float(self.e_nom)
        self._prev_vz: float | None = None
        self._last_rebound_t = -10.0
        self._rebound_count = 0
        self.state = FilteredPhysics(e_eff=self.e_nom)

    def update(
        self,
        raw: DecodedPhysics,
        *,
        base_yaw: float,
        now_s: float,
        ball_vz_world: float | None = None,
        rebound_detected: bool | None = None,
    ) -> FilteredPhysics:
        """Update filtered world-frame physics at 50 Hz (or 20 Hz decode cadence)."""
        c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
        abx, aby = float(raw.aero_body_xy[0]), float(raw.aero_body_xy[1])
        # Body -> World rotation: a_w = R_z(psi) @ a_b
        aw_inst = np.array([c * abx - s * aby, s * abx + c * aby], dtype=np.float64)
        conf = float(np.clip(raw.confidence, 0.0, 1.0))

        # Vision-only rebound detector (downward -> upward velocity sign flip with refractory period)
        if rebound_detected is None:
            is_reb = False
            if ball_vz_world is not None:
                vz = float(ball_vz_world)
                if (
                    self._prev_vz is not None
                    and self._prev_vz < -0.45
                    and vz > 0.75
                    and (float(now_s) - self._last_rebound_t) >= self.rebound_refractory_s
                ):
                    is_reb = True
                self._prev_vz = vz
        else:
            is_reb = bool(rebound_detected)

        if is_reb:
            self._last_rebound_t = float(now_s)
            self._rebound_count += 1

        if conf >= 0.20:
            a_a = self.ema_aero * conf
            self._aero_w = (1.0 - a_a) * self._aero_w + a_a * aw_inst
            a_t = self.ema_tilt * conf
            self._tilt_rp = (1.0 - a_t) * self._tilt_rp + a_t * np.array(
                [float(raw.mount_roll_rad), float(raw.mount_pitch_rad)], dtype=np.float64
            )
            if is_reb or (self._rebound_count >= 1 and 0.04 <= (float(now_s) - self._last_rebound_t) <= 0.16):
                a_e = self.ema_e * conf
                self._e_raw = (1.0 - a_e) * self._e_raw + a_e * float(np.clip(raw.e_eff, 0.50, 0.86))

        # Smooth deadband gate on world-frame lateral wind acceleration
        amag = float(np.linalg.norm(self._aero_w))
        if amag <= self.aero_deadband_lo:
            gate = 0.0
        elif amag >= self.aero_deadband_hi:
            gate = 1.0
        else:
            gate = (amag - self.aero_deadband_lo) / max(self.aero_deadband_hi - self.aero_deadband_lo, 1e-6)
        aero_w_gated = self._aero_w * gate
        aero_b_gated = (
            float(c * aero_w_gated[0] + s * aero_w_gated[1]),
            float(-s * aero_w_gated[0] + c * aero_w_gated[1]),
        )

        # Deadband on restitution around nominal e_nom
        e_diff = self._e_raw - self.e_nom
        if self._rebound_count == 0 or abs(e_diff) <= self.e_deadband:
            e_out = self.e_nom
        else:
            e_out = float(np.clip(self._e_raw, 0.50, 0.86))

        self.state = FilteredPhysics(
            mount_roll_rad=float(self._tilt_rp[0]),
            mount_pitch_rad=float(self._tilt_rp[1]),
            aero_world_xy=(float(aero_w_gated[0]), float(aero_w_gated[1])),
            aero_body_xy=aero_b_gated,
            e_eff=e_out,
            confidence=conf,
            rebound_count=self._rebound_count,
        )
        return self.state


@dataclass
class LinePlanOutput:
    u_base_cmd: np.ndarray        # (3,) body-frame [vx, vy, 0.0] in 4-wheel polytope & <= v_max
    target_next_xy: np.ndarray    # (2,) body-frame next bounce target inside W2
    target_T_s: float             # next bounce flight period [s]
    v_out_des_body: np.ndarray    # (3,) desired launch velocity in current base frame
    sigma_major_cm: float         # 95% landing uncertainty major semi-axis [cm]
    solve_time_ms: float


class ViabPlanLine:
    """Fast 50 Hz dead-time-aligned ViabPlan solver for +/-X and +/-Y straight-line juggling."""

    def __init__(
        self,
        *,
        nom_xy: Sequence[float] = (0.0, -0.490),
        nom_z: float = 1.025,
        ws_xy_lo: Sequence[float] = (-0.145, -0.595),
        ws_xy_hi: Sequence[float] = (0.145, -0.355),
        delay_s: float = 0.042644,
        tc_xy_s: Sequence[float] = (0.091344, 0.089524),
        gain_xy: Sequence[float] = (0.99693, 0.99733),
        v_max_m_s: float = 0.35,
        a_max_m_s2: float = 1.20,
        max_travel_m: float = 2.00,
        gravity: float = 9.81,
        drag_cd: float = 0.0904,
        n_samples: int = 96,
        n_iters: int = 2,
        seed: int = 0,
        compensate_vout_phys: bool = False,
    ) -> None:
        self.nom_xy = np.asarray(nom_xy, dtype=np.float64)
        self.nom_z = float(nom_z)
        self.ws_lo = np.asarray(ws_xy_lo, dtype=np.float64)
        self.ws_hi = np.asarray(ws_xy_hi, dtype=np.float64)
        self.delay_s = float(delay_s)
        self.tc = np.asarray(tc_xy_s, dtype=np.float64)
        self.gain = np.asarray(gain_xy, dtype=np.float64)
        self.v_max = float(v_max_m_s)
        self.a_max = float(a_max_m_s2)
        self.max_travel = float(max_travel_m)
        self.g = float(gravity)
        self.cd = float(drag_cd)
        self.n_samples = int(n_samples)
        self.n_iters = int(n_iters)
        self.rng = np.random.default_rng(seed)
        self.compensate_vout_phys = bool(compensate_vout_phys)

        # Warm-start decision vector [u1_x, u1_y, u2_x, u2_y, T_next]
        self._mean = np.array([0.0, 0.0, 0.0, 0.0, 0.52], dtype=np.float64)

    def _clip_v(self, u_xy: np.ndarray) -> np.ndarray:
        """Project [..., 2] velocities onto axis limits and 4-wheel speed polytope."""
        u = np.clip(u_xy, -self.v_max, self.v_max)
        # 4-wheel safe cap: (|vx| + |vy|) / (sqrt(2) * 0.10) <= 4.95 -> |vx| + |vy| <= 0.70
        l1 = np.abs(u[..., 0]) + np.abs(u[..., 1])
        cap = min(0.70, 1.4142 * self.v_max)
        scale = np.where(l1 > cap, cap / np.maximum(l1, 1e-9), 1.0)
        return u * scale[..., None]

    def _predict_intercept(
        self,
        p_ball_b: np.ndarray,
        v_ball_b: np.ndarray,
        aero_xy: tuple[float, float],
    ) -> tuple[float, np.ndarray, np.ndarray]:
        z0 = float(p_ball_b[2]) - (self.nom_z + 0.0235)
        vz = float(v_ball_b[2])
        disc = max(vz * vz + 2.0 * self.g * z0, 0.0)
        ttc = float(np.clip((vz + math.sqrt(disc)) / self.g, 0.02, 0.75))
        sp = float(np.linalg.norm(v_ball_b))
        drag_f = 1.0 / (1.0 + 0.5 * self.cd * sp * ttc)
        ax, ay = float(aero_xy[0]), float(aero_xy[1])
        p_hit_xy = np.array(
            [
                p_ball_b[0] + v_ball_b[0] * ttc * drag_f + 0.5 * ax * ttc * ttc,
                p_ball_b[1] + v_ball_b[1] * ttc * drag_f + 0.5 * ay * ttc * ttc,
            ],
            dtype=np.float64,
        )
        v_hit = np.array(
            [
                v_ball_b[0] * drag_f + ax * ttc,
                v_ball_b[1] * drag_f + ay * ttc,
                vz - self.g * ttc,
            ],
            dtype=np.float64,
        )
        return ttc, p_hit_xy, v_hit

    def _rollout_base_fopdt(
        self,
        bx0: np.ndarray,
        bv0: np.ndarray,
        u1: np.ndarray,  # [N, 2]
        u2: np.ndarray,  # [N, 2]
        t_switch: float,
        t_hit: float,
        t_next: np.ndarray,  # [N]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized FOPDT rollout with dead-time-aligned switch at t_switch = max(0, t_hit - delay)."""
        N = u1.shape[0]
        # Segment 1: [0, t_hit] using u1 (switched to u2 after t_switch so delay lands cleanly at t_hit!)
        bx = np.broadcast_to(bx0[None, :], (N, 2)).copy()
        bv = np.broadcast_to(bv0[None, :], (N, 2)).copy()

        n1 = 6
        h1 = max(t_hit, 0.02) / n1
        a_pre = np.zeros(N, dtype=np.float64)
        for i in range(n1):
            t_cur = (i + 0.5) * h1
            # Effective delayed command: u1 before t_hit, u2 after (because command switched at t_hit - delay)
            u_eff = u1 if (t_cur - self.delay_s) < t_switch else u2
            acc = np.clip((self.gain * u_eff - bv) / self.tc, -self.a_max, self.a_max)
            a_pre = np.maximum(a_pre, np.linalg.norm(acc, axis=-1))
            bv_n = bv + acc * h1
            bx += 0.5 * (bv + bv_n) * h1
            bv = bv_n
        bx_hit = bx.copy()

        # Segment 2: [t_hit, t_hit + T_next] under u2
        n2 = 8
        h2 = np.maximum(t_next, 0.30) / n2  # [N]
        a_post = np.zeros(N, dtype=np.float64)
        for _ in range(n2):
            acc = np.clip((self.gain * u2 - bv) / self.tc, -self.a_max, self.a_max)
            a_post = np.maximum(a_post, np.linalg.norm(acc, axis=-1))
            bv_n = bv + acc * h2[:, None]
            bx += 0.5 * (bv + bv_n) * h2[:, None]
            bv = bv_n
        return bx_hit, bx, a_pre, a_post

    def solve(
        self,
        t_mob_s: float,
        base_pos_xy: np.ndarray,
        base_vel_xy: np.ndarray,
        p_ball_body: np.ndarray,
        v_ball_body: np.ndarray,
        mission: StraightMission,
        phys: DecodedPhysics | None = None,
    ) -> LinePlanOutput:
        """Solve one 50 Hz ViabPlan-Line step for straight-line +/-X and +/-Y tracking."""
        t0 = time.perf_counter()
        phys = phys or DecodedPhysics()
        aero = phys.aero_body_xy if phys.confidence >= 0.25 else (0.0, 0.0)
        e_eff = phys.e_eff if phys.confidence >= 0.25 else 0.678

        bx0 = np.asarray(base_pos_xy, dtype=np.float64)
        bv0 = np.asarray(base_vel_xy, dtype=np.float64)
        ttc, p_hit_xy, v_hit_b = self._predict_intercept(p_ball_body, v_ball_body, aero)
        # World-invariant upcoming ball impact XY (independent of candidate base command u1!)
        v_ball_w = np.array([float(v_ball_body[0]) + bv0[0], float(v_ball_body[1]) + bv0[1], float(v_ball_body[2])], dtype=np.float64)
        drag_fw = 1.0 / (1.0 + 0.5 * self.cd * float(np.linalg.norm(v_ball_w)) * ttc)
        p_hit_w_fixed = bx0 + np.asarray(p_ball_body[:2], dtype=np.float64) + v_ball_w[:2] * ttc * drag_fw + 0.5 * np.array(aero) * (ttc * ttc)
        # Dead-time-aligned knot switch (fixes 42.6 ms FOPDT delay phase lag!)
        t_switch = max(0.0, ttc - self.delay_s)

        # Reference poses at t_mob + ttc and t_mob + ttc + 0.52
        pref_hit, vref_hit = mission.reference_at(t_mob_s + ttc)
        pref_next, vref_next = mission.reference_at(t_mob_s + ttc + 0.52)

        # Ceiling-safe max T (preserve [0.44, 0.60] s for unconstrained ceiling; allow [0.34, t_ceil_max] under low doorway)
        # Account for dynamic hit height (~+0.09 m above nominal rest site) + ball radius (0.02 m) + clearance (0.04 m)
        dz_ceil = max(mission.ceiling_z_m - 0.150 - self.nom_z, 0.140)
        t_ceil_max = min(0.60, 2.0 * math.sqrt(2.0 * dz_ceil / self.g))
        t_min = 0.34 if mission.ceiling_z_m < 1.80 else min(0.44, t_ceil_max)
        t_pref = min(0.52, t_ceil_max)

        # Warm-start around mission velocity
        mean = self._mean.copy()
        mean[0:2] = 0.5 * mean[0:2] + 0.5 * vref_hit
        mean[2:4] = 0.5 * mean[2:4] + 0.5 * vref_next
        mean[4] = float(np.clip(mean[4], t_min, t_ceil_max))
        std = np.array([0.14, 0.14, 0.14, 0.14, 0.045], dtype=np.float64)

        best_u1 = np.zeros(2)
        best_u2 = np.zeros(2)
        best_T = t_pref
        best_sigma_cm = 2.0

        # W2 half-widths around nom_xy
        hw = np.minimum(self.nom_xy - self.ws_lo, self.ws_hi - self.nom_xy)

        for _ in range(self.n_iters):
            cand = mean[None, :] + self.rng.standard_normal((self.n_samples, 5)) * std[None, :]
            cand[0] = mean
            cand[1, 0:2] = vref_hit
            cand[1, 2:4] = vref_next
            cand[1, 4] = t_pref
            u1 = self._clip_v(cand[:, 0:2])
            u2 = self._clip_v(cand[:, 2:4])
            T = np.clip(cand[:, 4], t_min, t_ceil_max)

            bx_hit, bx_next, a_pre, a_post = self._rollout_base_fopdt(bx0, bv0, u1, u2, t_switch, ttc, T)

            # Motion-aware 2D landing uncertainty radius (95% quantile, beta = 2.45)
            dv_n = self.g * T + abs(float(v_hit_b[2]))
            a_pk = np.maximum(a_pre, a_post)
            sigma_theta = math.radians(0.38) + 0.45 * math.radians(0.42) * a_pk
            var_tilt = (dv_n * T * sigma_theta) ** 2
            var_e = (0.0152 * 2.0 * abs(float(v_hit_b[2])) / self.g * np.linalg.norm(u2 - u1, axis=-1)) ** 2
            var_vb = ((0.21 * T + 0.09) * (0.015 + 0.010 * a_post)) ** 2
            var_aero = ((0.06 * math.hypot(aero[0], aero[1]) + 0.004) * 0.5 * T * T) ** 2
            sigma_xy = np.sqrt(var_tilt + var_e + var_vb + var_aero + 0.0045**2)
            margin_95 = 2.45 * sigma_xy

            # Required world launch velocity -> check paddle tilt & catch W2 feasibility inside conservative bounds
            p_hit_body_cand = p_hit_w_fixed[None, :] - bx_hit
            p_tgt_w = bx_next + self.nom_xy[None, :]
            v_out_xy = (p_tgt_w - p_hit_w_fixed[None, :]) / T[:, None] - 0.5 * np.array(aero)[None, :] * T[:, None]
            v_out_z = 0.5 * self.g * T
            req_tilt_rad = np.arctan2(np.linalg.norm(v_out_xy, axis=-1), np.maximum(v_out_z + abs(float(v_hit_b[2])), 1.0))

            # Costs: straight-line path tracking + 2.0 m hard boundary + tube barrier + 3D viability chance margin + smoothness
            err_hit = np.linalg.norm(bx_hit - pref_hit[None, :], axis=-1)
            err_next = np.linalg.norm(bx_next - pref_next[None, :], axis=-1)
            r_hit = np.linalg.norm(bx_hit, axis=-1)
            r_next = np.linalg.norm(bx_next, axis=-1)
            over_2m = np.maximum(np.maximum(r_hit, r_next) - self.max_travel, 0.0)
            over_tube = np.maximum(np.maximum(err_hit, err_next) - mission.tube_half_width_m, 0.0)
            over_w2_catch = np.maximum(np.abs(p_hit_body_cand - self.nom_xy[None, :]) - (hw[None, :] - 0.02), 0.0)
            over_w2 = np.maximum(margin_95 - float(np.min(hw)) + 0.02, 0.0) + np.linalg.norm(over_w2_catch, axis=-1)
            over_tilt = np.maximum(req_tilt_rad - math.radians(10.0), 0.0)

            cost = (
                12.0 * (err_hit**2 + err_next**2)
                + 1.5 * np.sum((u2 - u1) ** 2, axis=-1)
                + 0.4 * (a_pre**2 + a_post**2)
                + 2.0 * (T - t_pref) ** 2
                + 6.0 * (sigma_xy**2)
                + 500.0 * over_2m**2
                + 250.0 * over_tube**2
                + 400.0 * over_w2**2
                + 300.0 * over_tilt**2
            )

            elite_idx = np.argsort(cost)[: max(8, self.n_samples // 8)]
            elite = np.column_stack([u1[elite_idx], u2[elite_idx], T[elite_idx]])
            mean = np.mean(elite, axis=0)
            std = np.maximum(np.std(elite, axis=0), np.array([0.02, 0.02, 0.02, 0.02, 0.01]))

            i_best = int(elite_idx[0])
            best_u1 = u1[i_best]
            best_u2 = u2[i_best]
            best_T = float(T[i_best])
            best_sigma_cm = float(margin_95[i_best] * 100.0)

        self._mean = mean
        # Execute knot 1 before dead-time switch, knot 2 once within delay_s of impact!
        u_exec_xy = best_u2 if ttc <= self.delay_s else best_u1
        # Hard 2.0 m outward radial brake guard on real robot
        if np.linalg.norm(bx0) >= self.max_travel - 0.02 and float(np.dot(bx0, u_exec_xy)) > 0.0:
            u_exec_xy = np.zeros(2, dtype=np.float64)

        # Compute desired launch velocity matching best plan.
        # Anti-double-compensation (default compensate_vout_phys=False): decoded (a_w, e_eff)
        # informs upper trajectory prediction, feasibility, and V_3D above, while the downward
        # v_out_des command sent to HistRL remains nominal (zero-wind, nominal-restitution),
        # matching training environment._desired_launch_vel_body so HistRL cancels wind/e once.
        bx_h, bx_n, _, _ = self._rollout_base_fopdt(
            bx0, bv0, best_u1[None, :], best_u2[None, :], t_switch, ttc, np.array([best_T])
        )
        dp = (bx_n[0] + self.nom_xy) - p_hit_w_fixed
        if self.compensate_vout_phys:
            vx_d = dp[0] / best_T - 0.5 * aero[0] * best_T
            vy_d = dp[1] / best_T - 0.5 * aero[1] * best_T
            vz_d = 0.5 * self.g * best_T * (0.678 / max(e_eff, 0.50)) ** 0.15
        else:
            vx_d = dp[0] / best_T
            vy_d = dp[1] / best_T
            vz_d = 0.5 * self.g * best_T
        sp = math.sqrt(vx_d * vx_d + vy_d * vy_d + vz_d * vz_d)
        v_out_des = np.array(
            [
                vx_d * (1.0 + 0.45 * self.cd * sp * best_T),
                vy_d * (1.0 + 0.45 * self.cd * sp * best_T),
                vz_d * (1.0 + 0.22 * self.cd * sp * best_T),
            ],
            dtype=np.float64,
        )

        return LinePlanOutput(
            u_base_cmd=np.array([u_exec_xy[0], u_exec_xy[1], 0.0], dtype=np.float64),
            target_next_xy=self.nom_xy.copy(),
            target_T_s=best_T,
            v_out_des_body=v_out_des,
            sigma_major_cm=best_sigma_cm,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
