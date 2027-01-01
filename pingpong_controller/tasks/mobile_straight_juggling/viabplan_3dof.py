"""Full 50 Hz 3-DoF Disturbance-Aware Stochastic Viability Planner (ViabPlan) & Paper Baselines.

Zero-JAX pure-NumPy implementation shared across 1 kHz CPU C-MuJoCo simulation benchmarks
and future real-robot deployment. Implements Equations (3)-(5) of RSS 2027 Stage-1 v3:
  - 5 piecewise-linear 3-DoF base velocity knots (u_0..u_4) with impact-aligned splitting at t_k
    over a 1.15 s horizon plus next flight duration T_{k+1} (16-D), solved via annealed
    Boltzmann-weighted sampling.
  - Motion- and disturbance-aware 3D stochastic viability set V_3D(a_b, w_z, T, phi_hat) with
    configurable risk levels (alpha_lat, alpha_z), dynamic doorway ceiling z_ceil_min, and
    continuous flight-arc workspace containment at {t_k, t_k + T/2, t_k + T}.
  - Anti-double-compensation interface: filtered world-frame (a_w, e_hat) informs upper
    trajectory prediction, V_3D, and feasibility, while downward v_out_des_body remains nominal
    (zero-wind, nominal-restitution) matching HistRL training (optional ablation toggle
    ``compensate_vout_phys=True``).
  - Stage-1 proposed Two-Bounce Preview extension (17-D: u_0..u_4, T_{k+1}, T_{k+2}) enforcing
    inter-bounce vertical energy-dissipation feasibility so high-restitution balls step down
    one bounce ahead of low doorways.
  - All upper-level paper baselines in one switchable interface:
      viabplan | viabplan_two_bounce | nomplan | track_mpc | uniform_mppi_5 |
      uniform_mppi_10 | uniform_mppi_15 | uniform_mppi_5_v3d | uniform_mppi_10_v3d |
      uniform_mppi_15_v3d | ball_chasing | no_split | fixed_T | wo_v3d
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
import time
from typing import Any, Protocol, Sequence

import numpy as np

from pingpong_controller.tasks.mobile_straight_juggling.viabplan_line import (
    DecodedPhysics,
    FilteredPhysics,
)


_STD_NORM = NormalDist(0.0, 1.0)


class CorridorScenarioLike(Protocol):
    """Protocol satisfied by SpatiallyConstrainedScenario and custom corridor missions."""

    tube_half_width_m: float
    ceiling_z_m: float
    ceiling_window_s: tuple[float, float] | None

    def ref_at(self, t: float) -> Any: ...

    def causal_ref_trajectory(
        self, t_now: float, t_grid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass
class BaseState3D:
    """3-DoF planar chassis state."""

    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    vx_body: float = 0.0
    vy_body: float = 0.0
    wz: float = 0.0


@dataclass
class PlanOutput3D:
    """50 Hz upper co-planner output consumed by 200 Hz lower controllers (HistRL/DR-RL/IK)."""

    u_base_cmd: np.ndarray         # (3,) body-frame [vx, vy, wz] inside 4-wheel polytope
    target_next_xy: np.ndarray     # (2,) desired body-frame landing XY at hit k+1
    target_T_s: float              # desired next flight duration T_{k+1} [s]
    v_out_des_body: np.ndarray     # (3,) desired launch vel in CURRENT base heading (matches HistRL training!)
    v_out_des_hit_body: np.ndarray # (3,) desired launch vel in PREDICTED HIT base heading (for analytical IK!)
    p_hit_pred_body: np.ndarray    # (3,) predicted impact position in predicted hit base frame
    t_hit_s: float                 # predicted time to upcoming impact [s]
    v_base_pred_hit: np.ndarray    # (3,) predicted body base twist at impact
    n_nom_body: np.ndarray         # (3,) nominal specular paddle normal in hit base frame (for IK)
    vz_arm_nom: float              # nominal arm strike vertical vel (for IK)
    p_next_world_xy: np.ndarray    # (2,) predicted world landing XY at hit k+1
    sigma_xy_cm: tuple[float, float]  # (sigma_x, sigma_y) lateral std [cm]
    sigma_z_cm: float              # vertical apex std [cm]
    z_apex_pred_m: float           # predicted next flight apex height [m]
    z_ceil_min_m: float            # minimum ceiling along next flight arc [m]
    target_T2_s: float             # second-bounce preview T_{k+2} (when two_bounce enabled)
    solve_time_ms: float


def clip_wheel_polytope_batch(
    u: np.ndarray,
    *,
    v_axis_max: float = 0.70,
    w_axis_max: float = 1.445,
    wheel_radius: float = 0.10,
    wheel_half_xy: float = 0.2423,
    wheel_omega_safe: float = 4.95,
    v_speed_cap: float | None = None,
) -> np.ndarray:
    """Vectorized projection of [..., 3] body commands onto calibrated 4-wheel speed polytope."""
    out = np.asarray(u, dtype=np.float64).copy()
    v_lim = float(v_axis_max) if v_speed_cap is None else min(float(v_axis_max), float(v_speed_cap))
    out[..., 0] = np.clip(out[..., 0], -v_lim, v_lim)
    out[..., 1] = np.clip(out[..., 1], -v_lim, v_lim)
    out[..., 2] = np.clip(out[..., 2], -float(w_axis_max), float(w_axis_max))
    if v_speed_cap is not None:
        spd = np.hypot(out[..., 0], out[..., 1])
        sc_v = np.where(spd > v_lim, v_lim / np.maximum(spd, 1e-9), 1.0)
        out[..., 0] *= sc_v
        out[..., 1] *= sc_v
    inv_s2r = 1.0 / (math.sqrt(2.0) * float(wheel_radius))
    yaw_g = math.sqrt(2.0) * float(wheel_half_xy) / float(wheel_radius)
    poly = (np.abs(out[..., 0]) + np.abs(out[..., 1])) * inv_s2r + yaw_g * np.abs(out[..., 2])
    sc = np.where(poly > float(wheel_omega_safe), float(wheel_omega_safe) / np.maximum(poly, 1e-9), 1.0)
    return out * sc[..., None]


def scenario_ceiling_at(scenario: CorridorScenarioLike, t_arr: np.ndarray) -> np.ndarray:
    """Evaluate dynamic overhead ceiling z_ceil(t) along a vector of timestamps."""
    c_win = getattr(scenario, "ceiling_window_s", None)
    c_z = float(getattr(scenario, "ceiling_z_m", 2.25))
    if c_win is None or c_z >= 2.15:
        return np.full_like(t_arr, 2.25, dtype=np.float64)
    t0, t1 = float(c_win[0]), float(c_win[1])
    return np.where((t_arr >= t0) & (t_arr <= t1), c_z, 2.25)


class ViabPlan3DoF:
    """Unified 50 Hz 3-DoF ViabPlan, Two-Bounce Preview, and all upper paper baselines."""

    SUPPORTED_MODES = (
        "viabplan",
        "full",
        "full_bidir",
        "viabplan_two_bounce",
        "two_bounce",
        "nomplan",
        "oneway",
        "track_mpc",
        "uniform_mppi",
        "uniform_mppi_5",
        "uniform_mppi_10",
        "uniform_mppi_15",
        "uniform_mppi_5_v3d",
        "uniform_mppi_10_v3d",
        "uniform_mppi_15_v3d",
        "ball_chasing",
        "no_split",
        "fixed_T",
        "wo_v3d",
        "static_set",
    )

    def __init__(
        self,
        mode: str = "viabplan",
        *,
        settings: dict[str, Any] | None = None,
        nom_xy: Sequence[float] = (0.0, -0.490),
        nom_z: float = 1.025,
        ws_lo_xy: Sequence[float] = (-0.175, -0.625),
        ws_hi_xy: Sequence[float] = (0.175, -0.345),
        horizon_s: float = 1.15,
        n_steps: int = 23,
        n_samples: int = 200,
        n_iters: int = 3,
        w_trk: float = 1.0,
        alpha_lat: float = 0.05,
        alpha_z: float = 0.025,
        e_nom: float = 0.678,
        t_nom_s: float = 0.52,
        t_min_s: float = 0.34,
        t_max_s: float = 0.66,
        compensate_vout_phys: bool = False,
        v_speed_cap: float | None = None,
        max_travel_m: float | None = None,
        two_bounce: bool | None = None,
        seed: int = 0,
    ) -> None:
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported ViabPlan3DoF mode: {mode!r}")
        self.mode = str(mode)
        self.two_bounce = (
            bool(two_bounce)
            if two_bounce is not None
            else (self.mode in ("viabplan_two_bounce", "two_bounce"))
        )
        self.use_phi = self.mode not in ("nomplan", "oneway", "track_mpc", "ball_chasing")
        self.use_v3d = self.mode not in (
            "wo_v3d",
            "static_set",
            "track_mpc",
            "ball_chasing",
            "uniform_mppi",
            "uniform_mppi_5",
            "uniform_mppi_10",
            "uniform_mppi_15",
        )
        self.fixed_T = self.mode in (
            "fixed_T",
            "track_mpc",
            "ball_chasing",
            "uniform_mppi",
            "uniform_mppi_5",
            "uniform_mppi_10",
            "uniform_mppi_15",
        )
        self.is_uniform_grid = self.mode.startswith("uniform_mppi")
        if self.mode in ("uniform_mppi_10", "uniform_mppi_10_v3d"):
            self.n_knots = 10
        elif self.mode in ("uniform_mppi_15", "uniform_mppi_15_v3d"):
            self.n_knots = 15
        elif self.mode == "no_split":
            self.n_knots = 1
        else:
            self.n_knots = 5

        self.horizon_s = float(horizon_s)
        self.n_steps = int(n_steps)
        self.n_samples = int(n_samples)
        self.n_iters = int(n_iters)
        self.w_trk = float(w_trk)
        self.alpha_lat = float(np.clip(alpha_lat, 1e-4, 0.50))
        self.alpha_z = float(np.clip(alpha_z, 1e-4, 0.49))
        # Exact 4-sided union-bound quantile Phi^{-1}(1 - alpha_lat / 4) and 1-sided vertical quantile
        self.beta_lat = float(_STD_NORM.inv_cdf(1.0 - self.alpha_lat / 4.0))
        self.beta_z = float(_STD_NORM.inv_cdf(1.0 - self.alpha_z))
        self.e_nom = float(e_nom)
        self.t_nom = float(t_nom_s)
        self.t_min = float(t_min_s)
        self.t_max = float(t_max_s)
        self.compensate_vout_phys = bool(compensate_vout_phys)
        self.v_speed_cap = v_speed_cap
        self.max_travel_m = max_travel_m

        # Extract physics & base parameters from settings if provided, else calibrated v2 defaults
        b = (settings or {}).get("base", {})
        p = (settings or {}).get("physics", {})
        c = (settings or {}).get("control", {})
        self.g = float(p.get("gravity", 9.81))
        self.cd = float(p.get("ball_drag", 0.0904))
        self.ball_r = float(p.get("ball_radius", 0.020))
        self.racket_ht = float(p.get("racket_half_thickness", 0.001))
        self.racket_r = float(p.get("racket_radius", 0.075))
        self.alpha_t = 0.21  # tangential rubber restitution

        self.delay_vx = float(b.get("delay_vx_s", 0.042644))
        self.delay_vy = float(b.get("delay_vy_s", 0.042685))
        self.delay_wz = float(b.get("delay_wz_s", 0.039186))
        self.delay_mean = 0.5 * (self.delay_vx + self.delay_vy)
        self.tc_vx = float(b.get("tc_vx_s", 0.091344))
        self.tc_vy = float(b.get("tc_vy_s", 0.089524))
        self.tc_wz = float(b.get("tc_wz_s", 0.085635))
        self.gain_vx = float(b.get("gain_vx", 0.99693))
        self.gain_vy = float(b.get("gain_vy", 0.99733))
        self.gain_wz = float(b.get("gain_wz", 0.99861))
        self.a_acc_x = float(b.get("a_acc_x_m_s2", 2.48))
        self.a_brk_x = float(b.get("a_brake_x_m_s2", 2.55))
        self.a_acc_y = float(b.get("a_acc_y_m_s2", 2.48))
        self.a_brk_y = float(b.get("a_brake_y_m_s2", 2.52))
        self.alpha_acc_w = float(b.get("alpha_acc_rad_s2", 5.06))
        self.alpha_brk_w = float(b.get("alpha_brake_rad_s2", 5.30))
        self.wheel_r = float(b.get("wheel_radius_m", 0.10))
        self.wheel_half_xy = float(b.get("wheel_half_xy_m", 0.2423))
        self.wheel_omega_safe = float(b.get("wheel_omega_safe_rad_s", 4.95))
        self.v_axis_max = float(b.get("v_axis_max_m_s", 0.70))
        self.w_axis_max = float(b.get("w_axis_max_rad_s", 1.445))
        self.inv_s2r = 1.0 / (math.sqrt(2.0) * self.wheel_r)
        self.yaw_g = math.sqrt(2.0) * self.wheel_half_xy / self.wheel_r
        self._rows_idx = np.arange(self.n_samples)
        self._t_ceil_grid = np.linspace(0.0, 1.85, 75)
        self._ceil_dt = float(self._t_ceil_grid[1] - self._t_ceil_grid[0])
        self.sway_gain_deg = float(b.get("sway_gain_deg_per_mps2", 0.42))
        self.sway_yaw_deg = float(b.get("sway_gain_deg_per_radps2", 0.26))

        ws_lo_cfg = c.get("workspace_lower_m", None)
        ws_hi_cfg = c.get("workspace_upper_m", None)
        self.nom_xy = np.asarray(nom_xy, dtype=np.float64)
        self.nom_z = float(nom_z)
        self.ws_lo = np.asarray(ws_lo_cfg[:2] if ws_lo_cfg is not None else ws_lo_xy, dtype=np.float64)
        self.ws_hi = np.asarray(ws_hi_cfg[:2] if ws_hi_cfg is not None else ws_hi_xy, dtype=np.float64)
        # Asymmetric workspace half-margins along -X/+X and -Y/+Y around nom_xy
        self.hx_lo = max(self.nom_xy[0] - self.ws_lo[0], 0.04)
        self.hx_hi = max(self.ws_hi[0] - self.nom_xy[0], 0.04)
        self.hy_lo = max(self.nom_xy[1] - self.ws_lo[1], 0.04)
        self.hy_hi = max(self.ws_hi[1] - self.nom_xy[1], 0.04)
        self.hx_min = min(self.hx_lo, self.hx_hi)
        self.hy_min = min(self.hy_lo, self.hy_hi)
        self.tilt_limit_rad = math.radians(15.5)
        self.arm_vz_retreat_max = 0.34   # hard single-bounce physical retreat limit [m/s]
        self.arm_vz_retreat_two_bounce = 0.14  # smooth gentle retreat budget for proactive 2-bounce step-down [m/s]

        self.seed = int(seed)
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self.seed if seed is None else int(seed))
        self._u_mean = np.zeros((self.n_knots, 3), dtype=np.float64)
        self._T_mean = float(self.t_nom)
        self._T2_mean = float(self.t_nom)
        self._prev_T = float(self.t_nom)
        self._u_cmd_prev1 = np.zeros(3, dtype=np.float64)
        self._u_cmd_prev2 = np.zeros(3, dtype=np.float64)
        self._prev_vz: float | None = None
        self._last_rebound_t = -10.0

    def _clip_u(self, u: np.ndarray) -> np.ndarray:
        return clip_wheel_polytope_batch(
            u,
            v_axis_max=self.v_axis_max,
            w_axis_max=self.w_axis_max,
            wheel_radius=self.wheel_r,
            wheel_half_xy=self.wheel_half_xy,
            wheel_omega_safe=self.wheel_omega_safe,
            v_speed_cap=self.v_speed_cap,
        )

    def _clip_u_pos_priority(self, u: np.ndarray) -> np.ndarray:
        """Project [..., 3] body commands onto exact 4-wheel polytope prioritizing planar (vx, vy)."""
        out = np.asarray(u, dtype=np.float64).copy()
        v_lim = float(self.v_axis_max) if self.v_speed_cap is None else min(float(self.v_axis_max), float(self.v_speed_cap))
        out[..., 0] = np.clip(out[..., 0], -v_lim, v_lim)
        out[..., 1] = np.clip(out[..., 1], -v_lim, v_lim)
        if self.v_speed_cap is not None:
            spd = np.hypot(out[..., 0], out[..., 1])
            sc_v = np.where(spd > v_lim, v_lim / np.maximum(spd, 1e-9), 1.0)
            out[..., 0] *= sc_v
            out[..., 1] *= sc_v
        lin_term = (np.abs(out[..., 0]) + np.abs(out[..., 1])) * self.inv_s2r
        w_om = float(self.wheel_omega_safe)
        sc_lin = np.where(lin_term > w_om, w_om / np.maximum(lin_term, 1e-9), 1.0)
        out[..., 0] *= sc_lin
        out[..., 1] *= sc_lin
        rem = np.maximum(0.0, w_om - np.minimum(lin_term, w_om))
        w_cap = np.minimum(float(self.w_axis_max), rem / max(self.yaw_g, 1e-9))
        out[..., 2] = np.clip(out[..., 2], -w_cap, w_cap)
        return out

    def _predict_impact_world(
        self,
        p_ball_w: np.ndarray,
        v_ball_w: np.ndarray,
        aero_w: np.ndarray,
        obs_latency_s: float = 0.0,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Integrate curved aerodynamic flight with filtered world wind to next paddle plane."""
        z_plane = self.nom_z + self.ball_r + self.racket_ht + 0.0025
        p = np.asarray(p_ball_w, dtype=np.float64).copy()
        v = np.asarray(v_ball_w, dtype=np.float64).copy()
        # Advance across known sensor latency first if provided (bounded cleanly at 0.25 s for blackout holds)
        obs_lat = min(max(float(obs_latency_s), 0.0), 0.25)
        dt_sub = 0.004
        if obs_lat > 1e-4:
            n_lat = max(1, int(round(obs_lat / dt_sub)))
            h = obs_lat / n_lat
            for _ in range(n_lat):
                sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-12)
                ax = -self.cd * sp * v[0] + aero_w[0]
                ay = -self.cd * sp * v[1] + aero_w[1]
                az = -self.g - self.cd * sp * v[2]
                p += v * h + 0.5 * np.array([ax, ay, az]) * (h * h)
                v += np.array([ax, ay, az]) * h

        if p[2] <= z_plane and v[2] <= 0.0:
            return 0.015, np.array([p[0], p[1], z_plane], dtype=np.float64), v

        t = 0.0
        dt = 0.008
        t_max_pred = 0.85
        while t < t_max_pred:
            sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-12)
            a = np.array(
                [
                    -self.cd * sp * v[0] + aero_w[0],
                    -self.cd * sp * v[1] + aero_w[1],
                    -self.g - self.cd * sp * v[2],
                ],
                dtype=np.float64,
            )
            p_next = p + v * dt + 0.5 * a * (dt * dt)
            v_next = v + a * dt
            if v_next[2] < 0.0 and p_next[2] <= z_plane:
                # Linear interpolation inside step
                frac = (p[2] - z_plane) / max(p[2] - p_next[2], 1e-9)
                frac = min(max(frac, 0.0), 1.0)
                t_hit = t + frac * dt
                p_hit = p + frac * (p_next - p)
                p_hit[2] = z_plane
                v_hit = v + frac * (v_next - v)
                return max(0.015, t_hit), p_hit, v_hit
            p, v = p_next, v_next
            t += dt

        # Fallback analytical ballistic intercept
        z0 = max(p[2] - z_plane, 0.0)
        vz = v[2]
        ttc = float(np.clip((vz + math.sqrt(max(vz * vz + 2.0 * self.g * z0, 0.0))) / self.g, 0.02, 0.80))
        sp = float(np.linalg.norm(v))
        df = 1.0 / (1.0 + 0.5 * self.cd * sp * ttc)
        p_hit = np.array(
            [
                p[0] + v[0] * ttc * df + 0.5 * aero_w[0] * ttc * ttc,
                p[1] + v[1] * ttc * df + 0.5 * aero_w[1] * ttc * ttc,
                z_plane,
            ],
            dtype=np.float64,
        )
        v_hit = np.array([v[0] * df + aero_w[0] * ttc, v[1] * df + aero_w[1] * ttc, vz - self.g * ttc], dtype=np.float64)
        return ttc, p_hit, v_hit

    def _build_knot_weight_matrix(self, t_grid: np.ndarray, t_k: float) -> np.ndarray:
        """Build (n_steps, n_knots) piecewise-linear knot interpolation matrix per Eq. (3)."""
        S = len(t_grid)
        K = self.n_knots
        W = np.zeros((S, K), dtype=np.float64)
        if K == 1:
            W[:, 0] = 1.0
            return W

        if self.is_uniform_grid:
            knot_t = np.linspace(0.0, self.horizon_s, K)
            for s_i, tau in enumerate(t_grid):
                if tau <= knot_t[0]:
                    W[s_i, 0] = 1.0
                elif tau >= knot_t[-1]:
                    W[s_i, K - 1] = 1.0
                else:
                    idx = int(np.searchsorted(knot_t, tau, side="right")) - 1
                    idx = min(max(idx, 0), K - 2)
                    frac = (tau - knot_t[idx]) / max(knot_t[idx + 1] - knot_t[idx], 1e-6)
                    W[s_i, idx] = 1.0 - frac
                    W[s_i, idx + 1] = frac
            return W

        # Impact-aligned 5-knot split Eq. (3) shifted by base actuation delay tau_d:
        #   Pre-impact [0, t_sw): lin(u_0, u_1) (or pure u_0 when impact is imminent)
        #   Post-impact [t_sw, t_mid): lin(u_2, u_3) with brief 18 ms blend across t_sw
        #   Tail [t_mid, t_hor]: lin(u_3, u_4)
        t_sw = float(np.clip(t_k - self.delay_mean, 0.0, self.horizon_s - 0.35))
        t_mid = t_sw + 0.5 * (self.horizon_s - t_sw)
        blend_w = 0.018

        for s_i, tau in enumerate(t_grid):
            if tau < t_sw:
                if t_sw < 0.06:
                    W[s_i, 0] = 1.0
                else:
                    frac = tau / max(t_sw, 1e-6)
                    W[s_i, 0] = 1.0 - frac
                    W[s_i, 1] = frac
            elif tau < t_mid:
                frac = (tau - t_sw) / max(t_mid - t_sw, 1e-6)
                w2 = 1.0 - frac
                w3 = frac
                # Brief post-impact blend smoothing the velocity jump at t_sw
                if (tau - t_sw) < blend_w and t_sw >= 0.02:
                    b = (tau - t_sw) / blend_w
                    pre_idx = 0 if t_sw < 0.06 else 1
                    W[s_i, pre_idx] = 1.0 - b
                    W[s_i, 2] = b * w2
                    W[s_i, 3] = b * w3
                else:
                    W[s_i, 2] = w2
                    W[s_i, 3] = w3
            else:
                frac = min(max((tau - t_mid) / max(self.horizon_s - t_mid, 1e-6), 0.0), 1.0)
                W[s_i, 3] = 1.0 - frac
                W[s_i, 4] = frac
        return W

    def _rollout_fopdt_batch(
        self,
        base: BaseState3D,
        u_seq: np.ndarray,
        t_grid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 3-DoF FOPDT + 42.6 ms delay rollout for (N, S, 3) commands.

        Returns (bx, by, bpsi, bvx, bvy, bwz, a_lin_mag, a_yaw_mag), each shape (N, S + 1) or (N, S).
        """
        N, S, _ = u_seq.shape
        dt = self.horizon_s / S

        bx = np.empty((N, S + 1), dtype=np.float64)
        by = np.empty((N, S + 1), dtype=np.float64)
        bpsi = np.empty((N, S + 1), dtype=np.float64)
        bvx = np.empty((N, S + 1), dtype=np.float64)
        bvy = np.empty((N, S + 1), dtype=np.float64)
        bwz = np.empty((N, S + 1), dtype=np.float64)
        a_lin = np.empty((N, S), dtype=np.float64)
        a_yaw = np.empty((N, S), dtype=np.float64)

        bx[:, 0] = base.x
        by[:, 0] = base.y
        bpsi[:, 0] = base.psi
        bvx[:, 0] = base.vx_body
        bvy[:, 0] = base.vy_body
        bwz[:, 0] = base.wz

        # Exact-exponential FOPDT gain over dt
        kx = (1.0 - math.exp(-dt / self.tc_vx)) / dt
        ky = (1.0 - math.exp(-dt / self.tc_vy)) / dt
        kw = (1.0 - math.exp(-dt / self.tc_wz)) / dt

        # Pure actuation delay ~42.6 ms ~= 0.85 steps at dt=50 ms: prepend prior executed commands
        u_hist0 = np.broadcast_to(self._u_cmd_prev1[None, :], (N, 3))
        u_hist1 = np.broadcast_to(self._u_cmd_prev2[None, :], (N, 3))
        delay_steps = self.delay_mean / dt  # ~0.85
        d_int = int(math.floor(delay_steps))
        d_frac = delay_steps - d_int

        # Concatenate [u_prev2, u_prev1, u_seq[:, 0..S-1]] -> shape (N, S + 2, 3)
        u_pad = np.concatenate([u_hist1[:, None, :], u_hist0[:, None, :], u_seq], axis=1)

        for i in range(S):
            # Command arriving at time i*dt was issued at (i - delay_steps)*dt -> index (i + 2 - delay_steps)
            idx_hi = i + 2 - d_int
            idx_lo = max(0, idx_hi - 1)
            u_del = (1.0 - d_frac) * u_pad[:, idx_hi, :] + d_frac * u_pad[:, idx_lo, :]

            dvx = np.clip((self.gain_vx * u_del[:, 0] - bvx[:, i]) * kx, -self.a_brk_x, self.a_acc_x)
            dvy = np.clip((self.gain_vy * u_del[:, 1] - bvy[:, i]) * ky, -self.a_brk_y, self.a_acc_y)
            dwz = np.clip((self.gain_wz * u_del[:, 2] - bwz[:, i]) * kw, -self.alpha_brk_w, self.alpha_acc_w)

            vx_n = bvx[:, i] + dvx * dt
            vy_n = bvy[:, i] + dvy * dt
            wz_n = bwz[:, i] + dwz * dt

            psi_mid = bpsi[:, i] + 0.25 * (bwz[:, i] + wz_n) * dt
            vx_m = 0.5 * (bvx[:, i] + vx_n)
            vy_m = 0.5 * (bvy[:, i] + vy_n)
            cm = np.cos(psi_mid)
            sm = np.sin(psi_mid)
            bx[:, i + 1] = bx[:, i] + (cm * vx_m - sm * vy_m) * dt
            by[:, i + 1] = by[:, i] + (sm * vx_m + cm * vy_m) * dt
            bpsi[:, i + 1] = bpsi[:, i] + 0.5 * (bwz[:, i] + wz_n) * dt
            bvx[:, i + 1] = vx_n
            bvy[:, i + 1] = vy_n
            bwz[:, i + 1] = wz_n
            a_lin[:, i] = np.hypot(dvx, dvy)
            a_yaw[:, i] = np.abs(dwz)

        return bx, by, bpsi, bvx, bvy, bwz, a_lin, a_yaw

    @staticmethod
    def _interp_batch(arr: np.ndarray, t_nodes: np.ndarray, t_query: np.ndarray) -> np.ndarray:
        """Vectorized linear interpolation of arr (N, S+1) at per-sample t_query (N,)."""
        N, M = arr.shape
        dt = t_nodes[1] - t_nodes[0]
        f = np.clip((t_query - t_nodes[0]) / dt, 0.0, M - 1.000001)
        idx = f.astype(np.int32)
        frac = f - idx
        rows = np.arange(N)
        return arr[rows, idx] * (1.0 - frac) + arr[rows, idx + 1] * frac

    def _compute_sigma_3d(
        self,
        a_pk: np.ndarray,
        aw_pk: np.ndarray,
        T: np.ndarray,
        v_in_z: float | np.ndarray,
        u_jump_mag: np.ndarray,
        aero_mag: float,
        e_hat: float,
        base_yaw_at_hit: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Analytical 8-D uncertainty propagation yielding (sigma_x, sigma_y, sigma_z, z_apex) for V_3D Eq. (5)."""
        vin_abs = np.abs(v_in_z)
        # Specular landing sensitivity to paddle tilt error dtheta: dp_xy ~= (0.5*g*T + |v_in_z|) * T * dtheta ~= g*T^2 * dtheta
        tilt_sens = (0.5 * self.g * T + vin_abs) * 0.5 * T
        if self.use_v3d:
            # 1. Residual unpredictable chassis sway & paddle tilt uncertainty scaled by peak planar & yaw acceleration
            sig_th_roll = math.radians(0.28) + 0.28 * math.radians(self.sway_gain_deg) * a_pk + 0.22 * math.radians(self.sway_yaw_deg) * aw_pk
            sig_th_pitch = math.radians(0.28) + 0.28 * math.radians(self.sway_gain_deg) * a_pk + 0.18 * math.radians(self.sway_yaw_deg) * aw_pk
            # 2. Restitution & tangential grip error coupled with velocity change
            sig_e_lat = (0.015 + 0.018 * abs(e_hat - self.e_nom)) * (2.0 * vin_abs / self.g) * (0.12 + 0.35 * u_jump_mag)
            # 3. Base velocity & yaw-lever-arm tracking dispersion during flight
            sig_vb = (0.15 * T + 0.06) * (0.012 + 0.008 * a_pk + 0.005 * aw_pk)
            # 4. Residual wind estimation uncertainty (scales quadratically with T!)
            sig_aero = (0.06 * aero_mag + 0.005) * 0.5 * (T * T)
            # 5. Sensor & contact noise floor
            sig_0 = 0.0055
            sig_x = np.sqrt((tilt_sens * sig_th_pitch) ** 2 + sig_e_lat**2 + sig_vb**2 + sig_aero**2 + sig_0**2)
            sig_y = np.sqrt((tilt_sens * sig_th_roll) ** 2 + sig_e_lat**2 + sig_vb**2 + sig_aero**2 + sig_0**2)
            # Vertical apex std sigma_z(T, e_hat) + high-restitution safety rise
            sig_e_z = 0.020 + 0.055 * max(0.0, e_hat - self.e_nom)
            vz_out = 0.5 * self.g * T
            dz_de = (vin_abs * vz_out) / self.g
            sig_z = np.sqrt((sig_e_z * dz_de) ** 2 + (0.010 + 0.004 * a_pk) ** 2)
        else:
            # Static deterministic margin ablation (w/o V_3D)
            sig_x = np.full_like(T, 0.007)
            sig_y = np.full_like(T, 0.007)
            sig_z = np.full_like(T, 0.004)

        del base_yaw_at_hit
        # Predicted apex height: launch height + g*T^2/8 + drag & high-e rebound margin
        z_launch = self.nom_z + self.ball_r + self.racket_ht + 0.025
        hi_e_margin = np.maximum(0.0, e_hat - self.e_nom) * 0.14 if self.use_v3d else 0.0
        z_apex = z_launch + (self.g * T * T) / 8.0 + 0.012 + hi_e_margin
        return sig_x, sig_y, sig_z, z_apex

    def _compute_vout_and_ik_targets(
        self,
        p_hit_w: np.ndarray,
        v_in_w: np.ndarray,
        bx_k: float,
        by_k: float,
        bpsi_k: float,
        bvx_k: float,
        bvy_k: float,
        bwz_k: float,
        bx_1: float,
        by_1: float,
        bpsi_1: float,
        base_yaw_now: float,
        T_best: float,
        aero_w: np.ndarray,
        e_hat: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        """Compute desired launch velocities for HistRL (current heading) & IK (hit heading)."""
        ck, sk = math.cos(bpsi_k), math.sin(bpsi_k)
        c1, s1 = math.cos(bpsi_1), math.sin(bpsi_1)
        hit_bx = ck * (p_hit_w[0] - bx_k) + sk * (p_hit_w[1] - by_k)
        hit_by = -sk * (p_hit_w[0] - bx_k) + ck * (p_hit_w[1] - by_k)
        p_hit_pred_body = np.array([hit_bx, hit_by, self.nom_z], dtype=np.float64)

        p_next_wx = bx_1 + c1 * self.nom_xy[0] - s1 * self.nom_xy[1]
        p_next_wy = by_1 + s1 * self.nom_xy[0] + c1 * self.nom_xy[1]
        p_next_world_xy = np.array([p_next_wx, p_next_wy], dtype=np.float64)

        T = max(float(T_best), 0.30)
        # Nominal (zero-wind, nominal-restitution) world launch velocity matching training _desired_launch_vel_body!
        vx_w = (p_next_wx - p_hit_w[0]) / T
        vy_w = (p_next_wy - p_hit_w[1]) / T
        vz_w = 0.5 * self.g * T

        if self.compensate_vout_phys and self.use_phi:
            vx_w = vx_w - 0.5 * float(aero_w[0]) * T
            vy_w = vy_w - 0.5 * float(aero_w[1]) * T
            vz_w = vz_w * (self.e_nom / max(float(e_hat), 0.50)) ** 0.15

        # Project relative lateral launch velocity inside viable V_3D cone (~13 deg inside 18 deg CBF)
        vpb_bx = bvx_k - bwz_k * hit_by
        vpb_by = bvy_k + bwz_k * hit_bx
        vpb_wx = ck * vpb_bx - sk * vpb_by
        vpb_wy = sk * vpb_bx + ck * vpb_by
        dvx = vx_w - vpb_wx
        dvy = vy_w - vpb_wy
        dvm = math.hypot(dvx, dvy)
        dv_cap = 0.46 * vz_w
        if dvm > dv_cap and dvm > 1e-6:
            sc = dv_cap / dvm
            vx_w = vpb_wx + dvx * sc
            vy_w = vpb_wy + dvy * sc

        sp = math.sqrt(vx_w * vx_w + vy_w * vy_w + vz_w * vz_w + 1e-8)
        v_w_drag = np.array(
            [
                vx_w * (1.0 + 0.45 * self.cd * sp * T),
                vy_w * (1.0 + 0.45 * self.cd * sp * T),
                vz_w * (1.0 + 0.22 * self.cd * sp * T),
            ],
            dtype=np.float64,
        )

        # HistRL expects v_out_des_body expressed in CURRENT base heading base_yaw_now (environment.py L687!)
        c0, s0 = math.cos(base_yaw_now), math.sin(base_yaw_now)
        v_out_des_body = np.array(
            [c0 * v_w_drag[0] + s0 * v_w_drag[1], -s0 * v_w_drag[0] + c0 * v_w_drag[1], v_w_drag[2]],
            dtype=np.float64,
        )
        # Analytical IK expects v_out and paddle normal in PREDICTED HIT base heading bpsi_k
        v_out_des_hit_body = np.array(
            [ck * v_w_drag[0] + sk * v_w_drag[1], -sk * v_w_drag[0] + ck * v_w_drag[1], v_w_drag[2]],
            dtype=np.float64,
        )

        # Solve specular reflection normal & vertical arm velocity in hit frame for analytical IK baseline
        v_in_rel = v_in_w - np.array([vpb_wx, vpb_wy, 0.0], dtype=np.float64)
        v_out_rel = v_w_drag - np.array([vpb_wx, vpb_wy, 0.0], dtype=np.float64)
        e_use = self.e_nom
        dv_xy = v_out_rel[:2] - (1.0 - self.alpha_t) * v_in_rel[:2]
        vz_arm = (v_out_rel[2] + e_use * v_in_rel[2]) / (1.0 + e_use)
        vz_arm = float(np.clip(vz_arm, -self.arm_vz_retreat_max, 0.95))
        imp_z = max((1.0 + e_use) * (vz_arm - v_in_rel[2]), 1.2)
        n_w = np.array([dv_xy[0] / imp_z, dv_xy[1] / imp_z, 1.0], dtype=np.float64)
        n_w /= max(float(np.linalg.norm(n_w)), 1e-9)
        n_body = np.array([ck * n_w[0] + sk * n_w[1], -sk * n_w[0] + ck * n_w[1], n_w[2]], dtype=np.float64)
        return v_out_des_body, v_out_des_hit_body, p_hit_pred_body, n_body, vz_arm, p_next_world_xy

    def solve(
        self,
        t_now: float,
        base: BaseState3D,
        p_ball_w: np.ndarray,
        v_ball_w: np.ndarray,
        scenario: CorridorScenarioLike,
        phys: FilteredPhysics | DecodedPhysics | None = None,
        *,
        obs_latency_s: float = 0.0,
    ) -> PlanOutput3D:
        """Solve one 50 Hz 3-DoF co-planning step."""
        t0 = time.perf_counter()

        # Unpack filtered world-frame physics (disabled in NomPlan / TrackMPC / BallChasing)
        if self.use_phi and phys is not None and float(phys.confidence) >= 0.20:
            if isinstance(phys, FilteredPhysics):
                aero_w = np.array(phys.aero_world_xy, dtype=np.float64)
            else:
                c0, s0 = math.cos(base.psi), math.sin(base.psi)
                ab = phys.aero_body_xy
                aero_w = np.array([c0 * ab[0] - s0 * ab[1], s0 * ab[0] + c0 * ab[1]], dtype=np.float64)
            e_hat = float(np.clip(phys.e_eff, 0.50, 0.86))
            tilt_mag_est = math.hypot(float(phys.mount_roll_rad), float(phys.mount_pitch_rad))
        else:
            aero_w = np.zeros(2, dtype=np.float64)
            e_hat = float(self.e_nom)
            tilt_mag_est = 0.0
        aero_mag = float(np.linalg.norm(aero_w))

        # Detect vertical rebound for warm-start post-impact knot promotion (Eq. 3)
        vz_now = float(v_ball_w[2])
        if (
            self._prev_vz is not None
            and self._prev_vz < -0.45
            and vz_now > 0.75
            and (t_now - self._last_rebound_t) > 0.22
        ):
            self._last_rebound_t = float(t_now)
            if self.n_knots == 5 and not self.is_uniform_grid:
                # Promote post-impact knots (u_2, u_3, u_4) into pre-impact (u_0, u_1)
                self._u_mean[0] = self._u_mean[2]
                self._u_mean[1] = self._u_mean[3]
                self._u_mean[2] = self._u_mean[3]
                self._u_mean[3] = self._u_mean[4]
        self._prev_vz = vz_now

        # 1. Predict upcoming impact state (t_k, p_hit_w, v_in_w)
        t_hit, p_hit_w, v_in_w = self._predict_impact_world(p_ball_w, v_ball_w, aero_w, obs_latency_s=obs_latency_s)
        t_k = float(np.clip(t_hit, 0.02, 0.72))

        # 2. Handle unconstrained BallChasing baseline directly
        if self.mode == "ball_chasing":
            return self._solve_ball_chasing(t_now, base, t_hit, p_hit_w, v_in_w, scenario, aero_w, e_hat, t0)

        # 3. Precompute causal reference trajectory & dynamic ceiling on rollout grid
        S = self.n_steps
        dt = self.horizon_s / S
        t_nodes = np.linspace(0.0, self.horizon_s, S + 1)
        t_grid_mid = (np.arange(S) + 0.5) * dt
        rx, ry, rpsi, rvx_w, rvy_w, rwz = scenario.causal_ref_trajectory(t_now, t_now + t_nodes)
        # Convert reference world velocities into predicted ACTUAL robot body frame (anchored at base.psi + current wz)
        dpsi_est = np.clip(base.wz * t_grid_mid, -0.55, 0.55)
        psi_ff = base.psi + dpsi_est
        c_ref, s_ref = np.cos(psi_ff), np.sin(psi_ff)
        rvx_b = c_ref * rvx_w[:-1] + s_ref * rvy_w[:-1]
        rvy_b = -s_ref * rvx_w[:-1] + c_ref * rvy_w[:-1]
        u_ref_grid = np.stack([rvx_b, rvy_b, rwz[:-1]], axis=-1)

        # Compute reference knot anchor values at knot timestamps
        K = self.n_knots
        W_mat = self._build_knot_weight_matrix(t_grid_mid, t_k)  # (S, K)
        if K == 1:
            u_ref_knots = np.mean(u_ref_grid[: max(1, min(S, 8))], axis=0, keepdims=True)
        elif self.is_uniform_grid:
            kt_idx = np.clip(np.round(np.linspace(0, S - 1, K)).astype(np.int32), 0, S - 1)
            u_ref_knots = u_ref_grid[kt_idx]
        else:
            t_sw = float(np.clip(t_k - self.delay_mean, 0.0, self.horizon_s - 0.35))
            t_mid = t_sw + 0.5 * (self.horizon_s - t_sw)
            kt = np.array([0.0, t_sw, t_sw + 0.02, t_mid, self.horizon_s - 0.01], dtype=np.float64)
            kt_idx = np.clip(np.round(kt / dt).astype(np.int32), 0, S - 1)
            u_ref_knots = u_ref_grid[kt_idx]
        u_ref_knots = self._clip_u_pos_priority(u_ref_knots)

        # Position-priority polytope projection helper: preserves planar (vx, vy) inside tube
        # and allocates remaining 4-wheel speed budget to yaw wz (essential when vx+vy+wz saturates 4-wheel polytope!)
        _pos_priority_clip = self._clip_u_pos_priority

        # Multi-horizon causal feedback-corrected reference knots:
        #   - 0.08 s tight seed hugs sharp S-curves (Doorway-Slalom, Chicane-Sprint) well inside tube
        #   - 0.14 s preview seed anticipates upcoming turns smoothly
        c_now, s_now = math.cos(base.psi), math.sin(base.psi)
        idx_la = min(S, max(1, int(round(0.14 / dt))))
        ex_w = rx[idx_la] - base.x
        ey_w = ry[idx_la] - base.y
        e_psi = (rpsi[idx_la] - base.psi + math.pi) % (2.0 * math.pi) - math.pi
        fb_u = np.array(
            [
                3.6 * (c_now * ex_w + s_now * ey_w),
                3.6 * (-s_now * ex_w + c_now * ey_w),
                3.4 * e_psi,
            ],
            dtype=np.float64,
        )
        u_ref_fb = _pos_priority_clip(u_ref_knots + fb_u[None, :] * np.linspace(1.0, 0.25, K)[:, None])
        idx_la_t = min(S, max(1, int(round(0.08 / dt))))
        ext_w = rx[idx_la_t] - base.x
        eyt_w = ry[idx_la_t] - base.y
        e_psit = (rpsi[idx_la_t] - base.psi + math.pi) % (2.0 * math.pi) - math.pi
        fb_tight = np.array(
            [
                4.8 * (c_now * ext_w + s_now * eyt_w),
                4.8 * (-s_now * ext_w + c_now * eyt_w),
                3.8 * e_psit,
            ],
            dtype=np.float64,
        )
        u_ref_fb_tight = _pos_priority_clip(u_ref_knots + fb_tight[None, :] * np.linspace(1.0, 0.30, K)[:, None])
        # Also compute a clean no-lookahead feedback seed so unannounced reversals brake immediately!
        ex0_w = rx[0] - base.x
        ey0_w = ry[0] - base.y
        e_psi0 = (rpsi[0] - base.psi + math.pi) % (2.0 * math.pi) - math.pi
        fb0_u = np.array(
            [
                4.4 * (c_now * ex0_w + s_now * ey0_w),
                4.4 * (-s_now * ex0_w + c_now * ey0_w),
                3.8 * e_psi0,
            ],
            dtype=np.float64,
        )
        u_ref_now_fb = _pos_priority_clip(u_ref_knots + fb0_u[None, :] * np.linspace(1.0, 0.35, K)[:, None])
        # Causal 0.45 s chord-preview seed: lets Eq. (4) horizon cost smoothly apex-cut tight S-curves when wheel polytope saturates
        idx_ch = min(S, max(2, int(round(0.45 / dt))))
        t_ch = max(t_nodes[idx_ch], 0.15)
        vx_ch_w = (rx[idx_ch] - base.x) / t_ch
        vy_ch_w = (ry[idx_ch] - base.y) / t_ch
        u_chord_0 = np.array(
            [c_now * vx_ch_w + s_now * vy_ch_w, -s_now * vx_ch_w + c_now * vy_ch_w, ((rpsi[idx_ch] - base.psi + math.pi) % (2.0 * math.pi) - math.pi) / t_ch],
            dtype=np.float64,
        )
        w_ch = np.linspace(0.85, 0.25, K)[:, None]
        u_ref_chord = _pos_priority_clip(w_ch * u_chord_0[None, :] + (1.0 - w_ch) * u_ref_knots)

        # 4. Admissible flight-time interval T(phi_hat) (Eq. 4): trims excessive high-arc drift without starving soft rubber
        t_hi_phi = self.t_max
        if self.use_phi and self.use_v3d:
            e_drop = max(0.0, self.e_nom - e_hat)
            t_hi_phi = max(0.49, self.t_max - 0.06 * aero_mag - 0.25 * e_drop)
        t_lo = self.t_min
        t_hi = min(self.t_max, t_hi_phi)
        if self.fixed_T:
            t_lo = self.t_nom
            t_hi = self.t_nom

        # Precompute ceiling along fine horizon up to 1.85 s (covers 2-bounce lookahead!)
        ceil_vals = scenario_ceiling_at(scenario, t_now + self._t_ceil_grid)
        ceil_dt = self._ceil_dt

        def _min_ceiling_over_interval(t_start: np.ndarray, t_end: np.ndarray) -> np.ndarray:
            # Sample 7 points uniformly along [t_start, t_end] for each candidate N
            fracs = np.linspace(0.0, 1.0, 7)[None, :]  # (1, 7)
            tq = t_start[:, None] + fracs * np.maximum(t_end - t_start, 0.02)[:, None]
            idx = np.clip(np.round(tq / ceil_dt).astype(np.int32), 0, len(ceil_vals) - 1)
            return np.min(ceil_vals[idx], axis=1)

        # Check whether a low doorway is approaching inside horizon (allows agile T step-down; else smooth T)
        z_ahead_min = float(np.min(scenario_ceiling_at(scenario, t_now + np.linspace(t_k + 0.34, t_k + 1.20, 18))))
        near_low_door = z_ahead_min < 1.85

        # Causal multi-step feedback curve seed: rolls out smooth proportional corridor tracking
        # along the 5 knot timestamps so the 15-D MPPI optimizer always sees a smooth tube-hugging solution
        # even when 4-wheel L1 polytope saturates on diagonal S-curves (Doorway-Slalom, Chicane-Sprint).
        u_fb_curve = u_ref_fb_tight.copy()
        if K >= 2:
            idx_la_6 = min(S, max(1, int(round(0.06 / dt))))
            ex6_w = rx[idx_la_6] - base.x
            ey6_w = ry[idx_la_6] - base.y
            fb6 = np.array(
                [4.2 * (c_now * ex6_w + s_now * ey6_w), 4.2 * (-s_now * ex6_w + c_now * ey6_w), 3.6 * e_psit],
                dtype=np.float64,
            )
            u_fb_curve = _pos_priority_clip(u_ref_knots + fb6[None, :] * np.linspace(1.0, 0.35, K)[:, None])

        # Warm-start distribution
        u_mean = 0.45 * self._u_mean + 0.55 * u_ref_fb_tight
        T_mean = float(np.clip(self._T_mean, t_lo, t_hi))
        T2_mean = float(np.clip(self._T2_mean, self.t_min, t_hi))
        u_std = np.full((K, 3), 0.28, dtype=np.float64)
        u_std[:, 2] = 0.50
        T_std = 0.070 if not self.fixed_T else 0.0
        T2_std = 0.075 if self.two_bounce else 0.0

        N = self.n_samples
        temps = (14.0, 4.5, 1.5)
        best_cost = 1e18
        best_u_knots = u_ref_fb_tight.copy()
        best_T = T_mean
        best_T2 = T2_mean
        best_state: tuple[float, ...] = ()

        d_tube = float(scenario.tube_half_width_m)
        t_k_arr = np.full(N, t_k, dtype=np.float64)
        z_ball_c = self.nom_z + self.ball_r + self.racket_ht
        tilt_budget = max(math.radians(8.5), self.tilt_limit_rad - 0.85 * tilt_mag_est)

        # Precompute analytical Two-Bounce proactive step-down seed when a low doorway approaches within 2 bounces
        t1_two_seed = min(self.t_nom, t_hi)
        t2_two_seed = min(self.t_nom, t_hi)
        if self.two_bounce and not self.fixed_T and near_low_door:
            z_launch_est = self.nom_z + self.ball_r + self.racket_ht + 0.037 + max(0.0, e_hat - self.e_nom) * 0.14
            z_clear_est = self.ball_r + 0.025 + self.beta_z * (0.024 + 0.05 * max(0.0, e_hat - self.e_nom))
            dz_allow = max(z_ahead_min - z_launch_est - z_clear_est, 0.08)
            t2_two_seed = float(np.clip(math.sqrt(8.0 * dz_allow / self.g), self.t_min, t_hi))
            v_out_2_req = 0.5 * self.g * t2_two_seed
            v_in_2_cap = (v_out_2_req + (1.0 + e_hat) * self.arm_vz_retreat_two_bounce) / max(e_hat, 0.55)
            t1_two_seed = float(np.clip(2.0 * v_in_2_cap / (0.96 * self.g), t_lo, t_hi))

        for it in range(self.n_iters):
            u_cand = u_mean[None, :, :] + self.rng.standard_normal((N, K, 3)) * u_std[None, :, :]
            u_cand[0] = u_mean
            u_cand[1] = u_ref_knots
            u_cand[2] = u_ref_fb_tight
            if N > 3:
                u_cand[3] = np.broadcast_to(self._u_cmd_prev1[None, :], (K, 3))
            if N > 4:
                u_cand[4] = u_ref_chord
            if N > 5:
                u_cand[5] = u_ref_fb
            if N > 6:
                u_cand[6] = u_ref_now_fb
            if N > 7:
                u_cand[7] = u_fb_curve
            if N > 8:
                # Tighter low-noise tracking perturbation around u_fb_curve for saturated S-curves
                u_cand[8] = _pos_priority_clip(0.5 * u_fb_curve + 0.5 * u_ref_fb_tight)
            # Position-priority polytope projection preserves planar (vx, vy) inside the 4-wheel polytope
            # so aggressive yaw swings never starve corridor tracking on S-curves!
            u_cand = _pos_priority_clip(u_cand)

            if self.fixed_T:
                T_cand = np.full(N, self.t_nom, dtype=np.float64)
            else:
                T_cand = np.clip(T_mean + self.rng.standard_normal(N) * T_std, t_lo, t_hi)
                T_cand[0] = T_mean
                T_cand[1] = min(self.t_nom, t_hi)
                T_cand[2] = t_lo + 0.15 * (t_hi - t_lo)
                if N > 3:
                    T_cand[3] = self._prev_T
                if self.two_bounce and N > 4:
                    T_cand[4] = t1_two_seed

            if self.two_bounce:
                T2_cand = np.clip(T2_mean + self.rng.standard_normal(N) * T2_std, self.t_min, t_hi)
                T2_cand[0] = T2_mean
                T2_cand[1] = min(self.t_nom, t_hi)
                T2_cand[2] = self.t_min + 0.04
                if N > 4:
                    T2_cand[4] = t2_two_seed
            else:
                T2_cand = T_cand

            # Evaluate (N, S, 3) velocity sequence from knots via fast matmul (W_mat: (S, K), u_cand: (N, K, 3))
            u_seq = np.matmul(W_mat, u_cand)
            bx, by, bpsi, bvx, bvy, bwz, a_lin, a_yaw = self._rollout_fopdt_batch(base, u_seq, t_grid_mid)

            # Navigation cost L_nav: base position tracking (weighted by w_trk), heading, continuity, smoothness
            dx_ref = bx - rx[None, :]
            dy_ref = by - ry[None, :]
            err_xy = np.hypot(dx_ref, dy_ref)  # (N, S+1)
            dpsi_ref = (bpsi - rpsi[None, :] + math.pi) % (2.0 * math.pi) - math.pi

            # Two-stage corridor tube barrier over ENTIRE horizon:
            #   - Gentle proactive margin at d_tube - 0.050 guides saturated S-curves without fighting D455 noise
            #   - Steep safety wall at d_tube - 0.032 guarantees hard corridor compliance
            tube_soft = max(0.030, d_tube - 0.046)
            tube_safe = max(0.032, d_tube - 0.032)
            over_soft = np.maximum(err_xy - tube_soft, 0.0)
            over_tube = np.maximum(err_xy - tube_safe, 0.0)
            over_hard = np.maximum(err_xy - (d_tube - 0.015), 0.0)
            tube_pen = (
                1800.0 * np.sum(over_soft**2, axis=1)
                + 38000.0 * np.sum(over_tube**2, axis=1)
                + 120000.0 * np.max(over_hard**2, axis=1)
                + 160.0 * np.max(over_tube, axis=1)
            )

            # Optional max radial travel guard (for straight/bounded hardware missions)
            if self.max_travel_m is not None:
                over_rad = np.maximum(np.hypot(bx, by) - (float(self.max_travel_m) - 0.02), 0.0)
                tube_pen = tube_pen + 12000.0 * np.sum(over_rad**2, axis=1)

            # Position + heading tracking cost scaled by Pareto weight w_trk
            # Keep heading weight moderate during translation so yaw never starves translation
            # inside the 4-wheel speed polytope (4.95 rad/s), while still closing arrival yaw <= 12 deg!
            if self.mode == "track_mpc":
                nav_pos = self.w_trk * (220.0 * np.mean(err_xy**2, axis=1) + 120.0 * np.max(err_xy**2, axis=1))
                nav_psi = 14.0 * np.mean(dpsi_ref**2, axis=1) + 8.0 * (dpsi_ref[:, -1] ** 2)
            else:
                nav_pos = self.w_trk * (135.0 * np.mean(err_xy**2, axis=1) + 75.0 * np.max(err_xy**2, axis=1))
                nav_psi = (11.0 + 1.2 * math.sqrt(self.w_trk)) * np.mean(dpsi_ref**2, axis=1) + 7.5 * (dpsi_ref[:, -1] ** 2)

            # Command continuity & knot smoothness (halved penalty across impact split u_1 -> u_2 per Eq. 4!)
            # Moderate linear continuity prevents single-tick u_cmd whipsaws; light yaw continuity lets
            # heading pre-align along the fast axis of the 4-wheel L1 polytope during slack curve segments.
            du_prev = u_cand[:, 0, :] - self._u_cmd_prev1[None, :]
            cont_cost = 2.0 * (du_prev[:, 0] ** 2 + du_prev[:, 1] ** 2) + 0.35 * (du_prev[:, 2] ** 2)
            if K > 1:
                du = np.diff(u_cand, axis=1)  # (N, K-1, 3)
                du_sq = np.sum(du**2, axis=2)
                if K == 5 and not self.is_uniform_grid:
                    split_w = np.array([1.0, 0.5, 1.0, 1.0], dtype=np.float64)[None, :]
                    smooth_cost = 0.30 * np.sum(du_sq * split_w, axis=1)
                else:
                    smooth_cost = 0.30 * np.mean(du_sq, axis=1) * 3.5
            else:
                smooth_cost = np.zeros(N, dtype=np.float64)

            acc_cost = 0.08 * np.mean(a_lin**2 + 0.15 * a_yaw**2, axis=1)
            L_nav = nav_pos + nav_psi + cont_cost + smooth_cost + acc_cost + tube_pen

            if self.mode == "track_mpc":
                total_cost = L_nav
                # Still need nominal intercept/next pose for target output at best candidate
                t_kp1 = np.minimum(t_k_arr + T_cand, self.horizon_s)
                bx_k = self._interp_batch(bx, t_nodes, t_k_arr)
                by_k = self._interp_batch(by, t_nodes, t_k_arr)
                bpsi_k = self._interp_batch(bpsi, t_nodes, t_k_arr)
                bvx_k = self._interp_batch(bvx, t_nodes, t_k_arr)
                bvy_k = self._interp_batch(bvy, t_nodes, t_k_arr)
                bwz_k = self._interp_batch(bwz, t_nodes, t_k_arr)
                bx_1 = self._interp_batch(bx, t_nodes, t_kp1)
                by_1 = self._interp_batch(by, t_nodes, t_kp1)
                bpsi_1 = self._interp_batch(bpsi, t_nodes, t_kp1)
                sig_x = np.full(N, 0.03)
                sig_y = np.full(N, 0.03)
                sig_z = np.full(N, 0.01)
                z_apex = np.full(N, z_ball_c + self.g * self.t_nom**2 / 8.0)
                z_ceil_min = _min_ceiling_over_interval(t_k_arr, t_k_arr + T_cand)
            else:
                # Impact pose at t_k, midpoint pose at t_k + 0.5*T, next landing pose at t_k + T
                t_mid_arc = np.minimum(t_k_arr + 0.5 * T_cand, self.horizon_s)
                t_kp1 = np.minimum(t_k_arr + T_cand, self.horizon_s)
                bx_k = self._interp_batch(bx, t_nodes, t_k_arr)
                by_k = self._interp_batch(by, t_nodes, t_k_arr)
                bpsi_k = self._interp_batch(bpsi, t_nodes, t_k_arr)
                bvx_k = self._interp_batch(bvx, t_nodes, t_k_arr)
                bvy_k = self._interp_batch(bvy, t_nodes, t_k_arr)
                bwz_k = self._interp_batch(bwz, t_nodes, t_k_arr)

                bx_m = self._interp_batch(bx, t_nodes, t_mid_arc)
                by_m = self._interp_batch(by, t_nodes, t_mid_arc)
                bpsi_m = self._interp_batch(bpsi, t_nodes, t_mid_arc)

                bx_1 = self._interp_batch(bx, t_nodes, t_kp1)
                by_1 = self._interp_batch(by, t_nodes, t_kp1)
                bpsi_1 = self._interp_batch(bpsi, t_nodes, t_kp1)
                # Extrapolate cleanly if t_k + T slightly exceeds horizon_s
                dt_ex = np.maximum(0.0, t_k_arr + T_cand - self.horizon_s)
                if np.any(dt_ex > 1e-6):
                    ce, se = np.cos(bpsi[:, -1]), np.sin(bpsi[:, -1])
                    bx_1 = bx_1 + (ce * bvx[:, -1] - se * bvy[:, -1]) * dt_ex
                    by_1 = by_1 + (se * bvx[:, -1] + ce * bvy[:, -1]) * dt_ex
                    bpsi_1 = bpsi_1 + bwz[:, -1] * dt_ex

                # Predicted catch position p_rel(t_k) in hit base frame
                ck, sk = np.cos(bpsi_k), np.sin(bpsi_k)
                hit_bx = ck * (p_hit_w[0] - bx_k) + sk * (p_hit_w[1] - by_k)
                hit_by = -sk * (p_hit_w[0] - bx_k) + ck * (p_hit_w[1] - by_k)

                # Next landing world position anchored at l_nom
                c1, s1 = np.cos(bpsi_1), np.sin(bpsi_1)
                p_next_wx = bx_1 + c1 * self.nom_xy[0] - s1 * self.nom_xy[1]
                p_next_wy = by_1 + s1 * self.nom_xy[0] + c1 * self.nom_xy[1]

                # Wind-perturbed launch velocity for feasibility & dispersion evaluation (Eq. 4, anti-double-comp!)
                v_out_wx = (p_next_wx - p_hit_w[0]) / T_cand - 0.5 * aero_w[0] * T_cand
                v_out_wy = (p_next_wy - p_hit_w[1]) / T_cand - 0.5 * aero_w[1] * T_cand
                v_out_wz = 0.5 * self.g * T_cand

                # Midpoint arc position p_rel(t_k + 0.5*T) in base frame (continuous arc workspace containment!)
                t_half = 0.5 * T_cand
                pm_wx = p_hit_w[0] + v_out_wx * t_half + 0.5 * aero_w[0] * (t_half**2)
                pm_wy = p_hit_w[1] + v_out_wy * t_half + 0.5 * aero_w[1] * (t_half**2)
                cm_a, sm_a = np.cos(bpsi_m), np.sin(bpsi_m)
                mid_bx = cm_a * (pm_wx - bx_m) + sm_a * (pm_wy - by_m)
                mid_by = -sm_a * (pm_wx - bx_m) + cm_a * (pm_wy - by_m)

                # Base paddle velocity at impact t_k
                vpb_bx = bvx_k - bwz_k * hit_by
                vpb_by = bvy_k + bwz_k * hit_bx
                vpb_wx = ck * vpb_bx - sk * vpb_by
                vpb_wy = sk * vpb_bx + ck * vpb_by

                # Specular paddle tilt demand & vertical strike speed with e_hat
                dv_lat = np.hypot(
                    (v_out_wx - vpb_wx) - (1.0 - self.alpha_t) * (v_in_w[0] - vpb_wx),
                    (v_out_wy - vpb_wy) - (1.0 - self.alpha_t) * (v_in_w[1] - vpb_wy),
                )
                vz_arm_req = (v_out_wz + e_hat * v_in_w[2]) / (1.0 + e_hat)
                imp_n = np.maximum((1.0 + e_hat) * (np.clip(vz_arm_req, -0.35, 1.0) - v_in_w[2]), 1.2)
                req_tilt = np.arctan2(dv_lat, imp_n)

                # Peak planar & yaw acceleration over active flight window for V_3D
                a_pk = np.max(a_lin, axis=1)
                aw_pk = np.max(a_yaw, axis=1)
                u_jump = (
                    np.linalg.norm(u_cand[:, 2, :2] - u_cand[:, 0, :2], axis=1)
                    if K >= 3
                    else np.zeros(N, dtype=np.float64)
                )
                sig_x, sig_y, sig_z, z_apex = self._compute_sigma_3d(
                    a_pk, aw_pk, T_cand, v_in_w[2], u_jump, aero_mag, e_hat, bpsi_k
                )

                # 1. Catch workspace W_arm at t_k (exact asymmetric margins)
                catch_margin = 0.018
                over_catch_x = np.maximum(self.ws_lo[0] + catch_margin - hit_bx, 0.0) + np.maximum(
                    hit_bx - (self.ws_hi[0] - catch_margin), 0.0
                )
                over_catch_y = np.maximum(self.ws_lo[1] + catch_margin - hit_by, 0.0) + np.maximum(
                    hit_by - (self.ws_hi[1] - catch_margin), 0.0
                )
                catch_center_err = np.hypot(hit_bx - self.nom_xy[0], hit_by - self.nom_xy[1])

                # 2. Mid-arc workspace containment (loose envelope prevents ball crossing torso/arm limits mid-flight)
                over_mid_x = np.maximum(self.ws_lo[0] - 0.08 - mid_bx, 0.0) + np.maximum(
                    mid_bx - (self.ws_hi[0] + 0.08), 0.0
                )
                over_mid_y = np.maximum(self.ws_lo[1] - 0.08 - mid_by, 0.0) + np.maximum(
                    mid_by - (self.ws_hi[1] + 0.08), 0.0
                )

                # 3. 3D Stochastic Viability Set V_3D Eq. (5): lateral 4-sided union bound & vertical ceiling bound
                over_v3d_lat = (
                    np.maximum(self.beta_lat * sig_x - (self.hx_min - 0.012), 0.0)
                    + np.maximum(self.beta_lat * sig_y - (self.hy_min - 0.012), 0.0)
                )
                z_ceil_min = _min_ceiling_over_interval(t_k_arr, t_k_arr + T_cand)
                z_clearance = self.ball_r + 0.025
                over_ceil_1 = np.maximum(z_apex + self.beta_z * sig_z + z_clearance - z_ceil_min, 0.0)

                # 4. Single-bounce downward retreat feasibility (prevents physically impossible sharp energy drop in 1 hit!)
                # At high e (e.g. 0.82), passive rebound speed is e_hat * |v_in_z|; arm can safely absorb at most (1+e)*v_retreat
                v_in_mag = abs(min(float(v_in_w[2]), -0.8))
                v_out_min_1 = max(0.85, e_hat * v_in_mag - (1.0 + e_hat) * self.arm_vz_retreat_max)
                T_min_phys_1 = 2.0 * v_out_min_1 / self.g
                over_retreat_1 = np.maximum(T_min_phys_1 - T_cand, 0.0)

                # 5. Two-Bounce Preview Extension (Stage-1 Section V-D solution for high-e low doorways!)
                two_bounce_pen = np.zeros(N, dtype=np.float64)
                if self.two_bounce:
                    z_ceil_min_2 = _min_ceiling_over_interval(t_k_arr + T_cand, t_k_arr + T_cand + T2_cand)
                    # Incoming speed at bounce k+1 is ~0.96 * 0.5 * g * T_1
                    v_in_2_mag = 0.96 * 0.5 * self.g * T_cand
                    v_out_min_2 = np.maximum(0.85, e_hat * v_in_2_mag - (1.0 + e_hat) * self.arm_vz_retreat_two_bounce)
                    T2_min_phys = 2.0 * v_out_min_2 / self.g
                    over_retreat_2 = np.maximum(T2_min_phys - T2_cand, 0.0)
                    _, _, sig_z2, z_apex_2 = self._compute_sigma_3d(
                        0.7 * a_pk, 0.7 * aw_pk, T2_cand, -v_in_2_mag, np.zeros(N), aero_mag, e_hat, bpsi_1
                    )
                    over_ceil_2 = np.maximum(z_apex_2 + self.beta_z * sig_z2 + z_clearance - z_ceil_min_2, 0.0)
                    two_bounce_pen = (
                        16000.0 * over_ceil_2**2
                        + 9000.0 * over_retreat_2**2
                        + 2.5 * (T2_cand - T_cand) ** 2
                        + 1.0 * (T2_cand - min(self.t_nom, t_hi)) ** 2
                    )

                # 6. Tilt & upward arm strike limits
                over_tilt = np.maximum(req_tilt - tilt_budget, 0.0)
                over_vz_up = np.maximum(vz_arm_req - 0.92, 0.0)

                if self.use_phi and self.use_v3d:
                    t_pref = max(0.48, min(self.t_nom, t_hi) - 0.025 * aero_mag)
                else:
                    t_pref = min(self.t_nom, t_hi)
                t_prev_w = 7.0 if near_low_door else 24.0
                L_imp = (
                    16.0 * (req_tilt**2)
                    + 9.0 * (T_cand - t_pref) ** 2
                    + t_prev_w * (T_cand - self._prev_T) ** 2
                    + 22.0 * (catch_center_err**2)
                    + (45.0 * (sig_x**2 + sig_y**2) if self.use_v3d else 0.0)
                    + 5500.0 * (over_catch_x**2 + over_catch_y**2)
                    + 1200.0 * (over_mid_x**2 + over_mid_y**2)
                    + 6500.0 * (over_v3d_lat**2)
                    + 18000.0 * (over_ceil_1**2)
                    + 4200.0 * (over_retreat_1**2)
                    + 5200.0 * (over_tilt**2)
                    + 1800.0 * (over_vz_up**2)
                    + two_bounce_pen
                )
                total_cost = L_nav + L_imp

            # Track global minimum across iterations
            i_min = int(np.argmin(total_cost))
            if float(total_cost[i_min]) < best_cost:
                best_cost = float(total_cost[i_min])
                best_u_knots = u_cand[i_min].copy()
                best_T = float(T_cand[i_min])
                best_T2 = float(T2_cand[i_min])
                best_state = (
                    float(bx_k[i_min]),
                    float(by_k[i_min]),
                    float(bpsi_k[i_min]),
                    float(bvx_k[i_min]),
                    float(bvy_k[i_min]),
                    float(bwz_k[i_min]),
                    float(bx_1[i_min]),
                    float(by_1[i_min]),
                    float(bpsi_1[i_min]),
                    float(sig_x[i_min]),
                    float(sig_y[i_min]),
                    float(sig_z[i_min]),
                    float(z_apex[i_min]),
                    float(z_ceil_min[i_min]),
                )

            # Annealed Boltzmann-weighted MPPI update
            lam = temps[min(it, len(temps) - 1)]
            c_shift = total_cost - float(total_cost[i_min])
            w_b = np.exp(-np.clip(c_shift / lam, 0.0, 40.0))
            w_b /= max(float(np.sum(w_b)), 1e-12)
            u_mean = np.tensordot(w_b, u_cand, axes=([0], [0]))
            u_var = np.tensordot(w_b, (u_cand - u_mean[None, :, :]) ** 2, axes=([0], [0]))
            u_std = np.maximum(np.sqrt(u_var), np.array([0.025, 0.025, 0.045])[None, :])
            if not self.fixed_T:
                T_mean = float(np.sum(w_b * T_cand))
                T_std = max(math.sqrt(float(np.sum(w_b * (T_cand - T_mean) ** 2))), 0.015)
            if self.two_bounce:
                T2_mean = float(np.sum(w_b * T2_cand))
                T2_std = max(math.sqrt(float(np.sum(w_b * (T2_cand - T2_mean) ** 2))), 0.015)

        # Save warm-start & executed u_0 command
        self._u_mean = best_u_knots.copy()
        self._T_mean = best_T
        self._T2_mean = best_T2
        self._prev_T = best_T

        u_exec = best_u_knots[0].copy()
        if self.max_travel_m is not None:
            r_now = math.hypot(base.x, base.y)
            c0, s0 = math.cos(base.psi), math.sin(base.psi)
            vwx = c0 * u_exec[0] - s0 * u_exec[1]
            vwy = s0 * u_exec[0] + c0 * u_exec[1]
            if r_now >= float(self.max_travel_m) - 0.02 and (base.x * vwx + base.y * vwy) > 0.0:
                u_exec[0] = 0.0
                u_exec[1] = 0.0

        self._u_cmd_prev2 = self._u_cmd_prev1.copy()
        self._u_cmd_prev1 = u_exec.copy()

        (
            bx_k_b,
            by_k_b,
            bpsi_k_b,
            bvx_k_b,
            bvy_k_b,
            bwz_k_b,
            bx_1_b,
            by_1_b,
            bpsi_1_b,
            sx_b,
            sy_b,
            sz_b,
            zapex_b,
            zceil_b,
        ) = best_state

        v_out_body, v_out_hit, p_hit_body, n_body, vz_arm, p_next_w_xy = self._compute_vout_and_ik_targets(
            p_hit_w,
            v_in_w,
            bx_k_b,
            by_k_b,
            bpsi_k_b,
            bvx_k_b,
            bvy_k_b,
            bwz_k_b,
            bx_1_b,
            by_1_b,
            bpsi_1_b,
            base.psi,
            best_T,
            aero_w,
            e_hat,
        )

        return PlanOutput3D(
            u_base_cmd=u_exec,
            target_next_xy=self.nom_xy.copy(),
            target_T_s=best_T,
            v_out_des_body=v_out_body,
            v_out_des_hit_body=v_out_hit,
            p_hit_pred_body=p_hit_body,
            t_hit_s=t_hit,
            v_base_pred_hit=np.array([bvx_k_b, bvy_k_b, bwz_k_b], dtype=np.float64),
            n_nom_body=n_body,
            vz_arm_nom=vz_arm,
            p_next_world_xy=p_next_w_xy,
            sigma_xy_cm=(sx_b * 100.0, sy_b * 100.0),
            sigma_z_cm=sz_b * 100.0,
            z_apex_pred_m=zapex_b,
            z_ceil_min_m=zceil_b,
            target_T2_s=best_T2,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _solve_ball_chasing(
        self,
        t_now: float,
        base: BaseState3D,
        t_hit: float,
        p_hit_w: np.ndarray,
        v_in_w: np.ndarray,
        scenario: CorridorScenarioLike,
        aero_w: np.ndarray,
        e_hat: float,
        t0: float,
    ) -> PlanOutput3D:
        """Unconstrained reactive ball-chasing baseline (ignores corridor tube)."""
        ref = scenario.ref_at(t_now)
        c, s = math.cos(base.psi), math.sin(base.psi)
        u_ref_bx = c * ref.vx_world + s * ref.vy_world
        u_ref_by = -s * ref.vx_world + c * ref.vy_world
        hit_bx = c * (p_hit_w[0] - base.x) + s * (p_hit_w[1] - base.y)
        hit_by = -s * (p_hit_w[0] - base.x) + c * (p_hit_w[1] - base.y)
        err_x = hit_bx - self.nom_xy[0]
        err_y = hit_by - self.nom_xy[1]
        u_exec = self._clip_u(
            np.array([2.6 * err_x + 0.35 * u_ref_bx, 2.6 * err_y + 0.35 * u_ref_by, float(ref.wz)], dtype=np.float64)
        )
        self._u_cmd_prev2 = self._u_cmd_prev1.copy()
        self._u_cmd_prev1 = u_exec.copy()

        t_nodes = np.linspace(0.0, self.horizon_s, self.n_steps + 1)
        u_seq = np.broadcast_to(u_exec[None, None, :], (1, self.n_steps, 3))
        bx, by, bpsi, bvx, bvy, bwz, _, _ = self._rollout_fopdt_batch(base, u_seq, t_nodes[:-1])
        t_k = np.array([min(t_hit, 0.72)])
        t_1 = np.array([min(t_hit + self.t_nom, self.horizon_s)])
        bx_k = float(self._interp_batch(bx, t_nodes, t_k)[0])
        by_k = float(self._interp_batch(by, t_nodes, t_k)[0])
        bpsi_k = float(self._interp_batch(bpsi, t_nodes, t_k)[0])
        bvx_k = float(self._interp_batch(bvx, t_nodes, t_k)[0])
        bvy_k = float(self._interp_batch(bvy, t_nodes, t_k)[0])
        bwz_k = float(self._interp_batch(bwz, t_nodes, t_k)[0])
        bx_1 = float(self._interp_batch(bx, t_nodes, t_1)[0])
        by_1 = float(self._interp_batch(by, t_nodes, t_1)[0])
        bpsi_1 = float(self._interp_batch(bpsi, t_nodes, t_1)[0])

        v_out_body, v_out_hit, p_hit_body, n_body, vz_arm, p_next_w_xy = self._compute_vout_and_ik_targets(
            p_hit_w,
            v_in_w,
            bx_k,
            by_k,
            bpsi_k,
            bvx_k,
            bvy_k,
            bwz_k,
            bx_1,
            by_1,
            bpsi_1,
            base.psi,
            self.t_nom,
            aero_w,
            e_hat,
        )
        return PlanOutput3D(
            u_base_cmd=u_exec,
            target_next_xy=self.nom_xy.copy(),
            target_T_s=self.t_nom,
            v_out_des_body=v_out_body,
            v_out_des_hit_body=v_out_hit,
            p_hit_pred_body=p_hit_body,
            t_hit_s=t_hit,
            v_base_pred_hit=np.array([bvx_k, bvy_k, bwz_k], dtype=np.float64),
            n_nom_body=n_body,
            vz_arm_nom=vz_arm,
            p_next_world_xy=p_next_w_xy,
            sigma_xy_cm=(5.0, 5.0),
            sigma_z_cm=1.5,
            z_apex_pred_m=self.nom_z + self.g * self.t_nom**2 / 8.0,
            z_ceil_min_m=float(scenario_ceiling_at(scenario, np.array([t_now + t_hit + 0.5 * self.t_nom]))[0]),
            target_T2_s=self.t_nom,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
