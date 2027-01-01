"""Unified 1 kHz CPU C-MuJoCo v2 Real-Twin Benchmark & All Paper Upper/Lower Baselines.

Runs full closed-loop evaluation on the Dec-16 ``v2`` real-twin physics stack:
  - ``moz1_pd_1ms_v98.xml`` (V98 +2.5 mm fore-rubber, hollow shell I=2/3 mR^2, 16-seg disk)
  - ``PureNumpyRMPV2`` (``mode=2`` position+velocity feedforward, ``T=1``, ``O=35``,
    ``rmp_output_delay_ticks=[6,6,7,7,10,9,9]``, pure-position PD ``pd_velocity_feedforward=False``)
  - 24-sweep ``CpuSingleArmCbfProjector`` (``rp_limit_deg=18.0`` for RSS 3-DoF)
  - Calibrated 3-DoF base FOPDT + 42.6 ms delay ring + asymmetric accel/brake + wheel slip +
    2.2 Hz chassis sway rotated by ``base_yaw`` + static floor tilt
  - 90.9 Hz held delayed/noisy/dropped/occluded Mocap + delayed/scaled wheel Odom
  - Optional Phase 3 high-fidelity OOD aerodynamics: relative-airspeed quadratic drag,
    3D Magnus spin force, sinusoidal time-varying wind gusts, and high-centripetal maneuvers.

Supports strictly paired seeds across ALL upper baselines (``ViabPlan3DoF`` modes) and ALL
lower baselines (``histrl``, ``dr_rl``, ``ik``, ``ik_rls_deploy``, ``ik_rls_oracle``), plus
Wilson 95% CI, exact paired McNemar/sign tests, Holm-Bonferroni correction, and 5-D ID metrics.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time
from typing import Any

import mujoco as mj
import numpy as np

from pingpong_controller.control.recovered_rmp_numpy import PureNumpyRMPV2, body_tilt_quat
from pingpong_controller.deployment.d455_ball_tracker import (
    BallTrackerState,
    init_ball_tracker_np,
    step_ball_tracker_np,
)
from pingpong_controller.deployment.mobile_straight_numpy_runtime import (
    CpuSingleArmCbfProjector,
    MobileStraightNumpyPolicy,
    compute_explicit_ball_features_np,
)
from pingpong_controller.simulation.d455_camera_model import (
    D455CameraConfig,
    LEGACY_T_WORLD_IR1,
    SCHEME_A_T_WORLD_IR1,
    compute_head_local_ir1,
    init_mobile_camera_state_np,
    step_mobile_camera_observation_np,
)
from pingpong_controller.simulation.mobile_straight_model import build_mobile_straight_model
from pingpong_controller.tasks.mobile_juggling.coplanner_v2 import (
    SpatiallyConstrainedScenario,
    build_benchmark_scenarios,
)
from pingpong_controller.tasks.mobile_straight_juggling.spec import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    BALL_HIST_FRAMES,
    HIST_FEAT_DIM,
    HIST_LEN,
    HIST_STRIDE,
)
from pingpong_controller.tasks.mobile_straight_juggling.viabplan_3dof import (
    BaseState3D,
    PlanOutput3D,
    ViabPlan3DoF,
    clip_wheel_polytope_batch,
    scenario_ceiling_at,
)
from pingpong_controller.tasks.mobile_straight_juggling.viabplan_line import (
    DecodedPhysics,
    OnlinePhysicsFilter,
)
from pingpong_controller.training.config import Experiment


DEFAULT_RSS_V3_CONFIG = Path("configs/training/versions/mobile_rss_v3.toml")

# Measured monotonic restitution <-> pair_solref[1] table on moz1_pd_1ms_v98.xml (v_in ~= -2.45 m/s)
_DAMP_GRID = np.array([0.114, 0.117, 0.120, 0.130, 0.150, 0.180, 0.210, 0.228086, 0.250, 0.280, 0.310, 0.340], dtype=np.float64)
_REST_GRID = np.array([0.845, 0.815, 0.780, 0.770, 0.754, 0.663, 0.639, 0.601, 0.565, 0.536, 0.494, 0.465], dtype=np.float64)


def damp_for_restitution(e_target: float) -> float:
    """Map target bounce restitution e in [0.48, 0.85] to exact MuJoCo pair_solref[1] on v2 XML."""
    e_c = float(np.clip(e_target, 0.47, 0.85))
    # _REST_GRID is descending; reverse for np.interp
    return float(np.interp(e_c, _REST_GRID[::-1], _DAMP_GRID[::-1]))


def restitution_from_damp(contact_damp: float) -> float:
    """Map MuJoCo pair_solref[1] on v2 XML to measured nominal bounce restitution e."""
    return float(np.interp(float(contact_damp), _DAMP_GRID, _REST_GRID))


# ---------------------------------------------------------------------------
# Perturbation & Episode Result Contracts
# ---------------------------------------------------------------------------


@dataclass
class MismatchV2:
    """Per-episode physical, sensor, actuator, and high-fidelity aero perturbations on v2 real-twin."""

    mount_roll_deg: float = 0.0
    mount_pitch_deg: float = 0.0
    contact_damp: float = 0.228086  # nominal v2 pair_solref[1]
    aero_acc_xy: tuple[float, float] = (0.0, 0.0)
    horizontal_gravity_xy: tuple[float, float] = (0.0, 0.0)
    floor_tilt_deg: tuple[float, float] = (0.0, 0.0)
    sway_scale: float = 1.0
    wheel_slip: float = 0.0
    base_delay_steps: int = 9       # 45 ms ~= 42.6 ms @ 200 Hz
    base_tc_scale: float = 1.0
    pd_scale: float = 1.0           # scales MuJoCo arm actuator kp/kd (e.g. 0.80 for S6)
    rmp_kp_mult: float = 1.0
    rmp_kd_mult: float = 1.0
    arm_lag_steps: int = 0          # additional 5 ms command delay steps (e.g. 2 = 10 ms for S6)
    obs_delay_mean_ms: float = 10.0
    obs_delay_std_ms: float = 2.0
    obs_drop_prob: float = 0.02
    occlude_window_s: tuple[float, float] | None = None
    ball_bias_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mocap_noise_std_m: tuple[float, float, float] = (0.0005, 0.0005, 0.0007)
    odom_scale: float = 1.0
    odom_lag_steps: int = 1
    air_drag: float = 0.0904
    pair_friction: float = 0.132682
    edge_cor_drop: float = 0.0
    # S3 mid-episode shock (t >= shock_time_s)
    shock_time_s: float | None = None
    shock_roll_deg: float = 0.0
    shock_pitch_deg: float = 0.0
    shock_contact_damp: float | None = None
    shock_aero_acc_xy: tuple[float, float] | None = None
    # Phase 3 high-fidelity OOD aerodynamics
    relative_wind_drag: bool = False  # replace constant aero_acc with -m*cd*||v - v_wind||*(v - v_wind)
    magnus_spin_coef: float = 0.0     # F_M = c_M * (omega x (v - v_wind)), typical ping-pong ~1.8e-4 N*s^2/m
    gust_freq_hz: float = 0.0         # time-varying gust a_w(t) = a_w0 * cos(2*pi*f*t)


@dataclass
class EpisodeResultV2:
    scenario: str
    upper_mode: str
    lower_mode: str
    seed: int
    survived: bool
    tube_compliant: bool
    ceiling_compliant: bool
    arrival_ok: bool
    post_hits_ok: bool
    joint_success: bool
    fail_reason: str
    duration_s: float
    total_hits: int
    post_maneuver_hits: int
    base_rmse_cm: float
    max_dev_cm: float
    man_err_cm: float
    man_p95_cm: float
    center_ecc_mm: float
    max_ball_z_m: float
    upper_ms_med: float
    upper_ms_p99: float
    lower_ms_med: float
    lower_ms_p99: float
    v3d_lat_cover_rate: float
    v3d_z_cover_rate: float
    n_v3d_samples: int
    swivel_deg: float = float("nan")
    elbow_z_m: float = float("nan")
    d455_in_fov_pct: float = float("nan")
    d455_cliff_drop_pct: float = float("nan")
    d455_z_cam_min_mm: float = float("nan")
    racket_z_stroke_cm: float = float("nan")
    q_err_j3_p95_deg: float = float("nan")
    ee_vxy_rms_m_s: float = float("nan")
    omega_z_rms_deg_s: float = float("nan")


# ---------------------------------------------------------------------------
# Statistical Analysis Engine
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar / sign test p-value for discordant counts (b, c)."""
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    # Exact sum_{i=0..k} C(n, i) * 2^{-n} * 2
    p = 0.0
    for i in range(k + 1):
        p += math.comb(n, i) * (0.5**n)
    return float(min(1.0, 2.0 * p))


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size between two proportions."""
    p1c = float(np.clip(p1, 0.0, 1.0))
    p2c = float(np.clip(p2, 0.0, 1.0))
    return float(2.0 * (math.asin(math.sqrt(p1c)) - math.asin(math.sqrt(p2c))))


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down family-wise error correction."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, adj)
        out[k] = float(running_max)
    return out


def aggregate_episode_results(results: list[EpisodeResultV2]) -> dict[str, Any]:
    """Aggregate list of EpisodeResultV2 into publication-ready summary dictionary."""
    n = len(results)
    if n == 0:
        return {"n": 0}
    n_joint = sum(1 for r in results if r.joint_success)
    n_surv = sum(1 for r in results if r.survived)
    n_tube = sum(1 for r in results if r.tube_compliant)
    n_ceil = sum(1 for r in results if r.ceiling_compliant)
    ci_joint = wilson_ci(n_joint, n)
    ci_surv = wilson_ci(n_surv, n)

    def _finite(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        return arr[np.isfinite(arr)]

    base_rmse = _finite([r.base_rmse_cm for r in results])
    max_dev = _finite([r.max_dev_cm for r in results])
    man_err = _finite([r.man_err_cm for r in results if r.survived])
    man_p95 = _finite([r.man_p95_cm for r in results if r.survived])
    ecc = _finite([r.center_ecc_mm for r in results if r.total_hits > 0])
    up_ms = _finite([r.upper_ms_med for r in results])
    lo_ms = _finite([r.lower_ms_med for r in results])
    lat_cov = _finite([r.v3d_lat_cover_rate for r in results if r.n_v3d_samples > 0])
    z_cov = _finite([r.v3d_z_cover_rate for r in results if r.n_v3d_samples > 0])
    sw_deg = _finite([r.swivel_deg for r in results])
    el_z = _finite([r.elbow_z_m for r in results])
    fov_pct = _finite([r.d455_in_fov_pct for r in results])
    clf_pct = _finite([r.d455_cliff_drop_pct for r in results])
    zcam_mm = _finite([r.d455_z_cam_min_mm for r in results])
    rz_strk = _finite([r.racket_z_stroke_cm for r in results if r.survived])
    j3_err = _finite([r.q_err_j3_p95_deg for r in results if r.survived])
    vxy_rms = _finite([r.ee_vxy_rms_m_s for r in results if r.survived])
    wz_rms = _finite([r.omega_z_rms_deg_s for r in results if r.survived])

    out_agg = {
        "n": n,
        "joint_cnt": n_joint,
        "joint_success_rate": round(n_joint / n, 4),
        "joint_ci95": [round(ci_joint[0], 4), round(ci_joint[1], 4)],
        "survival_rate": round(n_surv / n, 4),
        "surv_ci95": [round(ci_surv[0], 4), round(ci_surv[1], 4)],
        "tube_compliance_rate": round(n_tube / n, 4),
        "ceiling_compliance_rate": round(n_ceil / n, 4),
        "base_rmse_cm": round(float(np.mean(base_rmse)), 3) if len(base_rmse) else float("nan"),
        "max_dev_cm": round(float(np.mean(max_dev)), 3) if len(max_dev) else float("nan"),
        "man_err_cm": round(float(np.mean(man_err)), 3) if len(man_err) else float("nan"),
        "man_p95_cm": round(float(np.mean(man_p95)), 3) if len(man_p95) else float("nan"),
        "center_ecc_mm": round(float(np.mean(ecc)), 3) if len(ecc) else float("nan"),
        "swivel_deg": round(float(np.mean(sw_deg)), 2) if len(sw_deg) else float("nan"),
        "elbow_z_m": round(float(np.mean(el_z)), 4) if len(el_z) else float("nan"),
        "upper_ms_med": round(float(np.median(up_ms)), 3) if len(up_ms) else 0.0,
        "lower_ms_med": round(float(np.median(lo_ms)), 3) if len(lo_ms) else 0.0,
        "v3d_lat_cover_rate": round(float(np.mean(lat_cov)), 4) if len(lat_cov) else float("nan"),
        "v3d_z_cover_rate": round(float(np.mean(z_cov)), 4) if len(z_cov) else float("nan"),
    }
    if len(fov_pct):
        out_agg["d455_in_fov_pct"] = round(float(np.mean(fov_pct)), 2)
        out_agg["d455_cliff_drop_pct"] = round(float(np.mean(clf_pct)), 3)
        out_agg["d455_z_cam_min_mm"] = round(float(np.min(zcam_mm)), 1)
    if len(rz_strk):
        out_agg["racket_z_stroke_cm"] = round(float(np.mean(rz_strk)), 2)
        out_agg["q_err_j3_p95_deg"] = round(float(np.mean(j3_err)), 2)
        out_agg["ee_vxy_rms_m_s"] = round(float(np.mean(vxy_rms)), 3)
        out_agg["omega_z_rms_deg_s"] = round(float(np.mean(wz_rms)), 1)
    return out_agg


def compute_5d_id_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    z_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute direct linear-head R^2 & MAE (and optional 5-fold ridge CV R^2) for 5-D physics."""
    names = ["mount_roll_deg", "mount_pitch_deg", "aero_acc_x", "aero_acc_y", "dampratio_delta"]
    Yt = np.asarray(y_true, dtype=np.float64)
    Yp = np.asarray(y_pred, dtype=np.float64)
    n_s = len(Yt)
    direct_r2, direct_mae, cv5_r2 = {}, {}, {}
    if n_s < 5:
        return {"n_samples": n_s, "direct_r2": direct_r2, "direct_mae": direct_mae, "cv5_r2": cv5_r2}

    for j, nm in enumerate(names):
        ss_res = float(np.sum((Yt[:, j] - Yp[:, j]) ** 2))
        ss_tot = float(np.sum((Yt[:, j] - np.mean(Yt[:, j])) ** 2))
        direct_r2[nm] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4) if ss_tot > 1e-8 else None
        direct_mae[nm] = round(float(np.mean(np.abs(Yt[:, j] - Yp[:, j]))), 4)

    if z_arr is not None and len(z_arr) == n_s and n_s >= 20:
        X = np.asarray(z_arr, dtype=np.float64)
        preds = np.zeros_like(Yt)
        for fold in range(5):
            vm = (np.arange(n_s) % 5) == fold
            tm = ~vm
            Xtr = np.hstack([X[tm], np.ones((int(np.sum(tm)), 1))])
            Xva = np.hstack([X[vm], np.ones((int(np.sum(vm)), 1))])
            reg = np.eye(Xtr.shape[1])
            reg[-1, -1] = 0.0
            W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Yt[tm])
            preds[vm] = Xva @ W
        for j, nm in enumerate(names):
            ss_res = float(np.sum((Yt[:, j] - preds[:, j]) ** 2))
            ss_tot = float(np.sum((Yt[:, j] - np.mean(Yt[:, j])) ** 2))
            cv5_r2[nm] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4) if ss_tot > 1e-8 else None

    return {"n_samples": n_s, "direct_r2": direct_r2, "direct_mae": direct_mae, "cv5_r2": cv5_r2}


# ---------------------------------------------------------------------------
# Scenario Builders (Table I 6 Corridors, H1 Narrow, High-Sway V_3D, Doorway, Centripetal)
# ---------------------------------------------------------------------------


def build_high_sway_v3d_scenario(ceiling_z_m: float = 1.44, tube_half_width_m: float = 0.10) -> SpatiallyConstrainedScenario:
    """High-sway narrow low-ceiling reversal isolating V_3D (Section V-A H2 ablation)."""
    return SpatiallyConstrainedScenario(
        name="HighSway-Ceiling-Rev",
        kind="narrow_reversal",
        params={"v_cmd": 0.56, "a_cmd": 2.45, "angle_rad": 0.5 * math.pi, "cruise_s": 0.85},
        tube_half_width_m=float(tube_half_width_m),
        ceiling_z_m=float(ceiling_z_m),
        ceiling_window_s=(2.3, 5.8),
    )


def build_narrow_h1_scenarios() -> list[SpatiallyConstrainedScenario]:
    """Four narrow rapid-reversal corridors (d_tube = 8.5-10 cm, up to 0.70 m/s) for H1 knot-split test."""
    return [
        SpatiallyConstrainedScenario(
            name="Narrow-Tight-9cm",
            kind="narrow_reversal",
            params={"v_cmd": 0.64, "a_cmd": 2.50, "angle_rad": 0.5 * math.pi, "cruise_s": 0.80},
            tube_half_width_m=0.09,
        ),
        SpatiallyConstrainedScenario(
            name="Narrow-Double-9.5cm",
            kind="double_reversal",
            params={"v_cmd": 0.60, "a_cmd": 2.50, "angle_rad": 0.5 * math.pi, "cruise_s": 0.70},
            tube_half_width_m=0.095,
        ),
        SpatiallyConstrainedScenario(
            name="Narrow-Sudden-9.5cm",
            kind="unannounced_reversal",
            params={"v_cmd": 0.60, "a_cmd": 2.50, "cruise_s": 0.80},
            tube_half_width_m=0.095,
        ),
        SpatiallyConstrainedScenario(
            name="Narrow-Chicane-8.5cm",
            kind="chicane_sprint",
            params={"v_fwd": 0.48, "lat_amp_m": 0.42, "yaw_amp_rad": 1.10, "maneuver_s": 4.4},
            tube_half_width_m=0.085,
        ),
    ]


def build_doorway_scenario(
    ceiling_z_m: float = 1.425,
    tube_half_width_m: float = 0.14,
    ceiling_window_s: tuple[float, float] = (2.6, 5.8),
) -> SpatiallyConstrainedScenario:
    """Configurable low-doorway slalom scenario for high-restitution One-Bounce vs Two-Bounce phase diagram."""
    return SpatiallyConstrainedScenario(
        name=f"Doorway-z{ceiling_z_m:.3f}",
        kind="obstacle_slalom",
        params={"v_fwd": 0.46, "lat_amp_m": 0.44, "yaw_amp_rad": 1.05, "maneuver_s": 4.6},
        tube_half_width_m=float(tube_half_width_m),
        ceiling_z_m=float(ceiling_z_m),
        ceiling_window_s=ceiling_window_s,
    )


class CentripetalOrbitScenario:
    """Continuous high-centripetal circular/curved turn scenario sweeping |w_z| * ||v_b|| for Phase 3 OOD."""

    def __init__(
        self,
        v_tan: float = 0.50,
        w_z: float = 1.10,
        maneuver_s: float = 4.6,
        t_pre: float = 2.0,
        settle_after_s: float = 2.6,
        tube_half_width_m: float = 0.15,
    ) -> None:
        self.name = f"Centripetal-v{v_tan:.2f}-w{w_z:.2f}"
        self.kind = "centripetal_orbit"
        self.tube_half_width_m = float(tube_half_width_m)
        self.ceiling_z_m = 2.25
        self.ceiling_window_s = None
        self.pre_juggle_s = float(t_pre)
        self.settle_after_s = float(settle_after_s)
        self.maneuver_end_s = float(t_pre + maneuver_s)
        self.total_duration_s = float(self.maneuver_end_s + settle_after_s)
        self.causal_events = [t_pre]

        dt = 0.005
        self._t = np.arange(0.0, self.total_duration_s + 1e-9, dt)
        tau = np.clip((self._t - t_pre) / maneuver_s, 0.0, 1.0)
        env = np.where((self._t >= t_pre) & (self._t <= self.maneuver_end_s), np.sin(math.pi * tau) ** 2, 0.0)
        # Body forward speed v_tan * env and yaw rate w_z * env -> centripetal accel = |w_z * v_tan| * env^2!
        # Clip cleanly inside 4-wheel polytope
        u_raw = np.stack([v_tan * env, np.zeros_like(env), w_z * env], axis=-1)
        u_clip = clip_wheel_polytope_batch(u_raw)
        self._wz = u_clip[:, 2]
        self._psi = np.zeros_like(self._t)
        self._vx_w = np.zeros_like(self._t)
        self._vy_w = np.zeros_like(self._t)
        self._x = np.zeros_like(self._t)
        self._y = np.zeros_like(self._t)
        for i in range(1, len(self._t)):
            self._psi[i] = self._psi[i - 1] + 0.5 * (self._wz[i - 1] + self._wz[i]) * dt
            vb = u_clip[i, 0]
            self._vx_w[i] = math.cos(self._psi[i]) * vb
            self._vy_w[i] = math.sin(self._psi[i]) * vb
            self._x[i] = self._x[i - 1] + 0.5 * (self._vx_w[i - 1] + self._vx_w[i]) * dt
            self._y[i] = self._y[i - 1] + 0.5 * (self._vy_w[i - 1] + self._vy_w[i]) * dt

    def ref_at(self, t: float):
        from pingpong_controller.tasks.mobile_juggling.coplanner_v2 import BaseRefPoint

        tc = max(0.0, min(self.total_duration_s, float(t)))
        return BaseRefPoint(
            x=float(np.interp(tc, self._t, self._x)),
            y=float(np.interp(tc, self._t, self._y)),
            psi=float(np.interp(tc, self._t, self._psi)),
            vx_world=float(np.interp(tc, self._t, self._vx_w)),
            vy_world=float(np.interp(tc, self._t, self._vy_w)),
            wz=float(np.interp(tc, self._t, self._wz)),
        )

    def causal_ref_trajectory(self, t_now: float, t_grid: np.ndarray):
        del t_now
        tq = np.clip(t_grid, 0.0, self.total_duration_s)
        return (
            np.interp(tq, self._t, self._x),
            np.interp(tq, self._t, self._y),
            np.interp(tq, self._t, self._psi),
            np.interp(tq, self._t, self._vx_w),
            np.interp(tq, self._t, self._vy_w),
            np.interp(tq, self._t, self._wz),
        )


# ---------------------------------------------------------------------------
# Unified v2 Real-Twin 7-DoF Analytical IK & IK-RLS Lower Baselines
# ---------------------------------------------------------------------------


class V2TwinIKController:
    """7-DoF analytical DLS IK + optional RLS (Deployable vision-triggered or Oracle contact-triggered) on v2 XML.

    Uses the EXACT same base-frame kinematics, 24-sweep CBF projector, and 1 kHz PureNumpyRMPV2
    as HistRL and DR-RL so lower-level comparisons have zero actuator or physics mismatch.
    """

    def __init__(
        self,
        cbf_projector: CpuSingleArmCbfProjector,
        q_prep: np.ndarray,
        vmax: np.ndarray,
        nom_site_pos: np.ndarray,
        *,
        mode: str = "ik",  # "ik" | "ik_rls_deploy" | "ik_rls_oracle"
        dt: float = 0.005,
        e_nom: float = 0.678,
        alpha_t: float = 0.21,
    ) -> None:
        self.cbf = cbf_projector
        self.q_prep = np.asarray(q_prep, dtype=np.float64)
        self.vmax = np.asarray(vmax, dtype=np.float64)
        self.nom_pos = np.asarray(nom_site_pos, dtype=np.float64)
        self.mode = str(mode)
        self.dt = float(dt)
        self.e_nom = float(e_nom)
        self.alpha_t = float(alpha_t)
        self.reset()

    def reset(self) -> None:
        self.q_ref = self.q_prep.copy()
        self.rls_theta = np.zeros(3, dtype=np.float64)  # [dn_x (rad), dn_y (rad), de]
        self.rls_P = np.diag([0.08, 0.08, 0.08])
        self._last_strike_info: dict[str, Any] | None = None
        self._saw_downward = False
        self._last_reb_t = -10.0
        self._strike_vz_cmd = 0.0

    @property
    def ik_tilt_hat_deg(self) -> tuple[float, float]:
        # Estimated physical mount tilt in degrees (mount_roll ~ +dn_x, mount_pitch ~ +dn_y)
        return (math.degrees(float(self.rls_theta[0])), math.degrees(float(self.rls_theta[1])))

    def observe_rebound_rls(
        self,
        *,
        v_in_rel_b: np.ndarray,
        v_out_rel_b: np.ndarray,
        n_cmd_b: np.ndarray,
        vz_arm_hit: float,
    ) -> None:
        """Update 3-state RLS [dn_x, dn_y, de] from bounce velocity residual (Proposition 2 benchmark)."""
        if self.mode == "ik":
            return
        imp_z = max((1.0 + self.e_nom) * (vz_arm_hit - float(v_in_rel_b[2])), 1.2)
        # Nominal predicted post-impact velocity for commanded paddle normal n_cmd_b
        v_pred_x = (1.0 - self.alpha_t) * float(v_in_rel_b[0]) + imp_z * float(n_cmd_b[0])
        v_pred_y = (1.0 - self.alpha_t) * float(v_in_rel_b[1]) + imp_z * float(n_cmd_b[1])
        v_pred_z = (1.0 + self.e_nom) * vz_arm_hit - self.e_nom * float(v_in_rel_b[2])
        y_res = np.array(
            [
                float(v_out_rel_b[0]) - v_pred_x,
                float(v_out_rel_b[1]) - v_pred_y,
                float(v_out_rel_b[2]) - v_pred_z,
            ],
            dtype=np.float64,
        )
        # Regressor H mapping [dn_x, dn_y, de] -> delta v_out_rel_b
        # Note: mount_roll rotates normal toward +X (dn_x), mount_pitch rotates normal toward -Y (-dn_y)
        H = np.array(
            [
                [imp_z, 0.0, 0.0],
                [0.0, -imp_z, 0.0],
                [0.0, 0.0, vz_arm_hit - float(v_in_rel_b[2])],
            ],
            dtype=np.float64,
        )
        lam = 0.85
        R_meas = np.diag([0.04, 0.04, 0.04])
        S = H @ self.rls_P @ H.T + R_meas
        K = self.rls_P @ H.T @ np.linalg.inv(S)
        self.rls_theta = self.rls_theta + K @ (y_res - H @ self.rls_theta)
        self.rls_theta[0] = float(np.clip(self.rls_theta[0], -math.radians(9.0), math.radians(9.0)))
        self.rls_theta[1] = float(np.clip(self.rls_theta[1], -math.radians(9.0), math.radians(9.0)))
        self.rls_theta[2] = float(np.clip(self.rls_theta[2], -0.25, 0.25))
        self.rls_P = (np.eye(3) - K @ H) @ self.rls_P / lam

    def step_200hz(
        self,
        *,
        now_s: float,
        q_meas: np.ndarray,
        p_ball_obs_b: np.ndarray,
        v_ball_obs_rel_b: np.ndarray,
        plan: PlanOutput3D,
        oracle_rebound: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute one 200 Hz (q_ref_next, qd_ref_cmd) via damped-least-squares 7-DoF IK + CBF."""
        # 1. Trigger RLS update
        if self.mode == "ik_rls_oracle" and oracle_rebound is not None:
            v_in_o, v_out_o, vz_arm_o = oracle_rebound
            n_last = self._last_strike_info["n_cmd"] if self._last_strike_info else np.array([0.0, 0.0, 1.0])
            self.observe_rebound_rls(v_in_rel_b=v_in_o, v_out_rel_b=v_out_o, n_cmd_b=n_last, vz_arm_hit=vz_arm_o)
        elif self.mode == "ik_rls_deploy":
            vz = float(v_ball_obs_rel_b[2])
            if vz < -0.60:
                self._saw_downward = True
            elif (
                self._saw_downward
                and vz > 0.85
                and (now_s - self._last_reb_t) > 0.22
                and self._last_strike_info is not None
            ):
                self._saw_downward = False
                self._last_reb_t = float(now_s)
                self.observe_rebound_rls(
                    v_in_rel_b=self._last_strike_info["v_in"],
                    v_out_rel_b=v_ball_obs_rel_b.copy(),
                    n_cmd_b=self._last_strike_info["n_cmd"],
                    vz_arm_hit=float(self._last_strike_info["vz_arm"]),
                )

        # 2. Target paddle pose & strike profile in base frame
        kin = self.cbf._kinematics(self.q_ref)
        p_cur = kin.position_m
        n_cur = kin.normal

        p_hit = plan.p_hit_pred_body.copy()
        p_hit[0] = float(np.clip(p_hit[0], self.nom_pos[0] - 0.16, self.nom_pos[0] + 0.16))
        p_hit[1] = float(np.clip(p_hit[1], self.nom_pos[1] - 0.12, self.nom_pos[1] + 0.12))
        t_hit = float(plan.t_hit_s)

        # Compensate estimated paddle tilt & restitution from RLS
        n_des = plan.n_nom_body.copy()
        e_est = float(np.clip(self.e_nom + self.rls_theta[2], 0.48, 0.86))
        if self.mode != "ik":
            n_des[0] -= float(self.rls_theta[0])
            n_des[1] += float(self.rls_theta[1])
            n_des[2] = max(float(n_des[2]), 0.90)
            n_des /= max(float(np.linalg.norm(n_des)), 1e-9)

        vz_in_pred = min(float(v_ball_obs_rel_b[2]) - 9.81 * max(t_hit, 0.0), -1.0)
        vz_out_des = float(plan.v_out_des_hit_body[2])
        vz_arm_des = float(np.clip((vz_out_des + e_est * vz_in_pred) / (1.0 + e_est), -0.32, 0.95))

        # Mirror-strike Z trajectory (smoothly lowers before impact then rises at vz_arm_des through impact)
        z_nom = float(self.nom_pos[2])
        if v_ball_obs_rel_b[2] < 0.0 and t_hit <= 0.14:
            # Terminal upward/downward strike phase
            z_des = z_nom - vz_arm_des * max(t_hit - 0.012, 0.0)
            vz_ff = vz_arm_des
            if t_hit <= 0.045:
                self._last_strike_info = {
                    "v_in": np.array([v_ball_obs_rel_b[0], v_ball_obs_rel_b[1], vz_in_pred], dtype=np.float64),
                    "n_cmd": n_des.copy(),
                    "vz_arm": vz_arm_des,
                }
        elif t_hit <= 0.30:
            # Pre-load below nominal height proportional to desired upward strike speed
            z_des = z_nom - max(0.0, vz_arm_des) * 0.075
            vz_ff = 0.0
        else:
            z_des = z_nom - 0.015
            vz_ff = 0.0
        z_des = float(np.clip(z_des, z_nom - 0.06, z_nom + 0.09))

        # Track predicted intercept XY smoothly (blending toward current ball XY when imminent)
        alpha_xy = 0.35 if t_hit < 0.08 else 0.0
        p_des = np.array(
            [
                (1.0 - alpha_xy) * p_hit[0] + alpha_xy * float(np.clip(p_ball_obs_b[0], self.nom_pos[0] - 0.16, self.nom_pos[0] + 0.16)),
                (1.0 - alpha_xy) * p_hit[1] + alpha_xy * float(np.clip(p_ball_obs_b[1], self.nom_pos[1] - 0.12, self.nom_pos[1] + 0.12)),
                z_des,
            ],
            dtype=np.float64,
        )

        # 3. 5-DoF Cartesian task velocity (3D position + 2D paddle normal) + nullspace posture damping
        v_pos = np.array([18.0 * (p_des[0] - p_cur[0]), 18.0 * (p_des[1] - p_cur[1]), 16.0 * (p_des[2] - p_cur[2]) + vz_ff], dtype=np.float64)
        v_pos = np.clip(v_pos, -1.6, 1.6)
        # Orientation error axis = n_cur x n_des
        ori_err = np.cross(n_cur, n_des)
        w_des = np.clip(16.0 * ori_err[:2], -4.0, 4.0)

        J_task = np.vstack([kin.translation_jacobian, kin.angular_jacobian[:2, :]])  # (5, 7)
        x_dot = np.concatenate([v_pos, w_des])
        lam_dls = 0.035
        JJt = J_task @ J_task.T + (lam_dls**2) * np.eye(5)
        J_pinv = J_task.T @ np.linalg.inv(JJt)
        q_null = 2.0 * (self.q_prep - self.q_ref)
        qd_raw = J_pinv @ x_dot + (np.eye(7) - J_pinv @ J_task) @ q_null
        action_norm = np.clip(qd_raw / self.vmax, -1.0, 1.0).astype(np.float32)

        # 4. Apply EXACT SAME 24-sweep CBF projection as HistRL / DR-RL
        q_prev = self.q_ref.copy()
        q_next, _, _ = self.cbf(self.q_ref.astype(np.float32), np.asarray(q_meas, dtype=np.float32), action_norm)
        self.q_ref = q_next.astype(np.float64)
        qd_cmd = (self.q_ref - q_prev) / self.dt
        return self.q_ref.copy(), qd_cmd


# ---------------------------------------------------------------------------
# Cached Process-Local Model Loader (fast multiprocessing on 24 cores!)
# ---------------------------------------------------------------------------

_WORKER_CACHE: dict[str, Any] = {}


def _get_cached_v2_assets(config_path: str) -> tuple[mj.MjModel, dict[str, Any], dict[str, Any]]:
    if config_path not in _WORKER_CACHE:
        exp = Experiment.load(Path(config_path))
        settings = exp.training
        model, ids = build_mobile_straight_model(Path(exp.xml), settings)
        _WORKER_CACHE[config_path] = (model, ids, settings)
    return _WORKER_CACHE[config_path]


def _get_cached_policy(ckpt_path: str) -> MobileStraightNumpyPolicy:
    key = f"pol::{ckpt_path}"
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = MobileStraightNumpyPolicy.from_checkpoint(Path(ckpt_path))
    return _WORKER_CACHE[key]


# ---------------------------------------------------------------------------
# Unified 1 kHz CPU C-MuJoCo v2 Real-Twin Closed-Loop Episode Runner
# ---------------------------------------------------------------------------


def run_episode_v2_twin(
    scenario: Any,
    upper_mode: str,
    lower_mode: str,
    seed: int,
    *,
    mismatch: MismatchV2 | None = None,
    ckpt_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_RSS_V3_CONFIG,
    w_trk: float = 1.0,
    alpha_lat: float = 0.05,
    alpha_z: float = 0.025,
    compensate_vout_phys: bool = False,
    two_bounce: bool | None = None,
    v_speed_cap: float | None = None,
    max_travel_m: float | None = None,
    start_mode: str = "airborne",  # "airborne" (shared w/ IK) | "way_b" (autonomous launch -> handover)
    calm_wayb_launch: bool = False,
    rp_limit_deg: float = 18.0,
    sensor_mode: str = "mocap",  # "mocap" | "d455_90hz_33deg" | "d455_90hz_40deg" | "d455_60hz_33deg" | "d455_60hz_40deg"
    d455_dr_scale: float = 1.0,
    d455_pipe_latency_range_s: tuple[float, float] | None = None,
    record_extra: bool = False,
    record_trace: bool = False,
) -> tuple[EpisodeResultV2, dict[str, Any]]:
    """Run one 1 kHz CPU C-MuJoCo episode on the unified Dec-16 v2 real-twin."""
    mm = mismatch or MismatchV2()
    rng = np.random.default_rng(int(seed) * 1009 + 17)

    base_model, ids, settings = _get_cached_v2_assets(str(config_path))
    # Shallow-clone cached MjModel (native C mj_copyModel) to safely apply per-episode perturbations
    import copy

    model = copy.copy(base_model)
    d = mj.MjData(model)

    c = settings["control"]
    b = settings["base"]
    p = settings["physics"]
    t_cfg = settings["task"]

    sim_dt = float(p["dt"])       # 0.001 s
    dt = float(c["dt"])           # 0.005 s (200 Hz)
    microsteps = round(dt / sim_dt)
    g = float(p["gravity"])
    ball_mass = float(p["ball_mass"])
    ball_r = float(p["ball_radius"])
    racket_r = float(p["racket_radius"])
    racket_ht = float(p["racket_half_thickness"])
    nom_damp = float(p["pair_solref"][1])

    base_q = np.asarray(ids["base_q"], dtype=np.int32)
    base_act = np.asarray(ids["base_act"], dtype=np.int32)
    arm_q = np.asarray(ids["arm_q"], dtype=np.int32)
    arm_dq = np.asarray(ids["arm_dq"], dtype=np.int32)
    arm_jids = np.asarray(ids["arm_jids"], dtype=np.int32)
    arm_act = np.asarray(ids["arm_act"], dtype=np.int32)
    ee_site = int(ids["ee_site"])
    racket_gid = int(ids["racket_geom"])
    ball_body = int(ids["ball_body"])
    ball_gid = int(ids["ball_geom"])
    ball_q = int(ids["ball_q"])
    ball_dq = int(ids["ball_dq"])
    pair_id = int(ids["pair_id"])

    q_prep = np.asarray(t_cfg["right_prepare_rad"], dtype=np.float64)
    qmin = np.asarray(model.jnt_range[arm_jids, 0] + float(c["joint_margin_rad"]), dtype=np.float64)
    qmax = np.asarray(model.jnt_range[arm_jids, 1] - float(c["joint_margin_rad"]), dtype=np.float64)
    vmax = np.deg2rad(np.asarray(c["vmax_degrees"], dtype=np.float64))
    amax = np.deg2rad(np.asarray(c["amax_degrees"], dtype=np.float64))
    nom_site_pos = np.asarray(ids["nom_site_pos"], dtype=np.float64)
    nom_geom_quat = np.asarray(ids["racket_geom_quat_nom"], dtype=np.float64)
    nom_body_mat = np.asarray(ids["nom_racket_body_mat"], dtype=np.float64)
    sh_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right02"))
    el_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right04"))
    wr_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right07"))

    # Preload RL policy first so policy-specific safety bounds (e.g., arm_j3_max_deg) apply consistently to RMP & CBF
    is_rl = lower_mode in ("histrl", "dr_rl")
    policy: MobileStraightNumpyPolicy | None = None
    if is_rl:
        if ckpt_path is None:
            raise ValueError(f"lower_mode={lower_mode!r} requires ckpt_path")
        policy = _get_cached_policy(str(ckpt_path))
        policy._cached_z = np.zeros(16, dtype=np.float32)
    j3_cap = policy.arm_j3_max_deg if (policy is not None and policy.arm_j3_max_deg is not None) else c.get("arm_j3_max_deg", None)
    if j3_cap is not None:
        qmax[2] = min(float(qmax[2]), math.radians(float(j3_cap)))

    # Apply initial physical perturbations to cloned MuJoCo model
    cur_roll_rad = math.radians(mm.mount_roll_deg)
    cur_pitch_rad = math.radians(mm.mount_pitch_deg)
    cur_damp = float(mm.contact_damp)
    cur_aero_w = np.array(mm.aero_acc_xy, dtype=np.float64)
    floor_tilt = np.array([math.radians(mm.floor_tilt_deg[0]), math.radians(mm.floor_tilt_deg[1])], dtype=np.float64)

    defer_disturb = bool(calm_wayb_launch and start_mode == "way_b")
    disturb_activated = not defer_disturb
    if disturb_activated:
        model.geom_quat[racket_gid] = body_tilt_quat(nom_geom_quat, nom_body_mat, cur_roll_rad, cur_pitch_rad)
        model.pair_solref[pair_id, 1] = cur_damp
        model.pair_friction[pair_id, :2] = float(mm.pair_friction)
        model.opt.gravity[:] = np.array([mm.horizontal_gravity_xy[0], mm.horizontal_gravity_xy[1], -g], dtype=np.float64)
    else:
        model.geom_quat[racket_gid] = nom_geom_quat.copy()
        model.pair_solref[pair_id, 1] = nom_damp
        model.opt.gravity[:] = np.array([0.0, 0.0, -g], dtype=np.float64)
    if abs(mm.pd_scale - 1.0) > 1e-6:
        model.actuator_gainprm[arm_act, 0] *= float(mm.pd_scale)
        model.actuator_biasprm[arm_act, 1] *= float(mm.pd_scale)
        model.actuator_biasprm[arm_act, 2] *= float(mm.pd_scale)

    # Initialize MuJoCo state
    d.qpos[base_q] = np.array([0.0, 0.0, floor_tilt[0], floor_tilt[1], 0.0], dtype=np.float64)
    d.qpos[arm_q] = q_prep
    d.ctrl[base_act] = d.qpos[base_q]
    d.ctrl[arm_act] = q_prep
    mj.mj_forward(model, d)

    if start_mode == "way_b":
        p_geom = d.geom_xpos[racket_gid].copy()
        n_geom = d.site_xmat[ee_site].reshape(3, 3)[:, 2].copy()
        d.qpos[ball_q : ball_q + 3] = p_geom + n_geom * (racket_ht + ball_r + 0.0004)
        d.qvel[ball_dq : ball_dq + 3] = 0.0
    else:
        # Clean airborne drop matching stationary apex ~1.41 m with tiny seed jitter (<= 4 mm)
        jxy = rng.uniform(-0.004, 0.004, size=2)
        d.qpos[ball_q : ball_q + 3] = np.array(
            [nom_site_pos[0] + jxy[0], nom_site_pos[1] + jxy[1], nom_site_pos[2] + 0.38], dtype=np.float64
        )
        d.qvel[ball_dq : ball_dq + 3] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    d.qpos[ball_q + 3 : ball_q + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mj.mj_forward(model, d)

    # Initialize 1 kHz PureNumpyRMPV2 (mode=2 pos+vel) + output delay ring
    rmp = PureNumpyRMPV2(
        q_prep, qmin, qmax, vmax, amax, c, kp_mult=mm.rmp_kp_mult, kd_mult=mm.rmp_kd_mult
    )
    out_delays = np.asarray(c["rmp_output_delay_ticks"], dtype=np.int32)
    ring_len = int(np.max(out_delays)) + 1
    q_delay_ring = np.tile(q_prep[None, :], (ring_len, 1))
    qd_delay_ring = np.zeros((ring_len, ACT_DIM), dtype=np.float64)
    delay_tick = 0
    pd_vff_enabled = bool(c.get("pd_velocity_feedforward", False))
    pd_vel_scale = np.asarray(c["pd_kd"], dtype=np.float64) / np.maximum(np.asarray(c["pd_kp"], dtype=np.float64), 1e-6)
    ctrl_lo = model.actuator_ctrlrange[arm_act, 0].copy()
    ctrl_hi = model.actuator_ctrlrange[arm_act, 1].copy()

    # Optional extra arm lag FIFO (e.g. S6 10 ms = 2 ticks)
    arm_lag = max(0, int(mm.arm_lag_steps))
    arm_cmd_fifo: list[tuple[np.ndarray, np.ndarray]] = [(q_prep.copy(), np.zeros(ACT_DIM, dtype=np.float64))] * (arm_lag + 1)

    # Initialize 24-sweep CBF projector (shared across ALL lower controllers!)
    cbf = CpuSingleArmCbfProjector(base_model, ids, settings, rp_limit_deg=rp_limit_deg, arm_j3_max_deg=j3_cap)

    # Initialize upper planner (50 Hz) + online physics filter
    planner = ViabPlan3DoF(
        mode=upper_mode,
        settings=settings,
        nom_xy=nom_site_pos[:2],
        nom_z=float(nom_site_pos[2]),
        w_trk=w_trk,
        alpha_lat=alpha_lat,
        alpha_z=alpha_z,
        compensate_vout_phys=compensate_vout_phys,
        two_bounce=two_bounce,
        v_speed_cap=v_speed_cap,
        max_travel_m=max_travel_m,
        seed=int(seed),
    )
    phys_filter = OnlinePhysicsFilter()

    # Initialize analytical IK lower controller if needed
    ik_ctrl: V2TwinIKController | None = None
    if not is_rl:
        ik_ctrl = V2TwinIKController(cbf, q_prep, vmax, nom_site_pos, mode=lower_mode, dt=dt)

    # Base kinematics, 42.6 ms pure-delay ring, 2.2 Hz sway, & 90.9 Hz Mocap/Odom sensor rings
    bx, by, bpsi = 0.0, 0.0, 0.0
    bvx, bvy, bwz = 0.0, 0.0, 0.0
    sway_ang = np.zeros(2, dtype=np.float64)
    sway_vel = np.zeros(2, dtype=np.float64)
    base_cmd_ring = np.zeros((14, 3), dtype=np.float64)
    odom_vel_ring = np.zeros((8, 3), dtype=np.float64)

    p_b0 = d.qpos[ball_q : ball_q + 3].copy()
    v_b0 = d.qvel[ball_dq : ball_dq + 3].copy()
    head_body = int(ids.get("head_body", ids["base_body"]))
    use_d455_sensor = str(sensor_mode).startswith("d455_")
    use_ball_tracker = bool(
        (policy is not None and getattr(policy, "use_ball_tracker", False))
        or t_cfg.get("d455_ball_tracker_enabled", False)
    )
    tracker_smooth = bool(
        (policy is not None and getattr(policy, "tracker_smooth", False))
        or t_cfg.get("d455_tracker_smooth", False)
    )
    raw_tmode = t_cfg.get("d455_tracker_mode", None)
    tracker_mode = (
        str(raw_tmode).strip().lower()
        if (raw_tmode is not None and str(raw_tmode).strip())
        else (
            str(getattr(policy, "tracker_mode", ""))
            if (policy is not None and getattr(policy, "tracker_mode", ""))
            else ("smooth" if tracker_smooth else "default")
        )
    )
    apex_band_cfg = t_cfg.get("apex_band_m", [1.36, 1.54])
    wb_apex_lo = min(1.24, float(apex_band_cfg[0]) - 0.03)
    wb_apex_hi = max(1.68, float(apex_band_cfg[1]) + 0.15)
    tracker_rest_z_max = float(ids["placed_ball_pos"][2]) + 0.025
    d455_cfg: D455CameraConfig | None = None
    d455_cam_state = None
    if use_d455_sensor:
        sm = str(sensor_mode)
        cam_hz = 60.0 if "60hz" in sm else 90.0
        T_base_ir1 = LEGACY_T_WORLD_IR1 if "40deg" in sm else SCHEME_A_T_WORLD_IR1
        r_h, p_h = compute_head_local_ir1(T_base_ir1, ids["head_pos_nom"], ids["head_mat_nom"])
        pipe_rng = (
            (float(d455_pipe_latency_range_s[0]), float(d455_pipe_latency_range_s[1]))
            if d455_pipe_latency_range_s is not None
            else (0.008, 0.020)
        )
        d455_cfg = D455CameraConfig(obs_hz=cam_hz, control_dt_s=dt, pipe_latency_range_s=pipe_rng)
        d455_cam_state = init_mobile_camera_state_np(
            rng,
            p_b0,
            v_b0,
            d.xpos[head_body],
            d.xmat[head_body].reshape(3, 3),
            np.array([bx, by, bpsi], dtype=np.float32),
            T_base_ir1,
            r_h,
            p_h,
            d455_cfg,
            dr_scale=float(d455_dr_scale),
            obs_hz_override=cam_hz,
        )
        p_init_obs = d455_cam_state.last_valid_pos.astype(np.float32)
        age_init_obs = float(d455_cam_state.last_valid_age_s)
    else:
        p_init_obs = p_b0.astype(np.float32)
        age_init_obs = 0.0

    ball_hist_w = np.tile(p_init_obs[None, :], (BALL_HIST_FRAMES, 1)).astype(np.float32)
    age_hist = np.full(BALL_HIST_FRAMES, age_init_obs, dtype=np.float32)
    ball_tracker: BallTrackerState | None = None
    if use_ball_tracker:
        ball_tracker = init_ball_tracker_np(ball_hist_w, age_hist)
        ball_hist_w = np.tile(ball_tracker.p_hat[None, :], (BALL_HIST_FRAMES, 1)).astype(np.float32)
        age_hist = np.zeros(BALL_HIST_FRAMES, dtype=np.float32)
    mocap_ring = np.tile(np.array([p_b0[0], p_b0[1], p_b0[2], 0.0], dtype=np.float64)[None, :], (16, 1))
    mocap_phase = 0.0
    last_mocap_ts = 0.0
    hist_buf = np.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=np.float32)
    last_hist_ball_b = ball_hist_w[0].astype(np.float32)
    last_valid_v_ball_w = np.zeros(3, dtype=np.float64)

    q_ref = q_prep.astype(np.float32)
    prev_action = np.zeros(ACT_DIM, dtype=np.float32)
    decoded_phys = DecodedPhysics()
    filtered_phys = phys_filter.state

    # Way-B / airborne stationary settle phase tracking:
    # For airborne RL starts, use stationary phase=0 during initial settle (scen_t < 1.25 s, ~2-3 clean bounces)
    # so the 1.6 s TCN hist_buf fills with real bounce dynamics before enabling mobile phase=1!
    wayb_phase = 0 if (start_mode == "way_b" or is_rl) else 1
    wayb_stable_streak = 0
    wayb_flight_id = 0 if start_mode == "way_b" else 3
    wayb_maneuver_offset_s = 0.0
    startup_apex_sched = list(t_cfg.get("startup_apex_schedule_m", [1.14, 1.249, 1.40, 1.425]))
    airborne_rl_warmup_s = 1.45 if (start_mode != "way_b" and is_rl) else 0.0

    # Contact & evaluation accumulators
    in_contact = start_mode == "way_b"
    contact_ecc = 0.10
    flight_active = start_mode != "way_b"
    flight_apex_z = float(p_b0[2])
    flight_ticks = 0
    total_hits = 0
    post_maneuver_hits = 0
    last_hit_step = 0
    contact_hold_steps = 0
    v_in_contact_rel = np.zeros(3, dtype=np.float64)
    vz_arm_contact = 0.0

    # Metrics collectors
    base_errs_sq: list[float] = []
    max_dev_m = 0.0
    tube_compliant = True
    ceiling_compliant = True
    max_ball_z_m = float(p_b0[2])
    man_land_errs_m: list[float] = []
    center_eccs_m: list[float] = []
    swivel_degs: list[float] = []
    elbow_zs: list[float] = []
    racket_zs: list[float] = []
    q_err_j3_degs: list[float] = []
    ee_vxy_sqs: list[float] = []
    omega_z_sqs: list[float] = []
    d455_fov_hits = 0
    d455_cliff_drops = 0
    d455_steps = 0
    d455_z_cam_min = 9.9
    prev_pad_b_morph: np.ndarray | None = None
    prev_R_pad_b_morph: np.ndarray | None = None
    upper_ms_list: list[float] = []
    lower_ms_list: list[float] = []

    # V_3D empirical coverage tracking (compares predicted next landing & apex vs realized next hit!)
    pending_v3d_check: dict[str, float] | None = None
    v3d_lat_ok = 0
    v3d_z_ok = 0
    v3d_n = 0

    # 5-D ID tracking (after 1.8 s warm-up)
    z_samples: list[np.ndarray] = []
    phys_hat_samples: list[np.ndarray] = []
    true_phys_samples: list[np.ndarray] = []
    trace_rows: list[dict[str, Any]] = []

    # Default initial plan
    last_plan = PlanOutput3D(
        u_base_cmd=np.zeros(3, dtype=np.float64),
        target_next_xy=nom_site_pos[:2].copy(),
        target_T_s=0.52,
        v_out_des_body=np.array([0.0, 0.0, 2.55], dtype=np.float64),
        v_out_des_hit_body=np.array([0.0, 0.0, 2.55], dtype=np.float64),
        p_hit_pred_body=nom_site_pos.copy(),
        t_hit_s=0.25,
        v_base_pred_hit=np.zeros(3, dtype=np.float64),
        n_nom_body=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        vz_arm_nom=0.25,
        p_next_world_xy=nom_site_pos[:2].copy(),
        sigma_xy_cm=(2.0, 2.0),
        sigma_z_cm=1.0,
        z_apex_pred_m=1.40,
        z_ceil_min_m=2.25,
        target_T2_s=0.52,
        solve_time_ms=0.0,
    )

    extra_dur = 10.0 if start_mode == "way_b" else 0.0
    pre_s = float(getattr(scenario, "pre_juggle_s", 2.0))
    man_end_s = float(getattr(scenario, "maneuver_end_s", scenario.total_duration_s - 2.0))
    eval_total_s = max(float(scenario.total_duration_s), man_end_s + 3.5)
    max_steps = int(round((eval_total_s + extra_dur) / dt))
    tube_hw = float(scenario.tube_half_width_m)

    survived = True
    fail_reason = "ok"
    shock_applied = False
    arrival_ok = False
    end_scen_t = 0.0

    # Pre-compute constant relative wind speed vector v_wind when relative_wind_drag=True
    # Choose v_wind so that c_d * ||v_wind|| * v_wind = a_w => ||v_wind|| = sqrt(||a_w|| / c_d)
    aero_mag0 = float(np.linalg.norm(cur_aero_w))
    v_wind_vec = (
        np.array([cur_aero_w[0], cur_aero_w[1], 0.0], dtype=np.float64)
        / max(aero_mag0, 1e-9)
        * math.sqrt(aero_mag0 / max(float(mm.air_drag), 1e-4))
        if aero_mag0 > 1e-6
        else np.zeros(3, dtype=np.float64)
    )

    for step in range(1, max_steps + 1):
        t_now = (step - 1) * dt
        if start_mode != "way_b" and is_rl and wayb_phase == 0 and t_now >= airborne_rl_warmup_s:
            wayb_phase = 1
            wayb_maneuver_offset_s = 0.0
        scen_t = max(0.0, t_now - wayb_maneuver_offset_s) if (wayb_phase == 1 or start_mode != "way_b") else 0.0
        if (wayb_phase == 1 or start_mode != "way_b") and scen_t >= eval_total_s:
            end_scen_t = scen_t
            break

        # Activate deferred physical disturbances the instant Way-B handover enters phase=1 (scen_t = 0.0 s)
        if (not disturb_activated) and wayb_phase == 1:
            disturb_activated = True
            model.geom_quat[racket_gid] = body_tilt_quat(nom_geom_quat, nom_body_mat, cur_roll_rad, cur_pitch_rad)
            model.pair_solref[pair_id, 1] = cur_damp
            model.pair_friction[pair_id, :2] = float(mm.pair_friction)
            model.opt.gravity[:] = np.array([mm.horizontal_gravity_xy[0], mm.horizontal_gravity_xy[1], -g], dtype=np.float64)

        # S3 mid-episode physical shock injection
        if (not shock_applied) and mm.shock_time_s is not None and wayb_phase == 1 and scen_t >= float(mm.shock_time_s):
            shock_applied = True
            cur_roll_rad = math.radians(mm.shock_roll_deg)
            cur_pitch_rad = math.radians(mm.shock_pitch_deg)
            model.geom_quat[racket_gid] = body_tilt_quat(nom_geom_quat, nom_body_mat, cur_roll_rad, cur_pitch_rad)
            if mm.shock_contact_damp is not None:
                cur_damp = float(mm.shock_contact_damp)
                model.pair_solref[pair_id, 1] = cur_damp
            if mm.shock_aero_acc_xy is not None:
                cur_aero_w = np.array(mm.shock_aero_acc_xy, dtype=np.float64)
                am = float(np.linalg.norm(cur_aero_w))
                v_wind_vec = (
                    np.array([cur_aero_w[0], cur_aero_w[1], 0.0]) / max(am, 1e-9) * math.sqrt(am / max(mm.air_drag, 1e-4))
                    if am > 1e-6
                    else np.zeros(3, dtype=np.float64)
                )

        # Time-varying sinusoidal gust modulation (Phase 3 OOD)
        if not disturb_activated:
            aero_w_inst = np.zeros(2, dtype=np.float64)
            v_wind_inst = np.zeros(3, dtype=np.float64)
        elif mm.gust_freq_hz > 0.0 and wayb_phase == 1:
            gust_mult = math.cos(2.0 * math.pi * float(mm.gust_freq_hz) * max(0.0, scen_t - pre_s))
            aero_w_inst = cur_aero_w * gust_mult
            v_wind_inst = v_wind_vec * (math.copysign(math.sqrt(abs(gust_mult)), gust_mult) if abs(gust_mult) > 1e-6 else 0.0)
        else:
            aero_w_inst = cur_aero_w
            v_wind_inst = v_wind_vec

        # Current robot proprioception & nominal base-frame paddle FK
        q_meas = d.qpos[arm_q].copy()
        dq_meas = d.qvel[arm_dq].copy()
        kin_meas = cbf._kinematics(q_meas)
        p_pad_b = kin_meas.position_m
        R_pad_b = kin_meas.rotation_matrix
        n_pad_b = R_pad_b[:, 2]

        # Delayed/scaled wheel odom twist
        odom_idx = min(max(int(mm.odom_lag_steps), 0), len(odom_vel_ring) - 1)
        v_odom = odom_vel_ring[odom_idx].copy()

        # Transform 8-frame held Mocap world ball history into current base frame
        c_p, s_p = math.cos(bpsi), math.sin(bpsi)
        dx_h = ball_hist_w[:, 0] - bx
        dy_h = ball_hist_w[:, 1] - by
        p_hist_b = np.stack([c_p * dx_h + s_p * dy_h, -s_p * dx_h + c_p * dy_h, ball_hist_w[:, 2]], axis=-1).astype(np.float32)

        # World ball velocity (from causal ballistic tracker when enabled, else exact held span finite-diff)
        if use_ball_tracker and ball_tracker is not None:
            ball_occluded = float(age_hist[0]) > 0.045
            v_ball_w_at_obs = ball_tracker.v_hat.astype(np.float64).copy()
            v_ball_w_est = v_ball_w_at_obs.copy()
            last_valid_v_ball_w = v_ball_w_at_obs.copy()
            plan_obs_lat_s = 0.0
        else:
            k_span = min(5, BALL_HIST_FRAMES - 1)
            dt_span = float(k_span * dt + age_hist[k_span] - age_hist[0])
            ball_occluded = (float(age_hist[0]) > 0.045) or (dt_span < 0.008)
            if (not ball_occluded) and dt_span >= 0.008:
                v_ball_w_at_obs = np.clip((ball_hist_w[0] - ball_hist_w[k_span]) / dt_span, -4.5, 4.5).astype(np.float64)
                last_valid_v_ball_w = v_ball_w_at_obs.copy()
            else:
                v_ball_w_at_obs = last_valid_v_ball_w.copy()
            lat_occ = min(float(age_hist[0]), 0.25) if ball_occluded else 0.0
            v_ball_w_est = v_ball_w_at_obs + np.array([0.0, 0.0, -g * lat_occ], dtype=np.float64)
            plan_obs_lat_s = min(float(age_hist[0]), 0.25)
        v_ball_w_b = np.array(
            [c_p * v_ball_w_est[0] + s_p * v_ball_w_est[1], -s_p * v_ball_w_est[0] + c_p * v_ball_w_est[1], v_ball_w_est[2]],
            dtype=np.float64,
        )
        v_ball_rel_b = v_ball_w_b - np.array(
            [v_odom[0] - v_odom[2] * float(p_hist_b[0, 1]), v_odom[1] + v_odom[2] * float(p_hist_b[0, 0]), 0.0],
            dtype=np.float64,
        )

        # 20 Hz interaction history push (matching environment.py L916-929 & L1847-1852)
        recompute_z = (step % HIST_STRIDE == 0) or (step == 1)
        if recompute_z:
            dp_50ms = np.clip(p_hist_b[0] - last_hist_ball_b, -0.35, 0.35)
            hframe = np.concatenate(
                [
                    (p_hist_b[0] - nom_site_pos.astype(np.float32)) * 3.0,
                    dp_50ms * 10.0,
                    np.array([min(float(age_hist[0]) / 0.25, 1.0)], dtype=np.float32),
                    (p_pad_b.astype(np.float32) - nom_site_pos.astype(np.float32)) * 5.0,
                    (n_pad_b.astype(np.float32) - np.array([0.0, 0.0, 1.0], dtype=np.float32)) * 5.0,
                    (q_meas - q_prep).astype(np.float32),
                    prev_action,
                    v_odom.astype(np.float32),
                    np.array([(float(last_plan.target_T_s) - 0.52) / 0.12], dtype=np.float32),
                ]
            ).astype(np.float32)
            if step == 1:
                hist_buf = np.tile(hframe[None, :], (HIST_LEN, 1))
            else:
                hist_buf = np.concatenate([hist_buf[1:], hframe[None, :]], axis=0)
            last_hist_ball_b = p_hist_b[0].copy()

        # 50 Hz online physics filter & upper ViabPlan3DoF update
        if (step % 4 == 0) or (step == 1):
            if not ball_occluded:
                filtered_phys = phys_filter.update(
                    decoded_phys,
                    base_yaw=bpsi,
                    now_s=t_now,
                    ball_vz_world=float(v_ball_w_at_obs[2]),
                )
            if wayb_phase == 1:
                base_st = BaseState3D(x=bx, y=by, psi=bpsi, vx_body=float(v_odom[0]), vy_body=float(v_odom[1]), wz=float(v_odom[2]))
                # Guard against impact-straddling finite-diff velocity spikes right after bounce
                post_impact_blank = (step - last_hit_step) <= 6 and float(p_ball_w_prev[2] if "p_ball_w_prev" in locals() else ball_hist_w[0, 2]) < (nom_site_pos[2] + 0.14)
                if not post_impact_blank:
                    last_plan = planner.solve(
                        scen_t,
                        base_st,
                        ball_hist_w[0].astype(np.float64),
                        v_ball_w_at_obs,
                        scenario,
                        filtered_phys,
                        obs_latency_s=plan_obs_lat_s,
                    )
                    upper_ms_list.append(float(last_plan.solve_time_ms))

        # 200 Hz lower-level control step
        t_lo0 = time.perf_counter()
        if is_rl:
            assert policy is not None
            pos_scale = np.array([0.25, 0.15, 0.40], dtype=np.float32)
            if wayb_phase == 0:
                g_idx = min(wayb_flight_id, len(startup_apex_sched) - 1)
                vz_g = math.sqrt(2.0 * g * max(startup_apex_sched[g_idx] - (nom_site_pos[2] + 0.0235), 0.08))
                eff_T = 2.0 * vz_g / g
                v_out_cmd = np.array([0.0, 0.0, vz_g], dtype=np.float32)
                tgt_xy = nom_site_pos[:2].astype(np.float32)
                mob_ramp = 0.0
                u_base = np.zeros(3, dtype=np.float64)
            else:
                eff_T = float(last_plan.target_T_s)
                v_out_cmd = last_plan.v_out_des_body.astype(np.float32)
                tgt_xy = last_plan.target_next_xy.astype(np.float32)
                mob_ramp = min(max(scen_t / 0.5, 0.0), 1.0)
                u_base = last_plan.u_base_cmd

            obs_parts = [
                (q_meas - q_prep).astype(np.float32),
                (dq_meas / vmax).astype(np.float32),
                ((q_ref - q_meas.astype(np.float32)) / 0.35),
                prev_action,
                ((p_pad_b - nom_site_pos) / np.array([0.25, 0.15, 0.20])).astype(np.float32),
                R_pad_b[:, :2].astype(np.float32).ravel(),
                ((p_hist_b - nom_site_pos.astype(np.float32)[None, :]) / pos_scale[None, :]).ravel(),
                np.clip(age_hist / 0.25, 0.0, 1.0),
                np.array([1.0 if float(age_hist[0]) < 0.25 else 0.0], dtype=np.float32),
                v_odom.astype(np.float32),
                (tgt_xy - nom_site_pos[:2].astype(np.float32)) / 0.15,
                np.array([(eff_T - 0.52) / 0.12], dtype=np.float32),
                v_out_cmd - np.array([0.0, 0.0, 2.55], dtype=np.float32),
            ]
            if policy.explicit_ball_features:
                obs_parts.append(
                    compute_explicit_ball_features_np(
                        p_meas_w=ball_hist_w[0],
                        v_obs_w=v_ball_w_at_obs,
                        age_s=0.0 if (use_ball_tracker and ball_tracker is not None) else float(age_hist[0]),
                        base_pos_xy=np.array([bx, by], dtype=np.float64),
                        base_yaw=bpsi,
                        odom_vel_body=v_odom,
                        p_pad_b=p_pad_b,
                        nom_site_pos=nom_site_pos,
                        ws_z_bounds=(float(cbf.ws_lower[2]), float(cbf.ws_upper[2])),
                        gravity=g,
                        nom_cd=float(p.get("ball_drag", 0.0904)),
                        ball_radius=ball_r,
                        racket_half_thick=racket_ht,
                    )
                )
            obs_parts.append(np.array([float(wayb_phase), float(mob_ramp)], dtype=np.float32))
            actor_obs = np.concatenate(obs_parts).astype(np.float32)
            # Sample right-arm swivel & elbow height at 20 Hz during mobile phase
            if wayb_phase == 1 and (step % 10 == 0):
                p_sh_w, p_el_w, p_wr_w = d.xpos[sh_body], d.xpos[el_body], d.xpos[wr_body]
                p_sh_b = np.array([c_p * (p_sh_w[0] - bx) + s_p * (p_sh_w[1] - by), -s_p * (p_sh_w[0] - bx) + c_p * (p_sh_w[1] - by), p_sh_w[2]])
                p_el_b = np.array([c_p * (p_el_w[0] - bx) + s_p * (p_el_w[1] - by), -s_p * (p_el_w[0] - bx) + c_p * (p_el_w[1] - by), p_el_w[2]])
                p_wr_b = np.array([c_p * (p_wr_w[0] - bx) + s_p * (p_wr_w[1] - by), -s_p * (p_wr_w[0] - bx) + c_p * (p_wr_w[1] - by), p_wr_w[2]])
                u_sw = p_wr_b - p_sh_b; u_sw /= max(float(np.linalg.norm(u_sw)), 1e-6)
                e_sw = p_el_b - p_sh_b; ep_sw = e_sw - float(np.dot(e_sw, u_sw)) * u_sw; ep_sw /= max(float(np.linalg.norm(ep_sw)), 1e-6)
                zd_sw = np.array([0.0, 0.0, -1.0]); dp_sw = zd_sw - float(np.dot(zd_sw, u_sw)) * u_sw; dp_sw /= max(float(np.linalg.norm(dp_sw)), 1e-6)
                lh_sw = np.cross(dp_sw, u_sw); lh_sw /= max(float(np.linalg.norm(lh_sw)), 1e-6)
                swivel_degs.append(math.degrees(math.atan2(float(np.dot(ep_sw, lh_sw)), float(np.dot(ep_sw, dp_sw)))))
                elbow_zs.append(float(p_el_b[2]))
            if wayb_phase == 1:
                racket_zs.append(float(p_pad_b[2]))
                q_err_j3_degs.append(abs(math.degrees(float(q_ref[3] - q_meas[3]))))
                if prev_pad_b_morph is not None and prev_R_pad_b_morph is not None:
                    dv_xy = (p_pad_b[:2] - prev_pad_b_morph[:2]) / dt
                    ee_vxy_sqs.append(float(dv_xy[0] ** 2 + dv_xy[1] ** 2))
                    dR = (R_pad_b - prev_R_pad_b_morph) / dt
                    S_om = dR @ prev_R_pad_b_morph.T
                    wz_pad = 0.5 * (float(S_om[1, 0]) - float(S_om[0, 1]))
                    omega_z_sqs.append((math.degrees(wz_pad)) ** 2)
                prev_pad_b_morph = p_pad_b.copy()
                prev_R_pad_b_morph = R_pad_b.copy()
            act_raw, z_lat = policy.act(actor_obs, hist_buf, recompute_z=recompute_z)
            if recompute_z:
                # Require full 1.6 s TCN window (>= 260..340 steps) before trusting decoded physics upward!
                conf = float(np.clip((step - 240) / 100.0, 0.0, 1.0))
                decoded_phys = policy.decode_physics(z_lat, confidence=conf)

            q_prev = q_ref.copy()
            q_next, executed, _ = cbf(q_ref, q_meas.astype(np.float32), act_raw)
            q_ref = q_next
            prev_action = executed
            qd_ref_cmd = ((q_ref - q_prev) / dt).astype(np.float64)
            q_ref_cmd = q_ref.astype(np.float64)
        else:
            assert ik_ctrl is not None
            u_base = last_plan.u_base_cmd
            q_ref_cmd, qd_ref_cmd = ik_ctrl.step_200hz(
                now_s=t_now,
                q_meas=q_meas,
                p_ball_obs_b=p_hist_b[0].astype(np.float64),
                v_ball_obs_rel_b=v_ball_rel_b,
                plan=last_plan,
                oracle_rebound=None,
            )
            q_ref = q_ref_cmd.astype(np.float32)
        lower_ms_list.append((time.perf_counter() - t_lo0) * 1000.0)

        # Optional extra arm lag FIFO (for S6)
        arm_cmd_fifo.append((q_ref_cmd.copy(), qd_ref_cmd.copy()))
        q_to_rmp, qd_to_rmp = arm_cmd_fifo.pop(0)

        # Advance 1 kHz PureNumpyRMPV2 (mode=2 position+velocity)
        q_hist, qd_hist = rmp.step_5ms(q_to_rmp, vel_target=qd_to_rmp, target_updated=True)

        # Advance calibrated 3-DoF base FOPDT + 42.6 ms delay ring + wheel slip + 2.2 Hz sway
        base_cmd_ring = np.vstack([u_base[None, :], base_cmd_ring[:-1]])
        b_del_idx = min(max(int(mm.base_delay_steps), 0), len(base_cmd_ring) - 1)
        u_del = base_cmd_ring[b_del_idx]
        tc_x = float(b["tc_vx_s"]) * float(mm.base_tc_scale)
        tc_y = float(b["tc_vy_s"]) * float(mm.base_tc_scale)
        tc_w = float(b["tc_wz_s"]) * float(mm.base_tc_scale)
        dvx = float(np.clip((float(b["gain_vx"]) * u_del[0] - bvx) / tc_x, -float(b["a_brake_x_m_s2"]), float(b["a_acc_x_m_s2"])))
        dvy = float(np.clip((float(b["gain_vy"]) * u_del[1] - bvy) / tc_y, -float(b["a_brake_y_m_s2"]), float(b["a_acc_y_m_s2"])))
        dwz = float(np.clip((float(b["gain_wz"]) * u_del[2] - bwz) / tc_w, -float(b.get("alpha_brake_rad_s2", 5.30)), float(b.get("alpha_acc_rad_s2", 5.06))))

        slip_trig = float(np.clip((math.hypot(dvx, dvy) + 0.35 * abs(dwz) - 0.55) / 1.40, 0.0, 1.0))
        slip_frac = float(mm.wheel_slip) * slip_trig
        dvx_g = dvx * (1.0 - slip_frac) - 0.25 * slip_frac * dvy
        dvy_g = dvy * (1.0 - slip_frac) + 0.25 * slip_frac * dvx
        dwz_g = dwz * (1.0 - 0.70 * slip_frac)

        vx_n = bvx + dvx_g * dt
        vy_n = bvy + dvy_g * dt
        wz_n = bwz + dwz_g * dt
        psi_mid = bpsi + 0.5 * (bwz + wz_n) * dt
        vx_mid = 0.5 * (bvx + vx_n)
        vy_mid = 0.5 * (bvy + vy_n)
        cm, sm = math.cos(psi_mid), math.sin(psi_mid)
        bx_n = bx + (cm * vx_mid - sm * vy_mid) * dt
        by_n = by + (sm * vx_mid + cm * vy_mid) * dt
        psi_n = bpsi + 0.5 * (bwz + wz_n) * dt

        # 2.2 Hz 2nd-order chassis sway rotated into world (base_roll, base_pitch)
        wn = 2.0 * math.pi * float(b["sway_freq_hz"])
        zeta = float(b["sway_damping_ratio"])
        k_sw = math.radians(float(b["sway_gain_deg_per_mps2"])) * float(mm.sway_scale)
        k_sw_w = math.radians(float(b.get("sway_gain_deg_per_radps2", 0.26))) * float(mm.sway_scale)
        u_sw = np.array([-k_sw * dvy_g - k_sw_w * dwz_g, k_sw * dvx_g + 0.6 * k_sw_w * dwz_g], dtype=np.float64)
        sw_acc = (wn * wn) * (u_sw - sway_ang) - 2.0 * zeta * wn * sway_vel
        sw_vel_n = sway_vel + sw_acc * dt
        sw_ang_n = np.clip(sway_ang + sw_vel_n * dt, -0.09, 0.09)

        c0, s0 = math.cos(bpsi), math.sin(bpsi)
        c1, s1 = math.cos(psi_n), math.sin(psi_n)
        sw0_w = np.array([c0 * sway_ang[0] - s0 * sway_ang[1], s0 * sway_ang[0] + c0 * sway_ang[1]], dtype=np.float64)
        sw1_w = np.array([c1 * sw_ang_n[0] - s1 * sw_ang_n[1], s1 * sw_ang_n[0] + c1 * sw_ang_n[1]], dtype=np.float64)

        b_ctrl_0 = np.array([bx, by, sw0_w[0] + floor_tilt[0], sw0_w[1] + floor_tilt[1], bpsi], dtype=np.float64)
        b_ctrl_1 = np.array([bx_n, by_n, sw1_w[0] + floor_tilt[0], sw1_w[1] + floor_tilt[1], psi_n], dtype=np.float64)

        # Update wheel odom ring
        vx_od = vx_n + slip_frac * (float(b["gain_vx"]) * u_del[0] - vx_n)
        vy_od = vy_n + slip_frac * (float(b["gain_vy"]) * u_del[1] - vy_n)
        wz_od = wz_n + 0.70 * slip_frac * (float(b["gain_wz"]) * u_del[2] - wz_n)
        v_od_now = np.array([vx_od, vy_od, wz_od], dtype=np.float64) * float(mm.odom_scale) + rng.normal(
            0.0, [0.004, 0.004, 0.007]
        )
        odom_vel_ring = np.vstack([v_od_now[None, :], odom_vel_ring[:-1]])

        # Step 5 x 1 kHz MuJoCo microsteps
        hit_enter = False
        hit_leave = False
        min_ecc_step = contact_ecc if in_contact else 0.10
        for sub in range(microsteps):
            frac = (sub + 1.0) / microsteps
            d.ctrl[base_act] = b_ctrl_0 + frac * (b_ctrl_1 - b_ctrl_0)

            q_delay_ring[delay_tick % ring_len] = q_hist[sub]
            qd_delay_ring[delay_tick % ring_len] = qd_hist[sub]
            d_idx = (delay_tick - out_delays) % ring_len
            q_del = q_delay_ring[d_idx, np.arange(ACT_DIM)]
            qd_del = qd_delay_ring[d_idx, np.arange(ACT_DIM)]
            if pd_vff_enabled:
                d.ctrl[arm_act] = np.clip(q_del + pd_vel_scale * qd_del, ctrl_lo, ctrl_hi)
            else:
                d.ctrl[arm_act] = q_del
            delay_tick += 1

            # Aerodynamic drag + wind + optional Phase 3 relative-airspeed drag & Magnus spin
            if not in_contact:
                v_b = d.qvel[ball_dq : ball_dq + 3]
                if mm.relative_wind_drag:
                    v_rel_air = v_b - v_wind_inst
                    sp_air = float(np.linalg.norm(v_rel_air))
                    f_aero = -ball_mass * float(mm.air_drag) * sp_air * v_rel_air
                else:
                    sp_b = float(np.linalg.norm(v_b))
                    f_aero = -ball_mass * float(mm.air_drag) * sp_b * v_b + np.array(
                        [ball_mass * aero_w_inst[0], ball_mass * aero_w_inst[1], 0.0], dtype=np.float64
                    )
                if mm.magnus_spin_coef > 0.0:
                    w_spin = d.qvel[ball_dq + 3 : ball_dq + 6]
                    v_rel_m = v_b - v_wind_inst if mm.relative_wind_drag else v_b
                    f_aero = f_aero + float(mm.magnus_spin_coef) * np.cross(w_spin, v_rel_m)
                d.xfrc_applied[ball_body, :3] = f_aero
            else:
                d.xfrc_applied[ball_body, :3] = 0.0

            mj.mj_step(model, d)

            # Native contact & hysteresis detection
            touching = False
            ecc_native = 1e6
            p_site_w = d.site_xpos[ee_site]
            R_site_w = d.site_xmat[ee_site].reshape(3, 3)
            n_w = R_site_w[:, 2]
            for ci in range(d.ncon):
                con = d.contact[ci]
                if con.dist < 0.0 and (
                    (con.geom1 == ball_gid and con.geom2 == racket_gid)
                    or (con.geom2 == ball_gid and con.geom1 == racket_gid)
                ):
                    touching = True
                    off = con.pos - p_site_w
                    tang = off - float(np.dot(off, n_w)) * n_w
                    ecc_native = min(ecc_native, float(np.linalg.norm(tang)))

            p_bw = d.qpos[ball_q : ball_q + 3]
            p_gw = d.geom_xpos[racket_gid]
            local = R_site_w.T @ (p_bw - p_gw)
            radial = max(math.hypot(float(local[0]), float(local[1])) - racket_r, 0.0)
            axial = max(abs(float(local[2])) - racket_ht, 0.0)
            retained = in_contact and (math.hypot(radial, axial) < (ball_r + 0.002))
            active_c = touching or retained

            if touching and not in_contact:
                hit_enter = True
                # Record pre-impact relative velocity for Oracle IK-RLS
                v_bw_in = d.qvel[ball_dq : ball_dq + 3].copy()
                c_sub, s_sub = math.cos(psi_n), math.sin(psi_n)
                pb_sub = np.array([c_sub * (p_bw[0] - bx_n) + s_sub * (p_bw[1] - by_n), -s_sub * (p_bw[0] - bx_n) + c_sub * (p_bw[1] - by_n), p_bw[2]])
                v_in_contact_rel = np.array([c_sub * v_bw_in[0] + s_sub * v_bw_in[1] - (vx_n - wz_n * pb_sub[1]), -s_sub * v_bw_in[0] + c_sub * v_bw_in[1] - (vy_n + wz_n * pb_sub[0]), v_bw_in[2]])
                # Arm site vertical velocity
                axes_s = d.xaxis[arm_jids]
                anc_s = d.xanchor[arm_jids]
                vz_arm_contact = float(np.sum(np.cross(axes_s, p_site_w[None, :] - anc_s)[:, 2] * d.qvel[arm_dq]))

            if in_contact and not active_c:
                hit_leave = True
                if mm.edge_cor_drop > 0.0 and d.qvel[ball_dq + 2] > 0.3:
                    ef = float(np.clip((min_ecc_step - 0.035) / 0.030, 0.0, 1.0))
                    if ef > 0.0:
                        vp = d.qvel[ball_dq : ball_dq + 3]
                        vn = max(float(np.dot(vp, n_w)), 0.0)
                        d.qvel[ball_dq : ball_dq + 3] = vp - float(mm.edge_cor_drop) * ef * vn * n_w
                # Trigger Oracle IK-RLS immediately upon genuine upward release
                if lower_mode == "ik_rls_oracle" and ik_ctrl is not None and d.qvel[ball_dq + 2] > 0.5:
                    v_bw_out = d.qvel[ball_dq : ball_dq + 3].copy()
                    c_sub, s_sub = math.cos(psi_n), math.sin(psi_n)
                    pb_sub = np.array([c_sub * (p_bw[0] - bx_n) + s_sub * (p_bw[1] - by_n), -s_sub * (p_bw[0] - bx_n) + c_sub * (p_bw[1] - by_n), p_bw[2]])
                    v_out_rel = np.array([c_sub * v_bw_out[0] + s_sub * v_bw_out[1] - (vx_n - wz_n * pb_sub[1]), -s_sub * v_bw_out[0] + c_sub * v_bw_out[1] - (vy_n + wz_n * pb_sub[0]), v_bw_out[2]])
                    n_last = ik_ctrl._last_strike_info["n_cmd"] if ik_ctrl._last_strike_info else np.array([0.0, 0.0, 1.0])
                    ik_ctrl.observe_rebound_rls(v_in_rel_b=v_in_contact_rel, v_out_rel_b=v_out_rel, n_cmd_b=n_last, vz_arm_hit=vz_arm_contact)

            if touching:
                ecc_now = ecc_native if ecc_native < 1.0 else math.hypot(float(local[0]), float(local[1]))
                min_ecc_step = min(min_ecc_step, ecc_now)

            in_contact = active_c
            flight_apex_z = max(flight_apex_z, float(p_bw[2]))
            max_ball_z_m = max(max_ball_z_m, float(p_bw[2]))
            if not active_c:
                flight_ticks += 1

        # Commit base state
        bx, by, bpsi = bx_n, by_n, psi_n
        bvx, bvy, bwz = vx_n, vy_n, wz_n
        sway_ang, sway_vel = sw_ang_n, sw_vel_n

        # Update ball observation (head-mounted D455 camera OR 90.9 Hz Mocap) + optional causal ballistic tracker
        t_next = step * dt
        p_ball_w = d.qpos[ball_q : ball_q + 3].copy()
        v_ball_w = d.qvel[ball_dq : ball_dq + 3].copy()
        in_occ = False
        if mm.occlude_window_s is not None and wayb_phase == 1:
            in_occ = float(mm.occlude_window_s[0]) <= scen_t <= float(mm.occlude_window_s[1])

        if use_d455_sensor and d455_cam_state is not None and d455_cfg is not None:
            d455_cam_state, raw_pos, raw_age_f32, frame_fresh, cdiag = step_mobile_camera_observation_np(
                rng,
                d455_cam_state,
                p_ball_w,
                v_ball_w,
                d.xpos[head_body],
                d.xmat[head_body].reshape(3, 3),
                np.array([bx, by, bpsi], dtype=np.float32),
                d455_cfg,
                ext_occluded=in_occ,
            )
            raw_age = float(raw_age_f32)
            if wayb_phase == 1:
                d455_steps += 1
                if cdiag["in_fov"]:
                    d455_fov_hits += 1
                if cdiag["cliff_drop"]:
                    d455_cliff_drops += 1
                d455_z_cam_min = min(d455_z_cam_min, float(cdiag["z_cam_m"]))
        else:
            p_meas_w = (
                p_ball_w
                + np.asarray(mm.ball_bias_xyz, dtype=np.float64)
                + rng.normal(0.0, mm.mocap_noise_std_m)
            )
            mocap_phase += 90.9 * dt
            refreshed = mocap_phase >= 1.0
            if refreshed:
                mocap_phase -= 1.0

            dropped = (rng.random() < float(mm.obs_drop_prob)) or in_occ
            newest_mc = (
                np.array([p_meas_w[0], p_meas_w[1], p_meas_w[2], t_next], dtype=np.float64)
                if (refreshed and not dropped)
                else mocap_ring[0].copy()
            )
            mocap_ring = np.vstack([newest_mc[None, :], mocap_ring[:-1]])
            lag_ms = max(0.0, float(mm.obs_delay_mean_ms) + float(rng.normal(0.0, mm.obs_delay_std_ms)))
            lag_ticks = min(max(int(round(lag_ms / (dt * 1000.0))), 0), len(mocap_ring) - 1)
            delayed_mc = mocap_ring[lag_ticks]
            frame_fresh = bool((not in_occ) and (delayed_mc[3] > last_mocap_ts + 1e-6))
            if frame_fresh:
                last_mocap_ts = float(delayed_mc[3])
                raw_pos = delayed_mc[:3].astype(np.float32)
                raw_age = max(0.0, float(t_next - delayed_mc[3]))
            else:
                raw_pos = ball_hist_w[0].copy()
                raw_age = float(max(0.0, t_next - last_mocap_ts))

        if use_ball_tracker and ball_tracker is not None:
            ball_tracker, latest_pos, latest_age = step_ball_tracker_np(
                ball_tracker,
                raw_pos,
                raw_age,
                frame_fresh,
                dt_ctrl=dt,
                rest_z_max=tracker_rest_z_max,
                smooth_mode=tracker_smooth,
                tracker_mode=tracker_mode,
            )
        else:
            latest_pos = raw_pos
            latest_age = raw_age
        ball_hist_w = np.vstack([latest_pos[None, :], ball_hist_w[:-1]])
        age_hist = np.concatenate([np.array([latest_age], dtype=np.float32), age_hist[:-1]])

        # Ball in current body frame
        c_n, s_n = math.cos(bpsi), math.sin(bpsi)
        p_ball_b = np.array(
            [c_n * (p_ball_w[0] - bx) + s_n * (p_ball_w[1] - by), -s_n * (p_ball_w[0] - bx) + c_n * (p_ball_w[1] - by), p_ball_w[2]],
            dtype=np.float64,
        )

        # Flight & impact event accounting
        valid_depart = hit_leave and (not flight_active) and (float(v_ball_w[2]) > 0.35)
        prev_fl_s = flight_ticks * sim_dt
        min_fl_s = 0.14 if wayb_phase == 0 else 0.20
        valid_catch = hit_enter and flight_active and (prev_fl_s >= min_fl_s) and (flight_apex_z >= nom_site_pos[2] + 0.08)

        if valid_catch:
            total_hits += 1
            last_hit_step = step
            ecc_val = min(min_ecc_step, 0.10)
            if wayb_phase == 1:
                if pre_s <= scen_t <= man_end_s:
                    man_land_errs_m.append(float(math.hypot(p_ball_b[0] - nom_site_pos[0], p_ball_b[1] - nom_site_pos[1])))
                if scen_t >= pre_s:
                    center_eccs_m.append(float(ecc_val))
                if scen_t >= man_end_s:
                    post_maneuver_hits += 1
                # Evaluate V_3D empirical coverage against realized catch & apex!
                if pending_v3d_check is not None:
                    v3d_n += 1
                    ex = abs(p_ball_b[0] - nom_site_pos[0])
                    ey = abs(p_ball_b[1] - nom_site_pos[1])
                    if ex <= pending_v3d_check["bound_x"] and ey <= pending_v3d_check["bound_y"]:
                        v3d_lat_ok += 1
                    if flight_apex_z <= pending_v3d_check["bound_z"]:
                        v3d_z_ok += 1
                    pending_v3d_check = None
            else:
                if start_mode == "way_b":
                    if wayb_flight_id >= 4 and (wb_apex_lo <= flight_apex_z <= wb_apex_hi) and ecc_val <= 0.055:
                        wayb_stable_streak += 1
                    elif wayb_flight_id >= 4:
                        wayb_stable_streak = 0
                    if wayb_stable_streak >= 5 or (wayb_flight_id >= 8 and ecc_val <= 0.055):
                        wayb_phase = 1
                        wayb_maneuver_offset_s = t_next

        if valid_depart:
            wayb_flight_id += 1
            last_hit_step = step
            if wayb_phase == 1 and scen_t >= pre_s:
                pending_v3d_check = {
                    "bound_x": planner.beta_lat * (last_plan.sigma_xy_cm[0] / 100.0),
                    "bound_y": planner.beta_lat * (last_plan.sigma_xy_cm[1] / 100.0),
                    "bound_z": last_plan.z_apex_pred_m + planner.beta_z * (last_plan.sigma_z_cm / 100.0),
                }

        if hit_enter:
            flight_active = False
        elif valid_depart:
            flight_active = True
        if valid_depart or valid_catch:
            flight_ticks = 0
        if valid_depart or (not flight_active):
            flight_apex_z = float(p_ball_w[2])
        contact_ecc = min(min_ecc_step, 0.10) if in_contact else 0.0

        # Anti-balance / stuck counter
        if (wayb_phase == 0 and wayb_flight_id == 0) or (p_ball_b[2] > nom_site_pos[2] + 0.10):
            contact_hold_steps = 0
        elif in_contact:
            contact_hold_steps += 1

        # Spatial tube, dynamic ceiling, & base RMSE accounting during mobile phase
        if wayb_phase == 1:
            ref = scenario.ref_at(scen_t)
            dev = math.hypot(bx - ref.x, by - ref.y)
            max_dev_m = max(max_dev_m, dev)
            if dev > tube_hw:
                tube_compliant = False
            if pre_s <= scen_t <= man_end_s:
                base_errs_sq.append(dev * dev)
            ceil_now = float(scenario_ceiling_at(scenario, np.array([scen_t]))[0])
            if float(p_ball_w[2]) + ball_r > ceil_now:
                ceiling_compliant = False
                survived = False
                fail_reason = "ceiling_hit"
                end_scen_t = scen_t
                break

            # Record 5-D physics identification samples after 1.8 s warm-up
            if record_extra and is_rl and scen_t >= 1.8 and (step % HIST_STRIDE == 0):
                assert policy is not None
                # Rotate world net aero into body frame matching training phys_id_target
                net_aw = aero_w_inst + np.array(mm.horizontal_gravity_xy, dtype=np.float64)
                ab_x = c_n * net_aw[0] + s_n * net_aw[1]
                ab_y = -s_n * net_aw[0] + c_n * net_aw[1]
                # Rotate floor tilt into body frame
                ft_bx = c_n * floor_tilt[1] - s_n * floor_tilt[0]
                ft_by = -s_n * floor_tilt[1] - c_n * floor_tilt[0]
                true_phys_samples.append(
                    np.array(
                        [
                            math.degrees(cur_roll_rad + ft_bx),
                            math.degrees(cur_pitch_rad + ft_by),
                            ab_x,
                            ab_y,
                            cur_damp - nom_damp,
                        ],
                        dtype=np.float64,
                    )
                )
                # Direct 5-D linear head output (in physical units!)
                head = policy.weights.get("id_head")
                if head is not None:
                    raw5 = policy._cached_z.astype(np.float64) @ head["w"].astype(np.float64) + head["b"].astype(np.float64)
                    phys_hat_samples.append(
                        np.array([raw5[0] * 5.0, raw5[1] * 5.0, raw5[2], raw5[3], raw5[4] * 0.08], dtype=np.float64)
                    )
                z_samples.append(policy._cached_z.astype(np.float64).copy())

            if record_trace and (step % 4 == 0):
                trace_rows.append(
                    {
                        "t": round(scen_t, 3),
                        "bx": round(bx, 4),
                        "by": round(by, 4),
                        "psi": round(bpsi, 4),
                        "rx": round(ref.x, 4),
                        "ry": round(ref.y, 4),
                        "dev_cm": round(dev * 100.0, 2),
                        "ball_z": round(float(p_ball_w[2]), 4),
                        "ceil_z": round(ceil_now, 3),
                        "target_T": round(float(last_plan.target_T_s), 3),
                        "aero_hat_w": [round(filtered_phys.aero_world_xy[0], 3), round(filtered_phys.aero_world_xy[1], 3)],
                        "e_hat": round(filtered_phys.e_eff, 3),
                    }
                )

        # Ball drop / out-of-workspace / stuck / no-hit termination checks
        out_ball = (
            (p_ball_b[2] < float(t_cfg["ball_floor_m"]))
            or (p_ball_b[2] > float(t_cfg["ball_ceiling_m"]))
            or (abs(p_ball_b[0] - nom_site_pos[0]) > 0.34)
            or (abs(p_ball_b[1] - nom_site_pos[1]) > 0.34)
        )
        stuck = contact_hold_steps >= 24
        no_hit = (step - last_hit_step) > 240 and (wayb_phase == 1 or wayb_flight_id > 0)
        wayb_timeout = (wayb_phase == 0) and (t_next >= 10.0)
        if out_ball or stuck or no_hit or wayb_timeout:
            survived = False
            fail_reason = "out_ball" if out_ball else ("stuck" if stuck else ("no_hit" if no_hit else "wayb_timeout"))
            end_scen_t = scen_t
            break

    # Final arrival check (16 cm / 12 deg at end of scenario) and >= 5 post-maneuver hits
    ref_end = scenario.ref_at(float(scenario.total_duration_s))
    arr_pos_err = math.hypot(bx - ref_end.x, by - ref_end.y)
    arr_psi_err = abs(((bpsi - ref_end.psi + math.pi) % (2.0 * math.pi)) - math.pi)
    arrival_ok = bool(survived and (arr_pos_err <= 0.16) and (arr_psi_err <= math.radians(12.0)))
    req_post_hits = 5
    post_hits_ok = bool(survived and (post_maneuver_hits >= req_post_hits))
    joint_success = bool(survived and tube_compliant and ceiling_compliant and arrival_ok and post_hits_ok)

    res = EpisodeResultV2(
        scenario=str(getattr(scenario, "name", "custom")),
        upper_mode=str(upper_mode),
        lower_mode=str(lower_mode),
        seed=int(seed),
        survived=bool(survived),
        tube_compliant=bool(tube_compliant),
        ceiling_compliant=bool(ceiling_compliant),
        arrival_ok=bool(arrival_ok),
        post_hits_ok=bool(post_hits_ok),
        joint_success=bool(joint_success),
        fail_reason=str(fail_reason),
        duration_s=round(end_scen_t if not survived else float(scenario.total_duration_s), 3),
        total_hits=int(total_hits),
        post_maneuver_hits=int(post_maneuver_hits),
        base_rmse_cm=round(math.sqrt(float(np.mean(base_errs_sq))) * 100.0, 3) if base_errs_sq else float("nan"),
        max_dev_cm=round(max_dev_m * 100.0, 3),
        man_err_cm=round(float(np.mean(man_land_errs_m)) * 100.0, 3) if man_land_errs_m else float("nan"),
        man_p95_cm=round(float(np.percentile(man_land_errs_m, 95)) * 100.0, 3) if man_land_errs_m else float("nan"),
        center_ecc_mm=round(float(np.mean(center_eccs_m)) * 1000.0, 3) if center_eccs_m else float("nan"),
        max_ball_z_m=round(max_ball_z_m, 4),
        upper_ms_med=round(float(np.median(upper_ms_list)), 3) if upper_ms_list else 0.0,
        upper_ms_p99=round(float(np.percentile(upper_ms_list, 99)), 3) if upper_ms_list else 0.0,
        lower_ms_med=round(float(np.median(lower_ms_list)), 4) if lower_ms_list else 0.0,
        lower_ms_p99=round(float(np.percentile(lower_ms_list, 99)), 4) if lower_ms_list else 0.0,
        v3d_lat_cover_rate=round(v3d_lat_ok / v3d_n, 4) if v3d_n > 0 else float("nan"),
        v3d_z_cover_rate=round(v3d_z_ok / v3d_n, 4) if v3d_n > 0 else float("nan"),
        n_v3d_samples=int(v3d_n),
        swivel_deg=round(float(np.mean(swivel_degs)), 2) if swivel_degs else float("nan"),
        elbow_z_m=round(float(np.mean(elbow_zs)), 4) if elbow_zs else float("nan"),
        d455_in_fov_pct=round(100.0 * d455_fov_hits / d455_steps, 2) if d455_steps > 0 else float("nan"),
        d455_cliff_drop_pct=round(100.0 * d455_cliff_drops / d455_steps, 3) if d455_steps > 0 else float("nan"),
        d455_z_cam_min_mm=round(d455_z_cam_min * 1000.0, 1) if d455_steps > 0 else float("nan"),
        racket_z_stroke_cm=round(float((np.percentile(racket_zs, 95) - np.percentile(racket_zs, 5)) * 100.0), 2) if len(racket_zs) >= 20 else float("nan"),
        q_err_j3_p95_deg=round(float(np.percentile(q_err_j3_degs, 95)), 2) if len(q_err_j3_degs) >= 20 else float("nan"),
        ee_vxy_rms_m_s=round(math.sqrt(float(np.mean(ee_vxy_sqs))), 3) if ee_vxy_sqs else float("nan"),
        omega_z_rms_deg_s=round(math.sqrt(float(np.mean(omega_z_sqs))), 1) if omega_z_sqs else float("nan"),
    )

    extra: dict[str, Any] = {}
    if record_extra:
        if true_phys_samples and phys_hat_samples:
            extra["true_phys"] = np.mean(true_phys_samples, axis=0).tolist()
            extra["phys_hat_mean"] = np.mean(phys_hat_samples, axis=0).tolist()
            extra["z_mean"] = np.mean(z_samples, axis=0).tolist()
        if ik_ctrl is not None:
            extra["ik_tilt_hat_deg"] = list(ik_ctrl.ik_tilt_hat_deg)
            extra["true_tilt_deg"] = [float(mm.mount_roll_deg), float(mm.mount_pitch_deg)]
    if record_trace:
        extra["trace"] = trace_rows
    return res, extra


# ---------------------------------------------------------------------------
# Standard Perturbation Samplers (Table I & Table II S0..S6)
# ---------------------------------------------------------------------------


def sample_table1_mismatch(seed: int) -> MismatchV2:
    """Table I perturbed 3D corridor mismatch: 1.3-2.1x sway, 2.5 deg tilt, 0.65-1.15 m/s^2 wind."""
    rng = np.random.default_rng(int(seed) * 37 + 101)
    ang_t = float(rng.uniform(0.0, 2.0 * math.pi))
    ang_w = float(rng.uniform(0.0, 2.0 * math.pi))
    mag_w = float(rng.uniform(0.65, 1.15))
    return MismatchV2(
        mount_roll_deg=2.5 * math.cos(ang_t),
        mount_pitch_deg=2.5 * math.sin(ang_t),
        contact_damp=float(rng.uniform(0.20, 0.255)),
        aero_acc_xy=(mag_w * math.cos(ang_w), mag_w * math.sin(ang_w)),
        sway_scale=float(rng.uniform(1.3, 2.1)),
        wheel_slip=float(rng.uniform(0.04, 0.10)),
        obs_delay_mean_ms=12.0,
        obs_delay_std_ms=2.5,
        obs_drop_prob=0.03,
    )


def sample_stress_regime_mismatch(regime: str, seed: int) -> MismatchV2:
    """Table II S0-S6 stress suite mismatch definitions (exact Stage-1 v3 parity)."""
    rng = np.random.default_rng(int(seed) * 41 + 9200)
    ang_t = float(rng.uniform(0.0, 2.0 * math.pi))
    ang_w = float(rng.uniform(0.0, 2.0 * math.pi))
    ang_s = float(rng.uniform(0.0, 2.0 * math.pi))
    t_occ = float(rng.uniform(2.8, 4.2))

    base_mm = MismatchV2(
        contact_damp=0.228086 + float(rng.uniform(-0.025, 0.035)),
        sway_scale=float(rng.uniform(0.9, 1.4)),
        wheel_slip=float(rng.uniform(0.02, 0.08)),
        obs_delay_mean_ms=10.0,
        obs_delay_std_ms=2.0,
        obs_drop_prob=0.03,
    )
    if regime == "S0_Nominal_DR":
        return base_mm
    if regime == "S1_Bias_4.5deg":
        base_mm.mount_roll_deg = 4.5 * math.cos(ang_t)
        base_mm.mount_pitch_deg = 4.5 * math.sin(ang_t)
        return base_mm
    if regime == "S2_Bias_7.0deg_OOD":
        base_mm.mount_roll_deg = 7.0 * math.cos(ang_t)
        base_mm.mount_pitch_deg = 7.0 * math.sin(ang_t)
        return base_mm
    if regime == "S3_MidEp_Shock":
        base_mm.contact_damp = 0.228086
        base_mm.shock_time_s = 3.2
        base_mm.shock_roll_deg = 4.0 * math.cos(ang_s)
        base_mm.shock_pitch_deg = 4.0 * math.sin(ang_s)
        base_mm.shock_contact_damp = 0.228086 + 0.065
        base_mm.shock_aero_acc_xy = (0.95 * math.cos(ang_w), 0.95 * math.sin(ang_w))
        return base_mm
    if regime == "S4_Delay25_Occ160":
        base_mm.mount_roll_deg = 3.0 * math.cos(ang_t)
        base_mm.mount_pitch_deg = 3.0 * math.sin(ang_t)
        base_mm.aero_acc_xy = (0.95 * math.cos(ang_w), 0.95 * math.sin(ang_w))
        base_mm.obs_delay_mean_ms = 25.0
        base_mm.obs_delay_std_ms = 5.0
        base_mm.obs_drop_prob = 0.15
        base_mm.occlude_window_s = (t_occ, t_occ + 0.16)
        return base_mm
    if regime == "S5_ExtremeWind_Soft":
        base_mm.mount_roll_deg = 3.5 * math.cos(ang_t)
        base_mm.mount_pitch_deg = 3.5 * math.sin(ang_t)
        base_mm.contact_damp = 0.228086 + 0.075
        base_mm.aero_acc_xy = (1.55 * math.cos(ang_w), 1.55 * math.sin(ang_w))
        base_mm.sway_scale = 1.5
        return base_mm
    if regime == "S6_Coupled_All":
        base_mm.mount_roll_deg = 4.0 * math.cos(ang_t)
        base_mm.mount_pitch_deg = 4.0 * math.sin(ang_t)
        base_mm.contact_damp = 0.228086 + 0.070
        base_mm.arm_lag_steps = 2
        base_mm.pd_scale = 0.80
        base_mm.aero_acc_xy = (1.40 * math.cos(ang_w), 1.40 * math.sin(ang_w))
        base_mm.sway_scale = 1.5
        base_mm.obs_delay_mean_ms = 22.0
        base_mm.obs_delay_std_ms = 5.0
        base_mm.obs_drop_prob = 0.12
        base_mm.occlude_window_s = (t_occ, t_occ + 0.16)
        return base_mm
    raise ValueError(f"Unknown stress regime: {regime!r}")


STRESS_REGIMES = (
    "S0_Nominal_DR",
    "S1_Bias_4.5deg",
    "S2_Bias_7.0deg_OOD",
    "S3_MidEp_Shock",
    "S4_Delay25_Occ160",
    "S5_ExtremeWind_Soft",
    "S6_Coupled_All",
)


def _parallel_worker(job: dict[str, Any]) -> tuple[EpisodeResultV2, dict[str, Any]]:
    return run_episode_v2_twin(**job)


def run_benchmark_jobs(
    jobs: list[dict[str, Any]],
    *,
    workers: int = 16,
) -> list[tuple[EpisodeResultV2, dict[str, Any]]]:
    """Execute a batch of v2 real-twin episode jobs in parallel across CPU workers."""
    if workers <= 1 or len(jobs) <= 1:
        return [_parallel_worker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=int(workers)) as ex:
        return list(ex.map(_parallel_worker, jobs))
