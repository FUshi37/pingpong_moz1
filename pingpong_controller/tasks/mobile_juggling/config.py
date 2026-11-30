"""Verified hardware & simulation configuration for 7-DoF mobile paddle juggling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

HARDWARE_ID_PATH = Path(__file__).resolve().parent / "hardware_id_verified.json"
DEFAULT_XML_PATH = (
    Path(__file__).resolve().parents[2] / "tools" / "rl_sim" / "moz1_pd_1ms_v98.xml"
)


@dataclass(frozen=True)
class BaseHardwareParams:
    """Identified 4-wheel omnidirectional base FOPDT + asymmetric clamps + speed polytope."""

    delay_vx_s: float = 0.042644
    delay_vy_s: float = 0.042685
    delay_wz_s: float = 0.039186
    tc_vx_s: float = 0.091344
    tc_vy_s: float = 0.089524
    tc_wz_s: float = 0.085635
    gain_vx: float = 0.99693
    gain_vy: float = 0.99733
    gain_wz: float = 0.99861
    # Asymmetric acceleration / braking clamps (firmware + step-saturation verified)
    a_acc_x_m_s2: float = 2.48
    a_brake_x_m_s2: float = 2.55
    a_acc_y_m_s2: float = 2.48
    a_brake_y_m_s2: float = 2.52
    alpha_acc_rad_s2: float = 5.06
    alpha_brake_rad_s2: float = 5.30
    # 4-wheel omnidirectional speed polytope
    wheel_radius_m: float = 0.10
    wheel_half_xy_m: float = 0.2423
    yaw_wheel_gain: float = math.sqrt(2.0) * 0.2423 / 0.10  # 3.4266
    wheel_omega_safe_rad_s: float = 4.95
    v_axis_max_m_s: float = 0.70
    w_axis_max_rad_s: float = 1.445
    tested_v_max_m_s: float = 0.35
    tested_w_max_rad_s: float = 0.55
    control_dt_s: float = 0.02  # 50 Hz upper co-planner / base command


@dataclass(frozen=True)
class Arm7DoFParams:
    """Verified 7-DoF right-arm kinematics, PD gains, safety bounds, and W2 workspace."""

    # Validated high-manipulability safe workspace W2 (base-attached frame)
    x_min_m: float = -0.145
    x_max_m: float = 0.145
    y_min_m: float = -0.595
    y_max_m: float = -0.355
    z_min_m: float = 0.960
    z_max_m: float = 1.150
    # Verified nominal stationary hit center (from right_prepare FK & 336 real hits)
    nom_x_m: float = 0.000
    nom_y_m: float = -0.485
    nom_z_m: float = 1.040
    # Verified right-arm prepare pose placing right_ee_site near (0.0, -0.490, 1.026) m
    right_prepare_rad: Tuple[float, ...] = (
        0.2522139549255371,
        -0.47241276502609253,
        0.706763505935669,
        1.5368107557296753,
        1.053017258644104,
        -0.1519947648048401,
        0.12607072293758392,
    )
    fixed_pose_degrees: Tuple[float, ...] = (0.0, 60.0, -90.0, 30.0, 0.0, 0.0, 0.0, 40.0)
    # Verified calibrated PD / damping / armature parameters from hardware identification
    pd_kp: Tuple[float, ...] = (112320.0, 184320.0, 133650.0, 73200.0, 30420.0, 62100.0, 35100.0)
    pd_kd: Tuple[float, ...] = (9048.0, 9604.8, 9570.0, 4071.6, 3712.0, 5000.0, 2030.0)
    damping_scale: Tuple[float, ...] = (0.6084, 0.9984, 0.9984, 1.92, 0.58, 1.17, 0.78)
    armature_scale: Tuple[float, ...] = (0.4524, 1.65, 0.92, 1.22, 0.58, 0.5336, 0.58)
    vmax_deg_s: Tuple[float, ...] = (210.0, 210.0, 240.0, 240.0, 300.0, 300.0, 300.0)
    amax_deg_s2: Tuple[float, ...] = (1300.0, 1300.0, 1800.0, 3000.0, 3000.0, 3000.0, 3000.0)
    joint_margin_rad: float = 0.02
    racket_radius_m: float = 0.078
    racket_half_thickness_m: float = 0.003
    collision_segments: int = 16
    # Controllable paddle tilt & arm strike speed bounds
    max_tilt_deg: float = 7.0
    arm_vz_max_m_s: float = 1.35
    control_dt_s: float = 0.005  # 200 Hz low-level arm control


@dataclass(frozen=True)
class BallContactParams:
    """Calibrated 1 kHz ball flight & rubber contact parameters (from 336 real impacts)."""

    mass_kg: float = 0.004
    radius_m: float = 0.020
    gravity_m_s2: float = 9.80665
    drag_coeff_inv_m: float = 0.5 * 1.225 * 0.47 * (math.pi * 0.020**2) / 0.004  # ~0.0904 m^-1
    sim_dt_s: float = 0.001
    solver_iterations: int = 60
    solver_ls_iterations: int = 30
    # Calibrated ball-to-rubber contact pair (dampratio ~ 0.174 -> e_eff ~ 0.678 matching n=336 real hits)
    pair_solref_timeconst: float = 0.006836
    pair_solref_dampratio: float = 0.174
    pair_solimp: Tuple[float, ...] = (0.04, 0.7, 0.014298, 0.04, 8.021856)
    pair_friction: Tuple[float, ...] = (0.18, 0.18, 0.000154, 2.01e-5, 2.01e-5)
    pair_condim: int = 3
    restitution_mean: float = 0.678
    restitution_std: float = 0.0152
    tangential_transfer_alpha: float = 0.21
    nom_flight_time_s: float = 0.520
    min_flight_time_s: float = 0.44
    max_flight_time_s: float = 0.66


@dataclass(frozen=True)
class DisturbanceParams:
    """Hardware-calibrated chassis tilt sway, 90 Hz sensing delay/noise, and mounting bias."""

    idle_tilt_rms_deg: float = 0.13
    sway_freq_hz: float = 2.2
    sway_damping_ratio: float = 0.28
    sway_gain_deg_per_mps2: float = 0.42
    sway_gain_deg_per_radps2: float = 0.26
    obs_rate_hz: float = 90.0
    obs_delay_mean_s: float = 0.010
    obs_delay_jitter_s: float = 0.003
    obs_pos_noise_std_m: float = 0.0015
    # Low-level actuator / mounting mismatch defaults (swept in Exp 3)
    arm_cmd_delay_steps: int = 2  # 10 ms at 200 Hz
    mounting_bias_roll_deg: float = 0.0
    mounting_bias_pitch_deg: float = 0.0
    low_level_tilt_err_std_deg: float = 0.25
    low_level_pos_err_std_m: float = 0.004


@dataclass(frozen=True)
class MobileJugglingConfig:
    base: BaseHardwareParams = field(default_factory=BaseHardwareParams)
    arm: Arm7DoFParams = field(default_factory=Arm7DoFParams)
    ball: BallContactParams = field(default_factory=BallContactParams)
    dist: DisturbanceParams = field(default_factory=DisturbanceParams)


def clip_to_four_wheel_polytope(
    vx: float,
    vy: float,
    wz: float,
    base: BaseHardwareParams,
) -> Tuple[float, float, float]:
    """Project body-frame twist (vx, vy, wz) onto per-axis & 4-wheel speed polytope."""
    vx = max(-base.v_axis_max_m_s, min(base.v_axis_max_m_s, float(vx)))
    vy = max(-base.v_axis_max_m_s, min(base.v_axis_max_m_s, float(vy)))
    wz = max(-base.w_axis_max_rad_s, min(base.w_axis_max_rad_s, float(wz)))
    lin_term = (abs(vx) + abs(vy)) / (math.sqrt(2.0) * base.wheel_radius_m)
    yaw_term = base.yaw_wheel_gain * abs(wz)
    total = lin_term + yaw_term
    if total > base.wheel_omega_safe_rad_s and total > 1e-9:
        scale = base.wheel_omega_safe_rad_s / total
        vx *= scale
        vy *= scale
        wz *= scale
    return vx, vy, wz


def load_verified_config(
    hardware_json: Path = HARDWARE_ID_PATH,
    *,
    mounting_bias_roll_deg: float = 0.0,
    mounting_bias_pitch_deg: float = 0.0,
    arm_cmd_delay_steps: int = 2,
) -> MobileJugglingConfig:
    """Load config populated from audited physical hardware identification JSON."""
    if hardware_json.is_file():
        doc: Dict[str, Any] = json.loads(hardware_json.read_text(encoding="utf-8"))
        ax = doc["base_identification"]["axes"]
        diag = doc["base_identification"]["plateau_steady_coupling"]["diag_gains"]
        st = doc["stationary_real_juggling"]
        base = BaseHardwareParams(
            delay_vx_s=float(ax["vx"]["delay_s"]),
            delay_vy_s=float(ax["vy"]["delay_s"]),
            delay_wz_s=float(ax["wz"]["delay_s"]),
            tc_vx_s=float(ax["vx"]["time_constant_s"]),
            tc_vy_s=float(ax["vy"]["time_constant_s"]),
            tc_wz_s=float(ax["wz"]["time_constant_s"]),
            gain_vx=float(diag[0]),
            gain_vy=float(diag[1]),
            gain_wz=float(diag[2]),
        )
        ball = BallContactParams(
            restitution_mean=float(st["restitution_mean"]),
            restitution_std=float(st["restitution_std"]),
            nom_flight_time_s=float(st["bounce_period_mean_s"]),
        )
    else:
        base = BaseHardwareParams()
        ball = BallContactParams()
    dist = DisturbanceParams(
        mounting_bias_roll_deg=float(mounting_bias_roll_deg),
        mounting_bias_pitch_deg=float(mounting_bias_pitch_deg),
        arm_cmd_delay_steps=int(arm_cmd_delay_steps),
    )
    return MobileJugglingConfig(base=base, arm=Arm7DoFParams(), ball=ball, dist=dist)
