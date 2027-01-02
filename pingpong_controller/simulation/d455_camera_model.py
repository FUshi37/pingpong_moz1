"""Data-validated Intel RealSense D455 ball observation simulator (JAX + NumPy parity).

Calibrated directly against 70 dual-sensor (D455 + Mocap) real-robot juggling runs
(`record_new8/9`, `probe_20261028`, `V325`, `V325u416`; 15,784 moving sweet-zone frames).

Models all measured real-hardware camera observation failure modes and error statistics:
  1. Exact 3D Left-IR / Right-IR stereo projection (Scheme-A Head-1=33 deg or Legacy 40 deg),
     including 95 mm stereo baseline overlap blind strip and FOV border clipping.
  2. Empirical near-field stereo failure cliff (<325 mm: 100%, 325-350 mm: ~50%, >=365 mm: 0%).
  3. Camera-frame anisotropic, depth-scaled AR(1) correlated residual process with
     heavy-tailed Student-t innovations, (Yc, Zc) coupling, and rare outlier glitches.
  4. Per-frame exposure/timing jitter along ball velocity + per-episode static hand-eye
     translation/rotation bias + uncalibrated clock shift dt*.
  5. Realistic asynchronous 90 Hz (or 60 Hz) capture clock, pipeline transport latency
     (capture_to_result ~8-15 ms), single-frame drops (~10-12%), and multi-frame burst
     dropouts (25-140 ms) via a Markov burst state.

Designed for zero-recompile JAX/MJX vectorized training (via scalar `dr_scale` in [0, 1.5])
and identical pure-NumPy evaluation on CPU MuJoCo or real Mocap ground-truth trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except Exception:  # pragma: no cover - allows pure-NumPy host import without JAX
    jax = None
    jnp = None


# ---------------------------------------------------------------------------
# Calibrated Camera Extrinsics (XML World Frame: z_world = z_base_link + 0.100 m)
# Derived from eye_hand_result_848_undistorted.json (calibrated at Head-1=40 deg)
# and MOZ1 head22 kinematics (LegWaist=[0, 60, -90, 30, 0, 0] deg, Head-0=0 deg).
# ---------------------------------------------------------------------------

# Scheme A+ unified Head-1 = 33.0 deg (Left-IR optical frame in XML world coordinates).
# Keeps 100.0% full-cycle FOV across [0.90, 1.48] m (51..129 px bottom impact margin + 91 px
# top apex margin at 1.400 m / 40.6 cm rise / 576 ms) and z_cam >= 449..493 mm (>380 mm cliff).
SCHEME_A_HEAD1_DEG = 33.0
SCHEME_A_T_WORLD_IR1 = np.array(
    [
        [-0.999936, 0.008558, 0.007373, 0.047600],
        [-0.001586, 0.539868, -0.841748, -0.071670],
        [-0.011185, -0.841706, -0.539820, 1.523170],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

# Legacy Head-1 = 40.0 deg (for validation against historical 2026-10/11 dual-sensor runs).
LEGACY_HEAD1_DEG = 40.0
LEGACY_T_WORLD_IR1 = np.array(
    [
        [-0.999936, 0.008558, 0.007373, 0.047600],
        [-0.000200, 0.638410, -0.769700, -0.073600],
        [-0.011300, -0.769610, -0.638420, 1.511400],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

# Unified Scheme-A juggling geometry (XML world frame; subtract 0.100 m for base_link).
SCHEME_A_RIGHT_SITE_M = np.array([-0.200, -0.580, 0.970], dtype=np.float32)
SCHEME_A_LEFT_SITE_M = np.array([+0.200, -0.580, 0.970], dtype=np.float32)
SCHEME_A_RIGHT_PREPARE_DEG = np.array(
    [21.1171, -29.9255, 30.4363, 57.4959, 51.0555, -21.7698, 26.9267],
    dtype=np.float32,
)
SCHEME_A_APEX_TARGET_M = 1.400  # contact z = 0.9935 m -> dH = 0.4065 m -> T_fly = 576 ms
SCHEME_A_APEX_BAND_M = (1.360, 1.440)  # T_fly in [547 ms, 603 ms]


@dataclass(frozen=True)
class D455CameraConfig:
    """Distribution parameters for the D455 camera simulator (SI units: m, s, rad)."""

    # Optical intrinsics (848x480 Left-IR + 95 mm stereo baseline)
    width: float = 848.0
    height: float = 480.0
    fx: float = 424.0
    fy: float = 424.0
    cx: float = 424.0
    cy: float = 240.0
    baseline_m: float = 0.095
    ball_radius_m: float = 0.020
    edge_margin_px: float = 12.0  # contour/ellipse edge rejection margin

    # Capture rate & policy control tick
    obs_hz: float = 90.0
    control_dt_s: float = 0.005  # 200 Hz policy tick
    ring_len: int = 12  # covers up to 55 ms true-ball history at 200 Hz

    # Empirical near-field stereo cliff & far cutoff (meters, ball center Z_cam)
    cliff_midpoint_m: float = 0.338  # ~50% invalid at 338 mm
    cliff_slope_m: float = 0.0055  # 325mm -> ~91-100%, 350mm -> ~10%, 365mm -> <1%
    cliff_hard_min_m: float = 0.325  # 100% invalid below 325 mm
    max_depth_m: float = 1.800  # covers Scheme-A juggling + incoming human tosses up to 1.8 m

    # Camera-frame noise at reference depth Z_ref = 0.50 m (stationary marginal std, meters)
    # Real data (23 v1.5 runs, moving sweet-zone):
    #   RAW:  std_cam = [2.55, 3.33, 3.07] mm, AR(1) rho = [0.716, 0.693, 0.728], corr_yz = 0.391
    #   PROC: std_cam = [2.05, 3.21, 2.74] mm, AR(1) rho = [0.909, 0.789, 0.812], corr_yz = 0.727
    z_ref_m: float = 0.500
    sigma_cam_range_lo_m: tuple[float, float, float] = (0.0018, 0.0025, 0.0022)
    sigma_cam_range_hi_m: tuple[float, float, float] = (0.0032, 0.0040, 0.0038)
    depth_power_z: float = 1.3

    # Temporal AR(1) correlation (per 90 Hz frame; adjusted automatically for 60 Hz via rho^(90/hz))
    rho_range_lo: tuple[float, float, float] = (0.68, 0.68, 0.70)
    rho_range_hi: tuple[float, float, float] = (0.88, 0.85, 0.86)
    corr_yz_range: tuple[float, float] = (0.35, 0.68)

    # Heavy tails (Student-t df nu=4.5 -> kurtosis ~ 6-10; plus rare 0.3% outlier glitch)
    student_t_df: float = 4.5
    glitch_prob: float = 0.003
    glitch_std_m: tuple[float, float, float] = (0.005, 0.010, 0.012)

    # Per-frame exposure/timestamp jitter along velocity vector (seconds)
    frame_time_jitter_std_s: float = 0.0005

    # Per-episode static calibration / extrinsic bias (meters & degrees)
    # Calibrated to Dec-31 real dual-arm robot logs (dx=-12mm [-20..-5], dz=-26mm [-32..-22]; pitch=+2.36deg modeled in dr_gravity)
    bias_x_half_m: float = 0.015
    bias_y_half_m: float = 0.010
    bias_z_range_m: tuple[float, float] = (-0.034, 0.008)
    mount_rot_std_deg: float = 0.5  # +-0.85 deg hand-eye / head-joint backlash (gravity pitch already in dr_gravity)

    # Transport / compute pipeline latency (Dec-31 fresh arrival med=6.1ms, p95=9.1ms; older logs up to 15ms)
    pipe_latency_range_s: tuple[float, float] = (0.005, 0.015)
    pipe_jitter_std_s: float = 0.0020
    # Uncalibrated clock shift dt*: t_true = t_meas + dt* => reported_age = true_age + dt*
    # Real data: dt* in [-2, +7] ms (med +3 ms)
    clock_shift_range_s: tuple[float, float] = (-0.002, 0.007)

    # Sweet-zone dropouts (calibrated to v1.5 runs: ~9-11% single drops + 0.2-0.7% burst enter)
    single_drop_prob_range: tuple[float, float] = (0.05, 0.11)
    burst_enter_prob_range: tuple[float, float] = (0.0015, 0.0065)
    burst_len_frames_range: tuple[int, int] = (2, 7)  # 22-78 ms at 90 Hz

    # Whether reported age in obs includes pipeline latency (True = real ROS stamp age,
    # False = zero-at-arrival hidden latency). Randomizable via mix_age_mode_prob.
    report_true_pipeline_age: bool = True
    # Optional fraction of episodes simulating ballistic de-aging (like query_observation_snapshot)
    deage_mode_prob: float = 0.0


def _small_rot_matrix_np(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _small_rot_matrix_jax(angles):
    rx, ry, rz = angles[0], angles[1], angles[2]
    cx, sx = jnp.cos(rx), jnp.sin(rx)
    cy, sy = jnp.cos(ry), jnp.sin(ry)
    cz, sz = jnp.cos(rz), jnp.sin(rz)
    Rx = jnp.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=jnp.float32)
    Ry = jnp.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=jnp.float32)
    Rz = jnp.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    return Rz @ Ry @ Rx


def _cholesky_3x3_corr_yz(corr_yz, xp):
    """Lower-triangular Cholesky factor for [[1,0,0],[0,1,r],[0,r,1]]."""
    r = xp.clip(corr_yz, -0.95, 0.95)
    s = xp.sqrt(xp.maximum(1.0 - r * r, 1e-6))
    return xp.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, r, s]],
        dtype=xp.float32,
    )


class D455EpisodeParams(NamedTuple):
    """Per-episode sampled physical camera/noise parameters (JAX-pytree compatible)."""

    R_world_cam: object  # (3, 3) float32
    p_cam_world: object  # (3,) float32
    bias_world: object  # (3,) float32
    sigma_cam: object  # (3,) float32 stationary marginal std at z_ref
    rho: object  # (3,) float32 per-frame AR(1) coeff
    innov_L: object  # (3, 3) float32 unit-variance innovation Cholesky (already scaled by sqrt(1-rho^2)*sigma)
    pipe_latency_s: object  # () float32
    clock_shift_s: object  # () float32
    single_drop_prob: object  # () float32
    burst_enter_prob: object  # () float32
    burst_len_mean: object  # () float32
    dr_scale: object  # () float32
    obs_hz: object = 90.0  # () float32 per-episode capture rate (e.g., 90.0 or 60.0 Hz, zero-recompile!)


class D455CameraState(NamedTuple):
    """Mutable per-step camera simulator state (JAX-pytree compatible)."""

    params: D455EpisodeParams
    pos_ring: object  # (ring_len, 3) float32 true ball pos at past 200Hz ticks (idx 0 = newest)
    vel_ring: object  # (ring_len, 3) float32 true ball vel at past 200Hz ticks
    ar1_err_cam: object  # (3,) float32 current AR(1) residual in camera frame
    phase_acc: object  # () float32 fractional frame accumulator [0, 1)
    burst_rem: object  # () int32 remaining dropped camera frames in current burst
    last_valid_pos: object  # (3,) float32
    last_valid_age_s: object  # () float32
    has_valid: object  # () bool


# ---------------------------------------------------------------------------
# JAX Implementation (vmap / jit friendly, zero Python control flow)
# ---------------------------------------------------------------------------

def sample_episode_params_jax(
    key,
    T_world_ir1,
    cfg: D455CameraConfig,
    dr_scale,
    obs_hz_override=None,
) -> D455EpisodeParams:
    s = jnp.asarray(dr_scale, dtype=jnp.float32)
    eff_hz = jnp.asarray(cfg.obs_hz, dtype=jnp.float32) if obs_hz_override is None else jnp.asarray(obs_hz_override, dtype=jnp.float32)
    u = jax.random.uniform(key, (20,), dtype=jnp.float32)

    R_base = jnp.asarray(T_world_ir1[:3, :3], dtype=jnp.float32)
    p_base = jnp.asarray(T_world_ir1[:3, 3], dtype=jnp.float32)

    # Small mount angle error (+-mount_rot_std_deg * sqrt(3))
    rot_rad = math.radians(cfg.mount_rot_std_deg) * jnp.sqrt(3.0) * (u[0:3] * 2.0 - 1.0) * s
    R_world_cam = R_base @ _small_rot_matrix_jax(rot_rad)

    # Static translation bias
    bx = (u[3] * 2.0 - 1.0) * cfg.bias_x_half_m * s
    by = (u[4] * 2.0 - 1.0) * cfg.bias_y_half_m * s
    bz = (cfg.bias_z_range_m[0] + u[5] * (cfg.bias_z_range_m[1] - cfg.bias_z_range_m[0])) * s
    bias_world = jnp.stack([bx, by, bz]).astype(jnp.float32)

    # Stationary camera-frame std at z_ref
    slo = jnp.asarray(cfg.sigma_cam_range_lo_m, dtype=jnp.float32)
    shi = jnp.asarray(cfg.sigma_cam_range_hi_m, dtype=jnp.float32)
    sigma_cam = (slo + u[6:9] * (shi - slo)) * s

    # Per-frame AR(1) rho (adjusted dynamically for per-episode frame rate, e.g. 60 Hz vs 90 Hz)
    rlo = jnp.asarray(cfg.rho_range_lo, dtype=jnp.float32)
    rhi = jnp.asarray(cfg.rho_range_hi, dtype=jnp.float32)
    rho_90 = rlo + u[9:12] * (rhi - rlo)
    rate_exp = jnp.float32(90.0) / jnp.maximum(eff_hz, jnp.float32(1.0))
    rho = jnp.power(jnp.clip(rho_90, 0.0, 0.98), rate_exp)

    # (Yc, Zc) innovation correlation
    corr_yz = cfg.corr_yz_range[0] + u[12] * (cfg.corr_yz_range[1] - cfg.corr_yz_range[0])
    L_corr = _cholesky_3x3_corr_yz(corr_yz, jnp)
    innov_scale = sigma_cam * jnp.sqrt(jnp.maximum(1.0 - rho * rho, 1e-4))
    innov_L = innov_scale[:, None] * L_corr

    # Pipeline latency & uncalibrated clock shift
    p_lo, p_hi = cfg.pipe_latency_range_s
    pipe_latency_s = (p_lo + u[13] * (p_hi - p_lo)) * jnp.minimum(s, 1.25)
    c_lo, c_hi = cfg.clock_shift_range_s
    clock_shift_s = (c_lo + u[14] * (c_hi - c_lo)) * s

    # Dropout parameters
    sd_lo, sd_hi = cfg.single_drop_prob_range
    single_drop_prob = jnp.clip((sd_lo + u[15] * (sd_hi - sd_lo)) * s, 0.0, 0.5)
    be_lo, be_hi = cfg.burst_enter_prob_range
    burst_enter_prob = jnp.clip((be_lo + u[16] * (be_hi - be_lo)) * s, 0.0, 0.15)
    bl_lo, bl_hi = cfg.burst_len_frames_range
    burst_len_mean = jnp.asarray(bl_lo, dtype=jnp.float32) + u[17] * float(bl_hi - bl_lo)

    return D455EpisodeParams(
        R_world_cam=R_world_cam,
        p_cam_world=p_base,
        bias_world=bias_world,
        sigma_cam=sigma_cam,
        rho=rho,
        innov_L=innov_L,
        pipe_latency_s=pipe_latency_s,
        clock_shift_s=clock_shift_s,
        single_drop_prob=single_drop_prob,
        burst_enter_prob=burst_enter_prob,
        burst_len_mean=burst_len_mean,
        dr_scale=s,
        obs_hz=eff_hz,
    )


def init_camera_state_jax(
    key,
    init_ball_pos,
    init_ball_vel,
    T_world_ir1,
    cfg: D455CameraConfig,
    dr_scale=1.0,
    obs_hz_override=None,
) -> D455CameraState:
    k_ep, k_ph, k_err = jax.random.split(key, 3)
    params = sample_episode_params_jax(k_ep, T_world_ir1, cfg, dr_scale, obs_hz_override=obs_hz_override)
    pos0 = jnp.asarray(init_ball_pos, dtype=jnp.float32).reshape(3)
    vel0 = jnp.asarray(init_ball_vel, dtype=jnp.float32).reshape(3)
    dt = float(cfg.control_dt_s)
    # Back-propagate exact ballistic arc when the ball starts already in flight (human toss / air start)
    # so capture-latency ring & initial measurement match true flying trajectory rather than zero velocity!
    taus = jnp.arange(cfg.ring_len, dtype=jnp.float32) * dt
    g_vec = jnp.array([0.0, 0.0, -9.81], dtype=jnp.float32)
    moving = jnp.sum(vel0 * vel0) > jnp.float32(1e-4)
    bp_pos = pos0[None, :] - vel0[None, :] * taus[:, None] + 0.5 * g_vec[None, :] * (taus[:, None] ** 2)
    bp_vel = vel0[None, :] - g_vec[None, :] * taus[:, None]
    pos_ring = jnp.where(moving, bp_pos, jnp.broadcast_to(pos0, (cfg.ring_len, 3)))
    vel_ring = jnp.where(moving, bp_vel, jnp.broadcast_to(vel0, (cfg.ring_len, 3)))
    phase0 = jax.random.uniform(k_ph, (), dtype=jnp.float32)
    ar1_0 = params.sigma_cam * jax.random.normal(k_err, (3,), dtype=jnp.float32)
    # At t=0 on a moving toss, the latest camera frame was captured `pipe_latency_s` ago!
    lat0 = jnp.where(moving, params.pipe_latency_s, jnp.float32(0.0))
    p_cap0 = pos0 - vel0 * lat0 + 0.5 * g_vec * (lat0 * lat0)
    init_meas = p_cap0 + params.bias_world + params.R_world_cam @ ar1_0
    init_age = jnp.maximum(params.pipe_latency_s + params.clock_shift_s, jnp.float32(0.0)) if cfg.report_true_pipeline_age else jnp.float32(0.0)
    return D455CameraState(
        params=params,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        ar1_err_cam=ar1_0,
        phase_acc=phase0,
        burst_rem=jnp.asarray(0, dtype=jnp.int32),
        last_valid_pos=init_meas,
        last_valid_age_s=init_age,
        has_valid=jnp.asarray(True),
    )


def build_backprop_obs_history_jax(
    key,
    cam_state: D455CameraState,
    pos0,
    vel0,
    n_ticks: int,
    cfg: D455CameraConfig,
):
    """Build realistic back-propagated ZOH camera history `(n_ticks, 3)` and ages `(n_ticks,)` for a flying ball.

    For stationary placed balls (`||vel0||^2 <= 1e-4`), returns identical copies of `last_valid_pos`.
    For in-flight human tosses, simulates realistic quantized capture timestamps at `params.obs_hz`
    with `pipe_latency_s`, `bias_world`, and depth-scaled camera noise along the preceding ballistic arc.
    Index 0 = newest (t=0), index k = k*dt earlier.
    """
    p = cam_state.params
    dt = float(cfg.control_dt_s)
    pos0 = jnp.asarray(pos0, dtype=jnp.float32).reshape(3)
    vel0 = jnp.asarray(vel0, dtype=jnp.float32).reshape(3)
    g_vec = jnp.array([0.0, 0.0, -9.81], dtype=jnp.float32)
    moving = jnp.sum(vel0 * vel0) > jnp.float32(1e-4)

    frame_dt = jnp.float32(1.0) / jnp.maximum(p.obs_hz, jnp.float32(1.0))
    # Sub-frame elapsed time since last frame arrived at t=0: phase_acc / obs_hz in [0, frame_dt)
    age_since_arr0 = cam_state.phase_acc * frame_dt
    tick_t = jnp.arange(n_ticks, dtype=jnp.float32) * dt  # time before t=0 (k=0 -> 0s, k=7 -> 35ms)
    # Quantize each past tick to the most recent camera frame arrival at or before (-tick_t)
    # Frame arrivals occur at t_arr = -age_since_arr0 - m * frame_dt, m = 0, 1, 2, ...
    # For tick at -tick_t, we need -age_since_arr0 - m*frame_dt <= -tick_t => m = ceil((tick_t - age_since_arr0)/frame_dt)
    m_idx = jnp.maximum(jnp.ceil((tick_t - age_since_arr0) / frame_dt), jnp.float32(0.0))
    arr_before_0 = age_since_arr0 + m_idx * frame_dt  # >= tick_t
    zoh_hold_s = jnp.maximum(arr_before_0 - tick_t, jnp.float32(0.0))
    # Capture occurred `pipe_latency_s` before arrival -> `cap_before_0` seconds before t=0
    cap_before_0 = arr_before_0 + p.pipe_latency_s
    p_cap = pos0[None, :] - vel0[None, :] * cap_before_0[:, None] + 0.5 * g_vec[None, :] * (cap_before_0[:, None] ** 2)

    # Correlated noise around cam_state.ar1_err_cam (shared per frame index m_idx -> realistic ZOH!)
    n_noise = jax.random.normal(key, (n_ticks, 3), dtype=jnp.float32)
    m_int = jnp.clip(m_idx.astype(jnp.int32), 0, n_ticks - 1)
    # Frame m=0 uses exact cam_state.ar1_err_cam; older frames blend toward independent stationary draws
    rho_m = jnp.power(p.rho[None, :], m_idx[:, None])
    ar1_per_m = rho_m * cam_state.ar1_err_cam[None, :] + jnp.sqrt(jnp.maximum(1.0 - rho_m * rho_m, 1e-4)) * (p.sigma_cam[None, :] * n_noise[m_int])
    meas_hist = p_cap + p.bias_world[None, :] + jnp.einsum("ij,kj->ki", p.R_world_cam, ar1_per_m)

    base_age = jnp.maximum(p.pipe_latency_s + p.clock_shift_s, jnp.float32(0.0)) if cfg.report_true_pipeline_age else jnp.float32(0.0)
    age_hist = base_age + zoh_hold_s

    flat_pos = jnp.broadcast_to(cam_state.last_valid_pos[None, :], (n_ticks, 3))
    flat_age = jnp.full((n_ticks,), cam_state.last_valid_age_s, dtype=jnp.float32)
    return jnp.where(moving, meas_hist, flat_pos), jnp.where(moving, age_hist, flat_age)


def _student_t_unit_var_jax(key, shape, df: float):
    """Draw unit-variance Student-t samples (df > 2)."""
    k_z, k_g = jax.random.split(key)
    z = jax.random.normal(k_z, shape, dtype=jnp.float32)
    if df <= 2.5 or df > 100.0:
        return z
    half_df = 0.5 * float(df)
    g = jax.random.gamma(k_g, half_df, shape=shape, dtype=jnp.float32)
    chi2 = jnp.maximum(2.0 * g, 1e-4)
    # Var(t_df) = df / (df - 2) -> rescale to unit variance
    t_raw = z * jnp.sqrt(float(df) / chi2)
    unit_scale = math.sqrt((float(df) - 2.0) / float(df))
    return jnp.clip(t_raw * unit_scale, -8.0, 8.0)


def step_camera_observation_jax(
    key,
    state: D455CameraState,
    true_ball_pos,
    true_ball_vel,
    cfg: D455CameraConfig,
):
    """Advance camera simulator by one 200 Hz control tick (cfg.control_dt_s).

    Returns:
        new_state: D455CameraState
        meas_pos: (3,) float32 world ball position (new measurement if observed else held last_valid_pos)
        meas_age_s: () float32 reported age [s] of `meas_pos`
        observed: () bool True iff a fresh VALID camera frame arrived on this tick
        diagnostics: dict of auxiliary scalars (z_cam_m, in_fov, cliff_drop, sweet_drop)
    """
    p = state.params
    dt = float(cfg.control_dt_s)
    pos_now = jnp.asarray(true_ball_pos, dtype=jnp.float32).reshape(3)
    vel_now = jnp.asarray(true_ball_vel, dtype=jnp.float32).reshape(3)

    # 1. Push current true ball state into 200 Hz ring buffer (index 0 = current tick)
    pos_ring = jnp.concatenate([pos_now[None, :], state.pos_ring[:-1]], axis=0)
    vel_ring = jnp.concatenate([vel_now[None, :], state.vel_ring[:-1]], axis=0)

    # 2. Advance fractional camera frame clock using dynamic per-episode obs_hz (e.g. 90 Hz or 60 Hz)
    step_inc = p.obs_hz * dt
    next_acc = state.phase_acc + step_inc
    frame_due = next_acc >= 1.0
    new_phase = next_acc - jnp.floor(next_acc)
    # Sub-tick capture arrival offset within this 5 ms control tick [0, dt)
    sub_tick_s = jnp.where(frame_due, (new_phase / jnp.maximum(step_inc, jnp.float32(1e-6))) * dt, 0.0)

    k_lat, k_t, k_gl, k_tj, k_drop = jax.random.split(key, 5)
    u_drop = jax.random.uniform(k_drop, (5,), dtype=jnp.float32)

    # 3. Sample exact delayed capture time t_cap = t_now - (pipe_latency + jitter + sub_tick)
    lat_jitter = cfg.pipe_jitter_std_s * jnp.minimum(p.dr_scale, 1.25) * jax.random.normal(k_lat, (), dtype=jnp.float32)
    true_age_s = jnp.clip(p.pipe_latency_s + lat_jitter + sub_tick_s, 0.0, (cfg.ring_len - 1.01) * dt)

    # Interpolate true ball pos/vel at t_cap from ring buffer
    idx_f = true_age_s / dt
    idx0 = jnp.clip(jnp.floor(idx_f).astype(jnp.int32), 0, cfg.ring_len - 2)
    frac = idx_f - idx0.astype(jnp.float32)
    pos_cap = (1.0 - frac) * pos_ring[idx0] + frac * pos_ring[idx0 + 1]
    vel_cap = (1.0 - frac) * vel_ring[idx0] + frac * vel_ring[idx0 + 1]

    # Per-frame exposure/timing jitter shifts observed position along true velocity
    dt_jitter = cfg.frame_time_jitter_std_s * p.dr_scale * jax.random.normal(k_tj, (), dtype=jnp.float32)
    pos_cap_jit = pos_cap + vel_cap * dt_jitter

    # 4. Project into Left-IR camera frame & check FOV + 95 mm stereo overlap + near cliff
    p_cam = p.R_world_cam.T @ (pos_cap_jit - p.p_cam_world)
    z_cam = p_cam[2]
    z_safe = jnp.maximum(z_cam, 0.05)
    u_L = cfg.fx * p_cam[0] / z_safe + cfg.cx
    v_L = cfg.fy * p_cam[1] / z_safe + cfg.cy
    disp = cfg.fx * cfg.baseline_m / z_safe
    u_R = u_L - disp
    r_px = cfg.fx * cfg.ball_radius_m / z_safe
    # Allow slight partial border visibility like real detector (edge_margin_px)
    in_fov = (
        (z_cam > 0.15)
        & (z_cam <= cfg.max_depth_m)
        & (u_R >= cfg.edge_margin_px)
        & (u_L <= cfg.width - cfg.edge_margin_px)
        & (v_L >= cfg.edge_margin_px)
        & (v_L <= cfg.height - cfg.edge_margin_px)
    )

    # Empirical near-field stereo failure cliff
    p_cliff = jnp.where(
        z_cam < cfg.cliff_hard_min_m,
        1.0,
        jax.nn.sigmoid((cfg.cliff_midpoint_m - z_cam) / cfg.cliff_slope_m),
    )
    # Apply cliff only when dr_scale > 0 (keeps clean dr_scale=0 deterministic if desired)
    cliff_drop = (p.dr_scale > 0.0) & (u_drop[0] < p_cliff)

    # 5. Sweet-zone single-frame & Markov burst dropout (advances only on frame_due)
    in_burst = state.burst_rem > 0
    enter_burst = (~in_burst) & (u_drop[1] < p.burst_enter_prob)
    bl_lo, bl_hi = cfg.burst_len_frames_range
    sampled_burst = jnp.clip(
        jnp.rint(float(bl_lo) + u_drop[2] * jnp.maximum(p.burst_len_mean - float(bl_lo), 1.0) * 1.5).astype(jnp.int32),
        bl_lo,
        bl_hi,
    )
    burst_rem_if_due = jnp.where(
        in_burst,
        jnp.maximum(state.burst_rem - 1, 0),
        jnp.where(enter_burst, sampled_burst - 1, 0),
    )
    new_burst_rem = jnp.where(frame_due, burst_rem_if_due, state.burst_rem)
    burst_drop = in_burst | enter_burst
    single_drop = u_drop[3] < p.single_drop_prob
    sweet_drop = burst_drop | single_drop

    # Only gate FOV/cliff when dr_scale > 0 so clean baseline stays pure
    phys_drop = (p.dr_scale > 0.0) & ((~in_fov) | cliff_drop)
    frame_valid = frame_due & (~phys_drop) & (~sweet_drop)

    # 6. Update AR(1) correlated heavy-tailed camera-frame noise on every camera frame
    z_ratio = jnp.clip(z_safe / cfg.z_ref_m, 0.65, 2.2)
    depth_scale_vec = jnp.array([z_ratio, z_ratio, jnp.power(z_ratio, cfg.depth_power_z)], dtype=jnp.float32)
    z_t = _student_t_unit_var_jax(k_t, (3,), cfg.student_t_df)
    innov_cam = (p.innov_L @ z_t) * depth_scale_vec
    next_ar1 = p.rho * state.ar1_err_cam + innov_cam
    new_ar1 = jnp.where(frame_due, next_ar1, state.ar1_err_cam)

    # Rare isolated outlier glitch (does NOT persist into AR(1) state)
    is_glitch = (p.dr_scale > 0.0) & (u_drop[4] < (cfg.glitch_prob * p.dr_scale))
    glitch_vec = jnp.asarray(cfg.glitch_std_m, dtype=jnp.float32) * p.dr_scale * jax.random.normal(k_gl, (3,), dtype=jnp.float32)
    err_cam_total = new_ar1 + jnp.where(is_glitch, glitch_vec, 0.0)

    # Rotate camera-frame error to world frame + add static calibration bias
    fresh_pos = pos_cap_jit + p.bias_world + (p.R_world_cam @ err_cam_total)

    # Reported age at arrival: true_age_s + clock_shift_s (since t_meas = t_true - dt*)
    if cfg.report_true_pipeline_age:
        fresh_age = jnp.maximum(true_age_s + p.clock_shift_s, 0.0)
    else:
        fresh_age = jnp.asarray(0.0, dtype=jnp.float32)

    held_age = state.last_valid_age_s + dt
    meas_pos = jnp.where(frame_valid, fresh_pos, state.last_valid_pos)
    meas_age_s = jnp.where(frame_valid, fresh_age, held_age)
    has_valid = state.has_valid | frame_valid

    new_state = D455CameraState(
        params=p,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        ar1_err_cam=new_ar1,
        phase_acc=new_phase,
        burst_rem=new_burst_rem,
        last_valid_pos=meas_pos,
        last_valid_age_s=meas_age_s,
        has_valid=has_valid,
    )
    diag = {
        "z_cam_m": z_cam,
        "in_fov": in_fov,
        "cliff_drop": cliff_drop,
        "sweet_drop": sweet_drop,
        "true_age_s": true_age_s,
        "u_L": u_L,
        "v_L": v_L,
        "u_R": u_R,
        "r_px": r_px,
    }
    return new_state, meas_pos, meas_age_s, frame_valid, diag


# ---------------------------------------------------------------------------
# Pure-NumPy Mirror (for CPU MuJoCo evaluation & real-data validation)
# ---------------------------------------------------------------------------

def sample_episode_params_np(
    rng: np.random.Generator,
    T_world_ir1: np.ndarray,
    cfg: D455CameraConfig,
    dr_scale: float = 1.0,
    obs_hz_override: float | None = None,
) -> D455EpisodeParams:
    s = float(dr_scale)
    eff_hz = float(cfg.obs_hz if obs_hz_override is None else obs_hz_override)
    u = rng.uniform(0.0, 1.0, size=(20,)).astype(np.float32)

    R_base = np.asarray(T_world_ir1[:3, :3], dtype=np.float32)
    p_base = np.asarray(T_world_ir1[:3, 3], dtype=np.float32)
    rot_rad = math.radians(cfg.mount_rot_std_deg) * math.sqrt(3.0) * (u[0:3] * 2.0 - 1.0) * s
    R_world_cam = (R_base @ _small_rot_matrix_np(float(rot_rad[0]), float(rot_rad[1]), float(rot_rad[2]))).astype(np.float32)

    bx = float((u[3] * 2.0 - 1.0) * cfg.bias_x_half_m * s)
    by = float((u[4] * 2.0 - 1.0) * cfg.bias_y_half_m * s)
    bz = float((cfg.bias_z_range_m[0] + u[5] * (cfg.bias_z_range_m[1] - cfg.bias_z_range_m[0])) * s)
    bias_world = np.array([bx, by, bz], dtype=np.float32)

    slo = np.asarray(cfg.sigma_cam_range_lo_m, dtype=np.float32)
    shi = np.asarray(cfg.sigma_cam_range_hi_m, dtype=np.float32)
    sigma_cam = ((slo + u[6:9] * (shi - slo)) * s).astype(np.float32)

    rlo = np.asarray(cfg.rho_range_lo, dtype=np.float32)
    rhi = np.asarray(cfg.rho_range_hi, dtype=np.float32)
    rho_90 = rlo + u[9:12] * (rhi - rlo)
    rate_exp = 90.0 / max(eff_hz, 1.0)
    rho = np.power(np.clip(rho_90, 0.0, 0.98), rate_exp).astype(np.float32)

    corr_yz = float(cfg.corr_yz_range[0] + u[12] * (cfg.corr_yz_range[1] - cfg.corr_yz_range[0]))
    L_corr = _cholesky_3x3_corr_yz(np.float32(corr_yz), np)
    innov_scale = sigma_cam * np.sqrt(np.maximum(1.0 - rho * rho, 1e-4))
    innov_L = (innov_scale[:, None] * L_corr).astype(np.float32)

    p_lo, p_hi = cfg.pipe_latency_range_s
    pipe_latency_s = np.float32((p_lo + float(u[13]) * (p_hi - p_lo)) * min(s, 1.25))
    c_lo, c_hi = cfg.clock_shift_range_s
    clock_shift_s = np.float32((c_lo + float(u[14]) * (c_hi - c_lo)) * s)

    sd_lo, sd_hi = cfg.single_drop_prob_range
    single_drop_prob = np.float32(np.clip((sd_lo + float(u[15]) * (sd_hi - sd_lo)) * s, 0.0, 0.5))
    be_lo, be_hi = cfg.burst_enter_prob_range
    burst_enter_prob = np.float32(np.clip((be_lo + float(u[16]) * (be_hi - be_lo)) * s, 0.0, 0.15))
    bl_lo, bl_hi = cfg.burst_len_frames_range
    burst_len_mean = np.float32(bl_lo + float(u[17]) * (bl_hi - bl_lo))

    return D455EpisodeParams(
        R_world_cam=R_world_cam,
        p_cam_world=p_base,
        bias_world=bias_world,
        sigma_cam=sigma_cam,
        rho=rho,
        innov_L=innov_L,
        pipe_latency_s=pipe_latency_s,
        clock_shift_s=clock_shift_s,
        single_drop_prob=single_drop_prob,
        burst_enter_prob=burst_enter_prob,
        burst_len_mean=burst_len_mean,
        dr_scale=np.float32(s),
        obs_hz=np.float32(eff_hz),
    )


def init_camera_state_np(
    rng: np.random.Generator,
    init_ball_pos: np.ndarray,
    init_ball_vel: np.ndarray,
    T_world_ir1: np.ndarray,
    cfg: D455CameraConfig,
    dr_scale: float = 1.0,
    obs_hz_override: float | None = None,
) -> D455CameraState:
    params = sample_episode_params_np(rng, T_world_ir1, cfg, dr_scale, obs_hz_override=obs_hz_override)
    pos0 = np.asarray(init_ball_pos, dtype=np.float32).reshape(3)
    vel0 = np.asarray(init_ball_vel, dtype=np.float32).reshape(3)
    dt = float(cfg.control_dt_s)
    moving = float(np.sum(vel0 * vel0)) > 1e-4
    g_vec = np.array([0.0, 0.0, -9.81], dtype=np.float32)
    if moving:
        taus = np.arange(cfg.ring_len, dtype=np.float32) * dt
        pos_ring = (pos0[None, :] - vel0[None, :] * taus[:, None] + 0.5 * g_vec[None, :] * (taus[:, None] ** 2)).astype(np.float32)
        vel_ring = (vel0[None, :] - g_vec[None, :] * taus[:, None]).astype(np.float32)
    else:
        pos_ring = np.broadcast_to(pos0, (cfg.ring_len, 3)).copy()
        vel_ring = np.broadcast_to(vel0, (cfg.ring_len, 3)).copy()
    phase0 = np.float32(rng.uniform(0.0, 1.0))
    ar1_0 = (params.sigma_cam * rng.standard_normal(3).astype(np.float32)).astype(np.float32)
    lat0 = float(params.pipe_latency_s) if moving else 0.0
    p_cap0 = (pos0 - vel0 * lat0 + 0.5 * g_vec * (lat0 * lat0)).astype(np.float32)
    init_meas = (p_cap0 + params.bias_world + params.R_world_cam @ ar1_0).astype(np.float32)
    init_age = np.float32(max(float(params.pipe_latency_s) + float(params.clock_shift_s), 0.0)) if cfg.report_true_pipeline_age else np.float32(0.0)
    return D455CameraState(
        params=params,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        ar1_err_cam=ar1_0,
        phase_acc=phase0,
        burst_rem=np.int32(0),
        last_valid_pos=init_meas,
        last_valid_age_s=init_age,
        has_valid=True,
    )


def _student_t_unit_var_np(rng: np.random.Generator, size: int, df: float) -> np.ndarray:
    z = rng.standard_normal(size).astype(np.float32)
    if df <= 2.5 or df > 100.0:
        return z
    g = rng.gamma(0.5 * float(df), 1.0, size=size).astype(np.float32)
    chi2 = np.maximum(2.0 * g, 1e-4)
    t_raw = z * np.sqrt(float(df) / chi2)
    unit_scale = math.sqrt((float(df) - 2.0) / float(df))
    return np.clip(t_raw * unit_scale, -8.0, 8.0).astype(np.float32)


def step_camera_observation_np(
    rng: np.random.Generator,
    state: D455CameraState,
    true_ball_pos: np.ndarray,
    true_ball_vel: np.ndarray,
    cfg: D455CameraConfig,
):
    p = state.params
    dt = float(cfg.control_dt_s)
    pos_now = np.asarray(true_ball_pos, dtype=np.float32).reshape(3)
    vel_now = np.asarray(true_ball_vel, dtype=np.float32).reshape(3)

    pos_ring = np.vstack([pos_now[None, :], state.pos_ring[:-1]])
    vel_ring = np.vstack([vel_now[None, :], state.vel_ring[:-1]])

    step_inc = float(p.obs_hz) * dt
    next_acc = float(state.phase_acc) + step_inc
    frame_due = next_acc >= 1.0
    new_phase = np.float32(next_acc - math.floor(next_acc))
    sub_tick_s = (float(new_phase) / max(step_inc, 1e-6)) * dt if frame_due else 0.0

    u_drop = rng.uniform(0.0, 1.0, size=(5,))
    s = float(p.dr_scale)
    lat_jitter = cfg.pipe_jitter_std_s * min(s, 1.25) * float(rng.standard_normal())
    true_age_s = float(np.clip(float(p.pipe_latency_s) + lat_jitter + sub_tick_s, 0.0, (cfg.ring_len - 1.01) * dt))

    idx_f = true_age_s / dt
    idx0 = min(max(int(math.floor(idx_f)), 0), cfg.ring_len - 2)
    frac = idx_f - idx0
    pos_cap = ((1.0 - frac) * pos_ring[idx0] + frac * pos_ring[idx0 + 1]).astype(np.float32)
    vel_cap = ((1.0 - frac) * vel_ring[idx0] + frac * vel_ring[idx0 + 1]).astype(np.float32)

    dt_jitter = cfg.frame_time_jitter_std_s * s * float(rng.standard_normal())
    pos_cap_jit = (pos_cap + vel_cap * np.float32(dt_jitter)).astype(np.float32)

    p_cam = p.R_world_cam.T @ (pos_cap_jit - p.p_cam_world)
    z_cam = float(p_cam[2])
    z_safe = max(z_cam, 0.05)
    u_L = cfg.fx * float(p_cam[0]) / z_safe + cfg.cx
    v_L = cfg.fy * float(p_cam[1]) / z_safe + cfg.cy
    disp = cfg.fx * cfg.baseline_m / z_safe
    u_R = u_L - disp
    in_fov = bool(
        (z_cam > 0.15)
        and (z_cam <= cfg.max_depth_m)
        and (u_R >= cfg.edge_margin_px)
        and (u_L <= cfg.width - cfg.edge_margin_px)
        and (v_L >= cfg.edge_margin_px)
        and (v_L <= cfg.height - cfg.edge_margin_px)
    )

    if z_cam < cfg.cliff_hard_min_m:
        p_cliff = 1.0
    else:
        arg = np.clip((cfg.cliff_midpoint_m - z_cam) / cfg.cliff_slope_m, -40.0, 40.0)
        p_cliff = float(1.0 / (1.0 + math.exp(-arg)))
    cliff_drop = (s > 0.0) and (float(u_drop[0]) < p_cliff)

    in_burst = int(state.burst_rem) > 0
    enter_burst = (not in_burst) and (float(u_drop[1]) < float(p.burst_enter_prob))
    bl_lo, bl_hi = cfg.burst_len_frames_range
    sampled_burst = int(
        np.clip(round(bl_lo + float(u_drop[2]) * max(float(p.burst_len_mean) - bl_lo, 1.0) * 1.5), bl_lo, bl_hi)
    )
    if frame_due:
        if in_burst:
            new_burst_rem = np.int32(max(int(state.burst_rem) - 1, 0))
        elif enter_burst:
            new_burst_rem = np.int32(sampled_burst - 1)
        else:
            new_burst_rem = np.int32(0)
    else:
        new_burst_rem = state.burst_rem

    burst_drop = in_burst or enter_burst
    single_drop = float(u_drop[3]) < float(p.single_drop_prob)
    sweet_drop = burst_drop or single_drop
    phys_drop = (s > 0.0) and ((not in_fov) or cliff_drop)
    frame_valid = bool(frame_due and (not phys_drop) and (not sweet_drop))

    z_ratio = float(np.clip(z_safe / cfg.z_ref_m, 0.65, 2.2))
    depth_scale_vec = np.array([z_ratio, z_ratio, z_ratio ** cfg.depth_power_z], dtype=np.float32)
    z_t = _student_t_unit_var_np(rng, 3, cfg.student_t_df)
    innov_cam = (p.innov_L @ z_t) * depth_scale_vec
    new_ar1 = (p.rho * state.ar1_err_cam + innov_cam).astype(np.float32) if frame_due else state.ar1_err_cam

    is_glitch = (s > 0.0) and (float(u_drop[4]) < (cfg.glitch_prob * s))
    glitch_vec = (
        np.asarray(cfg.glitch_std_m, dtype=np.float32) * np.float32(s) * rng.standard_normal(3).astype(np.float32)
        if is_glitch
        else np.zeros(3, dtype=np.float32)
    )
    err_cam_total = new_ar1 + glitch_vec
    fresh_pos = (pos_cap_jit + p.bias_world + (p.R_world_cam @ err_cam_total)).astype(np.float32)

    fresh_age = max(true_age_s + float(p.clock_shift_s), 0.0) if cfg.report_true_pipeline_age else 0.0
    held_age = float(state.last_valid_age_s) + dt
    meas_pos = fresh_pos if frame_valid else state.last_valid_pos
    meas_age_s = np.float32(fresh_age if frame_valid else held_age)

    new_state = D455CameraState(
        params=p,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        ar1_err_cam=new_ar1,
        phase_acc=new_phase,
        burst_rem=new_burst_rem,
        last_valid_pos=meas_pos,
        last_valid_age_s=meas_age_s,
        has_valid=bool(state.has_valid or frame_valid),
    )
    diag = {
        "z_cam_m": z_cam,
        "in_fov": in_fov,
        "cliff_drop": cliff_drop,
        "sweet_drop": sweet_drop,
        "true_age_s": true_age_s,
        "u_L": u_L,
        "v_L": v_L,
        "u_R": u_R,
    }
    return new_state, meas_pos, meas_age_s, frame_valid, diag
