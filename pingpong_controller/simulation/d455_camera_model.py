"""Data-validated Intel RealSense D455 ball observation simulator (JAX + NumPy parity).

Calibrated directly against 70 dual-sensor (D455 + Mocap) real-robot juggling runs
(`record_new8/9`, `probe_20261028`, `V325`, `V325u416`; 15,784 moving sweet-zone frames),
extended with exact moving-base + yaw + 2.2 Hz swaying head-mounted camera kinematics
for single-arm 3-DoF mobile juggling (`mobile_rss_v6_d455`).

Models all measured real-hardware camera observation failure modes and error statistics:
  1. Exact 3D Left-IR / Right-IR stereo projection (Scheme-A Head-1=33 deg or Legacy 40 deg),
     including 95 mm stereo baseline overlap blind strip and FOV border clipping.
  2. Empirical near-field stereo failure cliff (<325 mm: 100%, 325-350 mm: ~50%, >=365 mm: 0%).
  3. Camera-frame anisotropic, depth-scaled AR(1) correlated residual process with
     heavy-tailed Student-t innovations, (Yc, Zc) coupling, and rare outlier glitches.
  4. Per-frame exposure/timing jitter along ball velocity + per-episode static hand-eye
     translation/rotation bias + uncalibrated clock shift dt* + uncompensated head sway parallax.
  5. Realistic asynchronous 90 Hz / 60 Hz capture clock, pipeline transport latency
     (8-20 ms + 2.2 ms jitter matching real 15.3 ms med / 25.8 ms p99 arrival),
     single-frame drops (5-11%), Markov burst dropouts (22-78 ms), and external blackout windows.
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


def compute_head_local_ir1(
    T_world_ir1: np.ndarray,
    head_pos_nom: np.ndarray,
    head_mat_nom: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact rigid transform `(R_head_ir1, p_head_ir1)` of IR1 inside `head22` at q_base=0."""
    R_h0 = np.asarray(head_mat_nom, dtype=np.float64).reshape(3, 3)
    p_h0 = np.asarray(head_pos_nom, dtype=np.float64).reshape(3)
    R_w = np.asarray(T_world_ir1[:3, :3], dtype=np.float64)
    p_w = np.asarray(T_world_ir1[:3, 3], dtype=np.float64)
    R_head_ir1 = (R_h0.T @ R_w).astype(np.float32)
    p_head_ir1 = (R_h0.T @ (p_w - p_h0)).astype(np.float32)
    return R_head_ir1, p_head_ir1


@dataclass(frozen=True)
class D455CameraConfig:
    """Distribution parameters for the hardware-calibrated D455 camera simulator (SI: m, s, rad)."""

    # Optical intrinsics (848x480 Left-IR + 95 mm stereo baseline)
    width: float = 848.0
    height: float = 480.0
    fx: float = 424.0
    fy: float = 424.0
    cx: float = 424.0
    cy: float = 240.0
    baseline_m: float = 0.095
    ball_radius_m: float = 0.020
    edge_margin_px: float = 12.0

    # Capture rate & policy control tick
    obs_hz: float = 90.0
    control_dt_s: float = 0.005  # 200 Hz policy tick
    ring_len: int = 14  # covers up to 65 ms history at 200 Hz

    # Empirical near-field stereo cliff & far cutoff (meters, ball center Z_cam)
    cliff_midpoint_m: float = 0.338
    cliff_slope_m: float = 0.0055
    cliff_hard_min_m: float = 0.325
    max_depth_m: float = 1.800

    # Camera-frame noise at reference depth Z_ref = 0.50 m (stationary marginal std, meters)
    z_ref_m: float = 0.500
    sigma_cam_range_lo_m: tuple[float, float, float] = (0.0018, 0.0025, 0.0022)
    sigma_cam_range_hi_m: tuple[float, float, float] = (0.0032, 0.0040, 0.0038)
    depth_power_z: float = 1.3

    # Temporal AR(1) correlation (per 90 Hz frame; auto-scaled via rho^(90/hz) for 60 Hz)
    rho_range_lo: tuple[float, float, float] = (0.68, 0.68, 0.70)
    rho_range_hi: tuple[float, float, float] = (0.88, 0.85, 0.86)
    corr_yz_range: tuple[float, float] = (0.35, 0.68)

    # Heavy tails (Student-t df=4.5 + 0.3% isolated outlier glitches)
    student_t_df: float = 4.5
    glitch_prob: float = 0.003
    glitch_std_m: tuple[float, float, float] = (0.005, 0.010, 0.012)

    # Per-frame exposure/timing jitter along velocity vector (seconds)
    frame_time_jitter_std_s: float = 0.0005

    # Per-episode static hand-eye calibration bias (body frame meters & degrees)
    bias_x_half_m: float = 0.006
    bias_y_half_m: float = 0.010
    bias_z_range_m: tuple[float, float] = (-0.018, 0.012)
    mount_rot_std_deg: float = 0.5

    # Transport / compute pipeline latency (real D455 fresh arrival med=15.3 ms, p90=17.8 ms, p99=25.8 ms)
    pipe_latency_range_s: tuple[float, float] = (0.008, 0.020)
    pipe_jitter_std_s: float = 0.0022
    clock_shift_range_s: tuple[float, float] = (-0.002, 0.007)

    # Sweet-zone dropouts (~5-11% single drops + 0.15-0.65% Markov burst drops of 2-7 frames)
    single_drop_prob_range: tuple[float, float] = (0.05, 0.11)
    burst_enter_prob_range: tuple[float, float] = (0.0015, 0.0065)
    burst_len_frames_range: tuple[int, int] = (2, 7)

    report_true_pipeline_age: bool = True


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
    r = xp.clip(corr_yz, -0.95, 0.95)
    s = xp.sqrt(xp.maximum(1.0 - r * r, 1e-6))
    return xp.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, r, s]],
        dtype=xp.float32,
    )


def _orthonormalize_rot_jax(R):
    c0 = R[:, 0]
    c0 = c0 / jnp.maximum(jnp.linalg.norm(c0), jnp.float32(1e-8))
    c1 = R[:, 1] - jnp.dot(R[:, 1], c0) * c0
    c1 = c1 / jnp.maximum(jnp.linalg.norm(c1), jnp.float32(1e-8))
    c2 = jnp.cross(c0, c1)
    return jnp.stack([c0, c1, c2], axis=1)


def _orthonormalize_rot_np(R: np.ndarray) -> np.ndarray:
    c0 = R[:, 0].astype(np.float64)
    c0 /= max(float(np.linalg.norm(c0)), 1e-9)
    c1 = R[:, 1].astype(np.float64) - float(np.dot(R[:, 1], c0)) * c0
    c1 /= max(float(np.linalg.norm(c1)), 1e-9)
    c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=1).astype(np.float32)


class D455MobileEpisodeParams(NamedTuple):
    """Per-episode sampled head-mounted mobile D455 parameters (JAX-pytree compatible)."""

    R_head_ir1: object       # (3, 3) float32 IR1 optical frame inside head22
    p_head_ir1: object       # (3,)   float32 IR1 origin inside head22
    R_base_ir1: object       # (3, 3) float32 nominal static calibrated IR1 rotation in base frame
    p_base_ir1: object       # (3,)   float32 nominal static calibrated IR1 origin in base frame
    R_mount_err: object      # (3, 3) float32 static hand-eye / head-backlash rotation error
    bias_body: object        # (3,)   float32 static hand-eye translation bias in body frame
    sigma_cam: object        # (3,)   float32 stationary marginal std at z_ref
    rho: object              # (3,)   float32 per-frame AR(1) coeff
    innov_L: object          # (3, 3) float32 innovation Cholesky scaled by sqrt(1-rho^2)*sigma
    pipe_latency_s: object   # ()     float32
    clock_shift_s: object    # ()     float32
    single_drop_prob: object # ()     float32
    burst_enter_prob: object # ()     float32
    burst_len_mean: object   # ()     float32
    dr_scale: object         # ()     float32 (0.0 = clean Mocap anchor, 1.0 = nominal D455, 1.25 = stress)
    obs_hz: object           # ()     float32 (90.0 or 60.0 Hz)


class D455MobileCameraState(NamedTuple):
    """Mutable per-step moving-base head-mounted D455 camera state (JAX-pytree compatible)."""

    params: D455MobileEpisodeParams
    pos_ring: object        # (ring_len, 3)    float32 true ball pos world
    vel_ring: object        # (ring_len, 3)    float32 true ball vel world
    head_pos_ring: object   # (ring_len, 3)    float32 true head22 pos world
    head_rot_ring: object   # (ring_len, 3, 3) float32 true head22 rot world
    base_pose_ring: object  # (ring_len, 3)    float32 true [bx, by, psi]
    ar1_err_cam: object     # (3,) float32
    phase_acc: object       # ()   float32
    burst_rem: object       # ()   int32
    last_valid_pos: object  # (3,) float32 last valid world ball pos
    last_valid_age_s: object  # () float32
    has_valid: object       # ()   bool


# ---------------------------------------------------------------------------
# JAX Implementation (zero Python control flow, vmap/jit compatible)
# ---------------------------------------------------------------------------


def _student_t_unit_var_jax(key, shape, df: float):
    k_z, k_g = jax.random.split(key)
    z = jax.random.normal(k_z, shape, dtype=jnp.float32)
    if df <= 2.5 or df > 100.0:
        return z
    g = jax.random.gamma(k_g, 0.5 * float(df), shape=shape, dtype=jnp.float32)
    chi2 = jnp.maximum(2.0 * g, 1e-4)
    t_raw = z * jnp.sqrt(float(df) / chi2)
    unit_scale = math.sqrt((float(df) - 2.0) / float(df))
    return jnp.clip(t_raw * unit_scale, -8.0, 8.0)


def sample_mobile_episode_params_jax(
    key,
    T_base_ir1,
    R_head_ir1,
    p_head_ir1,
    cfg: D455CameraConfig,
    dr_scale,
    obs_hz_override=None,
) -> D455MobileEpisodeParams:
    s = jnp.asarray(dr_scale, dtype=jnp.float32)
    eff_hz = jnp.asarray(cfg.obs_hz, dtype=jnp.float32) if obs_hz_override is None else jnp.asarray(obs_hz_override, dtype=jnp.float32)
    u = jax.random.uniform(key, (20,), dtype=jnp.float32)

    R_base = jnp.asarray(T_base_ir1[:3, :3], dtype=jnp.float32)
    p_base = jnp.asarray(T_base_ir1[:3, 3], dtype=jnp.float32)
    rot_rad = math.radians(cfg.mount_rot_std_deg) * jnp.sqrt(3.0) * (u[0:3] * 2.0 - 1.0) * s
    R_mount_err = _small_rot_matrix_jax(rot_rad)

    bx = (u[3] * 2.0 - 1.0) * cfg.bias_x_half_m * s
    by = (u[4] * 2.0 - 1.0) * cfg.bias_y_half_m * s
    bz = (cfg.bias_z_range_m[0] + u[5] * (cfg.bias_z_range_m[1] - cfg.bias_z_range_m[0])) * s
    bias_body = jnp.stack([bx, by, bz]).astype(jnp.float32)

    slo = jnp.asarray(cfg.sigma_cam_range_lo_m, dtype=jnp.float32)
    shi = jnp.asarray(cfg.sigma_cam_range_hi_m, dtype=jnp.float32)
    sigma_cam = (slo + u[6:9] * (shi - slo)) * s

    rlo = jnp.asarray(cfg.rho_range_lo, dtype=jnp.float32)
    rhi = jnp.asarray(cfg.rho_range_hi, dtype=jnp.float32)
    rho_90 = rlo + u[9:12] * (rhi - rlo)
    rate_exp = jnp.float32(90.0) / jnp.maximum(eff_hz, jnp.float32(1.0))
    rho = jnp.power(jnp.clip(rho_90, 0.0, 0.98), rate_exp)

    corr_yz = cfg.corr_yz_range[0] + u[12] * (cfg.corr_yz_range[1] - cfg.corr_yz_range[0])
    L_corr = _cholesky_3x3_corr_yz(corr_yz, jnp)
    innov_scale = sigma_cam * jnp.sqrt(jnp.maximum(1.0 - rho * rho, 1e-4))
    innov_L = innov_scale[:, None] * L_corr

    p_lo, p_hi = cfg.pipe_latency_range_s
    pipe_latency_s = (p_lo + u[13] * (p_hi - p_lo)) * jnp.minimum(s, 1.25)
    c_lo, c_hi = cfg.clock_shift_range_s
    clock_shift_s = (c_lo + u[14] * (c_hi - c_lo)) * s

    sd_lo, sd_hi = cfg.single_drop_prob_range
    single_drop_prob = jnp.clip((sd_lo + u[15] * (sd_hi - sd_lo)) * s, 0.0, 0.5)
    be_lo, be_hi = cfg.burst_enter_prob_range
    burst_enter_prob = jnp.clip((be_lo + u[16] * (be_hi - be_lo)) * s, 0.0, 0.15)
    bl_lo, bl_hi = cfg.burst_len_frames_range
    burst_len_mean = jnp.asarray(bl_lo, dtype=jnp.float32) + u[17] * float(bl_hi - bl_lo)

    return D455MobileEpisodeParams(
        R_head_ir1=jnp.asarray(R_head_ir1, dtype=jnp.float32),
        p_head_ir1=jnp.asarray(p_head_ir1, dtype=jnp.float32),
        R_base_ir1=R_base,
        p_base_ir1=p_base,
        R_mount_err=R_mount_err,
        bias_body=bias_body,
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


def init_mobile_camera_state_jax(
    key,
    init_ball_pos,
    init_ball_vel,
    head_pos0,
    head_rot0,
    base_pose0,
    T_base_ir1,
    R_head_ir1,
    p_head_ir1,
    cfg: D455CameraConfig,
    dr_scale=1.0,
    obs_hz_override=None,
) -> D455MobileCameraState:
    k_ep, k_ph, k_err = jax.random.split(key, 3)
    params = sample_mobile_episode_params_jax(
        k_ep, T_base_ir1, R_head_ir1, p_head_ir1, cfg, dr_scale, obs_hz_override=obs_hz_override
    )
    pos0 = jnp.asarray(init_ball_pos, dtype=jnp.float32).reshape(3)
    vel0 = jnp.asarray(init_ball_vel, dtype=jnp.float32).reshape(3)
    hp0 = jnp.asarray(head_pos0, dtype=jnp.float32).reshape(3)
    hr0 = jnp.asarray(head_rot0, dtype=jnp.float32).reshape(3, 3)
    bp0 = jnp.asarray(base_pose0, dtype=jnp.float32).reshape(3)

    dt = float(cfg.control_dt_s)
    taus = jnp.arange(cfg.ring_len, dtype=jnp.float32) * dt
    g_vec = jnp.array([0.0, 0.0, -9.81], dtype=jnp.float32)
    moving = jnp.sum(vel0 * vel0) > jnp.float32(1e-4)
    bp_pos = pos0[None, :] - vel0[None, :] * taus[:, None] + 0.5 * g_vec[None, :] * (taus[:, None] ** 2)
    bp_vel = vel0[None, :] - g_vec[None, :] * taus[:, None]
    pos_ring = jnp.where(moving, bp_pos, jnp.broadcast_to(pos0, (cfg.ring_len, 3)))
    vel_ring = jnp.where(moving, bp_vel, jnp.broadcast_to(vel0, (cfg.ring_len, 3)))
    head_pos_ring = jnp.broadcast_to(hp0[None, :], (cfg.ring_len, 3))
    head_rot_ring = jnp.broadcast_to(hr0[None, :, :], (cfg.ring_len, 3, 3))
    base_pose_ring = jnp.broadcast_to(bp0[None, :], (cfg.ring_len, 3))

    phase0 = jax.random.uniform(k_ph, (), dtype=jnp.float32)
    ar1_0 = params.sigma_cam * jax.random.normal(k_err, (3,), dtype=jnp.float32)
    lat0 = jnp.where(moving, params.pipe_latency_s, jnp.float32(0.0))
    p_cap0 = pos0 - vel0 * lat0 + 0.5 * g_vec * (lat0 * lat0)
    # Transform initial camera-frame error + body bias cleanly into world frame at bp0
    c0, s0 = jnp.cos(bp0[2]), jnp.sin(bp0[2])
    err_body0 = params.bias_body + jnp.matmul(params.R_base_ir1, ar1_0, precision=jax.lax.Precision.HIGHEST)
    err_w0 = jnp.array([c0 * err_body0[0] - s0 * err_body0[1], s0 * err_body0[0] + c0 * err_body0[1], err_body0[2]], dtype=jnp.float32)
    init_meas = jnp.where(params.dr_scale > 0.0, p_cap0 + err_w0, p_cap0)
    init_age = jnp.where(
        (params.dr_scale > 0.0) & cfg.report_true_pipeline_age,
        jnp.maximum(params.pipe_latency_s + params.clock_shift_s, jnp.float32(0.0)),
        jnp.float32(0.0),
    )
    return D455MobileCameraState(
        params=params,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        head_pos_ring=head_pos_ring,
        head_rot_ring=head_rot_ring,
        base_pose_ring=base_pose_ring,
        ar1_err_cam=ar1_0,
        phase_acc=phase0,
        burst_rem=jnp.asarray(0, dtype=jnp.int32),
        last_valid_pos=init_meas,
        last_valid_age_s=init_age,
        has_valid=jnp.asarray(True),
    )


def step_mobile_camera_observation_jax(
    key,
    state: D455MobileCameraState,
    true_ball_pos_w,
    true_ball_vel_w,
    head_pos_w,
    head_rot_w,
    base_pose_xypsi,
    cfg: D455CameraConfig,
    ext_occluded=False,
):
    """Advance head-mounted mobile D455 simulator by one 200 Hz control tick."""
    p = state.params
    dt = float(cfg.control_dt_s)
    pos_now = jnp.asarray(true_ball_pos_w, dtype=jnp.float32).reshape(3)
    vel_now = jnp.asarray(true_ball_vel_w, dtype=jnp.float32).reshape(3)
    hp_now = jnp.asarray(head_pos_w, dtype=jnp.float32).reshape(3)
    hr_now = jnp.asarray(head_rot_w, dtype=jnp.float32).reshape(3, 3)
    bp_now = jnp.asarray(base_pose_xypsi, dtype=jnp.float32).reshape(3)
    ext_occ = jnp.asarray(ext_occluded, dtype=jnp.bool_)

    # 1. Push true world states into 200 Hz ring buffers
    pos_ring = jnp.concatenate([pos_now[None, :], state.pos_ring[:-1]], axis=0)
    vel_ring = jnp.concatenate([vel_now[None, :], state.vel_ring[:-1]], axis=0)
    head_pos_ring = jnp.concatenate([hp_now[None, :], state.head_pos_ring[:-1]], axis=0)
    head_rot_ring = jnp.concatenate([hr_now[None, :, :], state.head_rot_ring[:-1]], axis=0)
    base_pose_ring = jnp.concatenate([bp_now[None, :], state.base_pose_ring[:-1]], axis=0)

    # 2. Asynchronous capture clock (90 Hz or 60 Hz)
    step_inc = p.obs_hz * dt
    next_acc = state.phase_acc + step_inc
    frame_due = next_acc >= 1.0
    new_phase = next_acc - jnp.floor(next_acc)
    sub_tick_s = jnp.where(frame_due, (new_phase / jnp.maximum(step_inc, jnp.float32(1e-6))) * dt, jnp.float32(0.0))

    k_lat, k_t, k_gl, k_tj, k_drop = jax.random.split(key, 5)
    u_drop = jax.random.uniform(k_drop, (5,), dtype=jnp.float32)

    # 3. Sample capture time t_cap = t_now - true_age_s & interpolate ball + head + base poses
    lat_jitter = cfg.pipe_jitter_std_s * jnp.minimum(p.dr_scale, 1.25) * jax.random.normal(k_lat, (), dtype=jnp.float32)
    true_age_s = jnp.clip(p.pipe_latency_s + lat_jitter + sub_tick_s, 0.0, (cfg.ring_len - 1.01) * dt)

    idx_f = true_age_s / dt
    idx0 = jnp.clip(jnp.floor(idx_f).astype(jnp.int32), 0, cfg.ring_len - 2)
    frac = idx_f - idx0.astype(jnp.float32)
    pos_cap = (1.0 - frac) * pos_ring[idx0] + frac * pos_ring[idx0 + 1]
    vel_cap = (1.0 - frac) * vel_ring[idx0] + frac * vel_ring[idx0 + 1]
    hp_cap = (1.0 - frac) * head_pos_ring[idx0] + frac * head_pos_ring[idx0 + 1]
    hr_cap = _orthonormalize_rot_jax((1.0 - frac) * head_rot_ring[idx0] + frac * head_rot_ring[idx0 + 1])
    bp0 = base_pose_ring[idx0]
    bp1 = base_pose_ring[idx0 + 1]
    bx_cap = (1.0 - frac) * bp0[0] + frac * bp1[0]
    by_cap = (1.0 - frac) * bp0[1] + frac * bp1[1]
    dpsi = jnp.arctan2(jnp.sin(bp1[2] - bp0[2]), jnp.cos(bp1[2] - bp0[2]))
    psi_cap = bp0[2] + frac * dpsi

    dt_jitter = cfg.frame_time_jitter_std_s * p.dr_scale * jax.random.normal(k_tj, (), dtype=jnp.float32)
    pos_cap_jit = pos_cap + vel_cap * dt_jitter

    # 4. Exact physical head-mounted IR1 camera pose at t_cap (includes translation, yaw, 2.2 Hz sway & floor tilt!)
    R_world_cam = jnp.matmul(hr_cap, p.R_head_ir1, precision=jax.lax.Precision.HIGHEST)
    p_world_cam = hp_cap + jnp.matmul(hr_cap, p.p_head_ir1, precision=jax.lax.Precision.HIGHEST)
    p_cam_true = jnp.matmul(R_world_cam.T, pos_cap_jit - p_world_cam, precision=jax.lax.Precision.HIGHEST)

    z_cam = p_cam_true[2]
    z_safe = jnp.maximum(z_cam, jnp.float32(0.05))
    u_L = cfg.fx * p_cam_true[0] / z_safe + cfg.cx
    v_L = cfg.fy * p_cam_true[1] / z_safe + cfg.cy
    disp = cfg.fx * cfg.baseline_m / z_safe
    u_R = u_L - disp
    in_fov = (
        (z_cam > 0.15)
        & (z_cam <= cfg.max_depth_m)
        & (u_R >= cfg.edge_margin_px)
        & (u_L <= cfg.width - cfg.edge_margin_px)
        & (v_L >= cfg.edge_margin_px)
        & (v_L <= cfg.height - cfg.edge_margin_px)
    )

    p_cliff = jnp.where(
        z_cam < cfg.cliff_hard_min_m,
        jnp.float32(1.0),
        jax.nn.sigmoid((cfg.cliff_midpoint_m - z_cam) / cfg.cliff_slope_m),
    )
    cliff_drop = (p.dr_scale > 0.0) & (u_drop[0] < p_cliff)

    # 5. Sweet-zone single-frame & Markov burst dropout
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
    sweet_drop = in_burst | enter_burst | (u_drop[3] < p.single_drop_prob)
    phys_drop = (p.dr_scale > 0.0) & ((~in_fov) | cliff_drop)
    frame_valid = frame_due & (~phys_drop) & (~sweet_drop) & (~ext_occ)

    # 6. Camera-frame AR(1) Student-t noise + rare glitch + uncompensated head-sway parallax
    z_ratio = jnp.clip(z_safe / cfg.z_ref_m, 0.65, 2.2)
    depth_scale_vec = jnp.array([z_ratio, z_ratio, jnp.power(z_ratio, cfg.depth_power_z)], dtype=jnp.float32)
    z_t = _student_t_unit_var_jax(k_t, (3,), cfg.student_t_df)
    innov_cam = jnp.matmul(p.innov_L, z_t, precision=jax.lax.Precision.HIGHEST) * depth_scale_vec
    next_ar1 = p.rho * state.ar1_err_cam + innov_cam
    new_ar1 = jnp.where(frame_due, next_ar1, state.ar1_err_cam)

    is_glitch = (p.dr_scale > 0.0) & (u_drop[4] < (cfg.glitch_prob * p.dr_scale))
    glitch_vec = jnp.asarray(cfg.glitch_std_m, dtype=jnp.float32) * p.dr_scale * jax.random.normal(k_gl, (3,), dtype=jnp.float32)
    err_cam_total = new_ar1 + jnp.where(is_glitch, glitch_vec, jnp.float32(0.0))

    # Map measured camera point back through static calibrated T_base_ir1 -> body -> world at (bx_cap, by_cap, psi_cap)
    p_cam_meas = jnp.matmul(p.R_mount_err, p_cam_true, precision=jax.lax.Precision.HIGHEST) + err_cam_total
    p_body_meas = jnp.matmul(p.R_base_ir1, p_cam_meas, precision=jax.lax.Precision.HIGHEST) + p.p_base_ir1 + p.bias_body
    c_cap, s_cap = jnp.cos(psi_cap), jnp.sin(psi_cap)
    fresh_pos_d455 = jnp.array(
        [
            bx_cap + c_cap * p_body_meas[0] - s_cap * p_body_meas[1],
            by_cap + s_cap * p_body_meas[0] + c_cap * p_body_meas[1],
            p_body_meas[2],
        ],
        dtype=jnp.float32,
    )
    # Clean Mocap anchor lane (dr_scale == 0.0) receives exact lag-free world position
    fresh_pos = jnp.where(p.dr_scale > 0.0, fresh_pos_d455, pos_cap_jit)
    fresh_age = jnp.where(
        (p.dr_scale > 0.0) & cfg.report_true_pipeline_age,
        jnp.maximum(true_age_s + p.clock_shift_s, jnp.float32(0.0)),
        jnp.float32(0.0),
    )

    held_age = state.last_valid_age_s + dt
    meas_pos = jnp.where(frame_valid, fresh_pos, state.last_valid_pos)
    meas_age_s = jnp.where(frame_valid, fresh_age, held_age)
    has_valid = state.has_valid | frame_valid

    new_state = D455MobileCameraState(
        params=p,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        head_pos_ring=head_pos_ring,
        head_rot_ring=head_rot_ring,
        base_pose_ring=base_pose_ring,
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
    }
    return new_state, meas_pos, meas_age_s, frame_valid, diag


# ---------------------------------------------------------------------------
# Pure-NumPy Mirror (for CPU MuJoCo v2 real-twin benchmark & Gate verification)
# ---------------------------------------------------------------------------


def _student_t_unit_var_np(rng: np.random.Generator, size: int, df: float) -> np.ndarray:
    z = rng.standard_normal(size).astype(np.float32)
    if df <= 2.5 or df > 100.0:
        return z
    g = rng.gamma(0.5 * float(df), 1.0, size=size).astype(np.float32)
    chi2 = np.maximum(2.0 * g, 1e-4)
    t_raw = z * np.sqrt(float(df) / chi2)
    unit_scale = math.sqrt((float(df) - 2.0) / float(df))
    return np.clip(t_raw * unit_scale, -8.0, 8.0).astype(np.float32)


def sample_mobile_episode_params_np(
    rng: np.random.Generator,
    T_base_ir1: np.ndarray,
    R_head_ir1: np.ndarray,
    p_head_ir1: np.ndarray,
    cfg: D455CameraConfig,
    dr_scale: float = 1.0,
    obs_hz_override: float | None = None,
) -> D455MobileEpisodeParams:
    s = float(dr_scale)
    eff_hz = float(cfg.obs_hz if obs_hz_override is None else obs_hz_override)
    u = rng.uniform(0.0, 1.0, size=(20,)).astype(np.float32)

    R_base = np.asarray(T_base_ir1[:3, :3], dtype=np.float32)
    p_base = np.asarray(T_base_ir1[:3, 3], dtype=np.float32)
    rot_rad = math.radians(cfg.mount_rot_std_deg) * math.sqrt(3.0) * (u[0:3] * 2.0 - 1.0) * s
    R_mount_err = _small_rot_matrix_np(float(rot_rad[0]), float(rot_rad[1]), float(rot_rad[2]))

    bx = float((u[3] * 2.0 - 1.0) * cfg.bias_x_half_m * s)
    by = float((u[4] * 2.0 - 1.0) * cfg.bias_y_half_m * s)
    bz = float((cfg.bias_z_range_m[0] + u[5] * (cfg.bias_z_range_m[1] - cfg.bias_z_range_m[0])) * s)
    bias_body = np.array([bx, by, bz], dtype=np.float32)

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

    return D455MobileEpisodeParams(
        R_head_ir1=np.asarray(R_head_ir1, dtype=np.float32),
        p_head_ir1=np.asarray(p_head_ir1, dtype=np.float32),
        R_base_ir1=R_base,
        p_base_ir1=p_base,
        R_mount_err=R_mount_err,
        bias_body=bias_body,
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


def init_mobile_camera_state_np(
    rng: np.random.Generator,
    init_ball_pos: np.ndarray,
    init_ball_vel: np.ndarray,
    head_pos0: np.ndarray,
    head_rot0: np.ndarray,
    base_pose0: np.ndarray,
    T_base_ir1: np.ndarray,
    R_head_ir1: np.ndarray,
    p_head_ir1: np.ndarray,
    cfg: D455CameraConfig,
    dr_scale: float = 1.0,
    obs_hz_override: float | None = None,
) -> D455MobileCameraState:
    params = sample_mobile_episode_params_np(
        rng, T_base_ir1, R_head_ir1, p_head_ir1, cfg, dr_scale, obs_hz_override=obs_hz_override
    )
    pos0 = np.asarray(init_ball_pos, dtype=np.float32).reshape(3)
    vel0 = np.asarray(init_ball_vel, dtype=np.float32).reshape(3)
    hp0 = np.asarray(head_pos0, dtype=np.float32).reshape(3)
    hr0 = np.asarray(head_rot0, dtype=np.float32).reshape(3, 3)
    bp0 = np.asarray(base_pose0, dtype=np.float32).reshape(3)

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

    head_pos_ring = np.broadcast_to(hp0[None, :], (cfg.ring_len, 3)).copy()
    head_rot_ring = np.broadcast_to(hr0[None, :, :], (cfg.ring_len, 3, 3)).copy()
    base_pose_ring = np.broadcast_to(bp0[None, :], (cfg.ring_len, 3)).copy()

    phase0 = np.float32(rng.uniform(0.0, 1.0))
    ar1_0 = (params.sigma_cam * rng.standard_normal(3).astype(np.float32)).astype(np.float32)
    lat0 = float(params.pipe_latency_s) if moving else 0.0
    p_cap0 = (pos0 - vel0 * lat0 + 0.5 * g_vec * (lat0 * lat0)).astype(np.float32)
    c0, s0 = math.cos(float(bp0[2])), math.sin(float(bp0[2]))
    err_body0 = params.bias_body + params.R_base_ir1 @ ar1_0
    err_w0 = np.array([c0 * err_body0[0] - s0 * err_body0[1], s0 * err_body0[0] + c0 * err_body0[1], err_body0[2]], dtype=np.float32)
    init_meas = (p_cap0 + err_w0).astype(np.float32) if float(params.dr_scale) > 0.0 else p_cap0
    init_age = np.float32(
        max(float(params.pipe_latency_s) + float(params.clock_shift_s), 0.0)
        if (float(params.dr_scale) > 0.0 and cfg.report_true_pipeline_age)
        else 0.0
    )
    return D455MobileCameraState(
        params=params,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        head_pos_ring=head_pos_ring,
        head_rot_ring=head_rot_ring,
        base_pose_ring=base_pose_ring,
        ar1_err_cam=ar1_0,
        phase_acc=phase0,
        burst_rem=np.int32(0),
        last_valid_pos=init_meas,
        last_valid_age_s=init_age,
        has_valid=True,
    )


def step_mobile_camera_observation_np(
    rng: np.random.Generator,
    state: D455MobileCameraState,
    true_ball_pos_w: np.ndarray,
    true_ball_vel_w: np.ndarray,
    head_pos_w: np.ndarray,
    head_rot_w: np.ndarray,
    base_pose_xypsi: np.ndarray,
    cfg: D455CameraConfig,
    ext_occluded: bool = False,
):
    p = state.params
    dt = float(cfg.control_dt_s)
    pos_now = np.asarray(true_ball_pos_w, dtype=np.float32).reshape(3)
    vel_now = np.asarray(true_ball_vel_w, dtype=np.float32).reshape(3)
    hp_now = np.asarray(head_pos_w, dtype=np.float32).reshape(3)
    hr_now = np.asarray(head_rot_w, dtype=np.float32).reshape(3, 3)
    bp_now = np.asarray(base_pose_xypsi, dtype=np.float32).reshape(3)

    pos_ring = np.vstack([pos_now[None, :], state.pos_ring[:-1]])
    vel_ring = np.vstack([vel_now[None, :], state.vel_ring[:-1]])
    head_pos_ring = np.vstack([hp_now[None, :], state.head_pos_ring[:-1]])
    head_rot_ring = np.concatenate([hr_now[None, :, :], state.head_rot_ring[:-1]], axis=0)
    base_pose_ring = np.vstack([bp_now[None, :], state.base_pose_ring[:-1]])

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
    hp_cap = ((1.0 - frac) * head_pos_ring[idx0] + frac * head_pos_ring[idx0 + 1]).astype(np.float32)
    hr_cap = _orthonormalize_rot_np((1.0 - frac) * head_rot_ring[idx0] + frac * head_rot_ring[idx0 + 1])
    bp0, bp1 = base_pose_ring[idx0], base_pose_ring[idx0 + 1]
    bx_cap = float((1.0 - frac) * bp0[0] + frac * bp1[0])
    by_cap = float((1.0 - frac) * bp0[1] + frac * bp1[1])
    dpsi = math.atan2(math.sin(float(bp1[2] - bp0[2])), math.cos(float(bp1[2] - bp0[2])))
    psi_cap = float(bp0[2]) + frac * dpsi

    dt_jitter = cfg.frame_time_jitter_std_s * s * float(rng.standard_normal())
    pos_cap_jit = (pos_cap + vel_cap * np.float32(dt_jitter)).astype(np.float32)

    R_world_cam = (hr_cap.astype(np.float64) @ p.R_head_ir1.astype(np.float64)).astype(np.float32)
    p_world_cam = (hp_cap.astype(np.float64) + hr_cap.astype(np.float64) @ p.p_head_ir1.astype(np.float64)).astype(np.float32)
    p_cam_true = (R_world_cam.T @ (pos_cap_jit - p_world_cam)).astype(np.float32)

    z_cam = float(p_cam_true[2])
    z_safe = max(z_cam, 0.05)
    u_L = cfg.fx * float(p_cam_true[0]) / z_safe + cfg.cx
    v_L = cfg.fy * float(p_cam_true[1]) / z_safe + cfg.cy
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
        arg = float(np.clip((cfg.cliff_midpoint_m - z_cam) / cfg.cliff_slope_m, -40.0, 40.0))
        p_cliff = 1.0 / (1.0 + math.exp(-arg))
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

    sweet_drop = in_burst or enter_burst or (float(u_drop[3]) < float(p.single_drop_prob))
    phys_drop = (s > 0.0) and ((not in_fov) or cliff_drop)
    frame_valid = bool(frame_due and (not phys_drop) and (not sweet_drop) and (not ext_occluded))

    z_ratio = float(np.clip(z_safe / cfg.z_ref_m, 0.65, 2.2))
    depth_scale_vec = np.array([z_ratio, z_ratio, z_ratio**cfg.depth_power_z], dtype=np.float32)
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

    p_cam_meas = (p.R_mount_err @ p_cam_true + err_cam_total).astype(np.float32)
    p_body_meas = (p.R_base_ir1 @ p_cam_meas + p.p_base_ir1 + p.bias_body).astype(np.float32)
    c_cap, s_cap = math.cos(psi_cap), math.sin(psi_cap)
    fresh_pos_d455 = np.array(
        [
            bx_cap + c_cap * float(p_body_meas[0]) - s_cap * float(p_body_meas[1]),
            by_cap + s_cap * float(p_body_meas[0]) + c_cap * float(p_body_meas[1]),
            float(p_body_meas[2]),
        ],
        dtype=np.float32,
    )
    fresh_pos = fresh_pos_d455 if s > 0.0 else pos_cap_jit
    fresh_age = max(true_age_s + float(p.clock_shift_s), 0.0) if (s > 0.0 and cfg.report_true_pipeline_age) else 0.0

    held_age = float(state.last_valid_age_s) + dt
    meas_pos = fresh_pos if frame_valid else state.last_valid_pos
    meas_age_s = np.float32(fresh_age if frame_valid else held_age)

    new_state = D455MobileCameraState(
        params=p,
        pos_ring=pos_ring,
        vel_ring=vel_ring,
        head_pos_ring=head_pos_ring,
        head_rot_ring=head_rot_ring,
        base_pose_ring=base_pose_ring,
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
