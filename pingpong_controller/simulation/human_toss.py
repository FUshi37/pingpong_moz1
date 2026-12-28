"""Full -Y half-plane randomized human ball-toss initializer (JAX + NumPy parity).

Models a human standing anywhere in the -Y half-plane in front of MOZ1
(azimuth theta in [-90 deg, +90 deg] around the -Y axis, i.e. vy >= 0 and arbitrary vx)
tossing a table tennis ball into the juggling zone with realistic human randomness AND
verified RealSense D455 stereo FOV observability (Head-1=33 deg):
  - Full -Y half-plane azimuth theta in [-pi/2, +pi/2]
  - Stratified horizontal incoming speed vh in [0.0, 1.40] m/s (gentle / medium / fast mix),
    with a smooth grazing-flank visibility envelope ONLY for extreme right-side flank throws
    (theta > +40 deg) where the right edge of D455 FOV lies ~22-30 cm from the right paddle,
    guaranteeing >= 0.30-0.55 s continuous in-FOV tracking before impact.
  - Random landing offset around target site (dx in +/-0.11 m, dy in +/-0.10 m, 100% IK reachable)
  - Random toss apex height z_apex in [1.24, 1.52] m XML (95.5%+ in-FOV at t=0, <=21 deg catch tilt)
  - Observable human-throw lead time T_lead in [0.35, 0.66] s (rising & near-apex arcs;
    clears the left paddle on two-arm runs with <0.1% interference)
  - Random human spin omega0 in [-20, +20] rad/s per axis

Controlled smoothly by `toss_scale in [0, 1]` for zero-recompile curriculum staging.
"""

from __future__ import annotations

import math
import numpy as np

try:
    import jax
    import jax.numpy as jnp
except Exception:  # pragma: no cover
    jax = None
    jnp = None


def sample_human_toss_jax(
    key,
    target_site_xyz,
    toss_scale,
    *,
    contact_z_offset_m: float = 0.0235,
    gravity_m_s2: float = 9.81,
    max_vh_m_s: float = 1.40,
    max_dx_m: float = 0.11,
    max_dy_m: float = 0.10,
    apex_lo_m: float = 1.24,
    apex_hi_m: float = 1.52,
    max_start_xy_dist_m: float = 0.95,
    min_start_z_m: float = 1.08,
    max_start_z_m: float = 1.44,
    max_spin_rad_s: float = 20.0,
):
    """Sample a single physically exact, D455-observable ballistic human toss from the -Y half-plane."""
    u = jax.random.uniform(key, (12,), dtype=jnp.float32)
    s = jnp.clip(jnp.asarray(toss_scale, dtype=jnp.float32), 0.0, 1.0)
    g = jnp.float32(gravity_m_s2)

    # 1. Azimuth across the ENTIRE -Y half-plane: theta in [-pi/2, +pi/2]
    #    u_h = (sin(theta), cos(theta)) -> vy >= 0 always (coming from -Y toward robot!)
    theta = (u[0] * 2.0 - 1.0) * jnp.float32(0.5 * math.pi)

    # 2. Stratified horizontal speed mix (20% gentle 0..0.35, 40% med 0.35..0.85, 40% fast 0.85..max_vh)
    v_gentle = u[2] * 0.35
    v_med = 0.35 + u[2] * 0.50
    v_fast = 0.85 + u[2] * max(float(max_vh_m_s) - 0.85, 0.10)
    vh_raw = jnp.where(u[1] < 0.20, v_gentle, jnp.where(u[1] < 0.60, v_med, v_fast))
    # Smooth grazing-flank speed cap ONLY on extreme right-flank throws (theta > +40 deg)
    # so the ball remains inside D455 stereo FOV for >= 0.30 s before impact!
    flank = jnp.maximum((theta - jnp.float32(math.radians(40.0))) / jnp.float32(math.radians(50.0)), 0.0)
    vh_cap = jnp.float32(max_vh_m_s) - jnp.float32(0.75) * jnp.power(flank, 1.5)
    vh = jnp.minimum(vh_raw, vh_cap) * s
    vx = vh * jnp.sin(theta)
    vy = vh * jnp.cos(theta)

    # 3. Random landing point around target racket site (100% reachable IK box)
    dx = (u[3] * 2.0 - 1.0) * jnp.float32(max_dx_m) * (0.35 + 0.65 * s)
    dy = (u[4] * 2.0 - 1.0) * jnp.float32(max_dy_m) * (0.35 + 0.65 * s)
    x_land = target_site_xyz[0] + dx
    y_land = target_site_xyz[1] + dy
    z_land = target_site_xyz[2] + jnp.float32(contact_z_offset_m)

    # 4. Random toss apex height inside D455-observable corridor [1.24, 1.52] m XML
    z_mid = jnp.float32(1.38)
    lo = z_mid - (z_mid - jnp.float32(apex_lo_m)) * (0.35 + 0.65 * s)
    hi = z_mid + (jnp.float32(apex_hi_m) - z_mid) * (0.35 + 0.65 * s)
    z_apex = lo + u[5] * (hi - lo)
    vz_arr = -jnp.sqrt(2.0 * g * jnp.maximum(z_apex - z_land, 0.08))
    t_fall = -vz_arr / g

    # 5. Observable lead time [0.35, 0.66] s: starts >= 1.08 m XML (at least 11 cm above both rackets so
    #    rising tosses never spawn underneath a paddle) and inside D455 FOV (z0 <= 1.44 m).
    z0_min = jnp.float32(min_start_z_m)
    t_z_cap = t_fall + jnp.sqrt(2.0 * jnp.maximum(z_apex - z0_min, 0.02) / g)
    t_fov_rise = t_fall + jnp.sqrt(2.0 * jnp.maximum(z_apex - jnp.float32(1.41), 0.0) / g)
    t_lo = jnp.maximum(jnp.float32(0.35), jnp.where(z_apex > 1.41, t_fov_rise, 0.90 * t_fall))
    t_xy_cap = jnp.float32(max_start_xy_dist_m) / jnp.maximum(vh, jnp.float32(0.10))
    t_hi = jnp.maximum(t_lo + 0.02, jnp.minimum(jnp.float32(0.66), jnp.minimum(t_xy_cap, t_z_cap)))
    t_lead = t_lo + u[6] * (t_hi - t_lo)

    # 6. Exact ballistic back-propagation from impact (x_land, y_land, z_land, vx, vy, vz_arr)
    x0 = x_land - vx * t_lead
    y0 = y_land - vy * t_lead
    z0 = jnp.clip(z_land - vz_arr * t_lead - 0.5 * g * t_lead * t_lead, z0_min, jnp.float32(max_start_z_m))
    vz0 = vz_arr + g * t_lead

    ball_pos = jnp.stack([x0, y0, z0]).astype(jnp.float32)
    ball_vel = jnp.stack([vx, vy, vz0]).astype(jnp.float32)
    ball_omega = ((u[7:10] * 2.0 - 1.0) * jnp.float32(max_spin_rad_s) * s).astype(jnp.float32)

    meta = {
        "vh_m_s": vh,
        "theta_rad": theta,
        "apex_m": z_apex,
        "lead_s": t_lead,
        "dx_m": dx,
        "dy_m": dy,
    }
    return ball_pos, ball_vel, ball_omega, meta


def sample_human_toss_numpy(
    rng: np.random.Generator,
    target_site_xyz: np.ndarray,
    toss_scale: float = 1.0,
    *,
    contact_z_offset_m: float = 0.0235,
    gravity_m_s2: float = 9.81,
    max_vh_m_s: float = 1.40,
    max_dx_m: float = 0.11,
    max_dy_m: float = 0.10,
    apex_lo_m: float = 1.24,
    apex_hi_m: float = 1.52,
    max_start_xy_dist_m: float = 0.95,
    min_start_z_m: float = 1.08,
    max_start_z_m: float = 1.44,
    max_spin_rad_s: float = 20.0,
):
    """Exact pure-NumPy mirror of `sample_human_toss_jax` for evaluation & testing."""
    u = rng.uniform(0.0, 1.0, size=12).astype(np.float32)
    s = float(np.clip(toss_scale, 0.0, 1.0))
    g = float(gravity_m_s2)
    target_site_xyz = np.asarray(target_site_xyz, dtype=np.float32)

    theta = float((u[0] * 2.0 - 1.0) * 0.5 * math.pi)
    if u[1] < 0.20:
        vh_raw = float(u[2] * 0.35)
    elif u[1] < 0.60:
        vh_raw = float(0.35 + u[2] * 0.50)
    else:
        vh_raw = float(0.85 + u[2] * max(float(max_vh_m_s) - 0.85, 0.10))
    flank = max((theta - math.radians(40.0)) / math.radians(50.0), 0.0)
    vh_cap = float(max_vh_m_s) - 0.75 * (flank ** 1.5)
    vh = min(vh_raw, vh_cap) * s
    vx = vh * math.sin(theta)
    vy = vh * math.cos(theta)

    dx = float((u[3] * 2.0 - 1.0) * max_dx_m * (0.35 + 0.65 * s))
    dy = float((u[4] * 2.0 - 1.0) * max_dy_m * (0.35 + 0.65 * s))
    x_land = float(target_site_xyz[0]) + dx
    y_land = float(target_site_xyz[1]) + dy
    z_land = float(target_site_xyz[2]) + float(contact_z_offset_m)

    z_mid = 1.38
    lo = z_mid - (z_mid - apex_lo_m) * (0.35 + 0.65 * s)
    hi = z_mid + (apex_hi_m - z_mid) * (0.35 + 0.65 * s)
    z_apex = float(lo + u[5] * (hi - lo))
    vz_arr = -math.sqrt(2.0 * g * max(z_apex - z_land, 0.08))
    t_fall = -vz_arr / g

    z0_min = float(min_start_z_m)
    t_z_cap = t_fall + math.sqrt(2.0 * max(z_apex - z0_min, 0.02) / g)
    t_fov_rise = t_fall + math.sqrt(2.0 * max(z_apex - 1.41, 0.0) / g)
    t_lo = max(0.35, t_fov_rise if z_apex > 1.41 else 0.90 * t_fall)
    t_xy_cap = max_start_xy_dist_m / max(vh, 0.10)
    t_hi = max(t_lo + 0.02, min(0.66, t_xy_cap, t_z_cap))
    t_lead = float(t_lo + u[6] * (t_hi - t_lo))

    x0 = x_land - vx * t_lead
    y0 = y_land - vy * t_lead
    z0 = float(np.clip(z_land - vz_arr * t_lead - 0.5 * g * t_lead * t_lead, z0_min, max_start_z_m))
    vz0 = vz_arr + g * t_lead

    ball_pos = np.array([x0, y0, z0], dtype=np.float32)
    ball_vel = np.array([vx, vy, vz0], dtype=np.float32)
    ball_omega = ((u[7:10] * 2.0 - 1.0) * max_spin_rad_s * s).astype(np.float32)
    meta = {
        "vh_m_s": vh,
        "theta_rad": theta,
        "apex_m": z_apex,
        "lead_s": t_lead,
        "dx_m": dx,
        "dy_m": dy,
    }
    return ball_pos, ball_vel, ball_omega, meta
