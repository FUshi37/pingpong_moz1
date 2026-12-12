"""Base-frame 7-DoF CBF workspace & relative roll/pitch safety projection (JAX + NumPy twin).

Reuses the verified 24-sweep Dykstra half-space CBF projector from
``pingpong_controller.control.cartesian_pose_action_projection_jax`` (and CPU
``cartesian_pose_action_projection``), computing exact base-frame right-arm
kinematics and Jacobians independent of world base position (base_x, base_y, base_yaw).
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import mujoco as mj
from mujoco import mjx
import numpy as np

from pingpong_controller.control.cartesian_pose_action_projection_jax import (
    matrix_to_euler_xyz_jax,
    project_cartesian_pose_qvel_jax,
    relative_xyz_euler_rate_jacobian_jax,
)


class SingleArmSafetyGuard:
    """Base-frame kinematics & safe workspace/orientation envelope for RightArm-0..6."""

    def __init__(self, cpu_model: mj.MjModel, ids: dict[str, Any], settings: dict[str, Any]) -> None:
        c = settings["control"]
        self.cpu_model = cpu_model
        self.ids = ids
        self.base_q = jnp.asarray(ids["base_q"], dtype=jnp.int32)
        self.arm_q = jnp.asarray(ids["arm_q"], dtype=jnp.int32)
        self.arm_jids = jnp.asarray(ids["arm_jids"], dtype=jnp.int32)
        self.ee_site = int(ids["ee_site"])
        self.base_body = int(ids["base_body"])

        self.nom_site_pos = jnp.asarray(ids["nom_site_pos"], dtype=jnp.float32)
        self.nom_site_mat = jnp.asarray(ids["nom_site_mat"], dtype=jnp.float32)

        self.ws_lower = jnp.asarray(c["workspace_lower_m"], dtype=jnp.float32)
        self.ws_upper = jnp.asarray(c["workspace_upper_m"], dtype=jnp.float32)
        self.ws_margin = float(c.get("workspace_projection_margin_m", 0.002))
        self.startup_rp_lim = jnp.asarray(
            [math.radians(float(c["startup_orientation_limit_deg"]))] * 2,
            dtype=jnp.float32,
        )
        self.mobile_rp_lim = jnp.asarray(
            [math.radians(float(c["mobile_orientation_limit_deg"]))] * 2,
            dtype=jnp.float32,
        )
        self.orient_margin = math.radians(float(c.get("orientation_margin_deg", 0.1)))
        self.pos_gain_s = float(c.get("position_cbf_gain_s", 20.0))
        self.ori_gain_s = float(c.get("orientation_cbf_gain_s", 20.0))
        self.sweeps = int(c.get("projection_sweeps", 24))
        self.backtracks = int(c.get("projection_backtracks", 6))
        self.ref_err_horizon_s = float(c.get("reference_error_horizon_s", 0.35))

        # Precompute fixed template data with zero base pose for pure base-frame FK!
        self.fk_template = mjx.make_data(cpu_model, impl="jax")

    def base_frame_fk_and_jac_jax(
        self,
        mjx_model,
        q_arm: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Compute exact base-frame site pos, rot mat, J_pos (3x7), J_ang (3x7) at zero base pose."""
        qpos = self.fk_template.qpos.at[self.base_q].set(jnp.zeros(5, dtype=jnp.float32))
        qpos = qpos.at[self.arm_q].set(q_arm)
        d = mjx.kinematics(mjx_model, self.fk_template.replace(qpos=qpos))
        p_site = d.site_xpos[self.ee_site]
        R_site = d.site_xmat[self.ee_site].reshape(3, 3)

        # Analytical hinge Jacobians in base frame (zero base pose => world == base!).
        axes = d.xaxis[self.arm_jids]        # (7, 3)
        anchors = d.xanchor[self.arm_jids]   # (7, 3)
        levers = p_site[None, :] - anchors   # (7, 3)
        j_pos = jnp.cross(axes, levers).T    # (3, 7)
        j_ang = axes.T                       # (3, 7)
        return p_site, R_site, j_pos, j_ang

    def is_pose_safe_jax(
        self,
        p_site: jax.Array,
        R_site: jax.Array,
        rp_limit: jax.Array,
    ) -> jax.Array:
        """Exact nonlinear check against base-frame workspace box & relative roll/pitch box."""
        in_box = jnp.all(p_site >= self.ws_lower) & jnp.all(p_site <= self.ws_upper)
        rel_R = jnp.matmul(self.nom_site_mat.T, R_site, precision=jax.lax.Precision.HIGHEST)
        rpy = matrix_to_euler_xyz_jax(rel_R)
        in_ori = jnp.all(jnp.abs(rpy[:2]) <= rp_limit)
        return in_box & in_ori


def project_single_arm_qvel_jax(
    mjx_model,
    guard: SingleArmSafetyGuard,
    q_ref: jax.Array,
    q_meas: jax.Array,
    action: jax.Array,
    vmax: jax.Array,
    qmin: jax.Array,
    qmax: jax.Array,
    dt: float,
    *,
    is_startup: jax.Array,
    rp_limit_rad_override: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project 7-DoF normalized action [-1, 1] into safe q_ref via 24-sweep CBF + FK backtrack.

    Returns ``(q_ref_next, executed_action, intervened)``.
    """
    act = jnp.clip(action, -1.0, 1.0)
    nominal_qvel = act * vmax

    # Joint position + reference-tracking-error box translated to velocity bounds for step dt.
    max_err = vmax * jnp.float32(guard.ref_err_horizon_s)
    q_lo = jnp.maximum(qmin, q_meas - max_err)
    q_hi = jnp.minimum(qmax, q_meas + max_err)
    v_lo = jnp.maximum(-vmax, (q_lo - q_ref) / jnp.float32(dt))
    v_hi = jnp.minimum(vmax, (q_hi - q_ref) / jnp.float32(dt))
    # Guarantee ordered velocity box even if q_meas transiently drifted slightly past q_ref.
    v_lo_safe = jnp.minimum(v_lo, v_hi)
    v_hi_safe = jnp.maximum(v_lo, v_hi)

    p_cur, R_cur, j_pos, j_ang = guard.base_frame_fk_and_jac_jax(mjx_model, q_ref)
    rel_R = jnp.matmul(guard.nom_site_mat.T, R_cur, precision=jax.lax.Precision.HIGHEST)
    rel_rpy = matrix_to_euler_xyz_jax(rel_R)
    j_rpy = relative_xyz_euler_rate_jacobian_jax(
        rel_rpy[None, :],
        guard.nom_site_mat[None, :, :],
        j_ang[None, :, :],
    )

    if rp_limit_rad_override is not None:
        rp_lim_exact = jnp.broadcast_to(jnp.asarray(rp_limit_rad_override, dtype=jnp.float32), (2,))
    else:
        rp_lim_exact = jnp.where(is_startup, guard.startup_rp_lim, guard.mobile_rp_lim)
    rp_lim_proj = jnp.maximum(rp_lim_exact - jnp.float32(guard.orient_margin), jnp.float32(0.01))
    ws_lo_proj = guard.ws_lower + jnp.float32(guard.ws_margin)
    ws_hi_proj = guard.ws_upper - jnp.float32(guard.ws_margin)

    proj = project_cartesian_pose_qvel_jax(
        nominal_qvel=nominal_qvel[None, :],
        position_m=p_cur[None, :],
        relative_rpy_rad=rel_rpy[None, :],
        translation_jacobian=j_pos[None, :, :],
        relative_rpy_jacobian=j_rpy,
        position_lower_m=ws_lo_proj,
        position_upper_m=ws_hi_proj,
        roll_pitch_limit_rad=rp_lim_proj,
        velocity_lower=v_lo_safe[None, :],
        velocity_upper=v_hi_safe[None, :],
        velocity_scale=vmax,
        position_gain_s=guard.pos_gain_s,
        orientation_gain_s=guard.ori_gain_s,
        projection_sweeps=guard.sweeps,
    )
    qvel_proj = proj.qvel[0]

    # Nonlinear exact FK backtracking (halving step up to guard.backtracks times if curved outside box).
    cur_safe = guard.is_pose_safe_jax(p_cur, R_cur, rp_lim_exact)
    q_cand0 = jnp.clip(q_ref + qvel_proj * jnp.float32(dt), qmin, qmax)

    def _backtrack_step(carry, _):
        scale, best_q, found = carry
        q_try = jnp.clip(q_ref + (scale * qvel_proj) * jnp.float32(dt), qmin, qmax)
        p_try, R_try, _, _ = guard.base_frame_fk_and_jac_jax(mjx_model, q_try)
        ok = guard.is_pose_safe_jax(p_try, R_try, rp_lim_exact)
        accept = (~found) & ok
        best_q = jnp.where(accept, q_try, best_q)
        found = found | ok
        return (scale * jnp.float32(0.5), best_q, found), None

    (_, q_safe, found_safe), _ = jax.lax.scan(
        _backtrack_step,
        (jnp.float32(1.0), q_ref, jnp.bool_(False)),
        None,
        length=guard.backtracks,
    )
    # If current pose was already slightly outside (e.g., reset perturbation), allow projected recovery move.
    q_next = jnp.where(cur_safe, jnp.where(found_safe, q_safe, q_ref), q_cand0)
    executed = jnp.clip((q_next - q_ref) / (jnp.float32(dt) * vmax), -1.0, 1.0)
    intervened = proj.intervened[0] | (cur_safe & (~found_safe))
    return q_next, executed, intervened
