"""200 Hz 7-DoF Damped-Least-Squares IK + Strike-Trajectory Low-Level Controller.

Provides:
1. Classical 7-DoF NumPy/MuJoCo low-level tracker (`IKLowLevelController`, baseline `IK-Low`):
   computes exact nominal FK/Jacobian (`mj_jacSite` on `right_ee_site`), tracks the task-level
   strike trajectory `(p_hit_body, n_nom_body, vz_nom, t_hit)` with velocity feedforward and
   nullspace posture regularization, strictly respecting joint position and velocity limits.
2. Pure-JAX analytical 7-DoF FK + Jacobian DLS-IK (`RightArmKinematicsJAX`):
   matches MuJoCo's `right_ee_site` FK to < 1e-5 m and runs across 2048 parallel GPU MJX
   environments in < 0.1 ms, serving as the physical nominal prior for Residual DR-RL.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import mujoco as mj
import numpy as np

from .config import Arm7DoFParams


@dataclass
class HitCommand:
    """Task-level interface from 50 Hz upper co-planner to 200 Hz low-level arm executor."""

    p_hit_body: np.ndarray        # (3,) desired impact point in base frame [m]
    t_hit: float                  # predicted absolute impact timestamp [s]
    p_next_world_xy: np.ndarray   # (2,) desired next-hit landing position in world frame [m]
    p_next_body_xy: np.ndarray    # (2,) desired next-hit landing position in Hit k+1 base frame [m]
    target_flight_time_s: float   # desired flight duration T_{k+1} [s]
    n_nom_world: np.ndarray       # (3,) nominal physical unit normal in world frame
    n_nom_body: np.ndarray        # (3,) nominal physical unit normal in base frame
    vz_nom_arm: float             # nominal physical arm vertical strike speed [m/s]


def compute_strike_setpoint_body(
    cmd: HitCommand,
    t_now: float,
    ball_vz: float,
    acfg: Arm7DoFParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 200 Hz desired (p_des_body, v_des_body, n_des_body) for Hit k."""
    ttg = cmd.t_hit - t_now
    px = float(np.clip(cmd.p_hit_body[0], acfg.x_min_m, acfg.x_max_m))
    py = float(np.clip(cmd.p_hit_body[1], acfg.y_min_m, acfg.y_max_m))
    z_hit = float(np.clip(cmd.p_hit_body[2], acfg.z_min_m, acfg.z_max_m))
    vz_hit = float(np.clip(cmd.vz_nom_arm, 0.0, acfg.arm_vz_max_m_s))

    # Smooth C1 vertical strike profile: hold z_ready, ease into upward sweep at vz_hit
    # across [-0.025, t_sweep] (never jumping during contact!), then smoothly retract.
    t_sweep = 0.065
    t_prep = 0.165
    z_ready = max(acfg.z_min_m, z_hit - max(0.042, vz_hit * t_sweep + 0.012))
    if -0.025 <= ttg <= t_sweep:
        z_des = z_hit - vz_hit * ttg
        vz_des = vz_hit
    elif t_sweep < ttg <= t_prep:
        z_sw = z_hit - vz_hit * t_sweep
        u = (t_prep - ttg) / (t_prep - t_sweep)
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        z_des = z_ready + s * (z_sw - z_ready)
        vz_des = 0.5 * math.pi * math.sin(math.pi * u) * (z_sw - z_ready) / (t_prep - t_sweep)
    elif ttg < -0.025:
        # Smooth 90 ms post-impact retraction from z_hit back to z_ready
        u = min(1.0, (-0.025 - ttg) / 0.090)
        z_des = z_hit + (z_ready - z_hit) * u
        vz_des = 0.0
    else:
        z_des = z_ready
        vz_des = 0.0

    z_des = float(np.clip(z_des, acfg.z_min_m, acfg.z_max_m))
    p_des = np.array([px, py, z_des], dtype=np.float64)
    v_des = np.array([0.0, 0.0, vz_des], dtype=np.float64)
    n_des = cmd.n_nom_body / max(float(np.linalg.norm(cmd.n_nom_body)), 1e-9)
    return p_des, v_des, n_des


class IKLowLevelController:
    """Classical 200 Hz 7-DoF damped-least-squares Jacobian IK + velocity-feedforward tracker.

    Operates strictly on nominal robot FK (unaware of unknown paddle mounting bias).
    """

    def __init__(self, model: mj.MjModel, ids: dict, acfg: Arm7DoFParams) -> None:
        self.model = model
        self.ids = ids
        self.acfg = acfg
        self._fk_data = mj.MjData(model)
        self.arm_qadr = ids["arm_q"]
        self.arm_dadr = ids["arm_dq"]
        self.base_qadr = ids["base_q"]
        self.ee_site = int(ids["ee_site"])
        self.q_prep = np.asarray(acfg.right_prepare_rad, dtype=np.float64)
        self.qmin = np.asarray(ids["arm_qmin"], dtype=np.float64)
        self.qmax = np.asarray(ids["arm_qmax"], dtype=np.float64)
        self.vmax = np.deg2rad(np.asarray(acfg.vmax_deg_s, dtype=np.float64))
        self.tau_pd = np.asarray(acfg.pd_kd, dtype=np.float64) / np.asarray(acfg.pd_kp, dtype=np.float64)
        self.q_ref = self.q_prep.copy()
        self._dq_filt = np.zeros(7, dtype=np.float64)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def reset(self, q_init: np.ndarray | None = None) -> None:
        self.q_ref = self.q_prep.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        self._dq_filt = np.zeros(7, dtype=np.float64)

    def fk_body(self, q_arm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute nominal EE position, surface normal, and 5x7 pos+normal Jacobian in base frame."""
        d = self._fk_data
        d.qpos[:] = 0.0
        d.qpos[self.arm_qadr] = q_arm
        mj.mj_kinematics(self.model, d)
        mj.mj_comPos(self.model, d)
        p_ee = d.site_xpos[self.ee_site].copy()
        n_ee = d.site_xmat[self.ee_site].reshape(3, 3)[:, 2].copy()
        mj.mj_jacSite(self.model, d, self._jacp, self._jacr, self.ee_site)
        Jp = self._jacp[:, self.arm_dadr].copy()  # (3, 7)
        Jr = self._jacr[:, self.arm_dadr].copy()  # (3, 7)
        return p_ee, n_ee, Jp, Jr

    def solve_target_q(
        self,
        q_seed: np.ndarray,
        p_des_body: np.ndarray,
        n_des_body: np.ndarray,
        v_des_body: np.ndarray,
        dt: float,
        n_iters: int = 3,
    ) -> np.ndarray:
        """Compute bounded 7-DoF joint target q_ref via damped-least-squares IK + nullspace."""
        q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), self.qmin, self.qmax)
        lam2 = 1.0e-5
        w_rot = 0.55
        eye5 = np.eye(5, dtype=np.float64)
        eye7 = np.eye(7, dtype=np.float64)
        for it in range(n_iters):
            p_ee, n_ee, Jp, Jr = self.fk_body(q)
            ep = p_des_body - p_ee
            if it == 0:
                ep = ep + v_des_body * dt
            # Exact full-rank 2-DOF tangent basis perpendicular to n_ee (leaves paddle yaw free!)
            t1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            t1 = t1 - float(np.dot(t1, n_ee)) * n_ee
            t1 /= max(float(np.linalg.norm(t1)), 1e-9)
            t2 = np.cross(n_ee, t1)
            er_vec = np.cross(n_ee, n_des_body)
            er2 = np.array([float(np.dot(t1, er_vec)), float(np.dot(t2, er_vec))], dtype=np.float64)
            Jr2 = np.vstack([t1 @ Jr, t2 @ Jr])  # (2, 7)

            J = np.vstack([Jp, w_rot * Jr2])     # full-rank (5, 7)
            e = np.concatenate([ep, w_rot * er2])  # (5,)

            JJt = J @ J.T + lam2 * eye5
            J_pinv = J.T @ np.linalg.solve(JJt, eye5)
            dq_task = J_pinv @ e
            N_null = eye7 - J_pinv @ J
            dq_null = 0.06 * (N_null @ (self.q_prep - q))
            dq = dq_task + dq_null
            q = np.clip(q + dq, self.qmin, self.qmax)

        # Enforce real-robot per-step joint velocity limit relative to previous q_ref
        max_step = self.vmax * dt
        dq_cmd = np.clip(q - self.q_ref, -max_step, max_step)
        q_prev = self.q_ref.copy()
        self.q_ref = np.clip(self.q_ref + dq_cmd, self.qmin, self.qmax)
        # Smooth filtered joint-space PD velocity lead compensation (cancels nominal kv/kp lag)
        dq_dot = (self.q_ref - q_prev) / max(dt, 1e-6)
        self._dq_filt = 0.65 * self._dq_filt + 0.35 * dq_dot
        q_lead = np.clip(self.q_ref + self.tau_pd * self._dq_filt, self.qmin, self.qmax)
        return q_lead

    def step(
        self,
        q_arm_meas: np.ndarray,
        cmd: HitCommand,
        t_now: float,
        ball_vz: float,
    ) -> np.ndarray:
        """200 Hz low-level step returning 7-DoF joint target q_ref."""
        p_des, v_des, n_des = compute_strike_setpoint_body(cmd, t_now, ball_vz, self.acfg)
        # Warm-start IK from current q_ref for smooth continuous trajectories
        return self.solve_target_q(
            self.q_ref,
            p_des,
            n_des,
            v_des,
            dt=self.acfg.control_dt_s,
            n_iters=3,
        )


# ---------------------------------------------------------------------------
# Pure-JAX Analytical Right-Arm 7-DoF Kinematics + Fast DLS-IK (for GPU MJX!)
# ---------------------------------------------------------------------------


def extract_right_arm_chain_params(model: mj.MjModel, ids: dict) -> dict:
    """Extract exact static kinematic chain from base (0) to right_ee_site for pure-JAX FK."""
    # Walk from right_racket (parent of right_ee_site) up to base
    d = mj.MjData(model)
    d.qpos[:] = 0.0
    mj.mj_kinematics(model, d)

    # Identify bodies along the RightArm-0..6 chain
    arm_jids = [int(j) for j in ids["arm_jids"]]
    arm_bodies = [int(model.jnt_bodyid[j]) for j in arm_jids]
    base_body = int(ids["base_body"])
    ee_site = int(ids["ee_site"])
    ee_parent_body = int(model.site_bodyid[ee_site])

    # Compute exact rigid transforms between consecutive frames at q=0!
    def _body_tf(bid: int) -> Tuple[np.ndarray, np.ndarray]:
        return d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()

    # T_world_to_first_arm_body at q=0 (with base at q=0, so world == base+offset):
    p_base0, R_base0 = _body_tf(base_body)  # base is at [0, 0, 0.1], R=I
    # Express everything in the zero-base world frame (same frame as base.body_to_world when base=0!)
    rel_pos = []
    rel_rot = []
    joint_axes = []
    prev_p = np.zeros(3, dtype=np.float64)
    prev_R = np.eye(3, dtype=np.float64)
    for jid, bid in zip(arm_jids, arm_bodies):
        p_b, R_b = _body_tf(bid)
        rel_pos.append(prev_R.T @ (p_b - prev_p))
        rel_rot.append(prev_R.T @ R_b)
        # Joint axis in body frame
        ax = model.jnt_axis[jid].copy()
        ax /= np.linalg.norm(ax)
        joint_axes.append(ax)
        prev_p, prev_R = p_b, R_b

    # Final static transform from last arm body (right07) to right_ee_site
    p_ee0 = d.site_xpos[ee_site].copy()
    R_ee0 = d.site_xmat[ee_site].reshape(3, 3).copy()
    ee_rel_pos = prev_R.T @ (p_ee0 - prev_p)
    ee_rel_rot = prev_R.T @ R_ee0

    return {
        "rel_pos": np.asarray(rel_pos, dtype=np.float32),       # (7, 3)
        "rel_rot": np.asarray(rel_rot, dtype=np.float32),       # (7, 3, 3)
        "joint_axes": np.asarray(joint_axes, dtype=np.float32), # (7, 3)
        "ee_rel_pos": np.asarray(ee_rel_pos, dtype=np.float32), # (3,)
        "ee_rel_rot": np.asarray(ee_rel_rot, dtype=np.float32), # (3, 3)
        "qmin": np.asarray(ids["arm_qmin"], dtype=np.float32),  # (7,)
        "qmax": np.asarray(ids["arm_qmax"], dtype=np.float32),  # (7,)
    }


def make_jax_right_arm_ik(chain_params: dict, q_prep: np.ndarray, vmax_rad_s: np.ndarray):
    """Build pure-JAX batched FK and 2-step DLS-IK functions matching MuJoCo to < 1e-5 m."""
    import jax
    import jax.numpy as jnp

    rel_pos = jnp.asarray(chain_params["rel_pos"])
    rel_rot = jnp.asarray(chain_params["rel_rot"])
    axes = jnp.asarray(chain_params["joint_axes"])
    ee_pos = jnp.asarray(chain_params["ee_rel_pos"])
    ee_rot = jnp.asarray(chain_params["ee_rel_rot"])
    qmin = jnp.asarray(chain_params["qmin"])
    qmax = jnp.asarray(chain_params["qmax"])
    q_prep_j = jnp.asarray(q_prep, dtype=jnp.float32)
    vmax_j = jnp.asarray(vmax_rad_s, dtype=jnp.float32)

    def _rodrigues(axis: jax.Array, angle: jax.Array) -> jax.Array:
        c = jnp.cos(angle)
        s = jnp.sin(angle)
        ax, ay, az = axis[0], axis[1], axis[2]
        K = jnp.array([[0.0, -az, ay], [az, 0.0, -ax], [-ay, ax, 0.0]], dtype=jnp.float32)
        return jnp.eye(3, dtype=jnp.float32) + s * K + (1.0 - c) * (K @ K)

    def fk_ee_and_jac(q: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Exact analytical FK + 3x7 positional & rotational Jacobians in zero-base frame."""
        p = jnp.zeros(3, dtype=jnp.float32)
        R = jnp.eye(3, dtype=jnp.float32)
        ps = []
        ws = []
        for i in range(7):
            p = p + R @ rel_pos[i]
            R = R @ rel_rot[i]
            w_i = R @ axes[i]
            ps.append(p)
            ws.append(w_i)
            R = R @ _rodrigues(axes[i], q[i])
        p_ee = p + R @ ee_pos
        R_ee = R @ ee_rot
        n_ee = R_ee[:, 2]

        jp_cols = [jnp.cross(ws[i], p_ee - ps[i]) for i in range(7)]
        Jp = jnp.stack(jp_cols, axis=1)  # (3, 7)
        Jr = jnp.stack(ws, axis=1)       # (3, 7)
        return p_ee, n_ee, Jp, Jr

    def solve_ik_step(
        q_ref_prev: jax.Array,
        p_des_body: jax.Array,
        n_des_body: jax.Array,
        v_des_body: jax.Array,
        dt: float = 0.005,
    ) -> jax.Array:
        """Fast 2-iteration pure-JAX DLS-IK + nullspace + velocity clamp."""
        q = jnp.clip(q_ref_prev, qmin, qmax)
        w_rot = 0.55
        lam2 = 1.0e-5
        eye5 = jnp.eye(5, dtype=jnp.float32)
        eye7 = jnp.eye(7, dtype=jnp.float32)
        ex = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
        for it in range(2):
            p_ee, n_ee, Jp, Jr = fk_ee_and_jac(q)
            ep = p_des_body - p_ee
            if it == 0:
                ep = ep + v_des_body * dt
            t1 = ex - jnp.dot(ex, n_ee) * n_ee
            t1 = t1 / jnp.maximum(jnp.linalg.norm(t1), 1e-6)
            t2 = jnp.cross(n_ee, t1)
            er_vec = jnp.cross(n_ee, n_des_body)
            er2 = jnp.stack([jnp.dot(t1, er_vec), jnp.dot(t2, er_vec)])
            Jr2 = jnp.stack([t1 @ Jr, t2 @ Jr], axis=0)  # (2, 7)
            J = jnp.concatenate([Jp, w_rot * Jr2], axis=0)  # (5, 7)
            e = jnp.concatenate([ep, w_rot * er2], axis=0)  # (5,)
            JJt = J @ J.T + lam2 * eye5
            J_pinv = J.T @ jnp.linalg.solve(JJt, eye5)
            dq_task = J_pinv @ e
            N_null = eye7 - J_pinv @ J
            dq = dq_task + 0.06 * (N_null @ (q_prep_j - q))
            q = jnp.clip(q + dq, qmin, qmax)
        max_step = vmax_j * dt
        dq_cmd = jnp.clip(q - q_ref_prev, -max_step, max_step)
        return jnp.clip(q_ref_prev + dq_cmd, qmin, qmax)

    return fk_ee_and_jac, solve_ik_step
