"""Zero-JAX pure-NumPy 1 kHz Recovered RMP mirror supporting both v1 (position_only) and v2 (position_velocity).

Exact parity (< 1e-6 rad across 1,000 ticks) with ``pingpong_controller.control.recovered_rmp_jax.joint_rmp_step``.
"""

from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np


def body_tilt_quat(
    nom_geom_quat: np.ndarray,
    nom_body_mat: np.ndarray,
    tx_rad: float,
    ty_rad: float,
) -> np.ndarray:
    """Tilt physical paddle collision geom normal by base-frame (tx toward +X, ty toward +Y).

    Matches ``pingpong_controller.tasks.mobile_straight_juggling.environment._body_tilt_geom_quat`` exactly.
    """
    import mujoco as mj

    cx, sx = math.cos(float(tx_rad)), math.sin(float(tx_rad))
    cy, sy = math.cos(float(ty_rad)), math.sin(float(ty_rad))
    ry = np.array([[cx, 0.0, sx], [0.0, 1.0, 0.0], [-sx, 0.0, cx]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cy, sy], [0.0, -sy, cy]], dtype=np.float64)
    r_wb = np.asarray(nom_body_mat, dtype=np.float64).reshape(3, 3)
    R_local = r_wb.T @ (ry @ rx) @ r_wb
    q_local = np.zeros(4, dtype=np.float64)
    mj.mju_mat2Quat(q_local, R_local.reshape(-1))
    q_out = np.zeros(4, dtype=np.float64)
    mj.mju_mulQuat(q_out, q_local, np.asarray(nom_geom_quat, dtype=np.float64))
    return q_out / max(float(np.linalg.norm(q_out)), 1e-8)


class PureNumpyRMPV2:
    """Exact 1 kHz pure-NumPy mirror of ``joint_rmp_step`` (mode=0 position_only & mode=2 position_velocity)."""

    def __init__(
        self,
        q0: np.ndarray,
        qmin: np.ndarray,
        qmax: np.ndarray,
        vmax: np.ndarray,
        amax: np.ndarray,
        cfg_control: dict[str, Any],
        jmax: np.ndarray | None = None,
        *,
        kp_mult: float = 1.0,
        kd_mult: float = 1.0,
    ) -> None:
        self.q = np.asarray(q0, dtype=np.float64).copy()
        self.qd = np.zeros(7, dtype=np.float64)
        self.qdd = np.zeros(7, dtype=np.float64)
        self.accepted_target = self.q.copy()
        self.ticks_since = 0
        self.target_x = np.zeros((7, 3), dtype=np.float64)
        self.target_x[:, 0] = self.q

        self.qmin = np.asarray(qmin, dtype=np.float64)
        self.qmax = np.asarray(qmax, dtype=np.float64)
        self.vmax = np.asarray(vmax, dtype=np.float64)
        self.amax = np.asarray(amax, dtype=np.float64)
        if jmax is None:
            jmax_deg = cfg_control.get(
                "jmax_degrees", [35000.0, 35000.0, 45000.0, 60000.0, 60000.0, 60000.0, 60000.0]
            )
            self.jmax = np.deg2rad(np.asarray(jmax_deg, dtype=np.float64))
        else:
            self.jmax = np.asarray(jmax, dtype=np.float64)

        self.kp = np.asarray(cfg_control["rmp_kp"], dtype=np.float64) * float(kp_mult)
        self.kd = np.asarray(cfg_control["rmp_kd"], dtype=np.float64) * float(kd_mult)
        self.vff = float(cfg_control["rmp_velocity_feedforward"])
        self.aff = float(cfg_control["rmp_acceleration_feedforward"])
        self.acc_w = float(cfg_control["rmp_acc_weight"])
        self.angle_gap = float(cfg_control["rmp_angle_gap"])
        self.t_len = int(cfg_control["rmp_target_filter"])
        self.o_len = int(cfg_control["rmp_output_filter"])
        self.t_delay = int(cfg_control["rmp_target_delay_ticks"])
        self.pvar = float(cfg_control["rmp_process_var"])
        self.mvar = float(cfg_control["rmp_measure_var"])
        self.input_mode = str(cfg_control.get("rmp_input_mode", "position_only"))
        self.use_jerk_limit = bool(cfg_control.get("rmp_jerk_limit", False))
        self.dt = 0.001

        d = self.dt
        self.F = np.array([[1.0, d, 0.5 * d * d], [0.0, 1.0, d], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.Q = self.pvar * np.array(
            [
                [d**5 / 20.0, d**4 / 8.0, d**3 / 6.0],
                [d**4 / 8.0, d**3 / 3.0, d**2 / 2.0],
                [d**3 / 6.0, d**2 / 2.0, d],
            ],
            dtype=np.float64,
        )
        # Steady-state warm covariance P_warm
        P = np.diag([1e-6, 1.0, 100.0])
        I3 = np.eye(3)
        for _ in range(400):
            for s in range(5):
                P = self.F @ P @ self.F.T + self.Q
                if s == self.t_delay:
                    S = P[0, 0] + self.mvar
                    K = P[:, 0] / S
                    L = I3 - np.outer(K, [1.0, 0.0, 0.0])
                    P = L @ P @ L.T + self.mvar * np.outer(K, K)
        self.cov = np.tile(P[None, :, :], (7, 1, 1))

        self.tq_buf = np.tile(self.q[None, :], (self.t_len, 1))
        self.tqd_buf = np.zeros((self.t_len, 7), dtype=np.float64)
        self.tqdd_buf = np.zeros((self.t_len, 7), dtype=np.float64)
        self.t_idx = 0

        self.oq_buf = np.tile(self.q[None, :], (self.o_len, 1))
        self.oqd_buf = np.zeros((self.o_len, 7), dtype=np.float64)
        self.o_idx = 0

    def step_5ms(
        self,
        q_target: np.ndarray,
        vel_target: np.ndarray | None = None,
        target_updated: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Advance 5 x 1 kHz servo microsteps, returning ``(q_hist, qd_hist)`` each shape ``(5, 7)``."""
        q_hist = np.zeros((5, 7), dtype=np.float64)
        qd_hist = np.zeros((5, 7), dtype=np.float64)
        d = self.dt
        I3 = np.eye(3)
        q_tgt = np.asarray(q_target, dtype=np.float64)
        use_vel_mode = (self.input_mode == "position_velocity") and (vel_target is not None)
        clipped_vel = (
            np.clip(np.asarray(vel_target, dtype=np.float64), -self.vmax, self.vmax) if use_vel_mode else None
        )

        for s in range(5):
            is_upd = (s == self.t_delay) and bool(target_updated)
            elapsed = min(self.ticks_since, 100) * d
            max_delta = self.vmax * elapsed
            new_acc = np.clip(
                self.accepted_target + np.clip(q_tgt - self.accepted_target, -max_delta, max_delta),
                self.qmin,
                self.qmax,
            )
            if is_upd:
                self.accepted_target = new_acc

            if not use_vel_mode:
                pred_x = self.target_x @ self.F.T
                pred_P = np.einsum("ij,njk,lk->nil", self.F, self.cov, self.F) + self.Q[None, :, :]
                if is_upd:
                    innov = self.accepted_target - pred_x[:, 0]
                    S = pred_P[:, 0, 0] + self.mvar
                    K = pred_P[:, :, 0] / S[:, None]
                    self.target_x = pred_x + K * innov[:, None]
                    L = I3[None, :, :] - K[:, :, None] * np.array([1.0, 0.0, 0.0])[None, None, :]
                    self.cov = (
                        np.einsum("nij,njk,nlk->nil", L, pred_P, L)
                        + self.mvar * K[:, :, None] * K[:, None, :]
                    )
                else:
                    if self.ticks_since <= 20:
                        self.target_x = pred_x
                    else:
                        brk = np.clip(-self.target_x[:, 1] / d, -self.amax, self.amax)
                        dec = self.target_x.copy()
                        dec[:, 2] = np.where(np.abs(self.target_x[:, 1]) <= 1e-6, 0.0, brk)
                        self.target_x = dec @ self.F.T
                    self.cov = pred_P
                est_q = self.target_x[:, 0]
                est_qd = np.clip(self.target_x[:, 1], -self.vmax, self.vmax)
                est_qdd = self.target_x[:, 2]
            else:
                prev_qd = self.target_x[:, 1].copy()
                braked_qd = prev_qd + np.clip(-prev_qd, -self.amax * d, self.amax * d)
                held_qd = prev_qd if self.ticks_since <= 20 else braked_qd
                est_q = self.accepted_target.copy()
                est_qd = clipped_vel if is_upd else held_qd
                est_qdd = np.zeros(7, dtype=np.float64)
                self.target_x[:, 0] = est_q
                self.target_x[:, 1] = est_qd
                self.target_x[:, 2] = est_qdd

            self.tq_buf[self.t_idx] = est_q
            self.tqd_buf[self.t_idx] = est_qd
            self.tqdd_buf[self.t_idx] = est_qdd
            self.t_idx = (self.t_idx + 1) % self.t_len

            fq = np.mean(self.tq_buf, axis=0)
            fqd = np.mean(self.tqd_buf, axis=0)
            fqdd = np.mean(self.tqdd_buf, axis=0)

            ref_qdd = self.kp * (fq - self.q) + self.kd * (self.vff * fqd - self.qd) + self.aff * fqdd
            ref_qdd = np.clip(ref_qdd, -self.amax, self.amax)
            qdd = ref_qdd / (1.0 + self.acc_w)

            safe_min = self.qmin + self.angle_gap
            safe_max = self.qmax - self.angle_gap
            braking = 0.998 * self.amax
            sv_hi = np.minimum(self.vmax, np.sqrt(2.0 * braking * np.maximum(safe_max - self.q, 0.0)))
            sv_lo = np.maximum(-self.vmax, -np.sqrt(2.0 * braking * np.maximum(self.q - safe_min, 0.0)))
            lo = np.maximum(-self.amax, (sv_lo - self.qd) / d)
            hi = np.minimum(self.amax, (sv_hi - self.qd) / d)
            if self.use_jerk_limit:
                lo = np.maximum(lo, self.qdd - self.jmax * d)
                hi = np.minimum(hi, self.qdd + self.jmax * d)
            feas = lo <= hi
            emerg = np.clip(np.zeros_like(qdd), hi, lo)
            qdd = np.where(feas, np.clip(qdd, lo, hi), emerg)

            self.q = self.q + (self.qd + 0.5 * d * qdd) * d
            self.qd = self.qd + d * qdd
            self.qdd = qdd

            self.oq_buf[self.o_idx] = self.q
            self.oqd_buf[self.o_idx] = self.qd
            self.o_idx = (self.o_idx + 1) % self.o_len

            q_hist[s] = np.mean(self.oq_buf, axis=0)
            qd_hist[s] = np.mean(self.oqd_buf, axis=0)
            self.ticks_since = 1 if is_upd else self.ticks_since + 1

        return q_hist, qd_hist
