#!/usr/bin/env python3
"""Pure-NumPy + CPU-MuJoCo real-robot deployment runtime for two-arm MJX policies.

This module intentionally avoids importing JAX, MJX, or the training stack so it
can run directly on a 200 Hz real-robot host with only NumPy and CPU MuJoCo
(optional if safety projection is delegated to the host controller).

Provided components:
  - ``TwoArmPolicyActor``: loads ``policy.pkl`` / training checkpoints via a
    JAX-free unpickler, runs the 2-branch tanh MLP + ``phase_bounded`` mean
    transform, and decodes receiver-frame actions back into physical (Right, Left)
    joint order.
  - ``TwoArmObservationBuilder``: constructs the exact 114-D
    ``two_arm_receiver_frame_v13`` observation vector.
  - ``TwoArmSafetyProjectorNP``: CPU-MuJoCo + NumPy port of
    ``pingpong_controller.control.two_arm_safety.project_joint_command``
    (cross-arm clearance, self/torso collision, midline, workspace, startup
    orientation nullspace projection, and startup Z-range projection).
  - ``TwoArmPhaseTracker``: real-robot autonomous startup -> passing phase and
    next-receiver state machine using mocap ball trajectory & paddle kinematics.
  - ``TwoArmDeploymentController``: end-to-end 200 Hz ``reset()`` / ``step()``
    controller combining observation building, actor inference, safety
    projection, and persistent ``q_ref`` integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Optional, Sequence

import numpy as np

from pingpong_controller.deployment.d455_ball_tracker import (
    build_tracked_init_history_np,
    init_ball_tracker_np,
    step_ball_tracker_np,
)


OBS_DIM = 114
ACT_DIM = 14
OBSERVATION_SCHEMA = "two_arm_receiver_frame_v13"


class _SafeDeployUnpickler(pickle.Unpickler):
    """Unpickle MJX checkpoints on pure-NumPy hosts without JAX/training deps."""

    def find_class(self, module: str, name: str):
        if module.startswith(("jax", "jaxlib", "flax", "optax")):
            return _DummyObject
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return _DummyObject


class _DummyObject:
    """Lightweight container for unused optimizer/JAX-namedtuple checkpoint fields."""

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


def _extract_params(payload: dict) -> dict:
    """Extract actor parameter dict from either a release policy.pkl or full ckpt."""
    if "params" in payload and isinstance(payload["params"], dict) and "pi" in payload["params"]:
        return payload["params"]
    learner = payload.get("learner")
    if learner is not None:
        if hasattr(learner, "params"):
            return learner.params
        if isinstance(learner, dict) and "params" in learner:
            return learner["params"]
        if hasattr(learner, "_args") and len(learner._args) >= 1 and isinstance(learner._args[0], dict):
            return learner._args[0]
    if "sampled_policy_params" in payload and isinstance(payload["sampled_policy_params"], dict):
        return payload["sampled_policy_params"]
    raise KeyError("Could not locate actor parameters ('params', 'learner.params', or 'sampled_policy_params')")


def joint_frame_np(values: np.ndarray, receiver: int, mirror_signs: np.ndarray) -> np.ndarray:
    """Map (2, 7) joint array between physical (R, L) and policy (receiver, idle) order."""
    arr = np.asarray(values, dtype=np.float32).reshape(2, 7)
    if int(receiver) == 1:
        return (arr[::-1] * mirror_signs[None, :]).astype(np.float32)
    return arr.astype(np.float32)


def position_frame_np(values: np.ndarray, receiver: int, *, swap_arms: bool = False) -> np.ndarray:
    """Reflect X coordinate (and optionally swap arm axis 0) when left arm receives."""
    arr = np.asarray(values, dtype=np.float32)
    if int(receiver) == 1:
        mirrored = arr[::-1] if swap_arms else arr
        return (mirrored * np.array([-1.0, 1.0, 1.0], dtype=np.float32)).astype(np.float32)
    return arr.astype(np.float32)


def rotation_frame_np(rotations: np.ndarray, receiver: int, local_axis_signs: np.ndarray) -> np.ndarray:
    """Reflect (2, 3, 3) site rotation matrices when left arm receives."""
    rot = np.asarray(rotations, dtype=np.float32).reshape(2, 3, 3)
    if int(receiver) == 1:
        return (
            rot[::-1]
            * np.array([-1.0, 1.0, 1.0], dtype=np.float32)[None, :, None]
            * local_axis_signs[None, None, :]
        ).astype(np.float32)
    return rot.astype(np.float32)


def phase_bounded_mean_np(mean: np.ndarray, phase_bit: float, *, linear_fraction: float = 0.98) -> np.ndarray:
    """Exact NumPy port of ``interface.phase_bounded_mean``."""
    raw = np.asarray(mean, dtype=np.float32)
    if float(phase_bit) < 0.5:
        return np.tanh(raw).astype(np.float32)
    mag = np.abs(raw)
    lf = np.float32(linear_fraction)
    span = np.float32(1.0) - lf
    denom = np.maximum(mag + np.float32(1.0) - np.float32(2.0) * lf, span)
    tail = np.sign(raw) * (np.float32(1.0) - (span * span) / denom)
    return np.where(mag <= lf, raw, tail).astype(np.float32)


def steady_state_rmp_covariance_np(
    dt_s: float = 0.001,
    servo_steps: int = 5,
    delay_steps: int = 2,
    process_var: float = 20000.0,
    measure_var: float = 1.0e-5,
) -> np.ndarray:
    """Compute the 200 Hz steady-state 3x3 RMP Kalman covariance ``P_warm``."""
    F = np.array(
        [[1.0, dt_s, 0.5 * dt_s * dt_s], [0.0, 1.0, dt_s], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    Q = float(process_var) * np.array(
        [
            [dt_s**5 / 20.0, dt_s**4 / 8.0, dt_s**3 / 6.0],
            [dt_s**4 / 8.0, dt_s**3 / 3.0, dt_s**2 / 2.0],
            [dt_s**3 / 6.0, dt_s**2 / 2.0, dt_s],
        ],
        dtype=np.float64,
    )
    R = float(measure_var)
    H = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    P = np.diag([0.01, 0.0, 0.0])
    for _ in range(1000):
        for tick in range(int(servo_steps)):
            P = F @ P @ F.T + Q
            if tick == int(delay_steps):
                S = float(H @ P @ H.T + R)
                K = (P @ H.T) / S
                P = (I - np.outer(K, H)) @ P
                P = 0.5 * (P + P.T)
    return P.astype(np.float32)


class TwoArmPolicyActor:
    """Pure-NumPy deterministic 2-branch actor for ``two_arm_receiver_frame_v13``."""

    def __init__(self, checkpoint_path: str | Path):
        self.checkpoint_path = Path(checkpoint_path)
        with self.checkpoint_path.open("rb") as f:
            payload = _SafeDeployUnpickler(f).load()
        self.observation_schema = str(payload.get("observation_schema", OBSERVATION_SCHEMA))
        if self.observation_schema != OBSERVATION_SCHEMA:
            raise ValueError(f"Expected {OBSERVATION_SCHEMA}, got {self.observation_schema}")
        self.config: dict = payload["training_config"]
        self.update: int = int(payload.get("update", 0))
        self.mean_transform_name: str = str(self.config.get("actor_mean_transform", "phase_bounded"))
        self.linear_fraction: float = float(self.config.get("actor_mean_linear_fraction", 0.98))
        self.mirror_signs = np.asarray(self.config["task"]["mirror_joint_signs"], dtype=np.float32)

        pi = _extract_params(payload)["pi"]
        hidden_keys = sorted((k for k in pi.keys() if k.startswith("l") and k[1:].isdigit()), key=lambda s: int(s[1:]))
        if not hidden_keys or "out" not in pi:
            raise ValueError(f"Unexpected actor parameter keys: {sorted(pi.keys())}")
        self.hidden_layers = [
            (np.asarray(pi[k]["w"], dtype=np.float32), np.asarray(pi[k]["b"], dtype=np.float32))
            for k in hidden_keys
        ]
        self.wo = np.asarray(pi["out"]["w"], dtype=np.float32)
        self.bo = np.asarray(pi["out"]["b"], dtype=np.float32)
        w0 = self.hidden_layers[0][0]
        self.is_branched = w0.ndim == 3
        if self.is_branched:
            if w0.shape[0] != 2 or w0.shape[1] != OBS_DIM or self.wo.shape[-1] != ACT_DIM:
                raise ValueError(f"Unexpected branched actor shapes: w1={w0.shape}, wo={self.wo.shape}")
        else:
            if w0.shape[0] != OBS_DIM or self.wo.shape[-1] != ACT_DIM:
                raise ValueError(f"Unexpected actor shapes: w1={w0.shape}, wo={self.wo.shape}")

    def raw_policy_mean(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.shape != (OBS_DIM,):
            raise ValueError(f"Expected ({OBS_DIM},) observation, got {x.shape}")
        if self.is_branched:
            br = 1 if float(x[-1]) > 0.5 else 0
            h = x
            for w, b in self.hidden_layers:
                h = np.tanh(h @ w[br] + b[br])
            return (h @ self.wo[br] + self.bo[br]).astype(np.float32)
        h = x
        for w, b in self.hidden_layers:
            h = np.tanh(h @ w + b)
        return (h @ self.wo + self.bo).astype(np.float32)

    def policy_mean(self, obs: np.ndarray) -> np.ndarray:
        raw = self.raw_policy_mean(obs)
        phase_bit = float(obs[-1])
        if self.mean_transform_name == "phase_bounded":
            return phase_bounded_mean_np(raw, phase_bit, linear_fraction=self.linear_fraction)
        if self.mean_transform_name == "startup_tanh":
            return np.tanh(raw).astype(np.float32) if phase_bit < 0.5 else raw
        raise ValueError(f"Unsupported actor_mean_transform: {self.mean_transform_name}")

    def decode_physical_action(self, policy_action: np.ndarray, next_arm: int) -> np.ndarray:
        """Map clipped receiver-order policy action -> physical (Right[0:7], Left[7:14])."""
        clipped = np.clip(np.asarray(policy_action, dtype=np.float32), -1.0, 1.0)
        return joint_frame_np(clipped.reshape(2, 7), next_arm, self.mirror_signs).ravel()


class TwoArmObservationBuilder:
    """Exact pure-NumPy 114-D ``two_arm_receiver_frame_v13`` observation builder."""

    def __init__(self, training_config: dict):
        t = training_config["task"]
        c = training_config["control"]
        qr = np.deg2rad(np.asarray(t["right_prepare_degrees"], dtype=np.float32))
        self.mirror_signs = np.asarray(t["mirror_joint_signs"], dtype=np.float32)
        self.racket_axis_signs = np.asarray(t["mirror_racket_axis_signs"], dtype=np.float32)
        self.prepare = np.stack([qr, qr * self.mirror_signs], axis=0).astype(np.float32)
        startup_q = t.get("startup_right_prepare_degrees", [])
        self.startup_prepare = self.prepare.copy()
        if startup_q:
            self.startup_prepare[0] = np.deg2rad(np.asarray(startup_q, dtype=np.float32))
        self.vmax = np.deg2rad(np.asarray(c["vmax_degrees"], dtype=np.float32))
        self.ref_scale = np.float32(t["observation_reference_scale_rad"])
        self.pos_scale = np.asarray(t["observation_position_scale_m"], dtype=np.float32)
        self.age_scale = np.float32(t["observation_age_scale_s"])
        nom_r = np.asarray(t["nominal_right_site_m"], dtype=np.float32)
        self.nominal = np.stack([nom_r, nom_r * np.array([-1.0, 1.0, 1.0], dtype=np.float32)], axis=0)

    def build(
        self,
        *,
        q_measured: np.ndarray,
        dq_measured: np.ndarray,
        q_ref: np.ndarray,
        previous_executed_action: np.ndarray,
        ball_history: np.ndarray,
        age_history: np.ndarray,
        site_xpos: np.ndarray,
        site_xmat: np.ndarray,
        ball_observed: bool,
        next_arm: int,
        phase: int,
    ) -> np.ndarray:
        """Assemble the 114-D observation in receiver-mirrored coordinates.

        Args:
            q_measured: (2, 7) measured arm joint positions [rad], row 0=Right, row 1=Left.
            dq_measured: (2, 7) measured arm joint velocities [rad/s].
            q_ref: (2, 7) persistent integrated target joint positions [rad].
            previous_executed_action: (14,) or (2, 7) previous physical executed action in [-1, 1].
            ball_history: (8, 3) most-recent-first mocap ball positions [m] in robot world frame.
            age_history: (8,) age [s] of each entry in ``ball_history``.
            site_xpos: (2, 3) right & left racket site world positions [m].
            site_xmat: (2, 3, 3) right & left racket site world rotation matrices.
            ball_observed: whether a fresh mocap frame arrived on this 200 Hz tick.
            next_arm: 0 (right arm receiving) or 1 (left arm receiving).
            phase: 0 (autonomous right-arm startup) or 1 (two-arm passing).
        """
        q_phys = np.asarray(q_measured, dtype=np.float32).reshape(2, 7)
        dq_phys = np.asarray(dq_measured, dtype=np.float32).reshape(2, 7)
        qref = np.asarray(q_ref, dtype=np.float32).reshape(2, 7)
        prev = np.asarray(previous_executed_action, dtype=np.float32).reshape(2, 7)

        q = joint_frame_np(q_phys, next_arm, self.mirror_signs)
        dq = joint_frame_np(dq_phys, next_arm, self.mirror_signs) / self.vmax
        err = joint_frame_np(qref - q_phys, next_arm, self.mirror_signs) / self.ref_scale
        prev_f = joint_frame_np(prev, next_arm, self.mirror_signs)

        nominal = position_frame_np(self.nominal, next_arm, swap_arms=True)
        origin = np.mean(nominal, axis=0)
        sites = position_frame_np(np.asarray(site_xpos, dtype=np.float32).reshape(2, 3), next_arm, swap_arms=True)
        rotations = rotation_frame_np(np.asarray(site_xmat, dtype=np.float32).reshape(2, 3, 3), next_arm, self.racket_axis_signs)
        poses = np.concatenate([(sites - nominal) / self.pos_scale, rotations[:, :, :2].reshape(2, 6)], axis=-1).ravel()
        history = ((position_frame_np(np.asarray(ball_history, dtype=np.float32).reshape(8, 3), next_arm) - origin) / self.pos_scale).ravel()
        ages = np.clip(np.asarray(age_history, dtype=np.float32).reshape(8) / self.age_scale, 0.0, 1.0)
        targets = ((nominal[:, :2] - origin[:2]) / self.pos_scale[:2]).ravel()
        one_hot = np.array([1.0, 0.0], dtype=np.float32) if int(next_arm) == 0 else np.array([0.0, 1.0], dtype=np.float32)

        obs = np.concatenate(
            [
                (q - self.prepare).ravel(),
                dq.ravel(),
                err.ravel(),
                prev_f.ravel(),
                history,
                poses,
                ages,
                targets,
                np.array([1.0 if ball_observed else 0.0], dtype=np.float32),
                one_hot,
                np.array([float(phase)], dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)
        assert obs.shape == (OBS_DIM,)
        return obs


def _segment_distance_np(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    aa = np.sum(u * u, axis=-1)
    bb = np.sum(u * v, axis=-1)
    cc = np.sum(v * v, axis=-1)
    dd = np.sum(u * w, axis=-1)
    ee = np.sum(v * w, axis=-1)
    sa = np.maximum(aa, 1e-20)
    sc = np.maximum(cc, 1e-20)
    zeros = np.zeros_like(aa)
    ones = np.ones_like(aa)
    choices = []
    for s, t in (
        (zeros, np.clip(ee / sc, 0.0, 1.0)),
        (ones, np.clip((ee + bb) / sc, 0.0, 1.0)),
        (np.clip(-dd / sa, 0.0, 1.0), zeros),
        (np.clip((bb - dd) / sa, 0.0, 1.0), ones),
    ):
        diff = w + s[..., None] * u - t[..., None] * v
        choices.append(np.sum(diff * diff, axis=-1))
    det = aa * cc - bb * bb
    s = (bb * ee - cc * dd) / np.maximum(det, 1e-20)
    t = (aa * ee - bb * dd) / np.maximum(det, 1e-20)
    valid = (det > 1e-16) & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
    interior = w + s[..., None] * u - t[..., None] * v
    choices.append(np.where(valid, np.sum(interior * interior, axis=-1), np.inf))
    return np.sqrt(np.maximum(np.min(np.stack(choices, axis=0), axis=0), 0.0))


def _relative_roll_pitch_np(reference: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    rel = np.einsum("aji,ajk->aik", reference, rotation)
    roll = np.arctan2(rel[:, 2, 1], rel[:, 2, 2])
    pitch = np.arctan2(-rel[:, 2, 0], np.sqrt(rel[:, 0, 0] ** 2 + rel[:, 1, 0] ** 2))
    return np.stack((roll, pitch), axis=-1)


class TwoArmSafetyProjectorNP:
    """CPU-MuJoCo + NumPy port of ``two_arm_safety.project_joint_command``.

    Provides identical cross-arm clearance, self/torso collision, midline,
    workspace, startup orientation nullspace, and startup Z-range projection
    without importing JAX or MJX.
    """

    def __init__(self, xml_path: str | Path, training_config: dict):
        import mujoco as mj
        from pingpong_controller.simulation.two_arm_model import build_model

        self._mj = mj
        self.cfg = training_config["control"]
        self.task_cfg = training_config["task"]
        self.dt = float(self.cfg["dt"])
        self.model, self.ids = build_model(Path(xml_path), training_config)
        self._data = mj.MjData(self.model)

        self.qids = np.asarray(self.ids["q"], dtype=np.int32)
        self.dqids = np.asarray(self.ids["dq"], dtype=np.int32)
        self.jids = np.asarray(self.ids["joints"], dtype=np.int32)
        self.sites = np.asarray(self.ids["sites"], dtype=np.int32)
        self.qmin = (self.model.jnt_range[self.jids, 0].reshape(2, 7) + float(self.cfg["joint_margin_rad"])).astype(np.float32)
        self.qmax = (self.model.jnt_range[self.jids, 1].reshape(2, 7) - float(self.cfg["joint_margin_rad"])).astype(np.float32)
        self.vmax = np.deg2rad(np.asarray(self.cfg["vmax_degrees"], dtype=np.float32))
        nom_r = np.asarray(self.task_cfg["nominal_right_site_m"], dtype=np.float32)
        self.nominal = np.stack([nom_r, nom_r * np.array([-1.0, 1.0, 1.0], dtype=np.float32)], axis=0)

        # Build conservative bounding capsules / spheres / AABBs identical to GeometryGuard
        selected, arm_sides = [], {"left": [], "right": []}
        for g in range(self.model.ngeom):
            name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])) or ""
            if self.model.geom_group[g] != 0 or g == self.ids["ball"]:
                continue
            if self.model.geom_type[g] not in (mj.mjtGeom.mjGEOM_MESH, mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_BOX):
                continue
            selected.append(g)
            for side in arm_sides:
                if name.startswith(side):
                    arm_sides[side].append(len(selected) - 1)
        arrays = [[] for _ in range(6)]
        for g in selected:
            typ = self.model.geom_type[g]
            if typ == mj.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[g]
                adr = self.model.mesh_vertadr[mesh]
                verts = self.model.mesh_vert[adr : adr + self.model.mesh_vertnum[mesh]].astype(np.float64)
                lo, hi = verts.min(0), verts.max(0)
                center, half = (lo + hi) / 2.0, (hi - lo) / 2.0 + 1e-6
                _, axes = np.linalg.eigh(np.cov(verts.T))
                axis = axes[:, -1]
                proj = (verts - center) @ axis
                a, b = center + proj.min() * axis, center + proj.max() * axis
                radius = np.linalg.norm(verts - center - proj[:, None] * axis, axis=1).max() + 1e-6
                sphere = np.linalg.norm(verts - center, axis=1).max() + 1e-6
            elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
                r, h = self.model.geom_size[g, :2]
                center = np.zeros(3); half = np.array([r, r, h]) + 1e-6
                a = np.array([0.0, 0.0, -h]); b = -a; radius = r + 1e-6; sphere = float(np.hypot(r, h)) + 1e-6
            else:
                half = self.model.geom_size[g] + 1e-6; center = np.zeros(3)
                axis = int(np.argmax(half)); a = np.zeros(3); a[axis] = -half[axis]; b = -a
                radius = float(np.linalg.norm(np.delete(half, axis))) + 1e-6
                sphere = float(np.linalg.norm(half))
            for arr, val in zip(arrays, (center, half, a, b, radius, sphere)):
                arr.append(val)
        self.geoms = np.asarray(selected, dtype=np.int32)
        self.center, self.half, self.a, self.b, self.radius, self.sphere = [np.asarray(x, dtype=np.float32) for x in arrays]
        self.left = np.asarray([l for l in arm_sides["left"] for r in arm_sides["right"]], dtype=np.int32)
        self.right = np.asarray([r for l in arm_sides["left"] for r in arm_sides["right"]], dtype=np.int32)
        self.wrist = np.asarray(
            [
                i
                for side in ("right", "left")
                for i in arm_sides[side]
                if (mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[selected[i]])) or "")
                in (side + "07", side + "_racket")
            ],
            dtype=np.int32,
        )
        self.wrist_sign = np.asarray(
            [
                -1.0
                if (mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[selected[int(i)]])) or "").startswith("right")
                else 1.0
                for i in self.wrist
            ],
            dtype=np.float32,
        )
        labels = [mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])) or "" for g in selected]

        def arm_link(name: str):
            for side in ("right", "left"):
                if name.startswith(side):
                    return side, (8 if name == side + "_racket" else int(name[-2:]))
            return None, 0

        self_pairs = []
        for i, name in enumerate(labels):
            side, link = arm_link(name)
            if side is None:
                continue
            for j, other in enumerate(labels):
                oside, olink = arm_link(other)
                if side == oside and i > j and abs(link - olink) >= 3:
                    self_pairs.append((i, j))
                elif oside is None and link >= 3:
                    self_pairs.append((i, j))
        self.self_left = np.asarray([a for a, _ in self_pairs], dtype=np.int32)
        self.self_right = np.asarray([b for _, b in self_pairs], dtype=np.int32)

        # Prepared site rotations for startup orientation guard
        right_q = np.deg2rad(np.asarray(self.task_cfg["right_prepare_degrees"], dtype=np.float32))
        mirror = np.asarray(self.task_cfg["mirror_joint_signs"], dtype=np.float32)
        prep = np.stack([right_q, right_q * mirror], axis=0)
        _, self.prepare_rotations, _, _, _, _ = self.fk(prep)
        startup_q = self.task_cfg.get("startup_right_prepare_degrees", [])
        if startup_q:
            sprep = prep.copy()
            sprep[0] = np.deg2rad(np.asarray(startup_q, dtype=np.float32))
            _, self.startup_prepare_rotations, _, _, _, _ = self.fk(sprep)
        else:
            self.startup_prepare_rotations = self.prepare_rotations.copy()

    def fk(self, q_2x7: np.ndarray):
        """Run CPU MuJoCo kinematics for (2, 7) arm joints."""
        self._data.qpos[:] = 0.0
        self._data.qpos[self.qids] = np.asarray(q_2x7, dtype=np.float64).ravel()
        self._mj.mj_kinematics(self.model, self._data)
        site_xpos = self._data.site_xpos[self.sites].astype(np.float32).copy()
        site_xmat = self._data.site_xmat[self.sites].reshape(2, 3, 3).astype(np.float32).copy()
        geom_xpos = self._data.geom_xpos[self.geoms].astype(np.float32).copy()
        geom_xmat = self._data.geom_xmat[self.geoms].reshape(-1, 3, 3).astype(np.float32).copy()
        xaxis = self._data.xaxis[self.jids].reshape(2, 7, 3).astype(np.float32).copy()
        xanchor = self._data.xanchor[self.jids].reshape(2, 7, 3).astype(np.float32).copy()
        return site_xpos, site_xmat, geom_xpos, geom_xmat, xaxis, xanchor

    def _world(self, geom_xpos: np.ndarray, geom_xmat: np.ndarray):
        rot = lambda x: np.einsum("gij,gj->gi", geom_xmat, x)
        center = geom_xpos + rot(self.center)
        span = np.einsum("gi,gi->g", np.abs(geom_xmat[:, 0, :]), self.half)
        return center, geom_xpos + rot(self.a), geom_xpos + rot(self.b), center[:, 0] - span, center[:, 0] + span

    def _pair_distances(self, geom_xmat: np.ndarray, world, l_idx: np.ndarray, r_idx: np.ndarray) -> np.ndarray:
        c, a, b, _, _ = world
        capsule = _segment_distance_np(a[l_idx], b[l_idx], a[r_idx], b[r_idx]) - self.radius[l_idx] - self.radius[r_idx]
        sphere = np.linalg.norm(c[l_idx] - c[r_idx], axis=-1) - self.sphere[l_idx] - self.sphere[r_idx]
        span = np.einsum("gij,gj->gi", np.abs(geom_xmat), self.half)
        gap = np.abs(c[l_idx] - c[r_idx]) - span[l_idx] - span[r_idx]
        aabb = np.linalg.norm(np.maximum(gap, 0.0), axis=-1) + np.minimum(np.max(gap, axis=-1), 0.0)
        return np.maximum(np.maximum(capsule, sphere), aabb)

    def _workspace_margins(self, site_xpos: np.ndarray, world):
        _, _, _, lo, hi = world
        w = self.wrist
        middle = np.where(self.wrist_sign > 0.0, lo[w], -hi[w]) - float(self.cfg["midline_margin_m"])
        zmin = site_xpos[:, 2] - float(self.cfg["workspace_z_min_m"])
        zmax = float(self.cfg["workspace_z_max_m"]) - site_xpos[:, 2]
        xy = float(self.cfg["workspace_xy_radius_m"]) - np.linalg.norm(site_xpos[:, :2] - self.nominal[:, :2], axis=-1)
        return middle, zmin, zmax, xy

    def project(
        self,
        *,
        q_measured: np.ndarray,
        dq_measured: np.ndarray,
        q_ref: np.ndarray,
        physical_action: np.ndarray,
        startup: bool,
        pending_qs: Optional[Sequence[np.ndarray]] = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Project a physical 14-D velocity action into a safe next ``q_ref``.

        Returns:
            ``(next_q_ref_2x7, executed_action_14, min_cross_arm_clearance_m)``
        """
        cfg = self.cfg
        measured = np.asarray(q_measured, dtype=np.float32).reshape(2, 7)
        velocity = np.asarray(dq_measured, dtype=np.float32).reshape(2, 7)
        qref = np.asarray(q_ref, dtype=np.float32).reshape(2, 7)
        act = np.clip(np.asarray(physical_action, dtype=np.float32).reshape(2, 7), -1.0, 1.0)

        cur_sites, _, cur_gp, cur_gm, _, _ = self.fk(measured)
        cur_world = self._world(cur_gp, cur_gm)
        distances = self._pair_distances(cur_gm, cur_world, self.left, self.right)

        stop_s = float(cfg["clearance_stopping_s"])
        _, _, fut_gp, fut_gm, _, _ = self.fk(measured + velocity * stop_s)
        fut_dists = self._pair_distances(fut_gm, self._world(fut_gp, fut_gm), self.left, self.right)
        closing = np.maximum((distances - fut_dists) / stop_s, 0.0)

        ref_sites, ref_rmat, ref_gp, ref_gm, ref_axes, ref_anchors = self.fk(qref)
        ref_world = self._world(ref_gp, ref_gm)
        ref_distances = self._pair_distances(ref_gm, ref_world, self.left, self.right)

        pending_min = ref_distances.copy()
        if pending_qs:
            for pq in pending_qs:
                _, _, pgp, pgm, _, _ = self.fk(pq)
                pdist = self._pair_distances(pgm, self._world(pgp, pgm), self.left, self.right)
                pending_min = np.minimum(pending_min, pdist)
        pending_closure = np.maximum(distances - pending_min, 0.0)
        buffer = float(cfg["clearance_failure_m"]) + float(cfg["clearance_margin_m"]) + np.maximum(
            float(cfg["clearance_min_buffer_m"]), np.maximum(stop_s * closing, pending_closure)
        )

        ws_margin = float(cfg.get("workspace_projection_margin_m", 0.0))
        ws_lookahead = float(cfg.get("workspace_projection_lookahead_s", 0.0))
        ws_guard = ws_margin > 0.0 or ws_lookahead > 0.0
        ws_required = None
        if ws_guard:
            cur_m = self._workspace_margins(cur_sites, cur_world)
            ref_m = self._workspace_margins(ref_sites, ref_world)
            if ws_lookahead > 0.0:
                fs, _, fgp, fgm, _, _ = self.fk(measured + velocity * ws_lookahead)
                fut_m = self._workspace_margins(fs, self._world(fgp, fgm))
            else:
                fut_m = cur_m
            ws_required = tuple(
                np.maximum(0.0, np.minimum(ws_margin + np.maximum(cm - fm, 0.0), rm))
                for cm, rm, fm in zip(cur_m, ref_m, fut_m)
            )

        horizon = float(cfg["reference_error_horizon_s"]) * self.vmax
        lo_q = np.maximum(self.qmin, measured - horizon)
        hi_q = np.minimum(self.qmax, measured + horizon)
        proposed = np.clip(qref + self.dt * act * self.vmax, lo_q, hi_q)
        delta = proposed - qref

        orientation_limit = float(cfg.get("startup_orientation_limit_deg", 0.0))
        if orientation_limit > 0.0:
            ref_rotations = self.startup_prepare_rotations
            limit = np.deg2rad(orientation_limit - float(cfg.get("startup_orientation_margin_deg", 0.1))).astype(np.float32)
            reference_angles = _relative_roll_pitch_np(ref_rotations, ref_rmat)
            if startup:
                local_axes = np.einsum("aji,akj->aki", ref_rotations, ref_axes)
                relative = np.einsum("aji,ajk->aik", ref_rotations, ref_rmat)
                row_deriv = local_axes[:, :, 0:1] * relative[:, None, 1, :] - local_axes[:, :, 1:2] * relative[:, None, 0, :]
                roll = (relative[:, None, 2, 2] * row_deriv[:, :, 1] - relative[:, None, 2, 1] * row_deriv[:, :, 2]) / np.maximum(
                    relative[:, None, 2, 1] ** 2 + relative[:, None, 2, 2] ** 2, 1e-8
                )
                pitch = -row_deriv[:, :, 0] / np.sqrt(np.maximum(1.0 - relative[:, None, 2, 0] ** 2, 1e-8))
                rows = np.swapaxes(np.stack((roll, pitch), axis=-1), 1, 2)
                lever = ref_sites[:, None, :] - ref_anchors
                linear = np.swapaxes(np.cross(ref_axes, lever), 1, 2)
                transp = np.swapaxes(linear, 1, 2)
                nullspace = np.eye(7, dtype=np.float32)[None, :, :] - transp @ np.linalg.solve(
                    linear @ transp + 1e-8 * np.eye(3, dtype=np.float32)[None, :, :], linear
                )
                gain = min(float(cfg.get("startup_orientation_cbf_gain_s", 20.0)) * self.dt, 1.0)
                lin_lim = limit - min(1e-4, 0.01 * float(limit))
                lower = gain * (-lin_lim - reference_angles)
                upper = gain * (lin_lim - reference_angles)
                change = delta.copy()
                for _ in range(int(cfg.get("startup_orientation_projection_sweeps", 24))):
                    for axis in range(2):
                        row = rows[:, axis, :]
                        amount = np.sum(row * change, axis=-1)
                        excess = amount - np.clip(amount, lower[:, axis], upper[:, axis])
                        direction = np.einsum("aij,aj->ai", nullspace, row)
                        change = change - direction * (excess / np.maximum(np.sum(row * direction, axis=-1), 1e-8))[:, None]
                target = np.clip(qref + change, np.maximum(lo_q, qref - self.dt * self.vmax), np.minimum(hi_q, qref + self.dt * self.vmax))
                delta = target - qref

        startup_z = float(cfg.get("startup_reference_z_max_m", 0.0))
        startup_z_min = float(cfg.get("startup_reference_z_min_m", 0.0))
        if startup_z > 0.0 or startup_z_min > 0.0:
            hm = float(cfg.get("startup_reference_z_margin_m", 0.0005))
            height_limit = startup_z - hm if startup_z > 0.0 else np.inf
            height_lower = startup_z_min + hm if startup_z_min > 0.0 else -np.inf
            height_origin = ref_sites[:, 2]
            if startup:
                lever = ref_sites[:, None, :] - ref_anchors
                linear = np.swapaxes(np.cross(ref_axes, lever), 1, 2)
                angular = np.swapaxes(ref_axes, 1, 2)
                preserve = np.concatenate((linear[:, :2, :], angular), axis=1)
                transp = np.swapaxes(preserve, 1, 2)
                nullspace = np.eye(7, dtype=np.float32)[None, :, :] - transp @ np.linalg.solve(
                    preserve @ transp + 1e-8 * np.eye(5, dtype=np.float32)[None, :, :], preserve
                )
                row = linear[:, 2, :]
                direction = np.einsum("aij,aj->ai", nullspace, row)
                gain = min(float(cfg.get("startup_orientation_cbf_gain_s", 20.0)) * self.dt, 1.0)
                upper = gain * (height_limit - height_origin)
                lower = gain * (height_lower - height_origin)
                amount = np.sum(row * delta, axis=-1)
                excess = amount - np.clip(amount, lower, upper)
                change = delta - direction * (excess / np.maximum(np.sum(row * direction, axis=-1), 1e-8))[:, None]
                target = np.clip(qref + change, np.maximum(lo_q, qref - self.dt * self.vmax), np.minimum(hi_q, qref + self.dt * self.vmax))
                delta = target - qref

        required = np.maximum(float(cfg["clearance_failure_m"]), np.minimum(buffer, ref_distances))
        max_attempts = int(cfg["projection_backtracks"]) + 1
        scale = 1.0
        found = False
        for _ in range(max_attempts):
            cand_sites, cand_rmat, cand_gp, cand_gm, _, _ = self.fk(qref + scale * delta)
            cand_world = self._world(cand_gp, cand_gm)
            cand_m = self._workspace_margins(cand_sites, cand_world)
            good = bool(
                np.all(self._pair_distances(cand_gm, cand_world, self.left, self.right) >= required)
                and np.all(self._pair_distances(cand_gm, cand_world, self.self_left, self.self_right) >= 0.0)
                and np.all(cand_m[0] >= 0.0)
                and np.all(cand_m[1] >= 0.0)
                and np.all(cand_m[2] >= 0.0)
                and np.all(cand_m[3] >= 0.0)
            )
            if good and ws_guard and ws_required is not None:
                for cm, rm in zip(cand_m, ws_required):
                    if not np.all(cm >= rm - 2e-7):
                        good = False
                        break
            if good and startup and orientation_limit > 0.0:
                rec = min(float(cfg.get("startup_orientation_cbf_gain_s", 20.0)) * self.dt * 0.5, 1.0)
                bound = limit + np.maximum(np.abs(reference_angles) - limit, 0.0) * (1.0 - rec)
                if not np.all(np.abs(_relative_roll_pitch_np(ref_rotations, cand_rmat)) <= bound + 2e-7):
                    good = False
            if good and startup and (startup_z > 0.0 or startup_z_min > 0.0):
                rec = min(float(cfg.get("startup_orientation_cbf_gain_s", 20.0)) * self.dt * 0.5, 1.0)
                ub = height_limit + np.maximum(height_origin - height_limit, 0.0) * (1.0 - rec)
                lb = height_lower - np.maximum(height_lower - height_origin, 0.0) * (1.0 - rec)
                ch = cand_sites[:, 2]
                if not (np.all(ch <= ub + 2e-7) and np.all(ch >= lb - 2e-7)):
                    good = False
            if good:
                found = True
                break
            scale *= 0.5
        if not found:
            scale = 0.0
        target = (qref + scale * delta).astype(np.float32)
        executed = ((target - qref) / (self.dt * self.vmax)).astype(np.float32).ravel()
        return target, executed, float(np.min(distances))


@dataclass
class PhaseState:
    phase: int = 0
    next_arm: int = 0
    stable_count: int = 0
    handoffs: int = 0
    flight_id: int = 0
    elapsed_s: float = 0.0


class TwoArmPhaseTracker:
    """Real-robot phase & receiver state machine from 90 Hz mocap ball trajectory.

    Replicates the training autonomous startup -> passing transition:
      - Starts in ``phase = 0``, ``next_arm = 0`` (right arm self-juggling).
      - Counts right-arm self bounces after the initial transition schedule
        (default 3 lifts -> ``flight_id >= 4``), checking ``apex in [1.40, 1.55] m``
        and mean contact radial eccentricity ``<= center_threshold_m`` over
        ``stable_hits = 5`` consecutive bounces.
      - Once confirmed, switches ``phase = 1`` (two-arm passing). During passing,
        whenever the ball leaves the currently receiving paddle upward and
        crosses toward the opposite side (or departs contact), ``next_arm`` flips
        ``0 <-> 1``.
    """

    def __init__(self, training_config: dict):
        t = training_config["task"]
        p = training_config["physics"]
        self.dt = float(training_config["control"]["dt"])
        self.apex_band = tuple(float(x) for x in t["apex_band_m"])
        self.stable_hits = int(t["stable_hits"])
        self.center_threshold_m = float(t["center_threshold_m"])
        self.transition_count = max(1, len(t.get("startup_apex_schedule_m", [])) - 1)
        self.ball_radius = float(p["ball_radius"])
        self.racket_radius = float(p["racket_radius"])
        self.racket_half_thick = float(p["racket_half_thickness"])
        self.contact_gap = float(t.get("contact_release_gap_m", 0.02))
        self.min_flight_s = float(t.get("minimum_flight_s", 0.15))
        self.reset()

    def reset(self):
        self.state = PhaseState()
        self._prev_ball: Optional[np.ndarray] = None
        self._prev_fresh_s: float = -1.0
        self._prev_vz: float = 0.0
        self._in_contact = np.array([False, False], dtype=bool)
        self._last_hit_s = -1.0
        self._flight_peak_z = 0.0
        self._flight_ecc = 0.0
        self._apex_seen = False
        self._ecc_ring: list[float] = []

    def update(self, ball_pos: np.ndarray, site_xpos: np.ndarray, site_xmat: np.ndarray, *, fresh: bool) -> PhaseState:
        self.state.elapsed_s += self.dt
        ball = np.asarray(ball_pos, dtype=np.float32).reshape(3)
        sites = np.asarray(site_xpos, dtype=np.float32).reshape(2, 3)
        rmat = np.asarray(site_xmat, dtype=np.float32).reshape(2, 3, 3)

        # Estimate ball vertical velocity on fresh frames using actual inter-frame dt (works at 60/90/200 Hz)
        vz = self._prev_vz
        if fresh and self._prev_ball is not None:
            dt_obs = (
                float(np.clip(self.state.elapsed_s - self._prev_fresh_s, self.dt, 0.25))
                if self._prev_fresh_s >= 0.0
                else max(self.dt, 1.0 / 90.0)
            )
            vz = float((ball[2] - self._prev_ball[2]) / dt_obs)

        # Geometric paddle proximity contact detector (mocap-friendly hysteresis)
        local = np.einsum("gji,gj->gi", rmat, ball[None, :] - sites)
        radial = np.linalg.norm(local[:, :2], axis=-1)
        axial = np.abs(local[:, 2]) - self.racket_half_thick
        near_enter = (radial <= self.racket_radius + self.ball_radius) & (local[:, 2] >= -0.01) & (axial <= self.ball_radius + 0.018)
        near_stay = (radial <= self.racket_radius + self.ball_radius + 0.015) & (axial <= self.ball_radius + self.contact_gap + 0.015)

        enter = near_enter & ~self._in_contact
        leave = self._in_contact & ~near_stay
        self._in_contact = near_enter | (self._in_contact & near_stay)

        arm = int(self.state.next_arm)
        if enter[arm] and (self.state.elapsed_s - self._last_hit_s >= self.min_flight_s or self.state.flight_id == 0):
            self._flight_ecc = float(radial[arm])
            self._last_hit_s = self.state.elapsed_s
            if self.state.phase == 1 and self.state.flight_id > 0:
                self.state.handoffs += 1

        if leave[arm] and vz > 0.2:
            self.state.flight_id += 1
            self._flight_peak_z = float(ball[2])
            self._apex_seen = False
            if self.state.phase == 1:
                self.state.next_arm = 1 - arm

        self._flight_peak_z = max(self._flight_peak_z, float(ball[2]))
        if fresh and not self._apex_seen and self._prev_vz > 0.05 and vz <= 0.0 and self.state.flight_id > 0:
            self._apex_seen = True
            if self.state.phase == 0 and self.state.flight_id > self.transition_count:
                in_band = self.apex_band[0] <= self._flight_peak_z <= self.apex_band[1]
                self._ecc_ring.append(self._flight_ecc)
                self._ecc_ring = self._ecc_ring[-self.stable_hits :]
                self.state.stable_count = min(self.state.stable_count + 1, self.stable_hits) if in_band else 0
                if (
                    self.state.stable_count >= self.stable_hits
                    and len(self._ecc_ring) >= self.stable_hits
                    and float(np.mean(self._ecc_ring)) <= self.center_threshold_m
                ):
                    self.state.phase = 1

        if fresh:
            self._prev_ball = ball.copy()
            self._prev_fresh_s = float(self.state.elapsed_s)
            self._prev_vz = vz
        return self.state


class TwoArmDeploymentController:
    """High-level 200 Hz pure-NumPy + CPU-MuJoCo real-robot controller."""

    def __init__(self, checkpoint_path: str | Path, xml_path: str | Path):
        self.actor = TwoArmPolicyActor(checkpoint_path)
        self.obs_builder = TwoArmObservationBuilder(self.actor.config)
        self.projector = TwoArmSafetyProjectorNP(xml_path, self.actor.config)
        self.phase_tracker = TwoArmPhaseTracker(self.actor.config)
        self.dt = float(self.actor.config["control"]["dt"])
        self.ball_tracker_enabled = bool(self.actor.config.get("task", {}).get("sim2real_ball_tracker_enabled", False))
        self.ball_tracker = None
        self.q_ref = self.obs_builder.startup_prepare.copy()
        self.prev_executed = np.zeros(ACT_DIM, dtype=np.float32)
        self.ball_history = np.zeros((8, 3), dtype=np.float32)
        self.age_history = np.zeros(8, dtype=np.float32)

    def reset(self, q_measured: np.ndarray, ball_pos: np.ndarray):
        self.q_ref = np.asarray(q_measured, dtype=np.float32).reshape(2, 7).copy()
        self.prev_executed = np.zeros(ACT_DIM, dtype=np.float32)
        ball = np.asarray(ball_pos, dtype=np.float32).reshape(3)
        self.ball_history = np.broadcast_to(ball[None, :], (8, 3)).copy()
        self.age_history = np.zeros(8, dtype=np.float32)
        if self.ball_tracker_enabled:
            self.ball_tracker = init_ball_tracker_np(self.ball_history, self.age_history)
            self.ball_history = build_tracked_init_history_np(self.ball_tracker, n_ticks=8, dt_ctrl=self.dt)
        else:
            self.ball_tracker = None
        self.phase_tracker.reset()

    def step(
        self,
        q_measured: np.ndarray,
        dq_measured: np.ndarray,
        ball_pos: np.ndarray,
        *,
        ball_fresh: bool,
        ball_age_s: float = 0.0,
        phase_override: Optional[int] = None,
        next_arm_override: Optional[int] = None,
        pending_qs: Optional[Sequence[np.ndarray]] = None,
    ) -> tuple[np.ndarray, dict]:
        """Run one 200 Hz control tick.

        Returns ``(q_ref_target_2x7, info_dict)`` where ``q_ref_target_2x7`` is
        sent directly to the robot's 200 Hz dual-arm RMP target topic.
        """
        q_m = np.asarray(q_measured, dtype=np.float32).reshape(2, 7)
        dq_m = np.asarray(dq_measured, dtype=np.float32).reshape(2, 7)
        ball = np.asarray(ball_pos, dtype=np.float32).reshape(3)

        if self.ball_tracker_enabled:
            if self.ball_tracker is None:
                self.ball_tracker = init_ball_tracker_np(self.ball_history, self.age_history)
            raw_age = float(ball_age_s) if ball_fresh else float(self.age_history[0] + self.dt)
            self.ball_tracker, seen, age = step_ball_tracker_np(
                self.ball_tracker, ball, raw_age, bool(ball_fresh), dt_ctrl=self.dt
            )
        else:
            seen = ball if ball_fresh else self.ball_history[0]
            age = float(ball_age_s) if ball_fresh else float(self.age_history[0] + self.dt)
        self.ball_history = np.roll(self.ball_history, 1, axis=0)
        self.ball_history[0] = seen
        self.age_history = np.roll(self.age_history + self.dt, 1, axis=0)
        self.age_history[0] = age

        site_xpos, site_xmat, _, _, _, _ = self.projector.fk(q_m)
        pstate = self.phase_tracker.update(seen, site_xpos, site_xmat, fresh=ball_fresh)
        phase = pstate.phase if phase_override is None else int(phase_override)
        next_arm = pstate.next_arm if next_arm_override is None else int(next_arm_override)

        obs = self.obs_builder.build(
            q_measured=q_m,
            dq_measured=dq_m,
            q_ref=self.q_ref,
            previous_executed_action=self.prev_executed,
            ball_history=self.ball_history,
            age_history=self.age_history,
            site_xpos=site_xpos,
            site_xmat=site_xmat,
            ball_observed=ball_fresh,
            next_arm=next_arm,
            phase=phase,
        )
        policy_act = self.actor.policy_mean(obs)
        phys_act = self.actor.decode_physical_action(policy_act, next_arm)
        next_qref, executed, clearance_m = self.projector.project(
            q_measured=q_m,
            dq_measured=dq_m,
            q_ref=self.q_ref,
            physical_action=phys_act,
            startup=(phase == 0),
            pending_qs=pending_qs,
        )
        self.q_ref = next_qref
        self.prev_executed = executed
        return next_qref, {
            "phase": phase,
            "next_arm": next_arm,
            "stable_count": pstate.stable_count,
            "handoffs": pstate.handoffs,
            "clearance_m": clearance_m,
            "executed_action": executed,
            "obs": obs,
        }
