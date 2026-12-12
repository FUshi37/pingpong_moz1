"""Zero-JAX pure-NumPy 200 Hz deployment runtime for mobile_straight_juggling.

Loads ``mobile-straight-mjx-full-v1`` checkpoints without importing JAX, mirrors
the exact 1D-TCN + 5-D physics decoder + phase-aware actor MLP to < 1e-6 FP32
parity, and applies the identical 24-sweep CBF workspace & relative roll/pitch
projection using CPU MuJoCo kinematics.
"""

from __future__ import annotations

import math
from pathlib import Path
import pickle
from typing import Any, Callable

import numpy as np

from pingpong_controller.control.cartesian_pose_action_projection import (
    CartesianPoseConstraintConfig,
    PoseKinematics,
    project_joint_qvel_to_cartesian_pose,
)

from pingpong_controller.tasks.mobile_straight_juggling.spec import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    BALL_HIST_FRAMES,
    CHECKPOINT_SCHEMA,
    HIST_FEAT_DIM,
    HIST_LEN,
    HIST_STRIDE,
    LATENT_DIM,
    OBSERVATION_SCHEMA,
    PHYS_ID_DIM,
)
from pingpong_controller.tasks.mobile_straight_juggling.viabplan_line import (
    DecodedPhysics,
    LinePlanOutput,
    StraightMission,
    ViabPlanLine,
)


# Hardware-verified Mocap/Odom alignment constants from hardware_id_verified.json
DEFAULT_BASE_LEVER_ARM_M = np.array([0.0962, -0.2549], dtype=np.float64)
DEFAULT_FLOOR_TILT_DEG = 1.033
DEFAULT_MOCAP_MINUS_ODOM_DELAY_S = 0.020


class _SafeJaxFreeUnpickler(pickle.Unpickler):
    """Load training checkpoints containing JAX arrays or TrainState on zero-JAX hosts."""

    def find_class(self, module: str, name: str):
        if module.startswith(("jax", "jaxlib")) or module == "pingpong_controller.algorithms.state":
            class _Placeholder:
                def __init__(self, *args, **kwargs):
                    self.args = args
                    self.kwargs = kwargs

                def __setstate__(self, state):
                    self.state = state

            return _Placeholder
        return super().find_class(module, name)


def _to_np(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _conv1d_same_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1) -> np.ndarray:
    """Single-sample SAME-padded Conv1D matching jax.lax.conv_general_dilated (NWC/WIO/NWC)."""
    T, C_in = x.shape
    K, _, _ = w.shape
    out_len = (T + stride - 1) // stride
    pad_total = max((out_len - 1) * stride + K - T, 0)
    pad_l = pad_total // 2
    pad_r = pad_total - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)), mode="constant")
    s0, s1 = xp.strides
    windows = np.lib.stride_tricks.as_strided(
        xp, shape=(out_len, K, C_in), strides=(s0 * stride, s0, s1)
    )
    out = np.einsum("tkc,kco->to", windows.astype(np.float64), w.astype(np.float64), optimize=True)
    return (out + b.astype(np.float64)[None, :]).astype(np.float32)


def _elu_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.where(x64 > 0.0, x64, np.expm1(np.minimum(x64, 0.0))).astype(np.float32)


def _phase_bounded_mean_np(raw: np.ndarray, phase_is_mobile: bool, linear_frac: float = 0.8) -> np.ndarray:
    del phase_is_mobile, linear_frac
    return np.tanh(raw.astype(np.float64)).astype(np.float32)


def _apply_mlp_np(mlp: dict[str, dict[str, np.ndarray]], x: np.ndarray) -> np.ndarray:
    h = np.tanh(x.astype(np.float64) @ mlp["l1"]["w"].astype(np.float64) + mlp["l1"]["b"].astype(np.float64))
    h = np.tanh(h @ mlp["l2"]["w"].astype(np.float64) + mlp["l2"]["b"].astype(np.float64))
    return (h @ mlp["out"]["w"].astype(np.float64) + mlp["out"]["b"].astype(np.float64)).astype(np.float32)


def extract_numpy_weights(params: dict[str, Any]) -> dict[str, Any]:
    """Convert JAX or NumPy HistRL parameter dict into pure-NumPy FP32 arrays."""
    def _conv(obj):
        if isinstance(obj, dict):
            return {k: _conv(v) for k, v in obj.items()}
        return _to_np(obj)

    return {
        "enc": _conv(params["enc"]),
        "id_head": _conv(params["id_head"]),
        "pi": _conv(params["pi"]),
    }


class MobileStraightNumpyPolicy:
    """Pure-NumPy zero-JAX inference engine matching HistRL-S2R JAX forward pass to < 1e-6."""

    def __init__(self, weights: dict[str, Any], nom_damp: float = 0.228086) -> None:
        self.weights = extract_numpy_weights(weights)
        self.nom_damp = float(nom_damp)
        self._cached_z = np.zeros(LATENT_DIM, dtype=np.float32)

    @classmethod
    def from_checkpoint(cls, path: Path) -> "MobileStraightNumpyPolicy":
        with Path(path).open("rb") as f:
            try:
                payload = pickle.load(f)
            except ModuleNotFoundError:
                f.seek(0)
                payload = _SafeJaxFreeUnpickler(f).load()
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"Unsupported checkpoint schema: {payload.get('schema')}")
        if payload.get("observation_schema") != OBSERVATION_SCHEMA:
            raise ValueError(f"Unsupported observation schema: {payload.get('observation_schema')}")
        if "weights" in payload:
            params = payload["weights"]
        else:
            learner = payload["learner"]
            params = learner.params if hasattr(learner, "params") else learner["params"]
        nom_damp = float(payload["training_config"]["physics"]["pair_solref"][1])
        return cls(params, nom_damp=nom_damp)

    def encode_history(self, hist_buf: np.ndarray) -> np.ndarray:
        """Encode ``(32, 31)`` 20 Hz history buffer -> ``(16,)`` latent ``z_t``."""
        h = np.asarray(hist_buf, dtype=np.float32)
        if h.shape != (HIST_LEN, HIST_FEAT_DIM):
            raise ValueError(f"Expected hist_buf shape {(HIST_LEN, HIST_FEAT_DIM)}, got {h.shape}")
        enc = self.weights["enc"]
        h = _elu_np(_conv1d_same_np(h, enc["c1"]["w"], enc["c1"]["b"], stride=1))
        h = _elu_np(_conv1d_same_np(h, enc["c2"]["w"], enc["c2"]["b"], stride=2))
        h = _elu_np(_conv1d_same_np(h, enc["c3"]["w"], enc["c3"]["b"], stride=2))
        pooled = np.concatenate(
            [np.mean(h.astype(np.float64), axis=0), np.mean(h[-3:].astype(np.float64), axis=0), h[-1].astype(np.float64)],
            axis=0,
        )
        z = np.tanh(pooled @ enc["fc"]["w"].astype(np.float64) + enc["fc"]["b"].astype(np.float64)).astype(np.float32)
        self._cached_z = z
        return z

    def decode_physics(self, z: np.ndarray | None = None, *, confidence: float = 1.0) -> DecodedPhysics:
        """Linearly decode 5-D body-frame physical state for upward ViabPlan-Line coupling."""
        zv = self._cached_z if z is None else np.asarray(z, dtype=np.float32)
        head = self.weights["id_head"]
        raw = zv.astype(np.float64) @ head["w"].astype(np.float64) + head["b"].astype(np.float64)
        mount_roll = float(np.clip(raw[0] * math.radians(5.0), -math.radians(8.0), math.radians(8.0)))
        mount_pitch = float(np.clip(raw[1] * math.radians(5.0), -math.radians(8.0), math.radians(8.0)))
        aero_bx = float(np.clip(raw[2], -1.5, 1.5))
        aero_by = float(np.clip(raw[3], -1.5, 1.5))
        damp_delta = float(np.clip(raw[4] * 0.08, -0.07, 0.12))
        e_eff = float(np.clip(0.678 - 1.32 * damp_delta, 0.50, 0.85))
        return DecodedPhysics(
            mount_roll_rad=mount_roll,
            mount_pitch_rad=mount_pitch,
            aero_body_xy=(aero_bx, aero_by),
            e_eff=e_eff,
            confidence=float(confidence),
        )

    def act(
        self,
        actor_obs: np.ndarray,
        hist_buf: np.ndarray | None = None,
        *,
        recompute_z: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute deterministic 7-DoF normalized QVEL action ``[-1, 1]`` and latent ``z_t``."""
        obs = np.asarray(actor_obs, dtype=np.float32)
        if obs.shape != (ACTOR_OBS_DIM,):
            raise ValueError(f"Expected actor_obs shape {(ACTOR_OBS_DIM,)}, got {obs.shape}")
        if recompute_z and hist_buf is not None:
            z = self.encode_history(hist_buf)
        else:
            z = self._cached_z
        x = np.concatenate([obs, z], axis=0)
        raw_mean = _apply_mlp_np(self.weights["pi"], x)
        phase_mobile = bool(obs[-2] > 0.5)
        action = _phase_bounded_mean_np(raw_mean, phase_mobile)
        return action, z


def export_numpy_policy_bundle(checkpoint_path: Path, output_path: Path) -> Path:
    """Export a zero-JAX pure-NumPy deployment bundle from a full MJX checkpoint."""
    policy = MobileStraightNumpyPolicy.from_checkpoint(checkpoint_path)
    with Path(checkpoint_path).open("rb") as f:
        payload = pickle.load(f)
    bundle = {
        "schema": CHECKPOINT_SCHEMA,
        "observation_schema": OBSERVATION_SCHEMA,
        "training_config": payload["training_config"],
        "update": payload.get("update", 0),
        "stage": payload.get("stage", 0),
        "weights": policy.weights,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return output_path


def mocap_base_xy_from_rigid_body(
    p_rb_world_xy: np.ndarray,
    yaw_rad: float,
    lever_arm_xy: np.ndarray = DEFAULT_BASE_LEVER_ARM_M,
) -> np.ndarray:
    """Recover true chassis center XY from Mocap rigid-body marker frame using calibrated lever arm."""
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return np.asarray(p_rb_world_xy, dtype=np.float64) - R @ np.asarray(lever_arm_xy, dtype=np.float64)


class CpuSingleArmCbfProjector:
    """Zero-JAX CPU MuJoCo 24-sweep CBF workspace & relative roll/pitch safety projector."""

    def __init__(
        self,
        cpu_model: Any,
        ids: dict[str, Any],
        settings: dict[str, Any],
        *,
        rp_limit_deg: float = 12.0,
    ) -> None:
        import mujoco as mj

        self._mj = mj
        self.model = cpu_model
        self.data = mj.MjData(cpu_model)
        self.base_q = np.asarray(ids["base_q"], dtype=np.int32)
        self.arm_q = np.asarray(ids["arm_q"], dtype=np.int32)
        self.arm_jids = np.asarray(ids["arm_jids"], dtype=np.int32)
        self.ee_site = int(ids["ee_site"])
        self.nom_site_pos = np.asarray(ids["nom_site_pos"], dtype=np.float64)
        self.nom_site_mat = np.asarray(ids["nom_site_mat"], dtype=np.float64)

        c = settings["control"]
        self.qmin = np.asarray(cpu_model.jnt_range[self.arm_jids, 0] + float(c["joint_margin_rad"]), dtype=np.float64)
        self.qmax = np.asarray(cpu_model.jnt_range[self.arm_jids, 1] - float(c["joint_margin_rad"]), dtype=np.float64)
        self.vmax = np.deg2rad(np.asarray(c["vmax_degrees"], dtype=np.float64))
        self.ref_err_lim = self.vmax * float(c.get("reference_error_horizon_s", 0.35))
        self.dt = float(c["dt"])

        rp_rad = math.radians(float(rp_limit_deg))
        self.config = CartesianPoseConstraintConfig(
            enabled=True,
            position_bounds_frame="absolute",
            position_lower_offset_m=tuple(float(v) for v in c["workspace_lower_m"]),
            position_upper_offset_m=tuple(float(v) for v in c["workspace_upper_m"]),
            orientation_constraint_mode="relative_rpy_box",
            reference_rotation_matrix=tuple(tuple(float(v) for v in row) for row in self.nom_site_mat),
            rpy_lower_rad=(-rp_rad, -rp_rad, -math.pi),
            rpy_upper_rad=(rp_rad, rp_rad, math.pi),
            rpy_axis_enabled=(True, True, False),
            position_margin_m=float(c.get("workspace_projection_margin_m", 0.002)),
            orientation_margin_rad=math.radians(float(c.get("orientation_margin_deg", 0.1))),
            position_cbf_gain_s=float(c.get("position_cbf_gain_s", 20.0)),
            orientation_cbf_gain_s=float(c.get("orientation_cbf_gain_s", 20.0)),
            projection_max_sweeps=int(c.get("projection_sweeps", 24)),
            exact_backstop_iterations=int(c.get("projection_backtracks", 6)),
        )

    def _kinematics(self, q_arm: np.ndarray) -> PoseKinematics:
        self.data.qpos[self.base_q] = 0.0
        self.data.qpos[self.arm_q] = np.asarray(q_arm, dtype=np.float64)
        self._mj.mj_kinematics(self.model, self.data)
        p_site = self.data.site_xpos[self.ee_site].copy()
        R_site = self.data.site_xmat[self.ee_site].reshape(3, 3).copy()
        axes = self.data.xaxis[self.arm_jids].copy()
        anchors = self.data.xanchor[self.arm_jids].copy()
        j_pos = np.cross(axes, p_site[None, :] - anchors).T
        j_ang = axes.T
        return PoseKinematics(
            position_m=p_site,
            normal=R_site[:, 2].copy(),
            translation_jacobian=j_pos,
            angular_jacobian=j_ang,
            rotation_matrix=R_site,
        )

    def __call__(
        self,
        q_ref: np.ndarray,
        q_meas: np.ndarray,
        action: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        res = project_joint_qvel_to_cartesian_pose(
            reference_q=np.asarray(q_ref, dtype=np.float64),
            measured_q=np.asarray(q_meas, dtype=np.float64),
            nominal_qvel=act * self.vmax,
            center_position_m=self.nom_site_pos,
            kinematics=self._kinematics,
            config=self.config,
            dt=self.dt,
            joint_lower=self.qmin,
            joint_upper=self.qmax,
            joint_velocity_limit=self.vmax,
            reference_error_limit=self.ref_err_lim,
        )
        q_next = res.q_next.astype(np.float32)
        executed = np.clip((res.q_next - np.asarray(q_ref, dtype=np.float64)) / (self.dt * self.vmax), -1.0, 1.0).astype(
            np.float32
        )
        return q_next, executed, bool(res.intervened_by_pose or res.nonlinear_backstop_applied)


class MobileStraightDeploymentController:
    """Complete 200 Hz arm + 50 Hz ViabPlan-Line + 20 Hz TCN deployment orchestrator (Zero JAX)."""

    def __init__(
        self,
        policy: MobileStraightNumpyPolicy,
        planner: ViabPlanLine,
        mission: StraightMission,
        *,
        q_prep: np.ndarray,
        vmax_rad_s: np.ndarray,
        nom_site_pos: np.ndarray,
        dt: float = 0.005,
        real_rp_limit_deg: float = 12.0,
        startup_rp_limit_deg: float = 12.0,
        cbf_projector: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, bool]] | None = None,
    ) -> None:
        self.policy = policy
        self.planner = planner
        self.mission = mission
        self.q_prep = np.asarray(q_prep, dtype=np.float32)
        self.vmax = np.asarray(vmax_rad_s, dtype=np.float32)
        self.nom_site_pos = np.asarray(nom_site_pos, dtype=np.float32)
        self.dt = float(dt)
        self.real_rp_limit_deg = float(real_rp_limit_deg)
        self.startup_rp_limit_deg = float(startup_rp_limit_deg)
        self.cbf_projector = cbf_projector

        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.phase = 0  # 0=Way-B launch & stationary stabilize, 1=mobile straight walk
        self.mobile_start_time_s: float | None = None
        self._mobile_plan_initialized = False
        self.q_ref = self.q_prep.copy()
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.ball_hist_w = np.tile(self.nom_site_pos[None, :] + np.array([0.0, 0.0, 0.0235], dtype=np.float32), (BALL_HIST_FRAMES, 1))
        self.age_hist = np.zeros(BALL_HIST_FRAMES, dtype=np.float32)
        self.hist_buf = np.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=np.float32)
        self.last_hist_ball_b = self.nom_site_pos.copy()
        self.last_cbf_intervened = False
        self.last_plan = LinePlanOutput(
            u_base_cmd=np.zeros(3, dtype=np.float64),
            target_next_xy=self.nom_site_pos[:2].astype(np.float64),
            target_T_s=0.52,
            v_out_des_body=np.array([0.0, 0.0, 2.55], dtype=np.float64),
            sigma_major_cm=1.5,
            solve_time_ms=0.0,
        )
        self.decoded_phys = DecodedPhysics()

    def enable_mobile_phase(self, now_s: float) -> None:
        """Explicitly transition from stationary phase 0 to straight-line mobile phase 1."""
        if self.phase == 0:
            self.phase = 1
            self.mobile_start_time_s = float(now_s)
            self._mobile_plan_initialized = False

    def step_200hz(
        self,
        *,
        now_s: float,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        p_pad_b: np.ndarray,
        R_pad_b: np.ndarray,
        base_pos_xy: np.ndarray,
        base_yaw: float,
        odom_vel_body: np.ndarray,
        ball_world_pos: np.ndarray | None,
        ball_age_s: float,
        guided_apex_m: float = 1.425,
    ) -> tuple[np.ndarray, np.ndarray, LinePlanOutput, DecodedPhysics]:
        """Run one 200 Hz control tick; returns ``(q_ref_cmd, u_base_cmd, plan, decoded_phys)``."""
        self.step_count += 1
        c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))

        if ball_world_pos is not None:
            latest_w = np.asarray(ball_world_pos, dtype=np.float32)
            latest_age = float(ball_age_s)
        else:
            latest_w = self.ball_hist_w[0]
            latest_age = float(self.age_hist[0] + self.dt)

        if self.step_count == 1:
            self.ball_hist_w = np.tile(latest_w[None, :], (BALL_HIST_FRAMES, 1))
            self.age_hist = np.full(BALL_HIST_FRAMES, latest_age, dtype=np.float32)
        else:
            self.ball_hist_w = np.concatenate([latest_w[None, :], self.ball_hist_w[:-1]], axis=0)
            self.age_hist = np.concatenate([np.array([latest_age], dtype=np.float32), self.age_hist[:-1]], axis=0)

        dx = self.ball_hist_w[:, 0] - float(base_pos_xy[0])
        dy = self.ball_hist_w[:, 1] - float(base_pos_xy[1])
        p_hist_b = np.stack([c * dx + s * dy, -s * dx + c * dy, self.ball_hist_w[:, 2]], axis=-1).astype(np.float32)
        if self.step_count == 1:
            self.last_hist_ball_b = p_hist_b[0].copy()

        # 20 Hz history buffer push & 5-D physics decode
        recompute_z = (self.step_count % HIST_STRIDE) == 0 or self.step_count == 1
        if recompute_z:
            dp_50ms = np.clip(p_hist_b[0] - self.last_hist_ball_b, -0.35, 0.35)
            hframe = np.concatenate(
                [
                    (p_hist_b[0] - self.nom_site_pos) * 3.0,
                    dp_50ms * 10.0,
                    np.array([min(self.age_hist[0] / 0.25, 1.0)], dtype=np.float32),
                    (np.asarray(p_pad_b, dtype=np.float32) - self.nom_site_pos) * 5.0,
                    (np.asarray(R_pad_b[:, 2], dtype=np.float32) - np.array([0.0, 0.0, 1.0], dtype=np.float32)) * 5.0,
                    np.asarray(q_meas, dtype=np.float32) - self.q_prep,
                    self.prev_action,
                    np.asarray(odom_vel_body, dtype=np.float32),
                    np.array([(self.last_plan.target_T_s - 0.52) / 0.12], dtype=np.float32),
                ]
            ).astype(np.float32)
            if self.step_count == 1:
                self.hist_buf = np.tile(hframe[None, :], (HIST_LEN, 1))
            else:
                self.hist_buf = np.concatenate([self.hist_buf[1:], hframe[None, :]], axis=0)
            self.last_hist_ball_b = p_hist_b[0].copy()

        # 50 Hz ViabPlan-Line update in mobile phase (exact measurement time span over held 90.9 Hz frames)
        if self.phase == 1 and self.mobile_start_time_s is not None and (
            (self.step_count % 4 == 0) or (not self._mobile_plan_initialized)
        ):
            k_span = min(5, BALL_HIST_FRAMES - 1)
            dt_span = float(k_span * self.dt + self.age_hist[k_span] - self.age_hist[0])
            if dt_span >= 0.008:
                v_ball_w_b = np.clip((p_hist_b[0] - p_hist_b[k_span]) / dt_span, -4.0, 4.0)
            else:
                v_ball_w_b = np.zeros(3, dtype=np.float64)
            v_ball_rel_b = v_ball_w_b - np.array([float(odom_vel_body[0]), float(odom_vel_body[1]), 0.0], dtype=np.float64)
            self.last_plan = self.planner.solve(
                now_s - self.mobile_start_time_s,
                base_pos_xy,
                odom_vel_body[:2],
                p_hist_b[0],
                v_ball_rel_b,
                self.mission,
                self.decoded_phys,
            )
            self._mobile_plan_initialized = True

        # Build exact 81-D actor observation
        pos_scale = np.array([0.25, 0.15, 0.40], dtype=np.float32)
        if self.phase == 0:
            vz_g = math.sqrt(2.0 * 9.81 * max(guided_apex_m - float(self.nom_site_pos[2]) - 0.0235, 0.08))
            eff_T = 2.0 * vz_g / 9.81
            v_out_des = np.array([0.0, 0.0, vz_g], dtype=np.float32)
            tgt_xy = self.nom_site_pos[:2]
            mob_ramp = 0.0
            u_base = np.zeros(3, dtype=np.float64)
        else:
            eff_T = float(self.last_plan.target_T_s)
            v_out_des = self.last_plan.v_out_des_body.astype(np.float32)
            tgt_xy = self.last_plan.target_next_xy.astype(np.float32)
            mob_ramp = min(max((now_s - (self.mobile_start_time_s or now_s)) / 0.5, 0.0), 1.0)
            u_base = self.last_plan.u_base_cmd

        actor_obs = np.concatenate(
            [
                np.asarray(q_meas, dtype=np.float32) - self.q_prep,
                np.asarray(dq_meas, dtype=np.float32) / self.vmax,
                (self.q_ref - np.asarray(q_meas, dtype=np.float32)) / 0.35,
                self.prev_action,
                (np.asarray(p_pad_b, dtype=np.float32) - self.nom_site_pos) / np.array([0.25, 0.15, 0.20], dtype=np.float32),
                np.asarray(R_pad_b[:, :2], dtype=np.float32).ravel(),
                ((p_hist_b - self.nom_site_pos[None, :]) / pos_scale[None, :]).ravel(),
                np.clip(self.age_hist / 0.25, 0.0, 1.0),
                np.array([1.0 if latest_age < 0.25 else 0.0], dtype=np.float32),
                np.asarray(odom_vel_body, dtype=np.float32),
                (tgt_xy - self.nom_site_pos[:2]) / 0.15,
                np.array([(eff_T - 0.52) / 0.12], dtype=np.float32),
                v_out_des - np.array([0.0, 0.0, 2.55], dtype=np.float32),
                np.array([float(self.phase), float(mob_ramp)], dtype=np.float32),
            ]
        ).astype(np.float32)

        action, z = self.policy.act(actor_obs, self.hist_buf, recompute_z=recompute_z)
        if recompute_z:
            conf = 1.0 if self.step_count >= 120 else float(self.step_count) / 120.0
            self.decoded_phys = self.policy.decode_physics(z, confidence=conf)

        # Apply optional 24-sweep CBF projection (matching training safety guard) or raw QVEL integration
        if self.cbf_projector is not None:
            q_next, executed, intervened = self.cbf_projector(self.q_ref, np.asarray(q_meas, dtype=np.float32), action)
            self.q_ref = q_next
            self.prev_action = executed
            self.last_cbf_intervened = bool(intervened)
        else:
            self.prev_action = np.clip(action, -1.0, 1.0).astype(np.float32)
            self.q_ref = self.q_ref + self.prev_action * self.vmax * self.dt
            self.last_cbf_intervened = False
        return self.q_ref.copy(), u_base, self.last_plan, self.decoded_phys
