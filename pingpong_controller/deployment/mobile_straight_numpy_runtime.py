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
    ACTOR_OBS_DIM_EXPLICIT,
    BALL_HIST_FRAMES,
    CHECKPOINT_SCHEMA,
    HIST_FEAT_DIM,
    HIST_LEN,
    HIST_STRIDE,
    LATENT_DIM,
    OBSERVATION_SCHEMA,
    OBSERVATION_SCHEMA_EXPLICIT,
    OBSERVATION_SCHEMA_EXPLICIT_D455,
    PHYS_ID_DIM,
    SUPPORTED_OBSERVATION_SCHEMAS,
    d455_ball_tracker_enabled,
    d455_tracker_mode_for_settings,
    d455_tracker_smooth_enabled,
    explicit_ball_features_enabled,
)
from pingpong_controller.tasks.mobile_straight_juggling.viabplan_line import (
    DecodedPhysics,
    FilteredPhysics,
    LinePlanOutput,
    OnlinePhysicsFilter,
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
    """Convert JAX or NumPy HistRL / DR-RL parameter dict into pure-NumPy FP32 arrays."""
    def _conv(obj):
        if isinstance(obj, dict):
            return {k: _conv(v) for k, v in obj.items()}
        return _to_np(obj)

    out: dict[str, Any] = {"pi": _conv(params["pi"])}
    if "enc" in params and params["enc"] is not None:
        out["enc"] = _conv(params["enc"])
    if "id_head" in params and params["id_head"] is not None:
        out["id_head"] = _conv(params["id_head"])
    return out


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def compute_explicit_ball_features_np(
    *,
    p_meas_w: np.ndarray,
    v_obs_w: np.ndarray,
    age_s: float,
    base_pos_xy: np.ndarray,
    base_yaw: float,
    odom_vel_body: np.ndarray,
    p_pad_b: np.ndarray,
    nom_site_pos: np.ndarray,
    ws_z_bounds: tuple[float, float] = (0.96, 1.15),
    gravity: float = 9.81,
    nom_cd: float = 0.0904,
    ball_radius: float = 0.02,
    racket_half_thick: float = 0.001,
) -> np.ndarray:
    """Exact pure-NumPy FP32 twin of environment.py 6-D causal explicit actor features.

    Returns ``[(p_hit_xy - p_pad_xy)/0.15 (2), ttc/0.50 (1), v_rel_b/3.0 (3)]`` (float32).
    """
    pm = np.asarray(p_meas_w, dtype=np.float32)
    vo = np.asarray(v_obs_w, dtype=np.float32)
    pp = np.asarray(p_pad_b, dtype=np.float32)
    nom = np.asarray(nom_site_pos, dtype=np.float32)
    bx = np.float32(base_pos_xy[0])
    by = np.float32(base_pos_xy[1])
    psi = np.float32(base_yaw)
    vx_od = np.float32(odom_vel_body[0])
    vy_od = np.float32(odom_vel_body[1])
    wz_od = np.float32(odom_vel_body[2])
    g_f = np.float32(gravity)

    is_air = bool((pm[2] > nom[2] + np.float32(0.045)) and (abs(float(vo[2])) > 0.25))
    dt_lat = np.float32(np.clip(age_s, 0.0, 0.22)) if is_air else np.float32(0.0)
    p_now_w = pm + vo * dt_lat + np.array([0.0, 0.0, -0.5 * float(g_f) * float(dt_lat) * float(dt_lat)], dtype=np.float32)
    v_now_w = vo + np.array([0.0, 0.0, -float(g_f) * float(dt_lat)], dtype=np.float32)

    c0, s0 = np.cos(psi), np.sin(psi)
    dx0, dy0 = p_now_w[0] - bx, p_now_w[1] - by
    p_now_b = np.array([c0 * dx0 + s0 * dy0, -s0 * dx0 + c0 * dy0, p_now_w[2]], dtype=np.float32)
    v_now_w_b = np.array([c0 * v_now_w[0] + s0 * v_now_w[1], -s0 * v_now_w[0] + c0 * v_now_w[1], v_now_w[2]], dtype=np.float32)
    v_rel_b = v_now_w_b - np.array([vx_od - wz_od * p_now_b[1], vy_od + wz_od * p_now_b[0], 0.0], dtype=np.float32)

    z_pad_eff = np.float32(np.clip(float(pp[2]), float(ws_z_bounds[0]), float(ws_z_bounds[1])))
    z0_exp = p_now_w[2] - z_pad_eff - np.float32(ball_radius + racket_half_thick)
    disc_exp = np.float32(max(float(v_now_w[2]) * float(v_now_w[2]) + 2.0 * float(g_f) * float(z0_exp), 0.0))
    ttc_exp = (
        np.float32(np.clip((float(v_now_w[2]) + math.sqrt(float(disc_exp))) / float(g_f), 0.0, 0.80))
        if is_air
        else np.float32(0.0)
    )
    sp_exp = np.float32(math.sqrt(float(np.sum(v_now_w * v_now_w)) + 1e-12))
    drag_exp = np.float32(1.0) / (np.float32(1.0) + np.float32(0.5 * nom_cd) * sp_exp * ttc_exp)
    phw_x = p_now_w[0] + v_now_w[0] * ttc_exp * drag_exp
    phw_y = p_now_w[1] + v_now_w[1] * ttc_exp * drag_exp

    dt_sub = ttc_exp * np.float32(0.25)
    bx_f, by_f, psi_f = bx, by, psi
    for _ in range(4):
        psi_m = psi_f + np.float32(0.5) * wz_od * dt_sub
        cm, sm = np.cos(psi_m), np.sin(psi_m)
        bx_f = bx_f + (cm * vx_od - sm * vy_od) * dt_sub
        by_f = by_f + (sm * vx_od + cm * vy_od) * dt_sub
        psi_f = psi_f + wz_od * dt_sub
    ck_f, sk_f = np.cos(psi_f), np.sin(psi_f)
    dx_f, dy_f = phw_x - bx_f, phw_y - by_f
    p_hit_xy = np.array(
        [
            np.clip(ck_f * dx_f + sk_f * dy_f, float(nom[0]) - 0.25, float(nom[0]) + 0.25),
            np.clip(-sk_f * dx_f + ck_f * dy_f, float(nom[1]) - 0.21, float(nom[1]) + 0.23),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            np.clip((p_hit_xy - pp[:2]) / np.float32(0.15), -3.0, 3.0),
            np.array([np.clip(float(ttc_exp) / 0.50, 0.0, 1.5)], dtype=np.float32),
            np.clip(v_rel_b / np.float32(3.0), -2.0, 2.0),
        ]
    ).astype(np.float32)


class MobileStraightNumpyPolicy:
    """Pure-NumPy zero-JAX inference engine matching HistRL-S2R (TCN/MLP/GRU) & memoryless DR-RL to < 1e-6."""

    def __init__(
        self,
        weights: dict[str, Any],
        nom_damp: float = 0.228086,
        *,
        history_encoder: str = "tcn",
        hist_len: int = HIST_LEN,
        actor_obs_dim: int | None = None,
        explicit_ball_features: bool | None = None,
        arm_j3_max_deg: float | None = None,
        use_ball_tracker: bool = False,
        tracker_smooth: bool = False,
        tracker_mode: str = "default",
        camera_model: str = "mocap",
    ) -> None:
        self.weights = extract_numpy_weights(weights)
        self.nom_damp = float(nom_damp)
        self.history_encoder = str(history_encoder)
        self.hist_len = int(hist_len)
        in_w = int(self.weights["pi"]["l1"]["w"].shape[0])
        inferred_obs_dim = in_w if (self.history_encoder == "none" or "enc" not in self.weights) else (in_w - LATENT_DIM)
        self.actor_obs_dim = int(inferred_obs_dim if actor_obs_dim is None else actor_obs_dim)
        self.explicit_ball_features = (
            bool(self.actor_obs_dim == ACTOR_OBS_DIM_EXPLICIT)
            if explicit_ball_features is None
            else bool(explicit_ball_features)
        )
        self.arm_j3_max_deg = None if arm_j3_max_deg is None else float(arm_j3_max_deg)
        self.use_ball_tracker = bool(use_ball_tracker)
        self.tracker_smooth = bool(tracker_smooth)
        self.tracker_mode = str(tracker_mode or ("smooth" if self.tracker_smooth else "default"))
        self.camera_model = str(camera_model)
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
        obs_schema = payload.get("observation_schema")
        if obs_schema not in SUPPORTED_OBSERVATION_SCHEMAS:
            raise ValueError(f"Unsupported observation schema: {obs_schema}")
        if "weights" in payload:
            params = payload["weights"]
        else:
            learner = payload["learner"]
            params = learner.params if hasattr(learner, "params") else learner["params"]
        tcfg = payload.get("training_config", {})
        nom_damp = float(tcfg["physics"]["pair_solref"][1])
        history_encoder = str(tcfg.get("history_encoder", "tcn"))
        if not bool(tcfg.get("use_history", True)):
            history_encoder = "none"
        hist_len = int(tcfg.get("hist_len", HIST_LEN))
        explicit_feat = (
            obs_schema in (OBSERVATION_SCHEMA_EXPLICIT, OBSERVATION_SCHEMA_EXPLICIT_D455)
        ) or explicit_ball_features_enabled(tcfg)
        obs_dim = ACTOR_OBS_DIM_EXPLICIT if explicit_feat else ACTOR_OBS_DIM
        j3_max = tcfg.get("control", {}).get("arm_j3_max_deg", None)
        use_tracker = (obs_schema == OBSERVATION_SCHEMA_EXPLICIT_D455) or d455_ball_tracker_enabled(tcfg)
        tracker_smooth = d455_tracker_smooth_enabled(tcfg)
        tracker_mode = d455_tracker_mode_for_settings(tcfg)
        cam_model = str(tcfg.get("task", {}).get("camera_model", "mocap"))
        return cls(
            params,
            nom_damp=nom_damp,
            history_encoder=history_encoder,
            hist_len=hist_len,
            actor_obs_dim=obs_dim,
            explicit_ball_features=explicit_feat,
            arm_j3_max_deg=j3_max,
            use_ball_tracker=use_tracker,
            tracker_smooth=tracker_smooth,
            tracker_mode=tracker_mode,
            camera_model=cam_model,
        )

    def encode_history(self, hist_buf: np.ndarray) -> np.ndarray:
        """Encode 20 Hz history buffer ``(L, 31)`` -> ``(16,)`` latent ``z_t``."""
        if self.history_encoder == "none" or "enc" not in self.weights:
            self._cached_z = np.zeros(LATENT_DIM, dtype=np.float32)
            return self._cached_z
        h = np.asarray(hist_buf, dtype=np.float32)
        if h.ndim != 2 or h.shape[1] != HIST_FEAT_DIM:
            raise ValueError(f"Expected hist_buf shape (L, {HIST_FEAT_DIM}), got {h.shape}")
        if h.shape[0] > self.hist_len:
            h = h[-self.hist_len :]
        elif h.shape[0] < self.hist_len:
            pad = np.repeat(h[:1], self.hist_len - h.shape[0], axis=0)
            h = np.concatenate([pad, h], axis=0)
        enc = self.weights["enc"]
        if self.history_encoder == "tcn":
            h = _elu_np(_conv1d_same_np(h, enc["c1"]["w"], enc["c1"]["b"], stride=1))
            h = _elu_np(_conv1d_same_np(h, enc["c2"]["w"], enc["c2"]["b"], stride=2))
            h = _elu_np(_conv1d_same_np(h, enc["c3"]["w"], enc["c3"]["b"], stride=2))
            tail = h[-min(3, h.shape[0]) :]
            pooled = np.concatenate(
                [
                    np.mean(h.astype(np.float64), axis=0),
                    np.mean(tail.astype(np.float64), axis=0),
                    h[-1].astype(np.float64),
                ],
                axis=0,
            )
            z = np.tanh(pooled @ enc["fc"]["w"].astype(np.float64) + enc["fc"]["b"].astype(np.float64)).astype(
                np.float32
            )
        elif self.history_encoder == "mlp":
            x_flat = h.reshape(-1).astype(np.float64)
            u = _elu_np((x_flat @ enc["l1"]["w"].astype(np.float64) + enc["l1"]["b"].astype(np.float64)).astype(np.float32))
            u = _elu_np((u.astype(np.float64) @ enc["l2"]["w"].astype(np.float64) + enc["l2"]["b"].astype(np.float64)).astype(np.float32))
            z = np.tanh(u.astype(np.float64) @ enc["fc"]["w"].astype(np.float64) + enc["fc"]["b"].astype(np.float64)).astype(
                np.float32
            )
        elif self.history_encoder == "gru":
            wx = enc["wx"]["w"].astype(np.float64)
            bx = enc["wx"]["b"].astype(np.float64)
            wh = enc["wh"]["w"].astype(np.float64)
            bh = enc["wh"]["b"].astype(np.float64)
            hdim = wh.shape[0]
            hs = np.zeros(hdim, dtype=np.float64)
            seq_out = np.zeros((h.shape[0], hdim), dtype=np.float64)
            for t_i in range(h.shape[0]):
                gx = h[t_i].astype(np.float64) @ wx + bx
                gh = hs @ wh + bh
                r_g = _sigmoid_np((gx[:hdim] + gh[:hdim]).astype(np.float32)).astype(np.float64)
                z_g = _sigmoid_np((gx[hdim : 2 * hdim] + gh[hdim : 2 * hdim]).astype(np.float32)).astype(np.float64)
                n_g = np.tanh(gx[2 * hdim :] + r_g * gh[2 * hdim :])
                hs = (1.0 - z_g) * n_g + z_g * hs
                seq_out[t_i] = hs
            tail = seq_out[-min(3, seq_out.shape[0]) :]
            pooled = np.concatenate([np.mean(seq_out, axis=0), np.mean(tail, axis=0), seq_out[-1]], axis=0)
            z = np.tanh(pooled @ enc["fc"]["w"].astype(np.float64) + enc["fc"]["b"].astype(np.float64)).astype(
                np.float32
            )
        else:
            raise ValueError(f"Unsupported history_encoder: {self.history_encoder!r}")
        self._cached_z = z
        return z

    def decode_physics(self, z: np.ndarray | None = None, *, confidence: float = 1.0) -> DecodedPhysics:
        """Linearly decode 5-D body-frame physical state for upward ViabPlan coupling."""
        if self.history_encoder == "none" or "id_head" not in self.weights:
            return DecodedPhysics(confidence=0.0)
        zv = self._cached_z if z is None else np.asarray(z, dtype=np.float32)
        head = self.weights["id_head"]
        raw = zv.astype(np.float64) @ head["w"].astype(np.float64) + head["b"].astype(np.float64)
        mount_roll = float(np.clip(raw[0] * math.radians(5.0), -math.radians(8.0), math.radians(8.0)))
        mount_pitch = float(np.clip(raw[1] * math.radians(5.0), -math.radians(8.0), math.radians(8.0)))
        aero_bx = float(np.clip(raw[2], -1.8, 1.8))
        aero_by = float(np.clip(raw[3], -1.8, 1.8))
        damp_delta = float(np.clip(raw[4] * 0.08, -0.08, 0.14))
        e_eff = float(np.clip(0.678 - 1.32 * damp_delta, 0.50, 0.86))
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
        if obs.shape != (self.actor_obs_dim,):
            raise ValueError(f"Expected actor_obs shape {(self.actor_obs_dim,)}, got {obs.shape}")
        if self.history_encoder == "none":
            z = np.zeros(LATENT_DIM, dtype=np.float32)
            self._cached_z = z
            pi_in = obs if self.weights["pi"]["l1"]["w"].shape[0] == self.actor_obs_dim else np.concatenate([obs, z], axis=0)
        else:
            if recompute_z and hist_buf is not None:
                z = self.encode_history(hist_buf)
            else:
                z = self._cached_z
            pi_in = np.concatenate([obs, z], axis=0)
        raw_mean = _apply_mlp_np(self.weights["pi"], pi_in)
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
        "observation_schema": payload.get("observation_schema", OBSERVATION_SCHEMA),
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
        arm_j3_max_deg: float | None = None,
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
        j3_lim_cfg = c.get("arm_j3_max_deg", None) if arm_j3_max_deg is None else arm_j3_max_deg
        if j3_lim_cfg is not None:
            self.qmax[2] = min(float(self.qmax[2]), math.radians(float(j3_lim_cfg)))
        self.vmax = np.deg2rad(np.asarray(c["vmax_degrees"], dtype=np.float64))
        self.ref_err_lim = self.vmax * float(c.get("reference_error_horizon_s", 0.35))
        self.dt = float(c["dt"])

        rp_rad = math.radians(float(rp_limit_deg))
        self.ws_lower = np.asarray(c["workspace_lower_m"], dtype=np.float64)
        self.ws_upper = np.asarray(c["workspace_upper_m"], dtype=np.float64)
        self.ws_margin = float(c.get("workspace_projection_margin_m", 0.002))
        self.rp_lim_exact = np.array([rp_rad, rp_rad], dtype=np.float64)
        self.orient_margin = math.radians(float(c.get("orientation_margin_deg", 0.1)))
        self.pos_gain_s = float(c.get("position_cbf_gain_s", 20.0))
        self.ori_gain_s = float(c.get("orientation_cbf_gain_s", 20.0))
        self.sweeps = int(c.get("projection_sweeps", 24))
        self.backtracks = int(c.get("projection_backtracks", 6))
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
            position_margin_m=self.ws_margin,
            orientation_margin_rad=self.orient_margin,
            position_cbf_gain_s=self.pos_gain_s,
            orientation_cbf_gain_s=self.ori_gain_s,
            projection_max_sweeps=self.sweeps,
            exact_backstop_iterations=self.backtracks,
        )

    @staticmethod
    def _matrix_to_euler_xyz(rot: np.ndarray) -> np.ndarray:
        sp = float(np.clip(rot[0, 2], -1.0, 1.0))
        pitch = math.asin(sp)
        cp = math.cos(pitch)
        if abs(cp) > 1.0e-6:
            roll = math.atan2(-rot[1, 2], rot[2, 2])
            yaw = math.atan2(-rot[0, 1], rot[0, 0])
        else:
            roll = math.atan2(rot[2, 1], rot[1, 1])
            yaw = 0.0
        return np.array([roll, pitch, yaw], dtype=np.float64)

    def _is_pose_safe_exact(self, p_site: np.ndarray, R_site: np.ndarray) -> bool:
        if not (np.all(p_site >= self.ws_lower) and np.all(p_site <= self.ws_upper)):
            return False
        rpy = self._matrix_to_euler_xyz(self.nom_site_mat.T @ R_site)
        return bool(np.all(np.abs(rpy[:2]) <= self.rp_lim_exact))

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
        """Exact NumPy twin of ``project_single_arm_qvel_jax`` (24-sweep Dykstra + FK backtrack)."""
        q_r = np.asarray(q_ref, dtype=np.float64)
        q_m = np.asarray(q_meas, dtype=np.float64)
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        nom_qvel = act * self.vmax

        q_lo = np.maximum(self.qmin, q_m - self.ref_err_lim)
        q_hi = np.minimum(self.qmax, q_m + self.ref_err_lim)
        v_lo = np.maximum(-self.vmax, (q_lo - q_r) / self.dt)
        v_hi = np.minimum(self.vmax, (q_hi - q_r) / self.dt)
        v_lo_safe = np.minimum(v_lo, v_hi)
        v_hi_safe = np.maximum(v_lo, v_hi)

        kin = self._kinematics(q_r)
        p_cur = kin.position_m
        R_cur = kin.rotation_matrix
        j_pos = kin.translation_jacobian
        j_ang = kin.angular_jacobian

        rel_rpy = self._matrix_to_euler_xyz(self.nom_site_mat.T @ R_cur)
        r0, p0 = float(rel_rpy[0]), float(rel_rpy[1])
        sp_mat = np.array(
            [
                [1.0, 0.0, math.sin(p0)],
                [0.0, math.cos(r0), -math.sin(r0) * math.cos(p0)],
                [0.0, math.sin(r0), math.cos(r0) * math.cos(p0)],
            ],
            dtype=np.float64,
        )
        j_rpy = np.linalg.solve(sp_mat, self.nom_site_mat.T @ j_ang)

        ws_lo_proj = self.ws_lower + self.ws_margin
        ws_hi_proj = self.ws_upper - self.ws_margin
        rp_lim_proj = np.maximum(self.rp_lim_exact - self.orient_margin, 0.01)

        rows_list = [
            j_pos[0], -j_pos[0], j_pos[1], -j_pos[1], j_pos[2], -j_pos[2],
            j_rpy[0], -j_rpy[0], j_rpy[1], -j_rpy[1],
        ]
        bounds_list = [
            self.pos_gain_s * (ws_hi_proj[0] - p_cur[0]),
            self.pos_gain_s * (p_cur[0] - ws_lo_proj[0]),
            self.pos_gain_s * (ws_hi_proj[1] - p_cur[1]),
            self.pos_gain_s * (p_cur[1] - ws_lo_proj[1]),
            self.pos_gain_s * (ws_hi_proj[2] - p_cur[2]),
            self.pos_gain_s * (p_cur[2] - ws_lo_proj[2]),
            self.ori_gain_s * (rp_lim_proj[0] - rel_rpy[0]),
            self.ori_gain_s * (rel_rpy[0] + rp_lim_proj[0]),
            self.ori_gain_s * (rp_lim_proj[1] - rel_rpy[1]),
            self.ori_gain_s * (rel_rpy[1] + rp_lim_proj[1]),
        ]
        eye = np.eye(len(self.vmax), dtype=np.float64)
        all_rows = np.vstack([np.asarray(rows_list, dtype=np.float64), eye, -eye])
        all_bounds = np.concatenate([np.asarray(bounds_list, dtype=np.float64), v_hi_safe, -v_lo_safe])

        scale = np.maximum(np.abs(self.vmax), 1.0e-6)
        t_rows = all_rows * scale[None, :]
        r_norm = np.maximum(np.linalg.norm(t_rows, axis=-1), 1.0e-9)
        u_rows = t_rows / r_norm[:, None]
        n_bounds = all_bounds / r_norm

        selected = nom_qvel / scale
        corrections = np.zeros_like(u_rows)
        n_con = u_rows.shape[0]
        for _ in range(self.sweeps):
            for idx in range(n_con):
                row = u_rows[idx]
                cand = selected + corrections[idx]
                viol = float(np.dot(row, cand) - n_bounds[idx])
                if viol > 0.0:
                    nxt = cand - viol * row
                else:
                    nxt = cand
                corrections[idx] = cand - nxt
                selected = nxt
        qvel_proj = selected * scale
        proj_intervened = bool(np.linalg.norm(qvel_proj - nom_qvel) > 1.0e-5)

        cur_safe = self._is_pose_safe_exact(p_cur, R_cur)
        q_cand0 = np.clip(q_r + qvel_proj * self.dt, self.qmin, self.qmax)
        scale_bt = 1.0
        q_safe = q_r.copy()
        found_safe = False
        for _ in range(self.backtracks):
            q_try = np.clip(q_r + (scale_bt * qvel_proj) * self.dt, self.qmin, self.qmax)
            kin_try = self._kinematics(q_try)
            if self._is_pose_safe_exact(kin_try.position_m, kin_try.rotation_matrix):
                q_safe = q_try
                found_safe = True
                break
            scale_bt *= 0.5

        q_next_f64 = (q_safe if found_safe else q_r) if cur_safe else q_cand0
        q_next = q_next_f64.astype(np.float32)
        executed = np.clip((q_next_f64 - q_r) / (self.dt * self.vmax), -1.0, 1.0).astype(np.float32)
        intervened = bool(proj_intervened or (cur_safe and (not found_safe)))
        return q_next, executed, intervened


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
        self.physics_filter = OnlinePhysicsFilter()

        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.phase = 0  # 0=Way-B launch & stationary stabilize, 1=mobile straight walk
        self.mobile_start_time_s: float | None = None
        self._mobile_plan_initialized = False
        self.q_ref = self.q_prep.copy()
        self.qd_ref = np.zeros(ACT_DIM, dtype=np.float32)
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.ball_hist_w = np.tile(self.nom_site_pos[None, :] + np.array([0.0, 0.0, 0.0235], dtype=np.float32), (BALL_HIST_FRAMES, 1))
        self.age_hist = np.zeros(BALL_HIST_FRAMES, dtype=np.float32)
        self.hist_buf = np.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=np.float32)
        self.last_hist_ball_b = self.nom_site_pos.copy()
        self.last_valid_v_ball_w = np.zeros(3, dtype=np.float64)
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
        self.physics_filter.reset()
        self.filtered_phys = self.physics_filter.state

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

        # 50 Hz inertial ball velocity & online physics filter (exact rotating-frame relative velocity for wz != 0!)
        k_span = min(5, BALL_HIST_FRAMES - 1)
        dt_span = float(k_span * self.dt + self.age_hist[k_span] - self.age_hist[0])
        ball_occ = (float(self.age_hist[0]) > 0.045) or (dt_span < 0.008)
        if (not ball_occ) and dt_span >= 0.008:
            v_ball_w = np.clip((self.ball_hist_w[0] - self.ball_hist_w[k_span]) / dt_span, -4.5, 4.5).astype(np.float64)
            self.last_valid_v_ball_w = v_ball_w.copy()
        else:
            v_ball_w = self.last_valid_v_ball_w.copy()
        v_ball_w_b = np.array(
            [c * v_ball_w[0] + s * v_ball_w[1], -s * v_ball_w[0] + c * v_ball_w[1], v_ball_w[2]],
            dtype=np.float64,
        )
        wz_odom = float(odom_vel_body[2])
        v_ball_rel_b = v_ball_w_b - np.array(
            [
                float(odom_vel_body[0]) - wz_odom * float(p_hist_b[0, 1]),
                float(odom_vel_body[1]) + wz_odom * float(p_hist_b[0, 0]),
                0.0,
            ],
            dtype=np.float64,
        )
        if (self.step_count % 4 == 0) or (self.step_count == 1):
            self.filtered_phys = self.physics_filter.update(
                self.decoded_phys,
                base_yaw=float(base_yaw),
                now_s=float(now_s),
                ball_vz_world=float(v_ball_w[2]),
            )

        # 50 Hz ViabPlan-Line update in mobile phase (exact measurement time span over held 90.9 Hz frames)
        if self.phase == 1 and self.mobile_start_time_s is not None and (
            (self.step_count % 4 == 0) or (not self._mobile_plan_initialized)
        ):
            phys_for_line = DecodedPhysics(
                mount_roll_rad=self.filtered_phys.mount_roll_rad,
                mount_pitch_rad=self.filtered_phys.mount_pitch_rad,
                aero_body_xy=self.filtered_phys.aero_body_xy,
                e_eff=self.filtered_phys.e_eff,
                confidence=self.filtered_phys.confidence,
            )
            self.last_plan = self.planner.solve(
                now_s - self.mobile_start_time_s,
                base_pos_xy,
                odom_vel_body[:2],
                p_hist_b[0],
                v_ball_rel_b,
                self.mission,
                phys_for_line,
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

        obs_parts = [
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
        ]
        if self.policy.explicit_ball_features:
            obs_parts.append(
                compute_explicit_ball_features_np(
                    p_meas_w=self.ball_hist_w[0],
                    v_obs_w=v_ball_w,
                    age_s=float(self.age_hist[0]),
                    base_pos_xy=base_pos_xy,
                    base_yaw=float(base_yaw),
                    odom_vel_body=odom_vel_body,
                    p_pad_b=p_pad_b,
                    nom_site_pos=self.nom_site_pos,
                )
            )
        obs_parts.append(np.array([float(self.phase), float(mob_ramp)], dtype=np.float32))
        actor_obs = np.concatenate(obs_parts).astype(np.float32)

        action, z = self.policy.act(actor_obs, self.hist_buf, recompute_z=recompute_z)
        if recompute_z:
            conf = 1.0 if self.step_count >= 120 else float(self.step_count) / 120.0
            self.decoded_phys = self.policy.decode_physics(z, confidence=conf)

        # Apply optional 24-sweep CBF projection (matching training safety guard) or raw QVEL integration
        q_prev = self.q_ref.copy()
        if self.cbf_projector is not None:
            q_next, executed, intervened = self.cbf_projector(self.q_ref, np.asarray(q_meas, dtype=np.float32), action)
            self.q_ref = q_next
            self.prev_action = executed
            self.last_cbf_intervened = bool(intervened)
        else:
            self.prev_action = np.clip(action, -1.0, 1.0).astype(np.float32)
            self.q_ref = self.q_ref + self.prev_action * self.vmax * self.dt
            self.last_cbf_intervened = False
        self.qd_ref = ((self.q_ref - q_prev) / float(self.dt)).astype(np.float32)
        return self.q_ref.copy(), u_base, self.last_plan, self.decoded_phys
