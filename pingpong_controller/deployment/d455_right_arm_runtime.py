"""Standalone Zero-JAX NumPy runtime for Scheme-A 90 Hz RealSense D455 Right-Arm Policy.

Implements the exact 120-D actor observation layout and MLP forward pass of
`D455RightArmCameraEnv` / `pingpong-play/fplc_policy.py` with ZERO JAX dependency:
  - Unified Scheme-A geometry:
      Head-0 = 0.0 deg, Head-1 = 33.0 deg
      Right site = (-0.200, -0.580, 0.970) m XML / (-0.200, -0.580, 0.870) m base_link
      Target apex = 1.400 m XML / 1.300 m base_link (40.6 cm flight rise, T_fly ~ 576 ms)
      Tilt authority = +/-18.0 deg (supports both placed launch & full -Y human toss!)
  - Observation (120-D, float32):
      [0:7]     q_measured [rad]
      [7:14]    dq_measured [rad/s]
      [14:21]   arm_cmd_q - q_measured [rad]
      [21:28]   previous_action (raw actor output)
      [28:52]   8-tick held D455 ball positions (slot 0 = newest, world XML meters)
      [52:61]   racket_pose_now = [site_xpos (3), rot_6d (6)]
      [61:69]   8-tick meas_age_s snapshots / 0.25 clipped [0, 1] (NO +dt on shift!)
      [69:71]   target_xy_m = (-0.200, -0.580)
      [71]      ball_position_valid = has_valid & (meas_age_s <= 0.25)
      [72:96]   500 ms D455 trajectory deltas at lags (0,10,20,30,40,60,80,100) ticks
      [96:104]  500 ms elapsed sample age / 0.6 clipped [0, 1] (0.0 when invalid!)
      [104:112] 500 ms lag valid flags (1.0 / 0.0)
      [112:114] causal acquisition time basis [progress, clip(72*progress, 0, 1)]
      [114:120] strictly 0.0 (camera-safe: eliminates 2nd-diff D455 noise blowup)
"""

from __future__ import annotations

import math
from pathlib import Path
import pickle
import numpy as np

from pingpong_controller.deployment.d455_ball_tracker import (
    build_tracked_init_history_np,
    init_ball_tracker_np,
    step_ball_tracker_np,
)

OBS_DIM = 120
ACT_DIM = 7
WIND_HISTORY_LAGS = (0, 10, 20, 30, 40, 60, 80, 100)
WIND_RING_LEN = 101

SCHEME_A_RIGHT_TARGET_XY_M = np.array([-0.200, -0.580], dtype=np.float32)
SCHEME_A_RIGHT_PREPARE_DEG = np.array(
    [21.1171, -29.9255, 30.4363, 57.4959, 51.0555, -21.7698, 26.9267],
    dtype=np.float32,
)


def rotation_matrix_to_6d_np(rot: np.ndarray) -> np.ndarray:
    """First two columns of (3,3) rotation matrix flattened row-major -> (6,)."""
    r = np.asarray(rot, dtype=np.float32).reshape(3, 3)
    return r[:, :2].T.reshape(6)


def _load_payload_safe(checkpoint_path: str | Path) -> dict:
    class _DummyRecord:
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls)
        def __init__(self, *args, **kwargs):
            pass
        def __setstate__(self, state):
            pass

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module in ("single_actor", "train_juggle_mjx_ppo") or module.startswith("jax"):
                return _DummyRecord
            return super().find_class(module, name)

    with Path(checkpoint_path).open("rb") as f:
        try:
            return pickle.load(f)
        except ModuleNotFoundError:
            f.seek(0)
            return _SafeUnpickler(f).load()


def load_actor_weights_numpy(checkpoint_path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load only actor MLP weights as pure float32 NumPy arrays without importing JAX or training code."""
    payload = _load_payload_safe(checkpoint_path)
    pi_raw = payload["params"]["pi"] if "params" in payload else payload["pi"]
    pi: dict[str, dict[str, np.ndarray]] = {}
    for layer in ("l1", "l2", "l3", "out"):
        pi[layer] = {
            "w": np.asarray(pi_raw[layer]["w"], dtype=np.float32),
            "b": np.asarray(pi_raw[layer]["b"], dtype=np.float32),
        }
    if pi["l1"]["w"].shape != (OBS_DIM, 282) or pi["out"]["w"].shape != (282, ACT_DIM):
        raise ValueError(f"Unexpected actor shape: l1={pi['l1']['w'].shape}, out={pi['out']['w'].shape}")
    return pi


def apply_actor_numpy(pi: dict[str, dict[str, np.ndarray]], obs: np.ndarray) -> np.ndarray:
    """Bit-accurate NumPy equivalent of `wind_features.apply_actor`."""
    x = np.asarray(obs, dtype=np.float32)
    old_affine = x[..., :118] @ pi["l1"]["w"][:118] + pi["l1"]["b"]
    extra = x[..., 118:] @ pi["l1"]["w"][118:]
    active = np.any(x[..., 118:] != 0.0, axis=-1, keepdims=True)
    h = np.tanh(np.where(active, old_affine + extra, old_affine))
    for name in ("l2", "l3"):
        h = np.tanh(h @ pi[name]["w"] + pi[name]["b"])
    return (h @ pi["out"]["w"] + pi["out"]["b"]).astype(np.float32)


class D455RightArmRuntimeNP:
    """Stateful 200 Hz Zero-JAX observation & policy runner for Scheme-A right-arm juggling."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        dt_s: float = 0.005,
        target_xy_m: tuple[float, float] = (-0.200, -0.580),
        zero_wind_diff_obs: bool = True,
        use_ball_tracker: bool | None = None,
    ):
        payload = _load_payload_safe(checkpoint_path)
        pi_raw = payload["params"]["pi"] if "params" in payload else payload["pi"]
        self.pi: dict[str, dict[str, np.ndarray]] = {
            layer: {
                "w": np.asarray(pi_raw[layer]["w"], dtype=np.float32),
                "b": np.asarray(pi_raw[layer]["b"], dtype=np.float32),
            }
            for layer in ("l1", "l2", "l3", "out")
        }
        if self.pi["l1"]["w"].shape != (OBS_DIM, 282) or self.pi["out"]["w"].shape != (282, ACT_DIM):
            raise ValueError(f"Unexpected actor shape: l1={self.pi['l1']['w'].shape}, out={self.pi['out']['w'].shape}")
        self.dt_s = float(dt_s)
        self.target_xy_m = np.asarray(target_xy_m, dtype=np.float32).reshape(2)
        self.zero_wind_diff_obs = bool(zero_wind_diff_obs)
        if use_ball_tracker is None:
            if isinstance(payload, dict):
                nested_meta = payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}
                use_ball_tracker = bool(payload.get("use_ball_tracker", nested_meta.get("use_ball_tracker", False)))
            else:
                use_ball_tracker = False
        self.use_ball_tracker = bool(use_ball_tracker)
        self.ball_tracker = None
        self.lags_idx = np.asarray(WIND_HISTORY_LAGS, dtype=np.int32)
        self.reset()

    def reset(
        self,
        *,
        init_ball_pos_m: np.ndarray | None = None,
        init_ball_age_s: float = 0.0,
        init_ball_valid: bool = False,
    ) -> None:
        self.tick = 0
        self.confirmed_hits = 0
        self.fifth_hit_s = -1.0
        self.prev_action = np.zeros((ACT_DIM,), dtype=np.float32)

        pos0 = np.zeros((3,), dtype=np.float32) if init_ball_pos_m is None else np.asarray(init_ball_pos_m, dtype=np.float32).reshape(3)
        valid0 = bool(init_ball_valid and np.all(np.isfinite(pos0)) and init_ball_age_s <= 0.25)

        self.hist8_pos = np.broadcast_to(pos0[None, :], (8, 3)).copy()
        self.hist8_age = np.ones((8,), dtype=np.float32)
        if valid0:
            self.hist8_age[0] = float(init_ball_age_s)

        self.ring_pos = np.zeros((WIND_RING_LEN, 3), dtype=np.float32)
        self.ring_age = np.zeros((WIND_RING_LEN,), dtype=np.float32)
        self.ring_valid = np.zeros((WIND_RING_LEN,), dtype=bool)
        if valid0:
            self.ring_pos[0] = pos0
            self.ring_age[0] = float(init_ball_age_s)
            self.ring_valid[0] = True
        if self.use_ball_tracker:
            self.ball_tracker = init_ball_tracker_np(self.hist8_pos, self.hist8_age)
            self.hist8_pos = build_tracked_init_history_np(self.ball_tracker, n_ticks=8, dt_ctrl=self.dt_s)
            self.hist8_age = np.zeros((8,), dtype=np.float32)
        else:
            self.ball_tracker = None

    def notify_confirmed_hit(self) -> None:
        self.confirmed_hits += 1
        if self.confirmed_hits >= 5 and self.fifth_hit_s < 0.0:
            self.fifth_hit_s = self.tick * self.dt_s

    def _acquisition_features(self) -> np.ndarray:
        if self.confirmed_hits < 5 or self.fifth_hit_s < 0.0:
            return np.zeros((2,), dtype=np.float32)
        elapsed = self.tick * self.dt_s - self.fifth_hit_s
        phase = float(np.clip(elapsed / 3.0, 0.0, 1.0))
        progress = math.sin(0.5 * math.pi * phase) ** 2
        return np.array([progress, min(72.0 * progress, 1.0)], dtype=np.float32)

    def build_observation(
        self,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        arm_cmd_q: np.ndarray,
        racket_site_pos: np.ndarray,
        racket_site_rot: np.ndarray,
        ball_pos_world: np.ndarray,
        ball_meas_age_s: float,
        ball_has_valid: bool,
        ball_frame_fresh: bool | None = None,
        advance_buffers: bool = True,
    ) -> np.ndarray:
        q = np.asarray(q, dtype=np.float32).reshape(7)
        dq = np.asarray(dq, dtype=np.float32).reshape(7)
        q_err = np.asarray(arm_cmd_q, dtype=np.float32).reshape(7) - q
        r_pos = np.asarray(racket_site_pos, dtype=np.float32).reshape(3)
        r_6d = rotation_matrix_to_6d_np(racket_site_rot)
        b_pos = np.asarray(ball_pos_world, dtype=np.float32).reshape(3)
        age_s = float(ball_meas_age_s)
        obs_valid = bool(ball_has_valid and np.all(np.isfinite(b_pos)) and age_s <= 0.25)

        if advance_buffers:
            if self.use_ball_tracker:
                is_fresh = bool(obs_valid if ball_frame_fresh is None else (ball_frame_fresh and obs_valid))
                if self.ball_tracker is None:
                    self.ball_tracker = init_ball_tracker_np(self.hist8_pos, self.hist8_age)
                self.ball_tracker, b_pos, age_s = step_ball_tracker_np(
                    self.ball_tracker, b_pos, age_s, is_fresh, dt_ctrl=self.dt_s
                )
                obs_valid = bool(np.all(np.isfinite(b_pos)) and age_s <= 0.25)
            # 8-tick recent history: NO +dt on old age snapshots!
            self.hist8_pos[1:] = self.hist8_pos[:-1]
            self.hist8_pos[0] = b_pos if obs_valid else self.hist8_pos[0]
            self.hist8_age[1:] = self.hist8_age[:-1]
            self.hist8_age[0] = age_s

            # 101-tick (500 ms) trajectory ring: elapsed sample age grows by +dt!
            self.ring_pos[1:] = self.ring_pos[:-1]
            self.ring_age[1:] = self.ring_age[:-1] + self.dt_s
            self.ring_valid[1:] = self.ring_valid[:-1]
            self.ring_pos[0] = b_pos if obs_valid else 0.0
            self.ring_age[0] = age_s
            self.ring_valid[0] = obs_valid
            self.tick += 1

        lag_pos = self.ring_pos[self.lags_idx]
        lag_age = self.ring_age[self.lags_idx]
        lag_val = self.ring_valid[self.lags_idx] & (lag_age <= 0.60)
        delta_val = lag_val & lag_val[0]
        deltas = np.where(delta_val[:, None], lag_pos - lag_pos[0:1], 0.0).astype(np.float32)
        ages_500 = np.where(lag_val, np.clip(lag_age / 0.60, 0.0, 1.0), 0.0).astype(np.float32)
        val_500 = lag_val.astype(np.float32)
        acq = self._acquisition_features()
        wind_diff = np.zeros((6,), dtype=np.float32)

        obs = np.concatenate(
            [
                q,
                dq,
                q_err,
                self.prev_action,
                self.hist8_pos.reshape(24),
                r_pos,
                r_6d,
                np.clip(self.hist8_age / 0.25, 0.0, 1.0),
                self.target_xy_m,
                np.array([1.0 if obs_valid else 0.0], dtype=np.float32),
                deltas.reshape(24),
                ages_500,
                val_500,
                acq,
                wind_diff,
            ],
            axis=0,
        ).astype(np.float32)
        assert obs.shape == (OBS_DIM,)
        return obs

    def step(self, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        obs = self.build_observation(**kwargs)
        action = apply_actor_numpy(self.pi, obs)
        self.prev_action = action.copy()
        return action, obs

