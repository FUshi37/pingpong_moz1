"""Causal latency-compensating ballistic ball tracker for RealSense D455 & Mocap.

100% causal (uses ONLY raw sensor observations `(meas_pos, meas_age_s, frame_fresh)` with
zero privileged simulation state). Runs in the inertial world frame so mobile robot
chassis acceleration and yaw rotation do not introduce pseudo-forces into ballistic
tracking. Identical FP32 math in JAX (training) and pure NumPy (Zero-JAX deployment).

Key physical functions:
1. Compensates D455 pipeline latency (`8..26 ms`) by evaluating innovation at capture time
   `t_cap = t - meas_age_s` and propagating state forward to current control time `t`.
2. Smooths D455 depth/pixel AR(1) noise during free ballistic flight using gravity-aware
   alpha-beta filtering (`g = -9.81 m/s^2`, gentle drag `k = 0.08 s^-1`).
3. Eliminates 60 Hz / 90 Hz zero-order-hold flat-spots AND bridges multi-frame dropouts or
   brief top-FOV apex exits (`50..180 ms`) using parabolic propagation.
4. Detects paddle impact / bounce turnarounds immediately via two-frame clean bounce lock
   and rejects isolated single-frame depth-cliff outlier spikes (`> 140 mm`).
5. Automatically runs high-gain passthrough on clean 200 Hz / low-latency Mocap.
"""

from __future__ import annotations

from typing import NamedTuple
import numpy as np


GRAVITY_Z = -9.81
AIR_DRAG_RATE = 0.08
MAX_TRACK_SPEED = 6.5


class BallTrackerState(NamedTuple):
    """Causal 200 Hz ballistic tracker state (compatible with both JAX pytrees and NumPy)."""

    p_hat: object         # (3,) float32 estimated ball pos in inertial world frame at time t
    v_hat: object         # (3,) float32 estimated ball vel in inertial world frame at time t
    last_meas_p: object   # (3,) float32 last accepted raw measurement position
    last_meas_age: object # ()   float32 age of last_meas_p at its capture tick
    dt_since_meas: object # ()   float32 wall-clock seconds elapsed since last accepted tick
    n_accepted: object    # ()   int32   accepted fresh frames since reset
    n_rejected: object    # ()   int32   consecutive outlier-rejected frames
    post_bounce: object = 0  # () int32  1 right after bounce/snap so next frame locks clean v_fd


def _clip_vec_norm(v, max_norm: float, xp):
    n = xp.sqrt(xp.sum(v * v) + 1e-12)
    scale = xp.minimum(xp.asarray(1.0, dtype=xp.float32), xp.asarray(max_norm, dtype=xp.float32) / n)
    return v * scale


def _init_tracker_impl(ball_history, age_history, xp):
    """Initialize tracker 100% causally from initial (N, 3) ball_history & (N,) age_history."""
    p0 = xp.asarray(ball_history[0], dtype=xp.float32)
    age0 = xp.clip(xp.asarray(age_history[0], dtype=xp.float32), 0.0, 0.08)
    g = xp.asarray([0.0, 0.0, GRAVITY_Z], dtype=xp.float32)

    p_old = xp.asarray(ball_history[-1], dtype=xp.float32)
    age_old = xp.clip(xp.asarray(age_history[-1], dtype=xp.float32), 0.0, 0.25)
    dt_span = xp.asarray((ball_history.shape[0] - 1) * 0.005, dtype=xp.float32) + age_old - age0
    dp = p0 - p_old
    dp_norm = xp.sqrt(xp.sum(dp * dp) + 1e-12)
    moving = (dp_norm > 1e-3) & (dt_span > 0.008)

    dt_safe = xp.maximum(dt_span, xp.asarray(0.010, dtype=xp.float32))
    v_est = _clip_vec_norm(dp / dt_safe + 0.5 * g * dt_safe, MAX_TRACK_SPEED, xp)
    v_init = xp.where(moving, v_est, xp.zeros((3,), dtype=xp.float32))
    p_init = xp.where(moving, p0 + v_init * age0 + 0.5 * g * (age0 * age0), p0)

    return BallTrackerState(
        p_hat=p_init.astype(xp.float32),
        v_hat=v_init.astype(xp.float32),
        last_meas_p=p0.astype(xp.float32),
        last_meas_age=age0.astype(xp.float32),
        dt_since_meas=xp.asarray(0.0, dtype=xp.float32),
        n_accepted=xp.where(moving, xp.asarray(4, dtype=xp.int32), xp.asarray(1, dtype=xp.int32)),
        n_rejected=xp.asarray(0, dtype=xp.int32),
        post_bounce=xp.asarray(0, dtype=xp.int32),
    )


def _step_tracker_impl(
    state: BallTrackerState,
    meas_pos,
    meas_age_s,
    frame_fresh,
    dt_ctrl: float,
    rest_z_max: float,
    xp,
    smooth_mode: bool = False,
    tracker_mode: str | None = None,
):
    """Advance causal ballistic tracker by one 200 Hz tick (`dt_ctrl = 0.005 s`).

    ``tracker_mode``:
      - ``"default"`` (legacy v1..v6 & v7 exact compatibility)
      - ``"smooth"``  (legacy opt-in smooth_mode=True)
      - ``"fast_bounce"`` (v8: lower steady-flight alpha-beta noise + instant vz-flip bounce lock)

    Returns `(next_state, tracked_pos_now, tracked_age_s)`.
    """
    eff_mode = tracker_mode if tracker_mode is not None else ("smooth" if smooth_mode else "default")
    is_smooth = eff_mode == "smooth"
    is_fast_b = eff_mode == "fast_bounce"
    dt = xp.asarray(dt_ctrl, dtype=xp.float32)
    g = xp.asarray([0.0, 0.0, GRAVITY_Z], dtype=xp.float32)
    meas_p = xp.asarray(meas_pos, dtype=xp.float32)
    tau = xp.clip(xp.asarray(meas_age_s, dtype=xp.float32), 0.0, 0.08)
    fresh = xp.asarray(frame_fresh, dtype=xp.bool_)
    rz_lim = xp.asarray(rest_z_max, dtype=xp.float32)

    # 1. Ballistic prediction from t - dt -> t
    v_norm = xp.sqrt(xp.sum(state.v_hat * state.v_hat) + 1e-12)
    is_resting = (v_norm < 0.05) & (state.dt_since_meas < 0.05) & (state.p_hat[2] < rz_lim)
    drag_f = xp.where(
        v_norm > 0.20,
        xp.asarray(1.0 - AIR_DRAG_RATE * dt_ctrl, dtype=xp.float32),
        xp.asarray(1.0, dtype=xp.float32),
    )
    p_air = state.p_hat + state.v_hat * dt + 0.5 * g * (dt * dt)
    v_air = (state.v_hat + g * dt) * drag_f
    p_pred = xp.where(is_resting, state.p_hat, p_air)
    v_pred = xp.where(is_resting, state.v_hat, v_air)
    dt_since = state.dt_since_meas + dt

    # 2. Capture-time prediction & innovation (evaluated ONLY if fresh)
    p_cap_pred = xp.where(is_resting, p_pred, p_pred - v_pred * tau + 0.5 * g * (tau * tau))
    innov = meas_p - p_cap_pred
    innov_norm = xp.sqrt(xp.sum(innov * innov) + 1e-12)

    dt_fd_floor = xp.asarray(0.015 if is_smooth else 0.008, dtype=xp.float32)
    dt_cap = xp.maximum(dt_since + state.last_meas_age - tau, xp.asarray(0.004, dtype=xp.float32))
    v_fd_cap = _clip_vec_norm((meas_p - state.last_meas_p) / xp.maximum(dt_cap, dt_fd_floor) + 0.5 * g * dt_cap, MAX_TRACK_SPEED, xp)
    v_fd_now = _clip_vec_norm(v_fd_cap + g * tau, MAX_TRACK_SPEED, xp)
    p_fd_now = meas_p + v_fd_cap * tau + 0.5 * g * (tau * tau)

    # Single-frame wild depth-cliff outlier gate (> 140 mm isolated spike)
    is_outlier = (
        fresh
        & (state.n_accepted >= 3)
        & (state.n_rejected == 0)
        & (dt_since < 0.06)
        & (innov_norm > 0.14)
    )
    accept = fresh & (~is_outlier)

    is_mocap = (tau < 0.003) & (dt_since <= 0.007)
    if is_fast_b:
        bounce_thr = xp.asarray(0.032, dtype=xp.float32)
        vz_flip_bounce = (
            (v_pred[2] < xp.asarray(-0.5, dtype=xp.float32))
            & (v_fd_now[2] > xp.asarray(0.4, dtype=xp.float32))
            & (innov[2] > xp.asarray(0.012, dtype=xp.float32))
        )
    else:
        bounce_thr = xp.asarray(0.052 if is_smooth else 0.042, dtype=xp.float32)
        vz_flip_bounce = xp.asarray(False, dtype=xp.bool_)
    is_bounce = (innov_norm > bounce_thr) | vz_flip_bounce | (state.n_accepted < 2) | (dt_since > 0.10) | (state.n_rejected > 0)
    was_post_bounce = xp.asarray(state.post_bounce, dtype=xp.int32) > 0

    rate_scale = xp.clip(dt_cap / xp.asarray(0.0111, dtype=xp.float32), 0.7, 2.0)
    if is_smooth:
        alpha_d455 = xp.minimum(xp.asarray(0.30, dtype=xp.float32) * rate_scale, xp.asarray(0.50, dtype=xp.float32))
        beta_d455 = xp.minimum(xp.asarray(0.065, dtype=xp.float32) * rate_scale, xp.asarray(0.14, dtype=xp.float32))
        w_pb1 = xp.asarray(0.75, dtype=xp.float32)
        w_vb1 = xp.asarray(0.50, dtype=xp.float32)
        w_pb2 = xp.asarray(0.75, dtype=xp.float32)
        w_vb2 = xp.asarray(0.65, dtype=xp.float32)
    elif is_fast_b:
        alpha_d455 = xp.minimum(xp.asarray(0.34, dtype=xp.float32) * rate_scale, xp.asarray(0.56, dtype=xp.float32))
        beta_d455 = xp.minimum(xp.asarray(0.075, dtype=xp.float32) * rate_scale, xp.asarray(0.16, dtype=xp.float32))
        w_pb1 = xp.asarray(0.92, dtype=xp.float32)
        w_vb1 = xp.asarray(0.85, dtype=xp.float32)
        w_pb2 = xp.asarray(0.90, dtype=xp.float32)
        w_vb2 = xp.asarray(0.95, dtype=xp.float32)
    else:
        alpha_d455 = xp.minimum(xp.asarray(0.45, dtype=xp.float32) * rate_scale, xp.asarray(0.70, dtype=xp.float32))
        beta_d455 = xp.minimum(xp.asarray(0.15, dtype=xp.float32) * rate_scale, xp.asarray(0.28, dtype=xp.float32))
        w_pb1 = xp.asarray(0.85, dtype=xp.float32)
        w_vb1 = xp.asarray(0.65, dtype=xp.float32)
        w_pb2 = xp.asarray(0.85, dtype=xp.float32)
        w_vb2 = xp.asarray(0.85, dtype=xp.float32)

    alpha_ab = xp.where(is_mocap, xp.asarray(0.88, dtype=xp.float32), alpha_d455)
    beta_ab = xp.where(is_mocap, xp.asarray(0.42, dtype=xp.float32), beta_d455)

    p_ab = p_pred + alpha_ab * innov
    v_ab = _clip_vec_norm(v_pred + (beta_ab / xp.maximum(dt_cap, 0.010)) * innov, MAX_TRACK_SPEED, xp)

    # Two-frame clean bounce lock
    one_f = xp.asarray(1.0, dtype=xp.float32)
    p_bounce1 = xp.where(is_mocap, meas_p, w_pb1 * meas_p + (one_f - w_pb1) * p_pred)
    v_bounce1 = xp.where(state.n_accepted < 1, xp.zeros((3,), dtype=xp.float32), w_vb1 * v_fd_now + (one_f - w_vb1) * v_pred)
    p_bounce2 = xp.where(is_mocap, meas_p, w_pb2 * p_fd_now + (one_f - w_pb2) * p_pred)
    v_bounce2 = w_vb2 * v_fd_now + (one_f - w_vb2) * v_pred

    p_upd = xp.where(is_bounce, p_bounce1, xp.where(was_post_bounce, p_bounce2, p_ab))
    v_upd = xp.where(is_bounce, v_bounce1, xp.where(was_post_bounce, v_bounce2, v_ab))

    still_placed = (
        is_resting
        & (innov_norm < 0.008)
        & (meas_p[2] < (rz_lim - xp.asarray(0.005, dtype=xp.float32)))
        & (xp.sqrt(xp.sum(v_fd_cap * v_fd_cap) + 1e-12) < 0.18)
    )
    p_upd = xp.where(still_placed, 0.45 * meas_p + 0.55 * p_pred, p_upd)
    v_upd = xp.where(still_placed, xp.zeros((3,), dtype=xp.float32), v_upd)

    next_p = xp.where(accept, p_upd, p_pred)
    next_v = xp.where(accept, v_upd, v_pred)
    next_last_p = xp.where(accept, meas_p, state.last_meas_p)
    next_last_age = xp.where(accept, tau, state.last_meas_age)
    next_dt_since = xp.where(accept, xp.asarray(0.0, dtype=xp.float32), xp.minimum(dt_since, 0.50))
    next_n_acc = xp.where(accept, xp.minimum(state.n_accepted + 1, 10000), state.n_accepted)
    next_n_rej = xp.where(accept, xp.asarray(0, dtype=xp.int32), xp.where(is_outlier, state.n_rejected + 1, state.n_rejected))
    next_post_b = xp.where(
        accept,
        xp.where(is_bounce & (~still_placed), xp.asarray(1, dtype=xp.int32), xp.asarray(0, dtype=xp.int32)),
        state.post_bounce,
    )

    out_age = xp.where(next_dt_since <= 0.06, xp.asarray(0.0, dtype=xp.float32), xp.minimum(next_dt_since - 0.06, 0.25))

    next_state = BallTrackerState(
        p_hat=next_p.astype(xp.float32),
        v_hat=next_v.astype(xp.float32),
        last_meas_p=next_last_p.astype(xp.float32),
        last_meas_age=next_last_age.astype(xp.float32),
        dt_since_meas=next_dt_since.astype(xp.float32),
        n_accepted=next_n_acc.astype(xp.int32),
        n_rejected=next_n_rej.astype(xp.int32),
        post_bounce=next_post_b.astype(xp.int32),
    )
    return next_state, next_p.astype(xp.float32), out_age.astype(xp.float32)


def init_ball_tracker_np(ball_history: np.ndarray, age_history: np.ndarray) -> BallTrackerState:
    return _init_tracker_impl(np.asarray(ball_history, dtype=np.float32), np.asarray(age_history, dtype=np.float32), np)


def step_ball_tracker_np(
    state: BallTrackerState,
    meas_pos: np.ndarray,
    meas_age_s: float,
    frame_fresh: bool,
    dt_ctrl: float = 0.005,
    rest_z_max: float = 1.02,
    smooth_mode: bool = False,
    tracker_mode: str | None = None,
) -> tuple[BallTrackerState, np.ndarray, float]:
    ns, p, age = _step_tracker_impl(
        state,
        meas_pos,
        meas_age_s,
        frame_fresh,
        dt_ctrl,
        rest_z_max,
        np,
        smooth_mode=smooth_mode,
        tracker_mode=tracker_mode,
    )
    return ns, np.asarray(p, dtype=np.float32), float(age)


def init_ball_tracker_jax(ball_history, age_history) -> BallTrackerState:
    import jax.numpy as jnp

    return _init_tracker_impl(ball_history, age_history, jnp)


def step_ball_tracker_jax(
    state: BallTrackerState,
    meas_pos,
    meas_age_s,
    frame_fresh,
    dt_ctrl: float = 0.005,
    rest_z_max: float = 1.02,
    smooth_mode: bool = False,
    tracker_mode: str | None = None,
):
    import jax.numpy as jnp

    return _step_tracker_impl(
        state,
        meas_pos,
        meas_age_s,
        frame_fresh,
        dt_ctrl,
        rest_z_max,
        jnp,
        smooth_mode=smooth_mode,
        tracker_mode=tracker_mode,
    )
