from __future__ import annotations


import numpy as np
import pytest


from pingpong_controller.control.delay_control import (  # noqa: E402
    compensate_q_ref,
    delay_steps_from_tau,
    estimate_contact_time,
    push_command_buffer,
    smooth_action,
)

from pingpong_controller.control.safety_limiter import (  # noqa: E402
    RightArmCommandSafetyLimiter,
    project_damped_target_tracking_command_step_with_jerk,
    project_target_tracking_command_step,
)


def test_delay_steps_150ms_at_200hz() -> None:
    assert delay_steps_from_tau(0.150, 0.005) == 30


def test_delay_zero_active_matches_latest() -> None:
    buffer = np.zeros((4, 7), dtype=np.float32)
    q_ref_latest = np.arange(7, dtype=np.float32)
    _new_buffer, q_ref_active = push_command_buffer(buffer, q_ref_latest, delay_steps=0)
    np.testing.assert_allclose(q_ref_active, q_ref_latest)


def test_command_buffer_delay_output() -> None:
    buffer = np.stack([np.full(7, i, dtype=np.float32) for i in range(4)], axis=0)
    new_buffer, q_ref_active = push_command_buffer(buffer, np.full(7, 4.0, dtype=np.float32), delay_steps=2)
    np.testing.assert_allclose(new_buffer[:, 0], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    np.testing.assert_allclose(q_ref_active, np.full(7, 2.0, dtype=np.float32))


def test_action_jerk_limit() -> None:
    action, scale = smooth_action(
        np.ones(7, dtype=np.float32),
        np.zeros(7, dtype=np.float32),
        dt=0.005,
        action_jerk_limit=10.0,
    )
    assert scale == pytest.approx(1.0)
    np.testing.assert_allclose(action, np.full(7, 0.05, dtype=np.float32), atol=1e-6)


def test_anti_windup_scales_large_error() -> None:
    action, scale = smooth_action(
        np.ones(7, dtype=np.float32),
        np.zeros(7, dtype=np.float32),
        dt=0.005,
        e_active=np.ones(7, dtype=np.float32),
        enable_anti_windup=True,
        anti_windup_error_threshold=0.1,
        anti_windup_min_scale=0.25,
    )
    assert scale == pytest.approx(0.25)
    np.testing.assert_allclose(action, np.full(7, 0.25, dtype=np.float32), atol=1e-6)


def _causal_inverse_mpc_drive_rollout(
    q: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
) -> np.ndarray:
    """Roll the deployable inverse-MPC/FOPDT/drive-planner state forward."""
    dt = 0.005
    delay_steps = 14
    tau_s = 0.074
    warm_q = np.deg2rad(
        np.asarray([5.736, -44.399, 30.683, 97.142, 49.323, -12.269, 14.214])
    ).astype(np.float32)
    q_low = RightArmCommandSafetyLimiter.POS_LIMIT_LOW_RAD.astype(np.float32)
    q_high = RightArmCommandSafetyLimiter.POS_LIMIT_HIGH_RAD.astype(np.float32)
    vel_limit = np.deg2rad(
        RightArmCommandSafetyLimiter.VEL_LIMIT_DEG_S
    )
    acc_limit = 0.80 * np.deg2rad(
        RightArmCommandSafetyLimiter.ACC_LIMIT_DEG_S2
    )
    buffer_len = 40
    command_buffer = np.broadcast_to(warm_q, (buffer_len, 7)).copy()
    delay_buffer = np.broadcast_to(warm_q, (delay_steps + 1, 7)).copy()
    applied_q = warm_q.astype(np.float64).copy()
    applied_vel = np.zeros(7, dtype=np.float64)
    alpha = dt / (tau_s + dt)
    output = []

    for step in range(q.shape[0]):
        raw = compensate_q_ref(
            "inverse_mpc",
            q[step],
            qvel[step],
            qacc[step],
            dt=dt,
            delay_steps=delay_steps,
            actuator_tau_s=tau_s,
            actuator_gain=1.0,
            mpc_beta=1.2,
            mpc_delay_scale=1.05,
            mpc_tau_scale=0.75,
            mpc_horizon_steps=6,
            mpc_tracking_weight=1.0,
            mpc_nominal_weight=0.25,
            mpc_delta_weight=0.05,
            mpc_max_delta_rad=np.deg2rad(30.0),
            applied_q=applied_q.astype(np.float32),
            command_buffer=command_buffer,
            warm_q=warm_q,
            q_low=q_low,
            q_high=q_high,
        )
        command_buffer = np.concatenate([command_buffer[1:], raw[None, :]])
        delay_buffer = np.concatenate([delay_buffer[1:], raw[None, :]])
        active = delay_buffer[0]
        predicted_fopdt_q = applied_q + alpha * (active - applied_q)
        applied_q, applied_vel, _, _ = project_target_tracking_command_step(
            predicted_fopdt_q,
            applied_q,
            applied_vel,
            q_low,
            q_high,
            vel_limit,
            acc_limit,
            dt,
        )
        output.append(applied_q.copy())
    return np.asarray(output)


def test_inverse_mpc_drive_planner_has_no_future_truth_lookahead() -> None:
    """Changing an unseen future suffix must not change the output prefix."""
    rng = np.random.default_rng(20260720)
    steps = 80
    shared_prefix = 47
    q = rng.uniform(-0.6, 0.6, size=(steps, 7)).astype(np.float32)
    qvel = rng.uniform(-1.2, 1.2, size=(steps, 7)).astype(np.float32)
    qacc = rng.uniform(-8.0, 8.0, size=(steps, 7)).astype(np.float32)
    q_changed = q.copy()
    qvel_changed = qvel.copy()
    qacc_changed = qacc.copy()
    q_changed[shared_prefix:] = rng.uniform(
        -2.0, 2.0, size=(steps - shared_prefix, 7)
    )
    qvel_changed[shared_prefix:] = rng.uniform(
        -5.0, 5.0, size=(steps - shared_prefix, 7)
    )
    qacc_changed[shared_prefix:] = rng.uniform(
        -30.0, 30.0, size=(steps - shared_prefix, 7)
    )

    baseline = _causal_inverse_mpc_drive_rollout(q, qvel, qacc)
    changed = _causal_inverse_mpc_drive_rollout(
        q_changed,
        qvel_changed,
        qacc_changed,
    )
    np.testing.assert_array_equal(
        baseline[:shared_prefix],
        changed[:shared_prefix],
    )


def test_target_tracking_drive_governor_enforces_q_dq_ddq_and_jerk() -> None:
    dt = 0.001
    q_low = RightArmCommandSafetyLimiter.POS_LIMIT_LOW_RAD
    q_high = RightArmCommandSafetyLimiter.POS_LIMIT_HIGH_RAD
    vel_limit = np.deg2rad(RightArmCommandSafetyLimiter.VEL_LIMIT_DEG_S)
    acc_limit = np.deg2rad(RightArmCommandSafetyLimiter.ACC_LIMIT_DEG_S2)
    jerk_limit = np.deg2rad(np.full(7, 175000.0))
    q = 0.5 * (q_low + q_high)
    qvel = np.zeros(7, dtype=np.float64)
    qacc = np.zeros(7, dtype=np.float64)

    for step in range(800):
        direction = 1.0 if (step // 40) % 2 == 0 else -1.0
        target = np.clip(q + direction * 0.35, q_low + 0.05, q_high - 0.05)
        previous_acc = qacc.copy()
        q, qvel, qacc, jerk_feasible = (
            project_damped_target_tracking_command_step_with_jerk(
                target,
                np.zeros(7, dtype=np.float64),
                q,
                qvel,
                qacc,
                q_low,
                q_high,
                vel_limit,
                acc_limit,
                jerk_limit,
                dt,
                natural_frequency_hz=8.0,
                damping_ratio=1.0,
            )
        )
        assert np.all(jerk_feasible)
        assert np.all(q >= q_low - 1e-10)
        assert np.all(q <= q_high + 1e-10)
        assert np.all(np.abs(qvel) <= vel_limit + 1e-10)
        assert np.all(np.abs(qacc) <= acc_limit + 1e-8)
        assert np.all(np.abs(qacc - previous_acc) <= jerk_limit * dt + 1e-8)


def test_contact_time_simple_ballistic_case() -> None:
    t_contact = estimate_contact_time(
        z_rel=0.20,
        vz_rel=-0.50,
        gravity=9.81,
        contact_height_offset=0.0,
        max_contact_time=0.5,
    )
    assert 0.0 < t_contact < 0.5
