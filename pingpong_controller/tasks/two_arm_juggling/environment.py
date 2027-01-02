"""MJX environment for the agreed two-arm state machine.

Physics events are processed at 1 kHz; actions/observations at 200 Hz. No
teacher, domain randomization or measurement noise is active.
"""

from typing import NamedTuple
import math
import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np


def steady_state_rmp_covariance(dt_s: float, servo_steps: int, delay_steps: int, process_var: float, measure_var: float) -> np.ndarray:
    """Compute exact 200 Hz steady-state Kalman covariance (P_warm) matching joint_rmp_step."""
    F = np.array([[1.0, dt_s, 0.5 * dt_s * dt_s], [0.0, 1.0, dt_s], [0.0, 0.0, 1.0]], dtype=np.float64)
    Q = float(process_var) * np.array([
        [dt_s**5 / 20.0, dt_s**4 / 8.0, dt_s**3 / 6.0],
        [dt_s**4 / 8.0,  dt_s**3 / 3.0, dt_s**2 / 2.0],
        [dt_s**3 / 6.0,  dt_s**2 / 2.0, dt_s],
    ], dtype=np.float64)
    R = float(measure_var)
    H = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    P = np.diag([0.01, 0.0, 0.0])
    for _ in range(1000):
        for tick in range(int(servo_steps)):
            P = F @ P @ F.T + Q
            if tick == int(delay_steps):
                S = P[0, 0] + R
                K = P[:, 0] / S
                L = I - np.outer(K, H)
                P = L @ P @ L.T + R * np.outer(K, K)
    return P.astype(np.float32)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
    w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
    return jnp.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=jnp.float32)


def _world_tilt_geom_quat(base_quat, r_wb, tx_rad, ty_rad):
    """Tilt a paddle collision geom normal by world-frame (tx_rad toward +X, ty_rad toward +Y)."""
    cx, sx = jnp.cos(tx_rad), jnp.sin(tx_rad)
    cy, sy = jnp.cos(ty_rad), jnp.sin(ty_rad)
    ry = jnp.array([[cx, 0., sx], [0., 1., 0.], [-sx, 0., cx]], dtype=jnp.float32)
    rx = jnp.array([[1., 0., 0.], [0., cy, sy], [0., -sy, cy]], dtype=jnp.float32)
    r_local = r_wb.T @ (ry @ rx) @ r_wb
    w = 0.5 * jnp.sqrt(jnp.maximum(1. + r_local[0, 0] + r_local[1, 1] + r_local[2, 2], 1e-8))
    inv4w = 0.25 / jnp.maximum(w, 1e-6)
    q_local = jnp.array([
        w,
        (r_local[2, 1] - r_local[1, 2]) * inv4w,
        (r_local[0, 2] - r_local[2, 0]) * inv4w,
        (r_local[1, 0] - r_local[0, 1]) * inv4w,
    ], dtype=jnp.float32)
    q_local = q_local / jnp.maximum(jnp.linalg.norm(q_local), 1e-8)
    out = _quat_mul(q_local, base_quat)
    return out / jnp.maximum(jnp.linalg.norm(out), 1e-8)

from pingpong_controller.control.recovered_rmp_jax import JointRMPParams, init_joint_rmp_state, joint_rmp_step
from pingpong_controller.control.two_arm_safety import GeometryGuard, project_joint_command
from pingpong_controller.deployment.d455_ball_tracker import (
    build_tracked_init_history_jax,
    init_ball_tracker_jax,
    step_ball_tracker_jax,
)
from pingpong_controller.simulation.d455_camera_model import (
    D455CameraConfig,
    LEGACY_T_WORLD_IR1,
    SCHEME_A_T_WORLD_IR1,
    build_backprop_obs_history_jax,
    init_camera_state_jax,
    step_camera_observation_jax,
)
from pingpong_controller.simulation.human_toss import sample_human_toss_jax
from .rewards import (startup_left_command_cost,startup_left_reference_cost,idle_readiness_cost,startup_left_motion_cost,startup_left_quiet_credit,outward_tilt_cost,wrist_midline_approach_cost,passing_inward_y_cost,passing_contact_center_excess_cost,passing_first_pass_idle_hold_cost,passing_interception_xy_cost,passing_interception_xy_bonus,waiting_racket_motion_cost,waiting_racket_pose_cost,waiting_racket_site_target,passing_impact_hold_cost,passing_receiver_normal_hold_cost,receiver_normal_hold_eligible,bootstrap_cycle_motion_eligible,passing_stability_active,cycle_stability_cost,cycle_motion_cost_parts,passing_joint_readiness_cost,potential,settled_flight_reward,separable_handoff_reward,self_flight_reward,nominal_flight_velocity,self_departure_lateral_error_cost,self_interception_error_cost,
                      departure_velocity_quality,ballistic_departure_qualities,departure_height_error_cost,first_pass_trajectory_reward,receiving_guidance,airborne_guidance,
                      startup_lift_progress,startup_progress_eligible,startup_trajectory_quality,startup_first_departure_reward,startup_preparation_progress,startup_prelaunch_request_cost,startup_physical_launch_components,
                      preparation_launch_quality_reward,preparation_precision_credit,self_apex_target,self_contact_center_excess_cost,self_apex_event_reward,startup_xy_anchor_cost,startup_reference_height_cost,startup_height_barrier_cost,passing_height_margin_cost,startup_right_stability_components,passing_ball_spin_cost,startup_ball_spin_cost,bootstrap_departure_spin_cost,passing_quiet_contact_bonus,self_departure_qualities,first_pass_interception_cost,bootstrap_return_xy_cost,bootstrap_return_progress_reward,bootstrap_handoff_progress_reward)
from .rewards import passing_apex_margin_cost,first_handoff_center_reward,first_left_interception_x_cost,predicted_descent
from .spec import (OBS_DIM, CRITIC_DIM, CRITIC_BASE_DIM, CRITIC_REFERENCE_HISTORY_STEPS,REHEARSAL_MOTION_FIELDS,
                   SELF_AIR_STAGE, LAUNCH_STABLE_STAGE, BRIDGE_STAGE, FINAL_STAGE, STAGE_NAMES, WAITING_SETTLE_S,
                   is_preparation_stage, is_autonomous_stage, is_air_pass_stage, is_full_task_stage, uses_early_quality)
from .interface import joint_frame,position_frame,rotation_frame
from .privileged import execution_context,racket_world_velocities


class TaskState(NamedTuple):
    data: object
    rmp: object
    qref: object
    delay_ring: object
    delay_tick: object
    ball_history: object
    age_history: object
    refresh_phase: object
    observed: object
    previous_action: object
    elapsed_ticks: object
    phase: object
    next_arm: object
    flight_active: object
    flight_sender: object
    flight_receiver: object
    flight_phase: object
    flight_ticks: object
    flight_height: object
    flight_ecc: object
    flight_kernel: object
    apex_seen: object
    stable_heights: object
    stable_ecc: object
    stable_valid: object
    stable_count: object
    stable_time_ticks: object
    pass_start_ticks: object
    pass_started: object
    last_hit_ticks: object
    contact: object
    contact_ecc: object
    launched: object
    handoffs: object
    episode_return: object
    phi: object
    flight_id: object
    lane: object
    # Defaults allow historical full-state objects to be inspected; execution
    # still rejects their old observation schema before any continuation.
    stage: object = 0
    goal_ticks: object = 0
    startup_lift_peak: object = 0.
    activation_steps: object = 0
    first_launch_height: object = 0.
    reference_history: object = 0.
    startup_left_peak_m: object = 0.
    startup_left_velocity_sq_s: object = 0.
    # Critic release context, hold reward and motion diagnostics share these
    # genuine-release events. Actor inputs remain unchanged.
    flight_release_normal: object = 0.
    flight_release_site: object = 0.
    startup_preparation_peak: object = 0.
    # Zero-recompile Sim2Real DR & P_warm state (defaults inactive when sim2real_enabled=false).
    dr_rng: object = 0
    dr_gravity: object = 0.
    dr_contact_damp: object = 0.
    dr_ball_bias: object = 0.
    dr_noise_std: object = 0.
    dr_lag_steps: object = 0
    dr_rmp_kp_mult: object = 1.
    dr_rmp_kd_mult: object = 1.
    dr_ball_ring: object = 0.
    dr_warm_w: object = 0.
    dr_scale: object = 0.
    dr_active: object = False
    # Parallel delayed velocity ring for servo velocity feedforward +(Kv/Kp)*qd_ref.
    vel_delay_ring: object = 0.
    dr_vff_scale: object = 1.
    # Per-episode tilted physical rubber geom quaternions (2, 4); controller FK stays nominal.
    dr_racket_quats: object = 0.
    dr_startup_racket_quats: object = 0.
    # Per-episode tangential friction (2, 2) and solreffriction (2, 2) ordered as [right, left].
    dr_pair_friction: object = 0.
    dr_pair_solreffriction: object = 0.
    # Dec-8 Sim2Real gaps: quadratic air drag, edge COR collapse, next_arm switch lag, short-pass recovery.
    dr_air_drag: object = 0.
    dr_edge_cor_drop: object = 0.
    dr_switch_lag_steps: object = 0
    dr_next_arm_ring: object = 0
    dr_short_pass_prob: object = 0.
    flight_short_perturbed: object = False
    # Opt-in Scheme-A D455 camera, weak wind, and -Y half-plane human toss startup state.
    d455_cam_state: object = None
    dr_wind_xyz: object = 0.
    dr_cam_scale: object = 0.
    dr_wind_max: object = 0.
    dr_toss_prob: object = 0.
    dr_toss_scale: object = 0.
    ep_is_toss: object = False
    ep_is_mocap: object = False
    ball_tracker: object = None

    @property
    def elapsed(self):return self.elapsed_ticks*.001
    @property
    def flight_age(self):return self.flight_ticks*.001
    @property
    def stable_time(self):return self.stable_time_ticks*.001
    @property
    def pass_start(self):return self.pass_start_ticks*.001
    @property
    def last_hit(self):return self.last_hit_ticks*.001


def empty_metrics():
    return {"episodes":jnp.asarray(0.),"successes":jnp.asarray(0.),
            "return_sum":jnp.asarray(0.),"duration_sum":jnp.asarray(0.),
            "handoffs":jnp.asarray(0.),"self_hits":jnp.asarray(0.),
            "apex_sum":jnp.zeros(2),"apex_count":jnp.zeros(2),"apex_in_band":jnp.zeros(2),
            "initial_handoff_apex_sum":jnp.zeros(2),"initial_handoff_apex_count":jnp.zeros(2),
            "initial_handoff_apex_in_band":jnp.zeros(2),
            "initial_handoff_center_sum":jnp.zeros(2),"initial_handoff_center_count":jnp.zeros(2),
            "center_sum":jnp.zeros(2),"center_count":jnp.zeros(2),
            "failure_counts":jnp.zeros(9),"reward_main":jnp.asarray(0.),
            "reward_handoff":jnp.asarray(0.),"reward_self":jnp.asarray(0.),
            'reward_passing_quiet_contact':jnp.asarray(0.),
            'passing_contact_motion_count':jnp.asarray(0.),
            'passing_contact_horizontal_velocity_squared_sum':jnp.asarray(0.),
            'passing_contact_angular_velocity_squared_sum':jnp.asarray(0.),
            'passing_right_angular_velocity_squared_s':jnp.asarray(0.),
            'passing_left_angular_velocity_squared_s':jnp.asarray(0.),
            'passing_right_horizontal_velocity_squared_s':jnp.asarray(0.),
            'passing_left_horizontal_velocity_squared_s':jnp.asarray(0.),
            "reward_self_contact_center_excess":jnp.asarray(0.),"reward_self_apex_event":jnp.asarray(0.),
            "reward_passing_apex_margin_cost":jnp.asarray(0.),
            "reward_startup_xy_anchor_cost":jnp.asarray(0.),
            "reward_self_sustain":jnp.asarray(0.),
            "reward_self_center":jnp.asarray(0.),"reward_self_precision_height":jnp.asarray(0.),
            "reward_self_height":jnp.asarray(0.),"reward_self_preparation_success":jnp.asarray(0.),
            "reward_self_preparation_launch_quality":jnp.asarray(0.),
            "reward_startup_stable_transition":jnp.asarray(0.),
            "startup_stable_count":jnp.asarray(0.),"startup_stable_time_sum_s":jnp.asarray(0.),
            "startup_stable_apex_sum":jnp.asarray(0.),"startup_stable_apex_count":jnp.asarray(0.),
            "startup_stable_apex_in_band":jnp.asarray(0.),
            'preparation_hold_count':jnp.asarray(0.),'preparation_hold_time_sum_s':jnp.asarray(0.),
            'preparation_hold_failed_count':jnp.asarray(0.),
            "startup_failure_count":jnp.asarray(0.),
            "first_launch_apex_sum":jnp.asarray(0.),"first_launch_apex_count":jnp.asarray(0.),
            "first_launch_apex_in_band":jnp.asarray(0.),
            "self_apex_sum":jnp.asarray(0.),"self_apex_count":jnp.asarray(0.),"self_apex_in_band":jnp.asarray(0.),
            'self_transition_apex_sum':jnp.asarray(0.),'self_transition_apex_count':jnp.asarray(0.),
            "self_center_sum":jnp.asarray(0.),"self_center_count":jnp.asarray(0.),
            "self_projected_center_sum":jnp.asarray(0.),
            "self_first_apex_sum":jnp.asarray(0.),"self_first_apex_count":jnp.asarray(0.),
            "self_following_apex_sum":jnp.asarray(0.),"self_following_apex_count":jnp.asarray(0.),
            "self_completed_height_sum":jnp.asarray(0.),"self_completed_time_sum_s":jnp.asarray(0.),
            "self_source_ecc_sum":jnp.asarray(0.),"self_center_quality_time_sum_s":jnp.asarray(0.),
            "self_precision_height_quality_time_sum_s":jnp.asarray(0.),
            "reward_height":jnp.asarray(0.),"reward_launch":jnp.asarray(0.),
            'reward_startup_first_departure':jnp.asarray(0.),
            'startup_first_departure_count':jnp.asarray(0.),
            'startup_first_departure_exit_offset_sum':jnp.asarray(0.),
            'startup_first_departure_quality_sum':jnp.asarray(0.),
            "departures":jnp.zeros(2),"departure_error_sum":jnp.zeros(2),"departure_quality_sum":jnp.zeros(2),
            "passing_departures":jnp.zeros(2),"passing_departure_error_sum":jnp.zeros(2),
            "passing_departure_quality_sum":jnp.zeros(2),
            "passing_departure_exit_offset_sum":jnp.zeros(2),"passing_departure_center_quality_sum":jnp.zeros(2),
            "receiver_alignment_angle_deg_s":jnp.zeros(2),
            "receiver_alignment_exposure_s":jnp.zeros(2),
            "receiver_intercept_error_integral":jnp.zeros(2),
            "receiver_intercept_exposure_s":jnp.zeros(2),"receiver_intercept_invalid_s":jnp.zeros(2),
            "flights_launched":jnp.zeros(2),"failed_flights":jnp.zeros(2),
            "episode_handoffs_sum":jnp.asarray(0.),"episode_handoffs_max":jnp.asarray(0.),
            "startup_left_motion_exposure_s":jnp.asarray(0.),
            "startup_left_command_squared_s":jnp.asarray(0.),
            "startup_left_velocity_squared_s":jnp.asarray(0.),
            "startup_left_displacement_squared_s":jnp.asarray(0.),
            "passing_idle_motion_exposure_s":jnp.asarray(0.),
            'passing_waiting_motion_exposure_s':jnp.asarray(0.),
            'passing_waiting_angular_velocity_squared_s':jnp.asarray(0.),
            'passing_waiting_linear_velocity_squared_s':jnp.asarray(0.),
            'startup_right_angular_velocity_squared_s':jnp.asarray(0.),
            'startup_right_spin_velocity_squared_s':jnp.asarray(0.),
            'startup_right_normal_velocity_squared_s':jnp.asarray(0.),
            'startup_right_horizontal_velocity_squared_s':jnp.asarray(0.),
            'startup_ball_spin_squared_s':jnp.asarray(0.),
            'passing_ball_spin_squared_s':jnp.asarray(0.),
            'startup_early_motion_exposure_s':jnp.asarray(0.),
            'startup_early_right_xy_squared_s':jnp.asarray(0.),
            'passing_hold_exposure_s':jnp.asarray(0.),
            'passing_hold_normal_change_squared_s':jnp.asarray(0.),
            'passing_hold_xy_excursion_squared_s':jnp.asarray(0.),
            'startup_racket_tilt_squared_s':jnp.zeros(2),
            "passing_idle_angular_velocity_squared_s":jnp.asarray(0.),
            "passing_idle_linear_velocity_squared_s":jnp.asarray(0.),
            "passing_outward_angle_squared_s":jnp.asarray(0.),
            "reward_startup_left_command_cost":jnp.asarray(0.),
            "reward_startup_left_reference_cost":jnp.asarray(0.),
            "reward_first_pass_interception_error":jnp.asarray(0.),
            "reward_first_left_interception_x_error":jnp.asarray(0.),
            "reward_bootstrap_return_xy_error":jnp.asarray(0.),
            "reward_bootstrap_return_progress":jnp.asarray(0.),
            "reward_bootstrap_second_return_progress":jnp.asarray(0.),
            "second_right_return_y_prediction_sum":jnp.asarray(0.),
            "second_right_return_y_prediction_count":jnp.asarray(0.),
            "second_right_return_y_inward_count":jnp.asarray(0.),
            "reward_bootstrap_departure_spin_cost":jnp.asarray(0.),
            "reward_bootstrap_handoff_progress":jnp.asarray(0.),
            "reward_idle_readiness_cost":jnp.asarray(0.),
            "reward_startup_left_motion_cost":jnp.asarray(0.),
            "reward_startup_left_quiet":jnp.asarray(0.),
            "reward_passing_outward_tilt_cost":jnp.asarray(0.),
            "reward_wrist_midline_approach_cost":jnp.asarray(0.),
            "reward_waiting_racket_motion_cost":jnp.asarray(0.),
            "reward_waiting_racket_pose_cost":jnp.asarray(0.),
            "reward_passing_impact_hold_cost":jnp.asarray(0.),
            "reward_passing_receiver_normal_hold_cost":jnp.asarray(0.),
            "reward_passing_reference_hold_cost":jnp.asarray(0.),
            "reward_startup_reference_xy_cost":jnp.asarray(0.),
            "reward_startup_reference_z_cost":jnp.asarray(0.),
            "reward_startup_height_barrier_cost":jnp.asarray(0.),
            "reward_passing_height_margin_cost":jnp.asarray(0.),
            "height_floor_rejected_handoffs":jnp.zeros(2),
            "reward_height_floor_withheld":jnp.asarray(0.),
            "reward_startup_prelaunch_request_cost":jnp.asarray(0.),
            'reward_startup_launch_velocity':jnp.asarray(0.),
            'reward_startup_early_racket_xy_cost':jnp.asarray(0.),
            'reward_startup_early_ball_xy_cost':jnp.asarray(0.),
            "reward_startup_right_stability_cost":jnp.asarray(0.),
            'reward_startup_right_angular_cost':jnp.asarray(0.),
            'reward_startup_right_flatness_cost':jnp.asarray(0.),
            'reward_startup_right_horizontal_cost':jnp.asarray(0.),
            'reward_passing_ball_spin_cost':jnp.asarray(0.),
            'reward_startup_ball_spin_cost':jnp.asarray(0.),
            "reward_passing_cycle_stability_cost":jnp.asarray(0.),
            "reward_passing_cycle_xy_cost":jnp.asarray(0.),
            "reward_passing_cycle_angular_cost":jnp.asarray(0.),
            "reward_passing_cycle_baseline":jnp.asarray(0.),
            "reward_passing_joint_readiness_cost":jnp.asarray(0.),
            "reward_cost":jnp.asarray(0.),"reward_shaping":jnp.asarray(0.),
            "reward_flight_guidance":jnp.asarray(0.),"reward_receiving_guidance":jnp.asarray(0.),
            "reward_self_receiving_guidance":jnp.asarray(0.),
            "reward_velocity_guidance":jnp.asarray(0.),
            'reward_self_departure_height_guidance':jnp.asarray(0.),
            'reward_self_departure_landing_guidance':jnp.asarray(0.),
            'reward_self_departure_center_guidance':jnp.asarray(0.),
            'self_ballistic_departures':jnp.asarray(0.),
            'self_departure_predicted_apex_sum':jnp.asarray(0.),
            'self_departure_landing_valid_count':jnp.asarray(0.),
            'self_departure_landing_error_sum':jnp.asarray(0.),
            'self_departure_nominal_xy_error_sum':jnp.asarray(0.),
            'reward_self_departure_lateral_error':jnp.asarray(0.),
            'reward_self_departure_height_error':jnp.asarray(0.),
            'reward_self_interception_error':jnp.asarray(0.),
            'self_departure_lateral_error_count':jnp.asarray(0.),
            'self_departure_lateral_velocity_error_squared_sum':jnp.asarray(0.),
            'reward_departure_height_guidance':jnp.asarray(0.),
            'reward_departure_landing_guidance':jnp.asarray(0.),
            'reward_departure_center_guidance':jnp.asarray(0.),
            'reward_first_pass_height_error':jnp.asarray(0.),
            'reward_first_pass_trajectory':jnp.asarray(0.),
            'reward_first_handoff_center':jnp.asarray(0.),
            'first_pass_trajectory_count':jnp.asarray(0.),
            'first_pass_trajectory_landing_valid_count':jnp.asarray(0.),
            'first_pass_trajectory_landing_error_sum':jnp.asarray(0.),
            'passing_ballistic_departures':jnp.zeros(2),'passing_predicted_apex_sum':jnp.zeros(2),
            'passing_landing_valid_count':jnp.zeros(2),'passing_landing_error_sum':jnp.zeros(2),
            'passing_departure_face_quality_sum':jnp.zeros(2),
            'first_pass_departure_count':jnp.asarray(0.),'first_pass_predicted_apex_sum':jnp.asarray(0.),
            "reward_startup_progress":jnp.asarray(0.),
            'reward_startup_preparation':jnp.asarray(0.),'reward_startup_impulse':jnp.asarray(0.),
            "reward_self_clearance_cost":jnp.asarray(0.),"reward_passing_inward_y_cost":jnp.asarray(0.),
            "reward_passing_contact_center_excess":jnp.asarray(0.),
            "reward_passing_first_pass_idle_hold_cost":jnp.asarray(0.),
            "reward_passing_interception_xy_cost":jnp.asarray(0.),
            "reward_passing_interception_xy_bonus":jnp.asarray(0.),
            "reward_passing_tracking_error_cost":jnp.asarray(0.),
            "placed_episodes":jnp.asarray(0.),"placed_successes":jnp.asarray(0.),
            "toss_episodes":jnp.asarray(0.),"toss_successes":jnp.asarray(0.),
            "mocap_episodes":jnp.asarray(0.),"mocap_successes":jnp.asarray(0.),
            "cam_episodes":jnp.asarray(0.),"cam_successes":jnp.asarray(0.),
            "projection_sum":jnp.asarray(0.),"clearance_min":jnp.asarray(10.),"self_clearance_min":jnp.asarray(10.)}


def retained_contact(local,previous_contact,physics,task):
    """Keep only the sphere's near-surface envelope on either face/edge."""
    radial=jnp.maximum(jnp.linalg.norm(local[:,:2],axis=-1)-physics["racket_radius"],0.)
    axial=jnp.maximum(jnp.abs(local[:,2])-physics["racket_half_thickness"],0.)
    distance=jnp.sqrt(radial*radial+axial*axial)
    return previous_contact&(distance<physics["ball_radius"]+task["contact_release_gap_m"])


class TwoArmJuggling:
    def __init__(self, model, ids, settings):
        self.settings=settings
        self.p,self.c,self.t,self.r=settings["physics"],settings["control"],settings["task"],settings["reward"]
        self.ids=ids
        self.cpu_model=model
        self.model=mjx.put_model(model,impl="jax")
        self.template=mjx.make_data(model,impl="jax")
        self.guard=GeometryGuard(model,ids,settings)
        self.dt=self.c["dt"]
        self.microsteps=round(self.dt/self.p["dt"])
        self.policy_hz=round(1/self.dt)
        self.qmin=jnp.asarray(model.jnt_range[ids["joints"],0].reshape(2,7)+self.c["joint_margin_rad"])
        self.qmax=jnp.asarray(model.jnt_range[ids["joints"],1].reshape(2,7)-self.c["joint_margin_rad"])
        self.vmax=jnp.deg2rad(jnp.asarray(self.c["vmax_degrees"]))
        self.amax=jnp.deg2rad(jnp.asarray(self.c["amax_degrees"]))
        self.jmax=jnp.deg2rad(jnp.asarray(self.c["jmax_degrees"]))
        qr=np.deg2rad(self.t["right_prepare_degrees"])
        self.prepare=jnp.asarray(np.stack([qr,qr*np.asarray(self.t["mirror_joint_signs"])]),dtype=jnp.float32)
        startup_q=self.t.get('startup_right_prepare_degrees',[])
        self.startup_prepare=self.prepare
        if startup_q:
            self.startup_prepare=self.prepare.at[0].set(jnp.deg2rad(jnp.asarray(startup_q,dtype=jnp.float32)))
            if (np.any(np.asarray(self.startup_prepare)<np.asarray(self.qmin))
                    or np.any(np.asarray(self.startup_prepare)>np.asarray(self.qmax))):
                raise ValueError('Startup preparation must retain joint safety margins')
        if self.r.get('passing_joint_readiness_cost_per_s',0.)>0:
            passing_q=np.deg2rad(self.t['right_passing_prepare_degrees'])
            self.passing_prepare=jnp.asarray(np.stack([passing_q,passing_q*np.asarray(self.t['mirror_joint_signs'])]),dtype=jnp.float32)
        self.mirror_signs=jnp.asarray(self.t["mirror_joint_signs"])
        self.racket_axis_signs=jnp.asarray(self.t["mirror_racket_axis_signs"])
        self.position_scale=jnp.asarray(self.t["observation_position_scale_m"])
        self.nominal=self.guard.nominal
        self.delay=jnp.asarray(self.c["rmp_output_delay_ticks"])
        self.ring_length=int(np.max(self.c["rmp_output_delay_ticks"]))+1
        self.pd_velocity_feedforward=bool(self.c.get("pd_velocity_feedforward",True))
        self.pd_vel_scale=(jnp.asarray(self.c["pd_kd"],dtype=jnp.float32)
                           /jnp.maximum(jnp.asarray(self.c["pd_kp"],dtype=jnp.float32),1e-6))
        self.ctrl_lo=jnp.asarray(model.actuator_ctrlrange[ids["actuators"],0].reshape(2,7),dtype=jnp.float32)
        self.ctrl_hi=jnp.asarray(model.actuator_ctrlrange[ids["actuators"],1].reshape(2,7),dtype=jnp.float32)
        self.params=JointRMPParams(jnt_kp=400.,jnt_kd=40.,
            angle_gap_rad=(self.c["rmp_angle_gap"],)*7,acc_weight=self.c["rmp_acc_weight"],
            joint_velocity_feedforward=self.c["rmp_velocity_feedforward"],
            joint_acceleration_feedforward=self.c["rmp_acceleration_feedforward"],
            target_filter_length=self.c["rmp_target_filter"],output_filter_length=self.c["rmp_output_filter"],
            estimator_joint_process_var=self.c["rmp_process_var"],estimator_joint_measure_var=self.c["rmp_measure_var"])
        self.qids=jnp.asarray(ids["q"]);self.dqids=jnp.asarray(ids["dq"])
        self.jids=jnp.asarray(ids["joints"])
        self.ball_body=int(model.geom_bodyid[ids["ball"]])
        self.aids=jnp.asarray(ids["actuators"])
        self.sites=jnp.asarray(ids["sites"])
        self.rackets=jnp.asarray(ids["rackets"])
        self.pair_ids=jnp.asarray(ids["pair_ids"],dtype=jnp.int32)
        self.base_pair_friction=self.model.pair_friction[self.pair_ids,:2].astype(jnp.float32)
        self.base_pair_solreffriction=self.model.pair_solreffriction[self.pair_ids,:].astype(jnp.float32)
        if self.r.get('waiting_racket_pose_cost_per_s',0.)>0 or self.r.get('passing_cycle_stability_cost_per_s',0.)>0:
            offset=jnp.array([0.,0.,self.p['ball_radius']+self.p['racket_half_thickness']])
            normal_targets=[]
            for arm in (0,1):
                velocity,_=nominal_flight_velocity(self.nominal[arm]+offset,self.nominal[1-arm]+offset,
                    self.t['apex_target_m'],self.p['gravity'],self.r['departure_minimum_rise_m'])
                normal_targets.append(velocity/jnp.linalg.norm(velocity))
            self.waiting_normals=jnp.stack(normal_targets)
            self.waiting_sites=jax.vmap(lambda site,normal:waiting_racket_site_target(site,normal,self.p))(
                self.nominal,self.waiting_normals)
        prepared_q = self.template.qpos.at[self.qids].set(self.prepare.ravel())
        prepared = mjx.kinematics(self.model, self.template.replace(qpos=prepared_q))
        self.prepared_left_site = prepared.site_xpos[self.sites[1]]
        self.prepared_normals = prepared.site_xmat[self.sites,:,2]
        self.prepared_racket_mats = prepared.site_xmat[self.sites].astype(jnp.float32)
        self.base_racket_quats = self.model.geom_quat[self.rackets].astype(jnp.float32)
        self.ball_q=ids["ball_q"];self.ball_dq=ids["ball_dq"]
        self.sim2real_enabled=bool(self.t.get("sim2real_enabled",False))
        self.d455_camera_enabled=bool(self.t.get("d455_camera_enabled",False))
        self.sim2real_mix_60hz_enabled=bool(self.t.get("sim2real_mix_60hz_enabled",False))
        self.sim2real_ball_tracker_enabled=bool(self.t.get("sim2real_ball_tracker_enabled",False))
        self.sim2real_wind_enabled=bool(self.t.get("sim2real_wind_enabled",False))
        self.sim2real_human_toss_enabled=bool(self.t.get("sim2real_human_toss_enabled",False))
        self.d455_cam_cfg=D455CameraConfig(obs_hz=float(self.t["observation_hz"])) if self.d455_camera_enabled else None
        self.d455_T_world_ir1=jnp.asarray(SCHEME_A_T_WORLD_IR1,dtype=jnp.float32)
        self.d455_T_world_ir1_40deg=jnp.asarray(LEGACY_T_WORLD_IR1,dtype=jnp.float32)
        self.sim2real_mix_40deg_frac=float(self.t.get("sim2real_mix_40deg_frac",0.0))
        self.p_cold=jnp.diag(jnp.asarray([0.01,0.0,0.0],dtype=jnp.float32))
        self.p_warm=jnp.asarray(steady_state_rmp_covariance(
            self.p["dt"],self.microsteps,self.c["rmp_target_delay_ticks"],
            self.c["rmp_process_var"],self.c["rmp_measure_var"]),dtype=jnp.float32)

    def kernel(self,stage):
        kernel=jnp.where(uses_early_quality(stage),jnp.asarray(self.r["kernel_early"]),
                         jnp.where(stage<6,jnp.asarray(self.r["kernel_middle"]),jnp.asarray(self.r["kernel_final"])))
        height_scale=self.r.get('bridge_apex_quality_scale_m',0.)
        if height_scale>0:
            # Keep the bridge's forgiving position/contact discovery while
            # allowing its real completed-flight height quality to match
            # a tightened apex gate on both passing directions.
            kernel=kernel.at[2].set(jnp.where(stage==BRIDGE_STAGE,height_scale,kernel[2]))
        return kernel

    def band(self,stage):
        cu=self.settings["curriculum"]
        return jnp.where(uses_early_quality(stage),jnp.asarray(cu["apex_bands_early"]),
                         jnp.where(stage<6,jnp.asarray(cu["apex_bands_middle"]),jnp.asarray(self.t["apex_band_m"])))

    def preparation_hold_ticks(self,stage):
        return jnp.where(stage==LAUNCH_STABLE_STAGE,round(self.t.get('launch_stable_hold_s',0.)/self.p['dt']),0)

    def goal_reached(self,s,stage):
        # Both outgoing strikes must receive real completed-flight credit.
        # Ending at the first receiver's release leaves its return untrained.
        exchange=s.handoffs>=2
        s2r_dur=float(self.t.get("sim2real_episode_duration_s",0.)) if self.sim2real_enabled else 0.
        duration=jnp.asarray(s2r_dur,dtype=jnp.float32) if s2r_dur>0. else jnp.asarray(self.settings["curriculum"]["durations_s"])[stage]
        timed=(s.elapsed_ticks-s.pass_start_ticks>=jnp.rint(duration/self.p["dt"]).astype(jnp.int32))&(s.handoffs>=1)
        # A timed vertical bridge must continue past the first return. Ending
        # at its arrival leaves that right-arm strike's departure untrained.
        timed=timed&jnp.where(stage==BRIDGE_STAGE,exchange,True)
        round_trip=(stage==0)|((stage==BRIDGE_STAGE)&(duration==0))
        n_stable = int(self.t["stable_hits"])
        stable_mask = jnp.arange(5) < n_stable
        mean_stable_ecc = jnp.sum(jnp.where(stable_mask, s.stable_ecc, 0.0)) / float(max(n_stable, 1))
        valids_ok = jnp.all(jnp.where(stable_mask, s.stable_valid > 0, True))
        stable=(s.stable_count>=self.t["stable_hits"])&valids_ok&(mean_stable_ecc<=self.t["center_threshold_m"])
        preparation=is_preparation_stage(stage)
        stable=stable&(s.phase==0)&(s.elapsed_ticks<=round(self.t["startup_timeout_s"]/self.p["dt"]))
        hold=self.preparation_hold_ticks(stage)
        held=(s.stable_time_ticks>0)&(s.stable_time_ticks<=round(self.t['startup_timeout_s']/self.p['dt']))&(s.elapsed_ticks-s.stable_time_ticks>=hold)
        prepared=jnp.where(hold>0,held&(s.phase==0),stable)
        return jnp.where(preparation,prepared,s.pass_started&jnp.where(round_trip,exchange,timed))

    def preparation_credit(self,s):
        base=self.r['self_preparation_success_bonus']
        if self.r.get('self_preparation_precision_fraction',0.)<=0:return base
        return preparation_precision_credit(base,jnp.mean(s.stable_ecc),
            self.settings['curriculum']['center_final_m'],self.r['self_preparation_precision_fraction'],
            self.r['self_preparation_precision_scale_m'])

    def completion(self,s,stage,failure):
        succeeded=self.goal_reached(s,stage)&~failure
        preparation=is_preparation_stage(stage)
        return succeeded,jnp.where(succeeded&preparation&(self.preparation_hold_ticks(stage)==0),self.preparation_credit(s),0.)

    def startup_transition_credit(self,previous,current,stage,failure):
        # A native stable-apex event changes phase exactly once. Keep its
        # preparation credit in the full task without ending the episode.
        transitioned=is_full_task_stage(stage)&(previous.phase==0)&(current.phase==1)
        held_preparation=(stage==LAUNCH_STABLE_STAGE)&(self.preparation_hold_ticks(stage)>0)&(previous.stable_time_ticks==0)&(current.stable_time_ticks>0)
        return jnp.where((transitioned|held_preparation)&~failure,self.preparation_credit(current),0.)

    def handoff_timed_out(self,s,stage):
        ticks=round(self.t["handoff_timeout_s"]/self.p["dt"])
        pending=is_full_task_stage(stage)&(s.phase==1)&~s.pass_started&(s.elapsed_ticks-s.stable_time_ticks>ticks)
        passing=s.pass_started&(s.elapsed_ticks-s.last_hit_ticks>ticks)
        incoming=is_air_pass_stage(stage)&~s.pass_started&(s.elapsed_ticks>ticks)
        held_self=(self.preparation_hold_ticks(stage)>0)&(s.stable_time_ticks>0)&(s.elapsed_ticks-s.last_hit_ticks>ticks)
        return pending|passing|incoming|held_self

    def ball(self,s):
        return s.data.qpos[self.ball_q:self.ball_q+3],s.data.qvel[self.ball_dq:self.ball_dq+3]

    def initial_activation_steps(self,rank,stage,count):
        cu=self.settings['curriculum']
        s2r_dur=float(self.t.get("sim2real_episode_duration_s",0.)) if self.sim2real_enabled else 0.
        duration=jnp.asarray(s2r_dur,dtype=jnp.float32) if s2r_dur>0. else jnp.asarray(cu['durations_s'])[stage]
        span=duration*cu['stagger_span_fraction']/self.dt
        offset=jnp.floor(rank.astype(jnp.float32)/jnp.maximum(count-1,1)*span).astype(jnp.int32)
        return jnp.where(stage>=cu['stagger_start_stage'],offset,0)

    def reset(self,lane,stage,*,stagger=False,key=None,warm_w=None,dr_scale=None,vff_scale=None,
              cam_scale=None,wind_max=None,toss_prob=None,toss_scale=None):
        autonomous=is_autonomous_stage(stage)
        self_practice=is_preparation_stage(stage)|is_full_task_stage(stage)
        use_startup=autonomous if self.t.get('startup_prepare_autonomous_only',False) else self_practice
        prepare=jnp.where(use_startup,self.startup_prepare,self.prepare)
        receiver=jnp.where(self_practice|(stage==BRIDGE_STAGE),0,lane%2)
        qpos=self.template.qpos.at[self.qids].set(prepare.ravel())
        d=mjx.kinematics(self.model,self.template.replace(qpos=qpos))
        normal=d.site_xmat[self.sites[0],:,2]
        placed=d.geom_xpos[self.rackets[0]]+normal*(self.p["racket_half_thickness"]+self.p["ball_radius"]+.0002)
        # Reset at the apex of a nominal pass from the opposite paddle. This
        # teaches reversal of lateral momentum from the first course onwards.
        source=self.nominal[1-receiver]+jnp.array([0.,0.,self.p["ball_radius"]+self.p["racket_half_thickness"]])
        target=self.nominal[receiver]+jnp.array([0.,0.,self.p["ball_radius"]+self.p["racket_half_thickness"]])
        launch_velocity,_=nominal_flight_velocity(source,target,self.t["air_reset_height_m"],self.p["gravity"],self.r["departure_minimum_rise_m"])
        to_apex=launch_velocity[2]/self.p["gravity"]
        incoming=source.at[:2].add(launch_velocity[:2]*to_apex).at[2].set(self.t["air_reset_height_m"])
        incoming_velocity=launch_velocity.at[2].set(0.)
        vertical=(stage==SELF_AIR_STAGE)|(stage==BRIDGE_STAGE)
        incoming=jnp.where(vertical,target.at[2].set(self.t["air_reset_height_m"]),incoming)
        incoming_velocity=jnp.where(vertical,jnp.zeros(3),incoming_velocity)
        reset_model=self.model
        if self.sim2real_enabled:
            base_key=jax.random.fold_in(jax.random.PRNGKey(int(self.settings.get("seed",20261130))^0x5245414C),lane) if key is None else key
            dr_key,init_noise_key,next_dr_rng=jax.random.split(base_key,3)
            u=jax.random.uniform(dr_key,(40,),dtype=jnp.float32)
            active_w=jnp.clip(jnp.asarray(self.t.get("sim2real_warm_w",0.) if warm_w is None else warm_w,dtype=jnp.float32),0.,1.)
            active_s=jnp.clip(jnp.asarray(self.t.get("sim2real_dr_scale",0.) if dr_scale is None else dr_scale,dtype=jnp.float32),0.,1.)
            bucket=lane%20
            dec07_asym=bool(self.t.get("sim2real_real_twin_asymmetric_cor",False))
            fric_dr=bool(self.t.get("sim2real_friction_dr_enabled",False))
            pareto_buckets=bool(self.t.get("sim2real_pareto_buckets",False))
            indep_tilt_bucket=jnp.asarray(False)
            if pareto_buckets:
                # 20-bucket Pareto mixture (Dec-8 v3):
                # 0..2 (15%): Clean nominal anchor | 3..5 (15%): Clean High-COR (S11) | 6..7 (10%): Dec-3 High-COR RealTwin (S12)
                # 8..11 (20%): Dec-7/8 RealTwin (grip+asymCOR+mount-tilt+drag+switchLag+edgeCOR+shortPass)
                # 12..13 (10%): Low-fric asym low-COR RealTwin (S13) | 14..15 (10%): Low-fric wide tilt (S10/S14b)
                # 16..19 (20%): General full DR + rubber grip (mild mount tilt, never double-counted)
                clean_anchor=bucket<3
                high_cor_clean=(bucket>=3)&(bucket<6)
                high_cor_twin=(bucket>=6)&(bucket<8)
                high_cor_low_fric=(bucket>=3)&(bucket<8)
                real_twin=(bucket>=8)&(bucket<12)
                low_fric_asym_twin=(bucket>=12)&(bucket<14)
                low_fric_asym=low_fric_asym_twin
                indep_tilt_bucket=(bucket>=14)&(bucket<16)
                low_fric_anchor=((bucket>=3)&(bucket<8))|((bucket>=12)&(bucket<16))
                env_twin=real_twin|high_cor_twin|low_fric_asym_twin
            elif dec07_asym or fric_dr:
                real_twin=bucket<4
                clean_anchor=(bucket>=4)&(bucket<6)
                high_cor_clean=(bucket==6)
                high_cor_twin=(bucket==9)
                high_cor_low_fric=(bucket>=6)&(bucket<10)
                low_fric_asym_twin=(bucket==10)
                low_fric_asym=(bucket>=10)&(bucket<12)
                low_fric_anchor=(bucket>=6)&(bucket<13)
                env_twin=real_twin|high_cor_twin|low_fric_asym_twin
            else:
                real_twin=bucket<3
                clean_anchor=(bucket>=3)&(bucket<6)
                high_cor_clean=jnp.asarray(False)
                high_cor_twin=jnp.asarray(False)
                high_cor_low_fric=jnp.asarray(False)
                low_fric_asym_twin=jnp.asarray(False)
                low_fric_asym=jnp.asarray(False)
                low_fric_anchor=jnp.asarray(False)
                env_twin=real_twin
            ep_s=jnp.where(clean_anchor,jnp.asarray(0.,dtype=jnp.float32),active_s)
            # Clean high-COR anchor keeps only high restitution damping (zero gravity/bias/lag/tilt)
            # so S11_HighCOR_067 receives direct low-variance gradient alongside S12_Dec03 DR.
            pert_s=jnp.where(high_cor_clean,jnp.asarray(0.,dtype=jnp.float32),ep_s)
            other_w=jnp.where(u[0]<.85,active_w,active_w*(.85+.15*u[1]))
            lane_w=jnp.where(env_twin|clean_anchor|high_cor_clean,active_w,other_w)
            spawn_xy=(u[2:4]*2.-1.)*float(self.t.get("sim2real_ball_spawn_xy_jitter_m",.006))*pert_s
            placed=placed.at[:2].add(spawn_xy)
            # Gravity / calibration tilt (omnidirectional + Dec-2026 RealTwin +X/+Y envelope).
            max_g=float(self.t.get("sim2real_max_horizontal_gravity_m_s2",.22))*pert_s
            twin_gx=(-0.02+u[4]*.20)*pert_s if dec07_asym else (-0.04+u[4]*.20)*pert_s
            twin_gy=(.06+u[5]*.40)*pert_s if dec07_asym else (.04+u[5]*.24)*pert_s
            twin_gz=-self.p["gravity"]+((-9.76+u[6]*.16)-(-self.p["gravity"]))*pert_s
            ang=jnp.where(u[7]<.40,u[4]*math.pi,(u[4]*2.-1.)*math.pi)
            mag=max_g*jnp.sqrt(u[5])
            gen_gx=mag*jnp.cos(ang); gen_gy=mag*jnp.sin(ang)
            gen_gz=-self.p["gravity"]+((-9.85+u[6]*.25)-(-self.p["gravity"]))*pert_s
            dr_gravity=jnp.stack([jnp.where(env_twin,twin_gx,gen_gx),
                                  jnp.where(env_twin,twin_gy,gen_gy),
                                  jnp.where(env_twin,twin_gz,gen_gz)]).astype(jnp.float32)
            # Independent right/left contact restitution damping (ordered [right, left] via self.pair_ids).
            nom_d=float(self.p["pair_solref"][1])
            d_lo,d_hi=map(float,self.t.get("sim2real_contact_damp_range",[0.21,0.36]))
            gen_d=d_lo+u[8:10]*(d_hi-d_lo)
            if dec07_asym:
                rt_r_lo,rt_r_hi=map(float,self.t.get("sim2real_real_twin_right_damp_range",[0.23,0.30]))
                rt_l_lo,rt_l_hi=map(float,self.t.get("sim2real_real_twin_left_damp_range",[0.20,0.26]))
                twin_d_rw=jnp.stack([rt_r_lo+u[8]*(rt_r_hi-rt_r_lo),rt_l_lo+u[9]*(rt_l_hi-rt_l_lo)])
                if bool(self.t.get("sim2real_real_twin_bidirectional_asym",False)):
                    # 50% Dec-31 polarity (Right bouncy / Left weak) + 50% Dec-7 polarity (Right weak / Left bouncy).
                    twin_d_lw=jnp.stack([rt_l_lo+u[8]*(rt_l_hi-rt_l_lo),rt_r_lo+u[9]*(rt_r_hi-rt_r_lo)])
                    twin_d=jnp.where(u[7]<.5,twin_d_lw,twin_d_rw)
                else:
                    twin_d=twin_d_rw
                # Dedicated high-COR anchor [d_lo, min(0.175, d_hi)] covers S11_HighCOR_067 & S12_Dec03.
                hc_hi=min(0.175,d_hi)
                hc_d=d_lo+u[8:10]*max(hc_hi-d_lo,1e-4)
                target_d=jnp.where(real_twin|low_fric_asym,twin_d,jnp.where(high_cor_low_fric,hc_d,gen_d))
            else:
                target_d=gen_d
            dr_contact_damp=(nom_d+ep_s*(target_d-nom_d)).astype(jnp.float32)
            # Tangential rubber grip DR (pair_friction[:, :2] & pair_solreffriction, ordered [right, left]).
            if fric_dr:
                f_lo,f_hi=map(float,self.t.get("sim2real_pair_friction_range",[0.25,0.70]))
                t_lo,t_hi=map(float,self.t.get("sim2real_pair_solreffriction_time_range",[0.001,0.004]))
                gen_mu=f_lo+u[22:24]*(f_hi-f_lo)
                gen_tau=t_lo+u[24:26]*(t_hi-t_lo)
                rt_mu_base=0.35+u[22]*0.30
                rt_mu=jnp.clip(rt_mu_base+(u[26:28]*2.-1.)*0.05,f_lo,f_hi)
                rt_tau_base=0.0012+u[24]*0.0023
                rt_tau=jnp.clip(rt_tau_base+(u[28:30]*2.-1.)*0.0004,t_lo,t_hi)
                target_mu=jnp.where(real_twin,rt_mu,gen_mu)
                target_tau=jnp.where(real_twin,rt_tau,gen_tau)
                use_grip=(ep_s>0.)&(~low_fric_anchor)
                grip_fric=self.base_pair_friction+ep_s*(jnp.repeat(target_mu[:,None],2,axis=1)-self.base_pair_friction)
                # Interpolate timeconst log-linearly from MuJoCo default 20 ms while keeping dampratio=1.0.
                tau_ramped=0.020*jnp.power(jnp.maximum(target_tau,1e-4)/0.020,ep_s)
                grip_solref=jnp.stack([tau_ramped,jnp.ones((2,),dtype=jnp.float32)],axis=-1)
                dr_pair_friction=jnp.where(use_grip,grip_fric,self.base_pair_friction).astype(jnp.float32)
                dr_pair_solreffriction=jnp.where(use_grip,grip_solref,self.base_pair_solreffriction).astype(jnp.float32)
            else:
                dr_pair_friction=self.base_pair_friction
                dr_pair_solreffriction=self.base_pair_solreffriction
            # Static mocap XYZ bias.
            bxy=float(self.t.get("sim2real_ball_bias_xy_m",.004))
            bz_lo,bz_hi=map(float,self.t.get("sim2real_ball_bias_z_range_m",[-.016,.004]))
            bx=(u[10]*2.-1.)*bxy*pert_s
            by=(u[11]*2.-1.)*bxy*pert_s
            bz=jnp.where(env_twin,(-0.015+u[12]*0.008),bz_lo+u[12]*(bz_hi-bz_lo))*pert_s
            dr_ball_bias=jnp.stack([bx,by,bz]).astype(jnp.float32)
            # Hidden mocap latency (0..max_lag policy steps = 0..20 ms).
            max_lag=int(self.t.get("sim2real_max_hidden_lag_steps",4))
            p_lag=u[13]
            twin_lag=jnp.where(p_lag<.25,1.,jnp.where(p_lag<.75,2.,3.))
            gen_lag=jnp.where(p_lag<.15,0.,jnp.where(p_lag<.35,1.,jnp.where(p_lag<.65,2.,jnp.where(p_lag<.90,3.,4.))))
            dr_lag_steps=jnp.clip(jnp.rint(jnp.where(env_twin,twin_lag,gen_lag)*pert_s).astype(jnp.int32),0,max_lag)
            # Per-90Hz-frame mocap jitter std.
            dr_noise_std=(jnp.asarray(self.t.get("sim2real_mocap_noise_std_m",[.0006,.0006,.0008]),dtype=jnp.float32)*pert_s)
            # Independent right/left RMP kp & kd gain multipliers (supports asymmetric low-kp / high-kd real lag DR).
            kp_rng=self.t.get("sim2real_rmp_kp_range",[0.0,0.0])
            kd_rng=self.t.get("sim2real_rmp_kd_range",[0.0,0.0])
            if len(kp_rng)==2 and float(kp_rng[1])>float(kp_rng[0])>0.0:
                kp_lo,kp_hi=float(kp_rng[0]),float(kp_rng[1])
                dr_rmp_kp_mult=(1.+pert_s*((kp_lo+u[14:16]*(kp_hi-kp_lo))-1.))[:,None].astype(jnp.float32)
            else:
                kp_h=float(self.t.get("sim2real_rmp_kp_half_range",.10))*pert_s
                dr_rmp_kp_mult=(1.+(u[14:16]*2.-1.)*kp_h)[:,None].astype(jnp.float32)
            if len(kd_rng)==2 and float(kd_rng[1])>float(kd_rng[0])>0.0:
                kd_lo,kd_hi=float(kd_rng[0]),float(kd_rng[1])
                dr_rmp_kd_mult=(1.+pert_s*((kd_lo+u[16:18]*(kd_hi-kd_lo))-1.))[:,None].astype(jnp.float32)
            else:
                kd_h=float(self.t.get("sim2real_rmp_kd_half_range",.10))*pert_s
                dr_rmp_kd_mult=(1.+(u[16:18]*2.-1.)*kd_h)[:,None].astype(jnp.float32)
            # Independent physical paddle mount / wrist-zero normal tilt (controller FK stays nominal).
            max_tilt_deg=float(self.t.get("sim2real_racket_tilt_max_deg",0.))
            max_tilt_rad=math.radians(max_tilt_deg)*pert_s
            r_ang=(u[18]*2.-1.)*math.pi; r_mag=max_tilt_rad*jnp.sqrt(u[19])
            l_ang=(u[20]*2.-1.)*math.pi; l_mag=max_tilt_rad*jnp.sqrt(u[21])
            if dec07_asym and max_tilt_deg>0.:
                inw_lo,inw_hi=map(float,self.t.get("sim2real_real_twin_inward_tilt_deg_range",[1.2,3.8]))
                ty_max_deg=float(self.t.get("sim2real_real_twin_tilt_y_max_deg",1.5))
                inw_lo_r,inw_hi_r,max_t_r=math.radians(inw_lo),math.radians(inw_hi),math.radians(max_tilt_deg)
                twin_r_tx=-jnp.clip(inw_lo_r+u[18]*(inw_hi_r-inw_lo_r),-max_t_r,max_t_r)*pert_s
                twin_l_tx=+jnp.clip(inw_lo_r+u[20]*(inw_hi_r-inw_lo_r),-max_t_r,max_t_r)*pert_s
                twin_r_ty=(u[19]*2.-1.)*math.radians(min(ty_max_deg,max_tilt_deg))*pert_s
                twin_l_ty=(u[21]*2.-1.)*math.radians(min(ty_max_deg,max_tilt_deg))*pert_s
                hc_r_tx=-math.radians(min(2.2,max_tilt_deg))*(0.2+0.8*u[18])*pert_s
                hc_r_ty=math.radians(min(1.4,max_tilt_deg))*(-0.8+1.2*u[19])*pert_s
                if pareto_buckets:
                    # On rubber-grip general lanes, keep paddle tilt to real mount tolerance (<=1.5 deg)
                    # to avoid double-counting tangential friction + large geometric tilt.
                    grip_tilt_s=jnp.where(indep_tilt_bucket,1.,min(1.5/max(max_tilt_deg,1e-4),1.))
                    gen_tx_r=r_mag*grip_tilt_s*jnp.cos(r_ang)
                    gen_ty_r=r_mag*grip_tilt_s*jnp.sin(r_ang)
                    gen_tx_l=l_mag*grip_tilt_s*jnp.cos(l_ang)
                    gen_ty_l=l_mag*grip_tilt_s*jnp.sin(l_ang)
                else:
                    gen_tx_r=r_mag*jnp.cos(r_ang); gen_ty_r=r_mag*jnp.sin(r_ang)
                    gen_tx_l=l_mag*jnp.cos(l_ang); gen_ty_l=l_mag*jnp.sin(l_ang)
                tx_r=jnp.where(real_twin,twin_r_tx,jnp.where(high_cor_twin,hc_r_tx,jnp.where(low_fric_asym_twin,0.,gen_tx_r)))
                ty_r=jnp.where(real_twin,twin_r_ty,jnp.where(high_cor_twin,hc_r_ty,jnp.where(low_fric_asym_twin,0.,gen_ty_r)))
                tx_l=jnp.where(real_twin,twin_l_tx,jnp.where(high_cor_twin|low_fric_asym_twin,0.,gen_tx_l))
                ty_l=jnp.where(real_twin,twin_l_ty,jnp.where(high_cor_twin|low_fric_asym_twin,0.,gen_ty_l))
            else:
                twin_r_tx=-(0.25+0.75*u[18])*max_tilt_rad
                twin_r_ty=(-0.75+1.00*u[19])*max_tilt_rad
                tx_r=jnp.where(real_twin,twin_r_tx,r_mag*jnp.cos(r_ang))
                ty_r=jnp.where(real_twin,twin_r_ty,r_mag*jnp.sin(r_ang))
                tx_l=l_mag*jnp.cos(l_ang); ty_l=l_mag*jnp.sin(l_ang)
            dr_racket_quats=jnp.stack([
                _world_tilt_geom_quat(self.base_racket_quats[0],self.prepared_racket_mats[0],tx_r,ty_r),
                _world_tilt_geom_quat(self.base_racket_quats[1],self.prepared_racket_mats[1],tx_l,ty_l),
            ],axis=0)
            if dec07_asym and max_tilt_deg>2.5:
                # Real robot Phase-0 flat hits have small mount tilt (-0.6..-0.9 deg);
                # full [-3.8,-1.2] / [+1.2,+3.8] deg models Phase-1 oblique rubber shear.
                st_cap=math.radians(2.5)*pert_s
                st_r_norm=jnp.sqrt(tx_r**2+ty_r**2+1e-12)
                st_l_norm=jnp.sqrt(tx_l**2+ty_l**2+1e-12)
                st_r_s=jnp.minimum(1.,st_cap/st_r_norm)
                st_l_s=jnp.minimum(1.,st_cap/st_l_norm)
                dr_startup_racket_quats=jnp.stack([
                    _world_tilt_geom_quat(self.base_racket_quats[0],self.prepared_racket_mats[0],tx_r*st_r_s,ty_r*st_r_s),
                    _world_tilt_geom_quat(self.base_racket_quats[1],self.prepared_racket_mats[1],tx_l*st_l_s,ty_l*st_l_s),
                ],axis=0)
            else:
                dr_startup_racket_quats=dr_racket_quats
            # Quadratic aerodynamic drag, edge COR collapse, next_arm switch delay, and short-pass recovery DR.
            ad_lo,ad_hi=map(float,self.t.get("sim2real_air_drag_range",[0.0,0.0]))
            rt_ad=jnp.clip(0.10+u[30]*0.05,ad_lo,ad_hi) if ad_hi>0. else jnp.asarray(0.,dtype=jnp.float32)
            gen_ad=ad_lo+u[30]*(ad_hi-ad_lo)
            dr_air_drag=(jnp.where(real_twin,rt_ad,jnp.where(high_cor_low_fric,0.,gen_ad))*pert_s).astype(jnp.float32)
            ed_lo,ed_hi=map(float,self.t.get("sim2real_edge_cor_drop_range",[0.0,0.0]))
            dr_edge_cor_drop=(jnp.where(high_cor_clean,0.,ed_lo+u[32]*(ed_hi-ed_lo))*pert_s).astype(jnp.float32)
            max_sw_lag=int(self.t.get("sim2real_max_switch_lag_steps",0))
            if max_sw_lag>0:
                rt_sw=3.+u[31]*3.  # 15..30 ms
                gen_sw=u[31]*float(max_sw_lag)
                hc_sw=u[31]*min(4.,float(max_sw_lag))
                dr_switch_lag_steps=jnp.clip(jnp.rint(jnp.where(real_twin,rt_sw,jnp.where(high_cor_twin,hc_sw,gen_sw))*pert_s).astype(jnp.int32),0,max_sw_lag)
            else:
                dr_switch_lag_steps=jnp.asarray(0,dtype=jnp.int32)
            sp_prob=float(self.t.get("sim2real_short_pass_prob",0.0))
            dr_short_pass_prob=(jnp.where(clean_anchor|high_cor_clean,0.,sp_prob*pert_s)).astype(jnp.float32)
            dr_active=ep_s>0.
            init_racket_quats=jnp.where(self_practice,dr_startup_racket_quats,dr_racket_quats)
            reset_model=self.model.replace(opt=self.model.opt.replace(gravity=dr_gravity),
                                           pair_solref=self.model.pair_solref.at[self.pair_ids,1].set(dr_contact_damp),
                                           pair_friction=self.model.pair_friction.at[self.pair_ids,:2].set(dr_pair_friction),
                                           pair_solreffriction=self.model.pair_solreffriction.at[self.pair_ids,:].set(dr_pair_solreffriction),
                                           geom_quat=self.model.geom_quat.at[self.rackets].set(init_racket_quats))
        ball=jnp.where(autonomous,placed,incoming)
        init_vel=jnp.where(autonomous,jnp.zeros(3),incoming_velocity)
        init_omega=jnp.zeros(3,dtype=jnp.float32)
        ep_is_toss=jnp.asarray(False)
        ep_is_mocap=jnp.asarray(False)
        dr_wind_xyz=jnp.zeros(3,dtype=jnp.float32)
        active_cam_s=jnp.clip(jnp.asarray(self.t.get("sim2real_cam_scale",0.) if cam_scale is None else cam_scale,dtype=jnp.float32),0.,1.5)
        active_wind_max=jnp.maximum(jnp.asarray(self.t.get("sim2real_wind_max_m_s",0.) if wind_max is None else wind_max,dtype=jnp.float32),0.)
        active_toss_prob=jnp.clip(jnp.asarray(self.t.get("sim2real_toss_prob",0.) if toss_prob is None else toss_prob,dtype=jnp.float32),0.,1.)
        active_toss_scale=jnp.clip(jnp.asarray(self.t.get("sim2real_toss_scale",0.) if toss_scale is None else toss_scale,dtype=jnp.float32),0.,1.)
        if self.sim2real_enabled:
            # 20% Low-Noise Mocap/Clean anchor (bucket 0..3), 45% 90Hz D455 (4..12), 35% 60Hz D455 (13..19) when mix60!
            ep_is_mocap=(bucket<4)
            if self.sim2real_mix_60hz_enabled:
                lane_obs_hz=jnp.where(bucket>=13,jnp.float32(60.0),jnp.float32(self.t["observation_hz"]))
                is_stress=(bucket==11)|(bucket==12)|(bucket==19)
                cam_tier_mult=jnp.where(ep_is_mocap,0.0,jnp.where(is_stress,1.25,1.0)).astype(jnp.float32)
            else:
                lane_obs_hz=jnp.float32(self.t["observation_hz"])
                cam_tier_mult=jnp.where(ep_is_mocap,0.0,jnp.where(bucket>=17,1.25,1.0)).astype(jnp.float32)
            lane_cam_scale=active_cam_s*cam_tier_mult
            if self.sim2real_wind_enabled:
                wk=jax.random.fold_in(dr_key,2026122510)
                wu=jax.random.uniform(wk,(4,),dtype=jnp.float32)
                wind_on=(~clean_anchor)&(wu[0]<0.85)&(active_wind_max>0.)
                w_spd=active_wind_max*jnp.sqrt(wu[1])
                w_ang=(wu[2]*2.-1.)*math.pi
                dr_wind_xyz=jnp.where(wind_on,jnp.stack([w_spd*jnp.cos(w_ang),w_spd*jnp.sin(w_ang),jnp.float32(0.)]),jnp.zeros(3,dtype=jnp.float32))
                # Ensure realistic 4.0 g pingpong drag coefficient whenever wind is active
                dr_air_drag=jnp.where(wind_on,jnp.maximum(dr_air_drag,jnp.float32(0.095)),dr_air_drag)
            if self.sim2real_human_toss_enabled:
                tk=jax.random.fold_in(dr_key,2026122520)
                tk_sel,tk_sample=jax.random.split(tk)
                # Permanent lane-indexed slot orthogonal to sensor bucket (lane % 20) prevents
                # Markov-chain lane trapping when failing tosses reset faster than 14s placed lanes!
                toss_slot=((lane//20)%20).astype(jnp.float32)/20.0
                do_auto_toss=autonomous&(toss_slot<active_toss_prob)
                do_air_toss=is_air_pass_stage(stage)&(toss_slot<0.35*active_toss_prob)
                ep_is_toss=do_auto_toss|do_air_toss
                toss_target=jnp.where(do_auto_toss,self.nominal[0],self.nominal[receiver])
                t_pos,t_vel,t_omg,_=sample_human_toss_jax(
                    tk_sample,toss_target,active_toss_scale,
                    contact_z_offset_m=float(self.p["ball_radius"]+self.p["racket_half_thickness"]),
                    gravity_m_s2=float(self.p["gravity"]),
                )
                ball=jnp.where(ep_is_toss,t_pos,ball)
                init_vel=jnp.where(ep_is_toss,t_vel,init_vel)
                init_omega=jnp.where(ep_is_toss,t_omg,init_omega)
        qpos=qpos.at[self.ball_q:self.ball_q+3].set(ball)
        qpos=qpos.at[self.ball_q+3:self.ball_q+7].set(jnp.array([1.,0.,0.,0.]))
        velocity=self.template.qvel.at[self.ball_dq:self.ball_dq+3].set(init_vel).at[self.ball_dq+3:self.ball_dq+6].set(init_omega)
        d=mjx.forward(reset_model,self.template.replace(qpos=qpos,qvel=velocity,ctrl=self.template.ctrl.at[self.aids].set(prepare.ravel())))
        zero=jnp.asarray(0.,dtype=jnp.float32); no=jnp.asarray(False)
        activation=jnp.asarray(0,jnp.int32)
        if stagger:
            activation=self.initial_activation_steps(lane,stage,self.settings['n_envs'])
        rmp_state=init_joint_rmp_state(prepare,target_filter_length=self.params.target_filter_length,
                                       output_filter_length=self.params.output_filter_length)
        d455_cam_state=None
        init_age_hist=jnp.zeros(8,dtype=jnp.float32)
        if self.sim2real_enabled:
            cov=lane_w*self.p_warm+(1.-lane_w)*self.p_cold
            cov=jnp.broadcast_to(cov[None,None,:,:],rmp_state.target_covariance.shape)
            ticks=jnp.where(lane_w>0.,jnp.full(rmp_state.ticks_since_target_update.shape,2,dtype=jnp.int32),
                            rmp_state.ticks_since_target_update)
            rmp_state=rmp_state._replace(target_covariance=cov,ticks_since_target_update=ticks)
            if self.d455_camera_enabled:
                k_cam_init,k_cam_hist=jax.random.split(init_noise_key)
                if self.sim2real_mix_40deg_frac>0.0:
                    slot40=((lane//jnp.int32(4))%jnp.int32(20))
                    n40=max(1,min(20,int(round(20.0*self.sim2real_mix_40deg_frac))))
                    use_40=(slot40<jnp.int32(n40))&(lane_cam_scale>0.0)
                    t_cam_lane=jnp.where(use_40,self.d455_T_world_ir1_40deg,self.d455_T_world_ir1)
                else:
                    t_cam_lane=self.d455_T_world_ir1
                d455_cam_state=init_camera_state_jax(
                    k_cam_init,ball,init_vel,t_cam_lane,self.d455_cam_cfg,lane_cam_scale,
                    obs_hz_override=lane_obs_hz,
                )
                init_obs_ball=d455_cam_state.last_valid_pos
                bp_hist,bp_ages=build_backprop_obs_history_jax(
                    k_cam_hist,d455_cam_state,ball,init_vel,8,self.d455_cam_cfg
                )
                ball_hist=bp_hist
                init_age_hist=jnp.where(
                    jnp.sum(init_vel*init_vel)>1e-4,
                    bp_ages,
                    jnp.zeros(8,dtype=jnp.float32).at[0].set(d455_cam_state.last_valid_age_s),
                )
                dr_ring=bp_hist[:5]
            else:
                init_obs_ball=ball+dr_ball_bias+dr_noise_std*jax.random.normal(init_noise_key,(3,),dtype=jnp.float32)
                ball_hist=jnp.broadcast_to(init_obs_ball,(8,3))
                dr_ring=jnp.broadcast_to(init_obs_ball,(5,3))
        else:
            ball_hist=jnp.broadcast_to(ball,(8,3))
        ball_tracker=None
        if self.sim2real_enabled and self.sim2real_ball_tracker_enabled:
            ball_tracker=init_ball_tracker_jax(ball_hist,init_age_hist)
            ball_hist=build_tracked_init_history_jax(ball_tracker,n_ticks=8,dt_ctrl=self.dt)
            init_age_hist=jnp.zeros(8,dtype=jnp.float32)
        init_flight_active=jnp.where(ep_is_toss&autonomous,jnp.asarray(True),no)
        init_launched=jnp.where(ep_is_toss&autonomous,jnp.asarray(True),no)
        init_flight_id=jnp.where(ep_is_toss&autonomous,jnp.asarray(1,jnp.int32),jnp.asarray(0,jnp.int32))
        s=TaskState(d,rmp_state,prepare,
                   jnp.broadcast_to(prepare,(self.ring_length,2,7)),jnp.asarray(0,jnp.int32),
                   ball_hist,init_age_hist,zero,jnp.asarray(True),jnp.zeros(14),
                   zero,jnp.where(self_practice,0,1),receiver,init_flight_active,jnp.asarray(-1),receiver,jnp.asarray(0),
                   zero,ball[2],zero,self.kernel(stage),no,jnp.zeros(5),jnp.zeros(5),jnp.zeros(5),
                   jnp.asarray(0,jnp.int32),zero,zero,no,zero,jnp.zeros(2,dtype=bool),jnp.zeros(2),
                   init_launched,jnp.asarray(0,jnp.int32),zero,zero,init_flight_id,lane,
                   jnp.asarray(stage,jnp.int32),jnp.rint(jnp.asarray(self.settings["curriculum"]["durations_s"])[stage]/self.p["dt"]).astype(jnp.int32),zero,activation,zero,
                   jnp.broadcast_to(prepare,(CRITIC_REFERENCE_HISTORY_STEPS,2,7)),zero,zero,
                   d.site_xmat[self.sites[receiver],:,2],d.site_xpos[self.sites[receiver]],zero)
        s=s._replace(elapsed_ticks=jnp.asarray(0,jnp.int32),flight_ticks=jnp.asarray(0,jnp.int32),
                     stable_time_ticks=jnp.asarray(0,jnp.int32),pass_start_ticks=jnp.asarray(0,jnp.int32),
                     last_hit_ticks=jnp.asarray(0,jnp.int32),refresh_phase=jnp.asarray(0,jnp.int32),
                     vel_delay_ring=jnp.zeros((self.ring_length,2,7),dtype=jnp.float32),
                     dr_vff_scale=jnp.clip(jnp.asarray(1. if vff_scale is None else vff_scale,dtype=jnp.float32),0.,1.),
                     d455_cam_state=d455_cam_state,dr_wind_xyz=dr_wind_xyz,
                     dr_cam_scale=active_cam_s,dr_wind_max=active_wind_max,
                     dr_toss_prob=active_toss_prob,dr_toss_scale=active_toss_scale,
                     ep_is_toss=ep_is_toss,ep_is_mocap=ep_is_mocap,ball_tracker=ball_tracker)
        if self.sim2real_enabled:
            s=s._replace(dr_rng=next_dr_rng,dr_gravity=dr_gravity,dr_contact_damp=dr_contact_damp,
                         dr_ball_bias=dr_ball_bias,dr_noise_std=dr_noise_std,dr_lag_steps=dr_lag_steps,
                         dr_rmp_kp_mult=dr_rmp_kp_mult,dr_rmp_kd_mult=dr_rmp_kd_mult,dr_ball_ring=dr_ring,
                         dr_warm_w=active_w,dr_scale=active_s,dr_active=dr_active,
                         dr_racket_quats=dr_racket_quats,dr_startup_racket_quats=dr_startup_racket_quats,
                         dr_pair_friction=dr_pair_friction,dr_pair_solreffriction=dr_pair_solreffriction,
                         dr_air_drag=dr_air_drag,dr_edge_cor_drop=dr_edge_cor_drop,
                         dr_switch_lag_steps=dr_switch_lag_steps,
                         dr_next_arm_ring=jnp.full((8,),receiver,dtype=jnp.int32),
                         dr_short_pass_prob=dr_short_pass_prob,flight_short_perturbed=no)
        else:
            s=s._replace(dr_racket_quats=self.base_racket_quats,
                         dr_startup_racket_quats=self.base_racket_quats,
                         dr_pair_friction=self.base_pair_friction,
                         dr_pair_solreffriction=self.base_pair_solreffriction,
                         dr_air_drag=zero,dr_edge_cor_drop=zero,
                         dr_switch_lag_steps=jnp.asarray(0,dtype=jnp.int32),
                         dr_next_arm_ring=jnp.full((8,),receiver,dtype=jnp.int32),
                         dr_short_pass_prob=zero,flight_short_perturbed=no)
        return s._replace(phi=self.potential(s,stage))

    def potential(self,s,stage):
        ball,vel=self.ball(s)
        target=self_apex_target(jnp.asarray(1),stage,self.t)
        # Stable-window quality always retains the global target. Only the
        # bounded initial lift potential follows the launch ramp.
        return potential(s,s.data.site_xpos[self.sites],self.nominal,ball,vel,self.kernel(stage),self.t,self.p,
                         launch_apex=target,ready_targets=self.region_reference(s))

    def region_reference(self,s):
        """Use one nominal ball target across tilted-face position rewards."""
        if self.r.get('passing_region_reference','site')=='ball_contact':
            normal=s.data.site_xmat[self.sites,:,2]
            target=waiting_racket_site_target(self.nominal,normal,self.p)
            return jnp.where(s.phase==1,target,self.nominal)
        return self.nominal

    def observe(self,s):
        d=s.data
        physical_q=d.qpos[self.qids].reshape(2,7)
        obs_arm=s.dr_next_arm_ring[s.dr_switch_lag_steps] if self.sim2real_enabled else s.next_arm
        q=joint_frame(physical_q,obs_arm,self.mirror_signs)
        dq=joint_frame(d.qvel[self.dqids].reshape(2,7),obs_arm,self.mirror_signs)/self.vmax
        error=joint_frame(s.qref-physical_q,obs_arm,self.mirror_signs)/self.t["observation_reference_scale_rad"]
        previous=joint_frame(s.previous_action.reshape(2,7),obs_arm,self.mirror_signs)
        nominal=position_frame(self.nominal,obs_arm,swap_arms=True)
        origin=jnp.mean(nominal,axis=0)
        sites=position_frame(d.site_xpos[self.sites],obs_arm,swap_arms=True)
        rotations=rotation_frame(d.site_xmat[self.sites],obs_arm,self.racket_axis_signs)
        poses=jnp.concatenate([(sites-nominal)/self.position_scale,rotations[:,:,:2].reshape(2,6)],axis=-1).ravel()
        history=(position_frame(s.ball_history,obs_arm)-origin)/self.position_scale
        targets=(nominal[:,:2]-origin[:2])/self.position_scale[:2]
        obs=jnp.concatenate([(q-self.prepare).ravel(),dq.ravel(),error.ravel(),previous.ravel(),history.ravel(),poses,
                jnp.clip(s.age_history/self.t["observation_age_scale_s"],0,1),targets.ravel(),
                jnp.atleast_1d(s.observed.astype(jnp.float32)),jax.nn.one_hot(obs_arm,2),jnp.atleast_1d(s.phase.astype(jnp.float32))])
        _,v=self.ball(s)
        v=position_frame(v,s.next_arm)
        clocks=jnp.array([s.elapsed,s.elapsed-s.pass_start,s.elapsed-s.last_hit,s.flight_age])
        clocks=jnp.clip(clocks/jnp.asarray(self.t["critic_clock_scale_s"]),0.,1.)
        # A value horizon of about ten seconds needs a resolved time-to-go near
        # a long episode's end, rather than a tiny change in total elapsed time.
        passing_ticks=jnp.where(s.pass_started,s.elapsed_ticks-s.pass_start_ticks,0)
        remaining_ticks=jnp.where(s.phase==0,
            round(self.t["startup_timeout_s"]/self.p["dt"])-s.elapsed_ticks,s.goal_ticks-passing_ticks)
        holding=(s.phase==0)&(self.preparation_hold_ticks(s.stage)>0)&(s.stable_time_ticks>0)
        remaining_ticks=jnp.where(holding,
            self.preparation_hold_ticks(s.stage)-(s.elapsed_ticks-s.stable_time_ticks),remaining_ticks)
        # The hold starts at a variable first-stable time. Clipping all of its
        # first ten seconds to one hides the actual termination horizon.
        remaining_scale=jnp.where(holding,jnp.maximum(self.t['critic_remaining_scale_s'],
            self.preparation_hold_ticks(s.stage)*self.p['dt']),self.t['critic_remaining_scale_s'])
        remaining=jnp.clip(remaining_ticks*self.p["dt"]/remaining_scale,0.,1.)
        clocks=clocks.at[0].set(jnp.where(s.stage>=6,remaining,clocks[0]))
        extra=jnp.concatenate([v,clocks,
                jax.nn.one_hot(jnp.where(s.next_arm==1,1-s.flight_receiver,s.flight_receiver),2),
                jax.nn.one_hot(jnp.where(s.next_arm==1,1-s.flight_sender,s.flight_sender),2),
                jnp.array([s.flight_active,s.flight_height/self.t["apex_target_m"],s.stable_count/self.t["stable_hits"],
                           jnp.mean(s.stable_ecc)/self.p["racket_radius"],s.launched]),jnp.where(s.next_arm==1,s.contact[::-1],s.contact)])
        base=jnp.concatenate([obs,extra,jnp.atleast_1d(s.first_launch_height/self.t["apex_target_m"])])
        assert base.shape==(CRITIC_BASE_DIM,)
        critic=jnp.concatenate([base,execution_context(self,s,physical_q,origin)])
        assert obs.shape==(OBS_DIM,) and critic.shape==(CRITIC_DIM,)
        return obs,critic

    def _events(self,s,previous_ball,previous_velocity,stage,short_u=None):
        """Settle arrival once; freeze outgoing-flight rules at actual release."""
        d=s.data;ball,v=self.ball(s)
        contact=d.contact
        pair_contact=(contact.dist<0)&((contact.geom1==self.ids["ball"])|(contact.geom2==self.ids["ball"]))
        masks=(contact.geom1[:,None]==self.rackets[None,:])|(contact.geom2[:,None]==self.rackets[None,:])
        touching=jnp.any(pair_contact[:,None]&masks,axis=0)
        # Hysteresis prevents numerical re-contact during one continuous strike.
        sites=d.site_xpos[self.sites];rackets=d.geom_xpos[self.rackets];R=d.site_xmat[self.sites]
        local=jnp.einsum("gji,gj->gi",R,ball-rackets)
        projected_eccentric=jnp.sqrt(jnp.maximum(jnp.sum(local[:,:2]**2,axis=-1),1e-12))
        retained=retained_contact(local,s.contact,self.p,self.t)
        active=touching|retained
        enter=touching&~s.contact
        leave=s.contact&~active
        arm=jnp.argmax(enter.astype(jnp.int32))
        has_enter=jnp.any(enter)
        # Contact points from the native solver, expressed in the actual plane.
        offsets=contact.pos[:,None,:]-sites[None,:,:]
        normal=R[:,:,2]
        tangent=offsets-jnp.sum(offsets*normal[None,:,:],axis=-1)[...,None]*normal[None,:,:]
        ecc_all=jnp.linalg.norm(tangent,axis=-1)
        eccentric=jnp.min(jnp.where(pair_contact[:,None]&masks,ecc_all,jnp.inf),axis=0)
        eccentric=jnp.where(jnp.isfinite(eccentric),eccentric,jnp.linalg.norm(local[:,:2],axis=-1))
        initial_arrival=~s.flight_active&~s.launched&~s.pass_started
        completed_flight=s.flight_active&(s.flight_age>=self.t["minimum_flight_s"])
        legal_face=(jnp.sum(enter)==1)&~jnp.any(enter&(local[:,2]<0))
        valid_arrival=has_enter&legal_face&(arm==s.next_arm)&(initial_arrival|completed_flight)
        wrong=has_enter&~valid_arrival
        complete=valid_arrival&s.flight_active
        cross=complete&(s.flight_phase==1)&(s.flight_sender!=arm)
        self_hit=complete&(s.flight_phase==0)&(s.flight_sender==0)&(arm==0)
        reward,joint_credit,height_credit=settled_flight_reward(s.flight_height,s.flight_ecc,eccentric[arm],sites[arm],
            self.region_reference(s)[arm],s.flight_kernel,self.t["apex_target_m"],s.flight_age,
            jnp.where(cross,jnp.where(stage>=6,self.r["handoff_final_per_s"],self.r["handoff_per_s"]),0.),
            jnp.where(cross,self.r["handoff_height_per_s"],0.),self.r["height_guidance_min_sigma_m"])
        # Rim contacts can share almost the same native eccentricity. Use the
        # actual cap/solver-normal agreement to guide the existing height
        # credit toward face contact; native centering and event gates stay exact.
        contact_normal=contact.frame.reshape((-1,3,3))[:,0,:]
        face_alignment=jnp.clip(jnp.abs(jnp.einsum("ci,ai->ca",contact_normal,normal)),0.,1.)
        face_alignment=jnp.max(jnp.where(pair_contact[:,None]&masks,face_alignment,0.),axis=0)
        face_height=height_credit*face_alignment[arm]
        reward+=face_height-height_credit
        height_credit=face_height
        if self.r.get('final_handoff_reward','product')=='separable':
            actual=separable_handoff_reward(s.flight_height,s.flight_ecc,eccentric[arm],sites[arm],
                self.region_reference(s)[arm],s.flight_kernel,self.t['apex_target_m'],s.flight_age,
                self.r['handoff_final_per_s'],face_alignment[arm],self.p,self.r['final_handoff_quality_weights'],
                receiver_face_discount=bool(self.r.get('passing_receiver_face_discount',False)))
            # Precision air rehearsal and the full task can expose identical
            # actor/critic states. They must agree on passing rewards rather
            # than make one shared value function fit conflicting targets.
            replacement=jnp.where(cross&(stage>=6)&(stage!=BRIDGE_STAGE),actual,joint_credit)
            reward+=replacement-joint_credit
            joint_credit=replacement
        height_allowed=jnp.asarray(True)
        withheld_height_credit=jnp.asarray(0.)
        if self.r.get('handoff_apex_floor_enabled',False):
            # Keep real catch/alternation statistics truthful. Only the
            # positive arrival credit is withheld below the task's lower
            # apex bound; self juggling and its launch ramp stay separate.
            height_allowed=s.flight_height>=self.t['apex_band_m'][0]
            rejected=cross&~height_allowed
            withheld_height_credit=jnp.where(rejected,reward,0.)
            reward=jnp.where(rejected,0.,reward)
            joint_credit=jnp.where(rejected,0.,joint_credit)
            height_credit=jnp.where(rejected,0.,height_credit)
            m_direction=jax.nn.one_hot(jnp.maximum(s.flight_sender,0),2)
        handoff=jnp.where(cross,joint_credit,0.)
        self_target=self_apex_target(s.flight_id,stage,self.t)
        self_credit,center_credit,precision_credit=self_flight_reward(s.flight_height,s.flight_ecc,eccentric[arm],
            s.flight_kernel,self_target,s.flight_age,self.r["self_bounce_per_s"],
            self.r["self_center_scale_m"],self.r["self_quality_weights"])
        self_credit=jnp.where(self_hit,self_credit,0.)
        center_credit=jnp.where(self_hit,center_credit,0.)
        precision_credit=jnp.where(self_hit,precision_credit,0.)
        sustain=jnp.where(self_hit,self.r["self_sustain_per_s"]*s.flight_age,0.)
        self_height=jnp.where(self_hit,self.r["self_height_per_s"]*s.flight_age/
            (1+((s.flight_height-self_target)/self.r["self_height_scale_m"])**2),0.)
        reward+=self_credit+sustain+self_height
        m=empty_metrics()
        m['reward_height_floor_withheld']=-withheld_height_credit
        handoff_progress=bootstrap_handoff_progress_reward(s,stage,cross,self.r,self.t['handoff_timeout_s'],
            receiver_ecc=eccentric[arm])
        qualified_progress=jnp.where(height_allowed,handoff_progress,0.)
        m['reward_height_floor_withheld']-=handoff_progress-qualified_progress
        handoff_progress=qualified_progress
        reward+=handoff_progress
        m['reward_bootstrap_handoff_progress']=handoff_progress
        first_center=first_handoff_center_reward(s,stage,cross,eccentric[arm],self.r,
            self.t['handoff_timeout_s'])
        qualified_first_center=jnp.where(height_allowed,first_center,0.)
        m['reward_height_floor_withheld']-=first_center-qualified_first_center
        reward+=qualified_first_center
        m['reward_first_handoff_center']=qualified_first_center
        if self.r.get('handoff_apex_floor_enabled',False):
            m['height_floor_rejected_handoffs']=m_direction*rejected
        if self.r.get('passing_quiet_contact_bonus_per_s',0.)>0:
            linear,angular=racket_world_velocities(self,s)
            eligible=cross&(s.phase==1)
            quiet=passing_quiet_contact_bonus(linear[arm],angular[arm],s.flight_height,s.flight_ecc,
                eccentric[arm],face_alignment[arm],s.flight_age,eligible,self.r,
                apex_target_m=self.t['apex_target_m'],
                height_scale_m=self.r.get('passing_quiet_height_scale_m',.025),
                center_scale_m=s.flight_kernel[3],flight_limit_s=self.t['handoff_timeout_s'],
                exempt_horizontal=bool(self.r.get('passing_recovery_exempt_motion_cost',False))&s.flight_short_perturbed)
            qualified_quiet=jnp.where(height_allowed,quiet,0.)
            m['reward_height_floor_withheld']-=quiet-qualified_quiet
            quiet=qualified_quiet
            reward+=quiet
            m['reward_passing_quiet_contact']=quiet
            m['passing_contact_motion_count']=eligible.astype(jnp.float32)
            m['passing_contact_horizontal_velocity_squared_sum']=jnp.where(eligible,jnp.sum(linear[arm,:2]**2),0.)
            m['passing_contact_angular_velocity_squared_sum']=jnp.where(eligible,jnp.sum(angular[arm]**2),0.)
        if self.r.get('self_contact_center_excess_cost',0.)>0:
            # Do not hide a physical bad contact behind the later success or
            # failure mask. Contact entry/hysteresis settles it exactly once.
            effective_eccentric=eccentric[0]
            if self.r.get('self_contact_center_metric','native')=='native_projected':
                # The solver point stays on the rim while the sphere center
                # approaches from outside. Its actual plane projection keeps
                # that recovery signal without changing native quality gates.
                effective_eccentric=jnp.maximum(effective_eccentric,projected_eccentric[0])
            center_cost=self_contact_center_excess_cost(effective_eccentric,
                self.r['self_contact_center_excess_cost'],self.r['self_contact_center_excess_radius_m'],
                self.r['self_contact_center_excess_scale_m'])
            if self.r.get('self_contact_center_clock','contact')=='flight_time':
                # Match the completed-flight reward's clock. A short but legal
                # recovery must not pay a full nominal flight's centering fee.
                # Invalid/repeated arrivals retain their full physical penalty.
                nominal_ball_z=self.nominal[0,2]+self.p['ball_radius']+self.p['racket_half_thickness']
                nominal_time=2*jnp.sqrt(2*jnp.maximum(self.t['apex_target_m']-nominal_ball_z,
                    self.r['departure_minimum_rise_m'])/self.p['gravity'])
                observed_time=jnp.where(initial_arrival,s.elapsed,s.flight_age)
                center_cost*=jnp.where(valid_arrival&(arm==0),observed_time/nominal_time,1.)
            # Stable-apex confirmation starts first-pass preparation while
            # the last first-arm self flight is still descending.
            self_contact=enter[0]&((s.phase==0)|self_hit)
            m['reward_self_contact_center_excess']=-jnp.where(self_contact,center_cost,0.)
        if self.r.get('passing_contact_center_excess_cost',0.)>0:
            pass_contact=enter[arm]&(s.phase==1)&valid_arrival&~self_hit
            pass_eff_ecc=jnp.maximum(eccentric[arm],projected_eccentric[arm])
            pass_cc=passing_contact_center_excess_cost(
                pass_eff_ecc,
                self.r['passing_contact_center_excess_cost'],
                self.r.get('passing_contact_center_excess_radius_m',0.025),
                self.r.get('passing_contact_center_excess_scale_m',0.015))
            m['reward_passing_contact_center_excess']=-jnp.where(pass_contact,pass_cc,0.)
        m["reward_handoff"]=handoff;m["reward_height"]=height_credit;m["reward_self"]=self_credit
        m["reward_self_sustain"]=sustain
        m["reward_self_center"]=center_credit
        m["reward_self_precision_height"]=precision_credit
        m["reward_self_height"]=self_height
        m["self_center_sum"]=jnp.where(self_hit,eccentric[arm],0.)
        m['self_projected_center_sum']=jnp.where(self_hit,projected_eccentric[arm],0.)
        m["self_center_count"]=self_hit.astype(jnp.float32)
        m['self_completed_height_sum']=jnp.where(self_hit,s.flight_height,0.)
        m['self_completed_time_sum_s']=jnp.where(self_hit,s.flight_age,0.)
        m['self_source_ecc_sum']=jnp.where(self_hit,s.flight_ecc,0.)
        m['self_center_quality_time_sum_s']=center_credit/(self.r['self_bounce_per_s']*self.r['self_quality_weights'][0])
        m['self_precision_height_quality_time_sum_s']=precision_credit/(self.r['self_bounce_per_s']*self.r['self_quality_weights'][1])
        m["handoffs"]=cross.astype(jnp.float32);m["self_hits"]=self_hit.astype(jnp.float32)
        direction=jax.nn.one_hot(jnp.maximum(s.flight_sender,0),2)*cross
        m["apex_sum"]=direction*s.flight_height;m["apex_count"]=direction
        band=self.band(stage)
        m["apex_in_band"]=direction*((s.flight_height>=band[0])&(s.flight_height<=band[1]))
        counted_contact=(enter&(s.phase==1)&valid_arrival&~self_hit).astype(jnp.float32)
        m["center_sum"]=counted_contact*eccentric
        m["center_count"]=counted_contact
        first_round=cross&(s.handoffs<2)&is_full_task_stage(stage)
        first_direction=jax.nn.one_hot(jnp.maximum(s.flight_sender,0),2)*first_round
        first_receiver=jax.nn.one_hot(arm,2)*first_round
        m['initial_handoff_apex_sum']=first_direction*s.flight_height
        m['initial_handoff_apex_count']=first_direction
        m['initial_handoff_apex_in_band']=first_direction*((s.flight_height>=band[0])&(s.flight_height<=band[1]))
        m['initial_handoff_center_sum']=first_receiver*eccentric[arm]
        m['initial_handoff_center_count']=first_receiver
        s=s._replace(contact=active,contact_ecc=jnp.where(enter,eccentric,s.contact_ecc),
                     flight_active=s.flight_active&~complete,
                     # Before the first launch, freeze the first actual catch.
                     # Intermittent resting contact cannot extend its incoming
                     # clock and inflate synthetic-delivery departure credit.
                     last_hit_ticks=jnp.where(valid_arrival&(s.launched|(s.last_hit_ticks==0)),s.elapsed_ticks,s.last_hit_ticks),
                     handoffs=s.handoffs+cross.astype(jnp.int32))
        release_arm=jnp.argmax(leave.astype(jnp.int32))
        departed=jnp.any(leave)&~s.flight_active&(release_arm==s.next_arm)&~wrong
        if self.sim2real_enabled:
            # Radial edge-impact COR collapse (real robot: ecc <= 35 mm nominal; 35..65 mm drops to ~72-78%).
            edge_ecc=jnp.maximum(s.contact_ecc[release_arm],projected_eccentric[release_arm])
            edge_frac=jnp.clip((edge_ecc-0.035)/0.030,0.,1.)
            apply_edge=departed&(v[2]>0.)&(s.dr_edge_cor_drop>0.)&(edge_frac>0.)
            racket_lin_ev,_=racket_world_velocities(self,s)
            n_rel=R[release_arm,:,2]
            v_rel_n=jnp.maximum(jnp.dot(v-racket_lin_ev[release_arm],n_rel),0.)
            v_edge=v-(s.dr_edge_cor_drop*edge_frac)*v_rel_n*n_rel
            v=jnp.where(apply_edge,v_edge,v)
            d=d.replace(qvel=d.qvel.at[self.ball_dq:self.ball_dq+3].set(v))
            s=s._replace(data=d)
        receiver=jnp.where(s.phase==0,0,1-release_arm)
        target=self.nominal[receiver]+jnp.array([0.,0.,self.p["ball_radius"]+self.p["racket_half_thickness"]])
        departure_target=jnp.where(s.phase==0,self_apex_target(s.flight_id,stage,self.t,departure=True),self.t['apex_target_m'])
        quality,error=departure_velocity_quality(ball,v,target,departure_target,self.p,self.r,passing=s.phase==1)
        m["departures"]=jax.nn.one_hot(release_arm,2)*departed
        m["departure_error_sum"]=m["departures"]*error
        m["departure_quality_sum"]=m["departures"]*quality
        m["passing_departures"]=m["departures"]*(s.phase==1)
        m["passing_departure_error_sum"]=m["passing_departures"]*error
        m["passing_departure_quality_sum"]=m["passing_departures"]*quality
        launch=departed&(v[2]>0)&(jnp.dot(v,R[release_arm,:,2])>0)
        # The incoming clock freezes at contact. Weight this outgoing-quality
        # guide by already-observed flight time, never by predicted airtime or
        # by time spent holding the ball. Genuine self returns use the same
        # causal clock. The self-air course's initial upward release may use
        # its first actual catch time once; placed balls get no such credit.
        incoming_duration=s.flight_age
        initial_self=(stage==SELF_AIR_STAGE)&(s.phase==0)&~s.launched&launch
        initial_bridge=(stage==BRIDGE_STAGE)&(s.phase==1)&~s.launched&launch
        air_guide=(self.r.get('precision_air_initial_departure_guidance',False)&((stage==6)|(stage==7)))|(
            self.r.get('air_initial_departure_guidance',False)&(stage>=0)&(stage<=7))
        initial_air=air_guide&(s.phase==1)&~s.launched&launch
        initial_delivery=initial_self|initial_bridge|initial_air
        incoming_duration=jnp.where(initial_delivery,s.last_hit,incoming_duration)
        passing=(s.phase==1)&s.launched
        self_return=(s.phase==0)&s.launched
        guided_departure=departed&(passing|self_return|initial_delivery)&(incoming_duration>=self.t["minimum_flight_s"])
        velocity_rate=jnp.where(s.phase==0,self.r["self_velocity_guidance_per_s"],self.r["velocity_guidance_per_s"])
        # Passing assistance should support native centered strikes. A rim
        # workaround must not collect the full outgoing-velocity helper.
        source_center=jnp.exp(-.5*(s.contact_ecc[release_arm]/self.kernel(stage)[3])**2)
        exit_squared=jnp.sum(local[release_arm,:2]**2)
        if self.r.get("passing_velocity_center_metric","native")=="native_exit":
            # Native rim contact positions barely move while the sphere
            # approaches the face. The current exit projection supplies the
            # missing radial signal without changing measured contact gates.
            source_center=1/(1+.5*(s.contact_ecc[release_arm]**2+exit_squared)/self.kernel(stage)[3]**2)
        source_quality=jnp.where((s.phase==1)&self.r.get("passing_velocity_centering",False),source_center,1.)
        m["reward_velocity_guidance"]=jnp.where(guided_departure,
            velocity_rate*incoming_duration*quality*source_quality,0.)
        if self.r.get('bootstrap_return_xy_error_per_s',0.)>0:
            bootstrap=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
            enabled=bootstrap&(s.phase==1)&(s.handoffs==1)&guided_departure&launch
            source=self.nominal[release_arm]+jnp.array([0.,0.,self.p['ball_radius']+self.p['racket_half_thickness']])
            m['reward_bootstrap_return_xy_error']=jnp.where(enabled,bootstrap_return_xy_cost(
                ball,v,source,target,self.t['apex_target_m'],self.p,self.r,incoming_duration),0.)
        if self.r.get('bootstrap_return_progress_per_s',0.)>0:
            bootstrap=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
            enabled=bootstrap&(s.phase==1)&(s.handoffs==1)&(release_arm==1)&guided_departure&launch
            m['reward_bootstrap_return_progress']=jnp.where(enabled,bootstrap_return_progress_reward(
                ball,v,target,self.t['apex_target_m'],s.contact_ecc[release_arm],exit_squared,
                self.p,self.r,incoming_duration,self.t['handoff_timeout_s']),0.)
        second_progress_rate=self.r.get('bootstrap_second_return_progress_per_s',0.)
        if second_progress_rate>0:
            # After the first left return, the first right return needs the
            # same immediate trajectory feedback. Settle it once at its real
            # release; native air passing and startup self juggling are exempt.
            bootstrap=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
            enabled=bootstrap&(s.phase==1)&(s.handoffs==2)&(release_arm==0)&guided_departure&launch
            second_progress_reward=dict(self.r,bootstrap_return_progress_per_s=second_progress_rate,
                bootstrap_return_progress_height_scale_m=self.r.get('bootstrap_second_return_progress_height_scale_m',.1))
            progress=bootstrap_return_progress_reward(ball,v,target,self.t['apex_target_m'],
                s.contact_ecc[release_arm],exit_squared,self.p,second_progress_reward,incoming_duration,
                self.t['handoff_timeout_s'])
            inward_margin=self.r.get('bootstrap_second_return_inward_y_margin_m',0.)
            if inward_margin>0:
                landing,valid=predicted_descent(ball,v,target[2],self.p['gravity'])
                inward_error=landing[1]-target[1]
                eligible=enabled&valid&is_full_task_stage(stage)
                # Positive Y is toward the robot. Reduce the existing release
                # credit there while leaving outward and centered shots free.
                excess=jnp.maximum(inward_error-inward_margin,0.)/inward_margin
                progress=jnp.where(eligible,progress*jnp.exp(-.5*excess**2),progress)
                m['second_right_return_y_prediction_sum']=jnp.where(eligible,inward_error,0.)
                m['second_right_return_y_prediction_count']=eligible.astype(jnp.float32)
                m['second_right_return_y_inward_count']=(eligible&(inward_error>inward_margin)).astype(jnp.float32)
            m['reward_bootstrap_second_return_progress']=jnp.where(enabled,progress,0.)
        if self.r.get('bootstrap_departure_spin_cost',0.)>0:
            bootstrap=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
            eligible=bootstrap&(s.phase==1)&(s.handoffs<2)&(release_arm==s.handoffs)&guided_departure&launch
            emitted_spin=d.qvel[self.ball_dq+3:self.ball_dq+6]
            m['reward_bootstrap_departure_spin_cost']=-jnp.where(eligible,
                bootstrap_departure_spin_cost(emitted_spin,self.r),0.)
        if self.r.get('self_departure_guidance','velocity')=='separable_ballistic':
            qualities,predicted_apex,landing_error,landing_valid,_,nominal_error=self_departure_qualities(
                ball,v,target,s.contact_ecc[release_arm],exit_squared,departure_target,
                self.p,self.r,self.t['handoff_timeout_s'])
            enabled=guided_departure&launch&(s.phase==0)
            parts=jnp.where(enabled,velocity_rate*incoming_duration*
                jnp.asarray(self.r['self_departure_quality_weights'])*qualities,jnp.zeros(3))
            m['reward_velocity_guidance']=jnp.where(s.phase==0,jnp.sum(parts),m['reward_velocity_guidance'])
            for i,key in enumerate(('reward_self_departure_height_guidance',
                    'reward_self_departure_landing_guidance','reward_self_departure_center_guidance')):
                m[key]=parts[i]
            m['self_ballistic_departures']=enabled.astype(jnp.float32)
            m['self_departure_predicted_apex_sum']=jnp.where(enabled,predicted_apex,0.)
            m['self_departure_landing_valid_count']=(enabled&landing_valid).astype(jnp.float32)
            m['self_departure_landing_error_sum']=jnp.where(enabled&landing_valid,landing_error,0.)
            m['self_departure_nominal_xy_error_sum']=jnp.where(enabled,nominal_error,0.)
        if self.r.get('self_departure_lateral_error_per_s',0.)>0:
            self_departure=guided_departure&launch&(s.phase==0)
            if self.r.get('self_departure_lateral_error_scope','all')=='initial':
                # Teach the initial delivered ball's return towards nominal XY
                # without making subsequent imperfect recoveries unprofitable.
                self_departure=self_departure&~s.launched
            lateral_cost=self_departure_lateral_error_cost(ball,v,target,departure_target,self.p,self.r,incoming_duration)
            _,nominal_duration=nominal_flight_velocity(target,target,departure_target,self.p['gravity'],self.r['departure_minimum_rise_m'])
            desired_xy=(target[:2]-ball[:2])/nominal_duration
            m['reward_self_departure_lateral_error']=jnp.where(self_departure,lateral_cost,0.)
            m['self_departure_lateral_error_count']=self_departure.astype(jnp.float32)
            m['self_departure_lateral_velocity_error_squared_sum']=jnp.where(self_departure,jnp.sum((v[:2]-desired_xy)**2),0.)
        if self.r.get('self_departure_height_error_per_s',0.)>0:
            self_departure=guided_departure&launch&(s.phase==0)
            predicted_apex=ball[2]+jnp.maximum(v[2],0.)**2/(2*self.p['gravity'])
            height_cost=departure_height_error_cost(predicted_apex,departure_target,incoming_duration,
                self.r['self_departure_height_error_per_s'],self.r['self_departure_height_error_scale_m'],
                self.r['self_departure_height_error_cap'])
            # An independent vertical signal does not disappear when XY is
            # still wrong. The placed first lift has no incoming-flight clock.
            m['reward_self_departure_height_error']=jnp.where(self_departure,height_cost,0.)
        if self.r.get('final_departure_guidance','velocity')=='separable_ballistic':
            qualities,predicted_apex,landing_error,landing_valid,face=ballistic_departure_qualities(
                ball,v,target,s.contact_ecc[release_arm],exit_squared,source_center,self.t['apex_target_m'],
                self.p,self.r,self.t['handoff_timeout_s'],
                gravity_vec=s.dr_gravity if self.sim2real_enabled else None)
            final=(stage>=6)&(stage!=BRIDGE_STAGE)&(s.phase==1)
            enabled=final&guided_departure&launch
            first_autonomous=is_full_task_stage(stage)&~s.pass_started
            weights=jnp.where(first_autonomous,jnp.asarray(self.r.get('final_first_departure_quality_weights',
                self.r['final_departure_quality_weights'])),jnp.asarray(self.r['final_departure_quality_weights']))
            parts=jnp.where(enabled,velocity_rate*incoming_duration*weights*qualities,jnp.zeros(3))
            landing_rate=self.r.get('bootstrap_departure_landing_per_s',0.)
            if landing_rate>0:
                # Preserve the first delivery's separate objective. Early
                # returns get landing feedback once the arc clears the floor.
                returning=(enabled&is_full_task_stage(stage)&s.pass_started
                           &(s.handoffs>=1)&(s.handoffs<8))
                flight_limit=self.t["handoff_timeout_s"]
                lower=self.t["apex_band_m"][0]
                preferred=self.t["apex_target_m"]
                height_quality=jnp.clip((predicted_apex-lower)/jnp.maximum(preferred-lower,1e-6),0.,1.)
                landing_credit=landing_rate*jnp.clip(incoming_duration,0.,flight_limit)*qualities[1]*height_quality
                parts=parts.at[1].add(jnp.where(returning,landing_credit,0.))
            m['reward_velocity_guidance']=jnp.where(final,jnp.sum(parts),m['reward_velocity_guidance'])
            for i,key in enumerate(('reward_departure_height_guidance','reward_departure_landing_guidance',
                                     'reward_departure_center_guidance')):m[key]=parts[i]
            count=jax.nn.one_hot(release_arm,2)*enabled
            first_guided=guided_departure&launch&(s.phase==1)&~s.pass_started&(
                self.r.get('first_pass_trajectory_per_s',0.)>0)
            m['reward_first_pass_trajectory']=jnp.where(first_guided,first_pass_trajectory_reward(
                predicted_apex,landing_error,landing_valid,incoming_duration,self.t['apex_target_m'],self.r,
                band=self.band(stage)),0.)
            m['first_pass_trajectory_count']=first_guided.astype(jnp.float32)
            m['first_pass_trajectory_landing_valid_count']=(first_guided&landing_valid).astype(jnp.float32)
            m['first_pass_trajectory_landing_error_sum']=jnp.where(first_guided&landing_valid,landing_error,0.)
            m['passing_ballistic_departures']=count
            m['passing_predicted_apex_sum']=count*predicted_apex
            m['passing_landing_valid_count']=count*landing_valid
            m['passing_landing_error_sum']=count*jnp.where(landing_valid,landing_error,0.)
            m['passing_departure_face_quality_sum']=count*face
            m['first_pass_departure_count']=(enabled&~s.pass_started).astype(jnp.float32)
            m['first_pass_predicted_apex_sum']=m['first_pass_departure_count']*predicted_apex
            m['reward_first_pass_height_error']=jnp.where(enabled&first_autonomous,
                departure_height_error_cost(predicted_apex,self.t['apex_target_m'],incoming_duration,
                    self.r.get('final_first_departure_height_error_per_s',0.),
                    self.r.get('final_first_departure_height_error_scale_m',.1),
                    self.r.get('final_first_departure_height_error_cap',9.)),0.)
        m["passing_departure_exit_offset_sum"]=m["passing_departures"]*jnp.sqrt(exit_squared)
        m["passing_departure_center_quality_sum"]=m["passing_departures"]*source_center
        m["flights_launched"]=jax.nn.one_hot(release_arm,2)*launch*(s.phase==1)
        first_pass=launch&(s.phase==1)&~s.pass_started
        first_launch=launch&~s.launched&is_autonomous_stage(stage)&(s.phase==0)&(release_arm==0)
        first_credit=jnp.asarray(0.)
        if self.r.get('startup_first_departure_gain',0.)>0:
            first_credit=startup_first_departure_reward(ball,v,target,exit_squared,departure_target,
                first_launch,self.p,self.r,self.t['handoff_timeout_s'])
        # Human-toss first-catch (fid==1) & recovery-bounce (fid==2) horizontal-velocity arrest + 1.40m launch bonus!
        toss_first_return=launch&(s.phase==0)&s.ep_is_toss&(s.flight_id==1)&(release_arm==0)
        toss_second_return=launch&(s.phase==0)&s.ep_is_toss&(s.flight_id==2)&(release_arm==0)
        toss_out_vxy=jnp.sqrt(jnp.sum(v[:2]**2)+1e-12)
        toss_arrest_q=jnp.exp(-0.5*(toss_out_vxy/0.25)**2)
        toss_pred_apex=ball[2]+jnp.maximum(v[2],0.)**2/(2.*self.p["gravity"])
        toss_apex_q=jnp.exp(-0.5*((toss_pred_apex-self.t["apex_target_m"])/0.10)**2)
        toss_catch_bonus=(
            jnp.where(toss_first_return,1400.0*(0.60*toss_arrest_q+0.40*toss_apex_q),0.)
            +jnp.where(toss_second_return,800.0*(0.55*toss_arrest_q+0.45*toss_apex_q),0.)
        )
        reward+=first_credit+toss_catch_bonus
        m['reward_startup_first_departure']=first_credit
        m['startup_first_departure_count']=first_launch.astype(jnp.float32)
        m['startup_first_departure_exit_offset_sum']=jnp.where(first_launch,jnp.sqrt(exit_squared),0.)
        m['startup_first_departure_quality_sum']=first_credit/max(self.r.get('startup_first_departure_gain',0.),1e-12)
        do_short=jnp.asarray(False)
        if self.sim2real_enabled and short_u is not None:
            # Exogenous short-pass / wide-pass recovery disturbance applied AFTER sender departure scoring
            # so sender gradients remain clean while receiver masters full-workspace high-gain interception.
            p_short=jnp.where(first_pass,jnp.minimum(s.dr_short_pass_prob*1.25,0.50),s.dr_short_pass_prob)
            do_short=launch&(s.phase==1)&(p_short>0.)&(short_u[0]<p_short)
            x_lo,x_hi=map(float,self.t.get("sim2real_short_pass_x_range_m",[0.08,0.16]))
            z_lo,z_hi=map(float,self.t.get("sim2real_short_pass_apex_range_m",[1.28,1.37]))
            wx_lo,wx_hi=map(float,self.t.get("sim2real_wide_pass_x_range_m",[0.23,0.28]))
            wz_lo,wz_hi=map(float,self.t.get("sim2real_wide_pass_apex_range_m",[1.40,1.48]))
            wide_frac=float(self.t.get("sim2real_wide_pass_fraction",0.0))
            is_wide=(wide_frac>0.)&(short_u[3]<wide_frac)
            x_mag=jnp.where(is_wide,wx_lo+short_u[1]*(wx_hi-wx_lo),x_lo+short_u[1]*(x_hi-x_lo))
            x_short=x_mag*jnp.where(receiver==1,1.,-1.)
            z_short=jnp.where(is_wide,wz_lo+short_u[2]*(wz_hi-wz_lo),z_lo+short_u[2]*(z_hi-z_lo))
            g_z=jnp.maximum(-s.dr_gravity[2],1.)
            vz_short=jnp.sqrt(2.*g_z*jnp.maximum(z_short-ball[2],0.08))
            disc_s=vz_short**2+2.*g_z*(ball[2]-target[2])
            t_fl=jnp.maximum((vz_short+jnp.sqrt(jnp.maximum(disc_s,1e-6)))/g_z,0.15)
            vx_short=(x_short-ball[0]-0.5*s.dr_gravity[0]*t_fl**2)/t_fl
            v_short=jnp.array([vx_short,v[1],vz_short],dtype=jnp.float32)
            v=jnp.where(do_short,v_short,v)
            d=d.replace(qvel=d.qvel.at[self.ball_dq:self.ball_dq+3].set(v))
            s=s._replace(data=d)
        s=s._replace(flight_active=s.flight_active|launch,flight_sender=jnp.where(launch,release_arm,s.flight_sender),
            flight_id=s.flight_id+launch.astype(jnp.int32),
            flight_receiver=jnp.where(launch,receiver,s.flight_receiver),flight_phase=jnp.where(launch,s.phase,s.flight_phase),
            next_arm=jnp.where(launch,receiver,s.next_arm),flight_ticks=jnp.where(launch,0,s.flight_ticks),
            flight_height=jnp.where(launch,ball[2],s.flight_height),flight_ecc=jnp.where(launch,s.contact_ecc[release_arm],s.flight_ecc),
            flight_kernel=jnp.where(launch,self.kernel(stage),s.flight_kernel),apex_seen=s.apex_seen&~launch,
            flight_release_normal=jnp.where(launch,s.data.site_xmat[self.sites[release_arm],:,2],s.flight_release_normal),
            flight_release_site=jnp.where(launch,s.data.site_xpos[self.sites[release_arm]],s.flight_release_site),
            pass_start_ticks=jnp.where(first_pass,s.elapsed_ticks,s.pass_start_ticks),pass_started=s.pass_started|first_pass,
            launched=s.launched|launch,flight_short_perturbed=jnp.where(launch,do_short,s.flight_short_perturbed))
        reward+=first_launch*self.r["launch_bonus"]
        m["reward_launch"]=first_launch*self.r["launch_bonus"]
        # Last self-flight remains self-flight after stable confirmation at apex.
        apex=s.flight_active&~s.apex_seen&(previous_velocity[2]>0)&(v[2]<=0)
        if self.r.get('passing_apex_margin_cost',0.)>0:
            passing_apex=apex&(s.flight_phase==1)&s.pass_started&~s.flight_short_perturbed
            margin_cost=passing_apex_margin_cost(s.flight_height,self.t['apex_band_m'][0],
                self.r['passing_apex_margin_m'],self.r['passing_apex_margin_cost'])
            m['reward_passing_apex_margin_cost']=-jnp.where(passing_apex,margin_cost,0.)
        self_apex=apex&(s.flight_phase==0)&(s.flight_sender==0)&~wrong
        # The autonomous lift is measured separately, even when already in band.
        transition_count=max(1,len(self.t.get('startup_apex_schedule_m',[]))-1)
        transition_apex=self_apex&is_autonomous_stage(stage)&(s.flight_id<=transition_count)
        stability_apex=self_apex&~transition_apex
        if self.r.get('self_apex_event_gain',0.)>0:
            gain=jnp.where(transition_apex,self.r['self_transition_apex_event_gain'],self.r['self_apex_event_gain'])
            apex_target=self_apex_target(s.flight_id,stage,self.t)
            nominal_ball_z=self.nominal[0,2]+self.p['ball_radius']+self.p['racket_half_thickness']
            reference_age=jnp.sqrt(2*jnp.maximum(apex_target-nominal_ball_z,self.r['departure_minimum_rise_m'])/self.p['gravity'])
            scale=jnp.where(transition_apex,
                self.r.get('self_transition_apex_event_scale_m',self.r['self_apex_event_scale_m']),
                self.r['self_apex_event_scale_m'])
            apex_event=self_apex_event_reward(s.flight_height,apex_target,
                gain,scale,s.flight_age,reference_age)
            m['reward_self_apex_event']=jnp.where(self_apex,apex_event,0.)
        heights=jnp.roll(s.stable_heights,1).at[0].set(s.flight_height)
        centers=jnp.roll(s.stable_ecc,1).at[0].set(s.flight_ecc)
        valids=jnp.roll(s.stable_valid,1).at[0].set(1.)
        good=(s.flight_height>=self.t["apex_band_m"][0])&(s.flight_height<=self.t["apex_band_m"][1])
        quality_apex=stability_apex if self.t.get('startup_apex_schedule_m',[]) else self_apex
        m["self_apex_sum"]=jnp.where(quality_apex,s.flight_height,0.)
        m["self_apex_count"]=quality_apex.astype(jnp.float32)
        m["self_apex_in_band"]=(quality_apex&good).astype(jnp.float32)
        m['self_transition_apex_sum']=jnp.where(transition_apex,s.flight_height,0.)
        m['self_transition_apex_count']=transition_apex.astype(jnp.float32)
        first_self=self_apex&(s.flight_id==1)
        following_self=self_apex&(s.flight_id>1)
        m['self_first_apex_count']=first_self.astype(jnp.float32)
        m['self_first_apex_sum']=jnp.where(first_self,s.flight_height,0.)
        m['self_following_apex_count']=following_self.astype(jnp.float32)
        m['self_following_apex_sum']=jnp.where(following_self,s.flight_height,0.)
        first_apex=self_apex&(s.flight_id==1)&is_autonomous_stage(stage)
        m["first_launch_apex_sum"]=jnp.where(first_apex,s.flight_height,0.)
        m["first_launch_apex_count"]=first_apex.astype(jnp.float32)
        m["first_launch_apex_in_band"]=(first_apex&good).astype(jnp.float32)
        n_stable = int(self.t["stable_hits"])
        stable_mask = jnp.arange(5) < n_stable
        mean_centers = jnp.sum(jnp.where(stable_mask, centers, 0.0)) / float(max(n_stable, 1))
        valids_ok = jnp.all(jnp.where(stable_mask, valids > 0, True))
        count=jnp.where(stability_apex,jnp.where(good,jnp.minimum(s.stable_count+1,5),0),s.stable_count)
        stable=stability_apex&(count>=self.t["stable_hits"])&(mean_centers<=self.t["center_threshold_m"])&(s.phase==0)
        stable=stable&valids_ok&(s.elapsed_ticks<=round(self.t["startup_timeout_s"]/self.p["dt"]))
        first_stable=stable&(s.stable_time_ticks==0)
        s=s._replace(stable_heights=jnp.where(stability_apex,heights,s.stable_heights),
            stable_ecc=jnp.where(stability_apex,centers,s.stable_ecc),stable_valid=jnp.where(stability_apex,valids,s.stable_valid),
            stable_count=count,apex_seen=s.apex_seen|apex,
            first_launch_height=jnp.where(first_apex,s.flight_height,s.first_launch_height),
            phase=jnp.where(stable&is_full_task_stage(stage),1,s.phase),
            stable_time_ticks=jnp.where(first_stable,s.elapsed_ticks,s.stable_time_ticks))
        return s,reward,wrong,m

    def transition_active(self,s):
        return s.activation_steps==0

    def reset_for_training(self,lane,stage,*,stagger=False,key=None,warm_w=None,dr_scale=None,vff_scale=None,
                           cam_scale=None,wind_max=None,toss_prob=None,toss_scale=None):
        from .spec import rehearsal_groups
        groups=rehearsal_groups(self.settings)
        kw=dict(key=key,warm_w=warm_w,dr_scale=dr_scale,vff_scale=vff_scale,
                cam_scale=cam_scale,wind_max=wind_max,toss_prob=toss_prob,toss_scale=toss_scale)
        if not groups:return self.reset(lane,stage,stagger=stagger,**kw)
        sampled_stage=stage
        primary_start=jnp.asarray(0,jnp.int32)
        for current,anchor,start,end in groups:
            sampled_stage=jnp.where((stage==current)&(lane>=start)&(lane<end),anchor,sampled_stage)
            primary_start=jnp.where(stage==current,jnp.maximum(primary_start,end),primary_start)
        state=self.reset(lane,sampled_stage,stagger=False,**kw)
        if stagger:
            # Retained skills supply real PPO data immediately. Spread primary
            # cold starts across its own cohort, starting at its first lane;
            # global lane IDs would postpone every primary start behind anchors.
            rank=jnp.maximum(lane-primary_start,0)
            delay=self.initial_activation_steps(rank,stage,self.settings['n_envs']-primary_start)
            state=state._replace(activation_steps=jnp.where(sampled_stage==stage,delay,0))
        return state

    def training_step(self,s,action,stage):
        if not self.settings['curriculum'].get('rehearsal',[]):
            return self.step(s,action,stage)
        result=self.step(s,action,s.stage)
        ns,obs,critic,reward,done,actual=result
        primary=s.stage==stage
        # Only the current task's lanes can supply its advancement evidence.
        # Rehearsal rewards/dones remain genuine PPO data, never validation.
        neutral=empty_metrics()
        metrics={k:jnp.where(primary,v,neutral[k]) for k,v in actual.items()}
        cohort=jax.nn.one_hot(s.stage,len(STAGE_NAMES))*(~primary)
        for name in ('episodes','successes','self_hits','handoffs','apex_sum','apex_count',
                     'apex_in_band','center_sum','center_count','failure_counts',
                     'self_apex_sum','self_apex_count','self_apex_in_band','self_center_sum','self_center_count',
                     'startup_stable_apex_sum','startup_stable_apex_count','startup_stable_apex_in_band',
                     *REHEARSAL_MOTION_FIELDS):
            value=actual[name]
            metrics['rehearsal_'+name]=cohort.reshape((len(STAGE_NAMES),)+(1,)*value.ndim)*value
        metrics['primary_active_steps']=(self.transition_active(s)&primary).astype(jnp.float32)
        metrics['primary_reward_sum']=jnp.where(primary,reward,0.)
        return ns,obs,critic,reward,done,metrics

    def step(self,s,action,stage):
        # A waiting lane has not started an episode. Freeze physics, controller,
        # sensors and all task clocks; the learner excludes this placeholder.
        def wait(_):
            ns=s._replace(activation_steps=s.activation_steps-1)
            obs,critic=self.observe(ns)
            return ns,obs,critic,jnp.asarray(0.),jnp.asarray(False),empty_metrics()
        return jax.lax.cond(s.activation_steps>0,wait,lambda _:self._active_step(s,action,stage),operand=None)

    def startup_height_lower(self,stage):
        lower=self.c.get('startup_reference_z_min_m',0.)
        air_lower=self.c.get('startup_air_reference_z_min_m',0.)
        return jnp.where(stage==SELF_AIR_STAGE,air_lower if air_lower>0 else lower,lower)

    def startup_orientation_reference(self,stage):
        if self.c.get('startup_orientation_limit_deg',0.)<=0:return None
        use_startup=is_autonomous_stage(stage) if self.t.get('startup_prepare_autonomous_only',False) else jnp.asarray(True)
        return jnp.where(use_startup,self.guard.startup_prepare_rotations,self.guard.prepare_rotations)

    def _active_step(self,s,action,stage):
        # Decode the joint policy once at the control boundary. References,
        # filters, delays, smoothness costs and safety remain physical R/L.
        obs_arm=s.dr_next_arm_ring[s.dr_switch_lag_steps] if self.sim2real_enabled else s.next_arm
        action=joint_frame(action.reshape(2,7),obs_arm,self.mirror_signs).ravel()
        requested_physical=action
        action=jnp.clip(action,-1,1)
        qref,executed,near,gap,self_gap=project_joint_command(self.model,s.data,self.guard,s.qref,s.rmp,s.delay_ring,action,
                                                  self.vmax,self.qmin,self.qmax,self.dt,startup=s.phase==0,
                                                  startup_z_min_m=self.startup_height_lower(stage),
                                                  startup_orientation_reference=self.startup_orientation_reference(stage))
        reference_cost = jnp.asarray(0.)
        reference_rate = self.r.get("startup_left_reference_cost_per_s", 0.)
        if reference_rate > 0:
            reference_cost = startup_left_reference_cost(requested_physical.reshape(2, 7)[1],
                s.qref[1] - self.prepare[1], self.vmax, reference_rate)
        short_u=None
        if self.sim2real_enabled:
            next_dr_rng,hold_key,noise_key,reset_key,short_key=jax.random.split(s.dr_rng,5)
            short_u=jax.random.uniform(short_key,(4,),dtype=jnp.float32)
            hold_prob=float(self.t.get("sim2real_rmp_hold_probability",0.01))*jnp.where(s.dr_active,s.dr_scale,0.)
            target_updated=jax.random.uniform(hold_key,(),dtype=jnp.float32)>=hold_prob
            rmp_kp=jnp.asarray(self.c["rmp_kp"],dtype=jnp.float32)[None,:]*s.dr_rmp_kp_mult
            rmp_kd=jnp.asarray(self.c["rmp_kd"],dtype=jnp.float32)[None,:]*s.dr_rmp_kd_mult
            step_racket_quats=jnp.where(s.phase==0,s.dr_startup_racket_quats,s.dr_racket_quats)
            step_model=self.model.replace(opt=self.model.opt.replace(gravity=s.dr_gravity),
                                          pair_solref=self.model.pair_solref.at[self.pair_ids,1].set(s.dr_contact_damp),
                                          pair_friction=self.model.pair_friction.at[self.pair_ids,:2].set(s.dr_pair_friction),
                                          pair_solreffriction=self.model.pair_solreffriction.at[self.pair_ids,:].set(s.dr_pair_solreffriction),
                                          geom_quat=self.model.geom_quat.at[self.rackets].set(step_racket_quats))
        else:
            target_updated=True
            rmp_kp=jnp.asarray(self.c["rmp_kp"])
            rmp_kd=jnp.asarray(self.c["rmp_kd"])
            step_model=self.model
        rmp,qhist,qdhist,_=joint_rmp_step(s.rmp,qref,self.qmin,self.qmax,self.vmax,self.amax,self.jmax,self.params,
                self.p["dt"],jnt_kp=rmp_kp,jnt_kd=rmp_kd,
                servo_steps=self.microsteps,target_update_delay_steps=self.c["rmp_target_delay_ticks"],
                target_updated=target_updated,
                use_safety_bounds=True,use_jerk_limit=self.c["rmp_jerk_limit"],return_history=True)
        projection=jnp.mean(((action-executed)/2)**2)
        self_margin=float(self.r.get("self_clearance_margin_m",.015))
        self_near=jnp.clip((self_margin-self_gap)/max(self_margin,1e-6),0.,1.)**2
        self_clearance_cost=self.r.get("self_clearance_cost_per_s",0.)*self_near
        fixed_cost=self.r["command_cost_per_s"]*jnp.mean(executed**2)+self.r["delta_cost_per_s"]*jnp.mean(((executed-s.previous_action)/2)**2)+self.r["projection_cost_per_s"]*projection+self.r["clearance_cost_per_s"]*near+self_clearance_cost
        oldphi=s.phi
        history=jnp.roll(s.reference_history,-1,axis=0).at[-1].set(qref)
        s=s._replace(qref=qref,rmp=rmp,reference_history=history)
        reference_hold_rate=self.r.get('passing_reference_hold_cost_per_s',0.)
        startup_reference_multiplier=self.r.get('startup_reference_xy_cost_multiplier',0.)
        startup_reference_z_rate=self.r.get('startup_reference_z_cost_per_s',0.)
        prelaunch_reference_z_rate=self.r.get('startup_prelaunch_reference_z_cost_per_s',0.)
        preparation_fraction=self.r.get('startup_preparation_fraction',0.)
        height_barrier_rate=self.r.get('startup_height_barrier_per_s',0.)
        passing_height_rate=self.r.get('passing_height_margin_cost_per_s',0.)
        use_passing_height_reference=passing_height_rate>0 and self.r.get('passing_height_margin_use_reference',False)
        midline_rate=self.r.get('wrist_midline_approach_cost_per_s',0.)
        midline_lookahead=self.r.get('wrist_midline_lookahead_s',0.)
        quadratic_cycle=self.r.get('passing_cycle_stability_shape','linear_tail')=='quadratic'
        cycle_linear_tail_handoffs=self.r.get('bootstrap_cycle_linear_tail_handoffs',0)
        prelaunch_request_rate=self.r.get('startup_prelaunch_request_cost_per_s',0.)
        physical_launch_enabled=bool(self.r.get('startup_launch_velocity_per_s',0.)>0
            or self.r.get('startup_autonomous_xy_anchor_rates_per_s',[])
            or self.r.get('startup_early_racket_xy_cost_per_s',0.)>0
            or self.r.get('startup_early_ball_xy_cost_per_s',0.)>0)
        if (reference_hold_rate>0 or startup_reference_multiplier>0 or startup_reference_z_rate>0
                or height_barrier_rate>0 or use_passing_height_reference
                or prelaunch_reference_z_rate>0 or preparation_fraction>0 or prelaunch_request_rate>0):
            # Reward the integrated target before its delayed physical motion.
            # This FK data is local: physics/control keep the measured state.
            reference_pose=mjx.kinematics(self.model,s.data.replace(
                qpos=s.data.qpos.at[self.qids].set(qref.ravel())))
            reference_sites=reference_pose.site_xpos[self.sites]
            reference_normals=reference_pose.site_xmat[self.sites,:,2]
        if height_barrier_rate>0 or prelaunch_request_rate>0:
            # Price the requested velocity before a hard height projection can
            # map many different upward requests to the same executed motion.
            axes=reference_pose.xaxis[self.jids[:7]]
            lever=reference_sites[0]-reference_pose.xanchor[self.jids[:7]]
            height_jacobian=jnp.cross(axes,lever)[:,2]
            requested_height_velocity=jnp.dot(height_jacobian,requested_physical[:7]*self.vmax,
                                              precision=jax.lax.Precision.HIGHEST)
        def micro(carry,command):
            state,total,done,success,metrics=carry
            q_cmd,qd_cmd=command
            def advance(_):
                tick=state.delay_tick
                ring=state.delay_ring.at[tick%self.ring_length].set(q_cmd)
                vel_ring=state.vel_delay_ring.at[tick%self.ring_length].set(qd_cmd)
                idx=(tick-self.delay)%self.ring_length
                applied=ring[idx,:,jnp.arange(7)].T
                applied_qd=vel_ring[idx,:,jnp.arange(7)].T
                if self.pd_velocity_feedforward:
                    vff=state.dr_vff_scale if self.sim2real_enabled else jnp.asarray(1.,dtype=jnp.float32)
                    ctrl_q=jnp.clip(applied+vff*self.pd_vel_scale*applied_qd,self.ctrl_lo,self.ctrl_hi)
                else:
                    ctrl_q=applied
                prevball,prevv=self.ball(state)
                d=mjx.step(step_model,state.data.replace(ctrl=state.data.ctrl.at[self.aids].set(ctrl_q.ravel())))
                if self.sim2real_enabled:
                    # Semi-implicit quadratic aerodynamic drag (+ weak wind): a = -k_d * |v - w| * (v - w)
                    v_air=d.qvel[self.ball_dq:self.ball_dq+3]
                    v_rel=v_air-state.dr_wind_xyz
                    v_spd=jnp.sqrt(jnp.sum(v_rel**2)+1e-12)
                    drag_scale=jnp.where(~jnp.any(state.contact)&(state.dr_air_drag>0.),
                                         1./(1.+state.dr_air_drag*v_spd*self.p["dt"]),1.)
                    d=d.replace(qvel=d.qvel.at[self.ball_dq:self.ball_dq+3].set(state.dr_wind_xyz+v_rel*drag_scale))
                d=mjx.kinematics(step_model,d)
                st=state._replace(data=d,delay_ring=ring,vel_delay_ring=vel_ring,delay_tick=tick+1,elapsed_ticks=state.elapsed_ticks+1,
                    flight_ticks=state.flight_ticks+state.flight_active.astype(jnp.int32))
                ball,v=self.ball(st)
                st=st._replace(flight_height=jnp.maximum(st.flight_height,ball[2]))
                st,main,wrong,events=self._events(st,prevball,prevv,stage,short_u=short_u)
                sites=d.site_xpos[self.sites];err=sites-self.region_reference(st)
                arm_region=jnp.clip(jnp.sum(err[:,:2]**2,axis=-1)/self.r["region_xy_cost_scale_m"]**2+err[:,2]**2/self.r["region_z_cost_scale_m"]**2,0,1)
                if self.r.get("region_cost_idle_only_in_passing",False):
                    # Never fight the actively receiving arm as it reaches inward for a short pass.
                    region=jnp.where(st.phase==1,0.5*arm_region[1-st.next_arm],jnp.mean(arm_region))
                else:
                    region=jnp.mean(arm_region)
                q=d.qpos[self.qids].reshape(2,7)
                idle=1-st.next_arm
                prepare=jnp.mean(jnp.clip(((q[idle]-self.prepare[idle])/self.r["idle_joint_scale_rad"])**2,0.,1.))
                startup=is_preparation_stage(stage)|is_full_task_stage(stage)
                starting=jnp.where(self.preparation_hold_ticks(stage)>0,st.stable_time_ticks==0,~st.pass_started)
                racket_linear,racket_angular=racket_world_velocities(self,st)
                ball_spin=d.qvel[self.ball_dq+3:self.ball_dq+6]
                stability_active=passing_stability_active(st.phase,st.handoffs,st.flight_id,
                    self.r.get('passing_stability_start_handoffs',2))
                cycle_cost=jnp.asarray(0.)
                physical_launch=jnp.zeros(4)
                toss_first_catch = st.ep_is_toss & (st.flight_id <= 3)
                if physical_launch_enabled:
                    physical_launch=startup_physical_launch_components(racket_linear[0],v,err[0,:2],
                        st.flight_id,st.elapsed,st.phase,stage,self.r)
                    physical_launch=jnp.where(toss_first_catch,jnp.zeros_like(physical_launch),physical_launch)
                    cycle_cost+=jnp.sum(physical_launch[2:])
                    events['reward_startup_early_racket_xy_cost']=-self.p['dt']*physical_launch[2]
                    events['reward_startup_early_ball_xy_cost']=-self.p['dt']*physical_launch[3]
                if self.r.get('startup_prelaunch_dip_cost_per_s',0.)>0:
                    pre_dip_active=is_autonomous_stage(stage)&(st.phase==0)&(st.flight_id==0)
                    dip_pos=jnp.maximum(self.nominal[0,2]-sites[0,2]-.002,0.)/.010
                    dip_vel=jnp.maximum(-racket_linear[0,2]-.02,0.)/.15
                    dip_cost=jnp.where(pre_dip_active,self.r['startup_prelaunch_dip_cost_per_s']*(dip_pos**2+dip_vel**2),0.)
                    cycle_cost+=dip_cost
                if height_barrier_rate>0:
                    height_cost=startup_height_barrier_cost(reference_sites[0,2],requested_height_velocity,st.phase,
                        self.startup_height_lower(stage),self.c['startup_reference_z_max_m'],
                        height_barrier_rate,self.r['startup_height_barrier_margin_m'],
                        self.r['startup_height_barrier_lookahead_s'])
                    cycle_cost+=height_cost
                    events['reward_startup_height_barrier_cost']=-self.p['dt']*height_cost
                if prelaunch_request_rate>0:
                    request_cost=startup_prelaunch_request_cost(requested_height_velocity,
                        st.startup_preparation_peak,st.phase,st.launched,stage,self.r)
                    cycle_cost+=request_cost
                    events['reward_startup_prelaunch_request_cost']=-self.p['dt']*request_cost
                if self.r.get('startup_ball_spin_cost_per_s',0.)>0:
                    spin_cost=jnp.where(toss_first_catch,0.,startup_ball_spin_cost(ball_spin,st.phase,self.r))
                    cycle_cost+=spin_cost
                    events['reward_startup_ball_spin_cost']=-self.p['dt']*spin_cost
                if self.r.get('passing_ball_spin_cost_per_s',0.)>0:
                    spin_cost=passing_ball_spin_cost(ball_spin,st.phase,st.handoffs,self.r)
                    cycle_cost+=spin_cost
                    events['reward_passing_ball_spin_cost']=-self.p['dt']*spin_cost
                if self.r.get('startup_xy_anchor_per_s',0.)>0 or self.r.get('startup_autonomous_xy_anchor_rates_per_s',[]):
                    # A detached flight has not completed a return yet. This
                    # counts actual self returns without changing task state.
                    confirmed=jnp.maximum(st.flight_id-st.flight_active.astype(jnp.int32),0)
                    anchor_cost=startup_xy_anchor_cost(err[0],st.phase,confirmed,
                        self.r['startup_xy_anchor_early_hits'],self.r['startup_xy_anchor_per_s'],
                        self.r['startup_xy_anchor_late_per_s'],self.r['startup_xy_anchor_deadband_m'],
                        self.r['startup_xy_anchor_scale_m'])
                    if self.r.get('startup_autonomous_xy_anchor_rates_per_s',[]):
                        anchor_cost=jnp.where(is_autonomous_stage(stage),physical_launch[1],anchor_cost)
                    anchor_cost=jnp.where(toss_first_catch,0.,anchor_cost)
                    cycle_cost+=anchor_cost
                    events['reward_startup_xy_anchor_cost']=-self.p['dt']*anchor_cost
                if self.r.get('startup_right_stability_cost_per_s',0.)>0:
                    startup_cycle=jnp.where((st.phase==0)&(~toss_first_catch),cycle_stability_cost(
                        racket_linear[0],racket_angular[0],d.site_xmat[self.sites[0],:,2],jnp.array([0.,0.,1.]),
                        self.r['startup_right_stability_cost_per_s'],
                        linear_tail=self.r.get('startup_right_stability_linear_tail',False)),0.)
                    cycle_cost+=startup_cycle
                    events['reward_startup_right_stability_cost']=-self.p['dt']*startup_cycle
                if any(self.r.get(key,0.)>0 for key in ('startup_right_angular_cost_per_s',
                        'startup_right_flatness_cost_per_s','startup_right_horizontal_cost_per_s')):
                    parts=startup_right_stability_components(racket_linear[0],racket_angular[0],
                        d.site_xmat[self.sites[0],:,2],st.phase,self.r)
                    # Exempt incoming catch & first recovery bounce of a human toss so paddle can freely tilt up to 26 deg!
                    parts=jnp.where(toss_first_catch,jnp.zeros_like(parts),parts)
                    cycle_cost+=jnp.sum(parts)
                    events['reward_startup_right_stability_cost']=-self.p['dt']*jnp.sum(parts)
                    for i,term in enumerate(('angular','flatness','horizontal')):
                        events['reward_startup_right_'+term+'_cost']=-self.p['dt']*parts[i]
                if self.r.get('passing_cycle_stability_cost_per_s',0.)>0:
                    # Keep the learned impact tilt free. A nominal impulse
                    # normal is not the measured contact normal under friction;
                    # pulling to it can create an unnecessary post-hit return.
                    # Quadratic speed penalizes compressing the same redundant
                    # rotation or horizontal travel into a shorter interval.
                    cycle_eligible=stability_active&bootstrap_cycle_motion_eligible(st,stage,self.r)
                    quadratic=quadratic_cycle
                    if quadratic and cycle_linear_tail_handoffs:
                        quadratic=~(is_full_task_stage(stage)&(st.handoffs<cycle_linear_tail_handoffs))
                    parts=jnp.where(cycle_eligible,cycle_motion_cost_parts(
                        racket_linear,racket_angular,self.r['passing_cycle_stability_cost_per_s'],
                        angular_multiplier=self.r.get('passing_cycle_angular_multiplier',1.),linear_tail=True,
                        quadratic=quadratic,
                        xy_deadband=self.r.get('passing_cycle_xy_deadband_m_s',.03),
                        xy_scale=self.r.get('passing_cycle_xy_scale_m_s',.075),
                        angular_deadband=self.r.get('passing_cycle_angular_deadband_rad_s',.1),
                        angular_scale=self.r.get('passing_cycle_angular_scale_rad_s',.35)),jnp.zeros(2))
                    if self.r.get('passing_recovery_exempt_motion_cost',False):
                        parts=parts.at[0].set(jnp.where(st.flight_short_perturbed,0.,parts[0]))
                    passing_cycle=jnp.sum(parts)
                    cycle_cost+=passing_cycle
                    events['reward_passing_cycle_stability_cost']=-self.p['dt']*passing_cycle
                    events['reward_passing_cycle_xy_cost']=-self.p['dt']*parts[0]
                    events['reward_passing_cycle_angular_cost']=-self.p['dt']*parts[1]
                joint_ready_cost=jnp.asarray(0.)
                if self.r.get('passing_joint_readiness_cost_per_s',0.)>0:
                    joint_ready_cost=passing_joint_readiness_cost(q,self.passing_prepare,st.phase,st.handoffs,
                        self.r['idle_joint_scale_rad'],self.r['passing_joint_readiness_cost_per_s'])
                    events['reward_passing_joint_readiness_cost']=-self.p['dt']*joint_ready_cost
                idle_readiness=idle_readiness_cost(st.phase,prepare,racket_angular[idle],
                    self.r.get("idle_angular_scale_rad_s",6.8),self.r.get("idle_cost_mode","joint_prepare"))
                startup_motion_cost = jnp.asarray(0.)
                startup_motion_rate = self.r.get("startup_left_motion_cost_per_s", 0.)
                if startup_motion_rate > 0:
                    left_velocity = d.qvel[self.dqids].reshape(2, 7)[1]
                    left_offset = sites[1] - self.prepared_left_site
                    startup_motion_cost = jnp.where(st.phase == 0,
                        startup_left_motion_cost(left_offset, left_velocity, startup_motion_rate), 0.)
                    idle_readiness = jnp.where(st.phase == 0, 0., idle_readiness)
                passing_tilt_cost = jnp.asarray(0.)
                passing_tilt_rate = self.r.get("passing_outward_tilt_cost_per_s", 0.)
                passing_travel_cost = self.r.get("passing_outward_travel_cost", 0.)
                if passing_tilt_rate > 0 or passing_travel_cost > 0:
                    # A real detached ball identifies the sending arm. Contact
                    # or the next receiver's preparation never incurs this term.
                    sender = jnp.maximum(st.flight_sender, 0)
                    sender_waiting = ((st.phase == 1) & (st.flight_phase == 1) & st.flight_active
                                      & (st.flight_sender == idle) & ~st.contact[sender])
                    normal = d.site_xmat[self.sites[sender], :, 2]
                    passing_tilt_cost = jnp.where(sender_waiting,
                        outward_tilt_cost(normal, sender, st.flight_age, passing_tilt_rate,
                                          racket_angular[sender], passing_travel_cost), 0.)
                midline_cost = jnp.asarray(0.)
                waiting_cost = jnp.asarray(0.)
                pose_cost = jnp.asarray(0.)
                waiting_rate = self.r.get('waiting_racket_motion_cost_per_s',0.)
                pose_rate=self.r.get('waiting_racket_pose_cost_per_s',0.)
                sender=jnp.maximum(st.flight_sender,0)
                waiting=(st.phase==1)&(st.flight_phase==1)&st.flight_active&(st.flight_sender==idle)&~st.contact[sender]
                if waiting_rate > 0 or pose_rate > 0:
                    waiting_cost=jnp.where(waiting,waiting_racket_motion_cost(
                        racket_linear[sender],racket_angular[sender],st.flight_age,waiting_rate,
                        linear_scale=self.r.get('waiting_racket_linear_scale_m_s',.15),
                        angular_scale=self.r.get('waiting_racket_angular_scale_rad_s',1.)),0.)
                    if pose_rate>0:
                        pose_cost=jnp.where(waiting,waiting_racket_pose_cost(sites[sender]-self.waiting_sites[sender],
                            d.site_xmat[self.sites[sender],:,2],self.waiting_normals[sender],st.flight_age,pose_rate),0.)
                        events['reward_waiting_racket_pose_cost']=-self.p['dt']*pose_cost
                impact_hold=jnp.asarray(0.)
                if self.r.get('passing_impact_hold_cost_per_s',0.)>0:
                    impact_hold=passing_impact_hold_cost(sites[sender],d.site_xmat[self.sites[sender],:,2],
                        st.flight_release_site,st.flight_release_normal,waiting,self.r)
                    events['reward_passing_impact_hold_cost']=-self.p['dt']*impact_hold
                receiver_hold_eligible=receiver_normal_hold_eligible(st,stage,stability_active)
                receiver_hold=passing_receiver_normal_hold_cost(d.site_xmat[self.sites[1-sender],:,2],
                    st.flight_release_normal,receiver_hold_eligible,self.r)
                events['reward_passing_receiver_normal_hold_cost']=-self.p['dt']*receiver_hold
                reference_hold=jnp.asarray(0.)
                if reference_hold_rate>0:
                    reference_hold=passing_impact_hold_cost(reference_sites[sender],reference_normals[sender],
                        st.flight_release_site,st.flight_release_normal,waiting,self.r,rate=reference_hold_rate)
                    events['reward_passing_reference_hold_cost']=-self.p['dt']*reference_hold
                startup_reference_xy=jnp.asarray(0.)
                if startup_reference_multiplier>0:
                    # Mirror the existing actual-XY anchor on the integrated
                    # reference. Keep its early/late schedule: simply releasing
                    # the first ball cannot escape the post-launch excursion.
                    confirmed=jnp.maximum(st.flight_id-st.flight_active.astype(jnp.int32),0)
                    # Match the actual-XY reward's phase mask, including the
                    # self-air preparation course before autonomous launch.
                    startup_reference_xy=jnp.where(toss_first_catch,0.,startup_xy_anchor_cost(
                        reference_sites[0]-self.nominal[0],st.phase,confirmed,
                        self.r['startup_xy_anchor_early_hits'],
                        startup_reference_multiplier*self.r['startup_xy_anchor_per_s'],
                        startup_reference_multiplier*self.r['startup_xy_anchor_late_per_s'],
                        self.r['startup_xy_anchor_deadband_m'],self.r['startup_xy_anchor_scale_m']))
                    events['reward_startup_reference_xy_cost']=-self.p['dt']*startup_reference_xy
                startup_reference_z=jnp.asarray(0.)
                if startup_reference_z_rate>0 or prelaunch_reference_z_rate>0:
                    prelaunch=is_autonomous_stage(stage)&~st.launched&(prelaunch_reference_z_rate>0)
                    z_rate=jnp.where(prelaunch,prelaunch_reference_z_rate,startup_reference_z_rate)
                    z_deadband=jnp.where(prelaunch,0.,self.r['startup_reference_z_deadband_m'])
                    # Price ACTUAL physical paddle Z with NO flat cap (strictly non-zero downward
                    # gradient everywhere from 1.26 m down to nominal+deadband; zero RMP-lead penalty!).
                    z_act_cost=startup_reference_height_cost(
                        sites[0,2],self.nominal[0,2],st.phase,z_rate,
                        z_deadband,self.r['startup_reference_z_scale_m'],upward_only=prelaunch)
                    startup_reference_z=jnp.where(st.ep_is_toss&(st.flight_id<=1),0.,z_act_cost)
                    events['reward_startup_reference_z_cost']=-self.p['dt']*startup_reference_z
                if midline_rate > 0:
                    guard = self.guard
                    wrist, sign = guard.wrist, guard.wrist_sign
                    _, _, _, lower, upper = guard.world(d)
                    wrist_margin = jnp.where(sign > 0, lower[wrist], -upper[wrist])
                    closing_speed = 0.
                    if midline_lookahead > 0:
                        _, _, _, previous_lower, previous_upper = guard.world(state.data)
                        previous_margin = jnp.where(sign > 0, previous_lower[wrist], -previous_upper[wrist])
                        closing_speed = (previous_margin - wrist_margin) / self.p["dt"]
                    cost_by_wrist = wrist_midline_approach_cost(
                        wrist_margin - guard.cfg["midline_margin_m"], midline_rate,
                        closing_speed_m_s=closing_speed, lookahead_s=midline_lookahead,
                        width_m=self.r.get("wrist_midline_approach_width_m", .035))
                    midline_cost = jnp.where(st.phase == 1,
                        jnp.max(cost_by_wrist), 0.)
                passing_height_cost=jnp.asarray(0.)
                if passing_height_rate>0:
                    passing_height_cost=passing_height_margin_cost(
                        sites[:,2],racket_linear[:,2],st.phase,
                        self.c['workspace_z_min_m'],self.c['workspace_z_max_m'],
                        passing_height_rate,self.r['passing_height_margin_m'],
                        self.r['passing_height_margin_lookahead_s'],
                        reference_heights=reference_sites[:,2] if use_passing_height_reference else None)
                events['reward_passing_height_margin_cost']=-self.p['dt']*passing_height_cost
                inward_y_cost=jnp.asarray(0.)
                if self.r.get("passing_inward_y_cost_per_s",0.)>0:
                    inward_y_cost=passing_inward_y_cost(
                        ball[1],sites[:,1],self.nominal[0,1],st.phase,
                        self.r["passing_inward_y_cost_per_s"],
                        self.r.get("passing_inward_y_deadband_m",.025),
                        self.r.get("passing_inward_y_scale_m",.040))
                first_pass_idle_hold=jnp.asarray(0.)
                if self.r.get("passing_first_pass_idle_hold_cost_per_s",0.)>0:
                    first_pass_idle_hold=passing_first_pass_idle_hold_cost(
                        sites,racket_linear,st.phase,st.pass_started,st.next_arm,v[2],st.contact,
                        self.r["passing_first_pass_idle_hold_cost_per_s"],
                        self.r.get("passing_first_pass_idle_x_max_m",0.185))
                interception_xy_cost=jnp.asarray(0.)
                if self.r.get("passing_interception_xy_cost_per_s",0.)>0:
                    interception_xy_cost=passing_interception_xy_cost(
                        st,ball,v,sites[st.next_arm],d.site_xmat[self.sites[st.next_arm],:,2],
                        self.nominal[st.next_arm],self.p,self.r,
                        gravity_vec=st.dr_gravity if self.sim2real_enabled else None,
                        air_drag=st.dr_air_drag if self.sim2real_enabled else 0.)
                interception_xy_bonus=jnp.asarray(0.)
                if self.r.get("passing_interception_xy_bonus_per_s",0.)>0:
                    interception_xy_bonus=passing_interception_xy_bonus(
                        st,ball,v,sites[st.next_arm],d.site_xmat[self.sites[st.next_arm],:,2],
                        self.nominal[st.next_arm],self.p,self.r,
                        gravity_vec=st.dr_gravity if self.sim2real_enabled else None,
                        air_drag=st.dr_air_drag if self.sim2real_enabled else 0.)
                # Dense Phase-0 ballistic landing-XY interception shaping during incoming human toss (fid==1)
                # AND first post-catch recovery bounce (fid==2); target clamped within safe catch box (<=0.26m)
                # so the paddle never flies into the 0.34m workspace wall while awaiting high balls!
                toss_z_plane=self.nominal[0,2]+self.p["ball_radius"]+self.p["racket_half_thickness"]
                toss_disc=jnp.maximum(v[2]**2+2.*self.p["gravity"]*(ball[2]-toss_z_plane),0.)
                toss_t_imp=jnp.clip((v[2]+jnp.sqrt(toss_disc))/self.p["gravity"],0.,1.)
                toss_xy_raw=ball[:2]+v[:2]*toss_t_imp
                toss_rel=toss_xy_raw-self.nominal[0,:2]
                toss_rel_n=jnp.sqrt(jnp.sum(toss_rel**2)+1e-12)
                toss_xy_pred=self.nominal[0,:2]+toss_rel*jnp.minimum(1.,0.26/toss_rel_n)
                toss_xy_err=jnp.sqrt(jnp.sum((sites[0,:2]-toss_xy_pred)**2)+1e-12)
                toss_z_err=jnp.abs(sites[0,2]-self.nominal[0,2])
                toss_intercept_rate=jnp.where(
                    st.ep_is_toss&(st.phase==0)&(st.flight_id==1),
                    400.0*jnp.exp(-0.5*(toss_xy_err/0.10)**2)-250.0*jnp.minimum(toss_xy_err,0.40)+60.0*jnp.exp(-0.5*(toss_z_err/0.04)**2),
                    jnp.where(
                        st.ep_is_toss&(st.phase==0)&(st.flight_id==2),
                        260.0*jnp.exp(-0.5*(toss_xy_err/0.08)**2)-160.0*jnp.minimum(toss_xy_err,0.40)+40.0*jnp.exp(-0.5*(toss_z_err/0.04)**2),
                        jnp.where(
                            st.ep_is_toss&(st.phase==0)&(st.flight_id==3),
                            140.0*jnp.exp(-0.5*(toss_xy_err/0.07)**2)-80.0*jnp.minimum(toss_xy_err,0.40)+20.0*jnp.exp(-0.5*(toss_z_err/0.04)**2),
                            0.,
                        ),
                    ),
                )
                interception_xy_bonus=interception_xy_bonus+toss_intercept_rate
                tracking_error_cost=jnp.asarray(0.)
                if self.r.get("passing_tracking_error_cost_per_s",0.)>0:
                    trk_db=float(self.r.get("passing_tracking_error_deadband_rad",0.22))
                    trk_sc=float(self.r.get("passing_tracking_error_scale_rad",0.08))
                    trk_ex=jnp.maximum(jnp.abs(s.qref-q)-trk_db,0.)/trk_sc
                    tracking_error_cost=jnp.where(st.phase==1,self.r["passing_tracking_error_cost_per_s"]*jnp.sum(trk_ex**2),0.)
                events["reward_self_clearance_cost"]=-self.p["dt"]*self_clearance_cost
                events["reward_passing_inward_y_cost"]=-self.p["dt"]*inward_y_cost
                events["reward_passing_first_pass_idle_hold_cost"]=-self.p["dt"]*first_pass_idle_hold
                events["reward_passing_interception_xy_cost"]=-self.p["dt"]*interception_xy_cost
                events["reward_passing_interception_xy_bonus"]=self.p["dt"]*interception_xy_bonus
                events["reward_passing_tracking_error_cost"]=-self.p["dt"]*tracking_error_cost
                left_command_cost=startup_left_command_cost(requested_physical,st.phase,
                    self.r.get("startup_left_command_cost_per_s",0.))
                cost=fixed_cost+self.r["region_cost_per_s"]*region+self.r["idle_cost_per_s"]*idle_readiness+left_command_cost+self.r["startup_cost_per_s"]*(startup&starting)
                phase_reference_cost = jnp.where(state.phase == 0, reference_cost, 0.)
                cost += startup_motion_cost + passing_tilt_cost + midline_cost + passing_height_cost + inward_y_cost + first_pass_idle_hold + interception_xy_cost + tracking_error_cost + phase_reference_cost + waiting_cost + pose_cost + impact_hold + receiver_hold + reference_hold + startup_reference_xy + startup_reference_z + cycle_cost + joint_ready_cost
                events['reward_waiting_racket_motion_cost']=-self.p['dt']*waiting_cost
                events["reward_startup_left_reference_cost"] = -self.p["dt"] * phase_reference_cost
                events["reward_wrist_midline_approach_cost"] = -self.p["dt"] * midline_cost
                events["reward_startup_left_motion_cost"] = -self.p["dt"] * startup_motion_cost
                events["reward_passing_outward_tilt_cost"] = -self.p["dt"] * passing_tilt_cost
                # Raw requests and physical motion stay independently visible.
                startup_exposure=self.p["dt"]*(st.phase==0)
                passing_exposure=self.p["dt"]*(st.phase==1)
                for arm,label in enumerate(('right','left')):
                    events['passing_'+label+'_angular_velocity_squared_s']=passing_exposure*jnp.sum(racket_angular[arm]**2)
                    events['passing_'+label+'_horizontal_velocity_squared_s']=passing_exposure*jnp.sum(racket_linear[arm,:2]**2)
                events['startup_ball_spin_squared_s']=startup_exposure*jnp.sum(ball_spin**2)
                events['passing_ball_spin_squared_s']=passing_exposure*jnp.sum(ball_spin**2)
                events["startup_left_motion_exposure_s"]=startup_exposure
                events['startup_right_angular_velocity_squared_s']=startup_exposure*jnp.sum(racket_angular[0]**2)
                events['startup_right_horizontal_velocity_squared_s']=startup_exposure*jnp.sum(racket_linear[0,:2]**2)
                # Isolate the initial placed stroke and first two returns;
                # twenty seconds of later stable holding cannot dilute this.
                confirmed_returns=jnp.maximum(st.flight_id-st.flight_active.astype(jnp.int32),0)
                early_exposure=startup_exposure*(confirmed_returns<=2)
                events['startup_early_motion_exposure_s']=early_exposure
                events['startup_early_right_xy_squared_s']=early_exposure*jnp.sum((sites[0,:2]-self.nominal[0,:2])**2)
                normals=d.site_xmat[self.sites,:,2]
                normal_spin=jnp.dot(racket_angular[0],normals[0])
                events['startup_right_spin_velocity_squared_s']=startup_exposure*normal_spin**2
                events['startup_right_normal_velocity_squared_s']=startup_exposure*jnp.sum(jnp.cross(racket_angular[0],normals[0])**2)
                tilt=jnp.arctan2(jnp.linalg.norm(jnp.cross(normals,self.prepared_normals),axis=-1),
                                 jnp.sum(normals*self.prepared_normals,axis=-1))
                events['startup_racket_tilt_squared_s']=startup_exposure*tilt**2
                events["startup_left_command_squared_s"]=startup_exposure*jnp.mean(requested_physical.reshape(2,7)[1]**2)
                events["startup_left_velocity_squared_s"]=startup_exposure*jnp.mean(d.qvel[self.dqids].reshape(2,7)[1]**2)
                if hasattr(self, 'prepared_left_site'):
                    events['startup_left_displacement_squared_s']=startup_exposure*jnp.sum((sites[1]-self.prepared_left_site)**2)
                events["passing_idle_motion_exposure_s"]=passing_exposure
                events["passing_idle_angular_velocity_squared_s"]=passing_exposure*jnp.sum(racket_angular[idle]**2)
                events['passing_idle_linear_velocity_squared_s']=passing_exposure*jnp.sum(racket_linear[idle]**2)
                # Keep the original whole-flight diagnostics. This separate
                # measure starts where the waiting reward has fully ramped up;
                # a calibrated dissipative impact requires real follow-through.
                waiting_exposure=self.p['dt']*waiting*(st.flight_age>=WAITING_SETTLE_S)
                events['passing_waiting_motion_exposure_s']=waiting_exposure
                events['passing_waiting_angular_velocity_squared_s']=waiting_exposure*jnp.sum(racket_angular[idle]**2)
                events['passing_waiting_linear_velocity_squared_s']=waiting_exposure*jnp.sum(racket_linear[idle]**2)
                # Include the complete detached interval, including the first
                # 140 ms omitted by the settled-velocity diagnostic. A quick
                # upright return must remain visible even if it then stops.
                hold_exposure=self.p['dt']*waiting
                release_angle=jnp.arctan2(jnp.linalg.norm(jnp.cross(
                    normals[sender],st.flight_release_normal)),jnp.dot(normals[sender],st.flight_release_normal))
                events['passing_hold_exposure_s']=hold_exposure
                events['passing_hold_normal_change_squared_s']=hold_exposure*release_angle**2
                events['passing_hold_xy_excursion_squared_s']=hold_exposure*jnp.sum((sites[sender,:2]-st.flight_release_site[:2])**2)
                idle_normal=d.site_xmat[self.sites[idle], :, 2]
                outward_angle=jnp.maximum(jnp.arctan2(jnp.where(idle==0,-1.,1.)*idle_normal[0],idle_normal[2]),0.)
                events['passing_outward_angle_squared_s']=passing_exposure*outward_angle**2
                events["reward_startup_left_command_cost"]=-self.p["dt"]*left_command_cost
                events["reward_idle_readiness_cost"]=-self.p["dt"]*self.r["idle_cost_per_s"]*idle_readiness
                offset=jnp.array([0.,0.,self.p["ball_radius"]+self.p["racket_half_thickness"]])
                receiving_rate,angle,receiving,error,valid_intercept=receiving_guidance(st,ball,v,
                    sites[st.next_arm],d.site_xmat[self.sites[st.next_arm],:,2],self.nominal,
                    stage,self.t,self.p,self.r,site_velocity=racket_linear[st.next_arm])
                self_interception_cost=jnp.asarray(0.)
                if self.r.get('self_interception_error_per_s',0.)>0:
                    eligible=(st.phase==0)&receiving
                    if self.r.get('self_interception_error_scope','all')=='placed_first_flight':
                        eligible=eligible&is_autonomous_stage(stage)&st.flight_active&(
                            st.flight_phase==0)&(st.flight_id==1)
                    self_interception_cost=jnp.where(eligible,self_interception_error_cost(
                        ball,v,sites[st.next_arm],self.nominal[st.next_arm],self.p,self.r),0.)
                events['reward_self_interception_error']=self.p['dt']*self_interception_cost
                first_interception=jnp.asarray(0.)
                if self.r.get('first_pass_interception_cost_per_s',0.)>0:
                    first_interception=first_pass_interception_cost(st,ball,v,sites[st.next_arm],
                        d.site_xmat[self.sites[st.next_arm],:,2],stage,self.t,self.p,self.r,
                        self.c['workspace_z_min_m'])
                events['reward_first_pass_interception_error']=-self.p['dt']*first_interception
                if self.r.get('first_left_interception_x_cost_per_s',0.)>0:
                    left_interception=first_left_interception_x_cost(st,ball,v,sites[1],
                        self.nominal[1],stage,self.p,self.r)
                    events['reward_first_left_interception_x_error']=-self.p["dt"]*left_interception
                # Keep passing quality diagnostics separate from startup hints.
                exposure=jax.nn.one_hot(st.next_arm,2)*receiving*(st.phase==1)*self.p["dt"]
                events["receiver_alignment_exposure_s"]=exposure
                events["receiver_alignment_angle_deg_s"]=exposure*angle
                valid_exposure=exposure*valid_intercept
                events["receiver_intercept_error_integral"]=valid_exposure*error
                events["receiver_intercept_exposure_s"]=valid_exposure
                events["receiver_intercept_invalid_s"]=exposure*~valid_intercept
                flight_rate=self.r["flight_guidance_per_s"]*airborne_guidance(st,ball,v,self.nominal,self.kernel(stage),self.t,self.p,
                    self.r["flight_target_scale_m"],self.r["height_guidance_min_sigma_m"],stage=stage)
                placed=self.nominal[0,2]+offset[2]
                predicted=ball[2]+jnp.maximum(v[2],0.)**2/(2*self.p["gravity"])
                eligible=startup_progress_eligible(st,stage,v[2])
                trajectory=startup_trajectory_quality(ball,v,self.nominal[0],self.p,
                    self.r["self_intercept_scale_m"])
                launch_target=self_apex_target(jnp.asarray(1),stage,self.t)
                launch_speed=jnp.sqrt(2*self.p["gravity"]*(launch_target-placed))
                preparation=jnp.asarray(0.)
                if preparation_fraction>0:
                    preparation=startup_preparation_progress(reference_sites[0,2],ball,sites[0],
                        d.site_xmat[self.sites[0],:,2],st.contact[0],st.phase,st.launched,stage,
                        self.nominal[0],self.p,self.r)
                preparation_progress_credit=self.r['startup_lift_progress_gain']*jnp.maximum(preparation-st.startup_preparation_peak,0.)
                impulse_gain=self.r['startup_lift_progress_gain']*(1-preparation_fraction)
                peak,impulse_progress_credit=startup_lift_progress(st.startup_lift_peak,predicted,placed,
                    launch_target,eligible,impulse_gain,trajectory,v[2]/launch_speed,
                    height_eligible=(self.r.get('startup_lift_progress_mode','height_velocity')!='impulse')|st.launched)
                startup_progress=preparation_progress_credit+impulse_progress_credit
                st=st._replace(startup_lift_peak=peak,
                    startup_preparation_peak=jnp.maximum(st.startup_preparation_peak,preparation))
                actual_safe=self.guard.valid(d,self.c["clearance_failure_m"])
                actual_safe=actual_safe&((st.phase!=0)|self.guard.startup_height_valid(d,lower=self.startup_height_lower(stage)))
                joint_safe=jnp.all(q>=self.qmin-.01)&jnp.all(q<=self.qmax+.01)
                joint_safe=joint_safe&jnp.all(jnp.abs(d.qvel[self.dqids].reshape(2,7))<=self.vmax*self.c["velocity_tracking_margin"])
                forbidden=self.guard.ball_forbidden(d,ball,self.p["ball_radius"])
                finite=jnp.all(jnp.isfinite(d.qpos))&jnp.all(jnp.isfinite(d.qvel))
                dropped=(ball[2]<self.t["ball_floor_m"])|(ball[2]>self.t["ball_ceiling_m"])|jnp.any(jnp.abs(ball[:2])>self.t["ball_xy_limit_m"])
                reached=self.goal_reached(st,stage)
                startup_timeout=startup&(st.phase==0)&(st.stable_time_ticks==0)&(st.elapsed_ticks>=round(self.t["startup_timeout_s"]/self.p["dt"]))&~reached
                # Air-delivery first catch also needs progress within the same bound.
                timeout=self.handoff_timed_out(st,stage)
                safety=~actual_safe|~joint_safe|~finite|forbidden
                failure=safety|dropped|wrong|startup_timeout|timeout
                succeeded,preparation_credit=self.completion(st,stage,failure)
                events["reward_self_preparation_success"]=preparation_credit
                transition_credit=self.startup_transition_credit(state,st,stage,failure)
                events["reward_startup_stable_transition"]=transition_credit
                stable_closed=(state.stable_time_ticks==0)&(st.stable_time_ticks>0)&~failure
                quiet_gain = self.r.get("startup_left_quiet_bonus", 0.)
                quiet_credit = jnp.asarray(0.)
                if quiet_gain > 0:
                    tracking = (state.phase == 0) & (state.stable_time_ticks == 0)
                    distance = jnp.linalg.norm(sites[1] - self.prepared_left_site)
                    speed_sq = jnp.mean(d.qvel[self.dqids].reshape(2, 7)[1]**2)
                    st = st._replace(
                        startup_left_peak_m=jnp.maximum(state.startup_left_peak_m,
                                                        jnp.where(tracking, distance, 0.)),
                        startup_left_velocity_sq_s=state.startup_left_velocity_sq_s
                            + jnp.where(tracking, self.p["dt"] * speed_sq, 0.),
                    )
                    # Full task requires an actual round trip before payment.
                    # Preparation already has its own legitimate stable event.
                    first_round_trip = is_full_task_stage(stage) & (state.handoffs < 2) & (st.handoffs >= 2)
                    eligible_quiet = (stable_closed & is_preparation_stage(stage)) | (first_round_trip & ~failure)
                    mean_sq = st.startup_left_velocity_sq_s / jnp.maximum(st.stable_time, self.p["dt"])
                    quiet_credit = startup_left_quiet_credit(st.startup_left_peak_m, mean_sq,
                                                            eligible_quiet, quiet_gain)
                events["reward_startup_left_quiet"] = quiet_credit
                events["startup_stable_count"]=stable_closed.astype(jnp.float32)
                events["startup_stable_time_sum_s"]=jnp.where(stable_closed,st.elapsed,0.)
                stable_apices=st.stable_heights
                hold_apex=((self.preparation_hold_ticks(stage)>0)&(state.stable_time_ticks>0)).astype(jnp.float32)*events['self_apex_count']
                events['startup_stable_apex_sum']=jnp.where(stable_closed,jnp.sum(stable_apices),0.)+hold_apex*st.flight_height
                events['startup_stable_apex_count']=jnp.where(stable_closed,jnp.sum(st.stable_valid),0.)+hold_apex
                events['startup_stable_apex_in_band']=jnp.where(stable_closed,jnp.sum(
                    st.stable_valid*(stable_apices>=self.t['apex_band_m'][0])*(stable_apices<=self.t['apex_band_m'][1])),0.)+hold_apex*((st.flight_height>=self.t['apex_band_m'][0])&(st.flight_height<=self.t['apex_band_m'][1]))
                held_done=succeeded&(self.preparation_hold_ticks(stage)>0)
                events['preparation_hold_count']=held_done.astype(jnp.float32)
                events['preparation_hold_time_sum_s']=jnp.where(held_done,(st.elapsed_ticks-st.stable_time_ticks)*self.p['dt'],0.)
                events['preparation_hold_failed_count']=(failure&(self.preparation_hold_ticks(stage)>0)&(state.stable_time_ticks>0)).astype(jnp.float32)
                events["startup_failure_count"]=(failure&startup&(state.phase==0)&(state.stable_time_ticks==0)).astype(jnp.float32)
                launch_quality_credit=preparation_launch_quality_reward(st.first_launch_height,succeeded,stage,
                    self.t["apex_target_m"],self.r["self_preparation_launch_quality_bonus"],
                    self.r["self_preparation_launch_height_scale_m"])
                events["reward_self_preparation_launch_quality"]=launch_quality_credit
                terminal=failure|succeeded
                failure_code=jnp.where(~finite,8,jnp.where(forbidden,7,jnp.where(~joint_safe,6,jnp.where(~actual_safe,5,jnp.where(wrong,4,jnp.where(startup_timeout,3,jnp.where(timeout,2,1)))))))
                ordinary_cost=jnp.where(state.phase==0,self.r.get('self_failure_cost',self.r['failure_cost']),self.r['failure_cost'])
                safety_cost=jnp.where(state.phase==0,self.r.get('self_safety_failure_cost',self.r['safety_failure_cost']),self.r['safety_failure_cost'])
                penalty=(jnp.where(safety,safety_cost,ordinary_cost)*failure
                         -events['reward_self_contact_center_excess']-events['reward_passing_contact_center_excess']
                         -events['reward_bootstrap_departure_spin_cost']
                         -events['reward_passing_apex_margin_cost'])
                motion_baseline_eligible=stability_active&st.flight_active&(st.flight_phase==1)&~jnp.any(st.contact)&~failure
                motion_baseline=self.p['dt']*self.r.get('passing_cycle_stability_baseline_per_s',0.)*motion_baseline_eligible.astype(jnp.float32)
                events['reward_passing_cycle_baseline']=motion_baseline
                positive_main=jnp.where(failure,0.,main)+preparation_credit+launch_quality_credit+transition_credit+quiet_credit+motion_baseline
                velocity_guide=jnp.where(failure,0.,events["reward_velocity_guidance"])
                launch_velocity_credit=self.p['dt']*physical_launch[0]
                launch_velocity_credit=jnp.where(failure,jnp.minimum(launch_velocity_credit,0.),launch_velocity_credit)
                events['reward_startup_launch_velocity']=launch_velocity_credit
                startup_progress=jnp.where(failure,0.,startup_progress)
                events["reward_velocity_guidance"]=velocity_guide
                for term in ('reward_departure_height_guidance','reward_departure_landing_guidance',
                             'reward_departure_center_guidance','passing_ballistic_departures',
                             'passing_predicted_apex_sum','passing_landing_valid_count','passing_landing_error_sum',
                             'passing_departure_face_quality_sum','first_pass_departure_count','first_pass_predicted_apex_sum',
                             'reward_first_pass_height_error','reward_first_pass_trajectory','reward_bootstrap_return_xy_error','reward_bootstrap_return_progress','reward_bootstrap_second_return_progress',
                             'second_right_return_y_prediction_sum','second_right_return_y_prediction_count','second_right_return_y_inward_count',
                             'first_pass_trajectory_count','first_pass_trajectory_landing_valid_count',
                             'first_pass_trajectory_landing_error_sum'):
                    events[term]=jnp.where(failure,0.,events[term])
                for term in ('reward_self_departure_lateral_error','reward_self_departure_height_error','self_departure_lateral_error_count',
                             'self_departure_lateral_velocity_error_squared_sum',
                             'reward_self_departure_height_guidance','reward_self_departure_landing_guidance',
                             'reward_self_departure_center_guidance','self_ballistic_departures',
                             'self_departure_predicted_apex_sum','self_departure_landing_valid_count',
                             'self_departure_landing_error_sum','self_departure_nominal_xy_error_sum'):
                    events[term]=jnp.where(failure,0.,events[term])
                events["reward_startup_progress"]=startup_progress
                events['reward_startup_preparation']=jnp.where(failure,0.,preparation_progress_credit)
                events['reward_startup_impulse']=jnp.where(failure,0.,impulse_progress_credit)
                events['startup_first_departure_quality_sum']=jnp.where(failure,0.,events['startup_first_departure_quality_sum'])
                events['reward_self_apex_event']=jnp.where(failure,jnp.minimum(events['reward_self_apex_event'],0.),events['reward_self_apex_event'])
                guide=(self.p["dt"]*(receiving_rate+flight_rate+interception_xy_bonus)+velocity_guide+startup_progress+launch_velocity_credit+
                       events['reward_self_apex_event']+
                       events['reward_first_pass_height_error']+events['reward_first_pass_trajectory']+events['reward_bootstrap_return_xy_error']+events['reward_bootstrap_return_progress']+events['reward_bootstrap_second_return_progress']+
                       events['reward_self_departure_lateral_error']+events['reward_self_departure_height_error']+
                       events['reward_self_interception_error']+events['reward_first_pass_interception_error']+
                       events['reward_first_left_interception_x_error'])
                reward=positive_main+guide-self.p["dt"]*cost-penalty
                events["failure_counts"]=jax.nn.one_hot(failure_code,9)*failure
                events["failed_flights"]=jax.nn.one_hot(jnp.maximum(st.flight_sender,0),2)*failure*st.flight_active*(st.flight_phase==1)
                events["reward_main"]=positive_main
                for term in ("reward_handoff","reward_height","reward_bootstrap_handoff_progress","reward_first_handoff_center","reward_passing_quiet_contact","reward_height_floor_withheld","reward_self","reward_self_sustain","reward_self_center","reward_self_precision_height","reward_self_height","reward_launch","reward_startup_first_departure"):
                    events[term]=jnp.where(failure,0.,events[term])
                events["reward_cost"]=-self.p["dt"]*cost-penalty
                events["reward_flight_guidance"]=self.p["dt"]*flight_rate
                events["reward_receiving_guidance"]=self.p["dt"]*receiving_rate*(st.phase==1)
                events["reward_self_receiving_guidance"]=self.p["dt"]*receiving_rate*(st.phase==0)
                merged=jax.tree_util.tree_map(lambda a,b:a+b,metrics,events)
                return st,total+reward,terminal,succeeded,merged
            return jax.lax.cond(done,lambda _:carry,advance,operand=None),None
        init=(s,jnp.asarray(0.),jnp.asarray(False),jnp.asarray(False),empty_metrics())
        (s,reward,done,success,metrics),_=jax.lax.scan(micro,init,(qhist,qdhist))
        ball,ball_vel=self.ball(s)
        if self.sim2real_enabled and self.d455_camera_enabled:
            new_cam,seen,age,fresh,_=step_camera_observation_jax(
                noise_key,s.d455_cam_state,ball,ball_vel,self.d455_cam_cfg)
            dr_ring=s.dr_ball_ring
            next_refresh_phase=s.refresh_phase
        else:
            refresh=s.refresh_phase+int(self.t["observation_hz"])
            fresh=refresh>=self.policy_hz
            if self.sim2real_enabled:
                noisy_ball=ball+s.dr_ball_bias+s.dr_noise_std*jax.random.normal(noise_key,(3,),dtype=jnp.float32)
                dr_ring=jnp.roll(s.dr_ball_ring,1,axis=0).at[0].set(noisy_ball)
                seen=jnp.where(fresh,dr_ring[s.dr_lag_steps],s.ball_history[0])
            else:
                seen=jnp.where(fresh,ball,s.ball_history[0])
            age=jnp.where(fresh,0.,s.age_history[0]+self.dt)
            new_cam=s.d455_cam_state
            next_refresh_phase=refresh-fresh.astype(jnp.int32)*self.policy_hz
        next_tracker=s.ball_tracker
        if self.sim2real_enabled and self.sim2real_ball_tracker_enabled:
            next_tracker,seen,age=step_ball_tracker_jax(s.ball_tracker,seen,age,fresh,dt_ctrl=self.dt)
        history=jnp.roll(s.ball_history,1,axis=0).at[0].set(seen)
        ages=jnp.roll(s.age_history+self.dt,1).at[0].set(age)
        s=s._replace(previous_action=executed,ball_history=history,age_history=ages,
                     observed=fresh,refresh_phase=next_refresh_phase,d455_cam_state=new_cam,
                     ball_tracker=next_tracker)
        if self.sim2real_enabled:
            next_arm_ring=jnp.roll(s.dr_next_arm_ring,1).at[0].set(s.next_arm)
            s=s._replace(dr_ball_ring=dr_ring,dr_next_arm_ring=next_arm_ring,dr_rng=next_dr_rng)
        if self.sim2real_enabled and float(self.t.get("sim2real_episode_duration_s",0.))>0.:
            phi=jnp.where(done&~(success&is_full_task_stage(stage)),0.,self.potential(s,stage))
        else:
            phi=jnp.where(done,0.,self.potential(s,stage))
        shaping=self.r["potential_scale"]*(self.settings["gamma"]*phi-oldphi)
        reward+=shaping
        metrics["reward_shaping"]=shaping
        s=s._replace(phi=phi,episode_return=s.episode_return+reward)
        done_f=done.astype(jnp.float32); succ_f=success.astype(jnp.float32)
        metrics["episodes"]=done_f;metrics["successes"]=succ_f
        metrics["placed_episodes"]=done_f*(~s.ep_is_toss);metrics["placed_successes"]=succ_f*(~s.ep_is_toss)
        metrics["toss_episodes"]=done_f*s.ep_is_toss;metrics["toss_successes"]=succ_f*s.ep_is_toss
        metrics["mocap_episodes"]=done_f*s.ep_is_mocap;metrics["mocap_successes"]=succ_f*s.ep_is_mocap
        metrics["cam_episodes"]=done_f*(~s.ep_is_mocap);metrics["cam_successes"]=succ_f*(~s.ep_is_mocap)
        metrics["return_sum"]=jnp.where(done,s.episode_return,0.);metrics["duration_sum"]=jnp.where(done,s.elapsed,0.)
        metrics["episode_handoffs_sum"]=jnp.where(done,s.handoffs.astype(jnp.float32),0.)
        metrics["episode_handoffs_max"]=metrics["episode_handoffs_sum"]
        metrics["projection_sum"]=projection;metrics["clearance_min"]=gap;metrics["self_clearance_min"]=self_gap
        # Reset after computing terminal potential/reward; never shape across reset.
        if self.sim2real_enabled:
            s=jax.lax.cond(done,lambda _:self.reset(
                s.lane,stage,key=reset_key,warm_w=s.dr_warm_w,dr_scale=s.dr_scale,vff_scale=s.dr_vff_scale,
                cam_scale=s.dr_cam_scale,wind_max=s.dr_wind_max,toss_prob=s.dr_toss_prob,toss_scale=s.dr_toss_scale,
            ),lambda _:s,operand=None)
        else:
            s=jax.lax.cond(done,lambda _:self.reset(s.lane,stage),lambda _:s,operand=None)
        obs,critic=self.observe(s)
        return s,obs,critic,reward,done,metrics
