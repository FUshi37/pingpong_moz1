"""MJX Sim-to-Real environment for straight-line (+/-X, +/-Y) mobile juggling with Way-B launch.

Combines:
  - Way-B placed-start autonomous launch -> 5 consecutive stable stationary hits (V321 / 2arms)
  - Bounded straight-line +/-X, +/-Y, L-corridor, and diagonal maneuvers within max_travel_m = 2.0 m
  - Full Dec-2026 MOZ1 hardware physics: V98 9.5 mm fore-rubber offset, hollow ball I = 2/3 m R^2,
    1 kHz recovered RMP (P_warm, FP32 HIGHEST), servo velocity feedforward +(Kv/Kp)*qd_ref,
    24-sweep CBF workspace & relative roll/pitch safety projection (+/-5 deg launch, +/-15 deg mobile),
    calibrated 42.6 ms base pure delay ring + FOPDT + 2.2 Hz chassis sway + static floor tilt,
    90.9 Hz held-position Mocap + Odom noise/delay/bias/occlusion DR, oblique rubber grip & edge COR
  - Deployable 81-D actor observation (8-frame held Mocap pos + age, zero finite-diff ball vel spikes)
    + 20 Hz (32 x 31) interaction history H_t for 1D-TCN latent z_t and 5-D online physics decoding.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np

from pingpong_controller.control.recovered_rmp_jax import (
    JointRMPParams,
    init_joint_rmp_state,
    joint_rmp_step,
)
from pingpong_controller.deployment.d455_ball_tracker import (
    init_ball_tracker_jax,
    step_ball_tracker_jax,
)
from pingpong_controller.simulation.d455_camera_model import (
    D455CameraConfig,
    LEGACY_T_WORLD_IR1,
    SCHEME_A_T_WORLD_IR1,
    compute_head_local_ir1,
    init_mobile_camera_state_jax,
    step_mobile_camera_observation_jax,
)

from .safety import SingleArmSafetyGuard, project_single_arm_qvel_jax
from .spec import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    BALL_HIST_FRAMES,
    CRITIC_OBS_DIM,
    HIST_FEAT_DIM,
    HIST_LEN,
    HIST_STRIDE,
    PHYS_ID_DIM,
    explicit_ball_features_enabled,
)


def steady_state_rmp_covariance(
    dt_s: float,
    servo_steps: int,
    delay_steps: int,
    process_var: float,
    measure_var: float,
) -> np.ndarray:
    """Compute exact 200 Hz steady-state Kalman covariance (P_warm) matching joint_rmp_step."""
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
                S = P[0, 0] + R
                K = P[:, 0] / S
                L = I - np.outer(K, H)
                P = L @ P @ L.T + R * np.outer(K, K)
    return P.astype(np.float32)


def _quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
    w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
    return jnp.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=jnp.float32,
    )


def _body_tilt_geom_quat(base_quat: jax.Array, r_wb: jax.Array, tx_rad: jax.Array, ty_rad: jax.Array) -> jax.Array:
    """Tilt physical paddle collision geom normal by base-frame (tx toward +X, ty toward +Y)."""
    cx, sx = jnp.cos(tx_rad), jnp.sin(tx_rad)
    cy, sy = jnp.cos(ty_rad), jnp.sin(ty_rad)
    ry = jnp.array([[cx, 0.0, sx], [0.0, 1.0, 0.0], [-sx, 0.0, cx]], dtype=jnp.float32)
    rx = jnp.array([[1.0, 0.0, 0.0], [0.0, cy, sy], [0.0, -sy, cy]], dtype=jnp.float32)
    r_local = jnp.matmul(
        jnp.matmul(r_wb.T, jnp.matmul(ry, rx, precision=jax.lax.Precision.HIGHEST), precision=jax.lax.Precision.HIGHEST),
        r_wb,
        precision=jax.lax.Precision.HIGHEST,
    )
    w = 0.5 * jnp.sqrt(jnp.maximum(1.0 + r_local[0, 0] + r_local[1, 1] + r_local[2, 2], 1e-8))
    inv4w = 0.25 / jnp.maximum(w, 1e-6)
    q_local = jnp.array(
        [
            w,
            (r_local[2, 1] - r_local[1, 2]) * inv4w,
            (r_local[0, 2] - r_local[2, 0]) * inv4w,
            (r_local[1, 0] - r_local[0, 1]) * inv4w,
        ],
        dtype=jnp.float32,
    )
    q_local = q_local / jnp.maximum(jnp.linalg.norm(q_local), 1e-8)
    out = _quat_mul(q_local, base_quat)
    return out / jnp.maximum(jnp.linalg.norm(out), 1e-8)


class DRParams(NamedTuple):
    """Per-episode Dec-2026 MOZ1 Sim-to-Real physical & sensor DR parameters."""

    is_stationary_anchor: jax.Array
    is_real_twin: jax.Array
    mount_roll: jax.Array
    mount_pitch: jax.Array
    racket_quat: jax.Array
    contact_damp: jax.Array
    pair_friction: jax.Array
    pair_solreffriction: jax.Array
    edge_cor_drop: jax.Array
    air_drag: jax.Array
    aero_acc_xy: jax.Array
    gravity: jax.Array
    rmp_kp_mult: jax.Array
    rmp_kd_mult: jax.Array
    rmp_hold_prob: jax.Array
    vff_scale: jax.Array
    base_delay_steps: jax.Array
    base_tc_scale: jax.Array
    sway_scale: jax.Array
    floor_tilt: jax.Array
    ball_bias: jax.Array
    mocap_noise_std: jax.Array
    mocap_lag_steps: jax.Array
    odom_scale: jax.Array
    odom_lag_steps: jax.Array
    occ_start_step: jax.Array
    occ_end_step: jax.Array
    wheel_slip: Any = 0.0
    obs_drop_prob: Any = 0.0
    shock_step: Any = 999999
    shock_roll: Any = 0.0
    shock_pitch: Any = 0.0
    shock_racket_quat: Any = None
    shock_contact_damp: Any = 0.228086
    shock_aero_acc_xy: Any = None
    pd_scale: Any = 1.0
    arm_lag_ticks: Any = 0
    unannounced_rev: Any = False
    shock_delay_s: Any = 9999.0


class MobileStraightState(NamedTuple):
    """Full resumable per-lane state (batched over n_envs via vmap)."""

    data: Any
    rmp: Any
    qref: jax.Array
    delay_ring: jax.Array
    vel_delay_ring: jax.Array
    delay_tick: jax.Array
    previous_action: jax.Array

    # Base kinematics, pure-delay command buffer, sway & maneuver program
    base_x: jax.Array
    base_y: jax.Array
    base_psi: jax.Array
    base_vx: jax.Array
    base_vy: jax.Array
    base_wz: jax.Array
    base_ax: jax.Array
    base_ay: jax.Array
    base_cmd_ring: jax.Array      # (14, 3) @ 200 Hz -> 0..65 ms pure base delay
    odom_vel_ring: jax.Array      # (6, 3) @ 200 Hz -> 0..25 ms odom latency
    sway_ang: jax.Array           # (2,) dynamic chassis [roll, pitch]
    sway_vel: jax.Array           # (2,)

    # Straight-line +/-X, +/-Y maneuver program (strictly <= max_travel_m = 2.0 m)
    man_active: jax.Array         # bool: mobile lane vs stationary anchor
    man_pattern: jax.Array        # 0=pure X, 1=pure Y, 2=L-shape X then Y, 3=diagonal
    man_dir_x: jax.Array          # +/-1 or cos(theta)
    man_dir_y: jax.Array          # +/-1 or sin(theta)
    man_v_cruise: jax.Array       # target cruise speed [m/s] (<= 0.35 m/s)
    man_accel: jax.Array          # ramp accel [m/s^2]
    man_leg_dist: jax.Array       # leg length [m] (<= 2.0 m)
    man_pause_s: jax.Array        # pause duration between legs [s]
    man_t_start_s: jax.Array      # mobile start time after phase 0->1 [s]
    man_viabplan_mode: jax.Array  # bool: impact-aligned knot emulation

    # Sensor observation history (90.9 Hz held Mocap position + age, zero finite-diff velocity spikes!)
    ball_hist_world: jax.Array    # (8, 3) held world positions
    age_hist: jax.Array           # (8,) ages [s]
    mocap_ring: jax.Array         # (6, 4) delayed [px, py, pz, timestamp]
    mocap_refresh_phase: jax.Array
    ball_observed: jax.Array
    last_hist_ball_b: jax.Array   # (3,) previous 20 Hz body ball pos for smooth 50 ms delta
    hist_buf: jax.Array           # (32, 31) 20 Hz interaction history for 1D-TCN

    # Upper ViabPlan-Line ballistic target interface
    target_next_xy: jax.Array     # (2,) desired body-frame landing at Hit k+1 [m]
    target_T: jax.Array           # desired flight duration T_{k+1} [s]
    hit_target_xy: jax.Array
    hit_target_T: jax.Array
    hit_vout_des_body: jax.Array
    hit_impact_ecc: jax.Array
    pending_vout_check: jax.Array
    vout_check_step: jax.Array

    # Way-B autonomous launch & flight state machine
    phase: jax.Array              # 0=placed launch & stationary stabilize, 1=mobile straight walk
    in_contact: jax.Array
    contact_ecc: jax.Array
    contact_hold_steps: jax.Array
    flight_active: jax.Array
    flight_id: jax.Array
    flight_ticks: jax.Array
    flight_apex_z: jax.Array
    last_hit_step: jax.Array
    stable_streak: jax.Array
    total_hits: jax.Array
    startup_lift_peak: jax.Array
    first_depart_paid: jax.Array

    # Episode clocks, DR, stagger activation & accumulators
    dr: DRParams
    step_idx: jax.Array
    max_steps: jax.Array
    activation_wait: jax.Array
    lane: jax.Array
    ep_return: jax.Array
    rng: jax.Array
    ep_max_travel_m: Any = 0.0
    man_wz_max: Any = 0.0
    last_valid_v_ball_w: Any = None
    cam_state: Any = None
    ball_tracker: Any = None


class MobileStraightJugglingEnv:
    """Vectorized MJX environment for straight-line (+/-X, +/-Y) mobile juggling."""

    def __init__(self, cpu_model, ids: dict[str, Any], settings: dict[str, Any]) -> None:
        self.settings = settings
        self.p = settings["physics"]
        self.c = settings["control"]
        self.b = settings["base"]
        self.t = settings["task"]
        self.r = settings["reward"]
        self.cur = settings["curriculum"]

        self.cpu_model = cpu_model
        self.ids = ids
        self.model = mjx.put_model(cpu_model, impl="jax")
        self.template = mjx.make_data(cpu_model, impl="jax")
        self.guard = SingleArmSafetyGuard(cpu_model, ids, settings)

        self.sim_dt = float(self.p["dt"])
        self.dt = float(self.c["dt"])
        self.microsteps = round(self.dt / self.sim_dt)
        self.gravity = float(self.p["gravity"])
        self.ball_mass = float(self.p["ball_mass"])
        self.ball_radius = float(self.p["ball_radius"])
        self.racket_radius = float(self.p["racket_radius"])
        self.racket_half_thick = float(self.p["racket_half_thickness"])
        self.contact_release_gap = float(self.t.get("contact_release_gap_m", 0.002))
        self.max_travel_m = float(self.t["max_travel_m"])
        self.nom_cd = float(self.p.get("ball_drag", 0.0904))

        self.base_q = jnp.asarray(ids["base_q"], dtype=jnp.int32)
        self.base_dq = jnp.asarray(ids["base_dq"], dtype=jnp.int32)
        self.base_act = jnp.asarray(ids["base_act"], dtype=jnp.int32)
        self.arm_q = jnp.asarray(ids["arm_q"], dtype=jnp.int32)
        self.arm_dq = jnp.asarray(ids["arm_dq"], dtype=jnp.int32)
        self.arm_jids = jnp.asarray(ids["arm_jids"], dtype=jnp.int32)
        self.arm_act = jnp.asarray(ids["arm_act"], dtype=jnp.int32)
        self.ee_site = int(ids["ee_site"])
        self.racket_gid = int(ids["racket_geom"])
        self.racket_body = int(ids["racket_body"])
        self.ball_body = int(ids["ball_body"])
        self.ball_gid = int(ids["ball_geom"])
        self.ball_q = int(ids["ball_q"])
        self.ball_dq = int(ids["ball_dq"])
        self.pair_id = int(ids["pair_id"])

        self.q_prep = jnp.asarray(self.t["right_prepare_rad"], dtype=jnp.float32)
        self.qmin = jnp.asarray(cpu_model.jnt_range[ids["arm_jids"], 0] + float(self.c["joint_margin_rad"]), dtype=jnp.float32)
        qmax_np = np.asarray(cpu_model.jnt_range[ids["arm_jids"], 1] - float(self.c["joint_margin_rad"]), dtype=np.float32)
        if self.c.get("arm_j3_max_deg") is not None:
            qmax_np[2] = min(float(qmax_np[2]), math.radians(float(self.c["arm_j3_max_deg"])))
        self.qmax = jnp.asarray(qmax_np, dtype=jnp.float32)
        self.vmax = jnp.deg2rad(jnp.asarray(self.c["vmax_degrees"], dtype=jnp.float32))
        self.amax = jnp.deg2rad(jnp.asarray(self.c["amax_degrees"], dtype=jnp.float32))
        self.jmax = jnp.deg2rad(jnp.asarray(self.c["jmax_degrees"], dtype=jnp.float32))
        self.ctrl_lo = jnp.asarray(cpu_model.actuator_ctrlrange[ids["arm_act"], 0], dtype=jnp.float32)
        self.ctrl_hi = jnp.asarray(cpu_model.actuator_ctrlrange[ids["arm_act"], 1], dtype=jnp.float32)

        self.nom_site_pos = jnp.asarray(ids["nom_site_pos"], dtype=jnp.float32)
        self.nom_site_mat = jnp.asarray(ids["nom_site_mat"], dtype=jnp.float32)
        self.nom_racket_body_mat = jnp.asarray(ids["nom_racket_body_mat"], dtype=jnp.float32)
        self.placed_ball_pos = jnp.asarray(ids["placed_ball_pos"], dtype=jnp.float32)
        self.racket_quat_nom = jnp.asarray(ids["racket_geom_quat_nom"], dtype=jnp.float32)

        # Precompute nominal fore-rubber geom FK Jacobian & base tilt pivot on CPU for zero-overhead analytical reset() placement.
        import mujoco

        _d0 = mujoco.MjData(cpu_model)
        _d0.qpos[ids["arm_q"]] = np.asarray(self.t["right_prepare_rad"], dtype=np.float64)
        mujoco.mj_forward(cpu_model, _d0)
        _p_geom_nom = _d0.geom_xpos[int(ids["racket_geom"])].copy()
        _axes = _d0.xaxis[ids["arm_jids"]].copy()
        _anchors = _d0.xanchor[ids["arm_jids"]].copy()
        self.nom_geom_pos = jnp.asarray(_p_geom_nom, dtype=jnp.float32)
        self.nom_geom_jpos = jnp.asarray(np.cross(_axes, _p_geom_nom[None, :] - _anchors).T, dtype=jnp.float32)
        self.nom_geom_jang = jnp.asarray(_axes.T, dtype=jnp.float32)
        self.base_tilt_pivot = jnp.asarray(_d0.xanchor[int(ids["base_jids"][2])].copy(), dtype=jnp.float32)
        self.shoulder_body = int(mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, "right02"))
        self.elbow_body = int(mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, "right04"))
        self.wrist_body = int(mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, "right07"))

        # RMP + servo velocity feedforward +(Kv/Kp)*qd_ref (Dec-1 2arms fix!)
        self.rmp_params = JointRMPParams(
            jnt_kp=float(self.c["rmp_kp"][0]),
            jnt_kd=float(self.c["rmp_kd"][0]),
            angle_gap_rad=(float(self.c["rmp_angle_gap"]),) * ACT_DIM,
            acc_weight=float(self.c["rmp_acc_weight"]),
            joint_velocity_feedforward=float(self.c["rmp_velocity_feedforward"]),
            joint_acceleration_feedforward=float(self.c["rmp_acceleration_feedforward"]),
            target_filter_length=int(self.c["rmp_target_filter"]),
            output_filter_length=int(self.c["rmp_output_filter"]),
            estimator_joint_process_var=float(self.c["rmp_process_var"]),
            estimator_joint_measure_var=float(self.c["rmp_measure_var"]),
        )
        self.rmp_kp_nom = jnp.asarray(self.c["rmp_kp"], dtype=jnp.float32)
        self.rmp_kd_nom = jnp.asarray(self.c["rmp_kd"], dtype=jnp.float32)
        self.rmp_target_delay = int(self.c["rmp_target_delay_ticks"])
        self.rmp_output_delay = jnp.asarray(self.c["rmp_output_delay_ticks"], dtype=jnp.int32)
        self.dr_arm_lag_max_steps = int(self.t.get("dr_arm_lag_max_steps", 0))
        self.ring_length = int(np.max(self.c["rmp_output_delay_ticks"])) + 1 + 5 * self.dr_arm_lag_max_steps
        self.rmp_jerk_limit = bool(self.c.get("rmp_jerk_limit", False))
        self.rmp_input_mode = str(self.c.get("rmp_input_mode", "position_only"))
        if self.rmp_input_mode not in ("position_only", "position_velocity"):
            raise ValueError(f"Unsupported control.rmp_input_mode: {self.rmp_input_mode!r}")
        self.pd_vff_enabled = bool(self.c.get("pd_velocity_feedforward", True))
        self.pd_vel_scale = (
            jnp.asarray(self.c["pd_kd"], dtype=jnp.float32)
            / jnp.maximum(jnp.asarray(self.c["pd_kp"], dtype=jnp.float32), 1e-6)
        )
        self.p_warm_cov = jnp.asarray(
            steady_state_rmp_covariance(
                self.sim_dt,
                self.microsteps,
                self.rmp_target_delay,
                self.rmp_params.estimator_joint_process_var,
                self.rmp_params.estimator_joint_measure_var,
            ),
            dtype=jnp.float32,
        )

        # Contact & base nominal values
        self.nom_damp = float(self.p["pair_solref"][1])
        self.nom_friction = jnp.asarray(self.p["pair_friction"][:2], dtype=jnp.float32)
        self.nom_solreffriction = jnp.asarray(self.p["pair_solreffriction"], dtype=jnp.float32)
        self.apex_target = float(self.t["apex_target_m"])
        self.startup_apex_sched = jnp.asarray(self.t["startup_apex_schedule_m"], dtype=jnp.float32)
        self.apex_band = jnp.asarray(self.t["apex_band_m"], dtype=jnp.float32)
        self.stable_hits_req = int(self.t["stable_hits"])
        self.startup_timeout_steps = int(round(float(self.t["startup_timeout_s"]) / self.dt))
        pre_to_s = float(self.t.get("prelaunch_timeout_s", 0.0))
        self.prelaunch_timeout_steps = int(round(pre_to_s / self.dt)) if pre_to_s > 0.0 else 0

        # Per-stage arrays for zero-recompile curriculum execution inside JIT!
        self.stage_episode_steps = jnp.asarray(
            [int(round(float(s) / self.dt)) for s in self.cur["episode_duration_s_by_stage"]],
            dtype=jnp.int32,
        )
        self.stage_v_max = jnp.asarray(self.cur["v_max_m_s_by_stage"], dtype=jnp.float32)
        self.stage_a_max = jnp.asarray(self.cur["a_max_m_s2_by_stage"], dtype=jnp.float32)
        self.stage_dr_scale = jnp.asarray(self.cur["dr_scale_by_stage"], dtype=jnp.float32)
        self.stage_mobile_prob = jnp.asarray(self.cur["mobile_prob_by_stage"], dtype=jnp.float32)
        self.stage_viabplan = jnp.asarray(self.cur["viabplan_profile_by_stage"], dtype=jnp.bool_)
        n_stg = len(self.cur["stage_names"])
        rp_deg_list = self.cur.get(
            "rp_limit_deg_by_stage",
            [float(self.c["mobile_orientation_limit_deg"])] * n_stg,
        )
        self.stage_rp_limit_rad = jnp.deg2rad(jnp.asarray(rp_deg_list, dtype=jnp.float32))
        fc_list = self.cur.get("failure_cost_by_stage", [float(self.r["failure_cost"])] * n_stg)
        self.stage_failure_cost = jnp.asarray(fc_list, dtype=jnp.float32)

        # Optional RSS v2 agile 3-DoF + wide-T doorway + wheel-slip curriculum hooks (exact v1 fallback defaults!)
        self.rss_v2_maneuvers = bool(self.t.get("rss_v2_maneuvers", False))
        self.wide_period_apex_mode = bool(self.t.get("wide_period_apex_mode", False))
        self.low_doorway_t_prob = float(self.t.get("low_doorway_t_prob", 0.0))
        self.dr_max_occlusion_steps = int(self.t.get("dr_max_occlusion_steps", 30))
        self.dr_obs_drop_prob = float(self.t.get("dr_obs_drop_prob", 0.0))
        self.dr_mid_episode_shock_prob = float(self.t.get("dr_mid_episode_shock_prob", 0.0))
        self.dr_handover_shock_prob = float(self.t.get("dr_handover_shock_prob", 0.0))
        self.dr_pd_scale_range = tuple(map(float, self.t.get("dr_pd_scale_range", [1.0, 1.0])))
        self.dr_high_yaw_pivot_mode = bool(self.t.get("dr_high_yaw_pivot_mode", False))
        self.dr_unannounced_rev_prob = float(self.t.get("dr_unannounced_rev_prob", 0.0))
        self.dr_precision_anchor_prob = float(self.t.get("dr_precision_anchor_prob", 0.0))
        self.explicit_ball_features = explicit_ball_features_enabled(settings)
        self.use_actual_pad_z_intercept = bool(self.r.get("use_actual_pad_z_intercept", False))
        pw_cfg = self.r.get("posture_joint_weights", None)
        self.posture_joint_weights = (
            jnp.asarray(pw_cfg, dtype=jnp.float32) if pw_cfg is not None else jnp.ones(ACT_DIM, dtype=jnp.float32)
        )
        self.disable_phys_id_mask = bool(settings.get("disable_phys_id_mask", False))
        self.alpha_acc_wz = float(self.b.get("alpha_acc_rad_s2", 5.06))
        self.alpha_brk_wz = float(self.b.get("alpha_brake_rad_s2", 5.30))
        self.sway_gain_yaw_deg = float(self.b.get("sway_gain_deg_per_radps2", 0.26))
        self.stage_wz_max = jnp.asarray(self.cur.get("wz_max_rad_s_by_stage", [0.0] * n_stg), dtype=jnp.float32)
        self.stage_abrupt_prob = jnp.asarray(self.cur.get("abrupt_reversal_prob_by_stage", [0.0] * n_stg), dtype=jnp.float32)
        self.stage_wheel_slip = jnp.asarray(self.cur.get("wheel_slip_scale_by_stage", [0.0] * n_stg), dtype=jnp.float32)
        self.stage_sway_max = jnp.asarray(self.cur.get("sway_mult_max_by_stage", [2.0] * n_stg), dtype=jnp.float32)
        default_xy = [0.020 if i <= 1 else (0.050 if i == 2 else 0.030) for i in range(n_stg)]
        default_tmin = [0.49 if i <= 1 else (0.46 if i == 2 else 0.48) for i in range(n_stg)]
        default_tmax = [0.55 if i <= 1 else (0.58 if i == 2 else 0.56) for i in range(n_stg)]
        self.stage_xy_span = jnp.asarray(self.cur.get("xy_span_m_by_stage", default_xy), dtype=jnp.float32)
        self.stage_t_min = jnp.asarray(self.cur.get("t_min_s_by_stage", default_tmin), dtype=jnp.float32)
        self.stage_t_max = jnp.asarray(self.cur.get("t_max_s_by_stage", default_tmax), dtype=jnp.float32)

        # Opt-in hardware-calibrated head-mounted RealSense D455 camera simulator & causal tracker
        self.camera_model = str(self.t.get("camera_model", "mocap"))
        self.d455_head_pitch_mode = str(self.t.get("d455_head_pitch_mode", "mix"))
        self.use_ball_tracker = bool(self.t.get("d455_ball_tracker_enabled", False))
        self.tracker_smooth = bool(self.t.get("d455_tracker_smooth", False))
        raw_tmode = self.t.get("d455_tracker_mode", None)
        if raw_tmode is not None and str(raw_tmode).strip():
            self.tracker_mode = str(raw_tmode).strip().lower()
            if self.tracker_mode not in ("default", "smooth", "fast_bounce"):
                raise ValueError(f"Unsupported d455_tracker_mode: {self.tracker_mode!r}")
        else:
            self.tracker_mode = "smooth" if self.tracker_smooth else "default"
        self.d455_stress_cam_mult = float(self.t.get("d455_stress_cam_mult", 1.25))
        self.tracker_rest_z_max = float(ids["placed_ball_pos"][2]) + 0.025
        self.head_body = int(ids.get("head_body", ids["base_body"]))
        self.stage_cam_scale = jnp.asarray(
            self.cur.get("cam_scale_by_stage", self.cur["dr_scale_by_stage"]), dtype=jnp.float32
        )
        if self.camera_model == "d455":
            pipe_rng = tuple(map(float, self.t.get("d455_pipe_latency_range_s", [0.008, 0.020])))
            self.d455_cfg = D455CameraConfig(
                obs_hz=float(self.t.get("d455_obs_hz", 90.0)),
                control_dt_s=self.dt,
                pipe_latency_range_s=(pipe_rng[0], pipe_rng[1]),
            )
            hp_nom = np.asarray(ids["head_pos_nom"], dtype=np.float64)
            hr_nom = np.asarray(ids["head_mat_nom"], dtype=np.float64)
            r33, p33 = compute_head_local_ir1(SCHEME_A_T_WORLD_IR1, hp_nom, hr_nom)
            r40, p40 = compute_head_local_ir1(LEGACY_T_WORLD_IR1, hp_nom, hr_nom)
            self.T_base_ir1_33 = jnp.asarray(SCHEME_A_T_WORLD_IR1, dtype=jnp.float32)
            self.R_head_ir1_33 = jnp.asarray(r33, dtype=jnp.float32)
            self.p_head_ir1_33 = jnp.asarray(p33, dtype=jnp.float32)
            self.T_base_ir1_40 = jnp.asarray(LEGACY_T_WORLD_IR1, dtype=jnp.float32)
            self.R_head_ir1_40 = jnp.asarray(r40, dtype=jnp.float32)
            self.p_head_ir1_40 = jnp.asarray(p40, dtype=jnp.float32)
        else:
            self.d455_cfg = None

    # ------------------------------------------------------------------
    # Coordinate helpers & analytical kinematics
    # ------------------------------------------------------------------

    def _world_to_body_pos(self, pos_w: jax.Array, bx: jax.Array, by: jax.Array, psi: jax.Array) -> jax.Array:
        c, s = jnp.cos(psi), jnp.sin(psi)
        dx = pos_w[..., 0] - bx
        dy = pos_w[..., 1] - by
        return jnp.stack([c * dx + s * dy, -s * dx + c * dy, pos_w[..., 2]], axis=-1)

    def _world_to_body_vec(self, vec_w: jax.Array, psi: jax.Array) -> jax.Array:
        c, s = jnp.cos(psi), jnp.sin(psi)
        return jnp.stack(
            [c * vec_w[..., 0] + s * vec_w[..., 1], -s * vec_w[..., 0] + c * vec_w[..., 1], vec_w[..., 2]],
            axis=-1,
        )

    def _racket_body_velocities(self, d, psi: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Exact analytical base-frame linear and angular velocities of right_ee_site from arm qvel."""
        p_site = d.site_xpos[self.ee_site]
        axes = d.xaxis[self.arm_jids]
        anchors = d.xanchor[self.arm_jids]
        dq = d.qvel[self.arm_dq]
        v_lin_w = jnp.sum(jnp.cross(axes, p_site[None, :] - anchors) * dq[:, None], axis=0)
        v_ang_w = jnp.sum(axes * dq[:, None], axis=0)
        return self._world_to_body_vec(v_lin_w, psi), self._world_to_body_vec(v_ang_w, psi)

    def _compute_arm_swivel_and_elbow_z(
        self, d, bx: jax.Array, by: jax.Array, psi: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Exact 3-D right-arm swivel angle (rad; 0=down, +90deg=horiz, >90deg=up) and base-frame elbow Z."""
        p_sh = self._world_to_body_pos(d.xpos[self.shoulder_body], bx, by, psi)
        p_el = self._world_to_body_pos(d.xpos[self.elbow_body], bx, by, psi)
        p_wr = self._world_to_body_pos(d.xpos[self.wrist_body], bx, by, psi)
        u = p_wr - p_sh
        u_hat = u / jnp.maximum(jnp.linalg.norm(u), jnp.float32(1e-6))
        e = p_el - p_sh
        e_perp = e - jnp.dot(e, u_hat) * u_hat
        e_hat = e_perp / jnp.maximum(jnp.linalg.norm(e_perp), jnp.float32(1e-6))
        z_down = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
        d_perp = z_down - jnp.dot(z_down, u_hat) * u_hat
        d_hat = d_perp / jnp.maximum(jnp.linalg.norm(d_perp), jnp.float32(1e-6))
        lat_hat = jnp.cross(d_hat, u_hat)
        lat_hat = lat_hat / jnp.maximum(jnp.linalg.norm(lat_hat), jnp.float32(1e-6))
        swivel_rad = jnp.arctan2(jnp.dot(e_hat, lat_hat), jnp.dot(e_hat, d_hat))
        return swivel_rad, p_el[2]

    def _clip_wheel_polytope(self, vx: jax.Array, vy: jax.Array, wz: jax.Array) -> jax.Array:
        v_cap = jnp.float32(self.b["v_axis_max_m_s"])
        w_cap = jnp.float32(self.b["w_axis_max_rad_s"])
        vx = jnp.clip(vx, -v_cap, v_cap)
        vy = jnp.clip(vy, -v_cap, v_cap)
        wz = jnp.clip(wz, -w_cap, w_cap)
        r_w = jnp.float32(self.b["wheel_radius_m"])
        yaw_g = jnp.float32(math.sqrt(2.0) * float(self.b["wheel_half_xy_m"]) / float(self.b["wheel_radius_m"]))
        omega_safe = jnp.float32(self.b["wheel_omega_safe_rad_s"])
        poly = (jnp.abs(vx) + jnp.abs(vy)) / (jnp.float32(math.sqrt(2.0)) * r_w) + yaw_g * jnp.abs(wz)
        sc = jnp.where(poly > omega_safe, omega_safe / jnp.maximum(poly, 1e-6), jnp.float32(1.0))
        return jnp.array([vx * sc, vy * sc, wz * sc], dtype=jnp.float32)

    # ------------------------------------------------------------------
    # Bounded +/-X & +/-Y straight-line maneuver generator (<= 2.0 m)
    # ------------------------------------------------------------------

    def _straight_maneuver_cmd(
        self,
        s: MobileStraightState,
        t_sec: jax.Array,
        psi_cur: jax.Array | None = None,
        bx_cur: jax.Array | None = None,
        by_cur: jax.Array | None = None,
    ) -> jax.Array:
        """Piecewise 3-DoF body-frame base command supporting both v1 straight-line and v2 RSS maneuvers.

        Strictly respects both 4-wheel polytope AND hard max_travel_m radial bound.
        """
        psi_use = s.base_psi if psi_cur is None else psi_cur
        bx_use = s.base_x if bx_cur is None else bx_cur
        by_use = s.base_y if by_cur is None else by_cur

        v = s.man_v_cruise
        a = jnp.maximum(s.man_accel, jnp.float32(0.25))
        dist = jnp.minimum(s.man_leg_dist, jnp.float32(self.max_travel_m - 0.05))
        t_ramp = v / a
        # Ensure trapezoid fits within dist (triangle fallback for short legs)
        t_ramp_eff = jnp.minimum(t_ramp, jnp.sqrt(dist / a))
        v_eff = a * t_ramp_eff
        t_cruise = jnp.maximum(0.0, (dist - v_eff * t_ramp_eff) / jnp.maximum(v_eff, 1e-4))
        t_leg = 2.0 * t_ramp_eff + t_cruise
        t_half = t_leg + s.man_pause_s

        def _trap_speed(tau_leg: jax.Array) -> jax.Array:
            up = a * tau_leg
            down = a * (t_leg - tau_leg)
            spd = jnp.minimum(v_eff, jnp.minimum(up, down))
            return jnp.where((tau_leg >= 0.0) & (tau_leg <= t_leg), jnp.maximum(spd, 0.0), jnp.float32(0.0))

        t_mob = t_sec - s.man_t_start_s
        # Optional ViabPlan dead-time lead (~42.6 ms)
        t_eval = jnp.where(s.man_viabplan_mode, t_mob + jnp.float32(self.b["delay_vx_s"]), t_mob)
        active = (s.phase == jnp.int32(1)) & s.man_active & (t_eval >= 0.0)

        # Pattern 0 (straight / abrupt reversal) & base out-and-back cycle = 2 * t_half
        cycle2 = jnp.maximum(2.0 * t_half, 1e-3)
        tau2 = jnp.mod(jnp.maximum(t_eval, 0.0), cycle2)
        in_back2 = tau2 >= t_half
        tau_in2 = jnp.where(in_back2, tau2 - t_half, tau2)
        sgn2 = jnp.where(in_back2, jnp.float32(-1.0), jnp.float32(1.0))
        spd2 = sgn2 * _trap_speed(tau_in2)
        vx_2 = spd2 * s.man_dir_x
        vy_2 = spd2 * s.man_dir_y

        # Pattern 2 (L-corridor / Sharp-Pivot: +X leg -> +Y leg -> -Y leg -> -X leg, max hypot <= max_travel_m)
        dist_l = jnp.minimum(dist, jnp.float32(self.max_travel_m / math.sqrt(2.0) - 0.05))
        t_ramp_l = jnp.minimum(t_ramp, jnp.sqrt(dist_l / a))
        v_eff_l = a * t_ramp_l
        t_cruise_l = jnp.maximum(0.0, (dist_l - v_eff_l * t_ramp_l) / jnp.maximum(v_eff_l, 1e-4))
        t_leg_l = 2.0 * t_ramp_l + t_cruise_l
        t_seg_l = t_leg_l + s.man_pause_s
        cycle4 = jnp.maximum(4.0 * t_seg_l, 1e-3)
        tau4 = jnp.mod(jnp.maximum(t_eval, 0.0), cycle4)
        seg_idx = jnp.floor(tau4 / jnp.maximum(t_seg_l, 1e-3)).astype(jnp.int32)
        tau_in4 = tau4 - seg_idx.astype(jnp.float32) * t_seg_l
        spd4 = jnp.where(
            (tau_in4 >= 0.0) & (tau_in4 <= t_leg_l),
            jnp.maximum(jnp.minimum(v_eff_l, jnp.minimum(a * tau_in4, a * (t_leg_l - tau_in4))), 0.0),
            jnp.float32(0.0),
        )
        vx_4 = jnp.where(seg_idx == 0, spd4 * s.man_dir_x, jnp.where(seg_idx == 3, -spd4 * s.man_dir_x, jnp.float32(0.0)))
        vy_4 = jnp.where(seg_idx == 1, spd4 * s.man_dir_y, jnp.where(seg_idx == 2, -spd4 * s.man_dir_y, jnp.float32(0.0)))

        if not self.rss_v2_maneuvers:
            is_l = s.man_pattern == jnp.int32(2)
            vx_w = jnp.where(active, jnp.where(is_l, vx_4, vx_2), jnp.float32(0.0))
            vy_w = jnp.where(active, jnp.where(is_l, vy_4, vy_2), jnp.float32(0.0))
            wz = jnp.float32(0.0)
        else:
            # RSS v2 maneuvers:
            #   0 = Tight/Sudden Abrupt Reversal (world X/Y/diag, wz = 0)
            #   1 = Chicane / Doorway-Slalom (forward/back + orthogonal sinusoidal slalom + light yaw weave)
            #   2 = Sharp-Pivot L-Corridor (X->Y with simultaneous +/-90 deg heading pivot)
            #   3 = Spin-Reversal (world planar reversal + continuous oscillating yaw spin +/-110 deg)
            w_cap = s.man_wz_max
            # Smooth normalized trapezoid envelopes [0, 1] eliminate unphysical square-wave yaw jerk!
            env_trap2 = jnp.clip(_trap_speed(tau_in2) / jnp.maximum(v_eff, jnp.float32(1e-4)), 0.0, 1.0)
            env_trap4 = jnp.clip(spd4 / jnp.maximum(v_eff_l, jnp.float32(1e-4)), 0.0, 1.0)
            # Chicane orthogonal slalom velocity perpendicular to (man_dir_x, man_dir_y) with C0-smooth yaw weave
            phase_chic = jnp.float32(2.0 * math.pi) * tau_in2 / jnp.maximum(t_leg, jnp.float32(1.2))
            v_lat = jnp.float32(0.55) * jnp.abs(spd2) * jnp.sin(phase_chic)
            vx_chic = vx_2 - v_lat * s.man_dir_y
            vy_chic = vy_2 + v_lat * s.man_dir_x
            wz_chic = jnp.float32(0.35) * w_cap * jnp.sin(phase_chic) * env_trap2

            if self.dr_high_yaw_pivot_mode:
                # Full-rate 3-DoF yaw maneuvers covering Sharp-Pivot (up to 1.44 rad/s, +/-180 deg) & Spin-Reversal!
                w_abs = jnp.maximum(jnp.abs(w_cap), jnp.float32(0.35))
                w_sgn = jnp.where(w_cap >= 0.0, jnp.float32(1.0), jnp.float32(-1.0))
                t_ramp_w = w_abs / jnp.float32(5.0)
                t_turn_w = jnp.float32(math.pi) / w_abs + t_ramp_w
                t_half_w = t_turn_w + jnp.maximum(s.man_pause_s, jnp.float32(0.25))
                cyc_w = jnp.maximum(2.0 * t_half_w, jnp.float32(1e-3))
                tau_w = jnp.mod(jnp.maximum(t_eval, 0.0), cyc_w)
                in_bw = tau_w >= t_half_w
                tau_inw = jnp.where(in_bw, tau_w - t_half_w, tau_w)
                w_trap = jnp.where(
                    (tau_inw >= 0.0) & (tau_inw <= t_turn_w),
                    jnp.maximum(jnp.minimum(w_abs, jnp.minimum(jnp.float32(5.0) * tau_inw, jnp.float32(5.0) * (t_turn_w - tau_inw))), 0.0),
                    jnp.float32(0.0),
                )
                wz_piv = jnp.where(in_bw, -w_sgn, w_sgn) * w_trap
                pure_inplace = s.man_dir_y < 0.0
                vx_p2 = jnp.where(pure_inplace, jnp.float32(0.0), vx_4)
                vy_p2 = jnp.where(pure_inplace, jnp.float32(0.0), vy_4)

                t_turn_s = jnp.minimum(t_leg, jnp.float32(2.8) / w_abs + t_ramp_w)
                w_spin_trap = jnp.where(
                    (tau_in2 >= 0.0) & (tau_in2 <= t_turn_s),
                    jnp.maximum(jnp.minimum(w_abs, jnp.minimum(jnp.float32(5.0) * tau_in2, jnp.float32(5.0) * (t_turn_s - tau_in2))), 0.0),
                    jnp.float32(0.0),
                )
                wz_spin = sgn2 * w_sgn * w_spin_trap
                yaw_guard = jnp.float32(3.5)
            else:
                # Sharp-Pivot smooth trapezoidal yaw during segments 1 & 2 (keeps heading cleanly inside +/-1.57 rad!)
                yaw_piv_mag = jnp.sign(w_cap) * jnp.minimum(jnp.abs(w_cap), jnp.float32(1.57) / jnp.maximum(t_leg_l, jnp.float32(1.0)))
                wz_piv = jnp.where(seg_idx == 1, yaw_piv_mag, jnp.where(seg_idx == 2, -yaw_piv_mag, jnp.float32(0.0))) * env_trap4
                vx_p2 = vx_4
                vy_p2 = vy_4

                # Spin-Reversal: smooth trapezoidal oscillating yaw spin +/-1.8 rad synchronized to out-and-back cycle
                yaw_spin_mag = jnp.sign(w_cap) * jnp.minimum(jnp.abs(w_cap), jnp.float32(1.80) / jnp.maximum(t_leg, jnp.float32(1.0)))
                wz_spin = sgn2 * yaw_spin_mag * env_trap2
                yaw_guard = jnp.float32(2.4)

            p = s.man_pattern
            vx_w = jnp.where(p == 1, vx_chic, jnp.where(p == 2, vx_p2, vx_2))
            vy_w = jnp.where(p == 1, vy_chic, jnp.where(p == 2, vy_p2, vy_2))
            wz_raw = jnp.where(p == 1, wz_chic, jnp.where(p == 2, wz_piv, jnp.where(p == 3, wz_spin, jnp.float32(0.0))))
            # Soft yaw range guard keeps base_yaw safely inside MuJoCo +/-2pi
            wz_raw = jnp.where((psi_use > yaw_guard) & (wz_raw > 0.0), jnp.float32(0.0), wz_raw)
            wz_raw = jnp.where((psi_use < -yaw_guard) & (wz_raw < 0.0), jnp.float32(0.0), wz_raw)
            vx_w = jnp.where(active, vx_w, jnp.float32(0.0))
            vy_w = jnp.where(active, vy_w, jnp.float32(0.0))
            wz = jnp.where(active, wz_raw, jnp.float32(0.0))

        # Hard radial boundary guard in WORLD frame (prevents drift beyond max_travel_m)
        r_now = jnp.hypot(bx_use, by_use)
        outward_dot = bx_use * vx_w + by_use * vy_w
        at_edge = (r_now >= jnp.float32(self.max_travel_m - 0.02)) & (outward_dot > 0.0)
        vx_w = jnp.where(at_edge, jnp.float32(0.0), vx_w)
        vy_w = jnp.where(at_edge, jnp.float32(0.0), vy_w)

        # Rotate desired world planar velocity into current body frame (exact identity when psi == 0!)
        c_p, s_p = jnp.cos(psi_use), jnp.sin(psi_use)
        vx_b = c_p * vx_w + s_p * vy_w
        vy_b = -s_p * vx_w + c_p * vy_w
        return self._clip_wheel_polytope(vx_b, vy_b, wz)

    def _predict_future_base_xy_psi(
        self, s: MobileStraightState, t_start_s: jax.Array, dt_horizon: jax.Array, *, causal_hold: bool = False
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Integrate nominal 3-DoF FOPDT + delay over dt_horizon (8 exact-exp midpoint substeps) with exact R_z(psi)."""
        n_sub = 8
        h = jnp.maximum(dt_horizon, 0.0) / jnp.float32(n_sub)
        h_safe = jnp.maximum(h, jnp.float32(1e-6))
        delay_s = jnp.float32(self.b["delay_vx_s"])
        tc_x = jnp.float32(self.b["tc_vx_s"])
        tc_y = jnp.float32(self.b["tc_vy_s"])
        tc_w = jnp.float32(self.b["tc_wz_s"])
        kx = (jnp.float32(1.0) - jnp.exp(-h / tc_x)) / h_safe
        ky = (jnp.float32(1.0) - jnp.exp(-h / tc_y)) / h_safe
        kw = (jnp.float32(1.0) - jnp.exp(-h / tc_w)) / h_safe
        gx = jnp.float32(self.b["gain_vx"])
        gy = jnp.float32(self.b["gain_vy"])
        gw = jnp.float32(self.b["gain_wz"])
        a_acc_x = jnp.float32(self.b["a_acc_x_m_s2"])
        a_brk_x = jnp.float32(self.b["a_brake_x_m_s2"])
        a_acc_y = jnp.float32(self.b["a_acc_y_m_s2"])
        a_brk_y = jnp.float32(self.b["a_brake_y_m_s2"])
        aw_acc = jnp.float32(self.alpha_acc_wz)
        aw_brk = jnp.float32(self.alpha_brk_wz)

        def _fopdt(carry, i):
            bx, by, psi, vx, vy, wz = carry
            t_cmd = t_start_s + (i.astype(jnp.float32) + jnp.float32(0.5)) * h - delay_s
            if causal_hold and self.dr_unannounced_rev_prob > 0.0:
                t_cmd = jnp.where(s.dr.unannounced_rev, jnp.minimum(t_cmd, t_start_s - delay_s), t_cmd)
            u = self._straight_maneuver_cmd(s, t_cmd, psi_cur=psi, bx_cur=bx, by_cur=by)
            dvx = jnp.clip((gx * u[0] - vx) * kx, -a_brk_x, a_acc_x)
            dvy = jnp.clip((gy * u[1] - vy) * ky, -a_brk_y, a_acc_y)
            dwz = jnp.clip((gw * u[2] - wz) * kw, -aw_brk, aw_acc)
            vx_n = vx + dvx * h
            vy_n = vy + dvy * h
            wz_n = wz + dwz * h
            psi_mid = psi + jnp.float32(0.25) * (wz + wz_n) * h
            vx_m = jnp.float32(0.5) * (vx + vx_n)
            vy_m = jnp.float32(0.5) * (vy + vy_n)
            cm, sm = jnp.cos(psi_mid), jnp.sin(psi_mid)
            bx_n = bx + (cm * vx_m - sm * vy_m) * h
            by_n = by + (sm * vx_m + cm * vy_m) * h
            psi_n = psi + jnp.float32(0.5) * (wz + wz_n) * h
            return (bx_n, by_n, psi_n, vx_n, vy_n, wz_n), None

        (bx_f, by_f, psi_f, _, _, _), _ = jax.lax.scan(
            _fopdt,
            (s.base_x, s.base_y, s.base_psi, s.base_vx, s.base_vy, s.base_wz),
            jnp.arange(n_sub, dtype=jnp.int32),
        )
        return bx_f, by_f, psi_f

    def _ballistic_intercept_world_to_body(
        self,
        s: MobileStraightState,
        p_ball_w: jax.Array,
        v_ball_w: jax.Array,
        t_now: jax.Array,
        *,
        z_hit_override: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Inertial world-frame ballistic flight projected into future predicted base pose (exact for wz != 0!)."""
        z_plane = self.nom_site_pos[2] if z_hit_override is None else z_hit_override
        z0 = p_ball_w[2] - z_plane - jnp.float32(self.ball_radius + self.racket_half_thick)
        vz = v_ball_w[2]
        g = jnp.float32(self.gravity)
        disc = jnp.maximum(vz * vz + 2.0 * g * z0, 0.0)
        ttc = jnp.clip((vz + jnp.sqrt(disc)) / g, 0.0, 0.80)
        sp = jnp.linalg.norm(v_ball_w)
        drag_f = 1.0 / (1.0 + 0.5 * jnp.float32(self.nom_cd) * sp * ttc)
        p_hit_w = jnp.array(
            [p_ball_w[0] + v_ball_w[0] * ttc * drag_f, p_ball_w[1] + v_ball_w[1] * ttc * drag_f],
            dtype=jnp.float32,
        )
        bx_k, by_k, psi_k = self._predict_future_base_xy_psi(s, t_now, ttc)
        ck, sk = jnp.cos(psi_k), jnp.sin(psi_k)
        dx = p_hit_w[0] - bx_k
        dy = p_hit_w[1] - by_k
        px = jnp.clip(ck * dx + sk * dy, self.nom_site_pos[0] - jnp.float32(0.22), self.nom_site_pos[0] + jnp.float32(0.22))
        py = jnp.clip(-sk * dx + ck * dy, self.nom_site_pos[1] - jnp.float32(0.19), self.nom_site_pos[1] + jnp.float32(0.21))
        return jnp.array([px, py], dtype=jnp.float32), p_hit_w, ttc

    def _desired_launch_vel_body(
        self,
        s: MobileStraightState,
        p_hit_xy: jax.Array,
        ttc: jax.Array,
        target_next_xy: jax.Array,
        target_T: jax.Array,
        *,
        causal_hold: bool = False,
    ) -> jax.Array:
        """Exact anticipatory world launch velocity expressed in current base frame (V_3D-viable for rss_v2)."""
        T = jnp.maximum(target_T, 0.32)
        t_now = s.step_idx.astype(jnp.float32) * jnp.float32(self.dt)
        bx_k, by_k, psi_k = self._predict_future_base_xy_psi(s, t_now, ttc, causal_hold=causal_hold)
        bx_1, by_1, psi_1 = self._predict_future_base_xy_psi(s, t_now, ttc + T, causal_hold=causal_hold)
        ck, sk = jnp.cos(psi_k), jnp.sin(psi_k)
        c1, s1 = jnp.cos(psi_1), jnp.sin(psi_1)
        p_hit_wx = bx_k + ck * p_hit_xy[0] - sk * p_hit_xy[1]
        p_hit_wy = by_k + sk * p_hit_xy[0] + ck * p_hit_xy[1]
        p_next_wx = bx_1 + c1 * target_next_xy[0] - s1 * target_next_xy[1]
        p_next_wy = by_1 + s1 * target_next_xy[0] + c1 * target_next_xy[1]
        vx_w = (p_next_wx - p_hit_wx) / T
        vy_w = (p_next_wy - p_hit_wy) / T
        vz_w = 0.5 * jnp.float32(self.gravity) * T
        if self.rss_v2_maneuvers:
            # Project relative lateral launch impulse inside physically viable V_3D tilt cone (~14.5 deg <= 16 deg CBF!)
            u_k = self._straight_maneuver_cmd(
                s, t_now + ttc - jnp.float32(self.b["delay_vx_s"]), psi_cur=psi_k, bx_cur=bx_k, by_cur=by_k
            )
            v_pad_bx = u_k[0] - u_k[2] * p_hit_xy[1]
            v_pad_by = u_k[1] + u_k[2] * p_hit_xy[0]
            v_pad_wx = ck * v_pad_bx - sk * v_pad_by
            v_pad_wy = sk * v_pad_bx + ck * v_pad_by
            dv_wx = vx_w - v_pad_wx
            dv_wy = vy_w - v_pad_wy
            dv_mag = jnp.hypot(dv_wx, dv_wy)
            # Specular reflection yields |dv_xy| ~= 2*tan(theta)*vz_w -> 0.46*vz_w (~13 deg tilt inside 18 deg CBF)
            dv_cap = jnp.float32(0.46) * vz_w
            scale = jnp.minimum(jnp.float32(1.0), dv_cap / jnp.maximum(dv_mag, jnp.float32(1e-6)))
            vx_w = v_pad_wx + dv_wx * scale
            vy_w = v_pad_wy + dv_wy * scale
        sp = jnp.sqrt(vx_w * vx_w + vy_w * vy_w + vz_w * vz_w + 1e-8)
        cd = jnp.float32(self.nom_cd)
        v_w = jnp.array(
            [
                vx_w * (1.0 + 0.45 * cd * sp * T),
                vy_w * (1.0 + 0.45 * cd * sp * T),
                vz_w * (1.0 + 0.22 * cd * sp * T),
            ],
            dtype=jnp.float32,
        )
        # Express in current base heading s.base_psi (reduces identically to v1 when psi == 0!)
        return self._world_to_body_vec(v_w, s.base_psi)

    # ------------------------------------------------------------------
    # DR Sampling & Per-Env MJX Model Patching
    # ------------------------------------------------------------------

    def _sample_dr(
        self,
        rng: jax.Array,
        dr_scale: jax.Array,
        lane: jax.Array,
        mobile_prob: jax.Array,
        sway_max: jax.Array,
        wheel_slip_scale: jax.Array,
    ) -> DRParams:
        u = jax.random.uniform(rng, (50,), dtype=jnp.float32)
        # Stratified anchor layout (V325 r6 / 2arms Pareto recipe):
        # 10% clean stationary anchor, 10% DR stationary anchor, 80% mobile (when mobile_prob > 0).
        is_mob_stage = mobile_prob > 0.01
        lane_mod = lane % jnp.int32(10)
        is_clean_stat = is_mob_stage & (lane_mod == jnp.int32(0))
        is_dr_stat = is_mob_stage & (lane_mod == jnp.int32(1))
        is_stationary_anchor = (~is_mob_stage) | is_clean_stat | is_dr_stat
        is_real_twin = (lane_mod == jnp.int32(2)) | (lane_mod == jnp.int32(3))

        s_eff = jnp.where(is_clean_stat, jnp.float32(0.0), dr_scale)
        if self.dr_precision_anchor_prob > 0.0:
            is_prec_anchor = (~is_stationary_anchor) & (u[43] < jnp.float32(self.dr_precision_anchor_prob))
            s_eff = jnp.where(is_prec_anchor, jnp.float32(0.12) * dr_scale, s_eff)

        # Physical paddle mount / wrist-zero tilt (controller FK stays nominal!)
        max_tilt = jnp.float32(math.radians(float(self.t.get("dr_racket_tilt_max_deg", 2.5)))) * s_eff
        ang_t = (u[0] * 2.0 - 1.0) * jnp.float32(math.pi)
        mag_t = max_tilt * jnp.sqrt(u[1])
        # 15% zero tilt so nominal zero-bias remains well covered
        mag_t = jnp.where(u[2] < 0.15, jnp.float32(0.0), mag_t)
        mount_roll = mag_t * jnp.cos(ang_t)
        mount_pitch = mag_t * jnp.sin(ang_t)
        racket_quat = _body_tilt_geom_quat(self.racket_quat_nom, self.nom_racket_body_mat, mount_roll, mount_pitch)

        # Contact damping (covering real e=0.678 nominal ~0.174..0.228 and soft/hard rubber [0.18, 0.34])
        d_lo, d_hi = map(float, self.t.get("dr_contact_damp_range", [0.18, 0.34]))
        target_damp = d_lo + u[3] * (d_hi - d_lo)
        contact_damp = jnp.float32(self.nom_damp) + s_eff * (target_damp - jnp.float32(self.nom_damp))

        # Oblique rubber grip DR (2arms Dec-7/8 fix)
        f_lo, f_hi = map(float, self.t.get("dr_pair_friction_range", [0.18, 0.65]))
        t_lo, t_hi = map(float, self.t.get("dr_pair_solreffriction_time_range", [0.001, 0.004]))
        mu_tgt = f_lo + u[4] * (f_hi - f_lo)
        tau_tgt = t_lo + u[5] * (t_hi - t_lo)
        use_grip = (s_eff > 0.01) & (u[6] > 0.15)
        grip_fric = self.nom_friction + s_eff * (jnp.array([mu_tgt, mu_tgt], dtype=jnp.float32) - self.nom_friction)
        tau_ramped = 0.020 * jnp.power(jnp.maximum(tau_tgt, 1e-4) / 0.020, s_eff)
        grip_solref = jnp.array([tau_ramped, 1.0], dtype=jnp.float32)
        pair_friction = jnp.where(use_grip, grip_fric, self.nom_friction)
        pair_solreffriction = jnp.where(use_grip, grip_solref, self.nom_solreffriction)

        # Edge COR collapse (2arms Dec-8 fix: 0..0.12 drop near paddle rim)
        edge_hi = float(self.t.get("dr_edge_cor_drop_max", 0.12))
        edge_cor_drop = u[7] * jnp.float32(edge_hi) * s_eff

        # Aerodynamic drag + unknown lateral wind/spin acceleration
        cd_lo, cd_hi = map(float, self.t.get("dr_air_drag_range", [0.06, 0.13]))
        air_drag = jnp.float32(self.nom_cd) + s_eff * ((cd_lo + u[8] * (cd_hi - cd_lo)) - jnp.float32(self.nom_cd))
        max_aero = jnp.float32(float(self.t.get("dr_max_aero_acc_m_s2", 0.60))) * s_eff
        ang_a = (u[9] * 2.0 - 1.0) * jnp.float32(math.pi)
        mag_a = jnp.where(u[10] < 0.25, jnp.float32(0.0), max_aero * jnp.sqrt(u[11]))
        aero_acc_xy = jnp.array([mag_a * jnp.cos(ang_a), mag_a * jnp.sin(ang_a)], dtype=jnp.float32)

        # Residual horizontal gravity perturbation (calibration/leveling uncertainty)
        max_hg = jnp.float32(float(self.t.get("dr_max_horizontal_gravity_m_s2", 0.15))) * s_eff
        ang_g = (u[12] * 2.0 - 1.0) * jnp.float32(math.pi)
        mag_g = max_hg * jnp.sqrt(u[13])
        gravity = jnp.array([mag_g * jnp.cos(ang_g), mag_g * jnp.sin(ang_g), -self.gravity], dtype=jnp.float32)

        # RMP gain DR & drop probability + servo VFF scale
        kp_h = float(self.t.get("dr_rmp_kp_half_range", 0.10)) * s_eff
        kd_h = float(self.t.get("dr_rmp_kd_half_range", 0.10)) * s_eff
        rmp_kp_mult = 1.0 + (u[14] * 2.0 - 1.0) * kp_h
        rmp_kd_mult = 1.0 + (u[15] * 2.0 - 1.0) * kd_h
        rmp_hold_prob = jnp.float32(float(self.t.get("dr_rmp_hold_probability", 0.01))) * s_eff
        vff_scale = jnp.float32(1.0)

        # Base pure delay (35..55 ms around 42.6 ms = 9 ticks @ 200 Hz) + Tc ±20% + sway + floor tilt
        nom_base_delay = int(round(float(self.b["delay_vx_s"]) / self.dt))
        delay_delta = jnp.rint((u[16] * 2.0 - 1.0) * 2.0 * s_eff).astype(jnp.int32)
        base_delay_steps = jnp.clip(jnp.int32(nom_base_delay) + delay_delta, 6, 12)
        base_tc_scale = 1.0 + (u[17] * 2.0 - 1.0) * 0.20 * s_eff
        sway_scale = 1.0 + (u[18] * (sway_max - jnp.float32(0.6)) - jnp.float32(0.4)) * s_eff
        max_floor_rad = jnp.float32(math.radians(float(self.t.get("dr_floor_tilt_max_deg", 1.5)))) * s_eff
        floor_tilt = jnp.array([(u[19] * 2.0 - 1.0) * max_floor_rad, (u[20] * 2.0 - 1.0) * max_floor_rad], dtype=jnp.float32)

        # Mocap static XYZ bias + jitter + hidden lag + brief occlusion
        bxy = float(self.t.get("dr_ball_bias_xy_m", 0.004)) * s_eff
        bz_lo, bz_hi = map(float, self.t.get("dr_ball_bias_z_range_m", [-0.016, 0.004]))
        ball_bias = jnp.array(
            [(u[21] * 2.0 - 1.0) * bxy, (u[22] * 2.0 - 1.0) * bxy, (bz_lo + u[23] * (bz_hi - bz_lo)) * s_eff],
            dtype=jnp.float32,
        )
        mocap_noise_std = jnp.asarray(self.t.get("dr_mocap_noise_std_m", [0.0006, 0.0006, 0.0008]), dtype=jnp.float32) * s_eff
        max_lag = int(self.t.get("dr_max_hidden_lag_steps", 4))
        mocap_lag_steps = jnp.clip(jnp.rint(u[24] * float(max_lag) * s_eff).astype(jnp.int32), 0, max_lag)

        # Odom velocity scale error (+/-5%) & latency (0..4 ticks = 0..20 ms)
        odom_scale = 1.0 + (u[25] * 2.0 - 1.0) * 0.05 * s_eff
        odom_lag_steps = jnp.clip(jnp.rint(u[26] * 4.0 * s_eff).astype(jnp.int32), 0, 4)

        # Brief mid-episode Mocap occlusion (80..dr_max_occlusion_steps*5 ms)
        occ_prob = 0.40 if self.dr_max_occlusion_steps > 36 else 0.25
        do_occ = (s_eff >= 0.70) & (u[27] < occ_prob)
        if self.dr_max_occlusion_steps > 36:
            occ_start = jnp.where(do_occ, jnp.int32(1000) + jnp.rint(u[28] * 3800.0).astype(jnp.int32), jnp.int32(999999))
        else:
            occ_start = jnp.where(do_occ, jnp.int32(1200) + jnp.rint(u[28] * 6000.0).astype(jnp.int32), jnp.int32(999999))
        occ_span = float(max(self.dr_max_occlusion_steps - 16, 1))
        occ_len = jnp.int32(16) + jnp.rint(u[29] * occ_span).astype(jnp.int32)
        occ_end = occ_start + occ_len

        # Abrupt-reversal omni-wheel slip DR (unobserved by wheel odometry!)
        wheel_slip = u[30] * wheel_slip_scale * s_eff
        obs_drop_prob = jnp.float32(self.dr_obs_drop_prob) * s_eff

        # Optional arm PD stiffness scale DR & extra arm command lag DR (S6 coverage; exact no-op at defaults!)
        pd_lo, pd_hi = self.dr_pd_scale_range
        pd_scale = jnp.float32(1.0) + s_eff * (jnp.float32(pd_lo) + u[38] * jnp.float32(pd_hi - pd_lo) - jnp.float32(1.0))
        arm_lag_ticks = (
            jnp.clip(jnp.rint(u[39] * float(self.dr_arm_lag_max_steps) * s_eff).astype(jnp.int32), 0, self.dr_arm_lag_max_steps)
            * jnp.int32(5)
        )
        unannounced_rev = (
            (jnp.float32(self.dr_unannounced_rev_prob) > 0.0)
            & (s_eff >= 0.50)
            & (~is_stationary_anchor)
            & (u[40] < jnp.float32(self.dr_unannounced_rev_prob))
        )

        # Optional post-handover step shock (S5/S6 entry) & mid-maneuver physical shock (S3 adaptation)
        do_handover_shk = (
            (jnp.float32(self.dr_handover_shock_prob) > 0.0)
            & (s_eff >= 0.70)
            & (~is_stationary_anchor)
            & (u[41] < jnp.float32(self.dr_handover_shock_prob))
        )
        do_mid_shk = (
            (~do_handover_shk)
            & (jnp.float32(self.dr_mid_episode_shock_prob) > 0.0)
            & (s_eff >= 0.70)
            & (~is_stationary_anchor)
            & (u[31] < jnp.float32(self.dr_mid_episode_shock_prob))
        )
        if self.dr_handover_shock_prob > 0.0:
            # Start phase-0 calm on handover-shock episodes so phase 0->1 sees a true 0 -> extreme step shock (S5/S6!)
            mount_roll = jnp.where(do_handover_shk, jnp.float32(0.0), mount_roll)
            mount_pitch = jnp.where(do_handover_shk, jnp.float32(0.0), mount_pitch)
            racket_quat = jnp.where(do_handover_shk, self.racket_quat_nom, racket_quat)
            contact_damp = jnp.where(do_handover_shk, jnp.float32(self.nom_damp), contact_damp)
            aero_acc_xy = jnp.where(do_handover_shk, jnp.zeros(2, dtype=jnp.float32), aero_acc_xy)
            shock_delay_s = jnp.where(
                do_handover_shk,
                jnp.float32(-0.20) + u[42] * jnp.float32(0.50),
                jnp.where(do_mid_shk, jnp.float32(2.0) + u[32] * jnp.float32(8.0), jnp.float32(9999.0)),
            )
            shock_step = jnp.int32(999999)
        else:
            shock_delay_s = jnp.float32(9999.0)
            shock_step = jnp.where(do_mid_shk, jnp.int32(1600) + jnp.rint(u[32] * 4800.0).astype(jnp.int32), jnp.int32(999999))
        ang_st = (u[33] * 2.0 - 1.0) * jnp.float32(math.pi)
        mag_st = max_tilt * jnp.sqrt(u[34])
        shock_roll = mag_st * jnp.cos(ang_st)
        shock_pitch = mag_st * jnp.sin(ang_st)
        shock_racket_quat = _body_tilt_geom_quat(self.racket_quat_nom, self.nom_racket_body_mat, shock_roll, shock_pitch)
        shock_contact_damp = jnp.float32(self.nom_damp) + s_eff * ((d_lo + u[35] * (d_hi - d_lo)) - jnp.float32(self.nom_damp))
        ang_sa = (u[36] * 2.0 - 1.0) * jnp.float32(math.pi)
        mag_sa = max_aero * jnp.sqrt(u[37])
        shock_aero_acc_xy = jnp.array([mag_sa * jnp.cos(ang_sa), mag_sa * jnp.sin(ang_sa)], dtype=jnp.float32)

        return DRParams(
            is_stationary_anchor=is_stationary_anchor,
            is_real_twin=is_real_twin,
            mount_roll=mount_roll,
            mount_pitch=mount_pitch,
            racket_quat=racket_quat,
            contact_damp=contact_damp,
            pair_friction=pair_friction,
            pair_solreffriction=pair_solreffriction,
            edge_cor_drop=edge_cor_drop,
            air_drag=air_drag,
            aero_acc_xy=aero_acc_xy,
            gravity=gravity,
            rmp_kp_mult=rmp_kp_mult,
            rmp_kd_mult=rmp_kd_mult,
            rmp_hold_prob=rmp_hold_prob,
            vff_scale=vff_scale,
            base_delay_steps=base_delay_steps,
            base_tc_scale=base_tc_scale,
            sway_scale=sway_scale,
            floor_tilt=floor_tilt,
            ball_bias=ball_bias,
            mocap_noise_std=mocap_noise_std,
            mocap_lag_steps=mocap_lag_steps,
            odom_scale=odom_scale,
            odom_lag_steps=odom_lag_steps,
            occ_start_step=occ_start,
            occ_end_step=occ_end,
            wheel_slip=wheel_slip,
            obs_drop_prob=obs_drop_prob,
            shock_step=shock_step,
            shock_roll=shock_roll,
            shock_pitch=shock_pitch,
            shock_racket_quat=shock_racket_quat,
            shock_contact_damp=shock_contact_damp,
            shock_aero_acc_xy=shock_aero_acc_xy,
            pd_scale=pd_scale,
            arm_lag_ticks=arm_lag_ticks,
            unannounced_rev=unannounced_rev,
            shock_delay_s=shock_delay_s,
        )

    def _patch_model(self, dr: DRParams):
        m = self.model.replace(
            opt=self.model.opt.replace(gravity=dr.gravity),
            pair_solref=self.model.pair_solref.at[self.pair_id, 1].set(dr.contact_damp),
            pair_friction=self.model.pair_friction.at[self.pair_id, :2].set(dr.pair_friction),
            pair_solreffriction=self.model.pair_solreffriction.at[self.pair_id, :].set(dr.pair_solreffriction),
            geom_quat=self.model.geom_quat.at[self.racket_gid].set(dr.racket_quat),
        )
        if self.dr_pd_scale_range != (1.0, 1.0):
            m = m.replace(
                actuator_gainprm=m.actuator_gainprm.at[self.arm_act, 0].multiply(dr.pd_scale),
                actuator_biasprm=m.actuator_biasprm.at[self.arm_act, 1].multiply(dr.pd_scale).at[self.arm_act, 2].multiply(dr.pd_scale),
            )
        return m

    # ------------------------------------------------------------------
    # Observation Builder (81-D Actor + 113-D Critic + 31-D 20 Hz History)
    # ------------------------------------------------------------------

    def observe(self, s: MobileStraightState) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return ``(actor_obs [81], critic_obs [113], hist_frame [31])``."""
        d = s.data
        q = d.qpos[self.arm_q]
        dq = d.qvel[self.arm_dq]
        bx, by, psi = s.base_x, s.base_y, s.base_psi

        # Nominal base-frame FK paddle pose (invariant to physical paddle-tilt DR!)
        p_pad_b, R_pad_b, _, _ = self.guard.base_frame_fk_and_jac_jax(self.model, q)
        n_pad_b = R_pad_b[:, 2]

        # 8-frame held Mocap ball positions transformed into CURRENT planar base frame
        p_hist_b = self._world_to_body_pos(s.ball_hist_world, bx, by, psi)  # (8, 3)
        pos_scale = jnp.array([0.25, 0.15, 0.40], dtype=jnp.float32)
        hist_norm = ((p_hist_b - self.nom_site_pos[None, :]) / pos_scale[None, :]).ravel()  # 24
        age_norm = jnp.clip(s.age_hist / jnp.float32(0.25), 0.0, 1.0)  # 8

        # Delayed/noisy Odom base twist (exactly what mx_robot_state provides on real MOZ1!)
        v_base_obs = s.odom_vel_ring[s.dr.odom_lag_steps]

        # Upper ViabPlan desired launch velocity using exact elapsed measurement span over held frames
        # (or causal latency-compensated world-frame ballistic tracker when d455_ball_tracker_enabled=True).
        p_latest_b = p_hist_b[0]
        dt_span_exact = jnp.float32(5.0 * self.dt) + s.age_hist[5] - s.age_hist[0]
        if self.use_ball_tracker and (s.ball_tracker is not None):
            p_obs_w_eff = s.ball_tracker.p_hat
            v_obs_w = s.ball_tracker.v_hat
            v_proxy_w = jnp.clip(v_obs_w, -4.0, 4.0)
            age_for_exp = jnp.float32(0.0)
        else:
            p_obs_w_eff = s.ball_hist_world[0]
            v_diff_w = jnp.clip((s.ball_hist_world[0] - s.ball_hist_world[5]) / jnp.maximum(dt_span_exact, jnp.float32(0.010)), -4.5, 4.5)
            ball_occ_obs = (s.age_hist[0] > jnp.float32(0.045)) | (dt_span_exact < jnp.float32(0.008))
            held_v_w = jnp.zeros(3, dtype=jnp.float32) if s.last_valid_v_ball_w is None else s.last_valid_v_ball_w
            v_obs_w = jnp.where(ball_occ_obs, held_v_w, v_diff_w)
            v_proxy_w = jnp.where(
                dt_span_exact >= jnp.float32(0.008),
                jnp.clip((s.ball_hist_world[0] - s.ball_hist_world[5]) / jnp.maximum(dt_span_exact, jnp.float32(0.010)), -4.0, 4.0),
                jnp.zeros(3, dtype=jnp.float32),
            )
            age_for_exp = s.age_hist[0]
        t_now_obs = s.step_idx.astype(jnp.float32) * jnp.float32(self.dt)
        p_hit_xy, _, ttc = self._ballistic_intercept_world_to_body(s, p_obs_w_eff, v_proxy_w, t_now_obs)
        sched_idx_obs = jnp.clip(s.flight_id, 0, self.startup_apex_sched.shape[0] - 1)
        guided_apex_obs = self.startup_apex_sched[sched_idx_obs]
        guided_vz_obs = jnp.sqrt(2.0 * jnp.float32(self.gravity) * jnp.maximum(guided_apex_obs - self.placed_ball_pos[2], 0.08))
        guided_T_obs = 2.0 * guided_vz_obs / jnp.float32(self.gravity)
        eff_target_T = jnp.where(s.phase == jnp.int32(0), guided_T_obs, s.target_T)
        v_out_des_b = self._desired_launch_vel_body(s, p_hit_xy, ttc, s.target_next_xy, s.target_T, causal_hold=True)
        v_out_des_b = jnp.where(
            s.phase == jnp.int32(0),
            jnp.array([0.0, 0.0, guided_vz_obs], dtype=jnp.float32),
            v_out_des_b,
        )
        if self.dr_max_occlusion_steps > 36:
            v_out_des_b = jnp.where(
                (s.phase == jnp.int32(1)) & (dt_span_exact < jnp.float32(0.008)),
                s.hit_vout_des_body,
                v_out_des_b,
            )

        pad_pos_norm = (p_pad_b - self.nom_site_pos) / jnp.array([0.25, 0.15, 0.20], dtype=jnp.float32)
        pad_rot_6 = R_pad_b[:, :2].ravel()
        mobile_ramp = jnp.where(
            (s.phase == jnp.int32(1)) & s.man_active,
            jnp.clip((s.step_idx.astype(jnp.float32) * jnp.float32(self.dt) - s.man_t_start_s) / 0.5, 0.0, 1.0),
            jnp.float32(0.0),
        )

        obs_parts = [
            q - self.q_prep,                                                     # 7
            dq / self.vmax,                                                      # 7
            (s.qref - q) / jnp.float32(0.35),                                    # 7
            s.previous_action,                                                   # 7
            pad_pos_norm,                                                        # 3
            pad_rot_6,                                                           # 6
            hist_norm,                                                           # 24
            age_norm,                                                            # 8
            jnp.atleast_1d(s.ball_observed.astype(jnp.float32)),                 # 1
            v_base_obs,                                                          # 3
            (s.target_next_xy - self.nom_site_pos[:2]) / jnp.float32(0.15),      # 2
            jnp.atleast_1d((eff_target_T - jnp.float32(0.52)) / jnp.float32(0.12)),  # 1
            v_out_des_b - jnp.array([0.0, 0.0, 2.55], dtype=jnp.float32),        # 3
        ]
        if self.explicit_ball_features:
            # 100% causal explicit intercept error (2), ttc (1), and rotating-frame v_rel_b (3) — exact NumPy twin!
            g_f = jnp.float32(self.gravity)
            p_m_w = p_obs_w_eff
            is_air_obs = (p_m_w[2] > self.nom_site_pos[2] + jnp.float32(0.045)) & (jnp.abs(v_obs_w[2]) > jnp.float32(0.25))
            dt_lat = jnp.where(is_air_obs, jnp.clip(age_for_exp, 0.0, 0.22), jnp.float32(0.0))
            p_now_w = p_m_w + v_obs_w * dt_lat + jnp.array([0.0, 0.0, -0.5 * g_f * dt_lat * dt_lat], dtype=jnp.float32)
            v_now_w = v_obs_w + jnp.array([0.0, 0.0, -g_f * dt_lat], dtype=jnp.float32)
            p_now_b = self._world_to_body_pos(p_now_w, bx, by, psi)
            v_now_w_b = self._world_to_body_vec(v_now_w, psi)
            vx_od, vy_od, wz_od = v_base_obs[0], v_base_obs[1], v_base_obs[2]
            v_rel_b_obs = v_now_w_b - jnp.array([vx_od - wz_od * p_now_b[1], vy_od + wz_od * p_now_b[0], 0.0], dtype=jnp.float32)
            z_pad_eff = jnp.clip(p_pad_b[2], self.guard.ws_lower[2], self.guard.ws_upper[2])
            z0_exp = p_now_w[2] - z_pad_eff - jnp.float32(self.ball_radius + self.racket_half_thick)
            disc_exp = jnp.maximum(v_now_w[2] * v_now_w[2] + jnp.float32(2.0) * g_f * z0_exp, 0.0)
            ttc_exp = jnp.where(is_air_obs, jnp.clip((v_now_w[2] + jnp.sqrt(disc_exp)) / g_f, 0.0, 0.80), jnp.float32(0.0))
            sp_exp = jnp.sqrt(jnp.sum(v_now_w * v_now_w) + jnp.float32(1e-12))
            drag_exp = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.float32(0.5 * self.nom_cd) * sp_exp * ttc_exp)
            phw_x = p_now_w[0] + v_now_w[0] * ttc_exp * drag_exp
            phw_y = p_now_w[1] + v_now_w[1] * ttc_exp * drag_exp
            dt_sub = ttc_exp * jnp.float32(0.25)
            bx_f, by_f, psi_f = bx, by, psi
            for _ in range(4):
                psi_m = psi_f + jnp.float32(0.5) * wz_od * dt_sub
                cm, sm = jnp.cos(psi_m), jnp.sin(psi_m)
                bx_f = bx_f + (cm * vx_od - sm * vy_od) * dt_sub
                by_f = by_f + (sm * vx_od + cm * vy_od) * dt_sub
                psi_f = psi_f + wz_od * dt_sub
            ck_f, sk_f = jnp.cos(psi_f), jnp.sin(psi_f)
            dx_f, dy_f = phw_x - bx_f, phw_y - by_f
            p_hit_exp_xy = jnp.array(
                [
                    jnp.clip(ck_f * dx_f + sk_f * dy_f, self.nom_site_pos[0] - jnp.float32(0.25), self.nom_site_pos[0] + jnp.float32(0.25)),
                    jnp.clip(-sk_f * dx_f + ck_f * dy_f, self.nom_site_pos[1] - jnp.float32(0.21), self.nom_site_pos[1] + jnp.float32(0.23)),
                ],
                dtype=jnp.float32,
            )
            obs_parts.extend(
                [
                    jnp.clip((p_hit_exp_xy - p_pad_b[:2]) / jnp.float32(0.15), -3.0, 3.0),   # 2
                    jnp.atleast_1d(jnp.clip(ttc_exp / jnp.float32(0.50), 0.0, 1.5)),         # 1
                    jnp.clip(v_rel_b_obs / jnp.float32(3.0), -2.0, 2.0),                     # 3
                ]
            )
        # Keep [phase, mobile_ramp] strictly as the final 2 entries (actor_obs[-2] == phase)!
        obs_parts.append(jnp.array([s.phase.astype(jnp.float32), mobile_ramp], dtype=jnp.float32))
        actor_obs = jnp.concatenate(obs_parts)  # 81 (legacy) or 87 (explicit_ball_features)

        # 31-D 20 Hz interaction history frame (smooth 50 ms ball displacement delta, zero 5 ms diff noise!)
        dp_ball_50ms = jnp.clip(p_latest_b - s.last_hist_ball_b, -0.35, 0.35)
        hist_frame = jnp.concatenate(
            [
                (p_latest_b - self.nom_site_pos) * jnp.float32(3.0),                 # 3
                dp_ball_50ms * jnp.float32(10.0),                                    # 3
                jnp.atleast_1d(jnp.clip(s.age_hist[0] / jnp.float32(0.25), 0.0, 1.0)),  # 1
                (p_pad_b - self.nom_site_pos) * jnp.float32(5.0),                    # 3
                (n_pad_b - jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)) * jnp.float32(5.0),  # 3
                q - self.q_prep,                                                     # 7
                s.previous_action,                                                   # 7
                v_base_obs,                                                          # 3
                jnp.atleast_1d((s.target_T - jnp.float32(0.52)) / jnp.float32(0.12)),  # 1
            ]
        )  # Total = 31

        # 32-D privileged state for Critic (exact rotating-frame relative velocity v_rel = R^T v_w - v_b - omega x p_b!)
        p_ball_true_b = self._world_to_body_pos(d.qpos[self.ball_q : self.ball_q + 3], bx, by, psi)
        v_ball_true_b = self._world_to_body_vec(d.qvel[self.ball_dq : self.ball_dq + 3], psi) - jnp.array(
            [s.base_vx - s.base_wz * p_ball_true_b[1], s.base_vy + s.base_wz * p_ball_true_b[0], 0.0],
            dtype=jnp.float32,
        )
        spin_true_b = self._world_to_body_vec(d.qvel[self.ball_dq + 3 : self.ball_dq + 6], psi) / jnp.float32(50.0)
        # Rotate static world disturbances into current body heading psi (matches phys_id_target & exact identity at psi=0!)
        cp_o, sp_o = jnp.cos(psi), jnp.sin(psi)
        aero_bx = cp_o * s.dr.aero_acc_xy[0] + sp_o * s.dr.aero_acc_xy[1]
        aero_by = -sp_o * s.dr.aero_acc_xy[0] + cp_o * s.dr.aero_acc_xy[1]
        ft_bx = cp_o * s.dr.floor_tilt[0] + sp_o * s.dr.floor_tilt[1]
        ft_by = -sp_o * s.dr.floor_tilt[0] + cp_o * s.dr.floor_tilt[1]
        if self.camera_model == "d455" and (s.cam_state is not None):
            bias_bx = s.cam_state.params.bias_body[0]
            bias_by = s.cam_state.params.bias_body[1]
            bias_bz = s.cam_state.params.bias_body[2]
        else:
            bias_bx = cp_o * s.dr.ball_bias[0] + sp_o * s.dr.ball_bias[1]
            bias_by = -sp_o * s.dr.ball_bias[0] + cp_o * s.dr.ball_bias[1]
            bias_bz = s.dr.ball_bias[2]
        rem_s = jnp.clip((s.max_steps - s.step_idx).astype(jnp.float32) * jnp.float32(self.dt) / jnp.float32(10.0), 0.0, 1.0)
        priv = jnp.concatenate(
            [
                (p_ball_true_b - self.nom_site_pos) * jnp.float32(3.0),              # 3
                v_ball_true_b / jnp.float32(3.0),                                    # 3
                spin_true_b,                                                         # 3
                jnp.array(
                    [
                        s.base_vx,
                        s.base_vy,
                        s.base_ax / 2.0,
                        s.base_ay / 2.0,
                        s.sway_ang[0] / 0.05,
                        s.sway_ang[1] / 0.05,
                        s.sway_vel[0] / 0.5,
                        s.sway_vel[1] / 0.5,
                        s.dr.mount_roll / math.radians(5.0),
                        s.dr.mount_pitch / math.radians(5.0),
                        (s.dr.contact_damp - self.nom_damp) / 0.08,
                        (s.dr.pair_friction[0] - self.nom_friction[0]) / 0.30,
                        aero_bx,
                        aero_by,
                        ft_bx / 0.05,
                        ft_by / 0.05,
                        bias_bx / 0.005,
                        bias_by / 0.005,
                        bias_bz / 0.015,
                        rem_s,
                        s.stable_streak.astype(jnp.float32) / float(self.stable_hits_req),
                        s.flight_apex_z / jnp.float32(self.apex_target),
                        s.startup_lift_peak,
                    ],
                    dtype=jnp.float32,
                ),  # 23 -> total 32
            ]
        )
        critic_obs = jnp.concatenate([actor_obs, priv])
        return actor_obs, critic_obs, hist_frame

    def transition_active(self, s: MobileStraightState) -> jax.Array:
        return s.activation_wait <= jnp.int32(0)

    # ------------------------------------------------------------------
    # Reset (Way-B Placed-Start Ball Resting on Right Paddle)
    # ------------------------------------------------------------------

    def reset(
        self,
        rng: jax.Array,
        lane: jax.Array,
        stage: jax.Array,
        *,
        stagger: bool = False,
        n_envs: int = 1,
    ) -> MobileStraightState:
        k_dr, k_q, k_b, k_man, k_tgt, k_cam, k_next = jax.random.split(rng, 7)
        dr_scale = self.stage_dr_scale[stage]
        v_max = self.stage_v_max[stage]
        a_max = self.stage_a_max[stage]
        wz_max = self.stage_wz_max[stage]
        abrupt_prob = self.stage_abrupt_prob[stage]
        wheel_slip_scale = self.stage_wheel_slip[stage]
        sway_max = self.stage_sway_max[stage]
        mobile_prob = self.stage_mobile_prob[stage]
        max_steps = self.stage_episode_steps[stage]
        viabplan_mode = self.stage_viabplan[stage]

        dr = self._sample_dr(k_dr, dr_scale, lane, mobile_prob, sway_max, wheel_slip_scale)
        step_model = self._patch_model(dr)

        # Arm starts at verified right_prepare_rad (tiny perturbation only with DR)
        q0 = jnp.clip(
            self.q_prep + jax.random.uniform(k_q, (ACT_DIM,), minval=-0.004, maxval=0.004) * dr_scale,
            self.qmin,
            self.qmax,
        )
        # Way-B placed-start: analytical floor_tilt + q0 + mount_tilt surface placement (0.02 mm exact, zero extra mjx.kinematics!).
        jb_xy = jax.random.uniform(k_b, (2,), minval=-0.006, maxval=0.006) * dr_scale
        dq0 = q0 - self.q_prep
        p_geom_b = self.nom_geom_pos + jnp.matmul(self.nom_geom_jpos, dq0, precision=jax.lax.Precision.HIGHEST)
        dth = jnp.matmul(self.nom_geom_jang, dq0, precision=jax.lax.Precision.HIGHEST)
        n_b = self.nom_site_mat[:, 2] + jnp.cross(dth, self.nom_site_mat[:, 2])
        n_b = n_b / jnp.maximum(jnp.linalg.norm(n_b), 1e-8)
        cr, sr = jnp.cos(dr.floor_tilt[0]), jnp.sin(dr.floor_tilt[0])
        cp, sp = jnp.cos(dr.floor_tilt[1]), jnp.sin(dr.floor_tilt[1])
        R_rx = jnp.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=jnp.float32)
        R_ry = jnp.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=jnp.float32)
        R_base = jnp.matmul(R_rx, R_ry, precision=jax.lax.Precision.HIGHEST)
        p_geom0 = self.base_tilt_pivot + jnp.matmul(R_base, p_geom_b - self.base_tilt_pivot, precision=jax.lax.Precision.HIGHEST)
        n_geom0 = jnp.matmul(R_base, n_b, precision=jax.lax.Precision.HIGHEST)
        t1_geom0 = jnp.matmul(R_base, self.nom_site_mat[:, 0], precision=jax.lax.Precision.HIGHEST)
        t2_geom0 = jnp.matmul(R_base, self.nom_site_mat[:, 1], precision=jax.lax.Precision.HIGHEST)
        # +0.40 mm clearance guarantees zero initial penetration even under simultaneous 2.5 deg mount_tilt + 6 mm jitter
        p_ball0 = (
            p_geom0
            + n_geom0 * jnp.float32(self.racket_half_thick + self.ball_radius + 0.0004)
            + t1_geom0 * jb_xy[0]
            + t2_geom0 * jb_xy[1]
        )

        d = self.template
        qpos = d.qpos.at[self.base_q].set(jnp.array([0.0, 0.0, dr.floor_tilt[0], dr.floor_tilt[1], 0.0], dtype=jnp.float32))
        qpos = qpos.at[self.arm_q].set(q0)
        qpos = qpos.at[self.ball_q : self.ball_q + 3].set(p_ball0)
        qpos = qpos.at[self.ball_q + 3 : self.ball_q + 7].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
        qvel = jnp.zeros_like(d.qvel)
        ctrl = jnp.zeros_like(d.ctrl)
        ctrl = ctrl.at[self.base_act].set(jnp.array([0.0, 0.0, dr.floor_tilt[0], dr.floor_tilt[1], 0.0], dtype=jnp.float32))
        ctrl = ctrl.at[self.arm_act].set(q0)
        d = mjx.forward(step_model, d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl))

        # Exact P_warm steady-state RMP covariance (eliminates cold-start filter mismatch!)
        rmp = init_joint_rmp_state(
            q0,
            target_position=q0,
            target_filter_length=self.rmp_params.target_filter_length,
            output_filter_length=self.rmp_params.output_filter_length,
        )
        cov_warm = jnp.broadcast_to(self.p_warm_cov[None, :, :], rmp.target_covariance.shape)
        rmp = rmp._replace(target_covariance=cov_warm)

        # Sample maneuver pattern & parameters (v1 straight-line or v2 RSS 3-DoF agile/abrupt/chicane/pivot/spin)
        um = jax.random.uniform(k_man, (12,), dtype=jnp.float32)
        man_active = (~dr.is_stationary_anchor) & (um[0] < mobile_prob) & (v_max > 0.01)
        sx = jnp.where(um[2] < 0.5, jnp.float32(1.0), jnp.float32(-1.0))
        sy = jnp.where(um[3] < 0.5, jnp.float32(1.0), jnp.float32(-1.0))
        diag_ang = um[4] * jnp.float32(2.0 * math.pi)
        if not self.rss_v2_maneuvers:
            # v1: 35% pure X, 35% pure Y, 20% L-corridor, 10% diagonal
            man_pattern = jnp.where(
                um[1] < 0.35,
                jnp.int32(0),
                jnp.where(um[1] < 0.70, jnp.int32(1), jnp.where(um[1] < 0.90, jnp.int32(2), jnp.int32(3))),
            )
            man_dir_x = jnp.where(
                man_pattern == 0,
                sx,
                jnp.where(man_pattern == 1, jnp.float32(0.0), jnp.where(man_pattern == 2, sx, jnp.cos(diag_ang))),
            )
            man_dir_y = jnp.where(
                man_pattern == 0,
                jnp.float32(0.0),
                jnp.where(man_pattern == 1, sy, jnp.where(man_pattern == 2, sy, jnp.sin(diag_ang))),
            )
            man_pause_s = jnp.float32(0.35) + um[8] * jnp.float32(1.05)
            man_wz_max = jnp.float32(0.0)
        else:
            # v2 RSS: 25% Tight/Sudden Abrupt Reversal, 25% Chicane/Doorway-Slalom, 25% Sharp-Pivot L, 25% Spin-Reversal
            man_pattern = jnp.clip(jnp.floor(um[1] * 4.0).astype(jnp.int32), 0, 3)
            # For patterns 0, 1, 3 allow pure X (40%), pure Y (40%), or arbitrary angle (20%)
            ax_sel = um[9]
            dx_axis = jnp.where(ax_sel < 0.40, sx, jnp.where(ax_sel < 0.80, jnp.float32(0.0), jnp.cos(diag_ang)))
            dy_axis = jnp.where(ax_sel < 0.40, jnp.float32(0.0), jnp.where(ax_sel < 0.80, sy, jnp.sin(diag_ang)))
            man_dir_x = jnp.where(man_pattern == 2, sx, dx_axis)
            man_dir_y = jnp.where(man_pattern == 2, sy, dy_axis)
            # Zero-pause abrupt reversals with probability abrupt_prob!
            is_abrupt = um[10] < abrupt_prob
            man_pause_s = jnp.where(is_abrupt, jnp.float32(0.0), jnp.float32(0.15) + um[8] * jnp.float32(0.55))
            w_lo = jnp.minimum(jnp.float32(0.20), wz_max)
            man_wz_max = jnp.where(wz_max > 0.01, (w_lo + um[11] * jnp.maximum(wz_max - w_lo, 0.0)) * sx, jnp.float32(0.0))

        v_lo = jnp.minimum(jnp.float32(0.12 if self.rss_v2_maneuvers else 0.08), v_max)
        man_v_cruise = v_lo + um[5] * jnp.maximum(v_max - v_lo, 0.0)
        a_lo = jnp.minimum(jnp.float32(0.80 if self.rss_v2_maneuvers else 0.35), a_max)
        man_accel = a_lo + um[6] * jnp.maximum(a_max - a_lo, 0.0)
        # Leg length uniformly in [0.75, max_travel_m] (always <= max_travel_m)
        man_leg_dist = jnp.float32(0.75) + um[7] * jnp.maximum(jnp.float32(self.max_travel_m - 0.75), 0.1)

        # Initial ballistic target = nominal stationary center
        target_next_xy = self.nom_site_pos[:2]
        target_T = jnp.float32(0.52)

        p_obs0 = p_ball0 + dr.ball_bias
        mocap_entry0 = jnp.concatenate([p_obs0, jnp.array([0.0], dtype=jnp.float32)])
        ball_hist_init = jnp.tile(p_obs0[None, :], (BALL_HIST_FRAMES, 1))
        age_hist_init = jnp.zeros(BALL_HIST_FRAMES, dtype=jnp.float32)
        cam_state_init = None
        ball_tracker_init = None
        if self.camera_model == "d455":
            # Stratified multi-rate & multi-pitch camera lanes:
            # 15% clean/Mocap anchor (m20 in 0,1,2), 50% 90Hz D455 (3..12), 35% 60Hz D455 (13..19),
            # 30% legacy Head-1=40 deg (4,7,11,14,17,19), 25% 1.25x stress (10,11,12,18,19).
            m20 = lane % jnp.int32(20)
            is_clean_cam = (m20 == 0) | (m20 == 1) | (m20 == 2)
            is_60hz = m20 >= jnp.int32(13)
            is_stress_cam = (m20 == 10) | (m20 == 11) | (m20 == 12) | (m20 == 18) | (m20 == 19)
            if self.d455_head_pitch_mode == "40deg":
                use_40deg = jnp.bool_(True)
            elif self.d455_head_pitch_mode == "33deg":
                use_40deg = jnp.bool_(False)
            else:
                use_40deg = (m20 == 4) | (m20 == 7) | (m20 == 11) | (m20 == 14) | (m20 == 17) | (m20 == 19)
            cam_mult = jnp.where(
                is_clean_cam,
                jnp.float32(0.0),
                jnp.where(is_stress_cam, jnp.float32(self.d455_stress_cam_mult), jnp.float32(1.0)),
            )
            lane_cam_scale = self.stage_cam_scale[stage] * cam_mult
            lane_hz = jnp.where(is_clean_cam, jnp.float32(90.9), jnp.where(is_60hz, jnp.float32(60.0), jnp.float32(90.0)))
            T_base_use = jnp.where(use_40deg, self.T_base_ir1_40, self.T_base_ir1_33)
            R_head_use = jnp.where(use_40deg, self.R_head_ir1_40, self.R_head_ir1_33)
            p_head_use = jnp.where(use_40deg, self.p_head_ir1_40, self.p_head_ir1_33)
            cam_state_init = init_mobile_camera_state_jax(
                k_cam,
                p_ball0,
                jnp.zeros(3, dtype=jnp.float32),
                d.xpos[self.head_body],
                d.xmat[self.head_body].reshape(3, 3),
                jnp.zeros(3, dtype=jnp.float32),
                T_base_use,
                R_head_use,
                p_head_use,
                self.d455_cfg,
                dr_scale=lane_cam_scale,
                obs_hz_override=lane_hz,
            )
            p_obs0 = cam_state_init.last_valid_pos
            ball_hist_init = jnp.tile(p_obs0[None, :], (BALL_HIST_FRAMES, 1))
            age_hist_init = jnp.full(BALL_HIST_FRAMES, cam_state_init.last_valid_age_s, dtype=jnp.float32)
        if self.use_ball_tracker:
            ball_tracker_init = init_ball_tracker_jax(ball_hist_init, age_hist_init)
            ball_hist_init = jnp.tile(ball_tracker_init.p_hat[None, :], (BALL_HIST_FRAMES, 1))
            age_hist_init = jnp.zeros(BALL_HIST_FRAMES, dtype=jnp.float32)
        wait = (
            ((lane * max_steps) // jnp.int32(max(n_envs, 1))).astype(jnp.int32)
            if stagger
            else jnp.int32(0)
        )

        state = MobileStraightState(
            data=d,
            rmp=rmp,
            qref=q0,
            delay_ring=jnp.tile(q0[None, :], (self.ring_length, 1)),
            vel_delay_ring=jnp.zeros((self.ring_length, ACT_DIM), dtype=jnp.float32),
            delay_tick=jnp.int32(0),
            previous_action=jnp.zeros(ACT_DIM, dtype=jnp.float32),
            base_x=jnp.float32(0.0),
            base_y=jnp.float32(0.0),
            base_psi=jnp.float32(0.0),
            base_vx=jnp.float32(0.0),
            base_vy=jnp.float32(0.0),
            base_wz=jnp.float32(0.0),
            base_ax=jnp.float32(0.0),
            base_ay=jnp.float32(0.0),
            base_cmd_ring=jnp.zeros((14, 3), dtype=jnp.float32),
            odom_vel_ring=jnp.zeros((6, 3), dtype=jnp.float32),
            sway_ang=jnp.zeros(2, dtype=jnp.float32),
            sway_vel=jnp.zeros(2, dtype=jnp.float32),
            man_active=man_active,
            man_pattern=man_pattern,
            man_dir_x=man_dir_x,
            man_dir_y=man_dir_y,
            man_v_cruise=man_v_cruise,
            man_accel=man_accel,
            man_leg_dist=man_leg_dist,
            man_pause_s=man_pause_s,
            man_t_start_s=jnp.float32(999.0),
            man_viabplan_mode=viabplan_mode,
            ball_hist_world=ball_hist_init,
            age_hist=age_hist_init,
            mocap_ring=jnp.tile(mocap_entry0[None, :], (6, 1)),
            mocap_refresh_phase=jax.random.uniform(k_tgt, (), dtype=jnp.float32),
            ball_observed=jnp.bool_(True),
            last_hist_ball_b=ball_hist_init[0],
            hist_buf=jnp.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=jnp.float32),
            target_next_xy=target_next_xy,
            target_T=target_T,
            hit_target_xy=target_next_xy,
            hit_target_T=target_T,
            hit_vout_des_body=jnp.array([0.0, 0.0, 2.55], dtype=jnp.float32),
            hit_impact_ecc=jnp.float32(0.0),
            pending_vout_check=jnp.bool_(False),
            vout_check_step=jnp.int32(-1),
            phase=jnp.int32(0),
            in_contact=jnp.bool_(True),
            contact_ecc=jnp.float32(0.0),
            contact_hold_steps=jnp.int32(0),
            flight_active=jnp.bool_(False),
            flight_id=jnp.int32(0),
            flight_ticks=jnp.int32(0),
            flight_apex_z=p_ball0[2],
            last_hit_step=jnp.int32(0),
            stable_streak=jnp.int32(0),
            total_hits=jnp.int32(0),
            startup_lift_peak=jnp.float32(0.0),
            first_depart_paid=jnp.bool_(False),
            dr=dr,
            step_idx=jnp.int32(0),
            max_steps=max_steps,
            activation_wait=wait,
            lane=lane,
            ep_return=jnp.float32(0.0),
            rng=k_next,
            ep_max_travel_m=jnp.float32(0.0),
            man_wz_max=man_wz_max,
            last_valid_v_ball_w=jnp.zeros(3, dtype=jnp.float32),
            cam_state=cam_state_init,
            ball_tracker=ball_tracker_init,
        )
        _, _, h0 = self.observe(state)
        return state._replace(hist_buf=jnp.tile(h0[None, :], (HIST_LEN, 1)))

    # ------------------------------------------------------------------
    # Active 200 Hz Step (with 5 x 1 kHz Physics + RMP + VFF + Base Delay)
    # ------------------------------------------------------------------

    def step(
        self,
        s: MobileStraightState,
        action: jax.Array,
        stage: jax.Array,
    ) -> tuple[MobileStraightState, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        """Advance one 200 Hz step; idle lanes decrement activation_wait with zero side effects."""
        return jax.lax.cond(
            s.activation_wait > jnp.int32(0),
            lambda st: self._wait_step(st),
            lambda st: self._active_step(st, action, stage),
            s,
        )

    def _zero_metrics(self) -> dict[str, jax.Array]:
        z = jnp.float32(0.0)
        return {
            "episodes": z,
            "successes": z,
            "stationary_episodes": z,
            "stationary_successes": z,
            "mobile_episodes": z,
            "mobile_successes": z,
            "mobile_travel_sum": z,
            "hits": z,
            "land_err_sum": z,
            "land_err_count": z,
            "apex_in_band_sum": z,
            "apex_count": z,
            "center_ecc_sum": z,
            "center_ecc_count": z,
            "ang_vel_sq_sum": z,
            "ang_vel_count": z,
            "swivel_deg_sum": z,
            "elbow_z_sum": z,
            "posture_step_count": z,
            "max_trk_rad": z,
            "max_travel_m": z,
            "cbf_intervened": z,
            "phys_id_target": jnp.zeros(PHYS_ID_DIM, dtype=jnp.float32),
            "phys_id_mask": jnp.zeros(PHYS_ID_DIM, dtype=jnp.float32),
            **(
                {
                    "d455_in_fov_sum": z,
                    "d455_cliff_drop_sum": z,
                    "d455_obs_valid_sum": z,
                    "d455_z_cam_min_m": jnp.float32(1.0),
                }
                if self.camera_model == "d455"
                else {}
            ),
        }

    def _wait_step(self, s: MobileStraightState):
        ns = s._replace(activation_wait=s.activation_wait - jnp.int32(1))
        aobs, cobs, _ = self.observe(ns)
        return ns, aobs, cobs, jnp.float32(0.0), jnp.bool_(False), self._zero_metrics()

    def _active_step(self, s: MobileStraightState, action: jax.Array, stage: jax.Array):
        rng, k_hold, k_obs, k_tgt, k_rst = jax.random.split(s.rng, 5)
        dt = jnp.float32(self.dt)
        step_model = self._patch_model(s.dr)

        # 1. 24-sweep CBF workspace & unified per-stage roll/pitch safety projection (ZERO wall jump at phase 0->1!)
        q_meas = s.data.qpos[self.arm_q]
        qref_n, executed, cbf_intervened = project_single_arm_qvel_jax(
            self.model,
            self.guard,
            s.qref,
            q_meas,
            action,
            self.vmax,
            self.qmin,
            self.qmax,
            self.dt,
            is_startup=(s.phase == jnp.int32(0)),
            rp_limit_rad_override=self.stage_rp_limit_rad[stage],
        )

        # 2. Advance 1 kHz recovered RMP (5 microsteps) with P_warm & DR gain/drop
        target_updated = jax.random.uniform(k_hold, (), dtype=jnp.float32) >= s.dr.rmp_hold_prob
        vel_target = (qref_n - s.qref) / dt if self.rmp_input_mode == "position_velocity" else None
        rmp_n, q_hist, qd_hist, _ = joint_rmp_step(
            s.rmp,
            qref_n,
            self.qmin,
            self.qmax,
            self.vmax,
            self.amax,
            self.jmax,
            self.rmp_params,
            self.sim_dt,
            jnt_kp=self.rmp_kp_nom * s.dr.rmp_kp_mult,
            jnt_kd=self.rmp_kd_nom * s.dr.rmp_kd_mult,
            velocity_target=vel_target,
            servo_steps=self.microsteps,
            target_update_delay_steps=self.rmp_target_delay,
            target_updated=target_updated,
            use_safety_bounds=True,
            use_jerk_limit=self.rmp_jerk_limit,
            return_history=True,
        )

        # 3. Advance calibrated 3-DoF omnidirectional base with TRUE 42.6 ms delay ring + FOPDT + wheel slip + 2.2 Hz sway
        t_now = s.step_idx.astype(jnp.float32) * dt
        u_raw = self._straight_maneuver_cmd(s, t_now)
        base_cmd_ring_n = jnp.concatenate([u_raw[None, :], s.base_cmd_ring[:-1]], axis=0)
        u_delayed = base_cmd_ring_n[s.dr.base_delay_steps]

        tc_x = jnp.float32(self.b["tc_vx_s"]) * s.dr.base_tc_scale
        tc_y = jnp.float32(self.b["tc_vy_s"]) * s.dr.base_tc_scale
        tc_w = jnp.float32(self.b["tc_wz_s"]) * s.dr.base_tc_scale
        dvx = jnp.clip((jnp.float32(self.b["gain_vx"]) * u_delayed[0] - s.base_vx) / tc_x, -jnp.float32(self.b["a_brake_x_m_s2"]), jnp.float32(self.b["a_acc_x_m_s2"]))
        dvy = jnp.clip((jnp.float32(self.b["gain_vy"]) * u_delayed[1] - s.base_vy) / tc_y, -jnp.float32(self.b["a_brake_y_m_s2"]), jnp.float32(self.b["a_acc_y_m_s2"]))
        dwz = jnp.clip((jnp.float32(self.b["gain_wz"]) * u_delayed[2] - s.base_wz) / tc_w, -jnp.float32(self.alpha_brk_wz), jnp.float32(self.alpha_acc_wz))
        # High-acceleration omni-wheel traction slip (scales acceleration transfer & biases wheel odom, never 200 Hz velocity drag!)
        slip_trig = jnp.clip((jnp.hypot(dvx, dvy) + jnp.float32(0.35) * jnp.abs(dwz) - jnp.float32(0.55)) / jnp.float32(1.40), 0.0, 1.0)
        slip_frac = s.dr.wheel_slip * slip_trig
        dvx_gnd = dvx * (jnp.float32(1.0) - slip_frac) - jnp.float32(0.25) * slip_frac * dvy
        dvy_gnd = dvy * (jnp.float32(1.0) - slip_frac) + jnp.float32(0.25) * slip_frac * dvx
        dwz_gnd = dwz * (jnp.float32(1.0) - jnp.float32(0.70) * slip_frac)
        vx_n = s.base_vx + dvx_gnd * dt
        vy_n = s.base_vy + dvy_gnd * dt
        wz_n = s.base_wz + dwz_gnd * dt

        psi_mid = s.base_psi + jnp.float32(0.5) * (s.base_wz + wz_n) * dt
        vx_mid = jnp.float32(0.5) * (s.base_vx + vx_n)
        vy_mid = jnp.float32(0.5) * (s.base_vy + vy_n)
        cm, sm = jnp.cos(psi_mid), jnp.sin(psi_mid)
        bx_n = s.base_x + (cm * vx_mid - sm * vy_mid) * dt
        by_n = s.base_y + (sm * vx_mid + cm * vy_mid) * dt
        psi_n = s.base_psi + jnp.float32(0.5) * (s.base_wz + wz_n) * dt

        # 2.2 Hz 2nd-order chassis sway excited by planar + yaw ground accel + static floor tilt
        wn = jnp.float32(2.0 * math.pi * float(self.b["sway_freq_hz"]))
        zeta = jnp.float32(self.b["sway_damping_ratio"])
        k_sw = jnp.float32(math.radians(float(self.b["sway_gain_deg_per_mps2"]))) * s.dr.sway_scale
        k_sw_w = jnp.float32(math.radians(self.sway_gain_yaw_deg)) * s.dr.sway_scale
        u_sw = jnp.array([-k_sw * dvy_gnd - k_sw_w * dwz_gnd, k_sw * dvx_gnd + jnp.float32(0.6) * k_sw_w * dwz_gnd], dtype=jnp.float32)
        sw_acc = wn * wn * (u_sw - s.sway_ang) - 2.0 * zeta * wn * s.sway_vel
        sw_vel_n = s.sway_vel + sw_acc * dt
        sw_ang_n = jnp.clip(s.sway_ang + sw_vel_n * dt, -0.07, 0.07)
        # Rotate body-frame chassis sway into world-frame (base_roll, base_pitch precede base_yaw in XML!)
        c_p0, s_p0 = jnp.cos(s.base_psi), jnp.sin(s.base_psi)
        c_p1, s_p1 = jnp.cos(psi_n), jnp.sin(psi_n)
        sw0_w = jnp.array([c_p0 * s.sway_ang[0] - s_p0 * s.sway_ang[1], s_p0 * s.sway_ang[0] + c_p0 * s.sway_ang[1]], dtype=jnp.float32)
        sw1_w = jnp.array([c_p1 * sw_ang_n[0] - s_p1 * sw_ang_n[1], s_p1 * sw_ang_n[0] + c_p1 * sw_ang_n[1]], dtype=jnp.float32)
        total_tilt = sw1_w + s.dr.floor_tilt

        # Odom base velocity buffer sees wheel-spin overshoot during slip + scale error + light noise
        ko_v, ko_p, ko_occ = jax.random.split(k_obs, 3)
        vx_odom = vx_n + slip_frac * (jnp.float32(self.b["gain_vx"]) * u_delayed[0] - vx_n)
        vy_odom = vy_n + slip_frac * (jnp.float32(self.b["gain_vy"]) * u_delayed[1] - vy_n)
        wz_odom = wz_n + jnp.float32(0.70) * slip_frac * (jnp.float32(self.b["gain_wz"]) * u_delayed[2] - wz_n)
        v_odom_now = jnp.array(
            [vx_odom * s.dr.odom_scale, vy_odom * s.dr.odom_scale, wz_odom * s.dr.odom_scale],
            dtype=jnp.float32,
        ) + jax.random.normal(ko_v, (3,)) * jnp.array([0.005, 0.005, 0.008], dtype=jnp.float32)
        odom_vel_ring_n = jnp.concatenate([v_odom_now[None, :], s.odom_vel_ring[:-1]], axis=0)

        # 4. Step 1 kHz MuJoCo-MJX (5 substeps) with servo VFF, aerodynamic drag, & native contact hysteresis
        base_ctrl_start = jnp.array([s.base_x, s.base_y, sw0_w[0] + s.dr.floor_tilt[0], sw0_w[1] + s.dr.floor_tilt[1], s.base_psi], dtype=jnp.float32)
        base_ctrl_end = jnp.array([bx_n, by_n, total_tilt[0], total_tilt[1], psi_n], dtype=jnp.float32)
        aero_f = jnp.array([self.ball_mass * s.dr.aero_acc_xy[0], self.ball_mass * s.dr.aero_acc_xy[1], 0.0], dtype=jnp.float32)

        def _micro(carry, sub_idx):
            d_c, ring_c, vring_c, tick_c, contact_c, enter_any, leave_any, min_ecc, apex_c, fl_ticks_c = carry
            frac = (sub_idx.astype(jnp.float32) + 1.0) / jnp.float32(self.microsteps)
            b_ctrl = base_ctrl_start + frac * (base_ctrl_end - base_ctrl_start)

            q_cmd = q_hist[sub_idx]
            qd_cmd = qd_hist[sub_idx]
            ring_n = ring_c.at[tick_c % self.ring_length].set(q_cmd)
            vring_n = vring_c.at[tick_c % self.ring_length].set(qd_cmd)
            idx = (tick_c - (self.rmp_output_delay + s.dr.arm_lag_ticks)) % self.ring_length
            q_del = ring_n[idx, jnp.arange(ACT_DIM)]
            qd_del = vring_n[idx, jnp.arange(ACT_DIM)]
            if self.pd_vff_enabled:
                arm_ctrl = jnp.clip(q_del + s.dr.vff_scale * self.pd_vel_scale * qd_del, self.ctrl_lo, self.ctrl_hi)
            else:
                arm_ctrl = q_del

            # Apply lateral aero/wind force + semi-implicit quadratic drag while airborne
            v_b = d_c.qvel[self.ball_dq : self.ball_dq + 3]
            v_spd = jnp.sqrt(jnp.sum(v_b * v_b) + 1e-12)
            drag_f = jnp.where(
                contact_c,
                jnp.zeros(3, dtype=jnp.float32),
                -jnp.float32(self.ball_mass) * s.dr.air_drag * v_spd * v_b + aero_f,
            )
            xfrc = d_c.xfrc_applied.at[self.ball_body, :3].set(drag_f)
            ctrl_vec = d_c.ctrl.at[self.base_act].set(b_ctrl).at[self.arm_act].set(arm_ctrl)
            d_n = mjx.step(step_model, d_c.replace(ctrl=ctrl_vec, xfrc_applied=xfrc))
            d_n = mjx.kinematics(step_model, d_n)

            # Native solver contact + hysteresis retention (exact 2arms logic)
            con = d_n.contact
            pair_hit = (
                (con.dist < 0.0)
                & (
                    ((con.geom1 == self.ball_gid) & (con.geom2 == self.racket_gid))
                    | ((con.geom2 == self.ball_gid) & (con.geom1 == self.racket_gid))
                )
            )
            touching = jnp.any(pair_hit)
            p_ball_w = d_n.qpos[self.ball_q : self.ball_q + 3]
            p_site_w = d_n.site_xpos[self.ee_site]
            p_geom_w = d_n.geom_xpos[self.racket_gid]
            R_site_w = d_n.site_xmat[self.ee_site].reshape(3, 3)
            local = jnp.matmul(R_site_w.T, p_ball_w - p_geom_w, precision=jax.lax.Precision.HIGHEST)
            radial = jnp.maximum(jnp.hypot(local[0], local[1]) - jnp.float32(self.racket_radius), 0.0)
            axial = jnp.maximum(jnp.abs(local[2]) - jnp.float32(self.racket_half_thick), 0.0)
            retained = contact_c & (jnp.hypot(radial, axial) < jnp.float32(self.ball_radius + self.contact_release_gap))
            active = touching | retained

            enter = touching & (~contact_c)
            leave = contact_c & (~active)

            # Native solver contact point projected into paddle plane
            n_w = R_site_w[:, 2]
            offsets = con.pos - p_site_w[None, :]
            tangent = offsets - jnp.sum(offsets * n_w[None, :], axis=-1, keepdims=True) * n_w[None, :]
            ecc_all = jnp.linalg.norm(tangent, axis=-1)
            ecc_native = jnp.min(jnp.where(pair_hit, ecc_all, jnp.float32(1e6)))
            ecc_proj = jnp.hypot(local[0], local[1])
            ecc_now = jnp.where(ecc_native < 1.0, ecc_native, ecc_proj)

            # Dec-8 radial edge-impact COR drop on genuine upward departure (ecc > 35 mm)
            edge_frac = jnp.clip((jnp.minimum(min_ecc, ecc_now) - jnp.float32(0.035)) / jnp.float32(0.030), 0.0, 1.0)
            v_post = d_n.qvel[self.ball_dq : self.ball_dq + 3]
            apply_edge = leave & (v_post[2] > 0.3) & (s.dr.edge_cor_drop > 0.0) & (edge_frac > 0.0)
            v_n_comp = jnp.dot(v_post, n_w)
            dv_edge = -s.dr.edge_cor_drop * edge_frac * jnp.maximum(v_n_comp, 0.0) * n_w
            d_n = d_n.replace(qvel=d_n.qvel.at[self.ball_dq : self.ball_dq + 3].set(jnp.where(apply_edge, v_post + dv_edge, v_post)))

            min_ecc_n = jnp.where(touching, jnp.minimum(min_ecc, ecc_now), min_ecc)
            apex_n = jnp.maximum(apex_c, p_ball_w[2])
            fl_ticks_n = fl_ticks_c + (~active).astype(jnp.int32)
            return (
                d_n,
                ring_n,
                vring_n,
                tick_c + jnp.int32(1),
                active,
                enter_any | enter,
                leave_any | leave,
                min_ecc_n,
                apex_n,
                fl_ticks_n,
            ), None

        (
            d_next,
            delay_ring_n,
            vel_delay_ring_n,
            delay_tick_n,
            contact_n,
            hit_enter,
            hit_leave,
            impact_ecc_raw,
            apex_sub_max,
            flight_ticks_sub,
        ), _ = jax.lax.scan(
            _micro,
            (
                s.data,
                s.delay_ring,
                s.vel_delay_ring,
                s.delay_tick,
                s.in_contact,
                jnp.bool_(False),
                jnp.bool_(False),
                jnp.where(s.in_contact, s.contact_ecc, jnp.float32(0.10)),
                s.flight_apex_z,
                s.flight_ticks,
            ),
            jnp.arange(self.microsteps, dtype=jnp.int32),
        )

        step_n = s.step_idx + jnp.int32(1)
        t_next = step_n.astype(jnp.float32) * dt

        # 5. Update ball observation (either head-mounted D455 camera + causal tracker OR legacy 90.9 Hz Mocap)
        p_ball_w = d_next.qpos[self.ball_q : self.ball_q + 3]
        v_ball_w = d_next.qvel[self.ball_dq : self.ball_dq + 3]
        in_occ = (step_n >= s.dr.occ_start_step) & (step_n <= s.dr.occ_end_step)

        cam_state_n = s.cam_state
        ball_tracker_n = s.ball_tracker
        d455_diag = None
        if self.camera_model == "d455":
            cam_state_n, meas_pos, meas_age_s, frame_valid, d455_diag = step_mobile_camera_observation_jax(
                ko_p,
                s.cam_state,
                p_ball_w,
                v_ball_w,
                d_next.xpos[self.head_body],
                d_next.xmat[self.head_body].reshape(3, 3),
                jnp.array([bx_n, by_n, psi_n], dtype=jnp.float32),
                self.d455_cfg,
                ext_occluded=in_occ,
            )
            mocap_ring_n = s.mocap_ring
            refresh_phase_n = s.mocap_refresh_phase
            if self.use_ball_tracker:
                ball_tracker_n, latest_pos, latest_age = step_ball_tracker_jax(
                    s.ball_tracker,
                    meas_pos,
                    meas_age_s,
                    frame_valid,
                    dt_ctrl=self.dt,
                    rest_z_max=self.tracker_rest_z_max,
                    smooth_mode=self.tracker_smooth,
                    tracker_mode=self.tracker_mode,
                )
                ball_obs_ok = cam_state_n.has_valid & (latest_age < jnp.float32(0.25))
                last_valid_v_n = ball_tracker_n.v_hat
            else:
                latest_pos = meas_pos
                latest_age = meas_age_s
                ball_obs_ok = cam_state_n.has_valid & (latest_age < jnp.float32(0.25))
                dt_span_n = jnp.float32(5.0 * self.dt) + s.age_hist[4] - latest_age
                v_valid_now = (latest_age <= jnp.float32(0.045)) & (dt_span_n >= jnp.float32(0.008))
                v_diff_n = jnp.clip((latest_pos - s.ball_hist_world[4]) / jnp.maximum(dt_span_n, jnp.float32(0.010)), -4.5, 4.5)
                prev_valid_v = jnp.zeros(3, dtype=jnp.float32) if s.last_valid_v_ball_w is None else s.last_valid_v_ball_w
                last_valid_v_n = jnp.where(v_valid_now, v_diff_n, prev_valid_v)
            ball_hist_n = jnp.concatenate([latest_pos[None, :], s.ball_hist_world[:-1]], axis=0)
            age_hist_n = jnp.concatenate([jnp.atleast_1d(latest_age), s.age_hist[:-1]], axis=0)
        else:
            p_meas_w = p_ball_w + s.dr.ball_bias + jax.random.normal(ko_p, (3,)) * s.dr.mocap_noise_std
            phase_acc = s.mocap_refresh_phase + jnp.float32(float(self.t.get("observation_hz", 90.9)) * self.dt)
            refresh_tick = phase_acc >= jnp.float32(1.0)
            refresh_phase_n = phase_acc - refresh_tick.astype(jnp.float32)
            drop_mc = jax.random.uniform(ko_occ, (), dtype=jnp.float32) < s.dr.obs_drop_prob

            newest_mocap = jnp.where(
                refresh_tick & (~in_occ) & (~drop_mc),
                jnp.concatenate([p_meas_w, jnp.array([t_next], dtype=jnp.float32)]),
                s.mocap_ring[0],
            )
            mocap_ring_n = jnp.concatenate([newest_mocap[None, :], s.mocap_ring[:-1]], axis=0)
            delayed_m = mocap_ring_n[s.dr.mocap_lag_steps]
            if self.use_ball_tracker:
                new_sample_trk = (~in_occ) & (delayed_m[3] > (s.mocap_ring[s.dr.mocap_lag_steps, 3] + jnp.float32(1e-6)))
                raw_pos_trk = delayed_m[:3]
                raw_age_trk = jnp.maximum(t_next - delayed_m[3], jnp.float32(0.0))
                ball_tracker_n, latest_pos, latest_age = step_ball_tracker_jax(
                    s.ball_tracker,
                    raw_pos_trk,
                    raw_age_trk,
                    new_sample_trk,
                    dt_ctrl=self.dt,
                    rest_z_max=self.tracker_rest_z_max,
                    smooth_mode=self.tracker_smooth,
                    tracker_mode=self.tracker_mode,
                )
                ball_hist_n = jnp.concatenate([latest_pos[None, :], s.ball_hist_world[:-1]], axis=0)
                age_hist_n = jnp.concatenate([jnp.atleast_1d(latest_age), s.age_hist[:-1]], axis=0)
                ball_obs_ok = latest_age < jnp.float32(0.25)
                last_valid_v_n = ball_tracker_n.v_hat
            else:
                new_sample_arrived = (~in_occ) & (delayed_m[3] > (t_next - s.age_hist[0] - dt + 1e-6))
                latest_pos = jnp.where(new_sample_arrived, delayed_m[:3], s.ball_hist_world[0])
                latest_age = jnp.where(new_sample_arrived, jnp.maximum(t_next - delayed_m[3], 0.0), s.age_hist[0] + dt)
                ball_hist_n = jnp.concatenate([latest_pos[None, :], s.ball_hist_world[:-1]], axis=0)
                age_hist_n = jnp.concatenate([jnp.atleast_1d(latest_age), s.age_hist[:-1]], axis=0)
                ball_obs_ok = latest_age < jnp.float32(0.25)
                dt_span_n = jnp.float32(5.0 * self.dt) + age_hist_n[5] - age_hist_n[0]
                v_valid_now = (age_hist_n[0] <= jnp.float32(0.045)) & (dt_span_n >= jnp.float32(0.008))
                v_diff_n = jnp.clip((ball_hist_n[0] - ball_hist_n[5]) / jnp.maximum(dt_span_n, jnp.float32(0.010)), -4.5, 4.5)
                prev_valid_v = jnp.zeros(3, dtype=jnp.float32) if s.last_valid_v_ball_w is None else s.last_valid_v_ball_w
                last_valid_v_n = jnp.where(v_valid_now, v_diff_n, prev_valid_v)

        # 6. Way-B Launch -> Stationary Stabilization -> Mobile Straight-Walk State Machine & Rewards
        p_ball_b = self._world_to_body_pos(p_ball_w, bx_n, by_n, psi_n)
        v_ball_b = self._world_to_body_vec(v_ball_w, psi_n) - jnp.array([vx_n, vy_n, 0.0], dtype=jnp.float32)
        p_pad_b, R_pad_b, _, _ = self.guard.base_frame_fk_and_jac_jax(self.model, d_next.qpos[self.arm_q])
        n_pad_b = R_pad_b[:, 2]
        v_pad_lin_b, v_pad_ang_b = self._racket_body_velocities(d_next, psi_n)

        # Genuine departure starts a new free flight; genuine catch completes previous flight
        valid_depart = hit_leave & (~s.flight_active) & (v_ball_b[2] > 0.35)
        flight_id_n = s.flight_id + valid_depart.astype(jnp.int32)
        prev_flight_s = flight_ticks_sub.astype(jnp.float32) * jnp.float32(self.sim_dt)
        min_fl_s = jnp.where(s.flight_id <= jnp.int32(3), jnp.float32(0.14), jnp.float32(0.22))
        min_apex = self.nom_site_pos[2] + jnp.where(s.flight_id <= jnp.int32(3), jnp.float32(0.055), jnp.float32(0.095))
        valid_catch = hit_enter & s.flight_active & (prev_flight_s >= min_fl_s) & (apex_sub_max >= min_apex)
        # Any contact entry ends the active flight flag so weak bounces can recover cleanly (anti-balance guard stays active)
        flight_active_n = jnp.where(hit_enter, jnp.bool_(False), s.flight_active | valid_depart)
        flight_ticks_n = jnp.where(valid_depart | valid_catch, jnp.int32(0), jnp.where(flight_active_n, flight_ticks_sub, jnp.int32(0)))
        flight_apex_n = jnp.where(valid_depart, p_ball_b[2], jnp.where(flight_active_n, apex_sub_max, p_ball_b[2]))
        impact_ecc = jnp.minimum(impact_ecc_raw, jnp.float32(0.10))
        contact_ecc_n = jnp.where(contact_n, impact_ecc, jnp.float32(0.0))

        # Anti-balance / anti-dribble counter (exempt during initial placed-start pre-launch window < 1.2 s)
        prelaunch = (s.flight_id == jnp.int32(0)) & (s.phase == jnp.int32(0))
        contact_hold_n = jnp.where(
            prelaunch | (p_ball_b[2] > self.nom_site_pos[2] + jnp.float32(0.10)),
            jnp.int32(0),
            jnp.where(contact_n, s.contact_hold_steps + jnp.int32(1), s.contact_hold_steps),
        )

        # Guided startup apex schedule [1.14, 1.249, 1.40, 1.425] m
        sched_idx = jnp.clip(s.flight_id - jnp.int32(1), 0, self.startup_apex_sched.shape[0] - 1)
        guided_apex = self.startup_apex_sched[sched_idx]

        # Stationary stability streak (after first 3 transition launches, require 5 consecutive in-band hits within 38 mm)
        in_band_p0 = (apex_sub_max >= self.apex_band[0]) & (apex_sub_max <= self.apex_band[1])
        if self.wide_period_apex_mode:
            in_band_p1 = (jnp.abs(prev_flight_s - s.hit_target_T) <= jnp.float32(0.065)) & (
                apex_sub_max <= jnp.float32(self.t["ball_ceiling_m"]) - jnp.float32(0.05)
            )
            in_band = jnp.where(s.phase == jnp.int32(0), in_band_p0, in_band_p1)
        else:
            in_band = in_band_p0
        good_stable_hit = valid_catch & (s.phase == jnp.int32(0)) & (s.flight_id >= jnp.int32(4)) & in_band_p0 & (impact_ecc <= jnp.float32(0.038))
        bad_stable_hit = valid_catch & (s.phase == jnp.int32(0)) & (s.flight_id >= jnp.int32(4)) & (~good_stable_hit)
        stable_streak_n = jnp.where(
            good_stable_hit,
            s.stable_streak + jnp.int32(1),
            jnp.where(bad_stable_hit, jnp.int32(0), s.stable_streak),
        )
        # Transition phase 0 -> 1 once 5 consecutive stable stationary hits are confirmed!
        became_mobile = (s.phase == jnp.int32(0)) & (stable_streak_n >= jnp.int32(self.stable_hits_req)) & s.man_active
        phase_n = jnp.where(became_mobile, jnp.int32(1), s.phase)
        man_t_start_n = jnp.where(became_mobile, t_next + jnp.float32(0.25), s.man_t_start_s)

        # ---- Way-B Autonomous Launch Shaping (Zero-Dip + Monotonic Impulse/Lift Progress) ----
        z_placed = self.placed_ball_pos[2]
        first_apex = self.startup_apex_sched[0]  # 1.14 m
        v_req_launch = jnp.sqrt(2.0 * jnp.float32(self.gravity) * jnp.maximum(first_apex - z_placed, 0.08))
        speed_prog = jnp.clip(v_ball_b[2] / v_req_launch, 0.0, 1.0)
        h_pred = p_ball_b[2] + jnp.maximum(v_ball_b[2], 0.0) ** 2 / (2.0 * jnp.float32(self.gravity))
        lift_prog = jnp.clip((h_pred - z_placed) / jnp.maximum(first_apex - z_placed, 0.08), 0.0, 1.0)
        xy_center_q = 1.0 / (1.0 + jnp.sum((p_ball_b[:2] - self.nom_site_pos[:2]) ** 2) / (0.06 ** 2))
        cur_prog = jnp.where(
            s.flight_id == jnp.int32(0),
            speed_prog * xy_center_q,
            jnp.where((s.flight_id == jnp.int32(1)) & (v_ball_b[2] > 0.0), jnp.maximum(lift_prog, speed_prog) * xy_center_q, jnp.float32(0.0)),
        )
        startup_lift_peak_n = jnp.maximum(s.startup_lift_peak, cur_prog)
        r_startup_prog = jnp.float32(self.r["startup_lift_progress_gain"]) * jnp.maximum(startup_lift_peak_n - s.startup_lift_peak, 0.0)

        first_depart_now = valid_depart & (~s.first_depart_paid) & (s.phase == jnp.int32(0))
        first_depart_paid_n = s.first_depart_paid | first_depart_now
        r_first_depart = jnp.where(
            first_depart_now,
            jnp.float32(self.r["startup_first_departure_gain"]) * jnp.exp(-0.5 * (impact_ecc / 0.025) ** 2) * xy_center_q,
            jnp.float32(0.0),
        )
        # Zero-dip shaping: discourage slamming paddle down below safe launch margin before launch
        dip_excess = jnp.maximum(self.nom_site_pos[2] - p_pad_b[2] - jnp.float32(0.015), 0.0) / jnp.float32(0.025)
        r_prelaunch_dip = jnp.where(prelaunch, -dt * jnp.float32(self.r["startup_prelaunch_dip_cost_per_s"]) * (dip_excess ** 2), jnp.float32(0.0))

        # ---- Dense Ballistic Intercept Guidance (exact inertial world-to-future-body for wz != 0!) ----
        state_next_b = s._replace(
            base_x=bx_n,
            base_y=by_n,
            base_psi=psi_n,
            base_vx=vx_n,
            base_vy=vy_n,
            base_wz=wz_n,
            step_idx=step_n,
            phase=phase_n,
            man_t_start_s=man_t_start_n,
        )
        p_pad_true_b = self._world_to_body_pos(d_next.site_xpos[self.ee_site], bx_n, by_n, psi_n)
        z_hit_step = (
            jnp.clip(p_pad_true_b[2], self.guard.ws_lower[2], self.guard.ws_upper[2])
            if self.use_actual_pad_z_intercept
            else None
        )
        p_hit_true_xy, _, ttc_true = self._ballistic_intercept_world_to_body(
            state_next_b, p_ball_w, v_ball_w, t_next, z_hit_override=z_hit_step
        )
        # Exact desired launch velocity for the bounce that JUST departed (ttc=0, starting at p_ball_b[:2]).
        sched_idx_dep = jnp.clip(flight_id_n - jnp.int32(1), 0, self.startup_apex_sched.shape[0] - 1)
        guided_apex_dep = self.startup_apex_sched[sched_idx_dep]
        v_out_des_depart = self._desired_launch_vel_body(
            state_next_b, p_ball_b[:2], jnp.float32(0.0), s.target_next_xy, s.target_T
        )
        guided_vz_dep = jnp.sqrt(2.0 * self.gravity * jnp.maximum(guided_apex_dep - self.placed_ball_pos[2], 0.10))
        guided_T_dep = jnp.maximum(2.0 * guided_vz_dep / jnp.float32(self.gravity), jnp.float32(0.32))
        v_p0_center_xy = jnp.clip((self.nom_site_pos[:2] - p_ball_b[:2]) / guided_T_dep, -0.45, 0.45)
        v_out_des_depart = jnp.where(
            phase_n == jnp.int32(0),
            jnp.array([v_p0_center_xy[0], v_p0_center_xy[1], guided_vz_dep], dtype=jnp.float32),
            v_out_des_depart,
        )

        airborne = flight_active_n & (p_ball_b[2] > self.nom_site_pos[2] + jnp.float32(0.04))
        pad_xy_track = p_pad_true_b[:2] if bool(self.r.get("use_true_paddle_intercept", False)) else p_pad_b[:2]
        err_xy_track = jnp.linalg.norm(pad_xy_track - p_hit_true_xy)
        r_track_xy = jnp.where(airborne, dt * jnp.float32(self.r["intercept_xy_per_s"]) * (1.0 / (1.0 + (err_xy_track / 0.05) ** 2)), jnp.float32(0.0))
        term_gain = jnp.float32(self.r.get("intercept_xy_terminal_per_s", 0.0))
        term_ttc = jnp.float32(self.r.get("intercept_terminal_ttc_s", 0.14))
        term_sig = jnp.float32(self.r.get("intercept_terminal_sigma_m", 0.015))
        in_terminal = airborne & (v_ball_b[2] < jnp.float32(0.0)) & (ttc_true <= term_ttc)
        r_track_terminal = jnp.where(
            in_terminal,
            dt * term_gain * jnp.exp(-0.5 * (err_xy_track / term_sig) ** 2),
            jnp.float32(0.0),
        )
        z_ready_err = jnp.abs(p_pad_b[2] - self.nom_site_pos[2])
        ready_z_sig = jnp.float32(self.r.get("ready_z_sigma_m", 0.05))
        r_ready_z = jnp.where(airborne, dt * jnp.float32(self.r["ready_z_per_s"]) * (1.0 / (1.0 + (z_ready_err / ready_z_sig) ** 2)), jnp.float32(0.0))
        r_level = jnp.where(airborne & (phase_n == jnp.int32(0)), dt * jnp.float32(self.r["startup_level_per_s"]) * jnp.exp(-0.5 * ((1.0 - n_pad_b[2]) / 0.04) ** 2), jnp.float32(0.0))

        # ---- Dominant Completed-Flight Outcome Reward (Rate-Invariant, Period-Normalized) ----
        land_err = jnp.linalg.norm(p_ball_b[:2] - s.hit_target_xy)
        T_err = jnp.abs(prev_flight_s - s.hit_target_T)
        t_norm = jnp.clip(prev_flight_s / jnp.float32(0.52), 0.35, 1.50)

        # Phase 0 stationary reward (guided apex + dual-scale native center + nominal XY region centering + sustain)
        q_apex_p0 = jnp.exp(-0.5 * ((apex_sub_max - guided_apex) / jnp.float32(0.045)) ** 2)
        q_apex_wide_p0 = 1.0 / (1.0 + ((apex_sub_max - guided_apex) / jnp.float32(0.15)) ** 2)
        q_cen_p0 = 1.0 / (1.0 + (impact_ecc / jnp.float32(0.020)) ** 2)
        cen_sharp_sig = jnp.float32(self.r.get("center_sharp_sigma_m", 0.008))
        q_cen_sharp = jnp.exp(-0.5 * (impact_ecc / cen_sharp_sig) ** 2)
        cen_ultra_sig = jnp.float32(self.r.get("center_ultra_sigma_m", 0.005))
        q_cen_ultra = jnp.exp(-0.5 * (impact_ecc / cen_ultra_sig) ** 2)
        q_reg_p0 = jnp.exp(-0.5 * (land_err / jnp.float32(0.045)) ** 2)
        p0_sharp_gate = (
            (jnp.float32(0.15) + jnp.float32(0.85) * q_apex_p0)
            if bool(self.r.get("gate_p0_sharp_center_by_apex", False))
            else jnp.float32(1.0)
        )
        r_hit_p0 = t_norm * (
            jnp.float32(self.r["self_sustain_per_flight"])
            + jnp.float32(self.r["self_center_per_flight"]) * q_cen_p0
            + jnp.float32(self.r.get("self_center_sharp_per_flight", 0.0)) * q_cen_sharp * p0_sharp_gate
            + jnp.float32(self.r.get("self_center_ultra_per_flight", 0.0)) * q_cen_ultra * p0_sharp_gate
            + jnp.float32(self.r.get("self_apex_wide_per_flight", 0.0)) * q_apex_wide_p0
            + jnp.float32(self.r["self_apex_per_flight"]) * q_apex_p0
            + jnp.float32(self.r.get("self_region_per_flight", 12.0)) * q_reg_p0
        )

        # Phase 1 mobile reward (dual-scale landing precision + flight period + tri-scale sweet-spot center)
        r_hit_p1 = t_norm * (
            jnp.float32(self.r["mobile_sustain_per_flight"])
            + jnp.float32(self.r["mobile_land_wide_per_flight"]) * jnp.exp(-0.5 * (land_err / 0.080) ** 2) * jnp.exp(-0.5 * (T_err / 0.090) ** 2)
            + jnp.float32(self.r["mobile_land_sharp_per_flight"]) * jnp.exp(-0.5 * (land_err / 0.030) ** 2) * jnp.exp(-0.5 * (T_err / 0.045) ** 2)
            + jnp.float32(self.r["mobile_center_per_flight"]) * q_cen_p0
            + jnp.float32(self.r.get("mobile_center_sharp_per_flight", 0.0)) * q_cen_sharp
            + jnp.float32(self.r.get("mobile_center_ultra_per_flight", 0.0)) * q_cen_ultra
        )
        r_catch = jnp.where(valid_catch, jnp.where(s.phase == jnp.int32(0), r_hit_p0, r_hit_p1), jnp.float32(0.0))

        # Post-departure launch velocity reward checked 25 ms (5 steps) after genuine departure
        pending_n = jnp.where(valid_depart, jnp.bool_(True), s.pending_vout_check)
        vout_step_n = jnp.where(valid_depart, step_n + jnp.int32(5), s.vout_check_step)
        do_vout = pending_n & (step_n == vout_step_n)
        pending_n = jnp.where(do_vout, jnp.bool_(False), pending_n)
        # Back-propagate 25 ms gravity/aero to true departure velocity in body frame (rotating world aero cleanly!)
        v_dep_w = v_ball_w + jnp.array([-s.dr.aero_acc_xy[0] * 0.025, -s.dr.aero_acc_xy[1] * 0.025, self.gravity * 0.025], dtype=jnp.float32)
        v_dep_b = self._world_to_body_vec(v_dep_w, psi_n)
        aero_comp_w = jnp.array([-0.5 * s.dr.aero_acc_xy[0] * s.hit_target_T, -0.5 * s.dr.aero_acc_xy[1] * s.hit_target_T, 0.0], dtype=jnp.float32)
        aero_comp = self._world_to_body_vec(aero_comp_w, psi_n)
        dv_out = v_dep_b - (s.hit_vout_des_body + aero_comp)
        vout_err = jnp.sqrt(dv_out[0] ** 2 + dv_out[1] ** 2 + (1.05 * dv_out[2]) ** 2 + 1e-10)
        good_up = v_dep_b[2] > jnp.float32(1.10)
        t_norm_vout = jnp.clip(s.hit_target_T / jnp.float32(0.52), 0.50, 1.50)
        r_vout = jnp.where(
            do_vout & good_up,
            t_norm_vout * (
                jnp.float32(self.r["vout_wide_per_flight"]) * jnp.exp(-0.5 * (vout_err / 0.35) ** 2)
                + jnp.float32(self.r["vout_sharp_per_flight"]) * jnp.exp(-0.5 * (vout_err / 0.12) ** 2)
            ),
            jnp.float32(0.0),
        )

        # ---- Smoothness, Quietness & Hardware Safety Guard Costs (V325 r6 + 2arms Dec-8) ----
        trk_err = jnp.max(jnp.abs(qref_n - q_meas))
        trk_excess = jnp.maximum(trk_err - jnp.float32(0.22), 0.0) / jnp.float32(0.08)
        ang_spd = jnp.linalg.norm(v_pad_ang_b)
        ang_excess = jnp.maximum(ang_spd - jnp.float32(0.15), 0.0) / jnp.float32(0.45)
        upper_z_excess = jnp.maximum(p_pad_b[2] - (self.guard.ws_upper[2] - jnp.float32(0.025)), 0.0) / jnp.float32(0.025)
        if bool(self.r.get("startup_region_always_active", False)):
            p0_region_pen = jnp.where(
                phase_n == jnp.int32(0),
                jnp.clip(jnp.linalg.norm(p_ball_b[:2] - self.nom_site_pos[:2]) / jnp.float32(0.08), 0.0, 2.5) ** 2,
                jnp.float32(0.0),
            )
        else:
            p0_ball_near = jnp.linalg.norm(p_ball_b[:2] - self.nom_site_pos[:2]) < jnp.float32(0.08)
            p0_region_pen = jnp.where(
                (phase_n == jnp.int32(0)) & p0_ball_near,
                jnp.clip(jnp.linalg.norm(p_pad_b[:2] - self.nom_site_pos[:2]) / jnp.float32(0.08), 0.0, 1.5) ** 2,
                jnp.float32(0.0),
            )
        # Exact 3-D right-arm swivel angle & elbow height (zero extra FK!) + opt-in elbow-down corridor hinge
        swivel_rad, elbow_z = self._compute_arm_swivel_and_elbow_z(d_next, bx_n, by_n, psi_n)
        swivel_deg = swivel_rad * jnp.float32(180.0 / math.pi)
        sw_lo = jnp.float32(float(self.r.get("swivel_min_deg", 12.0)))
        sw_hi = jnp.float32(float(self.r.get("swivel_max_deg", 58.0)))
        sw_scale = jnp.float32(max(float(self.r.get("swivel_scale_deg", 15.0)), 1.0))
        sw_over = (jnp.maximum(swivel_deg - sw_hi, 0.0) + jnp.maximum(sw_lo - swivel_deg, 0.0)) / sw_scale
        elz_hi = jnp.float32(float(self.r.get("elbow_z_max_m", 1.11)))
        elz_scale = jnp.float32(max(float(self.r.get("elbow_z_scale_m", 0.05)), 0.01))
        elz_over = jnp.maximum(elbow_z - elz_hi, 0.0) / elz_scale

        # Soft paddle-tilt regularizer tracks stage CBF limit (keeps wrist off CBF wall without fighting legitimate DR tilt!)
        tilt_rad = jnp.arccos(jnp.clip(jnp.dot(n_pad_b, self.nom_site_mat[:, 2]), -1.0, 1.0))
        tilt_deadband = jnp.maximum(self.stage_rp_limit_rad[stage] - jnp.float32(math.radians(2.0)), jnp.float32(math.radians(2.5)))
        tilt_excess = jnp.maximum(tilt_rad - tilt_deadband, 0.0) / jnp.float32(math.radians(3.0))
        r_reg = -dt * (
            jnp.float32(self.r["command_cost_per_s"]) * jnp.mean(executed ** 2)
            + jnp.float32(self.r["delta_cost_per_s"]) * jnp.mean(((executed - s.previous_action) * 0.5) ** 2)
            + jnp.float32(self.r["projection_cost_per_s"]) * jnp.mean(((jnp.clip(action, -1.0, 1.0) - executed) * 0.5) ** 2)
            + jnp.float32(self.r["posture_cost_per_s"]) * jnp.mean(self.posture_joint_weights * ((q_meas - self.q_prep) ** 2))
            + jnp.float32(self.r.get("swivel_cost_per_s", 0.0)) * (sw_over ** 2)
            + jnp.float32(self.r.get("elbow_z_cost_per_s", 0.0)) * (elz_over ** 2)
            + jnp.float32(self.r["tracking_error_cost_per_s"]) * (trk_excess ** 2)
            + jnp.float32(self.r["angular_motion_cost_per_s"]) * (ang_excess ** 2)
            + jnp.float32(self.r["upper_z_brake_cost_per_s"]) * (upper_z_excess ** 2)
            + jnp.float32(self.r.get("startup_region_cost_per_s", 1.5)) * p0_region_pen
            + jnp.float32(self.r.get("tilt_cost_per_s", 6.0)) * (tilt_excess ** 2)
        )

        # Sample fresh upper ViabPlan target on each departure during mobile phase using per-stage ranges
        kt1, kt2, kt3, kt4, kt5 = jax.random.split(k_tgt, 5)
        xy_span = self.stage_xy_span[stage]
        t_lo_mob = self.stage_t_min[stage]
        t_hi_mob = self.stage_t_max[stage]
        mob_tx = self.nom_site_pos[0] + jax.random.uniform(kt1, minval=-xy_span, maxval=xy_span)
        mob_ty = self.nom_site_pos[1] + jax.random.uniform(kt2, minval=-xy_span, maxval=xy_span)
        t_unif = jax.random.uniform(kt3, minval=t_lo_mob, maxval=t_hi_mob)
        if self.low_doorway_t_prob > 0.0:
            t_low_hi = jnp.minimum(jnp.float32(0.44), t_hi_mob)
            t_low = jax.random.uniform(kt4, minval=t_lo_mob, maxval=jnp.maximum(t_low_hi, t_lo_mob + 1e-4))
            mob_T = jnp.where(jax.random.uniform(kt5) < jnp.float32(self.low_doorway_t_prob), t_low, t_unif)
        else:
            mob_T = t_unif
        if self.rss_v2_maneuvers:
            # V_3D reversal viability guard (O(1), zero extra scan): prevent physically unsolvable >20 deg tilt
            # demands when a random low-doorway T + opposite XY offset coincides with a full-speed abrupt reversal.
            u_dep_now = self._straight_maneuver_cmd(state_next_b, t_next, psi_cur=psi_n, bx_cur=bx_n, by_cur=by_n)
            u_dep_fut = self._straight_maneuver_cmd(
                state_next_b, t_next + s.target_T + jnp.float32(0.5) * mob_T, psi_cur=psi_n, bx_cur=bx_n, by_cur=by_n
            )
            dv_rev = jnp.hypot(u_dep_fut[0] - u_dep_now[0], u_dep_fut[1] - u_dep_now[1]) + jnp.float32(0.45) * jnp.abs(
                u_dep_fut[2] - u_dep_now[2]
            )
            v_steer = jnp.hypot(mob_tx - self.nom_site_pos[0], mob_ty - self.nom_site_pos[1]) / jnp.maximum(mob_T, jnp.float32(0.34))
            over_cone = (dv_rev + v_steer) > jnp.float32(0.44) * (jnp.float32(0.5 * self.gravity) * mob_T)
            mob_T = jnp.where(over_cone, jnp.maximum(mob_T, jnp.minimum(jnp.float32(0.54), t_hi_mob)), mob_T)
            mob_tx = jnp.where(over_cone, self.nom_site_pos[0] + jnp.float32(0.35) * (mob_tx - self.nom_site_pos[0]), mob_tx)
            mob_ty = jnp.where(over_cone, self.nom_site_pos[1] + jnp.float32(0.35) * (mob_ty - self.nom_site_pos[1]), mob_ty)
        # Keep stationary nominal target in phase 0; diverse viable target in phase 1
        new_tgt_xy = jnp.where(phase_n == jnp.int32(1), jnp.array([mob_tx, mob_ty], dtype=jnp.float32), self.nom_site_pos[:2])
        new_tgt_T = jnp.where(phase_n == jnp.int32(1), mob_T, jnp.float32(0.52))
        target_next_xy_n = jnp.where(valid_depart, new_tgt_xy, s.target_next_xy)
        target_T_n = jnp.where(valid_depart, new_tgt_T, s.target_T)
        hit_tgt_xy_n = jnp.where(valid_depart, s.target_next_xy, s.hit_target_xy)
        hit_tgt_T_n = jnp.where(valid_depart, s.target_T, s.hit_target_T)
        hit_vout_des_n = jnp.where(valid_depart, v_out_des_depart, s.hit_vout_des_body)
        hit_ecc_n = jnp.where(valid_depart, impact_ecc, s.hit_impact_ecc)
        last_hit_step_n = jnp.where(valid_catch | valid_depart, step_n, s.last_hit_step)
        total_hits_n = s.total_hits + valid_catch.astype(jnp.int32)

        # ---- Termination Checks (Drop, Workspace, Balance/Stuck, Startup Timeout, Joint Speed Safety) ----
        out_ball = (
            (p_ball_b[2] < jnp.float32(self.t["ball_floor_m"]))
            | (p_ball_b[2] > jnp.float32(self.t["ball_ceiling_m"]))
            | (jnp.abs(p_ball_b[0] - self.nom_site_pos[0]) > jnp.float32(0.32))
            | (jnp.abs(p_ball_b[1] - self.nom_site_pos[1]) > jnp.float32(0.32))
        )
        stuck_on_pad = contact_hold_n >= jnp.int32(20)  # >= 100 ms balancing after launch
        # Mobile lanes MUST enter phase 1 within startup_timeout_s (NO total_hits exemption — eliminates phase-0 evasion!)
        startup_timeout = (phase_n == jnp.int32(0)) & (step_n >= jnp.int32(self.startup_timeout_steps)) & (
            s.man_active
            | ((s.stable_streak < jnp.int32(self.stable_hits_req)) & (s.total_hits < jnp.int32(self.stable_hits_req + 3)))
        )
        if self.prelaunch_timeout_steps > 0:
            prelaunch_timeout = (phase_n == jnp.int32(0)) & (flight_id_n == jnp.int32(0)) & (step_n >= jnp.int32(self.prelaunch_timeout_steps))
            startup_timeout = startup_timeout | prelaunch_timeout
        vel_safety_fail = jnp.any(jnp.abs(d_next.qvel[self.arm_dq]) > jnp.float32(self.c["velocity_tracking_margin"]) * self.vmax)
        no_flight_timeout = (s.flight_id > jnp.int32(0)) & ((step_n - last_hit_step_n) > jnp.int32(220))  # > 1.1 s without hit

        failed = out_ball | stuck_on_pad | startup_timeout | vel_safety_fail | no_flight_timeout
        timeout = step_n >= s.max_steps
        succeeded = timeout & (~failed)
        done = failed | timeout

        # One-shot handover bonus (strictly < failure_cost) so entering mobile walk is strictly more rewarding than stalling
        r_handover = jnp.where(became_mobile, jnp.float32(self.r.get("mobile_handover_bonus", 8.0)), jnp.float32(0.0))

        # Strict failure penalty (per-stage so Stage-0 learns Way-B launch cleanly while mobile stages prevent Bellman suicide!)
        r_fail = jnp.where(failed, -self.stage_failure_cost[stage], jnp.float32(0.0))
        reward = jnp.where(
            failed,
            r_fail,
            r_startup_prog + r_first_depart + r_prelaunch_dip + r_handover + r_track_xy + r_track_terminal + r_ready_z + r_level + r_catch + r_vout + r_reg,
        )
        ep_max_travel_n = jnp.maximum(s.ep_max_travel_m, jnp.hypot(bx_n, by_n))

        # Optional handover/mid-episode physical shock transition (exact zero-op when disabled)
        if self.dr_handover_shock_prob > 0.0:
            shk_target_step = jnp.where(
                s.dr.shock_delay_s < jnp.float32(900.0),
                jnp.rint((man_t_start_n + s.dr.shock_delay_s) / dt).astype(jnp.int32),
                s.dr.shock_step,
            )
            do_shk = (phase_n == jnp.int32(1)) & (step_n == shk_target_step)
        else:
            do_shk = (phase_n == jnp.int32(1)) & (step_n == s.dr.shock_step)
        dr_next = s.dr._replace(
            mount_roll=jnp.where(do_shk, s.dr.shock_roll, s.dr.mount_roll),
            mount_pitch=jnp.where(do_shk, s.dr.shock_pitch, s.dr.mount_pitch),
            racket_quat=jnp.where(do_shk, s.dr.shock_racket_quat, s.dr.racket_quat),
            contact_damp=jnp.where(do_shk, s.dr.shock_contact_damp, s.dr.contact_damp),
            aero_acc_xy=jnp.where(do_shk, s.dr.shock_aero_acc_xy, s.dr.aero_acc_xy),
        )

        next_state = MobileStraightState(
            data=d_next,
            rmp=rmp_n,
            qref=qref_n,
            delay_ring=delay_ring_n,
            vel_delay_ring=vel_delay_ring_n,
            delay_tick=delay_tick_n,
            previous_action=executed,
            base_x=bx_n,
            base_y=by_n,
            base_psi=psi_n,
            base_vx=vx_n,
            base_vy=vy_n,
            base_wz=wz_n,
            base_ax=dvx,
            base_ay=dvy,
            base_cmd_ring=base_cmd_ring_n,
            odom_vel_ring=odom_vel_ring_n,
            sway_ang=sw_ang_n,
            sway_vel=sw_vel_n,
            man_active=s.man_active,
            man_pattern=s.man_pattern,
            man_dir_x=s.man_dir_x,
            man_dir_y=s.man_dir_y,
            man_v_cruise=s.man_v_cruise,
            man_accel=s.man_accel,
            man_leg_dist=s.man_leg_dist,
            man_pause_s=s.man_pause_s,
            man_t_start_s=man_t_start_n,
            man_viabplan_mode=s.man_viabplan_mode,
            ball_hist_world=ball_hist_n,
            age_hist=age_hist_n,
            mocap_ring=mocap_ring_n,
            mocap_refresh_phase=refresh_phase_n,
            ball_observed=ball_obs_ok,
            last_hist_ball_b=s.last_hist_ball_b,
            hist_buf=s.hist_buf,
            target_next_xy=target_next_xy_n,
            target_T=target_T_n,
            hit_target_xy=hit_tgt_xy_n,
            hit_target_T=hit_tgt_T_n,
            hit_vout_des_body=hit_vout_des_n,
            hit_impact_ecc=hit_ecc_n,
            pending_vout_check=pending_n,
            vout_check_step=vout_step_n,
            phase=phase_n,
            in_contact=contact_n,
            contact_ecc=contact_ecc_n,
            contact_hold_steps=contact_hold_n,
            flight_active=flight_active_n,
            flight_id=flight_id_n,
            flight_ticks=flight_ticks_n,
            flight_apex_z=flight_apex_n,
            last_hit_step=last_hit_step_n,
            stable_streak=stable_streak_n,
            total_hits=total_hits_n,
            startup_lift_peak=startup_lift_peak_n,
            first_depart_paid=first_depart_paid_n,
            dr=dr_next,
            step_idx=step_n,
            max_steps=s.max_steps,
            activation_wait=jnp.int32(0),
            lane=s.lane,
            ep_return=s.ep_return + reward,
            rng=rng,
            ep_max_travel_m=ep_max_travel_n,
            man_wz_max=s.man_wz_max,
            last_valid_v_ball_w=last_valid_v_n,
            cam_state=cam_state_n,
            ball_tracker=ball_tracker_n,
        )

        # Push 20 Hz interaction history frame (HIST_STRIDE = 10 ticks = 50 ms)
        aobs, cobs, hframe = self.observe(next_state)
        push_hist = (step_n % jnp.int32(HIST_STRIDE)) == jnp.int32(0)
        p_latest_b = self._world_to_body_pos(ball_hist_n[0], bx_n, by_n, psi_n)
        next_state = next_state._replace(
            hist_buf=jnp.where(push_hist, jnp.concatenate([s.hist_buf[1:], hframe[None, :]], axis=0), s.hist_buf),
            last_hist_ball_b=jnp.where(push_hist, p_latest_b, s.last_hist_ball_b),
        )

        # 5-D body-frame identifiable net physical invariants & causal Proposition-2 mask (exact for wz != 0!):
        # Rotate static world floor tilt & world lateral wind/gravity cleanly into current body heading psi_n.
        c_n, s_n = jnp.cos(psi_n), jnp.sin(psi_n)
        ft_bx = c_n * s.dr.floor_tilt[1] - s_n * s.dr.floor_tilt[0]
        ft_by = -s_n * s.dr.floor_tilt[1] - c_n * s.dr.floor_tilt[0]
        net_acc_w = jnp.array(
            [s.dr.aero_acc_xy[0] + s.dr.gravity[0], s.dr.aero_acc_xy[1] + s.dr.gravity[1], 0.0],
            dtype=jnp.float32,
        )
        net_acc_b = self._world_to_body_vec(net_acc_w, psi_n)
        phys_id_target = jnp.array(
            [
                (s.dr.mount_roll + ft_bx) / math.radians(5.0),
                (s.dr.mount_pitch + ft_by) / math.radians(5.0),
                net_acc_b[0] / 1.0,
                net_acc_b[1] / 1.0,
                (s.dr.contact_damp - self.nom_damp) / 0.08,
            ],
            dtype=jnp.float32,
        )
        if self.disable_phys_id_mask:
            phys_id_mask = jnp.ones(PHYS_ID_DIM, dtype=jnp.float32)
        else:
            aero_ok = ((flight_id_n >= jnp.int32(1)) & (flight_ticks_n >= jnp.int32(180))).astype(jnp.float32)
            contact_ok = ((total_hits_n >= jnp.int32(1)) & ((step_n - last_hit_step_n) >= jnp.int32(12))).astype(jnp.float32)
            phys_id_mask = jnp.array([contact_ok, contact_ok, aero_ok, aero_ok, contact_ok], dtype=jnp.float32)

        steady_hit = valid_catch & (s.flight_id >= jnp.int32(4))
        metrics = {
            "episodes": done.astype(jnp.float32),
            "successes": succeeded.astype(jnp.float32),
            "stationary_episodes": (done & s.dr.is_stationary_anchor).astype(jnp.float32),
            "stationary_successes": (succeeded & s.dr.is_stationary_anchor).astype(jnp.float32),
            "mobile_episodes": (done & s.man_active).astype(jnp.float32),
            "mobile_successes": (succeeded & s.man_active).astype(jnp.float32),
            "mobile_travel_sum": jnp.where(done & s.man_active, ep_max_travel_n, jnp.float32(0.0)),
            "hits": valid_catch.astype(jnp.float32),
            "land_err_sum": jnp.where(steady_hit, land_err, jnp.float32(0.0)),
            "land_err_count": steady_hit.astype(jnp.float32),
            "apex_in_band_sum": jnp.where(steady_hit, in_band.astype(jnp.float32), jnp.float32(0.0)),
            "apex_count": steady_hit.astype(jnp.float32),
            "center_ecc_sum": jnp.where(steady_hit, impact_ecc, jnp.float32(0.0)),
            "center_ecc_count": steady_hit.astype(jnp.float32),
            "ang_vel_sq_sum": jnp.sum((v_pad_ang_b * jnp.float32(180.0 / math.pi)) ** 2),
            "ang_vel_count": jnp.float32(1.0),
            "swivel_deg_sum": swivel_deg,
            "elbow_z_sum": elbow_z,
            "posture_step_count": jnp.float32(1.0),
            "max_trk_rad": trk_err,
            "max_travel_m": jnp.hypot(bx_n, by_n),
            "cbf_intervened": cbf_intervened.astype(jnp.float32),
            "phys_id_target": phys_id_target,
            "phys_id_mask": phys_id_mask,
            **(
                {
                    "d455_in_fov_sum": d455_diag["in_fov"].astype(jnp.float32),
                    "d455_cliff_drop_sum": d455_diag["cliff_drop"].astype(jnp.float32),
                    "d455_obs_valid_sum": frame_valid.astype(jnp.float32),
                    "d455_z_cam_min_m": d455_diag["z_cam_m"],
                }
                if self.camera_model == "d455"
                else {}
            ),
        }

        # Auto-reset finished lane inside JIT (no stagger on subsequent episodes)
        rst_state = self.reset(k_rst, s.lane, stage, stagger=False, n_envs=1)
        rst_aobs, rst_cobs, _ = self.observe(rst_state)
        out_state = jax.tree_util.tree_map(lambda a_, b_: jnp.where(done, a_, b_), rst_state, next_state)
        out_aobs = jnp.where(done, rst_aobs, aobs)
        out_cobs = jnp.where(done, rst_cobs, cobs)
        return out_state, out_aobs, out_cobs, reward, done, metrics
