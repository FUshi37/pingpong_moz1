"""Scheme-A 90 Hz RealSense D455 Right-Arm Juggling + Human-Toss Environment (V325 + Weak Wind).

Combines:
  - Unified Scheme-A geometry (Head-0=0 deg, Head-1=33 deg, right site (-0.20, -0.58, 0.97) m,
    target apex 1.310 m -> T_fly = 508 ms, workspace z in [0.92, 1.09] m, +/-18 deg tilt authority).
  - Exact 120-D actor observation parity with `pingpong-play/fplc_policy.py` & V325:
      * obs[28:52]: 8-tick held D455 ball pos (newest at slot 0)
      * obs[61:69]: 8-tick snapshot of meas_age_s / 0.25 (NO +dt on shift; exact V92/V149 contract)
      * obs[71]:    ball_position_valid = has_valid & (meas_age_s <= 0.25)
      * obs[72:112]: 500 ms D455 trajectory ring (deltas, elapsed age/0.6 with 0.0 when invalid, valid)
      * obs[112:114]: causal acquisition basis
      * obs[114:120]: zeroed 2nd-diff wind block (prevents AR(1) camera noise blowup)
  - Data-validated D455CameraModel (90 Hz / 60 Hz, camera-frame anisotropic depth-scaled AR(1)
    Student-t noise, 7-14 ms latency + dt*, drops & Markov bursts, static bias, 95 mm stereo
    overlap + near-field cliff, 1.80 m max depth for incoming human tosses).
  - Mixed dual-startup curriculum (zero-recompile via curr_toss_prob / curr_toss_scale):
      * Placed-on-racket launch (100% Stages 0-3, 50% Stages 4-5 -> zero forgetting!)
      * Full -Y half-plane randomized human toss (theta in [-90, +90] deg, vh in [0, 1.50] m/s,
        +/-11 cm landing offset, rising+falling arcs, random spin) in late stages (Stages 4-5)
  - Mixed dual-sensor lanes (20% clean/Mocap anchor, 65% 1.0x D455, 15% 1.25x stress D455)
    protecting low-noise Mocap performance alongside full D455 camera robustness.
  - Weak-wind aerodynamic disturbance DR (0..1.4 m/s) + Real-robot P_warm + gravity tilt +
    COR damping + RMP kp/kd DR + clean asymmetric 453-D Critic.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import replace
import math
from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as jnp
from mujoco import mjx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pingpong_controller.deployment.d455_ball_tracker import (
    BallTrackerState,
    build_tracked_init_history_jax,
    init_ball_tracker_jax,
    step_ball_tracker_jax,
)
from pingpong_controller.simulation.d455_camera_model import (
    D455CameraConfig,
    SCHEME_A_T_WORLD_IR1,
    build_backprop_obs_history_jax,
    init_camera_state_jax,
    step_camera_observation_jax,
)
from pingpong_controller.simulation.human_toss import sample_human_toss_jax
from sim2real_r5 import P_COLD_3X3, P_WARM_3X3
from sim2real_r6 import configure_s2r_r6_cfg, _huber

WIND_HISTORY_LAGS = (0, 10, 20, 30, 40, 60, 80, 100)
WIND_RING_LEN = 101
SCHEME_A_TARGET_APEX_M = 1.400
SCHEME_A_SURFACE_Z_M = 0.970

D455_METRIC_FIELDS = (
    "d455/z_cam_min_m",
    "d455/in_fov_rate",
    "d455/cliff_drop_rate",
    "d455/obs_valid_rate",
    "d455/meas_age_ms",
    "d455/cam_scale",
    "d455/phys_scale",
    "d455/ep_stage_id",
    "d455/lane_tier",
    "d455/lane_hz",
    "d455/ep_is_toss",
    "d455/flight_apex_event",
    "d455/flight_apex_z_sum_m",
    "d455/flight_period_sum_s",
    "d455/steady_mask",
    "d455/steady_ball_xy_sq",
    "d455/steady_racket_xy_sq",
    "d455/steady_racket_z_sum",
    "d455/steady_ee_vxy_sq",
    "d455/steady_ang_sq",
    "d455/steady_tilt_sq",
    "reward/d455_act_smooth",
    "reward/d455_apex_508ms",
    "reward/d455_z_margin",
)


def configure_scheme_a_right_arm_cfg(
    base_cfg,
    *,
    pose_deg: float = 26.0,
    max_speed_m_s: float = 1.4,
    horizon_sec: float = 20.0,
    s2r_cfg: dict | None = None,
):
    """Configure V325 base env for unified Scheme-A+ ~576 ms geometry, +/-26 deg catch tilt, and weak wind."""
    fct = replace(
        base_cfg.fixed_contact_target,
        target_apex_z_m=SCHEME_A_TARGET_APEX_M,
        max_tilt_deg=float(pose_deg),
    )
    geom_cfg = replace(
        base_cfg,
        fixed_contact_workspace_center_xy_m=(-0.200, -0.580),
        fixed_contact_surface_z_m=SCHEME_A_SURFACE_Z_M,
        fixed_contact_racket_z_bounds_m=(0.80, 1.24),
        racket_z_hard_limit_down=0.18,
        racket_z_hard_limit_up=0.28,
        fixed_contact_target=fct,
        fixed_plane_limit_cycle_launch_apex_z_m=1.15,
        fixed_plane_limit_cycle_apex_schedule_z_m=(1.15, 1.27, 1.37, SCHEME_A_TARGET_APEX_M),
        fixed_plane_limit_cycle_steady_apex_z_m=SCHEME_A_TARGET_APEX_M,
        # Generous approach box covering full -Y half-plane human tosses & post-catch recovery
        fixed_contact_racket_x_bounds_m=(-0.54, 0.22),
        fixed_contact_racket_y_bounds_m=(-0.84, -0.30),
        fixed_contact_ball_xy_bounds_relative_anchor_m=(-1.35, 1.35, -1.35, 0.60),
        fixed_contact_ball_z_bounds_m=(0.74, 2.05),
        ball_low_termination_z_m=0.74,
        ball_high_termination_z_m=2.05,
        fixed_contact_first_hit_deadline_s=2.0,
        # Allow gentle double-tap catches on soft human tosses without false episode death!
        hit_pending_recontact_termination_enabled=False,
        terminate_on_ball_view_bounds=False,
        ball_view_x_bounds_m=(-0.48, 0.16),
        ball_view_y_bounds_m=(-0.84, -0.32),
        ball_view_z_bounds_m=(0.84, 1.56),
        ball_view_z_ideal_m=(0.95, 1.45),
        ball_view_x_target_m=-0.200,
        ball_view_y_target_m=-0.580,
        fixed_plane_v80_high_cost_weight=0.0,
        fixed_plane_v110_qacc_soft_penalty_weight=30.0,
        fixed_plane_v124_edge_z_target_m=1.005,
        # Tame legacy V172 ultra-stiff XY/flatness freeze penalties (were 3000/840/75/100!)
        # so policy moves freely for Scheme-A adaptation, D455 noise recovery, weak wind & +/-12cm human tosses!
        early_racket_xy_anchor_penalty_weight=15.0,
        early_racket_xy_anchor_transition_weight=10.0,
        early_racket_xy_anchor_deadband_m=0.030,
        early_racket_xy_anchor_scale_m=0.080,
        fixed_plane_v128_early_xy_motion_weight=5.0,
        fixed_plane_v132_early_ball_xy_motion_weight=2.0,
        fixed_plane_v134_late_xy_anchor_penalty_weight=15.0,
        racket_flatness_penalty_weight=2.0,
        cartesian_pose_position_lower_m=(-0.54, -0.84, 0.80),
        cartesian_pose_position_upper_m=(+0.22, -0.30, 1.24),
        hit_apex_target_abs_z=1.40,
        hit_cadence_target_interval=0.576,
        hit_reward_cap_target_interval=0.50,
        horizon_sec=float(horizon_sec),
    )
    cfg = configure_s2r_r6_cfg(
        geom_cfg,
        pose_deg=pose_deg,
        max_speed_m_s=max_speed_m_s,
        force_limit_n=0.020,
        startup_ramp_s=1.0,
        s2r_cfg=s2r_cfg,
    )
    # Disable V325 strong_wind_reward which hardcodes 1.425 m in fixed_plane_wind_strong.py!
    if hasattr(cfg, "wind_pose"):
        cfg = replace(cfg, wind_pose=replace(cfg.wind_pose, strong_wind_reward=False))
    return cfg


def make_camera_lane_tiers(n_envs: int, *, clean_frac: float = 0.20, stress_frac: float = 0.15) -> np.ndarray:
    """Assign each lane a sensor tier using bucket=i%20: 0=Mocap (20%), 1=1.0x D455 (65%), 2=1.25x Stress (15%)."""
    buckets = np.arange(n_envs, dtype=np.int32) % 20
    n_clean = int(round(20 * clean_frac))
    n_stress = int(round(20 * stress_frac))
    tiers = np.ones(n_envs, dtype=np.int32)
    tiers[buckets < n_clean] = 0
    tiers[buckets >= (20 - n_stress)] = 2
    return tiers


def make_camera_lane_hz(n_envs: int, *, default_hz: float = 90.0, mix_60hz_frac: float = 0.0) -> np.ndarray:
    """Assign per-lane camera capture rate (e.g., 45% 90Hz + 35% 60Hz on D455 lanes, 90Hz on Mocap)."""
    hz = np.full((n_envs,), float(default_hz), dtype=np.float32)
    if mix_60hz_frac <= 0.0:
        return hz
    buckets = np.arange(n_envs, dtype=np.int32) % 20
    # Buckets 0..3 = Mocap (90Hz); buckets 4..12 = 90Hz D455 (45%); buckets 13..19 = 60Hz D455 (35%)!
    n_60 = max(1, min(16, int(round(20 * float(mix_60hz_frac)))))
    hz[buckets >= (20 - n_60)] = 60.0
    return hz


D455RightArmStateBase = namedtuple(
    "D455RightArmStateBase",
    (
        "core",
        "clean_obs",        # (N, 120) uncorrupted obs for clean asymmetric Critic
        "cam_state",        # batched D455CameraState
        "ball_tracker",     # batched causal BallTrackerState (latency/ZOH/dropout smoother)
        "hist8_pos",        # (N, 8, 3) 8 most recent 200Hz ticks of ball pos
        "hist8_age",        # (N, 8)    8 age snapshots (s) matching V92/V149 (NO +dt on shift!)
        "wind_ring_pos",    # (N, 101, 3) 200Hz ring of ball pos (idx 0 = newest)
        "wind_ring_age",    # (N, 101)    elapsed age (s) of sample stored at each tick (+dt on shift)
        "wind_ring_valid",  # (N, 101)    bool: whether tick has a valid episode sample
        "prev_action",      # (N, 7)
        "prev_racket_pos",  # (N, 3) previous 200Hz racket site pos for physical eeVxy damping
        "prev_racket_nz",   # (N, 3) previous 200Hz racket normal vec for physical angular-rate damping
        "cycle_peak_z",     # (N,) peak ball z (m) since last counted hit
        "last_hit_time_s",  # (N,) timestamp (s) of previous counted hit
        "cam_rng",          # (N, 2) PRNGKey per lane
        "curr_cam_scale",   # () float32 curriculum camera DR scale [0..1]
        "curr_phys_scale",  # () float32 curriculum physics DR scale [0..1]
        "curr_toss_prob",   # () float32 fraction of episodes starting from -Y human toss [0..1]
        "curr_toss_scale",  # () float32 human toss speed/randomness scale [0..1]
        "curr_stage_id",    # () int32
        "ep_stage_id",      # (N,) int32
        "ep_is_toss",       # (N,) bool: True if current episode started as human toss
    ),
)


class D455RightArmState(D455RightArmStateBase):
    __slots__ = ()

    def __getattr__(self, name):
        return getattr(self.core, name)

    def _replace(self, **values):
        local = {k: v for k, v in values.items() if k in self._fields}
        fwd = {k: v for k, v in values.items() if k not in self._fields}
        if fwd:
            local["core"] = self.core._replace(**fwd)
        return super()._replace(**local)


class D455RightArmCameraEnv:
    """Zero-recompile Scheme-A D455 camera + Human-Toss + Sim2Real physics wrapper around V325."""

    NOMINAL_DAMP = 0.228086

    def __init__(
        self,
        inner,
        *,
        real_twin_mask: np.ndarray,
        cam_cfg: D455CameraConfig | None = None,
        T_world_ir1: np.ndarray = SCHEME_A_T_WORLD_IR1,
        lane_tiers: np.ndarray | None = None,
        lane_hz: np.ndarray | None = None,
        init_cam_scale: float = 0.0,
        init_phys_scale: float = 0.35,
        init_toss_prob: float = 0.0,
        init_toss_scale: float = 0.0,
        init_stage_id: int = 0,
        zero_wind_diff_obs: bool = True,
        use_ball_tracker: bool = False,
        action_smooth_rate_per_s: float = 0.8,
        target_apex_m: float = SCHEME_A_TARGET_APEX_M,
        apex_reward_weight: float = 4.0,
    ):
        self.inner = inner
        self.cam_cfg = cam_cfg or D455CameraConfig()
        self.T_world_ir1 = jnp.asarray(T_world_ir1, dtype=jnp.float32)
        self.real_twin = jnp.asarray(real_twin_mask, dtype=jnp.bool_)
        tiers = make_camera_lane_tiers(inner.n_envs) if lane_tiers is None else np.asarray(lane_tiers, dtype=np.int32)
        self.lane_tiers_np = tiers
        self.lane_tiers = jnp.asarray(tiers, dtype=jnp.int32)
        hz_arr = np.full((inner.n_envs,), float(self.cam_cfg.obs_hz), dtype=np.float32) if lane_hz is None else np.asarray(lane_hz, dtype=np.float32)
        self.lane_hz_np = hz_arr
        self.lane_hz = jnp.asarray(hz_arr, dtype=jnp.float32)
        # Stress tiers: buckets 11,12 (90Hz stress) and 19 (60Hz stress) when mixed, else tier==2
        self.tier_mult = jnp.where(self.lane_tiers == 0, 0.0, jnp.where(self.lane_tiers == 2, 1.25, 1.0)).astype(jnp.float32)
        # Permanent orthogonal lane slot in [0, 1) for placed vs human-toss assignment!
        # Prevents Markov-chain lane trapping (short failing tosses turning into 20s placed lanes).
        self.toss_lane_slot = jnp.asarray(((np.arange(inner.n_envs, dtype=np.int32) // 20) % 20) / 20.0, dtype=jnp.float32)
        self.init_cam_scale = float(init_cam_scale)
        self.init_phys_scale = float(init_phys_scale)
        self.init_toss_prob = float(init_toss_prob)
        self.init_toss_scale = float(init_toss_scale)
        self.init_stage_id = int(init_stage_id)
        self.zero_wind_diff_obs = bool(zero_wind_diff_obs)
        self.use_ball_tracker = bool(use_ball_tracker)
        self.action_smooth_rate_per_s = float(action_smooth_rate_per_s)
        self.target_apex_m = float(target_apex_m)
        self.apex_reward_weight = float(apex_reward_weight)

        self.p_warm = jnp.asarray(P_WARM_3X3, dtype=jnp.float32)
        self.p_cold = jnp.asarray(P_COLD_3X3, dtype=jnp.float32)
        self.pair_id = 0
        if hasattr(inner, "ball_racket_pair_ids") and len(inner.ball_racket_pair_ids) > 0:
            self.pair_id = int(inner.ball_racket_pair_ids[0])
        self.ball_qadr = int(getattr(inner, "ball_qadr", 0))
        self.ball_vadr = int(getattr(inner, "ball_vadr", 0))
        self.ball_body_id = int(getattr(inner, "ball_body_id", 0))
        self.ball_geom_id = int(getattr(inner, "ball_geom_id", -1))
        self.racket_site_id = int(getattr(inner, "racket_site_id", 0))
        self.nominal_rmp_kp = getattr(inner, "recovered_rmp_jnt_kp", None)
        self.nominal_rmp_kd = getattr(inner, "recovered_rmp_jnt_kd", None)
        self.lags_idx = jnp.asarray(WIND_HISTORY_LAGS, dtype=jnp.int32)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _ball_pos_vel(self, core):
        pos = core.data.qpos[:, self.ball_qadr : self.ball_qadr + 3]
        vel = core.data.qvel[:, self.ball_vadr : self.ball_vadr + 3]
        return pos, vel

    def _apply_human_toss_reset(self, keys, core, selected, toss_prob, toss_scale):
        """Override ball initial state on `selected & is_toss` lanes with full -Y half-plane human toss.

        Uses permanent lane-indexed assignment (`self.toss_lane_slot < toss_prob`, orthogonal to
        sensor tier `lane % 20`) so placed and human-toss lanes ALWAYS maintain exact target mix
        without Markov-chain trapping when episode lifetimes differ!
        """
        tp = jnp.broadcast_to(jnp.asarray(toss_prob, dtype=jnp.float32), (self.n_envs,))
        ts = jnp.broadcast_to(jnp.asarray(toss_scale, dtype=jnp.float32), (self.n_envs,))
        is_toss = self.toss_lane_slot < jnp.clip(tp, 0.0, 1.0)
        apply_m = selected & is_toss
        k_toss = jax.vmap(lambda k: jax.random.fold_in(k, 2026122502))(keys)
        anchor = core.racket_anchor  # (N, 3), equals (-0.200, -0.580, 0.970)
        t_pos, t_vel, t_omg, _ = jax.vmap(
            lambda k, anc, sc: sample_human_toss_jax(k, anc, sc)
        )(k_toss, anchor, ts)

        old_qpos = core.data.qpos
        old_qvel = core.data.qvel
        new_bpos = jnp.where(apply_m[:, None], t_pos, old_qpos[:, self.ball_qadr : self.ball_qadr + 3])
        new_bvel = jnp.where(apply_m[:, None], t_vel, old_qvel[:, self.ball_vadr : self.ball_vadr + 3])
        new_bomg = jnp.where(apply_m[:, None], t_omg, old_qvel[:, self.ball_vadr + 3 : self.ball_vadr + 6])
        new_qpos = old_qpos.at[:, self.ball_qadr : self.ball_qadr + 3].set(new_bpos)
        new_qvel = old_qvel.at[:, self.ball_vadr : self.ball_vadr + 3].set(new_bvel).at[:, self.ball_vadr + 3 : self.ball_vadr + 6].set(new_bomg)
        # Ball is a single freejoint sphere; update xpos/xipos/geom_xpos directly (avoids vmap(mjx.kinematics) in scan!)
        data_kw = dict(
            qpos=new_qpos,
            qvel=new_qvel,
            xpos=core.data.xpos.at[:, self.ball_body_id, :].set(new_bpos),
            xipos=core.data.xipos.at[:, self.ball_body_id, :].set(new_bpos),
        )
        if self.ball_geom_id >= 0:
            data_kw["geom_xpos"] = core.data.geom_xpos.at[:, self.ball_geom_id, :].set(new_bpos)
        data_final = core.data.replace(**data_kw)
        updates = dict(data=data_final)
        for field_name, val in (
            ("reset_ball_pos", new_bpos),
            ("reset_ball_vel", new_bvel),
            ("cached_ball_obs_pos", new_bpos),
            ("cached_ball_obs_vel", new_bvel),
            ("ball_obs_valid_pos", new_bpos),
            ("ball_obs_valid_vel", new_bvel),
        ):
            if hasattr(core, field_name):
                updates[field_name] = val
        return core._replace(**updates), is_toss

    def _sample_phys_dr(self, keys, core, phys_scale):
        u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 2026122401), (10,), dtype=jnp.float32))(keys)
        s = jnp.clip(jnp.broadcast_to(jnp.asarray(phys_scale, dtype=jnp.float32), (self.n_envs,)), 0.0, 1.0)
        twin = self.real_twin
        clean_anchor = (~twin) & (self.lane_tiers == 0)

        other_w = jnp.where(u[:, 0] < 0.85, 1.0, jnp.where(u[:, 0] < 0.95, 0.5 + 0.5 * u[:, 1], 0.0))
        lane_w = jnp.where(twin, 1.0, other_w)
        old_cov = core.rmp_state.target_covariance
        p_warm_b = jnp.broadcast_to(self.p_warm[None, None, :, :], old_cov.shape)
        p_cold_b = jnp.broadcast_to(self.p_cold[None, None, :, :], old_cov.shape)
        cov = lane_w[:, None, None, None] * p_warm_b + (1.0 - lane_w[:, None, None, None]) * p_cold_b

        max_tilt = 0.22 * s
        ang = (u[:, 2] * 2.0 - 1.0) * math.pi
        mag = max_tilt * jnp.sqrt(u[:, 3])
        twin_gx = (u[:, 2] * 2.0 - 1.0) * 0.04 * s
        twin_gy = (0.06 + u[:, 3] * 0.12) * s
        twin_gz = -9.81 + ((-9.76 + u[:, 4] * 0.14) - (-9.81)) * s
        gen_gx = jnp.where(clean_anchor, 0.0, mag * jnp.cos(ang))
        gen_gy = jnp.where(clean_anchor, 0.0, mag * jnp.sin(ang))
        gen_gz = jnp.where(clean_anchor, -9.81, -9.81 + ((-9.85 + u[:, 4] * 0.22) - (-9.81)) * s)
        gravity_xyz = jnp.stack(
            [jnp.where(twin, twin_gx, gen_gx), jnp.where(twin, twin_gy, gen_gy), jnp.where(twin, twin_gz, gen_gz)],
            axis=-1,
        )

        twin_d = 0.22 + u[:, 5] * 0.10
        gen_d = jnp.where(clean_anchor, self.NOMINAL_DAMP, 0.18 + u[:, 5] * 0.15)
        damp = self.NOMINAL_DAMP + s * (jnp.where(twin, twin_d, gen_d) - self.NOMINAL_DAMP)

        kp_mult = jnp.where(clean_anchor, 1.0, 1.0 + (u[:, 6] * 2.0 - 1.0) * 0.10 * s)
        kd_mult = jnp.where(clean_anchor, 1.0, 1.0 + (u[:, 7] * 2.0 - 1.0) * 0.10 * s)
        return cov, gravity_xyz, damp, kp_mult, kd_mult

    def _apply_phys_dr(self, core, selected, cov, gravity_xyz, damp, kp_mult, kd_mult):
        old_rmp = core.rmp_state
        new_rmp = old_rmp._replace(target_covariance=jnp.where(selected[:, None, None, None], cov, old_rmp.target_covariance))
        new_model = core.model.replace(opt=core.model.opt.replace(gravity=jnp.where(selected[:, None], gravity_xyz, core.model.opt.gravity)))
        if hasattr(new_model, "pair_solref") and new_model.pair_solref.ndim == 3 and new_model.pair_solref.shape[1] > self.pair_id:
            old_d = new_model.pair_solref[:, self.pair_id, 1]
            new_model = new_model.replace(pair_solref=new_model.pair_solref.at[:, self.pair_id, 1].set(jnp.where(selected, damp, old_d)))
        updates = dict(rmp_state=new_rmp, model=new_model)
        if self.nominal_rmp_kp is not None and hasattr(core, "rmp_jnt_kp"):
            updates["rmp_jnt_kp"] = jnp.where(selected[:, None], self.nominal_rmp_kp[None, :] * kp_mult[:, None], core.rmp_jnt_kp)
        if self.nominal_rmp_kd is not None and hasattr(core, "rmp_jnt_kd"):
            updates["rmp_jnt_kd"] = jnp.where(selected[:, None], self.nominal_rmp_kd[None, :] * kd_mult[:, None], core.rmp_jnt_kd)
        return core._replace(**updates)

    def _build_actor_obs(self, clean_obs, hist8_pos, hist8_age, ball_obs_valid, wind_ring_pos, wind_ring_age, wind_ring_valid):
        """Construct exact 120-D actor observation bit-for-bit matched to `pingpong-play`."""
        obs = clean_obs
        obs = obs.at[:, 28:52].set(hist8_pos.reshape((-1, 24)))
        obs = obs.at[:, 61:69].set(jnp.clip(hist8_age / 0.25, 0.0, 1.0))
        obs = obs.at[:, 71].set(ball_obs_valid.astype(jnp.float32))
        lag_pos = wind_ring_pos[:, self.lags_idx, :]
        lag_age = wind_ring_age[:, self.lags_idx]
        lag_val = wind_ring_valid[:, self.lags_idx] & (lag_age <= 0.60)
        delta_val = lag_val & lag_val[:, :1]
        deltas = jnp.where(delta_val[:, :, None], lag_pos - lag_pos[:, :1, :], 0.0)
        obs = obs.at[:, 72:96].set(deltas.reshape((-1, 24)))
        obs = obs.at[:, 96:104].set(jnp.where(lag_val, jnp.clip(lag_age / 0.6, 0.0, 1.0), 0.0))
        obs = obs.at[:, 104:112].set(lag_val.astype(jnp.float32))
        if self.zero_wind_diff_obs:
            obs = obs.at[:, 114:120].set(0.0)
        return obs

    def _init_cam_buffers(self, keys, pos0, vel0, cam_scale):
        lane_scales = jnp.broadcast_to(jnp.asarray(cam_scale, dtype=jnp.float32), (self.n_envs,)) * self.tier_mult
        k_init = jax.vmap(lambda k: jax.random.fold_in(k, 11))(keys)
        k_hist = jax.vmap(lambda k: jax.random.fold_in(k, 22))(keys)
        cam_state = jax.vmap(
            lambda k, p, v, sc, hz: init_camera_state_jax(k, p, v, self.T_world_ir1, self.cam_cfg, sc, obs_hz_override=hz)
        )(k_init, pos0, vel0, lane_scales, self.lane_hz)
        has0 = cam_state.has_valid & (cam_state.last_valid_age_s <= 0.25)
        # Physically accurate back-propagated ZOH history on in-flight tosses (flat on stationary placed starts!)
        # Populates hist8_pos (0..35 ms) AND the first 16 ticks (0..75 ms, covering lag 0 & lag 10 = 50ms) of wind_ring!
        hist16_pos, hist16_age = jax.vmap(
            lambda k, cs, p, v: build_backprop_obs_history_jax(k, cs, p, v, 16, self.cam_cfg)
        )(k_hist, cam_state, pos0, vel0)
        moving = jnp.sum(vel0 * vel0, axis=-1) > jnp.float32(1e-4)
        hist8_pos = hist16_pos[:, :8, :]
        hist8_age_placed = jnp.full((self.n_envs, 8), 1.0, dtype=jnp.float32).at[:, 0].set(cam_state.last_valid_age_s)
        hist8_age = jnp.where(moving[:, None], hist16_age[:, :8], hist8_age_placed)

        dt = float(self.cam_cfg.control_dt_s)
        elap16 = hist16_age + jnp.arange(16, dtype=jnp.float32)[None, :] * dt
        wrp_placed = jnp.zeros((self.n_envs, WIND_RING_LEN, 3), dtype=jnp.float32).at[:, 0, :].set(
            jnp.where(has0[:, None], cam_state.last_valid_pos, 0.0)
        )
        wra_placed = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.float32).at[:, 0].set(cam_state.last_valid_age_s)
        wrv_placed = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.bool_).at[:, 0].set(has0)
        wrp_move = jnp.zeros((self.n_envs, WIND_RING_LEN, 3), dtype=jnp.float32).at[:, :16, :].set(hist16_pos)
        wra_move = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.float32).at[:, :16].set(elap16)
        wrv_move = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.bool_).at[:, :16].set(has0[:, None])

        wind_ring_pos = jnp.where(moving[:, None, None], wrp_move, wrp_placed)
        wind_ring_age = jnp.where(moving[:, None], wra_move, wra_placed)
        wind_ring_valid = jnp.where(moving[:, None], wrv_move, wrv_placed)
        ball_tracker = jax.vmap(init_ball_tracker_jax)(hist8_pos, hist8_age)
        if self.use_ball_tracker:
            tr_hist16 = jax.vmap(lambda ts: build_tracked_init_history_jax(ts, n_ticks=16, dt_ctrl=dt))(ball_tracker)
            hist8_pos = tr_hist16[:, :8, :]
            hist8_age = jnp.zeros((self.n_envs, 8), dtype=jnp.float32)
            tr_elap16 = jnp.arange(16, dtype=jnp.float32)[None, :] * dt
            wrp_tr_placed = jnp.zeros((self.n_envs, WIND_RING_LEN, 3), dtype=jnp.float32).at[:, 0, :].set(ball_tracker.p_hat)
            wra_tr_placed = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.float32)
            wrv_tr_placed = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.bool_).at[:, 0].set(True)
            wrp_tr_move = jnp.zeros((self.n_envs, WIND_RING_LEN, 3), dtype=jnp.float32).at[:, :16, :].set(tr_hist16)
            wra_tr_move = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.float32).at[:, :16].set(tr_elap16)
            wrv_tr_move = jnp.zeros((self.n_envs, WIND_RING_LEN), dtype=jnp.bool_).at[:, :16].set(True)
            wind_ring_pos = jnp.where(moving[:, None, None], wrp_tr_move, wrp_tr_placed)
            wind_ring_age = jnp.where(moving[:, None], wra_tr_move, wra_tr_placed)
            wind_ring_valid = jnp.where(moving[:, None], wrv_tr_move, wrv_tr_placed)
            has0 = jnp.ones((self.n_envs,), dtype=jnp.bool_)
        return cam_state, ball_tracker, hist8_pos, hist8_age, wind_ring_pos, wind_ring_age, wind_ring_valid, has0

    def reset(self, keys):
        core, clean_obs = self.inner.reset(keys)
        all_sel = jnp.ones(self.n_envs, dtype=jnp.bool_)
        cam_scale = jnp.asarray(self.init_cam_scale, dtype=jnp.float32)
        phys_scale = jnp.asarray(self.init_phys_scale, dtype=jnp.float32)
        toss_prob = jnp.asarray(self.init_toss_prob, dtype=jnp.float32)
        toss_scale = jnp.asarray(self.init_toss_scale, dtype=jnp.float32)
        stage_id = jnp.asarray(self.init_stage_id, dtype=jnp.int32)

        cov, g, damp, kp, kd = self._sample_phys_dr(keys, core, phys_scale)
        core = self._apply_phys_dr(core, all_sel, cov, g, damp, kp, kd)
        core, is_toss = self._apply_human_toss_reset(keys, core, all_sel, toss_prob, toss_scale)

        pos0, vel0 = self._ball_pos_vel(core)
        # Keep clean_obs ball slots consistent with tossed pos0 for clean Critic on step 0
        clean_obs = clean_obs.at[:, 28:52].set(jnp.broadcast_to(pos0[:, None, :], (self.n_envs, 8, 3)).reshape((-1, 24)))

        k_cam = jax.vmap(lambda k: jax.random.fold_in(k, 2026122402))(keys)
        k_rng = jax.vmap(lambda k: jax.random.fold_in(k, 2026122403))(keys)
        cam_state, ball_tracker, h8p, h8a, wrp, wra, wrv, has0 = self._init_cam_buffers(k_cam, pos0, vel0, cam_scale)

        r_pos0 = core.data.site_xpos[:, self.racket_site_id, :]
        r_nz0 = core.data.site_xmat[:, self.racket_site_id].reshape((-1, 3, 3))[:, :, 2]

        obs = self._build_actor_obs(clean_obs, h8p, h8a, has0, wrp, wra, wrv)
        st = D455RightArmState(
            core=core,
            clean_obs=clean_obs,
            cam_state=cam_state,
            ball_tracker=ball_tracker,
            hist8_pos=h8p,
            hist8_age=h8a,
            wind_ring_pos=wrp,
            wind_ring_age=wra,
            wind_ring_valid=wrv,
            prev_action=jnp.zeros((self.n_envs, 7), dtype=jnp.float32),
            prev_racket_pos=r_pos0,
            prev_racket_nz=r_nz0,
            cycle_peak_z=pos0[:, 2],
            last_hit_time_s=jnp.full((self.n_envs,), -1.0, dtype=jnp.float32),
            cam_rng=k_rng,
            curr_cam_scale=cam_scale,
            curr_phys_scale=phys_scale,
            curr_toss_prob=toss_prob,
            curr_toss_scale=toss_scale,
            curr_stage_id=stage_id,
            ep_stage_id=jnp.full((self.n_envs,), self.init_stage_id, dtype=jnp.int32),
            ep_is_toss=is_toss,
        )
        return st, obs

    def reset_done(self, state, obs, done, keys):
        core, clean_obs = self.inner.reset_done(state.core, state.clean_obs, done, keys)
        cov, g, damp, kp, kd = self._sample_phys_dr(keys, core, state.curr_phys_scale)
        core = self._apply_phys_dr(core, done, cov, g, damp, kp, kd)
        core, new_is_toss = self._apply_human_toss_reset(keys, core, done, state.curr_toss_prob, state.curr_toss_scale)

        pos0, vel0 = self._ball_pos_vel(core)
        clean_obs_reset_pos = jnp.broadcast_to(pos0[:, None, :], (self.n_envs, 8, 3)).reshape((-1, 24))
        clean_obs = clean_obs.at[:, 28:52].set(jnp.where(done[:, None], clean_obs_reset_pos, clean_obs[:, 28:52]))

        k_cam = jax.vmap(lambda k: jax.random.fold_in(k, 2026122404))(keys)
        new_cam, new_trk, new_h8p, new_h8a, new_wrp, new_wra, new_wrv, new_has0 = self._init_cam_buffers(
            k_cam, pos0, vel0, state.curr_cam_scale
        )

        def _sel(a, b):
            mask = done.reshape((self.n_envs,) + (1,) * (a.ndim - 1))
            return jnp.where(mask, a, b)

        cam_state = jax.tree.map(_sel, new_cam, state.cam_state)
        ball_tracker = jax.tree.map(_sel, new_trk, state.ball_tracker)
        h8p = _sel(new_h8p, state.hist8_pos)
        h8a = _sel(new_h8a, state.hist8_age)
        wrp = _sel(new_wrp, state.wind_ring_pos)
        wra = _sel(new_wra, state.wind_ring_age)
        wrv = _sel(new_wrv, state.wind_ring_valid)
        prev_act = jnp.where(done[:, None], 0.0, state.prev_action)
        r_pos0 = core.data.site_xpos[:, self.racket_site_id, :]
        r_nz0 = core.data.site_xmat[:, self.racket_site_id].reshape((-1, 3, 3))[:, :, 2]
        prev_rpos = jnp.where(done[:, None], r_pos0, state.prev_racket_pos)
        prev_rnz = jnp.where(done[:, None], r_nz0, state.prev_racket_nz)
        peak_z = jnp.where(done, pos0[:, 2], state.cycle_peak_z)
        last_ht = jnp.where(done, -1.0, state.last_hit_time_s)
        ep_stage = jnp.where(done, state.curr_stage_id, state.ep_stage_id)
        ep_toss = jnp.where(done, new_is_toss, state.ep_is_toss)

        ball_valid = jnp.where(done, new_has0, obs[:, 71] > 0.5)
        new_obs = self._build_actor_obs(clean_obs, h8p, h8a, ball_valid, wrp, wra, wrv)
        new_state = D455RightArmState(
            core=core,
            clean_obs=clean_obs,
            cam_state=cam_state,
            ball_tracker=ball_tracker,
            hist8_pos=h8p,
            hist8_age=h8a,
            wind_ring_pos=wrp,
            wind_ring_age=wra,
            wind_ring_valid=wrv,
            prev_action=prev_act,
            prev_racket_pos=prev_rpos,
            prev_racket_nz=prev_rnz,
            cycle_peak_z=peak_z,
            last_hit_time_s=last_ht,
            cam_rng=state.cam_rng,
            curr_cam_scale=state.curr_cam_scale,
            curr_phys_scale=state.curr_phys_scale,
            curr_toss_prob=state.curr_toss_prob,
            curr_toss_scale=state.curr_toss_scale,
            curr_stage_id=state.curr_stage_id,
            ep_stage_id=ep_stage,
            ep_is_toss=ep_toss,
        )
        return new_state, new_obs

    def get_critic_obs(self, state, obs):
        return self.inner.get_critic_obs(state.core, state.clean_obs)

    def _obs(self, state, native_obs):
        return self.inner._obs(state.core, native_obs)

    def step(self, state, action):
        after_core, clean_obs, reward, done, metrics = self.inner.step(state.core, action)
        ball_pos, ball_vel = self._ball_pos_vel(after_core)

        splits = jax.vmap(lambda k: jax.random.split(k, 2))(state.cam_rng)
        next_rng, step_keys = splits[:, 0], splits[:, 1]

        new_cam, meas_pos, meas_age_s, frame_valid, diag = jax.vmap(
            lambda k, cs, p, v: step_camera_observation_jax(k, cs, p, v, self.cam_cfg)
        )(step_keys, state.cam_state, ball_pos, ball_vel)

        dt = float(self.cam_cfg.control_dt_s)
        if self.use_ball_tracker:
            next_tracker, obs_pos, obs_age = jax.vmap(
                lambda ts, mp, ma, fr: step_ball_tracker_jax(ts, mp, ma, fr, dt_ctrl=dt)
            )(state.ball_tracker, meas_pos, meas_age_s, frame_valid)
            ball_obs_valid = new_cam.has_valid & (obs_age <= 0.25)
        else:
            next_tracker, obs_pos, obs_age = state.ball_tracker, meas_pos, meas_age_s
            ball_obs_valid = new_cam.has_valid & (meas_age_s <= 0.25)

        h8p = jnp.concatenate([obs_pos[:, None, :], state.hist8_pos[:, :-1, :]], axis=1)
        h8a = jnp.concatenate([obs_age[:, None], state.hist8_age[:, :-1]], axis=1)

        wrp = jnp.concatenate([jnp.where(ball_obs_valid[:, None], obs_pos, 0.0)[:, None, :], state.wind_ring_pos[:, :-1, :]], axis=1)
        wra = jnp.concatenate([obs_age[:, None], state.wind_ring_age[:, :-1] + dt], axis=1)
        wrv = jnp.concatenate([ball_obs_valid[:, None], state.wind_ring_valid[:, :-1]], axis=1)

        actor_obs = self._build_actor_obs(clean_obs, h8p, h8a, ball_obs_valid, wrp, wra, wrv)

        t_now = after_core.step_count.astype(jnp.float32) * dt
        hit_evt = (metrics.get("new_hit", jnp.zeros_like(reward)) > 0.5)
        peak_now = jnp.maximum(state.cycle_peak_z, ball_pos[:, 2])
        has_prev_hit = state.last_hit_time_s >= 0.0
        flight_evt = hit_evt & has_prev_hit & (after_core.hit_count >= 4)
        period_s = jnp.where(flight_evt, jnp.clip(t_now - state.last_hit_time_s, 0.1, 1.5), 0.0)
        measured_apex = jnp.where(flight_evt, peak_now, 0.0)
        next_peak_z = jnp.where(hit_evt, ball_pos[:, 2], peak_now)
        next_last_ht = jnp.where(hit_evt, t_now, state.last_hit_time_s)

        # Rock-Steady Two-Arm-Grade Scheme-A+ (1.400 m / 576 ms) + Agile Full -Y Human-Toss reward!
        # Keeps hc<=1 on human tosses 100% agile (+/-26 deg catch & arrest), then pins steady juggling
        # cleanly onto (-0.200, -0.580, 0.970) with Two-Arm-grade horizontal/angular calmness!
        live = metrics["terminated"] < 0.5
        term_f = metrics["terminated"].astype(jnp.float32)
        has_prev = after_core.step_count > 1
        hc = after_core.hit_count
        is_toss = state.ep_is_toss
        allow_free_catch = is_toss & (hc == 0)
        allow_free_recover = is_toss & (hc <= 1)
        steady = live & (~allow_free_recover) & (hc >= 1)

        # 1. Time-Scaled Confirmed Hit (ZERO hit-rate farming!) + Sharp Centering + Vertical Exit + Exact 0.970m Hit Height
        racket_pos = after_core.data.site_xpos[:, self.racket_site_id, :]
        racket_z = racket_pos[:, 2]
        racket_nz_vec = after_core.data.site_xmat[:, self.racket_site_id].reshape((-1, 3, 3))[:, :, 2]
        racket_nz = racket_nz_vec[:, 2]
        ee_vxy = jnp.linalg.norm((racket_pos[:, :2] - state.prev_racket_pos[:, :2]) / dt, axis=-1)
        ee_ang = jnp.linalg.norm((racket_nz_vec - state.prev_racket_nz) / dt, axis=-1)

        # Multi-scale strictly-monotone bonus helper (bounded in (0, 1], NON-ZERO gradient everywhere!)
        def _ms(val, s_wide, s_tight):
            return 0.55 * jnp.exp(-val / s_wide) + 0.45 * jnp.exp(-0.5 * (val / s_tight) ** 2)

        hit_f = hit_evt.astype(jnp.float32)
        hit_cnt_ev = jnp.maximum(metrics.get("hit_event_count", hit_f), 1.0)
        center_m = metrics.get("hit_contact_center_dist_sum", jnp.zeros_like(reward)) / hit_cnt_ev
        out_vxy = jnp.linalg.norm(ball_vel[:, :2], axis=-1)
        center_q = jnp.exp(-0.5 * (center_m / 0.014) ** 2)
        vxy_q = jnp.exp(-0.5 * (out_vxy / 0.12) ** 2)
        hit_z_q = _ms(jnp.abs(racket_z - SCHEME_A_SURFACE_Z_M), 0.12, 0.025)
        # Scale per-hit reward by flight duration so lifting the paddle to shorten T earns ZERO extra /s!
        eff_T = jnp.where(has_prev_hit & (hc >= 2), jnp.clip(t_now - state.last_hit_time_s, 0.20, 0.72), 0.560)
        first_toss_catch = is_toss & hit_evt & (hc == 1)
        vxy_arrest_q = jnp.exp(-0.5 * (out_vxy / 0.25) ** 2)
        center_catch_q = jnp.exp(-0.5 * (center_m / 0.025) ** 2)
        r_toss_catch = jnp.where(live & first_toss_catch, 90.0 * vxy_arrest_q + 45.0 * center_catch_q, 0.0)
        r_hit = jnp.where(
            live,
            hit_f * eff_T * (30.0 + 35.0 * center_q + 35.0 * vxy_q + 40.0 * hit_z_q),
            0.0,
        ) + r_toss_catch

        # 2. Dense Survival (strictly positive floor >= +25/s even under worst-case saturated penalties -> ZERO suicide!)
        recent_hit = (hc >= 1) & ((t_now - next_last_ht) <= 1.25)
        r_alive = jnp.where(
            live & recent_hit,
            220.0 * dt,
            jnp.where(live & (~is_toss) & (hc == 0), -40.0 * dt, 0.0),
        )

        # 3. Time-Scaled Scheme-A+ Dual Target: Apex = 1.465 m XML (~40cm rise, 99% FOV) & Period = 560 ms!
        apex_err = jnp.abs(peak_now - self.target_apex_m)
        period_err = jnp.abs(period_s - 0.560)
        r_apex = jnp.where(
            live & flight_evt,
            eff_T * (
                45.0 * _ms(apex_err, 0.09, 0.028)
                + 45.0 * _ms(period_err, 0.12, 0.032)
            ),
            0.0,
        )

        # 4. Two-Arm-Grade Piston Calmness (proven v4 weights: bXY=14mm, rXY=24mm, ctr=4.4mm, tilt=4.4deg!)
        act_diff_rms = jnp.sqrt(jnp.mean((action - state.prev_action) ** 2, axis=-1) + 1e-12)
        r_smooth = (
            jnp.where(
                live & has_prev,
                dt * (20.0 * _ms(act_diff_rms, 0.20, 0.04) - 8.0 * jnp.minimum(act_diff_rms, 1.0)),
                0.0,
            )
            + jnp.where(
                steady & has_prev,
                dt * (
                    65.0 * _ms(ee_vxy, 0.35, 0.06)
                    + 55.0 * _ms(ee_ang, 1.00, 0.20)
                    - 30.0 * jnp.minimum(ee_vxy, 1.5)
                    - 16.0 * jnp.minimum(ee_ang, 2.5)
                ),
                0.0,
            )
        )

        # 5. Pinhead Ball & Racket XY Centering on (-0.200, -0.580) + Contact Height + Depth Guard
        anc_xy = after_core.racket_anchor[:, :2]
        ball_xy_dist = jnp.linalg.norm(ball_pos[:, :2] - anc_xy, axis=-1)
        racket_xy_dist = jnp.linalg.norm(racket_pos[:, :2] - anc_xy, axis=-1)
        z_err = jnp.abs(racket_z - SCHEME_A_SURFACE_Z_M)
        z_cam_def = jnp.maximum(0.43 - diag["z_cam_m"], 0.0)
        r_cam_margin = jnp.where(live & (hc >= 3), -25.0 * dt * jnp.minimum(z_cam_def, 0.20), 0.0)
        r_z_margin = (
            jnp.where(
                steady,
                dt * (
                    45.0 * _ms(ball_xy_dist, 0.08, 0.015)
                    + 55.0 * _ms(racket_xy_dist, 0.08, 0.015)
                    + 55.0 * _ms(z_err, 0.08, 0.018)
                    - 100.0 * jnp.minimum(ball_xy_dist, 0.25)
                    - 120.0 * jnp.minimum(racket_xy_dist, 0.25)
                    - 180.0 * jnp.minimum(z_err, 0.20)
                ),
                0.0,
            )
            + r_cam_margin
        )

        # 6. Steady Flatness (<2 deg in calm, free +/-26 deg tilt on toss catch, recovery & wind!)
        tilt_rad = jnp.arccos(jnp.clip(racket_nz, -1.0, 1.0))
        r_flat = jnp.where(
            steady,
            dt * (30.0 * _ms(tilt_rad, math.radians(8.0), math.radians(2.0)) - 40.0 * jnp.minimum(tilt_rad, 0.40)),
            0.0,
        )

        # 6b. Dense ballistic landing-XY + nominal-Z intercept shaping during incoming toss (hc==0)
        #     AND first recovery bounce (hc==1), without altering placed or steady juggling.
        z_plane = SCHEME_A_SURFACE_Z_M + 0.0235
        disc_imp = jnp.maximum(ball_vel[:, 2] ** 2 + 2.0 * 9.81 * (ball_pos[:, 2] - z_plane), 0.0)
        t_imp = jnp.clip((ball_vel[:, 2] + jnp.sqrt(disc_imp)) / 9.81, 0.0, 1.0)
        xy_pred = ball_pos[:, :2] + ball_vel[:, :2] * t_imp[:, None]
        xy_pred_err = jnp.linalg.norm(racket_pos[:, :2] - xy_pred, axis=-1)
        z_ready_err = jnp.abs(racket_z - SCHEME_A_SURFACE_Z_M)
        r_toss_track = jnp.where(
            live & allow_free_catch,
            dt * (150.0 * jnp.exp(-0.5 * (xy_pred_err / 0.08) ** 2) - 70.0 * jnp.minimum(xy_pred_err, 0.40) + 32.0 * jnp.exp(-0.5 * (z_ready_err / 0.04) ** 2)),
            jnp.where(
                live & is_toss & (hc == 1),
                dt * (75.0 * jnp.exp(-0.5 * (xy_pred_err / 0.07) ** 2) - 40.0 * jnp.minimum(xy_pred_err, 0.40) + 16.0 * jnp.exp(-0.5 * (z_ready_err / 0.04) ** 2)),
                0.0,
            ),
        )

        # 7. Clean Bounded Terminal Penalty (-360/-280 raw -> -90/-70 scaled; guarantees strict monotonicity!)
        r_term = -jnp.where(hc == 0, 360.0, 280.0) * term_f

        total_reward = 0.25 * (r_hit + r_alive + r_apex + r_smooth + r_z_margin + r_flat + r_toss_track + r_term)

        steady_f = (steady & has_prev).astype(jnp.float32)

        new_state = D455RightArmState(
            core=after_core,
            clean_obs=clean_obs,
            cam_state=new_cam,
            ball_tracker=next_tracker,
            hist8_pos=h8p,
            hist8_age=h8a,
            wind_ring_pos=wrp,
            wind_ring_age=wra,
            wind_ring_valid=wrv,
            prev_action=action,
            prev_racket_pos=racket_pos,
            prev_racket_nz=racket_nz_vec,
            cycle_peak_z=next_peak_z,
            last_hit_time_s=next_last_ht,
            cam_rng=next_rng,
            curr_cam_scale=state.curr_cam_scale,
            curr_phys_scale=state.curr_phys_scale,
            curr_toss_prob=state.curr_toss_prob,
            curr_toss_scale=state.curr_toss_scale,
            curr_stage_id=state.curr_stage_id,
            ep_stage_id=state.ep_stage_id,
            ep_is_toss=state.ep_is_toss,
        )
        new_metrics = {
            **metrics,
            "d455/z_cam_min_m": diag["z_cam_m"],
            "d455/in_fov_rate": diag["in_fov"].astype(jnp.float32),
            "d455/cliff_drop_rate": diag["cliff_drop"].astype(jnp.float32),
            "d455/obs_valid_rate": frame_valid.astype(jnp.float32),
            "d455/meas_age_ms": meas_age_s * 1000.0,
            "d455/cam_scale": jnp.broadcast_to(jnp.asarray(state.curr_cam_scale, dtype=jnp.float32), (self.n_envs,)),
            "d455/phys_scale": jnp.broadcast_to(jnp.asarray(state.curr_phys_scale, dtype=jnp.float32), (self.n_envs,)),
            "d455/ep_stage_id": state.ep_stage_id.astype(jnp.float32),
            "d455/lane_tier": self.lane_tiers.astype(jnp.float32),
            "d455/lane_hz": self.lane_hz,
            "d455/ep_is_toss": state.ep_is_toss.astype(jnp.float32),
            "d455/flight_apex_event": flight_evt.astype(jnp.float32),
            "d455/flight_apex_z_sum_m": measured_apex,
            "d455/flight_period_sum_s": period_s,
            "d455/steady_mask": steady_f,
            "d455/steady_ball_xy_sq": steady_f * (ball_xy_dist ** 2),
            "d455/steady_racket_xy_sq": steady_f * (racket_xy_dist ** 2),
            "d455/steady_racket_z_sum": steady_f * racket_z,
            "d455/steady_ee_vxy_sq": steady_f * (ee_vxy ** 2),
            "d455/steady_ang_sq": steady_f * (ee_ang ** 2),
            "d455/steady_tilt_sq": steady_f * (tilt_rad ** 2),
            "reward/d455_act_smooth": r_smooth,
            "reward/d455_apex_508ms": r_apex,
            "reward/d455_z_margin": r_z_margin,
            "reward/total": total_reward,
        }
        return new_state, actor_obs, total_reward, done, new_metrics
