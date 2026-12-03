"""Direct 7-DoF Joint-Velocity GPU-Parallel MJX Environment for Mobile Paddle Juggling (H3).

Zero online IK, zero hand-crafted swing trajectories, zero pre-impact freeze, and zero
manual contact-trigger history slots:
  - Action space (7-DoF right arm): normalized joint velocity a_t in [-1, 1]^7 ->
    dq_cmd = a_t * vmax_rad_s -> bounded joint position reference q_ref_next clipped to
    [q_meas - vmax * tau_env, q_meas + vmax * tau_env] intersect [q_low, q_high],
    matching the real robot's `gpu0_qvel` deployment contract directly.
  - Deployable single-step actor observation (59-D): arm proprioception, nominal FK paddle
    pose/normal (invisible to mounting bias), delayed 90 Hz noisy ball state, current base
    twist, analytical ballistic intercept cue, and upper-planner target g_k = (p_next, T_next, v_out_des).
  - Privileged physical vector e_phys (10-D): true mounting roll/pitch bias, contact damping,
    friction, PD gain scale, actuator lag, sway scale, and sensor bias.
  - Deployable cross-bounce interaction history ring buffer H_t (32 x 37 @ 20 Hz = 1.60 s,
    spanning ~3 bounces without any contact detector):
      * cols  0:6  — exteroceptive delayed ball stream (pos, vel in base frame)
      * cols  6:37 — proprioceptive + nominal FK stream (pad_fk, q, dq, prev_action, v_base, age)
    Masking cols 0:6 recovers the exact proprioception-only RMA baseline.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np

from .config import MobileJugglingConfig
from .model import build_mobile_7dof_model


ACTOR_OBS_DIM = 59
PRIV_DIM = 12
PHYS_ID_DIM = 5        # [mount_roll, mount_pitch, aero_body_x, aero_body_y, dampratio_delta]
CRITIC_EXTRA_DIM = 6   # true ball pos/vel error in base frame
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIV_DIM + CRITIC_EXTRA_DIM  # 77
ACT_DIM = 7

HIST_LEN = 32          # 32 frames @ 20 Hz = 1.60 s (~3 bounces)
HIST_STRIDE = 10       # push 1 frame every 10 control ticks (10 * 5 ms = 50 ms)
HIST_FEAT_DIM = 33     # 6 (ball pos/vel) + 6 (pad_fk) + 7 (q) + 7 (act) + 3 (v_base) + 3 (v_out_des) + 1 (age)
HIST_BALL_SLICE = slice(0, 6)
HIST_BALL_COLS = 6


def _quat_mul_jax(q1: jax.Array, q2: jax.Array) -> jax.Array:
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return jnp.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=jnp.float32,
    )


def _apply_bias_quat_jax(q_nom: jax.Array, roll: jax.Array, pitch: jax.Array) -> jax.Array:
    cr, sr = jnp.cos(0.5 * roll), jnp.sin(0.5 * roll)
    cp, sp = jnp.cos(0.5 * pitch), jnp.sin(0.5 * pitch)
    q_b = jnp.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=jnp.float32)
    q = _quat_mul_jax(q_b, q_nom)
    return q / jnp.maximum(jnp.linalg.norm(q), 1e-8)


class EnvDRParams(NamedTuple):
    mount_roll: jax.Array       # rad
    mount_pitch: jax.Array      # rad
    dampratio: jax.Array        # solref[1]
    friction: jax.Array         # pair_friction[0]
    pd_scale: jax.Array         # multiplicative PD stiffness/damping scale
    lag_steps: jax.Array        # int32 in {0, 1, 2, 3}
    obs_bias: jax.Array         # (3,) m
    sway_scale: jax.Array       # multiplier on chassis sway
    aero_acc_xy: jax.Array      # (2,) m/s^2 unmodeled lateral spin/Magnus/gust acceleration


class EnvState(NamedTuple):
    mjx_data: object
    dr: EnvDRParams
    # Base FOPDT + dynamic chassis sway state
    base_x: jax.Array
    base_y: jax.Array
    base_psi: jax.Array
    base_vx: jax.Array
    base_vy: jax.Array
    base_wz: jax.Array
    sway_ang: jax.Array         # (2,) roll, pitch rad
    sway_vel: jax.Array         # (2,)
    # Smooth & sharp-reversal randomized moving-base maneuver params (polytope-safe)
    man_amp: jax.Array          # (3,) [vx, vy, wz]
    man_freq: jax.Array         # (3,) rad/s
    man_phase: jax.Array        # (3,) rad
    man_t0: jax.Array           # s
    man_sharp: jax.Array        # scalar waveform sharpness in [1.0, 2.8]
    # Direct joint-velocity reference state & command delay ring (0..15 ms)
    q_ref: jax.Array            # (7,) bounded position reference
    ctrl_ring: jax.Array        # (4, 7) command delay ring
    prev_action: jax.Array      # (7,)
    # Upper-planner next-bounce ballistic target g_k
    target_next_xy: jax.Array   # (2,) desired body-frame landing [m]
    target_T: jax.Array         # scalar desired flight duration [s]
    # Delayed jittered & occasionally occluded ball observation ring (8 slots @ 200 Hz = 0..35 ms)
    ball_obs_ring: jax.Array    # (8, 7) [p_w(3), v_w(3), t_sample(1)]
    ball_obs_p: jax.Array       # (3,) latest delayed world ball pos
    ball_obs_v: jax.Array       # (3,) latest delayed world ball vel
    ball_obs_t: jax.Array       # scalar timestamp of delayed sample
    # Mid-episode non-stationary perturbation & mid-flight visual occlusion ticks (99999 = disabled)
    shift_tick: jax.Array       # int32
    occ_start_tick: jax.Array   # int32
    occ_end_tick: jax.Array     # int32
    # Continuous 20 Hz strided raw trajectory history ring (32 x 33)
    hist_buf: jax.Array         # (HIST_LEN, HIST_FEAT_DIM)
    # Simulator-side hit/outcome bookkeeping (ONLY used for training reward, never actor obs!)
    in_contact: jax.Array       # bool
    last_hit_tick: jax.Array    # int32
    pending_vout_check: jax.Array  # bool
    hit_vout_des_body: jax.Array   # (3,)
    hit_base_psi: jax.Array        # scalar
    hit_target_xy: jax.Array       # (2,)
    hit_target_T: jax.Array        # scalar
    hit_impact_rad: jax.Array      # scalar radial offset at hit_edge [m]
    hit_count: jax.Array           # int32
    hits_since_shift: jax.Array    # int32 contacts observed under current physical regime
    ticks_since_shift: jax.Array   # int32 ticks elapsed under current physical regime
    contact_hold_ticks: jax.Array  # int32 consecutive ticks ball is stuck near paddle
    flight_apex_z: jax.Array       # float32 max ball height reached since last hit
    # Episode tracking
    step_idx: jax.Array            # int32 (200 Hz ticks)
    ep_return: jax.Array
    ep_land_err_sum: jax.Array
    ep_land_err_cnt: jax.Array
    ep_apex_sum: jax.Array
    ep_sweet_sum: jax.Array
    ep_sweet_cnt: jax.Array
    rng: jax.Array


class DirectJointVelJuggleEnv:
    """Vectorized 200 Hz direct 7-DoF joint-velocity MJX juggling environment."""

    def __init__(
        self,
        cfg: MobileJugglingConfig,
        *,
        enable_dr: bool = True,
        episode_s: float = 8.0,
        max_bias_deg: float = 5.5,
        max_aero_acc: float = 1.35,
        mobile_prob: float = 0.80,
        ref_err_horizon_s: float = 0.025,
    ) -> None:
        self.cfg = cfg
        self.enable_dr = bool(enable_dr)
        self.max_bias_rad = math.radians(max_bias_deg)
        self.max_aero_acc = float(max_aero_acc)
        self.mobile_prob = float(mobile_prob)
        self.control_dt = 0.005          # 200 Hz exact match with deployment
        self.n_substeps = 5              # 5 * 1 ms = 5 ms
        self.max_steps = int(round(episode_s / self.control_dt))  # 1600 steps
        self.ref_err_horizon_s = float(ref_err_horizon_s)

        mj_model, ids = build_mobile_7dof_model(cfg)
        self.mj_model = mj_model
        self.ids = ids
        self.mjx_model_base = mjx.put_model(mj_model)

        self.base_q = jnp.asarray(ids["base_q"], dtype=jnp.int32)
        self.base_dq = jnp.asarray(ids["base_dq"], dtype=jnp.int32)
        self.base_act = jnp.asarray(ids["base_act"], dtype=jnp.int32)
        self.arm_q = jnp.asarray(ids["arm_q"], dtype=jnp.int32)
        self.arm_dq = jnp.asarray(ids["arm_dq"], dtype=jnp.int32)
        self.arm_act = jnp.asarray(ids["arm_act"], dtype=jnp.int32)
        self.ball_q = int(ids["ball_q"])
        self.ball_dq = int(ids["ball_dq"])
        self.ee_site = int(ids["ee_site"])
        self.racket_gid = int(ids["racket_geom"])
        self.ball_gid = int(ids["ball_geom"])
        self.racket_quat_nom = jnp.asarray(ids["racket_geom_quat_nom"], dtype=jnp.float32)

        self.q_nom = jnp.asarray(cfg.arm.right_prepare_rad, dtype=jnp.float32)
        self.q_min = jnp.asarray(ids["arm_qmin"], dtype=jnp.float32)
        self.q_max = jnp.asarray(ids["arm_qmax"], dtype=jnp.float32)
        self.vmax = jnp.asarray(np.deg2rad(cfg.arm.vmax_deg_s), dtype=jnp.float32)
        self.max_ref_err = self.vmax * jnp.float32(self.ref_err_horizon_s)

        self.nom_kp = jnp.asarray(cfg.arm.pd_kp, dtype=jnp.float32)
        self.nom_kd = jnp.asarray(cfg.arm.pd_kd, dtype=jnp.float32)
        self.nom_xyz = jnp.array([cfg.arm.nom_x_m, cfg.arm.nom_y_m, cfg.arm.nom_z_m], dtype=jnp.float32)

        self.nom_dampratio = float(cfg.ball.pair_solref_dampratio)
        self.nom_friction = float(cfg.ball.pair_friction[0])
        self.g = float(cfg.ball.gravity_m_s2)
        self.cd = float(cfg.ball.drag_coeff_inv_m)
        self.racket_rad = float(cfg.arm.racket_radius_m)
        self.ball_rad = float(cfg.ball.radius_m)

    # ------------------------------------------------------------------
    # Per-env DR sampling & MJX model patching
    # ------------------------------------------------------------------

    def sample_dr(self, rng: jax.Array, force_nonzero: bool = False) -> EnvDRParams:
        if not self.enable_dr:
            return EnvDRParams(
                mount_roll=jnp.float32(0.0),
                mount_pitch=jnp.float32(0.0),
                dampratio=jnp.float32(self.nom_dampratio),
                friction=jnp.float32(self.nom_friction),
                pd_scale=jnp.float32(1.0),
                lag_steps=jnp.int32(0),
                obs_bias=jnp.zeros(3, dtype=jnp.float32),
                sway_scale=jnp.float32(1.0),
                aero_acc_xy=jnp.zeros(2, dtype=jnp.float32),
            )
        k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13 = jax.random.split(rng, 13)
        # 22% of initial resets start in nominal contact/aero physics (so mid-episode shocks cleanly
        # cover nominal -> compound-fault transitions while preserving high-bias steady-state coverage).
        is_nom_start = (~jnp.bool_(force_nonzero)) & (jax.random.uniform(k13) < 0.22)
        # Uniform over bias disk up to max_bias_rad (12% zero on initial reset; always nonzero on shock)
        u_zero = jax.random.uniform(k1)
        ang = jax.random.uniform(k2, minval=0.0, maxval=2.0 * math.pi)
        rad_raw = self.max_bias_rad * jnp.sqrt(jax.random.uniform(k3, minval=0.18 if force_nonzero else 0.0, maxval=1.0))
        rad = rad_raw if force_nonzero else jnp.where(is_nom_start | (u_zero < 0.12), jnp.float32(0.0), rad_raw)
        m_roll = rad * jnp.cos(ang)
        m_pitch = rad * jnp.sin(ang)

        # Broad restitution / ball-swap DR: dampratio delta in [-0.065, +0.100] -> e in [0.49, 0.85]
        dr_delta = jax.random.uniform(k4, minval=-0.065, maxval=0.100)
        dampratio = jnp.float32(self.nom_dampratio) + jnp.where(is_nom_start, jnp.float32(0.0), dr_delta)
        friction = jnp.float32(self.nom_friction) + jax.random.uniform(k5, minval=-0.08, maxval=0.12)
        pd_scale = jax.random.uniform(k6, minval=0.74, maxval=1.24)
        lag_steps = jax.random.randint(k7, shape=(), minval=0, maxval=4, dtype=jnp.int32)  # 0..15 ms
        obs_bias = jax.random.uniform(k8, shape=(3,), minval=-0.003, maxval=0.003)
        sway_scale = jax.random.uniform(k9, minval=0.65, maxval=2.05)
        # Unmodeled lateral aerodynamic / spin / Magnus acceleration disk up to max_aero_acc (20% zero on reset)
        u_aero = jax.random.uniform(k10)
        ang_a = jax.random.uniform(k11, minval=0.0, maxval=2.0 * math.pi)
        mag_raw = jnp.float32(self.max_aero_acc) * jnp.sqrt(jax.random.uniform(k12, minval=0.18 if force_nonzero else 0.0, maxval=1.0))
        mag_a = mag_raw if force_nonzero else jnp.where(is_nom_start | (u_aero < 0.20), jnp.float32(0.0), mag_raw)
        aero_acc_xy = jnp.array([mag_a * jnp.cos(ang_a), mag_a * jnp.sin(ang_a)], dtype=jnp.float32)
        return EnvDRParams(
            mount_roll=m_roll,
            mount_pitch=m_pitch,
            dampratio=dampratio,
            friction=friction,
            pd_scale=pd_scale,
            lag_steps=lag_steps,
            obs_bias=obs_bias,
            sway_scale=sway_scale,
            aero_acc_xy=aero_acc_xy,
        )

    def make_env_mjx_model(self, dr: EnvDRParams):
        m = self.mjx_model_base
        new_q = _apply_bias_quat_jax(self.racket_quat_nom, dr.mount_roll, dr.mount_pitch)
        geom_quat = m.geom_quat.at[self.racket_gid].set(new_q)
        pair_solref = m.pair_solref.at[0, 1].set(dr.dampratio)
        pair_friction = m.pair_friction.at[0, 0].set(dr.friction).at[0, 1].set(dr.friction)
        gainprm = m.actuator_gainprm.at[self.arm_act, 0].set(self.nom_kp * dr.pd_scale)
        biasprm = (
            m.actuator_biasprm
            .at[self.arm_act, 1].set(-self.nom_kp * dr.pd_scale)
            .at[self.arm_act, 2].set(-self.nom_kd * dr.pd_scale)
        )
        return m.replace(
            geom_quat=geom_quat,
            pair_solref=pair_solref,
            pair_friction=pair_friction,
            actuator_gainprm=gainprm,
            actuator_biasprm=biasprm,
        )

    def encode_privileged(self, dr: EnvDRParams) -> jax.Array:
        """12-D normalized privileged physical vector e_phys."""
        return jnp.array(
            [
                dr.mount_roll / math.radians(5.0),
                dr.mount_pitch / math.radians(5.0),
                (dr.dampratio - self.nom_dampratio) / 0.08,
                (dr.friction - self.nom_friction) / 0.10,
                (dr.pd_scale - 1.0) / 0.25,
                dr.lag_steps.astype(jnp.float32) / 3.0,
                (dr.sway_scale - 1.0) / 0.60,
                dr.obs_bias[0] / 0.003,
                dr.obs_bias[1] / 0.003,
                dr.obs_bias[2] / 0.003,
                dr.aero_acc_xy[0] / 1.0,
                dr.aero_acc_xy[1] / 1.0,
            ],
            dtype=jnp.float32,
        )

    # ------------------------------------------------------------------
    # Analytical kinematics & ballistic cues (100% deployable, zero IK)
    # ------------------------------------------------------------------

    def _sample_target(self, rng: jax.Array) -> Tuple[jax.Array, jax.Array]:
        k1, k2, k3 = jax.random.split(rng, 3)
        tx = jax.random.uniform(k1, minval=-0.110, maxval=0.110)
        ty = jax.random.uniform(k2, minval=-0.565, maxval=-0.400)
        t_fl = jax.random.uniform(k3, minval=0.33, maxval=0.65)
        return jnp.array([tx, ty], dtype=jnp.float32), t_fl

    def _ballistic_intercept_body(
        self,
        p_ball_b: jax.Array,
        v_ball_b: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
        """Exact closed-form ballistic prediction of descending crossing of z = z_nom in base frame."""
        z0 = p_ball_b[2] - self.nom_xyz[2]
        vz = v_ball_b[2]
        g = jnp.float32(self.g)
        # Solve z0 + vz * t - 0.5 * g * t^2 = 0 for positive descending root
        disc = jnp.maximum(vz * vz + 2.0 * g * z0, 0.0)
        ttc = (vz + jnp.sqrt(disc)) / g
        ttc = jnp.clip(ttc, 0.0, 0.75)
        # Approximate quadratic drag damping over horizontal flight
        sp = jnp.linalg.norm(v_ball_b)
        drag_f = 1.0 / (1.0 + 0.5 * jnp.float32(self.cd) * sp * ttc)
        px_hit = p_ball_b[0] + v_ball_b[0] * ttc * drag_f
        py_hit = p_ball_b[1] + v_ball_b[1] * ttc * drag_f
        p_hit_xy = jnp.clip(
            jnp.array([px_hit, py_hit], dtype=jnp.float32),
            jnp.array([-0.22, -0.68], dtype=jnp.float32),
            jnp.array([0.22, -0.28], dtype=jnp.float32),
        )
        return p_hit_xy, ttc

    def _maneuver_cmd(self, state: EnvState, t_cur: jax.Array) -> jax.Array:
        """Polytope-safe continuous & sharp-reversal maneuver command waveform."""
        ramp = jnp.clip((t_cur - state.man_t0) / 0.40, 0.0, 1.0)
        raw_sin = jnp.sin(state.man_freq * jnp.maximum(0.0, t_cur - state.man_t0) + state.man_phase)
        wave = jnp.tanh(state.man_sharp * raw_sin) / jnp.maximum(jnp.tanh(state.man_sharp), 1e-4)
        return ramp * state.man_amp * wave

    def _predict_future_base_pose(
        self,
        state: EnvState,
        t_start: jax.Array,
        dt_horizon: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Integrate the exact FOPDT base maneuver over dt_horizon (8 substeps) for anticipatory launch planning."""
        b = self.cfg.base
        n_sub = 8
        h = jnp.maximum(dt_horizon, 0.0) / jnp.float32(n_sub)

        def _fopdt_step(carry, i):
            bx, by, psi, vx, vy, wz = carry
            t_cur = t_start + i.astype(jnp.float32) * h
            u_cmd = self._maneuver_cmd(state, t_cur)
            dvx = jnp.clip((b.gain_vx * u_cmd[0] - vx) / b.tc_vx_s, -b.a_brake_x_m_s2, b.a_acc_x_m_s2)
            dvy = jnp.clip((b.gain_vy * u_cmd[1] - vy) / b.tc_vy_s, -b.a_brake_y_m_s2, b.a_acc_y_m_s2)
            dwz = jnp.clip((b.gain_wz * u_cmd[2] - wz) / b.tc_wz_s, -b.alpha_brake_rad_s2, b.alpha_acc_rad_s2)
            vx_n = vx + dvx * h
            vy_n = vy + dvy * h
            wz_n = wz + dwz * h
            psi_m = psi + 0.5 * (wz + wz_n) * h
            cm, sm = jnp.cos(psi_m), jnp.sin(psi_m)
            vxm = 0.5 * (vx + vx_n)
            vym = 0.5 * (vy + vy_n)
            bx_n = bx + (cm * vxm - sm * vym) * h
            by_n = by + (sm * vxm + cm * vym) * h
            psi_n = psi + 0.5 * (wz + wz_n) * h
            return (bx_n, by_n, psi_n, vx_n, vy_n, wz_n), None

        (bx_f, by_f, psi_f, _, _, _), _ = jax.lax.scan(
            _fopdt_step,
            (state.base_x, state.base_y, state.base_psi, state.base_vx, state.base_vy, state.base_wz),
            jnp.arange(n_sub, dtype=jnp.int32),
        )
        return bx_f, by_f, psi_f

    def _desired_launch_vel_body(
        self,
        state: EnvState,
        p_hit_xy: jax.Array,
        ttc: jax.Array,
        target_next_xy: jax.Array,
        target_T: jax.Array,
    ) -> jax.Array:
        """Exact anticipatory ballistic launch velocity in Hit-k base frame matching coplanner_v2.py."""
        T = jnp.maximum(target_T, 0.30)
        t_now = state.step_idx.astype(jnp.float32) * jnp.float32(self.control_dt)
        # Predict base pose at Hit k (t_now + ttc) and Hit k+1 (t_now + ttc + T)
        bx_k, by_k, psi_k = self._predict_future_base_pose(state, t_now, ttc)
        bx_1, by_1, psi_1 = self._predict_future_base_pose(state, t_now, ttc + T)
        ck, sk = jnp.cos(psi_k), jnp.sin(psi_k)
        c1, s1 = jnp.cos(psi_1), jnp.sin(psi_1)
        p_hit_wx = bx_k + ck * p_hit_xy[0] - sk * p_hit_xy[1]
        p_hit_wy = by_k + sk * p_hit_xy[0] + ck * p_hit_xy[1]
        p_next_wx = bx_1 + c1 * target_next_xy[0] - s1 * target_next_xy[1]
        p_next_wy = by_1 + s1 * target_next_xy[0] + c1 * target_next_xy[1]
        vx_w = (p_next_wx - p_hit_wx) / T
        vy_w = (p_next_wy - p_hit_wy) / T
        vz_w = 0.5 * jnp.float32(self.g) * T
        # Express required world launch velocity in Hit-k base frame (exact match with coplanner_v2!)
        vx_des = ck * vx_w + sk * vy_w
        vy_des = -sk * vx_w + ck * vy_w
        sp = jnp.sqrt(vx_des * vx_des + vy_des * vy_des + vz_w * vz_w)
        c_d = 1.0 + 0.45 * jnp.float32(self.cd) * sp * T
        return jnp.array([vx_des * c_d, vy_des * c_d, vz_w * (1.0 + 0.22 * jnp.float32(self.cd) * sp * T)], dtype=jnp.float32)

    def _world_to_body_vec(self, vec_w: jax.Array, psi: jax.Array) -> jax.Array:
        c, s = jnp.cos(psi), jnp.sin(psi)
        return jnp.array([c * vec_w[0] + s * vec_w[1], -s * vec_w[0] + c * vec_w[1], vec_w[2]], dtype=jnp.float32)

    def _world_to_body_pos(self, pos_w: jax.Array, bx: jax.Array, by: jax.Array, psi: jax.Array) -> jax.Array:
        c, s = jnp.cos(psi), jnp.sin(psi)
        dx = pos_w[0] - bx
        dy = pos_w[1] - by
        return jnp.array([c * dx + s * dy, -s * dx + c * dy, pos_w[2]], dtype=jnp.float32)

    def _extract_nominal_paddle_body(self, d, bx, by, psi):
        """Nominal FK paddle center, linear vel approx, and normal in base frame (bias-invisible!)."""
        p_ee_w = d.site_xpos[self.ee_site]
        R_ee_w = d.site_xmat[self.ee_site].reshape(3, 3)
        n_ee_w = R_ee_w[:, 2]
        p_ee_b = self._world_to_body_pos(p_ee_w, bx, by, psi)
        n_ee_b = self._world_to_body_vec(n_ee_w, psi)
        return p_ee_b, n_ee_b

    def build_obs(
        self,
        state: EnvState,
        p_ee_b_prev: jax.Array | None = None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return (actor_obs [59], critic_obs [75], priv_vec [10], hist_frame [37])."""
        d = state.mjx_data
        q = d.qpos[self.arm_q]
        dq = d.qvel[self.arm_dq]
        bx, by, psi = state.base_x, state.base_y, state.base_psi
        v_base = jnp.array([state.base_vx, state.base_vy, state.base_wz], dtype=jnp.float32)

        # Nominal FK paddle pose & normal (completely invariant to mounting bias!)
        p_pad_b, n_pad_b = self._extract_nominal_paddle_body(d, bx, by, psi)
        # Approximate paddle body velocity from body cvel of right_racket
        cvel_w = d.cvel[self.ids["racket_body"], 3:6]
        v_pad_base_w = jnp.array(
            [
                jnp.cos(psi) * (state.base_vx - state.base_wz * p_pad_b[1]) - jnp.sin(psi) * (state.base_vy + state.base_wz * p_pad_b[0]),
                jnp.sin(psi) * (state.base_vx - state.base_wz * p_pad_b[1]) + jnp.cos(psi) * (state.base_vy + state.base_wz * p_pad_b[0]),
                0.0,
            ],
            dtype=jnp.float32,
        )
        v_pad_b = self._world_to_body_vec(cvel_w - v_pad_base_w, psi)

        # Causal age-compensated ball observation in current base frame (identical across ALL policies!)
        # Propagates cleanly up to 0.20 s through variable delay, frame drops, and brief mid-flight occlusions.
        t_now = state.step_idx.astype(jnp.float32) * jnp.float32(self.control_dt)
        obs_age = jnp.clip(t_now - state.ball_obs_t, 0.0, 0.20)
        sp_o = jnp.linalg.norm(state.ball_obs_v)
        a_o = jnp.array(
            [
                -jnp.float32(self.cd) * sp_o * state.ball_obs_v[0],
                -jnp.float32(self.cd) * sp_o * state.ball_obs_v[1],
                -jnp.float32(self.g) - jnp.float32(self.cd) * sp_o * state.ball_obs_v[2],
            ],
            dtype=jnp.float32,
        )
        p_ball_now_w = state.ball_obs_p + state.ball_obs_v * obs_age + 0.5 * a_o * (obs_age ** 2)
        v_ball_now_w = state.ball_obs_v + a_o * obs_age

        p_ball_obs_b = self._world_to_body_pos(p_ball_now_w, bx, by, psi)
        v_ball_obs_b = self._world_to_body_vec(v_ball_now_w, psi) - jnp.array(
            [state.base_vx - state.base_wz * p_ball_obs_b[1], state.base_vy + state.base_wz * p_ball_obs_b[0], 0.0],
            dtype=jnp.float32,
        )

        # Analytical ballistic intercept & desired launch velocity (deployable, zero IK)
        p_hit_xy, ttc = self._ballistic_intercept_body(p_ball_obs_b, v_ball_obs_b)
        v_out_des_b = self._desired_launch_vel_body(
            state, p_hit_xy, ttc, state.target_next_xy, state.target_T
        )

        # 59-D actor observation
        actor_obs = jnp.concatenate(
            [
                q - self.q_nom,                                               # 7
                dq / self.vmax,                                               # 7
                (state.q_ref - q) * 10.0,                                     # 7
                state.prev_action,                                            # 7
                (p_pad_b - self.nom_xyz) * 5.0,                               # 3
                jnp.clip(v_pad_b, -3.0, 3.0),                                 # 3
                (n_pad_b - jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)) * 5.0,  # 3
                (p_ball_obs_b - self.nom_xyz) * 3.0,                          # 3
                v_ball_obs_b / 3.0,                                           # 3
                (p_ball_obs_b - p_pad_b) * 5.0,                               # 3
                jnp.array([obs_age / 0.15], dtype=jnp.float32),               # 1
                v_base,                                                       # 3
                (p_hit_xy - self.nom_xyz[:2]) * 5.0,                          # 2
                jnp.array([ttc / 0.5], dtype=jnp.float32),                    # 1
                (state.target_next_xy - self.nom_xyz[:2]) * 5.0,              # 2
                jnp.array([(state.target_T - 0.52) / 0.12], dtype=jnp.float32),  # 1
                v_out_des_b - jnp.array([0.0, 0.0, 2.55], dtype=jnp.float32), # 3
            ]
        )

        # Pure 33-D raw deployable trajectory history (zero hand-crafted impulse formulas, zero contact triggers!):
        #   cols 0:6  = ball pos & vel in body frame (exteroceptive; masked to 0 for proprio-only ablation)
        #   cols 6:33 = nominal FK pose/normal, joint pos, prev action, base twist, launch intent, obs age
        hist_frame = jnp.concatenate(
            [
                (p_ball_obs_b - self.nom_xyz) * 3.0,                              # 0:3  ball pos
                v_ball_obs_b / 3.0,                                               # 3:6  ball vel
                (p_pad_b - self.nom_xyz) * 5.0,                                   # 6:9  nominal FK pad pos
                (n_pad_b - jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)) * 5.0,  # 9:12 nominal FK pad normal
                q - self.q_nom,                                                   # 12:19 q
                state.prev_action,                                                # 19:26 prev_action
                v_base,                                                           # 26:29 base twist
                v_out_des_b - jnp.array([0.0, 0.0, 2.55], dtype=jnp.float32),     # 29:32 commanded launch intent
                jnp.array([obs_age / 0.15], dtype=jnp.float32),                   # 32:33 obs age
            ]
        )

        # Privileged state for Critic (77-D)
        priv = self.encode_privileged(state.dr)
        p_ball_true_b = self._world_to_body_pos(d.qpos[self.ball_q : self.ball_q + 3], bx, by, psi)
        v_ball_true_b = self._world_to_body_vec(d.qvel[self.ball_dq : self.ball_dq + 3], psi) - jnp.array(
            [state.base_vx - state.base_wz * p_ball_true_b[1], state.base_vy + state.base_wz * p_ball_true_b[0], 0.0],
            dtype=jnp.float32,
        )
        critic_extra = jnp.concatenate([(p_ball_true_b - p_ball_obs_b) * 10.0, (v_ball_true_b - v_ball_obs_b) * 2.0])
        critic_obs = jnp.concatenate([actor_obs, priv, critic_extra])
        return actor_obs, critic_obs, priv, hist_frame

    # ------------------------------------------------------------------
    # Reset & Step
    # ------------------------------------------------------------------

    def reset(self, rng: jax.Array) -> Tuple[EnvState, object, jax.Array, jax.Array, jax.Array]:
        k_dr, k_q, k_b, k_man, k_tgt, k_next = jax.random.split(rng, 6)
        dr = self.sample_dr(k_dr)
        mjx_m = self.make_env_mjx_model(dr)

        d = mjx.make_data(mjx_m)
        kq1, kq2 = jax.random.split(k_q)
        q0 = jnp.clip(self.q_nom + jax.random.uniform(kq1, (7,), minval=-0.04, maxval=0.04), self.q_min, self.q_max)

        # Initial ball above paddle descending cleanly (wider off-center agile intercepts!)
        kb1, kb2, kb3, kb4, kb5 = jax.random.split(k_b, 5)
        bx0 = self.nom_xyz[0] + jax.random.uniform(kb1, minval=-0.080, maxval=0.080)
        by0 = self.nom_xyz[1] + jax.random.uniform(kb2, minval=-0.080, maxval=0.080)
        bz0 = self.nom_xyz[2] + jax.random.uniform(kb3, minval=0.22, maxval=0.42)
        bvx0 = jax.random.uniform(kb4, minval=-0.32, maxval=0.32)
        bvy0 = jax.random.uniform(kb5, minval=-0.32, maxval=0.32)
        bvz0 = jax.random.uniform(kb3, minval=-1.0, maxval=0.5)

        qpos = d.qpos.at[self.base_q].set(jnp.zeros(5, dtype=jnp.float32))
        qpos = qpos.at[self.arm_q].set(q0)
        qpos = qpos.at[self.ball_q : self.ball_q + 3].set(jnp.array([bx0, by0, bz0], dtype=jnp.float32))
        qpos = qpos.at[self.ball_q + 3 : self.ball_q + 7].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
        qvel = jnp.zeros_like(d.qvel)
        qvel = qvel.at[self.ball_dq : self.ball_dq + 3].set(jnp.array([bvx0, bvy0, bvz0], dtype=jnp.float32))
        ctrl = jnp.zeros_like(d.ctrl).at[self.arm_act].set(q0)
        d = d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        d = mjx.forward(mjx_m, d)

        # Sample polytope-safe smooth & sharp-reversal moving-base maneuver
        km1, km2, km3, km4, km5, km6, km7 = jax.random.split(k_man, 7)
        is_mob = jax.random.uniform(km1) < self.mobile_prob
        raw_amp = jnp.array(
            [
                jax.random.uniform(km2, minval=-0.65, maxval=0.65),
                jax.random.uniform(km3, minval=-0.65, maxval=0.65),
                jax.random.uniform(km4, minval=-1.40, maxval=1.40),
            ],
            dtype=jnp.float32,
        )
        # Project maneuver amplitude onto 4-wheel speed polytope
        b = self.cfg.base
        poly = (jnp.abs(raw_amp[0]) + jnp.abs(raw_amp[1])) / (math.sqrt(2.0) * b.wheel_radius_m) + b.yaw_wheel_gain * jnp.abs(raw_amp[2])
        sc = jnp.where(poly > b.wheel_omega_safe_rad_s, b.wheel_omega_safe_rad_s / jnp.maximum(poly, 1e-6), 1.0)
        man_amp = jnp.where(is_mob, raw_amp * sc, jnp.zeros(3, dtype=jnp.float32))
        man_freq = jax.random.uniform(km5, (3,), minval=0.8, maxval=2.5)
        man_phase = jax.random.uniform(km2, (3,), minval=0.0, maxval=2.0 * math.pi)
        man_t0 = jax.random.uniform(km3, minval=0.35, maxval=1.40)
        man_sharp = jax.random.uniform(km6, minval=1.0, maxval=4.5)
        # Mid-episode non-stationary shift (bias/restitution/aero): 78% when starting nominal, 38% otherwise (~50% overall)
        km8, km9 = jax.random.split(km7)
        started_nom = (
            (jnp.abs(dr.mount_roll) < 1e-6)
            & (jnp.abs(dr.mount_pitch) < 1e-6)
            & (jnp.abs(dr.aero_acc_xy[0]) < 1e-6)
            & (jnp.abs(dr.aero_acc_xy[1]) < 1e-6)
        )
        shift_prob = jnp.where(started_nom, jnp.float32(0.78), jnp.float32(0.38))
        do_shift_ep = self.enable_dr & (jax.random.uniform(km8) < shift_prob)
        shift_tick = jnp.where(
            do_shift_ep,
            jax.random.randint(km6, shape=(), minval=340, maxval=960, dtype=jnp.int32),
            jnp.int32(99999),
        )
        # 35% of DR episodes experience a 120-180 ms mid-flight visual occlusion blackout
        do_occ_ep = self.enable_dr & (jax.random.uniform(km9) < 0.35)
        occ_start = jnp.where(
            do_occ_ep,
            jax.random.randint(km8, shape=(), minval=340, maxval=1100, dtype=jnp.int32),
            jnp.int32(99999),
        )
        occ_len = jax.random.randint(km9, shape=(), minval=24, maxval=37, dtype=jnp.int32)  # 120..180 ms
        occ_end = occ_start + occ_len

        target_xy, target_T = self._sample_target(k_tgt)
        p_ball0 = jnp.array([bx0, by0, bz0], dtype=jnp.float32) + dr.obs_bias
        v_ball0 = jnp.array([bvx0, bvy0, bvz0], dtype=jnp.float32)
        obs_entry = jnp.concatenate([p_ball0, v_ball0, jnp.array([0.0], dtype=jnp.float32)])

        state = EnvState(
            mjx_data=d,
            dr=dr,
            base_x=jnp.float32(0.0),
            base_y=jnp.float32(0.0),
            base_psi=jnp.float32(0.0),
            base_vx=jnp.float32(0.0),
            base_vy=jnp.float32(0.0),
            base_wz=jnp.float32(0.0),
            sway_ang=jnp.zeros(2, dtype=jnp.float32),
            sway_vel=jnp.zeros(2, dtype=jnp.float32),
            man_amp=man_amp,
            man_freq=man_freq,
            man_phase=man_phase,
            man_t0=man_t0,
            man_sharp=man_sharp,
            q_ref=q0,
            ctrl_ring=jnp.tile(q0[None, :], (4, 1)),
            prev_action=jnp.zeros(7, dtype=jnp.float32),
            target_next_xy=target_xy,
            target_T=target_T,
            ball_obs_ring=jnp.tile(obs_entry[None, :], (8, 1)),
            ball_obs_p=p_ball0,
            ball_obs_v=v_ball0,
            ball_obs_t=jnp.float32(0.0),
            shift_tick=shift_tick,
            occ_start_tick=occ_start,
            occ_end_tick=occ_end,
            hist_buf=jnp.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=jnp.float32),
            in_contact=jnp.bool_(False),
            last_hit_tick=jnp.int32(-100),
            pending_vout_check=jnp.bool_(False),
            hit_vout_des_body=jnp.array([0.0, 0.0, 2.55], dtype=jnp.float32),
            hit_base_psi=jnp.float32(0.0),
            hit_target_xy=target_xy,
            hit_target_T=target_T,
            hit_impact_rad=jnp.float32(0.05),
            hit_count=jnp.int32(0),
            hits_since_shift=jnp.int32(0),
            ticks_since_shift=jnp.int32(0),
            contact_hold_ticks=jnp.int32(0),
            flight_apex_z=bz0,
            step_idx=jnp.int32(0),
            ep_return=jnp.float32(0.0),
            ep_land_err_sum=jnp.float32(0.0),
            ep_land_err_cnt=jnp.float32(0.0),
            ep_apex_sum=jnp.float32(0.0),
            ep_sweet_sum=jnp.float32(0.0),
            ep_sweet_cnt=jnp.float32(0.0),
            rng=k_next,
        )
        actor_obs, critic_obs, priv, hist_frame = self.build_obs(state)
        state = state._replace(hist_buf=jnp.tile(hist_frame[None, :], (HIST_LEN, 1)))
        return state, mjx_m, actor_obs, critic_obs, priv

    def step(
        self,
        state: EnvState,
        mjx_m,
        action: jax.Array,
    ) -> Tuple[EnvState, object, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict]:
        rng, k_obs, k_tgt, k_rst, k_shift = jax.random.split(state.rng, 5)
        dt = jnp.float32(self.control_dt)
        b = self.cfg.base

        # 0. Optional mid-episode non-stationary shift in mounting bias / restitution / aero force (45% of DR episodes)
        do_shift = (state.step_idx == state.shift_tick) & jnp.bool_(self.enable_dr)
        dr_fresh = self.sample_dr(k_shift, force_nonzero=True)
        dr_active = EnvDRParams(
            mount_roll=jnp.where(do_shift, dr_fresh.mount_roll, state.dr.mount_roll),
            mount_pitch=jnp.where(do_shift, dr_fresh.mount_pitch, state.dr.mount_pitch),
            dampratio=jnp.where(do_shift, dr_fresh.dampratio, state.dr.dampratio),
            friction=state.dr.friction,
            pd_scale=state.dr.pd_scale,
            lag_steps=state.dr.lag_steps,
            obs_bias=state.dr.obs_bias,
            sway_scale=state.dr.sway_scale,
            aero_acc_xy=jnp.where(do_shift, dr_fresh.aero_acc_xy, state.dr.aero_acc_xy),
        )
        mjx_m_shifted = self.make_env_mjx_model(dr_active)
        mjx_m = jax.tree_util.tree_map(lambda a_, b_: jnp.where(do_shift, a_, b_), mjx_m_shifted, mjx_m)

        # 1. Advance continuous omnidirectional base FOPDT + dynamic chassis sway
        t_now = state.step_idx.astype(jnp.float32) * dt
        u_cmd = self._maneuver_cmd(state, t_now)
        dvx = jnp.clip((b.gain_vx * u_cmd[0] - state.base_vx) / b.tc_vx_s, -b.a_brake_x_m_s2, b.a_acc_x_m_s2)
        dvy = jnp.clip((b.gain_vy * u_cmd[1] - state.base_vy) / b.tc_vy_s, -b.a_brake_y_m_s2, b.a_acc_y_m_s2)
        dwz = jnp.clip((b.gain_wz * u_cmd[2] - state.base_wz) / b.tc_wz_s, -b.alpha_brake_rad_s2, b.alpha_acc_rad_s2)
        vx_n = state.base_vx + dvx * dt
        vy_n = state.base_vy + dvy * dt
        wz_n = state.base_wz + dwz * dt
        psi_m = state.base_psi + 0.5 * (state.base_wz + wz_n) * dt
        cm, sm = jnp.cos(psi_m), jnp.sin(psi_m)
        vxm = 0.5 * (state.base_vx + vx_n)
        vym = 0.5 * (state.base_vy + vy_n)
        bx_n = state.base_x + (cm * vxm - sm * vym) * dt
        by_n = state.base_y + (sm * vxm + cm * vym) * dt
        psi_n = state.base_psi + 0.5 * (state.base_wz + wz_n) * dt

        # 2nd-order chassis pitch/roll sway excited by base accelerations
        wn = jnp.float32(2.0 * math.pi * self.cfg.dist.sway_freq_hz)
        zeta = jnp.float32(self.cfg.dist.sway_damping_ratio)
        k_sw = jnp.float32(math.radians(self.cfg.dist.sway_gain_deg_per_mps2)) * state.dr.sway_scale
        u_sw = jnp.array([-k_sw * dvy, k_sw * dvx], dtype=jnp.float32)
        sw_acc = wn * wn * (u_sw - state.sway_ang) - 2.0 * zeta * wn * state.sway_vel
        sw_vel_n = state.sway_vel + sw_acc * dt
        sw_ang_n = jnp.clip(state.sway_ang + sw_vel_n * dt, -0.06, 0.06)

        # 2. Direct 7-DoF Joint-Velocity Integration (zero online IK, zero freeze!)
        act = jnp.clip(action, -1.0, 1.0)
        q_meas = state.mjx_data.qpos[self.arm_q]
        desired_dq = act * self.vmax
        q_ref_raw = state.q_ref + desired_dq * dt
        q_lo = jnp.maximum(self.q_min, q_meas - self.max_ref_err)
        q_hi = jnp.minimum(self.q_max, q_meas + self.max_ref_err)
        q_ref_n = jnp.clip(q_ref_raw, q_lo, q_hi)

        # Push into 0-10 ms actuator lag ring
        ctrl_ring_n = jnp.concatenate([q_ref_n[None, :], state.ctrl_ring[:-1]], axis=0)
        q_cmd_active = ctrl_ring_n[state.dr.lag_steps]

        # 3. Step 1 kHz MuJoCo-MJX (5 substeps = 5 ms) with quadratic air drag
        base_ctrl = jnp.array([bx_n, by_n, sw_ang_n[0], sw_ang_n[1], psi_n], dtype=jnp.float32)
        ctrl_vec = state.mjx_data.ctrl.at[self.base_act].set(base_ctrl).at[self.arm_act].set(q_cmd_active)
        d0 = state.mjx_data.replace(ctrl=ctrl_vec)

        aero_f = jnp.array(
            [self.cfg.ball.mass_kg * dr_active.aero_acc_xy[0], self.cfg.ball.mass_kg * dr_active.aero_acc_xy[1], 0.0],
            dtype=jnp.float32,
        )

        def _substep(carry, _):
            dd, touched, min_rad = carry
            v_b = dd.qvel[self.ball_dq : self.ball_dq + 3]
            sp = jnp.linalg.norm(v_b)
            drag_f = -jnp.float32(self.cfg.ball.mass_kg * self.cd) * sp * v_b + aero_f
            xfrc = dd.xfrc_applied.at[self.ids["ball_body"], :3].set(drag_f)
            dd = dd.replace(xfrc_applied=xfrc)
            dd = mjx.step(mjx_m, dd)
            # Exact paddle-frame contact check: racket_geom principal normal is local X (size[0]=3 mm),
            # in-plane rubber disk lies in local Y-Z (radius=78 mm).
            p_bw = dd.qpos[self.ball_q : self.ball_q + 3]
            p_rw = dd.geom_xpos[self.racket_gid]
            R_rw = dd.geom_xmat[self.racket_gid].reshape(3, 3)
            rel_r = R_rw.T @ (p_bw - p_rw)
            rad_r = jnp.hypot(rel_r[1], rel_r[2])
            in_c = (jnp.abs(rel_r[0]) < (self.ball_rad + 0.006)) & (rad_r < (self.racket_rad + 0.008))
            min_rad_n = jnp.where(in_c, jnp.minimum(min_rad, rad_r), min_rad)
            return (dd, touched | in_c, min_rad_n), None

        (d_next, contact_now, impact_rad_raw), _ = jax.lax.scan(
            _substep, (d0, jnp.bool_(False), jnp.float32(0.12)), None, length=self.n_substeps
        )
        impact_rad = jnp.minimum(impact_rad_raw, jnp.float32(0.10))

        # 4. Update delayed asynchronous noisy ball observation with 5-30 ms jitter, dropouts & brief occlusions
        step_n = state.step_idx + jnp.int32(1)
        t_next = step_n.astype(jnp.float32) * dt
        p_ball_w = d_next.qpos[self.ball_q : self.ball_q + 3]
        v_ball_w = d_next.qvel[self.ball_dq : self.ball_dq + 3]

        ko1, ko2, ko3, ko4 = jax.random.split(k_obs, 4)
        p_noisy = p_ball_w + dr_active.obs_bias + jax.random.normal(ko1, (3,)) * jnp.float32(self.cfg.dist.obs_pos_noise_std_m)
        v_noisy = v_ball_w + jax.random.normal(ko2, (3,)) * jnp.float32(0.028)
        in_occ = (step_n >= state.occ_start_tick) & (step_n <= state.occ_end_tick)
        if self.enable_dr:
            do_cam = (~in_occ) & (jax.random.uniform(ko3) < jnp.float32(0.40))
            delay_idx = jax.random.randint(ko4, shape=(), minval=1, maxval=7, dtype=jnp.int32)  # 5..30 ms jitter
        else:
            do_cam = (step_n % jnp.int32(2)) == jnp.int32(0)
            delay_idx = jnp.int32(2)  # 10 ms nominal
        new_entry = jnp.concatenate([p_noisy, v_noisy, jnp.array([t_next], dtype=jnp.float32)])
        newest = jnp.where(do_cam, new_entry, state.ball_obs_ring[0])
        ball_obs_ring_n = jnp.concatenate([newest[None, :], state.ball_obs_ring[:-1]], axis=0)
        delayed_entry = ball_obs_ring_n[delay_idx]
        is_newer = (~in_occ) & (delayed_entry[6] >= state.ball_obs_t)
        ball_obs_p_n = jnp.where(is_newer, delayed_entry[:3], state.ball_obs_p)
        ball_obs_v_n = jnp.where(is_newer, delayed_entry[3:6], state.ball_obs_v)
        ball_obs_t_n = jnp.where(is_newer, delayed_entry[6], state.ball_obs_t)

        # 5. Compute simulator-side contact events & unhackable ballistic rewards
        ticks_since_hit = step_n - state.last_hit_tick
        # Body-frame true ball & nominal paddle states
        p_ball_b = self._world_to_body_pos(p_ball_w, bx_n, by_n, psi_n)
        v_ball_b = self._world_to_body_vec(v_ball_w, psi_n) - jnp.array(
            [vx_n - wz_n * p_ball_b[1], vy_n + wz_n * p_ball_b[0], 0.0], dtype=jnp.float32
        )
        p_pad_b, n_pad_b = self._extract_nominal_paddle_body(d_next, bx_n, by_n, psi_n)
        cvel_w = d_next.cvel[self.ids["racket_body"], 3:6]
        v_pad_z = cvel_w[2]

        # Anti-balance / anti-dribble tracking (prevents resting or micro-bouncing on paddle)
        near_pad_slow = contact_now | (
            (jnp.abs(p_ball_b[2] - p_pad_b[2]) < 0.065)
            & (jnp.linalg.norm(p_ball_b[:2] - p_pad_b[:2]) < self.racket_rad + 0.02)
            & (jnp.abs(v_ball_b[2]) < 0.90)
        )
        contact_hold_n = jnp.where(
            p_ball_b[2] > self.nom_xyz[2] + 0.11,
            jnp.int32(0),
            jnp.where(near_pad_slow, state.contact_hold_ticks + jnp.int32(1), state.contact_hold_ticks),
        )
        flight_apex_pre = jnp.maximum(state.flight_apex_z, p_ball_b[2])

        # Rising contact edge with refractory period > 0.24 s (48 ticks) AND genuine airborne apex (supports T=0.33s doorways!)
        airborne_ok = (state.hit_count == jnp.int32(0)) | (flight_apex_pre >= self.nom_xyz[2] + 0.095)
        hit_edge = contact_now & (~state.in_contact) & (ticks_since_hit >= jnp.int32(48)) & airborne_ok

        # Light dense shaping (cannot exceed ~0.20/tick, completely dominated by ballistic hit rewards!)
        p_hit_xy, ttc = self._ballistic_intercept_body(p_ball_b, v_ball_b)
        state_next_base = state._replace(
            base_x=bx_n, base_y=by_n, base_psi=psi_n, base_vx=vx_n, base_vy=vy_n, base_wz=wz_n, step_idx=step_n
        )
        v_out_des_b_now = self._desired_launch_vel_body(
            state_next_base, p_hit_xy, ttc, state.target_next_xy, state.target_T
        )
        err_xy_track = jnp.linalg.norm(p_pad_b[:2] - p_hit_xy)
        ball_airborne = p_ball_b[2] > (self.nom_xyz[2] + 0.05)
        r_xy = jnp.where(ball_airborne, 0.11 * jnp.exp(-0.5 * (err_xy_track / 0.045) ** 2), jnp.float32(0.0))

        descending_near = (v_ball_b[2] < -0.35) & (ttc < 0.095) & ball_airborne
        z_goal = jnp.where(descending_near, self.nom_xyz[2], self.nom_xyz[2] - 0.045)
        # Gate upward strike shaping by target_T so low-ceiling doorway targets (T~0.35 s) can cushion cleanly!
        upward_gate = jnp.clip((state.target_T - jnp.float32(0.39)) / jnp.float32(0.13), 0.0, 1.0)
        r_z = jnp.where(
            descending_near,
            0.07 * jnp.exp(-0.5 * ((p_pad_b[2] - z_goal) / 0.040) ** 2)
            + 0.10 * upward_gate * jnp.clip(v_pad_z / 0.55, 0.0, 1.2),
            jnp.where(ball_airborne, 0.03 * jnp.exp(-0.5 * ((p_pad_b[2] - z_goal) / 0.050) ** 2), jnp.float32(0.0)),
        )
        r_up = jnp.where(ball_airborne, 0.03 * jnp.exp(-0.5 * ((1.0 - n_pad_b[2]) / 0.060) ** 2), jnp.float32(0.0))
        r_reg = (
            -0.010 * jnp.sum((d_next.qpos[self.arm_q] - self.q_nom) ** 2)
            - 0.008 * jnp.sum(act ** 2)
            - 0.025 * jnp.sum((act - state.prev_action) ** 2)
        )

        # Dominant landing outcome reward at Hit k+1: period-normalized dual-scale Gaussian
        # (wide recovery basin for shocks/gusts + sharp precision peak, ZERO negative landing penalty!).
        prev_T_actual = ticks_since_hit.astype(jnp.float32) * dt
        valid_landing = hit_edge & (state.hit_count > jnp.int32(0)) & (prev_T_actual >= 0.24) & (flight_apex_pre >= self.nom_xyz[2] + 0.095)
        land_err = jnp.linalg.norm(p_ball_b[:2] - state.hit_target_xy)
        T_err = jnp.abs(prev_T_actual - state.hit_target_T)
        t_scale_prev = state.hit_target_T / jnp.float32(0.50)
        r_land = jnp.where(
            valid_landing,
            t_scale_prev * (
                3.0 * jnp.exp(-0.5 * (land_err / 0.080) ** 2) * jnp.exp(-0.5 * (T_err / 0.090) ** 2)
                + 28.0 * jnp.exp(-0.5 * (land_err / 0.030) ** 2) * jnp.exp(-0.5 * (T_err / 0.045) ** 2)
            ),
            jnp.float32(0.0),
        )

        # Dominant post-impact ballistic launch + gated sweet-spot reward checked 25 ms (5 ticks) after hit_edge.
        # Period-normalized (rate-invariant across T_cmd: zero fast-bounce incentive!) with tight isotropic precision.
        do_vout_check = state.pending_vout_check & ((step_n - state.last_hit_tick) == jnp.int32(5))
        v_ball_at_hit_w = v_ball_w + jnp.array(
            [-dr_active.aero_acc_xy[0] * 0.025, -dr_active.aero_acc_xy[1] * 0.025, self.g * 0.025],
            dtype=jnp.float32,
        )
        v_out_actual_hit_b = self._world_to_body_vec(v_ball_at_hit_w, state.hit_base_psi)
        aero_comp_b = self._world_to_body_vec(
            jnp.array([-0.5 * dr_active.aero_acc_xy[0] * state.hit_target_T, -0.5 * dr_active.aero_acc_xy[1] * state.hit_target_T, 0.0], dtype=jnp.float32),
            state.hit_base_psi,
        )
        good_upward = v_out_actual_hit_b[2] > 1.35
        dv_out = v_out_actual_hit_b - (state.hit_vout_des_body + aero_comp_b)
        vout_err = jnp.sqrt(dv_out[0] ** 2 + dv_out[1] ** 2 + (1.05 * dv_out[2]) ** 2 + 1e-10)
        r_vout = jnp.where(
            do_vout_check & good_upward,
            t_scale_prev * (
                3.5
                + 3.0 * jnp.exp(-0.5 * (vout_err / 0.32) ** 2)
                + 16.0 * jnp.exp(-0.5 * (vout_err / 0.11) ** 2)
                + 3.5 * jnp.exp(-0.5 * (state.hit_impact_rad / 0.020) ** 2) * jnp.exp(-0.5 * (vout_err / 0.30) ** 2)
            ),
            jnp.where(do_vout_check, jnp.float32(-4.0), jnp.float32(0.0)),
        )

        # Update hit bookkeeping & sample fresh upper-planner target on hit_edge
        new_tgt_xy, new_tgt_T = self._sample_target(k_tgt)
        last_hit_tick_n = jnp.where(hit_edge, step_n, state.last_hit_tick)
        pending_vout_n = jnp.where(hit_edge, jnp.bool_(True), jnp.where(do_vout_check, jnp.bool_(False), state.pending_vout_check))
        hit_vout_des_n = jnp.where(hit_edge, v_out_des_b_now, state.hit_vout_des_body)
        hit_psi_n = jnp.where(hit_edge, psi_n, state.hit_base_psi)
        hit_tgt_xy_n = jnp.where(hit_edge, state.target_next_xy, state.hit_target_xy)
        hit_tgt_T_n = jnp.where(hit_edge, state.target_T, state.hit_target_T)
        hit_impact_rad_n = jnp.where(hit_edge, impact_rad, state.hit_impact_rad)
        target_next_xy_n = jnp.where(hit_edge, new_tgt_xy, state.target_next_xy)
        target_T_n = jnp.where(hit_edge, new_tgt_T, state.target_T)
        hit_count_n = state.hit_count + hit_edge.astype(jnp.int32)
        hits_since_shift_n = jnp.where(do_shift, jnp.int32(0), state.hits_since_shift) + hit_edge.astype(jnp.int32)
        ticks_since_shift_n = jnp.where(do_shift, jnp.int32(0), state.ticks_since_shift) + jnp.int32(1)
        flight_apex_n = jnp.where(hit_edge, p_ball_b[2], flight_apex_pre)

        # Termination checks (drop, out of workspace, dribble/balance on paddle, weak bounce, or max horizon)
        a = self.cfg.arm
        out_ws = (
            (p_ball_b[2] < 0.78)
            | (p_ball_b[2] > 2.30)
            | (p_ball_b[0] < a.x_min_m - 0.14)
            | (p_ball_b[0] > a.x_max_m + 0.14)
            | (p_ball_b[1] < a.y_min_m - 0.14)
            | (p_ball_b[1] > a.y_max_m + 0.14)
        )
        stuck_on_pad = contact_hold_n >= jnp.int32(14)  # >= 70 ms stuck/balancing on paddle
        weak_bounce = (
            (state.hit_count > jnp.int32(0))
            & ((step_n - last_hit_tick_n) > jnp.int32(24))
            & (v_ball_b[2] < -0.15)
            & (flight_apex_n < self.nom_xyz[2] + 0.095)
        )
        failed = out_ws | stuck_on_pad | weak_bounce
        timeout = step_n >= jnp.int32(self.max_steps)
        done = failed | timeout

        r_alive = jnp.where(failed, jnp.float32(-6.0), jnp.float32(0.015))
        reward = r_alive + r_xy + r_z + r_up + r_reg + r_land + r_vout

        # Assemble next state & push strided 20 Hz raw trajectory history frame (NO contact trigger!)
        next_state = EnvState(
            mjx_data=d_next,
            dr=dr_active,
            base_x=bx_n,
            base_y=by_n,
            base_psi=psi_n,
            base_vx=vx_n,
            base_vy=vy_n,
            base_wz=wz_n,
            sway_ang=sw_ang_n,
            sway_vel=sw_vel_n,
            man_amp=state.man_amp,
            man_freq=state.man_freq,
            man_phase=state.man_phase,
            man_t0=state.man_t0,
            man_sharp=state.man_sharp,
            q_ref=q_ref_n,
            ctrl_ring=ctrl_ring_n,
            prev_action=act,
            target_next_xy=target_next_xy_n,
            target_T=target_T_n,
            ball_obs_ring=ball_obs_ring_n,
            ball_obs_p=ball_obs_p_n,
            ball_obs_v=ball_obs_v_n,
            ball_obs_t=ball_obs_t_n,
            shift_tick=state.shift_tick,
            occ_start_tick=state.occ_start_tick,
            occ_end_tick=state.occ_end_tick,
            hist_buf=state.hist_buf,
            in_contact=contact_now,
            last_hit_tick=last_hit_tick_n,
            pending_vout_check=pending_vout_n,
            hit_vout_des_body=hit_vout_des_n,
            hit_base_psi=hit_psi_n,
            hit_target_xy=hit_tgt_xy_n,
            hit_target_T=hit_tgt_T_n,
            hit_impact_rad=hit_impact_rad_n,
            hit_count=hit_count_n,
            hits_since_shift=hits_since_shift_n,
            ticks_since_shift=ticks_since_shift_n,
            contact_hold_ticks=contact_hold_n,
            flight_apex_z=flight_apex_n,
            step_idx=step_n,
            ep_return=state.ep_return + reward,
            ep_land_err_sum=state.ep_land_err_sum + jnp.where(valid_landing, land_err, jnp.float32(0.0)),
            ep_land_err_cnt=state.ep_land_err_cnt + valid_landing.astype(jnp.float32),
            ep_apex_sum=state.ep_apex_sum + jnp.where(valid_landing, flight_apex_pre - self.nom_xyz[2], jnp.float32(0.0)),
            ep_sweet_sum=state.ep_sweet_sum + jnp.where(hit_edge, impact_rad, jnp.float32(0.0)),
            ep_sweet_cnt=state.ep_sweet_cnt + hit_edge.astype(jnp.float32),
            rng=rng,
        )
        actor_obs, critic_obs, priv, hist_frame = self.build_obs(next_state)
        push_hist = (step_n % jnp.int32(HIST_STRIDE)) == jnp.int32(0)
        hist_shifted = jnp.concatenate([next_state.hist_buf[1:], hist_frame[None, :]], axis=0)
        next_state = next_state._replace(
            hist_buf=jnp.where(push_hist, hist_shifted, next_state.hist_buf),
        )

        # 5-D body-frame physical identification target for joint linear decoder g_omega(z_t) -> upper BiSync-CoPlan
        c_p = jnp.cos(psi_n)
        s_p = jnp.sin(psi_n)
        aero_bx = c_p * dr_active.aero_acc_xy[0] + s_p * dr_active.aero_acc_xy[1]
        aero_by = -s_p * dr_active.aero_acc_xy[0] + c_p * dr_active.aero_acc_xy[1]
        phys_id_target = jnp.array(
            [
                dr_active.mount_roll / math.radians(5.0),
                dr_active.mount_pitch / math.radians(5.0),
                aero_bx / 1.0,
                aero_by / 1.0,
                (dr_active.dampratio - self.nom_dampratio) / 0.08,
            ],
            dtype=jnp.float32,
        )
        # Causal Proposition 2 observability mask (also resets cleanly on mid-episode physical shocks!):
        # flight curvature is observable 0.18 s into current regime; contact bias/restitution after >=1 hit
        # AND >=60 ms (1 history stride + camera latency) so post-impact velocity has entered H_t.
        aero_obs_ok = (ticks_since_shift_n >= jnp.int32(36)).astype(jnp.float32)
        contact_obs_ok = (
            ((hits_since_shift_n >= jnp.int32(1)) & ((step_n - last_hit_tick_n) >= jnp.int32(12)))
            | (hits_since_shift_n >= jnp.int32(2))
        ).astype(jnp.float32)
        phys_id_mask = jnp.array(
            [contact_obs_ok, contact_obs_ok, aero_obs_ok, aero_obs_ok, contact_obs_ok],
            dtype=jnp.float32,
        )

        info = {
            "ep_return": next_state.ep_return,
            "hit_count": next_state.hit_count,
            "land_err_sum": next_state.ep_land_err_sum,
            "land_err_cnt": next_state.ep_land_err_cnt,
            "apex_sum": next_state.ep_apex_sum,
            "sweet_sum": next_state.ep_sweet_sum,
            "sweet_cnt": next_state.ep_sweet_cnt,
            "dropped": failed,
            "timed_out": timeout & (~failed),
            "phys_id_target": phys_id_target,
            "phys_id_mask": phys_id_mask,
        }

        # Auto-reset finished environments cleanly inside jit
        rst_state, rst_m, rst_aobs, rst_cobs, rst_priv = self.reset(k_rst)
        out_state = jax.tree_util.tree_map(lambda a_, b_: jnp.where(done, a_, b_), rst_state, next_state)
        out_m = jax.tree_util.tree_map(lambda a_, b_: jnp.where(done, a_, b_), rst_m, mjx_m)
        out_aobs = jnp.where(done, rst_aobs, actor_obs)
        out_cobs = jnp.where(done, rst_cobs, critic_obs)
        out_priv = jnp.where(done, rst_priv, priv)
        return out_state, out_m, out_aobs, out_cobs, out_priv, reward, done, info
