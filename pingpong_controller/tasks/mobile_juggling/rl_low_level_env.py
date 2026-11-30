"""GPU-parallel 7-DoF MJX environment for Task-Conditioned, History-Adaptive DR-RL.

Simulates the genuine moving-base + 7-DoF right-arm humanoid (`moz1_pd_1ms_v98.xml`) at
1 kHz physics / 200 Hz joint control / 90 Hz delayed noisy ball sensing across 2048 parallel
MJX environments on RTX 4090.

Domain Randomization (per episode, batched via `vmap` over `mjx.Model`):
  - Unknown paddle mounting bias `(mount_roll, mount_pitch)` in a disk up to `max_bias_deg`
    physically applied to `mjx_model.geom_quat[racket_geom]` (invisible to nominal FK!).
  - Unknown rubber contact damping ratio (`e_eff in [0.62, 0.73]`) and slide friction.
  - Unknown 7-DoF PD actuator stiffness/damping mismatch (`+/-12%`) and 0-10 ms servo lag.
  - Randomized agile moving-base maneuvers (4-wheel polytope + FOPDT + dynamic chassis sway).
  - Randomized per-bounce task-level targets `(p_next_body_xy, T_next)` spanning `W2`.

Ablation modes (identical network, identical physics):
  - `hist` (`RL-Hist`, ours): full DR + deployable 3-bounce residual/action adaptation history.
  - `no_hist` (`RL-NoHist`): full DR, multi-bounce adaptation history masked to zero.
  - `no_dr` (`RL-NoDR`): nominal physics (`0 deg` mounting bias, nominal contact/PD), with history.
"""

from __future__ import annotations

from typing import NamedTuple, Tuple
import math
import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np

from .config import MobileJugglingConfig
from .low_level_ik import extract_right_arm_chain_params, make_jax_right_arm_ik
from .model import build_mobile_7dof_model


ACTOR_OBS_DIM = 89
CRITIC_PRIV_DIM = 11
CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_PRIV_DIM
ACT_DIM = 7
N_BOUNCE_HIST = 3
BOUNCE_FEAT_DIM = 14  # dep_err(3) + land_err(3) + act_at_hit(7) + valid(1)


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
    mount_roll: jax.Array       # rad (scalar per env)
    mount_pitch: jax.Array      # rad
    dampratio: jax.Array        # solref[1]
    friction: jax.Array         # pair_friction[0]
    pd_scale: jax.Array         # multiplicative PD stiffness/damping scale
    lag_steps: jax.Array        # int32 in {0, 1, 2}
    obs_bias: jax.Array         # (3,) m
    sway_scale: jax.Array       # multiplier on chassis sway


class EnvState(NamedTuple):
    mjx_data: object
    dr: EnvDRParams
    # Base FOPDT + dynamic chassis sway state (world & body)
    base_x: jax.Array
    base_y: jax.Array
    base_psi: jax.Array
    base_vx: jax.Array
    base_vy: jax.Array
    base_wz: jax.Array
    sway_ang: jax.Array         # (2,) roll, pitch rad
    sway_vel: jax.Array         # (2,)
    # Smooth randomized continuous moving-base maneuver params (fixed per episode)
    man_amp: jax.Array          # (3,) [vx, vy, wz] amplitudes (already polytope-safe)
    man_freq: jax.Array         # (3,) angular frequencies [rad/s]
    man_phase: jax.Array        # (3,) phases [rad]
    man_t0: jax.Array           # scalar smooth maneuver onset time [s]
    # Low-level arm IK state & action delay ring
    q_ik_ref: jax.Array         # (7,)
    dq_ik_filt: jax.Array       # (7,)
    ctrl_ring: jax.Array        # (3, 7)
    prev_action: jax.Array      # (7,)
    # Task-level target from virtual upper co-planner (updated after every hit)
    target_next_body_xy: jax.Array   # (2,)
    target_T: jax.Array              # scalar
    cmd_p_hit_body: jax.Array        # (3,)
    cmd_t_hit: jax.Array             # scalar
    cmd_n_body: jax.Array            # (3,)
    cmd_vz_arm: jax.Array            # scalar
    cmd_vout_body: jax.Array         # (3,) desired post-impact velocity in Hit-k base frame
    # Delayed 90 Hz ball observation
    ball_obs_ring: jax.Array    # (4, 7) [p_w(3), v_w(3), t_sample(1)]
    ball_obs_p: jax.Array       # (3,) latest 90Hz noisy world pos
    ball_obs_v: jax.Array       # (3,) latest 90Hz noisy world vel
    ball_obs_t: jax.Array       # scalar exact timestamp of delayed sample
    # Multi-bounce adaptation history (deployable! masked in RL-NoHist)
    bounce_hist: jax.Array      # (N_BOUNCE_HIST, BOUNCE_FEAT_DIM)
    # Tracking current bounce for post-impact departure & next-hit landing residual
    pending_dep_check: jax.Array     # bool: waiting 35ms after hit to measure departure vel
    hit_tick: jax.Array              # int32 control step of last hit
    hit_base_psi: jax.Array          # base yaw at Hit k
    hit_cmd_vout_body: jax.Array     # (3,) commanded departure vel at Hit k
    hit_target_xy: jax.Array         # (2,) commanded next-hit body xy at Hit k
    hit_target_T: jax.Array          # scalar commanded flight time at Hit k
    hit_action: jax.Array            # (7,) action applied at Hit k
    hit_dep_err: jax.Array           # (3,) measured departure error 35ms after Hit k
    # Episode bookkeeping
    step_idx: jax.Array         # int32 (200 Hz ticks)
    in_contact: jax.Array       # bool
    hit_count: jax.Array        # int32
    ep_return: jax.Array
    ep_land_err_sum: jax.Array
    ep_land_err_cnt: jax.Array
    rng: jax.Array


class Mobile7DoFRLenv:
    """Vectorized 7-DoF moving-base juggling MJX environment for RTX 4090 PPO."""

    def __init__(
        self,
        cfg: MobileJugglingConfig,
        *,
        mode: str = "hist",            # "hist" | "no_hist" | "no_dr"
        episode_s: float = 8.0,
        max_bias_deg: float = 3.2,
        enable_moving_base: bool = True,
        dr_scale: float = 1.0,
    ) -> None:
        assert mode in ("hist", "no_hist", "no_dr")
        self.cfg = cfg
        self.mode = mode
        self.max_steps = int(round(episode_s / cfg.arm.control_dt_s))
        self.max_bias_rad = math.radians(max_bias_deg)
        self.enable_moving_base = bool(enable_moving_base)
        self.dr_scale = 0.0 if mode == "no_dr" else float(dr_scale)
        self.use_history = mode != "no_hist"

        self.cpu_model, self.ids = build_mobile_7dof_model(cfg)
        self.mjx_model = mjx.put_model(self.cpu_model, impl="jax")
        self.mjx_template = mjx.make_data(self.cpu_model, impl="jax")

        self.chain = extract_right_arm_chain_params(self.cpu_model, self.ids)
        self.q_prep = jnp.asarray(cfg.arm.right_prepare_rad, dtype=jnp.float32)
        self.vmax = jnp.deg2rad(jnp.asarray(cfg.arm.vmax_deg_s, dtype=jnp.float32))
        self.tau_pd = jnp.asarray(cfg.arm.pd_kd, dtype=jnp.float32) / jnp.asarray(cfg.arm.pd_kp, dtype=jnp.float32)
        self.qmin = jnp.asarray(self.ids["arm_qmin"], dtype=jnp.float32)
        self.qmax = jnp.asarray(self.ids["arm_qmax"], dtype=jnp.float32)
        self.fk_jax, self.ik_jax = make_jax_right_arm_ik(
            self.chain, np.asarray(cfg.arm.right_prepare_rad), np.deg2rad(cfg.arm.vmax_deg_s)
        )

        # Structured 7-D action scale: [dn_x, dn_y, dvz, dpx, dpy, dq_wrist5, dq_wrist6]
        # Maps unknown mounting bias (+/-3.2 deg), restitution, lag & sway cleanly through exact 7-DoF IK!
        self.act_scale = jnp.array([0.11, 0.11, 0.45, 0.040, 0.040, 0.08, 0.08], dtype=jnp.float32)

        self.base_q = jnp.asarray(self.ids["base_q"])
        self.base_dq = jnp.asarray(self.ids["base_dq"])
        self.base_act = jnp.asarray(self.ids["base_act"])
        self.arm_q = jnp.asarray(self.ids["arm_q"])
        self.arm_dq = jnp.asarray(self.ids["arm_dq"])
        self.arm_act = jnp.asarray(self.ids["arm_act"])
        self.ball_q = int(self.ids["ball_q"])
        self.ball_dq = int(self.ids["ball_dq"])
        self.ball_body = int(self.ids["ball_body"])
        self.ee_site = int(self.ids["ee_site"])
        self.racket_geom = int(self.ids["racket_geom"])
        self.q_geom_nom = jnp.asarray(self.ids["racket_geom_quat_nom"], dtype=jnp.float32)

        # Base nominal actuator gains for PD scale DR
        self.base_gainprm = self.mjx_model.actuator_gainprm
        self.base_biasprm = self.mjx_model.actuator_biasprm

    def _sample_dr(self, rng: jax.Array, dr_scale: jax.Array) -> EnvDRParams:
        k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(rng, 8)
        # Uniform disk sampling for unknown paddle mounting bias up to max_bias_rad
        r_u = jnp.sqrt(jax.random.uniform(k1, ())) * self.max_bias_rad * dr_scale
        ang = jax.random.uniform(k2, (), minval=0.0, maxval=2.0 * jnp.pi)
        mount_roll = r_u * jnp.cos(ang)
        mount_pitch = r_u * jnp.sin(ang)

        nom_damp = jnp.float32(self.cfg.ball.pair_solref_dampratio)
        dampratio = nom_damp + dr_scale * jax.random.uniform(k3, (), minval=-0.018, maxval=0.042)
        nom_mu = jnp.float32(self.cfg.ball.pair_friction[0])
        friction = nom_mu + dr_scale * jax.random.uniform(k4, (), minval=-0.06, maxval=0.10)
        pd_scale = 1.0 + dr_scale * jax.random.uniform(k5, (), minval=-0.12, maxval=0.12)
        lag_steps = jnp.where(
            dr_scale > 0.05,
            jax.random.randint(k6, (), 0, 3, dtype=jnp.int32),
            jnp.int32(1),
        )
        obs_bias = dr_scale * jax.random.uniform(k7, (3,), minval=-0.0025, maxval=0.0025)
        sway_scale = 1.0 + dr_scale * jax.random.uniform(k8, (), minval=-0.35, maxval=0.45)
        return EnvDRParams(
            mount_roll=mount_roll,
            mount_pitch=mount_pitch,
            dampratio=dampratio,
            friction=friction,
            pd_scale=pd_scale,
            lag_steps=lag_steps,
            obs_bias=obs_bias,
            sway_scale=sway_scale,
        )

    def _model_for_dr(self, dr: EnvDRParams):
        q_rot = _apply_bias_quat_jax(self.q_geom_nom, dr.mount_roll, dr.mount_pitch)
        geom_quat = self.mjx_model.geom_quat.at[self.racket_geom].set(q_rot)
        pair_solref = self.mjx_model.pair_solref.at[0, 1].set(dr.dampratio)
        pair_fric = self.mjx_model.pair_friction.at[0, 0].set(dr.friction).at[0, 1].set(dr.friction)
        # Scale RightArm-0..6 PD kp/kd mildly via actuator gainprm/biasprm
        gainprm = self.base_gainprm.at[self.arm_act, 0].set(self.base_gainprm[self.arm_act, 0] * dr.pd_scale)
        biasprm = self.base_biasprm.at[self.arm_act, 1].set(self.base_biasprm[self.arm_act, 1] * dr.pd_scale)
        biasprm = biasprm.at[self.arm_act, 2].set(self.base_biasprm[self.arm_act, 2] * dr.pd_scale)
        return self.mjx_model.replace(
            geom_quat=geom_quat,
            pair_solref=pair_solref,
            pair_friction=pair_fric,
            actuator_gainprm=gainprm,
            actuator_biasprm=biasprm,
        )

    def _maneuver_ref(
        self,
        t_q: jax.Array,
        man_amp: jax.Array,
        man_freq: jax.Array,
        man_phase: jax.Array,
        man_t0: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Smooth C1 polytope-safe reference twist (ref_vx, ref_vy, ref_wz) at time t_q."""
        tau = jnp.maximum(0.0, t_q - man_t0)
        env_ramp = jnp.clip(tau / 0.45, 0.0, 1.0)
        env = 0.5 * (1.0 - jnp.cos(jnp.pi * env_ramp))
        raw = man_amp * env * jnp.sin(man_freq * tau + man_phase)
        tot_w = (jnp.abs(raw[0]) + jnp.abs(raw[1])) / (math.sqrt(2.0) * self.cfg.base.wheel_radius_m) + self.cfg.base.yaw_wheel_gain * jnp.abs(raw[2])
        sc_w = jnp.where(tot_w > self.cfg.base.wheel_omega_safe_rad_s, self.cfg.base.wheel_omega_safe_rad_s / jnp.maximum(tot_w, 1e-6), 1.0)
        return raw[0] * sc_w, raw[1] * sc_w, raw[2] * sc_w

    def _compute_nominal_cmd(
        self,
        t_now: jax.Array,
        t_obs: jax.Array,
        obs_p_w: jax.Array,
        obs_v_w: jax.Array,
        bx: jax.Array,
        by: jax.Array,
        bpsi: jax.Array,
        bvx: jax.Array,
        bvy: jax.Array,
        bwz: jax.Array,
        man_amp: jax.Array,
        man_freq: jax.Array,
        man_phase: jax.Array,
        man_t0: jax.Array,
        target_next_body_xy: jax.Array,
        target_T: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Compute nominal physical HitCommand using multi-step FOPDT base rollout (mirrors upper co-planner)."""
        g = jnp.float32(self.cfg.ball.gravity_m_s2)
        e = jnp.float32(self.cfg.ball.restitution_mean)
        cd = jnp.float32(self.cfg.ball.drag_coeff_inv_m)
        at = jnp.float32(self.cfg.ball.tangential_transfer_alpha)
        z_h = jnp.float32(self.cfg.arm.nom_z_m)
        z_ball_c = z_h + jnp.float32(self.cfg.ball.radius_m + self.cfg.arm.racket_half_thickness_m)

        dz = jnp.maximum(0.0, obs_p_w[2] - z_ball_c)
        disc = jnp.maximum(0.0, obs_v_w[2] * obs_v_w[2] + 2.0 * g * dz)
        ttg_obs = jnp.clip((obs_v_w[2] + jnp.sqrt(disc)) / g, 0.0, 0.90)
        t_hit = t_obs + ttg_obs
        dt_to_hit = jnp.maximum(0.0, t_hit - t_now)
        spd = jnp.linalg.norm(obs_v_w)
        drag_xy = jnp.exp(-0.5 * cd * spd * ttg_obs)
        p_hit_w_xy = obs_p_w[:2] + obs_v_w[:2] * ttg_obs * drag_xy
        v_in_w = jnp.array([obs_v_w[0] * drag_xy, obs_v_w[1] * drag_xy, obs_v_w[2] - g * ttg_obs], dtype=jnp.float32)

        # 6-step FOPDT base rollout over arbitrary smooth maneuver segment (exact mirror of CEM-CoPlan)
        def _fopdt_rollout(t0_seg, x0, y0, psi0, vx0, vy0, wz0, dt_seg):
            dt_s = dt_seg / 6.0
            tx = jnp.float32(self.cfg.base.tc_vx_s)
            ty = jnp.float32(self.cfg.base.tc_vy_s)
            tw = jnp.float32(self.cfg.base.tc_wz_s)
            x, y, psi, vx, vy, wz = x0, y0, psi0, vx0, vy0, wz0
            for k in range(6):
                tk = t0_seg + (k + 0.5) * dt_s
                rvx, rvy, rwz = self._maneuver_ref(tk, man_amp, man_freq, man_phase, man_t0)
                ax = jnp.clip((rvx * self.cfg.base.gain_vx - vx) / tx, -self.cfg.base.a_brake_x_m_s2, self.cfg.base.a_acc_x_m_s2)
                ay = jnp.clip((rvy * self.cfg.base.gain_vy - vy) / ty, -self.cfg.base.a_brake_y_m_s2, self.cfg.base.a_acc_y_m_s2)
                az = jnp.clip((rwz * self.cfg.base.gain_wz - wz) / tw, -self.cfg.base.alpha_brake_rad_s2, self.cfg.base.alpha_acc_rad_s2)
                vx = vx + ax * dt_s
                vy = vy + ay * dt_s
                wz = wz + az * dt_s
                cm, sm = jnp.cos(psi + 0.5 * wz * dt_s), jnp.sin(psi + 0.5 * wz * dt_s)
                x = x + (cm * vx - sm * vy) * dt_s
                y = y + (sm * vx + cm * vy) * dt_s
                psi = psi + wz * dt_s
            return x, y, psi, vx, vy, wz

        bx_h, by_h, psi_h, bvx_h, bvy_h, bwz_h = _fopdt_rollout(t_now, bx, by, bpsi, bvx, bvy, bwz, dt_to_hit)
        ch, sh = jnp.cos(psi_h), jnp.sin(psi_h)
        dx_h = p_hit_w_xy[0] - bx_h
        dy_h = p_hit_w_xy[1] - by_h
        p_hit_body_xy = jnp.array([ch * dx_h + sh * dy_h, -sh * dx_h + ch * dy_h], dtype=jnp.float32)
        p_hit_body_clip = jnp.clip(
            p_hit_body_xy,
            jnp.array([self.cfg.arm.x_min_m, self.cfg.arm.y_min_m], dtype=jnp.float32),
            jnp.array([self.cfg.arm.x_max_m, self.cfg.arm.y_max_m], dtype=jnp.float32),
        )

        # Next-hit base pose at t_hit + target_T
        bx_n, by_n, psi_n, _, _, _ = _fopdt_rollout(t_hit, bx_h, by_h, psi_h, bvx_h, bvy_h, bwz_h, target_T)
        cn, sn = jnp.cos(psi_n), jnp.sin(psi_n)
        p_next_w_xy = jnp.array(
            [
                bx_n + cn * target_next_body_xy[0] - sn * target_next_body_xy[1],
                by_n + sn * target_next_body_xy[0] + cn * target_next_body_xy[1],
            ],
            dtype=jnp.float32,
        )

        # Desired drag-compensated world launch velocity
        vz0 = 0.5 * g * target_T
        vz_out = vz0 * (1.0 + 0.165 * cd * vz0 * target_T)
        dxy = p_next_w_xy - p_hit_w_xy
        v_avg = jnp.hypot(jnp.linalg.norm(dxy) / target_T, 0.55 * vz_out)
        d_out = jnp.exp(0.5 * cd * v_avg * target_T)
        v_out_w = jnp.array([dxy[0] / target_T * d_out, dxy[1] / target_T * d_out, vz_out], dtype=jnp.float32)

        # Base-velocity-coupled oblique inverse impact (2 fixed-point steps)
        vpb_bx = bvx_h - bwz_h * p_hit_body_clip[1]
        vpb_by = bvy_h + bwz_h * p_hit_body_clip[0]
        v_pad_base_w = jnp.array([ch * vpb_bx - sh * vpb_by, sh * vpb_bx + ch * vpb_by, 0.0], dtype=jnp.float32)
        dv = v_out_w - v_in_w
        n_w = dv / jnp.maximum(jnp.linalg.norm(dv), 1e-6)
        v_rel_in = v_in_w - v_pad_base_w
        for _ in range(2):
            vn = jnp.dot(v_rel_in, n_w)
            vt = v_rel_in - vn * n_w
            u = dv + at * vt
            n_w = u / jnp.maximum(jnp.linalg.norm(u), 1e-6)

        # Clamp tilt to max_tilt_deg
        max_t = jnp.float32(math.radians(self.cfg.arm.max_tilt_deg))
        tilt = jnp.arccos(jnp.clip(n_w[2], -1.0, 1.0))
        h_n = jnp.maximum(jnp.hypot(n_w[0], n_w[1]), 1e-6)
        n_clamped = jnp.array(
            [n_w[0] / h_n * jnp.sin(max_t), n_w[1] / h_n * jnp.sin(max_t), jnp.cos(max_t)],
            dtype=jnp.float32,
        )
        n_w = jnp.where(tilt > max_t, n_clamped, n_w)

        vr_n_req = (jnp.dot(v_out_w, n_w) + e * jnp.dot(v_in_w, n_w)) / (1.0 + e)
        vz_arm = jnp.clip((vr_n_req - jnp.dot(v_pad_base_w, n_w)) / jnp.maximum(n_w[2], 0.5), 0.0, self.cfg.arm.arm_vz_max_m_s)

        # Rotate n_w and v_out_w into Hit-k base frame
        n_body = jnp.array([ch * n_w[0] + sh * n_w[1], -sh * n_w[0] + ch * n_w[1], n_w[2]], dtype=jnp.float32)
        vout_body = jnp.array([ch * v_out_w[0] + sh * v_out_w[1], -sh * v_out_w[0] + ch * v_out_w[1], v_out_w[2]], dtype=jnp.float32)
        p_hit_body = jnp.array([p_hit_body_clip[0], p_hit_body_clip[1], z_h], dtype=jnp.float32)
        return p_hit_body, t_hit, n_body, vz_arm, vout_body

    def _compute_strike_setpoint(
        self, p_hit_body: jax.Array, t_hit: jax.Array, n_body: jax.Array, vz_arm: jax.Array, t_now: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        ttg = t_hit - t_now
        z_hit = p_hit_body[2]
        t_sweep = jnp.float32(0.065)
        t_prep = jnp.float32(0.165)
        z_ready = jnp.maximum(self.cfg.arm.z_min_m, z_hit - jnp.maximum(0.042, vz_arm * t_sweep + 0.012))
        z_sw = z_hit - vz_arm * t_sweep

        u_prep = jnp.clip((t_prep - ttg) / (t_prep - t_sweep), 0.0, 1.0)
        s_prep = 0.5 * (1.0 - jnp.cos(jnp.pi * u_prep))
        z_prep_val = z_ready + s_prep * (z_sw - z_ready)
        vz_prep_val = 0.5 * jnp.pi * jnp.sin(jnp.pi * u_prep) * (z_sw - z_ready) / (t_prep - t_sweep)

        u_ret = jnp.clip((-0.025 - ttg) / 0.090, 0.0, 1.0)
        z_ret_val = z_hit + (z_ready - z_hit) * u_ret

        in_sweep = (ttg >= -0.025) & (ttg <= t_sweep)
        in_prep = (ttg > t_sweep) & (ttg <= t_prep)
        in_ret = ttg < -0.025

        z_des = jnp.where(in_sweep, z_hit - vz_arm * ttg, jnp.where(in_prep, z_prep_val, jnp.where(in_ret, z_ret_val, z_ready)))
        vz_des = jnp.where(in_sweep, vz_arm, jnp.where(in_prep, vz_prep_val, 0.0))
        z_des = jnp.clip(z_des, self.cfg.arm.z_min_m, self.cfg.arm.z_max_m)
        p_des = jnp.array([p_hit_body[0], p_hit_body[1], z_des], dtype=jnp.float32)
        v_des = jnp.array([0.0, 0.0, vz_des], dtype=jnp.float32)
        return p_des, v_des, n_body

    def _build_obs(self, st: EnvState) -> Tuple[jax.Array, jax.Array]:
        q_arm = st.mjx_data.qpos[self.arm_q]
        dq_arm = st.mjx_data.qvel[self.arm_dq]
        c0, s0 = jnp.cos(st.base_psi), jnp.sin(st.base_psi)

        # Latest delayed 90 Hz ball position & velocity in current base frame
        dx = st.ball_obs_p[0] - st.base_x
        dy = st.ball_obs_p[1] - st.base_y
        bp_body = jnp.array(
            [c0 * dx + s0 * dy - self.cfg.arm.nom_x_m, -s0 * dx + c0 * dy - self.cfg.arm.nom_y_m, st.ball_obs_p[2] - self.cfg.arm.nom_z_m],
            dtype=jnp.float32,
        )
        bv_body = jnp.array(
            [c0 * st.ball_obs_v[0] + s0 * st.ball_obs_v[1], -s0 * st.ball_obs_v[0] + c0 * st.ball_obs_v[1], st.ball_obs_v[2]],
            dtype=jnp.float32,
        )

        t_now = st.step_idx.astype(jnp.float32) * jnp.float32(self.cfg.arm.control_dt_s)
        ttg = jnp.clip(st.cmd_t_hit - t_now, -0.1, 0.8)

        # Proprio + Task-level interface (47 dims)
        base_core = jnp.concatenate(
            [
                (q_arm - self.q_prep) / 0.5,                                              # 7
                dq_arm / 4.0,                                                             # 7
                (st.q_ik_ref - q_arm) / 0.25,                                             # 7
                st.prev_action,                                                           # 7
                bp_body / jnp.array([0.20, 0.15, 0.35], dtype=jnp.float32),               # 3
                bv_body / jnp.array([1.5, 1.5, 3.5], dtype=jnp.float32),                  # 3
                jnp.array([st.base_vx / 0.7, st.base_vy / 0.7, st.base_wz / 1.5]),        # 3
                jnp.array([
                    (st.cmd_p_hit_body[0] - self.cfg.arm.nom_x_m) / 0.15,
                    (st.cmd_p_hit_body[1] - self.cfg.arm.nom_y_m) / 0.12,
                    ttg / 0.5,
                    (st.target_next_body_xy[0] - self.cfg.arm.nom_x_m) / 0.15,
                    (st.target_next_body_xy[1] - self.cfg.arm.nom_y_m) / 0.12,
                    (st.target_T - 0.52) / 0.14,
                    st.cmd_n_body[0] / 0.15,
                    st.cmd_n_body[1] / 0.15,
                    st.cmd_vz_arm / 1.2,
                    jnp.minimum(st.hit_count.astype(jnp.float32), 5.0) / 5.0,
                ], dtype=jnp.float32),                                                    # 10
            ]
        )  # 47 dims

        # Multi-bounce adaptation history (42 dims; strictly zeroed in RL-NoHist!)
        hist_flat = st.bounce_hist.reshape(-1)
        if not self.use_history:
            hist_flat = jnp.zeros_like(hist_flat)

        actor_obs = jnp.concatenate([base_core, hist_flat])  # 47 + 42 = 89 dims

        # Privileged info for Asymmetric Critic ONLY (11 dims)
        true_bp = st.mjx_data.qpos[self.ball_q : self.ball_q + 3]
        true_bv = st.mjx_data.qvel[self.ball_dq : self.ball_dq + 3]
        priv = jnp.array(
            [
                st.dr.mount_roll / 0.06,
                st.dr.mount_pitch / 0.06,
                (st.dr.dampratio - 0.18) / 0.04,
                (st.dr.friction - 0.18) / 0.10,
                (st.dr.pd_scale - 1.0) / 0.15,
                st.dr.lag_steps.astype(jnp.float32) / 2.0,
                st.sway_ang[0] / 0.02,
                st.sway_ang[1] / 0.02,
                (true_bv[0] - st.ball_obs_v[0]) / 0.5,
                (true_bv[1] - st.ball_obs_v[1]) / 0.5,
                (true_bp[2] - st.ball_obs_p[2]) / 0.05,
            ],
            dtype=jnp.float32,
        )
        critic_obs = jnp.concatenate([actor_obs, priv])  # 100 dims
        return actor_obs, critic_obs

    def reset_one(self, rng: jax.Array, dr_scale: jax.Array, move_scale: jax.Array) -> Tuple[EnvState, jax.Array, jax.Array]:
        k_dr, k_ball, k_tgt, k_man, k_next = jax.random.split(rng, 5)
        dr = self._sample_dr(k_dr, dr_scale)

        # Spawn ball cleanly above right paddle with slight jitter
        xy_jit = jax.random.uniform(k_ball, (2,), minval=-0.035, maxval=0.035)
        z_jit = jax.random.uniform(k_ball, (), minval=1.36, maxval=1.46)
        b0_p = jnp.array([self.cfg.arm.nom_x_m + xy_jit[0], self.cfg.arm.nom_y_m + xy_jit[1], z_jit], dtype=jnp.float32)
        b0_v = jnp.zeros(3, dtype=jnp.float32)

        qpos = self.mjx_template.qpos.at[self.base_q].set(0.0)
        qpos = qpos.at[self.arm_q].set(self.q_prep)
        qpos = qpos.at[self.ball_q : self.ball_q + 3].set(b0_p)
        qpos = qpos.at[self.ball_q + 3 : self.ball_q + 7].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))
        qvel = jnp.zeros_like(self.mjx_template.qvel)
        ctrl = self.mjx_template.ctrl.at[self.base_act].set(0.0).at[self.arm_act].set(self.q_prep)
        m_env = self._model_for_dr(dr)
        d0 = mjx.forward(m_env, self.mjx_template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl))

        # Sample smooth episode-level agile moving-base maneuver (zero if static!)
        km1, km2, km3, km4 = jax.random.split(k_man, 4)
        mv_eff = jnp.where(jnp.bool_(self.enable_moving_base), move_scale, jnp.float32(0.0))
        man_amp = jnp.array(
            [
                jax.random.uniform(km1, (), minval=-0.46, maxval=0.46) * mv_eff,
                jax.random.uniform(km2, (), minval=-0.46, maxval=0.46) * mv_eff,
                jax.random.uniform(km3, (), minval=-1.05, maxval=1.05) * mv_eff,
            ],
            dtype=jnp.float32,
        )
        man_freq = jax.random.uniform(km4, (3,), minval=1.1, maxval=2.4)
        man_phase = jax.random.uniform(k_man, (3,), minval=0.0, maxval=2.0 * jnp.pi)
        man_t0 = jnp.float32(0.55)

        # Initial target near W2 center
        kt1, kt2 = jax.random.split(k_tgt)
        tgt_xy = jnp.array(
            [
                self.cfg.arm.nom_x_m + jax.random.uniform(kt1, (), minval=-0.05, maxval=0.05),
                self.cfg.arm.nom_y_m + jax.random.uniform(kt2, (), minval=-0.04, maxval=0.04),
            ],
            dtype=jnp.float32,
        )
        tgt_T = jnp.float32(self.cfg.ball.nom_flight_time_s)
        cmd_p, cmd_t, cmd_n, cmd_vz, cmd_vout = self._compute_nominal_cmd(
            jnp.float32(0.0), jnp.float32(0.0), b0_p, b0_v,
            jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0),
            jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0),
            man_amp, man_freq, man_phase, man_t0,
            tgt_xy, tgt_T,
        )

        ball_obs_ring = jnp.broadcast_to(jnp.concatenate([b0_p, b0_v, jnp.array([0.0], dtype=jnp.float32)]), (4, 7))
        ctrl_ring = jnp.broadcast_to(self.q_prep, (3, 7))
        st = EnvState(
            mjx_data=d0,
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
            q_ik_ref=self.q_prep,
            dq_ik_filt=jnp.zeros(7, dtype=jnp.float32),
            ctrl_ring=ctrl_ring,
            prev_action=jnp.zeros(7, dtype=jnp.float32),
            target_next_body_xy=tgt_xy,
            target_T=tgt_T,
            cmd_p_hit_body=cmd_p,
            cmd_t_hit=cmd_t,
            cmd_n_body=cmd_n,
            cmd_vz_arm=cmd_vz,
            cmd_vout_body=cmd_vout,
            ball_obs_ring=ball_obs_ring,
            ball_obs_p=b0_p,
            ball_obs_v=b0_v,
            ball_obs_t=jnp.float32(0.0),
            bounce_hist=jnp.zeros((N_BOUNCE_HIST, BOUNCE_FEAT_DIM), dtype=jnp.float32),
            pending_dep_check=jnp.bool_(False),
            hit_tick=jnp.int32(-100),
            hit_base_psi=jnp.float32(0.0),
            hit_cmd_vout_body=cmd_vout,
            hit_target_xy=tgt_xy,
            hit_target_T=tgt_T,
            hit_action=jnp.zeros(7, dtype=jnp.float32),
            hit_dep_err=jnp.zeros(3, dtype=jnp.float32),
            step_idx=jnp.int32(0),
            in_contact=jnp.bool_(False),
            hit_count=jnp.int32(0),
            ep_return=jnp.float32(0.0),
            ep_land_err_sum=jnp.float32(0.0),
            ep_land_err_cnt=jnp.float32(0.0),
            rng=k_next,
        )
        a_obs, c_obs = self._build_obs(st)
        return st, a_obs, c_obs

    def step_one(
        self,
        st: EnvState,
        action: jax.Array,
        dr_scale: jax.Array,
        move_scale: jax.Array,
    ) -> Tuple[EnvState, jax.Array, jax.Array, jax.Array, jax.Array, dict]:
        dt_ctrl = jnp.float32(self.cfg.arm.control_dt_s)  # 0.005 s (200 Hz)
        dt_sim = jnp.float32(self.cfg.ball.sim_dt_s)      # 0.001 s (1 kHz)
        t_now = st.step_idx.astype(jnp.float32) * dt_ctrl
        action = jnp.clip(action, -1.0, 1.0)

        rng, k_obs, k_man, k_tgt, k_rst = jax.random.split(st.rng, 5)

        # 1. Evaluate smooth continuous polytope-safe base reference at current step
        since_hit_ticks = st.step_idx - st.hit_tick
        ref_vx, ref_vy, ref_wz = self._maneuver_ref(t_now, st.man_amp, st.man_freq, st.man_phase, st.man_t0)

        # 2. Update nominal physical HitCommand from timestamped 90 Hz observation (freeze final 45ms before hit!)
        z_ball_c = jnp.float32(self.cfg.arm.nom_z_m + self.cfg.ball.radius_m + self.cfg.arm.racket_half_thickness_m)
        ttg_prev = st.cmd_t_hit - t_now
        can_replan = (
            (since_hit_ticks > 16)
            & ((ttg_prev > 0.045) | (ttg_prev < -0.04))
            & ((st.ball_obs_p[2] > z_ball_c + 0.03) | (st.ball_obs_v[2] < -0.1))
        )
        new_p, new_t, new_n, new_vz, new_vout = self._compute_nominal_cmd(
            t_now, st.ball_obs_t, st.ball_obs_p, st.ball_obs_v,
            st.base_x, st.base_y, st.base_psi, st.base_vx, st.base_vy, st.base_wz,
            st.man_amp, st.man_freq, st.man_phase, st.man_t0,
            st.target_next_body_xy, st.target_T,
        )
        cmd_p = jnp.where(can_replan, new_p, st.cmd_p_hit_body)
        cmd_t = jnp.where(can_replan, new_t, st.cmd_t_hit)
        cmd_n = jnp.where(can_replan, new_n, st.cmd_n_body)
        cmd_vz = jnp.where(can_replan, new_vz, st.cmd_vz_arm)
        cmd_vout = jnp.where(can_replan, new_vout, st.cmd_vout_body)

        # 3. Apply smooth, zero-derivative-kick structured strike-space + wrist-servo RL residual!
        #    Strike-space residuals a[0:5] = [dn_x, dn_y, dvz, dpx, dpy] use 60 ms smoothing (alpha=0.08)
        #    and freeze during the final 45 ms pre-impact (matching nominal HitCommand -> zero tau_pd kick!).
        #    Wrist residuals a[5:7] = [dq5, dq6] use 14 ms smoothing (alpha=0.35) added AFTER q_ik_lead.
        alpha_vec = jnp.array([0.08, 0.08, 0.08, 0.08, 0.08, 0.35, 0.35], dtype=jnp.float32)
        act_cand = (1.0 - alpha_vec) * st.prev_action + alpha_vec * action
        # Freeze strike-space channels [0:5] in the final 45 ms before contact to prevent IK velocity chatter
        freeze_strike = (ttg_prev <= 0.045) & (ttg_prev >= -0.040)
        act_filt = jnp.where(
            freeze_strike,
            jnp.concatenate([st.prev_action[:5], act_cand[5:]], axis=0),
            act_cand,
        )
        eff_a = self.act_scale * act_filt
        cmd_p_mod = jnp.array(
            [
                jnp.clip(cmd_p[0] + eff_a[3], self.cfg.arm.x_min_m, self.cfg.arm.x_max_m),
                jnp.clip(cmd_p[1] + eff_a[4], self.cfg.arm.y_min_m, self.cfg.arm.y_max_m),
                cmd_p[2],
            ],
            dtype=jnp.float32,
        )
        n_raw = jnp.array([cmd_n[0] + eff_a[0], cmd_n[1] + eff_a[1], cmd_n[2]], dtype=jnp.float32)
        n_mod = n_raw / jnp.maximum(jnp.linalg.norm(n_raw), 1e-6)
        # Safety cap modified tilt <= 12 deg
        max_mod_t = jnp.float32(math.radians(12.0))
        t_mod = jnp.arccos(jnp.clip(n_mod[2], -1.0, 1.0))
        h_mod = jnp.maximum(jnp.hypot(n_mod[0], n_mod[1]), 1e-6)
        n_mod = jnp.where(
            t_mod > max_mod_t,
            jnp.array([n_mod[0] / h_mod * jnp.sin(max_mod_t), n_mod[1] / h_mod * jnp.sin(max_mod_t), jnp.cos(max_mod_t)], dtype=jnp.float32),
            n_mod,
        )
        vz_mod = jnp.clip(cmd_vz + eff_a[2], 0.0, self.cfg.arm.arm_vz_max_m_s)

        p_des, v_des, n_des = self._compute_strike_setpoint(cmd_p_mod, cmd_t, n_mod, vz_mod, t_now)
        q_ik_next = self.ik_jax(st.q_ik_ref, p_des, n_des, v_des, self.cfg.arm.control_dt_s)
        dq_dot = (q_ik_next - st.q_ik_ref) / dt_ctrl
        dq_filt = 0.65 * st.dq_ik_filt + 0.35 * dq_dot
        q_ik_lead = jnp.clip(q_ik_next + self.tau_pd * dq_filt, self.qmin, self.qmax)

        wrist_res = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, eff_a[5], eff_a[6]], dtype=jnp.float32)
        q_cmd = jnp.clip(q_ik_lead + wrist_res, self.qmin, self.qmax)
        ctrl_ring = jnp.concatenate([st.ctrl_ring[1:], q_cmd[None, :]], axis=0)
        q_exec = ctrl_ring[2 - st.dr.lag_steps]

        # 4. Step 1 kHz physics (5 microsteps) with FOPDT base, calibrated chassis sway, and air drag!
        m_env = self._model_for_dr(st.dr)
        wn = jnp.float32(2.0 * math.pi * self.cfg.dist.sway_freq_hz)
        zeta = jnp.float32(self.cfg.dist.sway_damping_ratio)
        cd = jnp.float32(self.cfg.ball.drag_coeff_inv_m)
        m_ball = jnp.float32(self.cfg.ball.mass_kg)
        rad_per_mps2 = jnp.float32(math.radians(self.cfg.dist.sway_gain_deg_per_mps2))
        rad_per_rps2 = jnp.float32(math.radians(self.cfg.dist.sway_gain_deg_per_radps2))

        def _microstep(carry, _):
            d_c, bx, by, bpsi, bvx, bvy, bwz, sw_a, sw_v, hit_now = carry
            ax = jnp.clip((ref_vx * self.cfg.base.gain_vx - bvx) / self.cfg.base.tc_vx_s, -self.cfg.base.a_brake_x_m_s2, self.cfg.base.a_acc_x_m_s2)
            ay = jnp.clip((ref_vy * self.cfg.base.gain_vy - bvy) / self.cfg.base.tc_vy_s, -self.cfg.base.a_brake_y_m_s2, self.cfg.base.a_acc_y_m_s2)
            az = jnp.clip((ref_wz * self.cfg.base.gain_wz - bwz) / self.cfg.base.tc_wz_s, -self.cfg.base.alpha_brake_rad_s2, self.cfg.base.alpha_acc_rad_s2)
            bvx = bvx + ax * dt_sim
            bvy = bvy + ay * dt_sim
            bwz = bwz + az * dt_sim
            c_p, s_p = jnp.cos(bpsi), jnp.sin(bpsi)
            bx = bx + (c_p * bvx - s_p * bvy) * dt_sim
            by = by + (s_p * bvx + c_p * bvy) * dt_sim
            bpsi = bpsi + bwz * dt_sim

            exc = st.dr.sway_scale * jnp.array(
                [rad_per_mps2 * ay + 0.75 * rad_per_rps2 * az, -rad_per_mps2 * ax + 0.75 * rad_per_rps2 * az],
                dtype=jnp.float32,
            )
            sw_acc = (wn * wn) * (exc - sw_a) - 2.0 * zeta * wn * sw_v
            sw_v = sw_v + sw_acc * dt_sim
            sw_a = jnp.clip(sw_a + sw_v * dt_sim, -0.06, 0.06)

            vx_w = c_p * bvx - s_p * bvy
            vy_w = s_p * bvx + c_p * bvy
            # Exact PD servo velocity lead (cancels 31ms/30ms MuJoCo position-servo lag -> <0.5mm tracking!)
            base_ctrl = jnp.array(
                [bx + 0.03125 * vx_w, by + 0.03125 * vy_w, sw_a[0] + 0.03 * sw_v[0], sw_a[1] + 0.03 * sw_v[1], bpsi + 0.03 * bwz],
                dtype=jnp.float32,
            )
            ctrl_full = d_c.ctrl.at[self.base_act].set(base_ctrl).at[self.arm_act].set(q_exec)
            bv_c = d_c.qvel[self.ball_dq : self.ball_dq + 3]
            drag_f = -m_ball * cd * jnp.linalg.norm(bv_c) * bv_c
            xfrc = d_c.xfrc_applied.at[self.ball_body, :3].set(drag_f)
            d_next = mjx.step(m_env, d_c.replace(ctrl=ctrl_full, xfrc_applied=xfrc))
            # Detect ball-paddle contact via exact MJX contact distance
            con_dist = d_next.contact.dist[0]
            is_con = con_dist < 1e-4
            return (d_next, bx, by, bpsi, bvx, bvy, bwz, sw_a, sw_v, hit_now | is_con), None

        init_carry = (st.mjx_data, st.base_x, st.base_y, st.base_psi, st.base_vx, st.base_vy, st.base_wz, st.sway_ang, st.sway_vel, jnp.bool_(False))
        (d_next, bx, by, bpsi, bvx, bvy, bwz, sw_a, sw_v, con_any), _ = jax.lax.scan(_microstep, init_carry, None, length=5)

        # 5. Update 90 Hz delayed noisy ball observation WITH EXACT SAMPLE TIMESTAMP (zero sawtooth!)
        true_bp = d_next.qpos[self.ball_q : self.ball_q + 3]
        true_bv = d_next.qvel[self.ball_dq : self.ball_dq + 3]
        kn1, kn2 = jax.random.split(k_obs)
        p_noisy = true_bp + st.dr.obs_bias + jax.random.normal(kn1, (3,)) * jnp.float32(self.cfg.dist.obs_pos_noise_std_m) * dr_scale
        v_noisy = true_bv + jax.random.normal(kn2, (3,)) * jnp.float32(0.03) * dr_scale
        t_sample = (st.step_idx + jnp.int32(1)).astype(jnp.float32) * dt_ctrl
        sample_vec = jnp.concatenate([p_noisy, v_noisy, jnp.array([t_sample], dtype=jnp.float32)])
        obs_ring = jnp.concatenate([st.ball_obs_ring[1:], sample_vec[None, :]], axis=0)
        # 2-tick (10 ms) mean observation delay; refresh on even ticks (~100 Hz)
        refresh = (st.step_idx % 2) == 0
        obs_delayed = obs_ring[1]
        ball_obs_p = jnp.where(refresh, obs_delayed[:3], st.ball_obs_p)
        ball_obs_v = jnp.where(refresh, obs_delayed[3:6], st.ball_obs_v)
        ball_obs_t = jnp.where(refresh, obs_delayed[6], st.ball_obs_t)

        # 6. Contact event handling, dense departure/landing rewards, and Adaptation History update!
        new_hit = con_any & (~st.in_contact) & (since_hit_ticks > 30)
        c_now, s_now = jnp.cos(bpsi), jnp.sin(bpsi)
        b_rel_xy = jnp.array([c_now * (true_bp[0] - bx) + s_now * (true_bp[1] - by), -s_now * (true_bp[0] - bx) + c_now * (true_bp[1] - by)], dtype=jnp.float32)

        # Measure landing error against previous bounce's commanded target!
        has_prev_hit = st.hit_count >= 1
        land_err_xy = b_rel_xy - st.hit_target_xy
        land_err_norm = jnp.linalg.norm(land_err_xy)
        dt_flight = since_hit_ticks.astype(jnp.float32) * dt_ctrl
        dt_err = dt_flight - st.hit_target_T

        # Paddle center eccentricity at impact
        ee_p = d_next.site_xpos[self.ee_site]
        ecc = jnp.linalg.norm(true_bp[:2] - ee_p[:2])

        # Landing reward: strictly positive, proportional to flight duration, and gated on commanded target_T
        # (zero suicide trap AND zero low-bounce reward-hacking!)
        dt_abs = jnp.abs(dt_err)
        time_gate = jnp.exp(-jnp.square(dt_abs / 0.070))
        t_norm = jnp.clip(dt_flight / 0.52, 0.0, 1.25)
        r_land = jnp.where(
            new_hit & has_prev_hit,
            t_norm * time_gate * (
                12.0 * jnp.exp(-jnp.square(land_err_norm / 0.055))
                + 3.0 * jnp.exp(-jnp.square(ecc / 0.035))
            )
            + 3.0 * time_gate,
            0.0,
        )
        # First hit credit (centered clean strike)
        r_first = jnp.where(new_hit & (~has_prev_hit), 3.0 * jnp.exp(-jnp.square(ecc / 0.035)), 0.0)

        # Update bounce history ring when a new hit lands (completing previous bounce's landing residual!)
        obs_b_rel_xy = jnp.array(
            [c_now * (ball_obs_p[0] - bx) + s_now * (ball_obs_p[1] - by), -s_now * (ball_obs_p[0] - bx) + c_now * (ball_obs_p[1] - by)],
            dtype=jnp.float32,
        )
        obs_land_err = jnp.clip(obs_b_rel_xy - st.hit_target_xy, -0.25, 0.25)
        obs_dt_err = jnp.clip(dt_flight - st.hit_target_T, -0.25, 0.25)
        new_hist_row = jnp.concatenate(
            [
                jnp.clip(st.hit_dep_err, -1.5, 1.5) / 0.5,        # 3
                obs_land_err / 0.10,                               # 2
                jnp.array([obs_dt_err / 0.10], dtype=jnp.float32), # 1
                st.hit_action,                                     # 7
                jnp.array([1.0], dtype=jnp.float32),               # 1
            ]
        )  # 14 dims
        # Complete latest bounce history row IN-PLACE when Hit k+1 lands (no duplicate dep-only rows!)
        bounce_hist = jnp.where(
            new_hit & has_prev_hit,
            st.bounce_hist.at[-1].set(new_hist_row),
            st.bounce_hist,
        )

        # Departure velocity check 35 ms (7 ticks) after impact with exact gravity compensation (+g * dt_dep)!
        do_dep_check = st.pending_dep_check & ((st.step_idx - st.hit_tick) >= 7)
        dt_dep = (st.step_idx - st.hit_tick).astype(jnp.float32) * dt_ctrl
        g_comp_z = jnp.float32(self.cfg.ball.gravity_m_s2) * dt_dep
        c_h, s_h = jnp.cos(st.hit_base_psi), jnp.sin(st.hit_base_psi)
        true_vout_body = jnp.array([c_h * true_bv[0] + s_h * true_bv[1], -s_h * true_bv[0] + c_h * true_bv[1], true_bv[2] + g_comp_z], dtype=jnp.float32)
        obs_vout_body = jnp.array([c_h * ball_obs_v[0] + s_h * ball_obs_v[1], -s_h * ball_obs_v[0] + c_h * ball_obs_v[1], ball_obs_v[2] + g_comp_z], dtype=jnp.float32)
        dep_err_true = true_vout_body - st.hit_cmd_vout_body
        dep_err_obs = obs_vout_body - st.hit_cmd_vout_body
        xy_dep_err = jnp.linalg.norm(dep_err_true[:2])
        vz_dep_err = jnp.abs(dep_err_true[2])
        vz_gate = jnp.exp(-jnp.square(vz_dep_err / 0.30))
        r_dep = jnp.where(
            do_dep_check,
            8.0 * jnp.exp(-jnp.square(xy_dep_err / 0.22)) * vz_gate
            + 4.0 * vz_gate,
            0.0,
        )
        # Shift history ring and push immediate departure residual 35ms after Hit k (adaptation starts immediately!)
        hit_dep_err = jnp.where(do_dep_check, dep_err_obs, jnp.where(new_hit, jnp.zeros(3, dtype=jnp.float32), st.hit_dep_err))
        dep_only_row = jnp.concatenate(
            [
                jnp.clip(dep_err_obs, -1.5, 1.5) / 0.5,
                jnp.zeros(3, dtype=jnp.float32),
                st.hit_action,
                jnp.array([0.5], dtype=jnp.float32),
            ]
        )
        bounce_hist = jnp.where(
            do_dep_check,
            jnp.concatenate([bounce_hist[1:], dep_only_row[None, :]], axis=0),
            bounce_hist,
        )

        # Sample a fresh task-level target for the NEXT bounce on every hit!
        kt1, kt2, kt3 = jax.random.split(k_tgt, 3)
        # Cover realistic W2 interior targets + flight time range [0.46, 0.62] s
        next_tgt_xy = jnp.array(
            [
                self.cfg.arm.nom_x_m + jax.random.uniform(kt1, (), minval=-0.065, maxval=0.065),
                self.cfg.arm.nom_y_m + jax.random.uniform(kt2, (), minval=-0.055, maxval=0.055),
            ],
            dtype=jnp.float32,
        )
        next_tgt_T = jax.random.uniform(kt3, (), minval=0.46, maxval=0.62)
        target_next_body_xy = jnp.where(new_hit, next_tgt_xy, st.target_next_body_xy)
        target_T = jnp.where(new_hit, next_tgt_T, st.target_T)

        # Snapshot hit context for pending departure/landing audit
        hit_tick = jnp.where(new_hit, st.step_idx, st.hit_tick)
        hit_base_psi = jnp.where(new_hit, bpsi, st.hit_base_psi)
        hit_cmd_vout_body = jnp.where(new_hit, cmd_vout, st.hit_cmd_vout_body)
        hit_target_xy = jnp.where(new_hit, st.target_next_body_xy, st.hit_target_xy)
        hit_target_T = jnp.where(new_hit, st.target_T, st.hit_target_T)
        hit_action = jnp.where(new_hit, act_filt, st.hit_action)
        pending_dep = jnp.where(new_hit, jnp.bool_(True), jnp.where(do_dep_check, jnp.bool_(False), st.pending_dep_check))
        hit_count = st.hit_count + new_hit.astype(jnp.int32)

        # 7. Termination & total step reward
        out_of_ws = (
            (true_bp[2] < 0.78)
            | (true_bp[2] > 2.10)
            | (b_rel_xy[0] < self.cfg.arm.x_min_m - 0.05)
            | (b_rel_xy[0] > self.cfg.arm.x_max_m + 0.05)
            | (b_rel_xy[1] < self.cfg.arm.y_min_m - 0.05)
            | (b_rel_xy[1] > self.cfg.arm.y_max_m + 0.05)
        )
        step_next = st.step_idx + jnp.int32(1)
        time_up = step_next >= self.max_steps
        done = out_of_ws | time_up

        r_smooth = -0.004 * jnp.sum(jnp.square(action)) - 0.025 * jnp.sum(jnp.square(action - st.prev_action))
        r_alive = jnp.where(out_of_ws, -20.0, 0.06)
        reward = r_alive + r_first + r_land + r_dep + r_smooth

        ep_return = st.ep_return + reward
        ep_land_err_sum = st.ep_land_err_sum + jnp.where(new_hit & has_prev_hit, land_err_norm, 0.0)
        ep_land_err_cnt = st.ep_land_err_cnt + (new_hit & has_prev_hit).astype(jnp.float32)

        info = {
            "done": done,
            "survived": time_up & (~out_of_ws),
            "ep_return": ep_return,
            "ep_hits": hit_count.astype(jnp.float32),
            "ep_land_err_mean": ep_land_err_sum / jnp.maximum(ep_land_err_cnt, 1.0),
            "ep_land_err_valid": (ep_land_err_cnt > 0.5).astype(jnp.float32),
        }

        next_st = EnvState(
            mjx_data=d_next,
            dr=st.dr,
            base_x=bx,
            base_y=by,
            base_psi=bpsi,
            base_vx=bvx,
            base_vy=bvy,
            base_wz=bwz,
            sway_ang=sw_a,
            sway_vel=sw_v,
            man_amp=st.man_amp,
            man_freq=st.man_freq,
            man_phase=st.man_phase,
            man_t0=st.man_t0,
            q_ik_ref=q_ik_next,
            dq_ik_filt=dq_filt,
            ctrl_ring=ctrl_ring,
            prev_action=act_filt,
            target_next_body_xy=target_next_body_xy,
            target_T=target_T,
            cmd_p_hit_body=cmd_p,
            cmd_t_hit=cmd_t,
            cmd_n_body=cmd_n,
            cmd_vz_arm=cmd_vz,
            cmd_vout_body=cmd_vout,
            ball_obs_ring=obs_ring,
            ball_obs_p=ball_obs_p,
            ball_obs_v=ball_obs_v,
            ball_obs_t=ball_obs_t,
            bounce_hist=bounce_hist,
            pending_dep_check=pending_dep,
            hit_tick=hit_tick,
            hit_base_psi=hit_base_psi,
            hit_cmd_vout_body=hit_cmd_vout_body,
            hit_target_xy=hit_target_xy,
            hit_target_T=hit_target_T,
            hit_action=hit_action,
            hit_dep_err=hit_dep_err,
            step_idx=step_next,
            in_contact=con_any,
            hit_count=hit_count,
            ep_return=ep_return,
            ep_land_err_sum=ep_land_err_sum,
            ep_land_err_cnt=ep_land_err_cnt,
            rng=rng,
        )

        # Auto-reset on episode termination
        rst_st, rst_a, rst_c = self.reset_one(k_rst, dr_scale, move_scale)
        final_st = jax.tree_util.tree_map(lambda a, b: jnp.where(done, a, b), rst_st, next_st)
        cur_a, cur_c = self._build_obs(next_st)
        final_a = jnp.where(done, rst_a, cur_a)
        final_c = jnp.where(done, rst_c, cur_c)
        return final_st, final_a, final_c, reward, done, info
