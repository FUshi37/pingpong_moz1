"""Pure-NumPy deployable 200 Hz 7-DoF Residual DR-RL low-level controller.

Loads `.pkl` checkpoints exported by `train_rl_low_level.py` (for `RL-Hist`, `RL-NoHist`,
and `RL-NoDR`) with ZERO JAX dependency at evaluation time, wraps `IKLowLevelController`
as the nominal physical prior, maintains the exact deployable 3-bounce departure/landing
adaptation history buffer, and outputs bounded 7-DoF joint targets `q_cmd`.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Optional

import mujoco as mj
import numpy as np

from .config import MobileJugglingConfig
from .low_level_ik import HitCommand, IKLowLevelController
from .coplanner import BaseState, solve_ballistic_launch_vel

N_BOUNCE_HIST = 3
BOUNCE_FEAT_DIM = 14
ACTOR_OBS_DIM = 89
ACT_FILTER_ALPHA = 0.35  # 14 ms low-pass smoothing at 200 Hz (matches rl_low_level_env.py)


class DeployableRL7DoFController:
    """200 Hz 7-DoF Residual DR-RL controller with exact multi-bounce adaptation buffer."""

    def __init__(
        self,
        checkpoint_path: Path,
        model: mj.MjModel,
        ids: dict,
        cfg: MobileJugglingConfig,
        *,
        name: Optional[str] = None,
    ) -> None:
        with open(checkpoint_path, "rb") as f:
            payload = pickle.load(f)
        self.meta = dict(payload["meta"])
        pi = payload["params"]["pi"]
        self.w1 = np.asarray(pi["l1"]["w"], dtype=np.float32)
        self.b1 = np.asarray(pi["l1"]["b"], dtype=np.float32)
        self.w2 = np.asarray(pi["l2"]["w"], dtype=np.float32)
        self.b2 = np.asarray(pi["l2"]["b"], dtype=np.float32)
        self.w_out = np.asarray(pi["out"]["w"], dtype=np.float32)
        self.b_out = np.asarray(pi["out"]["b"], dtype=np.float32)

        self.mode = str(self.meta.get("mode", "hist"))
        self.use_history = self.mode != "no_hist"
        self.act_scale = np.asarray(self.meta["act_scale"], dtype=np.float64)
        self.name = name or {
            "hist": "RL-Hist",
            "no_hist": "RL-NoHist",
            "no_dr": "RL-NoDR",
        }.get(self.mode, f"RL-{self.mode}")

        self.cfg = cfg
        self.ik = IKLowLevelController(model, ids, cfg.arm)
        self.q_prep = np.asarray(cfg.arm.right_prepare_rad, dtype=np.float64)
        self.qmin = np.asarray(ids["arm_qmin"], dtype=np.float64)
        self.qmax = np.asarray(ids["arm_qmax"], dtype=np.float64)
        self.reset()

    def reset(self, q_init: Optional[np.ndarray] = None) -> None:
        self.ik.reset(q_init)
        self.act_filt = np.zeros(7, dtype=np.float64)
        self.bounce_hist = np.zeros((N_BOUNCE_HIST, BOUNCE_FEAT_DIM), dtype=np.float32)
        self.pending_dep_check = False
        self.hit_tick = -100
        self.hit_count = 0
        self.hit_base_psi = 0.0
        self.hit_cmd_vout_body = np.zeros(3, dtype=np.float64)
        self.hit_target_xy = np.array([self.cfg.arm.nom_x_m, self.cfg.arm.nom_y_m], dtype=np.float64)
        self.hit_target_T = float(self.cfg.ball.nom_flight_time_s)
        self.hit_action = np.zeros(7, dtype=np.float64)
        self.hit_dep_err = np.zeros(3, dtype=np.float64)

    def _infer_actor_mean(self, obs: np.ndarray) -> np.ndarray:
        x = np.tanh(obs.astype(np.float32) @ self.w1 + self.b1)
        x = np.tanh(x @ self.w2 + self.b2)
        out = x @ self.w_out + self.b_out
        return np.clip(out.astype(np.float64), -1.0, 1.0)

    def build_obs(
        self,
        *,
        q_arm: np.ndarray,
        dq_arm: np.ndarray,
        base: BaseState,
        obs_ball_p: np.ndarray,
        obs_ball_v: np.ndarray,
        cmd: HitCommand,
        t_now: float,
    ) -> np.ndarray:
        c0, s0 = math.cos(base.psi), math.sin(base.psi)
        dx = float(obs_ball_p[0]) - base.x
        dy = float(obs_ball_p[1]) - base.y
        bp_body = np.array(
            [
                c0 * dx + s0 * dy - self.cfg.arm.nom_x_m,
                -s0 * dx + c0 * dy - self.cfg.arm.nom_y_m,
                float(obs_ball_p[2]) - self.cfg.arm.nom_z_m,
            ],
            dtype=np.float32,
        )
        bv_body = np.array(
            [
                c0 * float(obs_ball_v[0]) + s0 * float(obs_ball_v[1]),
                -s0 * float(obs_ball_v[0]) + c0 * float(obs_ball_v[1]),
                float(obs_ball_v[2]),
            ],
            dtype=np.float32,
        )
        ttg = float(np.clip(cmd.t_hit - t_now, -0.1, 0.8))

        base_core = np.concatenate(
            [
                ((q_arm - self.q_prep) / 0.5).astype(np.float32),
                (dq_arm / 4.0).astype(np.float32),
                ((self.ik.q_ref - q_arm) / 0.25).astype(np.float32),
                self.act_filt.astype(np.float32),
                bp_body / np.array([0.20, 0.15, 0.35], dtype=np.float32),
                bv_body / np.array([1.5, 1.5, 3.5], dtype=np.float32),
                np.array([base.vx / 0.7, base.vy / 0.7, base.wz / 1.5], dtype=np.float32),
                np.array(
                    [
                        (float(cmd.p_hit_body[0]) - self.cfg.arm.nom_x_m) / 0.15,
                        (float(cmd.p_hit_body[1]) - self.cfg.arm.nom_y_m) / 0.12,
                        ttg / 0.5,
                        (float(cmd.p_next_body_xy[0]) - self.cfg.arm.nom_x_m) / 0.15,
                        (float(cmd.p_next_body_xy[1]) - self.cfg.arm.nom_y_m) / 0.12,
                        (float(cmd.target_flight_time_s) - 0.52) / 0.14,
                        float(cmd.n_nom_body[0]) / 0.15,
                        float(cmd.n_nom_body[1]) / 0.15,
                        float(cmd.vz_nom_arm) / 1.2,
                        min(float(self.hit_count), 5.0) / 5.0,
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        hist_flat = self.bounce_hist.reshape(-1) if self.use_history else np.zeros(N_BOUNCE_HIST * BOUNCE_FEAT_DIM, dtype=np.float32)
        return np.concatenate([base_core, hist_flat])

    def notify_contact(
        self,
        *,
        step_idx: int,
        base: BaseState,
        obs_ball_p: np.ndarray,
        cmd: HitCommand,
    ) -> None:
        """Update deployable adaptation buffer when a new ball-paddle impact occurs."""
        dt_ctrl = self.cfg.arm.control_dt_s
        since_hit = step_idx - self.hit_tick
        if since_hit <= 30:
            return
        if self.hit_count >= 1:
            # Complete previous bounce row IN-PLACE (matches rl_low_level_env.py!)
            c0, s0 = math.cos(base.psi), math.sin(base.psi)
            obs_b_rel_xy = np.array(
                [
                    c0 * (float(obs_ball_p[0]) - base.x) + s0 * (float(obs_ball_p[1]) - base.y),
                    -s0 * (float(obs_ball_p[0]) - base.x) + c0 * (float(obs_ball_p[1]) - base.y),
                ],
                dtype=np.float64,
            )
            obs_land_err = np.clip(obs_b_rel_xy - self.hit_target_xy, -0.25, 0.25)
            dt_flight = since_hit * dt_ctrl
            obs_dt_err = float(np.clip(dt_flight - self.hit_target_T, -0.25, 0.25))
            full_row = np.concatenate(
                [
                    (np.clip(self.hit_dep_err, -1.5, 1.5) / 0.5).astype(np.float32),
                    (obs_land_err / 0.10).astype(np.float32),
                    np.array([obs_dt_err / 0.10], dtype=np.float32),
                    self.hit_action.astype(np.float32),
                    np.array([1.0], dtype=np.float32),
                ]
            )
            self.bounce_hist[-1] = full_row

        # Snapshot desired launch velocity in Hit-k base frame for departure residual check
        p_hit_w_xy = base.body_to_world_xy(cmd.p_hit_body[:2])
        v_out_w = solve_ballistic_launch_vel(
            p_hit_w_xy, cmd.p_next_world_xy, cmd.target_flight_time_s, self.cfg.ball
        )
        ch, sh = math.cos(base.psi), math.sin(base.psi)
        self.hit_cmd_vout_body = np.array(
            [ch * v_out_w[0] + sh * v_out_w[1], -sh * v_out_w[0] + ch * v_out_w[1], v_out_w[2]],
            dtype=np.float64,
        )
        self.hit_tick = step_idx
        self.hit_base_psi = base.psi
        self.hit_target_xy = np.asarray(cmd.p_next_body_xy, dtype=np.float64).copy()
        self.hit_target_T = float(cmd.target_flight_time_s)
        self.hit_action = self.act_filt.copy()
        self.hit_dep_err = np.zeros(3, dtype=np.float64)
        self.pending_dep_check = True
        self.hit_count += 1

    def update_post_impact_departure(self, *, step_idx: int, obs_ball_v: np.ndarray) -> None:
        """35 ms after impact, record gravity-compensated departure velocity residual into latest history slot."""
        if self.pending_dep_check and (step_idx - self.hit_tick) >= 7:
            dt_dep = (step_idx - self.hit_tick) * self.cfg.arm.control_dt_s
            g_comp_z = self.cfg.ball.gravity_m_s2 * dt_dep
            ch, sh = math.cos(self.hit_base_psi), math.sin(self.hit_base_psi)
            obs_vout_body = np.array(
                [
                    ch * float(obs_ball_v[0]) + sh * float(obs_ball_v[1]),
                    -sh * float(obs_ball_v[0]) + ch * float(obs_ball_v[1]),
                    float(obs_ball_v[2]) + g_comp_z,
                ],
                dtype=np.float64,
            )
            self.hit_dep_err = obs_vout_body - self.hit_cmd_vout_body
            dep_row = np.concatenate(
                [
                    (np.clip(self.hit_dep_err, -1.5, 1.5) / 0.5).astype(np.float32),
                    np.zeros(3, dtype=np.float32),
                    self.hit_action.astype(np.float32),
                    np.array([0.5], dtype=np.float32),
                ]
            )
            self.bounce_hist = np.vstack([self.bounce_hist[1:], dep_row[None, :]])
            self.pending_dep_check = False

    def step(
        self,
        *,
        step_idx: int,
        q_arm_meas: np.ndarray,
        dq_arm_meas: np.ndarray,
        base: BaseState,
        obs_ball_p: np.ndarray,
        obs_ball_v: np.ndarray,
        cmd: HitCommand,
        t_now: float,
    ) -> np.ndarray:
        """Compute 200 Hz 7-DoF joint target `q_ik_lead + act_scale * act_filt`."""
        self.update_post_impact_departure(step_idx=step_idx, obs_ball_v=obs_ball_v)
        # Note: build_obs uses pre-step `self.ik.q_ref` and `self.act_filt`, matching `rl_low_level_env.py`!
        obs = self.build_obs(
            q_arm=q_arm_meas,
            dq_arm=dq_arm_meas,
            base=base,
            obs_ball_p=obs_ball_p,
            obs_ball_v=obs_ball_v,
            cmd=cmd,
            t_now=t_now,
        )
        raw_act = self._infer_actor_mean(obs)
        alpha_vec = np.array([0.08, 0.08, 0.08, 0.08, 0.08, 0.35, 0.35], dtype=np.float64)
        act_cand = (1.0 - alpha_vec) * self.act_filt + alpha_vec * raw_act
        ttg = cmd.t_hit - t_now
        if -0.040 <= ttg <= 0.045:
            self.act_filt = np.concatenate([self.act_filt[:5], act_cand[5:]])
        else:
            self.act_filt = act_cand
        eff_a = self.act_scale * self.act_filt

        # Structured strike-space + wrist-servo residual routed through exact 7-DoF DLS-IK (matches rl_low_level_env.py!)
        acfg = self.cfg.arm
        p_mod = np.array(
            [
                float(np.clip(cmd.p_hit_body[0] + eff_a[3], acfg.x_min_m, acfg.x_max_m)),
                float(np.clip(cmd.p_hit_body[1] + eff_a[4], acfg.y_min_m, acfg.y_max_m)),
                float(cmd.p_hit_body[2]),
            ],
            dtype=np.float64,
        )
        n_raw = np.array([cmd.n_nom_body[0] + eff_a[0], cmd.n_nom_body[1] + eff_a[1], cmd.n_nom_body[2]], dtype=np.float64)
        n_mod = n_raw / max(float(np.linalg.norm(n_raw)), 1e-9)
        max_mod_t = math.radians(12.0)
        t_mod = math.acos(float(np.clip(n_mod[2], -1.0, 1.0)))
        if t_mod > max_mod_t:
            h_mod = max(math.hypot(n_mod[0], n_mod[1]), 1e-9)
            n_mod = np.array([n_mod[0] / h_mod * math.sin(max_mod_t), n_mod[1] / h_mod * math.sin(max_mod_t), math.cos(max_mod_t)], dtype=np.float64)
        vz_mod = float(np.clip(cmd.vz_nom_arm + eff_a[2], 0.0, acfg.arm_vz_max_m_s))

        cmd_mod = HitCommand(
            p_hit_body=p_mod,
            t_hit=cmd.t_hit,
            p_next_world_xy=cmd.p_next_world_xy,
            p_next_body_xy=cmd.p_next_body_xy,
            target_flight_time_s=cmd.target_flight_time_s,
            n_nom_world=cmd.n_nom_world,
            n_nom_body=n_mod,
            vz_nom_arm=vz_mod,
        )
        q_ik_lead = self.ik.step(q_arm_meas, cmd_mod, t_now, float(obs_ball_v[2]))
        wrist_res = np.array([0.0, 0.0, 0.0, 0.0, 0.0, eff_a[5], eff_a[6]], dtype=np.float64)
        return np.clip(q_ik_lead + wrist_res, self.qmin, self.qmax)
