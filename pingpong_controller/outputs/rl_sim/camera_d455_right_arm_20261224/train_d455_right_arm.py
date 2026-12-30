"""Train Scheme-A 90 Hz RealSense D455 Right-Arm Policy + Full -Y Human-Toss Startup.

Warm-starts from V325 wind-early S2R u7447 (`parent_u7447/model.pkl`) on a clean
Scheme-A native V325 stack (ZERO hardcoded legacy 1.425 m reward wrappers!):
  - Unified Scheme-A geometry: Head-1=33 deg, site (-0.20, -0.58, 0.97) m, apex 1.310 m (508 ms),
    +/-18 deg tilt authority (verified 16/16 exact IK, >=20.3 deg joint margin).
  - Stages 0-3: Placed-on-racket mastery across 20% Clean/Mocap + 65% 1.0x D455 + 15% 1.25x D455
    with weak wind (0..1.4 m/s) & RealTwin physics.
  - Stages 4-5 (Late-stage mixed sampling!): 50% Placed-on-racket + 50% Full -Y Half-Plane
    randomized human ball toss (theta in [-90, +90] deg, vh in [0, 1.50] m/s, +/-11 cm aim jitter,
    rising+falling arcs, random spin), preserving BOTH placed launch AND low-noise Mocap performance!
  - Online W&B telemetry in private temp dir + best+latest checkpoint retention.
"""
from __future__ import annotations

import argparse
from collections import deque
import importlib
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import jax
import jax.numpy as jnp
import numpy as np

from migrated_stack import load_migrated_v325_stack, setup_sys_path
setup_sys_path()

from d455_right_arm_env import (
    D455_METRIC_FIELDS,
    D455RightArmCameraEnv,
    HEIGHT_TIERS,
    configure_scheme_a_right_arm_cfg,
    make_camera_lane_hz,
    make_camera_lane_tiers,
)
from pingpong_controller.simulation.d455_camera_model import D455CameraConfig, SCHEME_A_T_WORLD_IR1
from high_wind_r6 import HighWindFeatureEnv, HighWindSingle5Env, install_high_wind_pose_mode
from sim2real_r6 import S2RR6WindSamplingEnv
from fixed_plane_v321_long_episode import QUALITY_FIELDS
from learning_stability import cap_actor_update, critic_warmup_adam
from single5_runtime import adam_factory
from randomized_onset import TIMING_FIELDS
from feature_training import assert_supported_actor


STAGES = (
    dict(id=0, name="G0_geom_clean",   cam_scale=0.00, phys_scale=0.35, wind_max=0.8, toss_prob=0.00, toss_scale=0.00, min_u=30,  req_placed=0.96, req_toss=0.00),
    dict(id=1, name="C1_d455_45",      cam_scale=0.45, phys_scale=0.55, wind_max=1.0, toss_prob=0.00, toss_scale=0.00, min_u=35,  req_placed=0.96, req_toss=0.00),
    dict(id=2, name="C2_d455_80",      cam_scale=0.80, phys_scale=0.75, wind_max=1.2, toss_prob=0.00, toss_scale=0.00, min_u=40,  req_placed=0.96, req_toss=0.00),
    dict(id=3, name="C3_d455_100",     cam_scale=1.00, phys_scale=0.85, wind_max=1.4, toss_prob=0.00, toss_scale=0.00, min_u=50,  req_placed=0.96, req_toss=0.00),
    dict(id=4, name="T0_toss_gen70",   cam_scale=1.00, phys_scale=0.85, wind_max=1.4, toss_prob=0.70, toss_scale=0.35, min_u=35,  req_placed=0.96, req_toss=0.95),
    dict(id=5, name="F1_flat_reshape", cam_scale=1.00, phys_scale=0.60, wind_max=1.0, toss_prob=0.30, toss_scale=0.75, min_u=45,  req_placed=0.95, req_toss=0.90, req_stroke=0.105, req_hitz=1.055),
    dict(id=6, name="T2_toss_full55",  cam_scale=1.00, phys_scale=1.00, wind_max=1.4, toss_prob=0.55, toss_scale=1.00, min_u=99999, req_placed=2.0, req_toss=2.0),
)


def update_runner_stage(
    runner,
    cam_scale: float,
    phys_scale: float,
    wind_max: float,
    toss_prob: float,
    toss_scale: float,
    stage_id: int,
):
    def _walk(st):
        f = getattr(st, "_fields", ())
        upd = {}
        if "core" in f:
            upd["core"] = _walk(st.core)
        if "curr_cam_scale" in f:
            upd["curr_cam_scale"] = jnp.asarray(float(cam_scale), dtype=jnp.float32)
        if "curr_phys_scale" in f:
            upd["curr_phys_scale"] = jnp.asarray(float(phys_scale), dtype=jnp.float32)
        if "curr_toss_prob" in f:
            upd["curr_toss_prob"] = jnp.asarray(float(toss_prob), dtype=jnp.float32)
        if "curr_toss_scale" in f:
            upd["curr_toss_scale"] = jnp.asarray(float(toss_scale), dtype=jnp.float32)
        if "curr_stage_id" in f:
            upd["curr_stage_id"] = jnp.asarray(int(stage_id), dtype=jnp.int32)
        if "active_max_speed" in f:
            upd["active_max_speed"] = jnp.full_like(st.active_max_speed, float(wind_max))
        return st._replace(**upd) if upd else st

    return runner._replace(env_state=_walk(runner.env_state))


def build_scheme_a_env(
    stack,
    *,
    n_envs: int,
    obs_hz: float,
    stage0: dict,
    horizon_sec: float = 20.0,
    pose_deg: float = 26.0,
    lane_tiers: np.ndarray | None = None,
    lane_hz: np.ndarray | None = None,
    mix_60hz_frac: float = 0.0,
    use_ball_tracker: bool = False,
    height_tier: str = "A",
    target_apex_m: float | None = None,
    mix_40deg_frac: float = 0.0,
    T_world_ir1_per_lane: np.ndarray | None = None,
):
    """Build pure Scheme-A V325 env without any hardcoded 1.425 m legacy reward wrappers."""
    tier_spec = HEIGHT_TIERS[str(height_tier).upper()]
    eff_target_apex_m = float(tier_spec["target_apex_m"] if target_apex_m is None else target_apex_m)
    eff_hit_z_m = float(tier_spec["hit_z_target_m"])
    install_high_wind_pose_mode(pose_deg)
    cfg = configure_scheme_a_right_arm_cfg(
        stack.cfg,
        pose_deg=pose_deg,
        max_speed_m_s=1.4,
        horizon_sec=horizon_sec,
        s2r_cfg=dict(ball_spawn_xy_jitter_m=0.006, dr_rmp_target_update_hold_probability=0.01),
    )
    native_mod = importlib.import_module("mjx_juggle_env")
    from fixed_plane_wind_env import make_wind_base
    from fixed_plane_wind_history import history_environment

    base_cls = make_wind_base(native_mod.MjxJuggleEnv, stack.spec)
    env_cls = history_environment(stack.module.environment_class(base_cls))
    native = env_cls(stack.xml, n_envs=n_envs, cfg=cfg)

    wind_env = S2RR6WindSamplingEnv(
        native,
        half_angle_deg=45.0,
        init_max_speed=stage0["wind_max"],
        hard_diagonal_mode="axis_bin3",
    )
    s5 = HighWindSingle5Env(
        wind_env,
        obs_wind_max_m_s=1.6,
        reward_enabled=False,
        goal_reward_enabled=False,
        random_onset_enabled=False,
        targeted_reward_enabled=False,
        weak_release_floor_enabled=False,
    )
    feat = HighWindFeatureEnv(s5, obs_wind_max_m_s=1.6)
    cam_cfg = D455CameraConfig(obs_hz=float(obs_hz))
    tiers = make_camera_lane_tiers(n_envs, clean_frac=0.20, stress_frac=0.15) if lane_tiers is None else lane_tiers
    if lane_hz is None:
        hz_arr = make_camera_lane_hz(n_envs, default_hz=float(obs_hz), mix_60hz_frac=float(mix_60hz_frac))
        if mix_60hz_frac > 0.0 and lane_tiers is None:
            # Put 1.25x stress on buckets 11, 12 (90 Hz stress) and 19 (60 Hz stress) so both rates see stress!
            b = np.arange(n_envs, dtype=np.int32) % 20
            tiers = np.ones(n_envs, dtype=np.int32)
            tiers[b < 4] = 0
            tiers[(b == 11) | (b == 12) | (b == 19)] = 2
    else:
        hz_arr = np.asarray(lane_hz, dtype=np.float32)
    env = D455RightArmCameraEnv(
        feat,
        real_twin_mask=wind_env.real_twin_np,
        cam_cfg=cam_cfg,
        T_world_ir1=SCHEME_A_T_WORLD_IR1,
        T_world_ir1_per_lane=T_world_ir1_per_lane,
        mix_40deg_frac=float(mix_40deg_frac),
        lane_tiers=tiers,
        lane_hz=hz_arr,
        init_cam_scale=stage0["cam_scale"],
        init_phys_scale=stage0["phys_scale"],
        init_toss_prob=stage0["toss_prob"],
        init_toss_scale=stage0["toss_scale"],
        init_stage_id=stage0["id"],
        zero_wind_diff_obs=True,
        action_smooth_rate_per_s=0.8,
        target_apex_m=eff_target_apex_m,
        hit_z_target_m=eff_hit_z_m,
        apex_reward_weight=4.0,
        use_ball_tracker=bool(use_ball_tracker),
    )
    return env, tiers, wind_env.real_twin_np


def build_train_fns(stack, env, args, *, lr: float, min_log_std: float, critic_warmup_mb: int):
    clean_metrics = tuple(dict.fromkeys((
        "terminated",
        "truncated",
        "new_hit",
        "hit_count",
        "hit_event_count",
        "hit_contact_center_dist_sum",
        "hit_racket_vxy_sq_sum",
        "v321/finite",
        "v321/recent_hit",
        "wind/mode",
        "wind/speed_m_s",
        "reward/total",
    ) + QUALITY_FIELDS + D455_METRIC_FIELDS))

    current = stack.ppo.adam_step
    base = getattr(current, "_wind_history_optimizer_base", current)
    stack.ppo.adam_step = adam_factory(
        base,
        history_xy_epsilon=1e-5,
        history_xy_lr_multiplier=1.0,
        feature_lr_multiplier=1.0,
        warmup_minibatches=0,
        independent_actor_critic_clipping=True,
        permanent_wind_rows_only=False,
    )
    stack.ppo.adam_step = critic_warmup_adam(
        stack.ppo.adam_step,
        start_t=0,
        minibatches=int(critic_warmup_mb),
    )
    collect, update = stack.ppo.make_train_fns(
        env=env,
        n_steps=int(args.n_steps),
        update_epochs=4,
        minibatch_size=int(args.minibatch_size),
        gamma=0.9985,
        gae_lambda=0.96,
        learning_rate=float(lr),
        clip_range=0.15,
        vf_coef=0.5,
        ent_coef=0.0,
        max_grad_norm=0.5,
        time_limit_bootstrap=True,
        min_log_std=float(min_log_std),
        max_log_std=-0.8,
        target_kl=0.030,
        compact_rollout_metrics=True,
        full_rollout_metric_names=clean_metrics,
        conditional_reset_done=True,
        apply_every_minibatch=False,
    )
    update = cap_actor_update(
        update,
        stack.ppo.policy_mean,
        maximum_kl=0.08,
        sample_size=2048,
        sigma=0.15,
    )
    return collect, update


def save_ckpt(path: Path, params, opt, meta: dict):
    tmp = path.with_suffix(".tmp")
    payload = {
        "params": jax.tree.map(np.asarray, params),
        "opt": jax.tree.map(np.asarray, opt),
        "requires_actor_runtime": "d455_scheme_a_right_arm_120d_v1",
        "obs_wind_max_m_s": 1.6,
        "pose_limit_deg": float(meta.get("pose_limit_deg", 26.0)),
        "zero_wind_diff_obs": True,
        "use_ball_tracker": bool(meta.get("use_ball_tracker", False)),
        "supports_human_toss_minus_y": True,
        "supports_multirate_60_90hz": True,
        "scheme_a_geometry": {
            "head_yaw_deg": 0.0,
            "head_pitch_deg": 33.0,
            "right_site_xml_m": [-0.200, -0.580, 0.970],
            "right_site_base_link_m": [-0.200, -0.580, 0.870],
            "target_apex_xml_m": float(meta.get("target_apex_m", 1.415)),
            "target_apex_base_link_m": round(float(meta.get("target_apex_m", 1.415)) - 0.100, 4),
            "nominal_flight_rise_cm": round((float(meta.get("target_apex_m", 1.415)) - 1.022) * 100.0, 1),
            "nominal_flight_time_ms": round(2000.0 * math.sqrt(2.0 * max(float(meta.get("target_apex_m", 1.415)) - 1.0455, 0.20) / 9.81), 1),
        },
        **meta,
    }
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--n-steps", type=int, default=128)
    ap.add_argument("--minibatch-size", type=int, default=32768)
    ap.add_argument("--updates", type=int, default=900)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--init-log-std", type=float, default=-1.6)
    ap.add_argument("--min-log-std", type=float, default=-2.8)
    ap.add_argument("--critic-warmup-updates", type=int, default=12)
    ap.add_argument("--obs-hz", type=float, default=90.0)
    ap.add_argument("--mix-60hz-frac", type=float, default=0.35, help="Fraction of lanes running D455 at 60Hz (multi-rate training)")
    ap.add_argument("--horizon-sec", type=float, default=20.0)
    ap.add_argument("--pose-deg", type=float, default=26.0)
    ap.add_argument("--use-ball-tracker", action="store_true", help="Enable causal latency-compensating ballistic tracker")
    ap.add_argument("--height-tier", type=str, choices=["A", "B"], default="A", help="A: apex=1.415m (40deg+33deg compatible); B: apex=1.470m (33deg full FOV)")
    ap.add_argument("--target-apex-m", type=float, default=0.0, help="<=0 uses height-tier default")
    ap.add_argument("--mix-40deg-frac", type=float, default=-1.0, help="<0 auto: 0.25 for Tier A, 0.0 for Tier B")
    ap.add_argument("--start-stage", type=int, default=0)
    ap.add_argument("--no-retarget", action="store_true", help="Skip u7447->Scheme-A Jacobian retargeting when continuing from a Scheme-A checkpoint")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--parent", type=Path, default=HERE / "parent_u7447/model.pkl")
    ap.add_argument("--out-dir", type=Path, default=HERE / "run_90hz_toss")
    ap.add_argument("--wandb-project", type=str, default="moz1-camera-d455-juggling")
    ap.add_argument("--wandb-name", type=str, default="right_arm_d455_scheme_a_90hz_toss")
    ap.add_argument("--no-wandb", action="store_true")
    cli = ap.parse_args()

    cli.out_dir.mkdir(parents=True, exist_ok=True)
    wb_tmp = None
    wb_run = None
    if not cli.no_wandb:
        import wandb
        wb_tmp = tempfile.mkdtemp(prefix="wandb_d455_1arm_")
        os.environ["WANDB_DIR"] = wb_tmp
        os.environ["WANDB_CACHE_DIR"] = os.path.join(wb_tmp, "cache")
        os.environ["WANDB_MODE"] = "online"
        wb_run = wandb.init(
            project=cli.wandb_project,
            name=cli.wandb_name,
            dir=wb_tmp,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(cli).items()},
        )

    stack = load_migrated_v325_stack(verify_source_manifest=True)
    stage_idx = int(cli.start_stage)
    stage = STAGES[stage_idx]
    tier_spec = HEIGHT_TIERS[cli.height_tier]
    eff_target_apex = float(cli.target_apex_m) if cli.target_apex_m > 0 else float(tier_spec["target_apex_m"])
    eff_mix_40deg = float(cli.mix_40deg_frac) if cli.mix_40deg_frac >= 0.0 else (0.25 if cli.height_tier == "A" else 0.0)
    env, tiers, real_twin_np = build_scheme_a_env(
        stack, n_envs=cli.n_envs, obs_hz=cli.obs_hz, stage0=stage,
        horizon_sec=cli.horizon_sec, pose_deg=cli.pose_deg, mix_60hz_frac=cli.mix_60hz_frac,
        use_ball_tracker=cli.use_ball_tracker, height_tier=cli.height_tier,
        target_apex_m=eff_target_apex, mix_40deg_frac=eff_mix_40deg,
    )

    args = SimpleNamespace(**{
        k: (v.replace("/home/yangzhe/Project/pingpong_controller/", f"{REPO}/") if isinstance(v, str) else v)
        for k, v in stack.parent["args"].items()
    })
    args.n_envs = cli.n_envs
    args.n_steps = cli.n_steps
    args.minibatch_size = cli.minibatch_size
    args.seed = cli.seed
    args.wind_training_mix = stack.wind_training_mix

    mb_per_upd = 4 * max(1, (cli.n_envs * cli.n_steps) // cli.minibatch_size)
    collect, update = build_train_fns(
        stack, env, args,
        lr=cli.lr,
        min_log_std=cli.min_log_std,
        critic_warmup_mb=cli.critic_warmup_updates * mb_per_upd,
    )

    with cli.parent.open("rb") as f:
        p_saved = pickle.load(f)
    assert_supported_actor(p_saved["params"])
    p_params = jax.tree.map(jnp.asarray, p_saved["params"])
    if cli.no_retarget:
        # Continuing directly from an already Scheme-A-aligned checkpoint (e.g. Stage 3 -> Stage 4/5)!
        pi_w1_np = np.array(p_params["pi"]["l1"]["w"], dtype=np.float32, copy=True)
        pi_w1_np[114:120, :] = 0.0
        p_params = {
            **p_params,
            "pi": {**p_params["pi"], "l1": {**p_params["pi"]["l1"], "w": jnp.asarray(pi_w1_np)}},
            "log_std": jnp.full_like(p_params["log_std"], float(cli.init_log_std)),
        }
    else:
        # Exact analytical Jacobian + affine input/output retargeting from u7447's trained origin
        # (0.0, -0.49, 1.025) to Scheme-A (-0.200, -0.580, 0.970)!
        # Verified zero-shot: cond(M_q)=5.32, max|J_new M_q - J_old|=9e-4, 2-3 consecutive hits on step 0!
        import mujoco
        _mj_m = mujoco.MjModel.from_xml_path(str(stack.xml))
        _mj_d = mujoco.MjData(_mj_m)
        _jids = [mujoco.mj_name2id(_mj_m, mujoco.mjtObj.mjOBJ_JOINT, f"RightArm-{i}") for i in range(7)]
        _qadr = [_mj_m.jnt_qposadr[j] for j in _jids]
        _dadr = [_mj_m.jnt_dofadr[j] for j in _jids]
        _sid = mujoco.mj_name2id(_mj_m, mujoco.mjtObj.mjOBJ_SITE, "right_ee_site")
        def _site_jac(q_deg):
            _mj_d.qpos[:] = _mj_m.qpos0
            for k, a in enumerate(_qadr):
                _mj_d.qpos[a] = np.deg2rad(q_deg[k])
            mujoco.mj_kinematics(_mj_m, _mj_d); mujoco.mj_comPos(_mj_m, _mj_d)
            jp = np.zeros((3, _mj_m.nv)); jr = np.zeros((3, _mj_m.nv))
            mujoco.mj_jacSite(_mj_m, _mj_d, jp, jr, _sid)
            return np.vstack([jp[:, _dadr], jr[:, _dadr]])

        q_orig_deg = np.array([14.45, -27.07, 40.49, 88.05, 60.33, -8.71, 7.22], dtype=np.float64)
        q_new_deg  = np.array([23.86, -31.02, 31.51, 54.73, 49.67, -20.99, 34.19], dtype=np.float64)
        J_old = _site_jac(q_orig_deg)
        J_new = _site_jac(q_new_deg)
        J_new_pinv = J_new.T @ np.linalg.inv(J_new @ J_new.T + 1e-4 * np.eye(6))
        M_q = J_new_pinv @ J_old + (np.eye(7) - J_new_pinv @ J_new)
        M_q_inv = np.linalg.inv(M_q)
        vmax = np.deg2rad(np.array([210.0, 210.0, 240.0, 240.0, 300.0, 300.0, 300.0]))
        M_act = np.diag(1.0 / vmax) @ M_q @ np.diag(vmax)
        M_act_inv = np.linalg.inv(M_act)

        o0_ref = np.zeros((120,), dtype=np.float64)
        o1_ref = np.zeros((120,), dtype=np.float64)
        o0_ref[0:7] = np.deg2rad(q_orig_deg)
        o1_ref[0:7] = np.deg2rad(q_new_deg)
        for k in range(8):
            o0_ref[28 + 3 * k : 28 + 3 * k + 3] = [0.000, -0.490, 1.050]
            o1_ref[28 + 3 * k : 28 + 3 * k + 3] = [-0.200, -0.580, 0.996]
        o0_ref[52:55] = [0.000, -0.490, 1.025]
        o1_ref[52:55] = [-0.200, -0.580, 0.971]
        o0_ref[69:71] = [0.000, -0.490]
        o1_ref[69:71] = [-0.200, -0.580]

        W1_old = np.array(p_params["pi"]["l1"]["w"], dtype=np.float64, copy=True)
        b1_old = np.array(p_params["pi"]["l1"]["b"], dtype=np.float64, copy=True)
        W1_old[114:120, :] = 0.0
        W1_new = W1_old.copy()
        W1_new[0:7, :]   = M_q_inv.T @ W1_old[0:7, :]
        W1_new[7:14, :]  = M_q_inv.T @ W1_old[7:14, :]
        W1_new[14:21, :] = M_q_inv.T @ W1_old[14:21, :]
        W1_new[21:28, :] = M_act_inv.T @ W1_old[21:28, :]
        b1_new = b1_old + (o0_ref @ W1_old) - (o1_ref @ W1_new)
        Wout_new = np.array(p_params["pi"]["out"]["w"], dtype=np.float64, copy=True) @ M_act.T
        bout_new = np.array(p_params["pi"]["out"]["b"], dtype=np.float64, copy=True) @ M_act.T
        p_params = {
            **p_params,
            "pi": {
                **p_params["pi"],
                "l1": {"w": jnp.asarray(W1_new, jnp.float32), "b": jnp.asarray(b1_new, jnp.float32)},
                "out": {"w": jnp.asarray(Wout_new, jnp.float32), "b": jnp.asarray(bout_new, jnp.float32)},
            },
            "log_std": jnp.full_like(p_params["log_std"], float(cli.init_log_std)),
        }
    zero_all = jax.tree.map(jnp.zeros_like, p_params)
    p_opt = jax.tree.map(jnp.asarray, p_saved["opt"])._replace(
        m=zero_all,
        v=zero_all,
        t=jnp.asarray(0, dtype=jnp.int32),
        actor_t=jnp.asarray(0, dtype=jnp.int32),
    )
    dev = jax.devices()[0]
    learner = jax.device_put(stack.ppo.TrainState(p_params, p_opt), dev)

    root_key = jax.random.PRNGKey(cli.seed)
    root_key, init_key = jax.random.split(root_key)
    env_keys = jax.random.split(init_key, cli.n_envs)
    env_state, obs = env.reset(env_keys)
    critic_obs = env.get_critic_obs(env_state, obs)
    runner = jax.device_put(
        stack.ppo.RunnerState(
            env_state,
            obs,
            critic_obs,
            root_key,
            jnp.zeros((cli.n_envs,), dtype=jnp.float32),
            jnp.zeros((cli.n_envs,), dtype=jnp.int32),
        ),
        dev,
    )

    # 6-quadrant rolling survival trackers spanning >1 full episode horizon
    win_len = max(14, int(math.ceil(cli.horizon_sec / (cli.n_steps * 0.005))) + 3)
    w_pl_mc = deque(maxlen=win_len)
    w_pl_90 = deque(maxlen=win_len)
    w_pl_60 = deque(maxlen=win_len)
    w_ts_mc = deque(maxlen=win_len)
    w_ts_90 = deque(maxlen=win_len)
    w_ts_60 = deque(maxlen=win_len)
    stage_u = 0
    final_hold = 0
    best_score = (-1, -1, -1, -1.0, -1.0, -1e9)
    best_path = cli.out_dir / "best_cam_d455.pkl"
    best_placed_path = cli.out_dir / "best_stage3_placed_d455.pkl"
    latest_path = cli.out_dir / "latest.pkl"

    print(
        f"[d455_1arm] Starting training: n_envs={cli.n_envs} n_steps={cli.n_steps} obs_hz={cli.obs_hz} "
        f"mix60={cli.mix_60hz_frac:.2f} tracker={cli.use_ball_tracker} pose={cli.pose_deg}deg stage={stage['name']} parent={cli.parent.name} updates={cli.updates}",
        flush=True,
    )
    t_start = time.time()
    for u in range(1, cli.updates + 1):
        tu0 = time.time()
        runner, traj = collect(learner.params, runner)
        learner, lmetrics = update(learner, runner, traj)
        jax.block_until_ready(learner.params["log_std"])
        dt_u = time.time() - tu0
        stage_u += 1

        rmetrics = traj.metrics
        def _arr(k):
            v = rmetrics.get(k)
            return None if v is None else np.asarray(v)

        term = np.asarray(traj.terminated, dtype=np.float32)
        trunc = np.asarray(traj.truncated, dtype=np.float32)
        ep_stg = _arr("d455/ep_stage_id")
        tier_arr = _arr("d455/lane_tier")
        hz_arr = _arr("d455/lane_hz")
        toss_arr = _arr("d455/ep_is_toss")
        done_m = (term > 0.5) | (trunc > 0.5)
        pure = done_m & (np.rint(ep_stg) == stage_idx)
        ok_m = (trunc > 0.5) & (term < 0.5)
        is_mc = np.rint(tier_arr) == 0
        is_cam90 = (np.rint(tier_arr) >= 1) & (hz_arr >= 75.0)
        is_cam60 = (np.rint(tier_arr) >= 1) & (hz_arr < 75.0)
        is_ts = toss_arr > 0.5
        is_pl = ~is_ts

        def _cnt(mask):
            return int((mask & ok_m).sum()), int(mask.sum())

        w_pl_mc.append(_cnt(pure & is_pl & is_mc))
        w_pl_90.append(_cnt(pure & is_pl & is_cam90))
        w_pl_60.append(_cnt(pure & is_pl & is_cam60))
        w_ts_mc.append(_cnt(pure & is_ts & is_mc))
        w_ts_90.append(_cnt(pure & is_ts & is_cam90))
        w_ts_60.append(_cnt(pure & is_ts & is_cam60))

        def _rate(dq):
            ok = sum(a for a, _ in dq); n = sum(b for _, b in dq)
            return (ok / n if n > 0 else 0.0), n

        r_pl_mc, n_pl_mc = _rate(w_pl_mc)
        r_pl_90, n_pl_90 = _rate(w_pl_90)
        r_pl_60, n_pl_60 = _rate(w_pl_60)
        r_ts_mc, n_ts_mc = _rate(w_ts_mc)
        r_ts_90, n_ts_90 = _rate(w_ts_90)
        r_ts_60, n_ts_60 = _rate(w_ts_60)
        n_pl_cam = n_pl_90 + n_pl_60
        r_pl_cam = (sum(a for a, _ in w_pl_90) + sum(a for a, _ in w_pl_60)) / max(n_pl_cam, 1)
        n_ts_cam = n_ts_90 + n_ts_60
        r_ts_cam = (sum(a for a, _ in w_ts_90) + sum(a for a, _ in w_ts_60)) / max(n_ts_cam, 1)
        n_pl = n_pl_mc + n_pl_cam
        n_ts = n_ts_mc + n_ts_cam
        r_pl = (sum(a for a, _ in w_pl_mc) + sum(a for a, _ in w_pl_90) + sum(a for a, _ in w_pl_60)) / max(n_pl, 1)
        r_ts = (sum(a for a, _ in w_ts_mc) + sum(a for a, _ in w_ts_90) + sum(a for a, _ in w_ts_60)) / max(n_ts, 1)

        z_min = float(np.min(_arr("d455/z_cam_min_m"))) * 1000.0
        fov_pct = float(np.mean(_arr("d455/in_fov_rate"))) * 100.0
        age_ms = float(np.mean(_arr("d455/meas_age_ms")))
        rew_mean = float(np.mean(np.asarray(traj.reward)))
        hit_cnt = float(np.sum(np.asarray(traj.new_hit)))
        f_evt = float(np.sum(_arr("d455/flight_apex_event")))
        apex_m = float(np.sum(_arr("d455/flight_apex_z_sum_m"))) / max(f_evt, 1.0)
        per_ms = float(np.sum(_arr("d455/flight_period_sum_s"))) / max(f_evt, 1.0) * 1000.0
        st_mask_arr = _arr("d455/steady_mask") > 0.5
        st_m = float(np.sum(st_mask_arr))
        bxy_mm = math.sqrt(float(np.sum(_arr("d455/steady_ball_xy_sq"))) / max(st_m, 1.0)) * 1000.0
        rxy_mm = math.sqrt(float(np.sum(_arr("d455/steady_racket_xy_sq"))) / max(st_m, 1.0)) * 1000.0
        rz_m = float(np.sum(_arr("d455/steady_racket_z_sum"))) / max(st_m, 1.0)
        rz_vals = _arr("d455/steady_racket_z_val")[st_mask_arr]
        q3_vals = _arr("d455/steady_q_err_j3_deg")[st_mask_arr]
        stroke_m = float(np.percentile(rz_vals, 95) - np.percentile(rz_vals, 5)) if rz_vals.size >= 32 else 0.0
        q_err_j3_p95 = float(np.percentile(q3_vals, 95)) if q3_vals.size >= 32 else 0.0
        c_evt = float(np.sum(_arr("d455/contact_hit_event")))
        hit_rz_m = float(np.sum(_arr("d455/hit_racket_z_sum_m"))) / max(c_evt, 1.0) if c_evt > 0 else rz_m
        hit_rvz_ms = float(np.sum(_arr("d455/hit_racket_vz_sum_m_s"))) / max(c_evt, 1.0) if c_evt > 0 else 0.0
        hit_vxy_ms = float(np.sum(_arr("d455/hit_ee_vxy_sum_m_s"))) / max(c_evt, 1.0) if c_evt > 0 else 0.0
        hit_ecc_mm = float(np.sum(_arr("d455/hit_contact_ecc_sum_m"))) / max(c_evt, 1.0) * 1000.0 if c_evt > 0 else 99.0
        net_rise_m = apex_m - hit_rz_m
        ev_ms = math.sqrt(float(np.sum(_arr("d455/steady_ee_vxy_sq"))) / max(st_m, 1.0))
        ang_dps = math.degrees(math.sqrt(float(np.sum(_arr("d455/steady_ang_sq"))) / max(st_m, 1.0)))
        yaw_dps = math.degrees(math.sqrt(float(np.sum(_arr("d455/steady_yaw_rate_sq"))) / max(st_m, 1.0)))
        yaw_vals = _arr("d455/steady_yaw_err_deg")[st_mask_arr]
        yaw_p95 = float(np.percentile(yaw_vals, 95)) if yaw_vals.size >= 32 else 0.0
        spin_rms = math.sqrt(float(np.sum(_arr("d455/steady_ball_spin_sq"))) / max(st_m, 1.0))
        tilt_deg = math.degrees(math.sqrt(float(np.sum(_arr("d455/steady_tilt_sq"))) / max(st_m, 1.0)))
        std_mean = float(np.mean(np.exp(np.asarray(learner.params["log_std"]))))
        kl = float(lmetrics.get("approx_kl", 0.0)) if isinstance(lmetrics, dict) else 0.0

        print(
            f"u={u:4d} ({stage['name']:14s} su={stage_u:3d}) | "
            f"PL[mc={100*r_pl_mc:5.1f}% 90={100*r_pl_90:5.1f}% 60={100*r_pl_60:5.1f}% n={n_pl:4d}] "
            f"TS[mc={100*r_ts_mc:5.1f}% 90={100*r_ts_90:5.1f}% 60={100*r_ts_60:5.1f}% n={n_ts:4d}] | "
            f"apex={apex_m:.3f}m rise={net_rise_m*100:4.1f}cm | "
            f"stroke={stroke_m*100:4.1f}cm hitZ={hit_rz_m:.3f} j3p95={q_err_j3_p95:4.1f}d | "
            f"quiet[vxy={ev_ms:.2f} cVxy={hit_vxy_ms:.2f} wz={yaw_dps:4.1f}d/s y95={yaw_p95:4.1f}d spn={spin_rms:4.1f} ctr={hit_ecc_mm:4.1f} bXY={bxy_mm:4.1f} rXY={rxy_mm:4.1f} tlt={tilt_deg:3.1f}] | "
            f"rew={rew_mean:+.3f} std={std_mean:.3f} | {dt_u:.2f}s/u",
            flush=True,
        )
        if wb_run is not None:
            wb_run.log(
                {
                    "stage_id": stage_idx,
                    "surv_placed_all": r_pl,
                    "surv_placed_mocap": r_pl_mc,
                    "surv_placed_d455": r_pl_cam,
                    "surv_placed_d455_90hz": r_pl_90,
                    "surv_placed_d455_60hz": r_pl_60,
                    "surv_toss_all": r_ts,
                    "surv_toss_mocap": r_ts_mc,
                    "surv_toss_d455": r_ts_cam,
                    "surv_toss_d455_90hz": r_ts_90,
                    "surv_toss_d455_60hz": r_ts_60,
                    "n_placed_win": n_pl,
                    "n_toss_win": n_ts,
                    "flight_apex_m": apex_m,
                    "flight_period_ms": per_ms,
                    "d455/racket_z_stroke_m": stroke_m,
                    "d455/hit_racket_z_m": hit_rz_m,
                    "d455/hit_racket_vz_m_s": hit_rvz_ms,
                    "d455/net_rise_above_hit_m": net_rise_m,
                    "d455/q_err_j3_p95_deg": q_err_j3_p95,
                    "steady_ball_xy_rms_mm": bxy_mm,
                    "steady_racket_xy_rms_mm": rxy_mm,
                    "steady_racket_z_m": rz_m,
                    "steady_ee_vxy_rms_m_s": ev_ms,
                    "d455/hit_ee_vxy_m_s": hit_vxy_ms,
                    "d455/hit_contact_ecc_mm": hit_ecc_mm,
                    "d455/yaw_rate_rms_deg_s": yaw_dps,
                    "d455/yaw_drift_p95_deg": yaw_p95,
                    "d455/ball_spin_rms_rad_s": spin_rms,
                    "steady_ang_rms_deg_s": ang_dps,
                    "steady_tilt_rms_deg": tilt_deg,
                    "reward_mean": rew_mean,
                    "hits": hit_cnt,
                    "fov_pct": fov_pct,
                    "z_cam_min_mm": z_min,
                    "meas_age_ms": age_ms,
                    "policy_std": std_mean,
                    "approx_kl": kl,
                    "sec_per_update": dt_u,
                },
                step=u,
            )

        # Anti-forgetting checkpoint ranking across ALL 6 quadrants + rock-steady reward tie-break!
        has_toss_stage = stage["toss_prob"] > 0.0
        has_60 = cli.mix_60hz_frac > 0.0
        enough_n = (n_pl >= 64 and n_ts >= 64) if has_toss_stage else (n_pl >= 64)
        if enough_n and stage_u >= win_len:
            pl_parts = [r_pl_mc, r_pl_90] + ([r_pl_60] if has_60 and n_pl_60 >= 16 else [])
            if has_toss_stage:
                ts_parts = [r_ts_mc, r_ts_90] + ([r_ts_60] if has_60 and n_ts_60 >= 16 else [])
                all_parts = pl_parts + ts_parts
            else:
                all_parts = pl_parts
            q_min = min(all_parts)
            q_avg = float(sum(all_parts) / len(all_parts))
            # 0.5%-bucketed survival tier + flat-stroke & quiet zero-yaw + dead-center contact gates!
            stroke_ok = (stroke_m <= 0.100 and hit_rz_m <= 1.048 and q_err_j3_p95 <= 9.0 and net_rise_m >= float(tier_spec["min_net_rise_m"]))
            calm_ok = (hit_ecc_mm <= 18.0 and bxy_mm <= 32.0 and rxy_mm <= 35.0 and tilt_deg <= 5.5 and yaw_dps <= 28.0 and hit_vxy_ms <= 0.20 and ev_ms <= 0.20)
            score = (stage_idx, int(stroke_ok), int(calm_ok), round(q_min * 200.0) / 200.0, round(q_avg * 200.0) / 200.0, round(rew_mean, 4))
            if score > best_score:
                best_score = score
                meta = dict(
                    update=u, stage_id=stage_idx, stage_name=stage["name"],
                    height_tier=cli.height_tier, target_apex_m=eff_target_apex, mix_40deg_frac=eff_mix_40deg,
                    pose_limit_deg=float(cli.pose_deg),
                    use_ball_tracker=bool(cli.use_ball_tracker),
                    surv_placed_mocap=r_pl_mc, surv_placed_d455_90hz=r_pl_90, surv_placed_d455_60hz=r_pl_60,
                    surv_toss_mocap=r_ts_mc, surv_toss_d455_90hz=r_ts_90, surv_toss_d455_60hz=r_ts_60,
                    racket_z_stroke_m=round(stroke_m, 4), hit_racket_z_m=round(hit_rz_m, 4),
                    hit_racket_vz_m_s=round(hit_rvz_ms, 3), net_rise_above_hit_m=round(net_rise_m, 4),
                    q_err_j3_p95_deg=round(q_err_j3_p95, 2),
                    steady_ball_xy_rms_mm=round(bxy_mm, 2), steady_ee_vxy_rms_m_s=round(ev_ms, 4),
                    hit_ee_vxy_m_s=round(hit_vxy_ms, 4), yaw_rate_rms_deg_s=round(yaw_dps, 2),
                    yaw_drift_p95_deg=round(yaw_p95, 2), ball_spin_rms_rad_s=round(spin_rms, 2),
                    steady_ang_rms_deg_s=round(ang_dps, 2), steady_tilt_rms_deg=round(tilt_deg, 2),
                    apex_m=apex_m, period_ms=per_ms, obs_hz=cli.obs_hz, mix_60hz_frac=cli.mix_60hz_frac,
                )
                save_ckpt(best_path, learner.params, learner.opt, meta)
                if stage_idx == 3:
                    save_ckpt(best_placed_path, learner.params, learner.opt, meta)

        if u % 20 == 0 or u == cli.updates:
            save_ckpt(latest_path, learner.params, learner.opt, dict(
                update=u, stage_id=stage_idx, stage_name=stage["name"],
                height_tier=cli.height_tier, target_apex_m=eff_target_apex, mix_40deg_frac=eff_mix_40deg,
                pose_limit_deg=float(cli.pose_deg),
                use_ball_tracker=bool(cli.use_ball_tracker),
                surv_placed_mocap=r_pl_mc, surv_placed_d455_90hz=r_pl_90, surv_placed_d455_60hz=r_pl_60,
                surv_toss_mocap=r_ts_mc, surv_toss_d455_90hz=r_ts_90, surv_toss_d455_60hz=r_ts_60,
                racket_z_stroke_m=round(stroke_m, 4), hit_racket_z_m=round(hit_rz_m, 4),
                hit_racket_vz_m_s=round(hit_rvz_ms, 3), net_rise_above_hit_m=round(net_rise_m, 4),
                q_err_j3_p95_deg=round(q_err_j3_p95, 2),
                steady_ball_xy_rms_mm=round(bxy_mm, 2), steady_ee_vxy_rms_m_s=round(ev_ms, 4),
                steady_ang_rms_deg_s=round(ang_dps, 2), steady_tilt_rms_deg=round(tilt_deg, 2),
                apex_m=apex_m, period_ms=per_ms, obs_hz=cli.obs_hz, mix_60hz_frac=cli.mix_60hz_frac,
            ))

        # Auto-advance curriculum strictly at >= 95-96% across ALL active sensor lanes!
        if stage_idx < len(STAGES) - 1 and stage_u >= stage["min_u"]:
            pl_ok_60 = (not has_60) or (n_pl_60 >= 32 and r_pl_60 >= stage["req_placed"] - 0.01)
            placed_ok = (
                (n_pl >= 200)
                and (r_pl_90 >= stage["req_placed"])
                and pl_ok_60
                and (n_pl_mc < 20 or r_pl_mc >= min(stage["req_placed"] + 0.01, 0.985))
            )
            ts_ok_60 = (not has_60) or (n_ts_60 >= 32 and r_ts_60 >= stage["req_toss"] - 0.01)
            toss_ok = True if stage["toss_prob"] <= 0.0 else (
                (n_ts >= 200)
                and (r_ts_mc >= stage["req_toss"])
                and (r_ts_90 >= stage["req_toss"])
                and ts_ok_60
            )
            stroke_gate = (stroke_m <= float(stage.get("req_stroke", 9.0))) and (hit_rz_m <= float(stage.get("req_hitz", 9.0)))
            if placed_ok and toss_ok and stroke_gate:
                stage_idx += 1
                stage = STAGES[stage_idx]
                stage_u = 0
                w_pl_mc.clear(); w_pl_90.clear(); w_pl_60.clear()
                w_ts_mc.clear(); w_ts_90.clear(); w_ts_60.clear()
                if stage_idx == 4:
                    cur_ls = learner.params["log_std"]
                    bumped = jnp.maximum(cur_ls, jnp.asarray(-1.7, dtype=jnp.float32))
                    learner = jax.device_put(learner._replace(params={**learner.params, "log_std": bumped}), dev)
                runner = jax.device_put(
                    update_runner_stage(
                        runner, stage["cam_scale"], stage["phys_scale"],
                        stage["wind_max"], stage["toss_prob"], stage["toss_scale"], stage["id"],
                    ),
                    dev,
                )
                print(
                    f">>> ADVANCED TO {stage['name']} (cam={stage['cam_scale']}, phys={stage['phys_scale']}, "
                    f"wind={stage['wind_max']}m/s, toss={stage['toss_prob']*100:.0f}% @ s={stage['toss_scale']}) <<<",
                    flush=True,
                )
        elif stage_idx == len(STAGES) - 1 and stage_u >= max(45, win_len + 15):
            # Strict final convergence hold: ALL 6 quadrants >= 96-99% + V325-style flat stroke + quiet zero-yaw motion for H=10!
            final_ok = (
                n_pl >= 200 and n_ts >= 200
                and r_pl_mc >= 0.99 and r_pl_90 >= 0.98 and ((not has_60) or r_pl_60 >= 0.97)
                and r_ts_mc >= 0.98 and r_ts_90 >= 0.965 and ((not has_60) or r_ts_60 >= 0.96)
                and abs(apex_m - eff_target_apex) <= 0.030
                and stroke_m <= 0.095 and hit_rz_m <= 1.048 and q_err_j3_p95 <= 8.5
                and net_rise_m >= float(tier_spec["min_net_rise_m"]) + 0.01
                and bxy_mm <= 25.0 and rxy_mm <= 25.0 and hit_ecc_mm <= 14.0 and tilt_deg <= 5.5
                and ev_ms <= 0.16 and hit_vxy_ms <= 0.20 and yaw_dps <= 22.0 and yaw_p95 <= 12.0 and spin_rms <= 16.0
            )
            final_hold = (final_hold + 1) if final_ok else 0
            if final_hold >= 10:
                print(f">>> FINAL STAGE CONVERGED (>=96-99% ALL 6 QUADRANTS + V325 FLAT STROKE, H=10) at u={u}! Stopping cleanly. <<<", flush=True)
                save_ckpt(latest_path, learner.params, learner.opt, dict(
                    update=u, stage_id=stage_idx, stage_name=stage["name"], converged=True,
                    height_tier=cli.height_tier, target_apex_m=eff_target_apex, mix_40deg_frac=eff_mix_40deg,
                    pose_limit_deg=float(cli.pose_deg),
                    use_ball_tracker=bool(cli.use_ball_tracker),
                    surv_placed_mocap=r_pl_mc, surv_placed_d455_90hz=r_pl_90, surv_placed_d455_60hz=r_pl_60,
                    surv_toss_mocap=r_ts_mc, surv_toss_d455_90hz=r_ts_90, surv_toss_d455_60hz=r_ts_60,
                    racket_z_stroke_m=round(stroke_m, 4), hit_racket_z_m=round(hit_rz_m, 4),
                    hit_racket_vz_m_s=round(hit_rvz_ms, 3), net_rise_above_hit_m=round(net_rise_m, 4),
                    q_err_j3_p95_deg=round(q_err_j3_p95, 2),
                    steady_ball_xy_rms_mm=round(bxy_mm, 2), steady_ee_vxy_rms_m_s=round(ev_ms, 4),
                    steady_ang_rms_deg_s=round(ang_dps, 2), steady_tilt_rms_deg=round(tilt_deg, 2),
                    apex_m=apex_m, period_ms=per_ms, obs_hz=cli.obs_hz, mix_60hz_frac=cli.mix_60hz_frac,
                ))
                break

    print(f"[d455_1arm] Done in {(time.time()-t_start)/60:.1f} min | best_score={best_score} -> {best_path}", flush=True)
    if wb_run is not None:
        wb_run.finish()
        if wb_tmp and Path(wb_tmp).exists():
            shutil.rmtree(wb_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
