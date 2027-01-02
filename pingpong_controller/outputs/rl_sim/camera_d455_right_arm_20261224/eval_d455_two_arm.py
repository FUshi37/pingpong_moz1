"""Fast batched 60-second evaluation suite for Scheme-A Two-Arm D455 + Human-Toss Policy.

Batches ALL scenarios sharing the same `obs_hz` into ONE single parallel GPU scan
(11 x 64 = 704 envs for 90 Hz; 3 x 64 = 192 envs for 60 Hz) -> ~10x faster!
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))

from pingpong_controller.algorithms.ppo import policy_mean
from pingpong_controller.deployment.d455_ball_tracker import (
    init_ball_tracker_jax,
    step_ball_tracker_jax,
)
from pingpong_controller.simulation.d455_camera_model import (
    D455CameraConfig,
    LEGACY_T_WORLD_IR1,
    SCHEME_A_T_WORLD_IR1,
)
from pingpong_controller.simulation.two_arm_model import build_model
from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
from pingpong_controller.tasks.two_arm_juggling.interface import actor_mean_transform
from pingpong_controller.tasks.two_arm_juggling.spec import FINAL_STAGE, OBS_DIM
from pingpong_controller.training.config import Experiment


def _resolve_cfg(config_path: Path) -> dict:
    if config_path.suffix == ".json":
        return json.loads(config_path.read_text())["training"]
    return Experiment.load(config_path, root=REPO).to_dict()["training"]


def load_policy_params(ckpt_path: Path):
    with ckpt_path.open("rb") as f:
        saved = pickle.load(f)
    if "learner" in saved:
        params = saved["learner"].params if hasattr(saved["learner"], "params") else saved["learner"]["params"]
        train_cfg = saved.get("training_config")
    else:
        params = saved["params"]
        train_cfg = saved.get("training_config")
    return jax.tree.map(jnp.asarray, params), train_cfg, saved


def verify_zero_jax_parity(ckpt_path: Path, params, train_cfg: dict) -> dict:
    from pingpong_controller.deployment.two_arm_numpy_runtime import TwoArmPolicyActor

    actor = TwoArmPolicyActor(ckpt_path)
    rng = np.random.default_rng(20261225)
    obs = rng.normal(0.0, 0.35, size=(256, OBS_DIM)).astype(np.float32)
    obs[:128, -1] = 0.0
    obs[128:, -1] = 1.0
    mt = actor_mean_transform(train_cfg)
    raw_jax = policy_mean(params, jnp.asarray(obs))
    a_jax = np.asarray(mt(raw_jax, jnp.asarray(obs)) if mt is not None else raw_jax)
    a_np = np.stack([actor.policy_mean(obs[i]) for i in range(len(obs))])
    max_diff = float(np.max(np.abs(a_jax - a_np)))

    x1 = obs[0]
    for _ in range(50):
        actor.policy_mean(x1)
    t0 = time.perf_counter()
    for _ in range(1000):
        actor.policy_mean(x1)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 1000.0
    return {"max_abs_diff": max_diff, "cpu_ms_per_step": round(ms_per_step, 4), "pass": max_diff < 1e-5}


def eval_group(
    base_cfg: dict,
    xml_path: Path,
    params,
    group_scenarios: list[dict],
    *,
    obs_hz: float,
    n_per: int,
    horizon_sec: float,
    bank: dict | None,
):
    n_sc = len(group_scenarios)
    n_total = n_sc * n_per
    print(f"[Eval] Running {n_sc} two-arm scenarios x {n_per} envs = {n_total} parallel envs @ {obs_hz:.0f} Hz for {horizon_sec:.0f}s...", flush=True)
    t0 = time.time()

    c = copy.deepcopy(base_cfg)
    c["n_envs"] = int(n_total)
    c["task"]["observation_hz"] = float(obs_hz)
    c["task"]["sim2real_enabled"] = True
    c["task"]["sim2real_episode_duration_s"] = float(horizon_sec)
    c["task"]["d455_camera_enabled"] = True
    c["task"]["sim2real_mix_60hz_enabled"] = False
    c["task"]["sim2real_mix_40deg_frac"] = 0.0
    c["task"]["sim2real_wind_enabled"] = True
    c["task"]["sim2real_human_toss_enabled"] = True
    c["task"]["sim2real_pareto_buckets"] = True
    c["curriculum"]["rehearsal"] = []
    model, ids = build_model(xml_path, c)
    env = TwoArmJuggling(model, ids, c)
    mt = actor_mean_transform(c)

    lane_pattern = np.array([8, 9, 10, 11, 16], dtype=np.int32)
    lanes_list = []
    for sc in group_scenarios:
        if sc["dr_scale"] > 0.0:
            lanes_list.append(lane_pattern[np.arange(n_per) % len(lane_pattern)])
        elif sc["cam_scale"] > 0.0:
            lanes_list.append(np.full(n_per, 4, dtype=np.int32))
        else:
            lanes_list.append(np.zeros(n_per, dtype=np.int32))
    lanes_v = np.concatenate(lanes_list)
    dr_v = np.concatenate([np.full(n_per, sc["dr_scale"], np.float32) for sc in group_scenarios])
    cam_v = np.concatenate([np.full(n_per, sc["cam_scale"], np.float32) for sc in group_scenarios])
    wind_v = np.concatenate([np.full(n_per, sc["wind_max"], np.float32) for sc in group_scenarios])
    tp_v = np.concatenate([np.full(n_per, sc["toss_prob"], np.float32) for sc in group_scenarios])
    ts_v = np.concatenate([np.full(n_per, sc["toss_scale"], np.float32) for sc in group_scenarios])
    bank_v = np.concatenate([np.full(n_per, sc["use_bank"], bool) for sc in group_scenarios])

    dev = jax.devices()[0]
    lanes_j, dr_j, cam_j, wind_j, tp_j, ts_j, bank_j = jax.device_put(
        (jnp.asarray(lanes_v), jnp.asarray(dr_v), jnp.asarray(cam_v), jnp.asarray(wind_v),
         jnp.asarray(tp_v), jnp.asarray(ts_v), jnp.asarray(bank_v)), dev
    )
    sp_v = np.concatenate([np.full(n_per, sc.get("short_pass_prob", 0.0), np.float32) for sc in group_scenarios])
    ov_m = np.zeros((n_total,), dtype=bool)
    ov_kp = np.ones((n_total,), dtype=np.float32)
    ov_kd = np.ones((n_total,), dtype=np.float32)
    ov_damp = np.full((n_total, 2), 0.228086, dtype=np.float32)
    ov_lat = np.full((n_total,), 0.017, dtype=np.float32)
    ov_bx = np.zeros((n_total,), dtype=np.float32)
    ov_by = np.zeros((n_total,), dtype=np.float32)
    ov_bz = np.full((n_total,), -0.012, dtype=np.float32)
    ov_gy_m = np.zeros((n_total,), dtype=bool)
    ov_gy = np.zeros((n_total,), dtype=np.float32)
    cam40_m = np.zeros((n_total,), dtype=bool)
    for k, sc in enumerate(group_scenarios):
        sl = slice(k * n_per, (k + 1) * n_per)
        if sc.get("camera_40deg", False):
            cam40_m[sl] = True
        if sc.get("override_rt_lag", False):
            ov_m[sl] = True
            ov_kp[sl] = float(sc.get("kp_mult", 0.75))
            ov_kd[sl] = float(sc.get("kd_mult", 1.30))
            ov_damp[sl] = np.asarray(sc.get("damp", [0.285, 0.260]), dtype=np.float32)
            ov_lat[sl] = float(sc.get("pipe_latency_s", 0.017))
            ov_bx[sl] = float(sc.get("bias_x_m", 0.0))
            ov_by[sl] = float(sc.get("bias_y_m", 0.0))
            ov_bz[sl] = float(sc.get("bias_z_m", -0.012))
            if "grav_y_m_s2" in sc:
                ov_gy_m[sl] = True
                ov_gy[sl] = float(sc["grav_y_m_s2"])
    (sp_j, ov_m_j, ov_kp_j, ov_kd_j, ov_damp_j, ov_lat_j, ov_bx_j, ov_by_j, ov_bz_j, ov_gy_m_j, ov_gy_j, cam40_j) = jax.device_put(
        (jnp.asarray(sp_v), jnp.asarray(ov_m), jnp.asarray(ov_kp), jnp.asarray(ov_kd),
         jnp.asarray(ov_damp), jnp.asarray(ov_lat), jnp.asarray(ov_bx), jnp.asarray(ov_by), jnp.asarray(ov_bz),
         jnp.asarray(ov_gy_m), jnp.asarray(ov_gy), jnp.asarray(cam40_m)), dev
    )
    keys = jax.random.split(jax.random.PRNGKey(20261225 + int(obs_hz) * 19), n_total)
    stage = jnp.asarray(FINAL_STAGE, dtype=jnp.int32)
    dt_ctrl = float(c["control"]["dt"])
    n_steps = int(round(horizon_sec / dt_ctrl))
    sample_stride = 4

    dummy_res = jnp.zeros((1, 3), dtype=jnp.float32) if bank is None else jnp.asarray(bank["res_xyz"], dtype=jnp.float32)
    dummy_lat = jnp.full((1,), 0.010, dtype=jnp.float32) if (bank is None or "latency_s" not in bank) else jnp.asarray(bank["latency_s"], dtype=jnp.float32)
    dummy_fr = jnp.ones((1,), dtype=jnp.bool_) if bank is None else jnp.asarray(bank["fresh"], dtype=jnp.bool_)
    bank_len = int(dummy_res.shape[0])
    offsets = jnp.asarray((np.arange(n_total) * 613) % bank_len, dtype=jnp.int32)
    cam_cfg = D455CameraConfig(obs_hz=float(obs_hz))
    T_w_33 = jnp.asarray(SCHEME_A_T_WORLD_IR1, dtype=jnp.float32)
    T_w_40 = jnp.asarray(LEGACY_T_WORLD_IR1, dtype=jnp.float32)
    T_per_lane = jnp.where(cam40_j[:, None, None], T_w_40[None, :, :], T_w_33[None, :, :])

    @jax.jit
    def run_all(p):
        st0 = jax.vmap(
            lambda ln, k, drs, cs, wm, tp, ts: env.reset(
                ln, stage, stagger=False, key=k,
                warm_w=jnp.asarray(1.0, dtype=jnp.float32),
                dr_scale=drs, vff_scale=jnp.asarray(1.0, dtype=jnp.float32),
                cam_scale=cs, wind_max=wm, toss_prob=tp, toss_scale=ts,
            )
        )(lanes_j, keys, dr_j, cam_j, wind_j, tp_j, ts_j)
        # Apply deterministic real-robot lag/COR/latency/40deg overrides on stress lanes
        new_kp = jnp.where(ov_m_j[:, None, None], jnp.broadcast_to(ov_kp_j[:, None, None], st0.dr_rmp_kp_mult.shape), st0.dr_rmp_kp_mult)
        new_kd = jnp.where(ov_m_j[:, None, None], jnp.broadcast_to(ov_kd_j[:, None, None], st0.dr_rmp_kd_mult.shape), st0.dr_rmp_kd_mult)
        new_damp = jnp.where(ov_m_j[:, None], ov_damp_j, st0.dr_contact_damp)
        cp = st0.d455_cam_state.params
        new_bias = (
            cp.bias_world
            .at[:, 0].set(jnp.where(ov_m_j, ov_bx_j, cp.bias_world[:, 0]))
            .at[:, 1].set(jnp.where(ov_m_j, ov_by_j, cp.bias_world[:, 1]))
            .at[:, 2].set(jnp.where(ov_m_j, ov_bz_j, cp.bias_world[:, 2]))
        )
        new_grav = st0.dr_gravity.at[:, 1].set(jnp.where(ov_gy_m_j, ov_gy_j, st0.dr_gravity[:, 1]))
        new_lat = jnp.where(ov_m_j, ov_lat_j, cp.pipe_latency_s)
        new_R = jnp.where(cam40_j[:, None, None], T_w_40[:3, :3][None, :, :], cp.R_world_cam)
        new_p = jnp.where(cam40_j[:, None], T_w_40[:3, 3][None, :], cp.p_cam_world)
        new_cam = st0.d455_cam_state._replace(params=cp._replace(bias_world=new_bias, pipe_latency_s=new_lat, R_world_cam=new_R, p_cam_world=new_p))
        st0 = st0._replace(
            dr_short_pass_prob=sp_j, dr_rmp_kp_mult=new_kp, dr_rmp_kd_mult=new_kd,
            dr_contact_damp=new_damp, dr_gravity=new_grav, d455_cam_state=new_cam,
        )
        obs0, _ = jax.vmap(env.observe)(st0)
        bpos0 = st0.data.qpos[:, env.ball_q : env.ball_q + 3]
        pos_ring0 = jnp.broadcast_to(bpos0[:, None, :], (n_total, 8, 3))
        trk_b0 = jax.vmap(init_ball_tracker_jax)(pos_ring0, jnp.zeros((n_total, 8), dtype=jnp.float32))

        def body(carry, step_i):
            st, o, alive, reached_pass, handoffs, self_hits, apex_sum, apex_cnt, steps_alive, zmin, fov_sum, cliff_sum, fail_c, pos_ring, held_p, held_a, trk_b = carry
            raw_a = policy_mean(p, o)
            act = mt(raw_a, o) if mt is not None else raw_a
            nst, no, _, _, done, m = jax.vmap(lambda s_, a_: env.step(s_, a_, stage))(st, act)
            nst = nst._replace(dr_short_pass_prob=sp_j)

            # Physically exact real-hardware log replay onto the simulated ball's own ring + ZOH hold!
            idx = (offsets + step_i) % bank_len
            bpos = nst.data.qpos[:, env.ball_q : env.ball_q + 3]
            p_cam = jnp.einsum("nij,nj->ni", jnp.swapaxes(T_per_lane[:, :3, :3], 1, 2), bpos - T_per_lane[:, :3, 3])
            z_cam = p_cam[:, 2]
            z_safe = jnp.maximum(z_cam, 1e-3)
            u_l = cam_cfg.fx * p_cam[:, 0] / z_safe + cam_cfg.cx
            u_r = cam_cfg.fx * (p_cam[:, 0] - cam_cfg.baseline_m) / z_safe + cam_cfg.cx
            v_l = cam_cfg.fy * p_cam[:, 1] / z_safe + cam_cfg.cy
            m_px = cam_cfg.edge_margin_px
            in_fov = (
                (z_cam > cam_cfg.cliff_hard_min_m)
                & (z_cam < cam_cfg.max_depth_m)
                & (u_l >= m_px) & (u_l <= cam_cfg.width - m_px)
                & (u_r >= m_px) & (u_r <= cam_cfg.width - m_px)
                & (v_l >= m_px) & (v_l <= cam_cfg.height - m_px)
            )
            in_cliff = z_cam < 0.365
            new_ring = jnp.concatenate([bpos[:, None, :], pos_ring[:, :-1, :]], axis=1)
            fr = dummy_fr[idx]
            lat = dummy_lat[idx]
            lag_k = jnp.clip(jnp.rint(lat / dt_ctrl).astype(jnp.int32), 0, 7)
            cap_pos = new_ring[jnp.arange(n_total), lag_k, :]
            new_held_p = jnp.where(fr[:, None], cap_pos + dummy_res[idx], held_p)
            new_held_a = jnp.where(fr, lat, jnp.minimum(held_a + dt_ctrl, 0.25))
            if env.sim2real_ball_tracker_enabled:
                ntrk_b, seen_b, age_b = jax.vmap(lambda t_, mp_, ma_, fr_: step_ball_tracker_jax(t_, mp_, ma_, fr_, dt_ctrl=dt_ctrl))(
                    trk_b, new_held_p, new_held_a, fr
                )
            else:
                ntrk_b, seen_b, age_b = trk_b, new_held_p, new_held_a
            bh_b = jnp.roll(st.ball_history, 1, axis=1).at[:, 0, :].set(seen_b)
            ah_b = jnp.roll(st.age_history + env.dt, 1, axis=1).at[:, 0].set(age_b)
            nst_b = nst._replace(ball_history=bh_b, age_history=ah_b, observed=fr)
            no_b, _ = jax.vmap(env.observe)(nst_b)

            no = jnp.where(bank_j[:, None], no_b, no)
            nst = nst._replace(
                ball_history=jnp.where(bank_j[:, None, None], bh_b, nst.ball_history),
                age_history=jnp.where(bank_j[:, None], ah_b, nst.age_history),
                observed=jnp.where(bank_j, fr, nst.observed),
            )

            term = done & (~(m["successes"] > 0.5))
            still = alive & (~term)
            af = alive.astype(jnp.float32)
            fc_step = m["failure_counts"] * (alive & term).astype(jnp.float32)[:, None]
            # Steady post-warmup stroke, elbow J3 error, AND startup anti-slice / eccentricity traces
            r_z_both = nst.data.site_xpos[:, env.sites, 2]  # (N, 2) [R, L]
            spos_now = nst.data.site_xpos[:, env.sites]
            spos_prev = st.data.site_xpos[:, env.sites]
            smat_now = nst.data.site_xmat[:, env.sites].reshape((n_total, 2, 3, 3))
            smat_prev = st.data.site_xmat[:, env.sites].reshape((n_total, 2, 3, 3))
            rv_r = (spos_now[:, 0, :] - spos_prev[:, 0, :]) / dt_ctrl
            su_vxy_r = jnp.linalg.norm(rv_r[:, :2], axis=-1)
            dR_r = (smat_now[:, 0] - smat_prev[:, 0]) / dt_ctrl
            S_r = jnp.einsum("nij,nkj->nik", dR_r, smat_prev[:, 0])
            su_omg_r = jnp.degrees(jnp.sqrt(
                (0.5 * (S_r[:, 2, 1] - S_r[:, 1, 2])) ** 2
                + (0.5 * (S_r[:, 0, 2] - S_r[:, 2, 0])) ** 2
                + (0.5 * (S_r[:, 1, 0] - S_r[:, 0, 1])) ** 2
                + 1e-12
            ))
            su_tilt_r = jnp.degrees(jnp.arccos(jnp.clip(smat_now[:, 0, 2, 2], -1.0, 1.0)))
            su_rxy_mm = jnp.linalg.norm(spos_now[:, 0, :2] - env.nominal[0, :2][None, :], axis=-1) * 1000.0
            bspin_now = jnp.linalg.norm(nst.data.qvel[:, env.ball_dq + 3 : env.ball_dq + 6], axis=-1)
            q_meas = nst.data.qpos[:, env.qids].reshape((n_total, 2, 7))
            q_err_j3 = jnp.max(jnp.abs(nst.qref[:, :, 3] - q_meas[:, :, 3]), axis=-1) * (180.0 / np.pi)
            st_live = alive & (step_i >= 600) & (nst.phase == 1)
            su_live = alive & (nst.phase == 0)
            trace = (
                st_live,
                su_live,
                r_z_both[:, 0].astype(jnp.float16),
                r_z_both[:, 1].astype(jnp.float16),
                q_err_j3.astype(jnp.float16),
                su_vxy_r.astype(jnp.float16),
                su_omg_r.astype(jnp.float16),
                su_tilt_r.astype(jnp.float16),
                su_rxy_mm.astype(jnp.float16),
                bspin_now.astype(jnp.float16),
                (m["center_sum"] * af[:, None]).astype(jnp.float32),
                (m["center_count"] * af[:, None]).astype(jnp.float32),
                (m["self_center_sum"] * af).astype(jnp.float32),
                (m["self_center_count"] * af).astype(jnp.float32),
            )
            return (
                nst, no, still,
                reached_pass | (alive & (nst.phase == 1)),
                handoffs + m["handoffs"] * af,
                self_hits + m["self_hits"] * af,
                apex_sum + jnp.sum(m["apex_sum"], axis=-1) * af,
                apex_cnt + jnp.sum(m["apex_count"], axis=-1) * af,
                steps_alive + af,
                jnp.where(alive, jnp.minimum(zmin, z_cam), zmin),
                fov_sum + in_fov.astype(jnp.float32) * af,
                cliff_sum + in_cliff.astype(jnp.float32) * af,
                fail_c + fc_step,
                new_ring, new_held_p, new_held_a, ntrk_b,
            ), trace

        init = (
            st0, obs0,
            jnp.ones((n_total,), dtype=jnp.bool_),
            jnp.zeros((n_total,), dtype=jnp.bool_),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.full((n_total,), 9.9, dtype=jnp.float32),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.zeros((n_total,), dtype=jnp.float32),
            jnp.zeros((n_total, 9), dtype=jnp.float32),
            pos_ring0, bpos0, jnp.zeros((n_total,), dtype=jnp.float32), trk_b0,
        )
        fin, traces = jax.lax.scan(body, init, jnp.arange(n_steps, dtype=jnp.int32))
        c_sum_tot = jnp.sum(traces[10], axis=0)
        c_cnt_tot = jnp.sum(traces[11], axis=0)
        sc_sum_tot = jnp.sum(traces[12], axis=0)
        sc_cnt_tot = jnp.sum(traces[13], axis=0)
        return fin[2:13], jax.tree.map(lambda x: x[::sample_stride], traces[:10]), (c_sum_tot, c_cnt_tot, sc_sum_tot, sc_cnt_tot)

    outs_raw, traces_raw, center_raw = jax.device_get(run_all(params))
    outs = [np.asarray(x) for x in outs_raw]
    alive, reached_pass, handoffs, self_hits, apex_sum, apex_cnt, steps_alive, zmin, fov_sum, cliff_sum, fail_c = outs
    tr_st, tr_su, tr_rz_r, tr_rz_l, tr_q3, tr_su_vxy, tr_su_omg, tr_su_tilt, tr_su_rxy, tr_bspin = [np.asarray(x) for x in traces_raw]
    c_sum_tot, c_cnt_tot, sc_sum_tot, sc_cnt_tot = [np.asarray(x) for x in center_raw]
    print(f"[Eval] Completed two-arm {obs_hz:.0f} Hz batch ({n_total} envs x {horizon_sec:.0f}s) in {time.time()-t0:.1f}s!", flush=True)

    _FC_NAMES = ("none", "drop", "h_to", "s_to", "wrong", "safe", "jnt", "forb", "nan")
    results = []
    for k, sc in enumerate(group_scenarios):
        sl = slice(k * n_per, (k + 1) * n_per)
        al = alive[sl]; rp = reached_pass[sl]; ho = handoffs[sl]; sh = self_hits[sl]
        asu = apex_sum[sl]; ac = apex_cnt[sl]; sa = steps_alive[sl]
        zm = zmin[sl]; fs = fov_sum[sl]; cs = cliff_sum[sl]
        fc = np.sum(fail_c[sl], axis=0)
        fc_dict = {_FC_NAMES[i]: int(round(fc[i])) for i in range(1, 9) if fc[i] > 0.5}
        fc_str = " ".join(f"{k2}={v2}" for k2, v2 in fc_dict.items()) or "clean"
        surv_pct = float(np.mean(al) * 100.0)
        pass_pct = float(np.mean(rp) * 100.0)
        mean_ho = float(np.mean(ho))
        mean_sh = float(np.mean(sh))
        tot_a = float(np.sum(ac))
        apex_m = float(np.sum(asu) / max(tot_a, 1.0))
        t_fly_ms = 2.0 * np.sqrt(2.0 * max(apex_m - 0.9935, 0.05) / 9.81) * 1000.0 if tot_a > 0 else 0.0
        mean_sec = float(np.mean(sa) * dt_ctrl)
        zmin_p5_mm = float(np.percentile(zm, 5) * 1000.0)
        zmin_abs_mm = float(np.min(zm) * 1000.0)
        fov_pct = float(np.sum(fs) / max(np.sum(sa), 1.0) * 100.0)
        cliff_pct = float(np.sum(cs) / max(np.sum(sa), 1.0) * 100.0)
        st_sub = tr_st[:, sl]
        su_sub = tr_su[:, sl]
        rz_r_sub = tr_rz_r[:, sl][st_sub].astype(np.float32)
        rz_l_sub = tr_rz_l[:, sl][st_sub].astype(np.float32)
        su_rz_r_sub = tr_rz_r[:, sl][su_sub].astype(np.float32)
        q3_sub = tr_q3[:, sl][st_sub].astype(np.float32)
        stroke_r = float(np.percentile(rz_r_sub, 95) - np.percentile(rz_r_sub, 5)) if rz_r_sub.size >= 32 else 0.0
        stroke_l = float(np.percentile(rz_l_sub, 95) - np.percentile(rz_l_sub, 5)) if rz_l_sub.size >= 32 else 0.0
        su_rz_max = float(np.max(su_rz_r_sub)) if su_rz_r_sub.size >= 8 else 0.97
        su_rz_p95 = float(np.percentile(su_rz_r_sub, 95)) if su_rz_r_sub.size >= 8 else 0.97
        su_rz_med = float(np.median(su_rz_r_sub)) if su_rz_r_sub.size >= 8 else 0.97
        su_vxy_sub = tr_su_vxy[:, sl][su_sub].astype(np.float32)
        su_omg_sub = tr_su_omg[:, sl][su_sub].astype(np.float32)
        su_tilt_sub = tr_su_tilt[:, sl][su_sub].astype(np.float32)
        su_rxy_sub = tr_su_rxy[:, sl][su_sub].astype(np.float32)
        su_spin_sub = tr_bspin[:, sl][su_sub].astype(np.float32)
        pa_spin_sub = tr_bspin[:, sl][st_sub].astype(np.float32)
        su_vxy_rms = float(np.sqrt(np.mean(su_vxy_sub ** 2))) if su_vxy_sub.size >= 8 else 0.0
        su_omg_rms = float(np.sqrt(np.mean(su_omg_sub ** 2))) if su_omg_sub.size >= 8 else 0.0
        su_tilt_rms = float(np.sqrt(np.mean(su_tilt_sub ** 2))) if su_tilt_sub.size >= 8 else 0.0
        su_rxy_rms = float(np.sqrt(np.mean(su_rxy_sub ** 2))) if su_rxy_sub.size >= 8 else 0.0
        su_spin_rms = float(np.sqrt(np.mean(su_spin_sub ** 2))) if su_spin_sub.size >= 8 else 0.0
        pa_spin_rms = float(np.sqrt(np.mean(pa_spin_sub ** 2))) if pa_spin_sub.size >= 32 else 0.0
        center_r_mm = float(np.sum(c_sum_tot[sl, 0]) / max(np.sum(c_cnt_tot[sl, 0]), 1.0) * 1000.0)
        center_l_mm = float(np.sum(c_sum_tot[sl, 1]) / max(np.sum(c_cnt_tot[sl, 1]), 1.0) * 1000.0)
        self_ctr_mm = float(np.sum(sc_sum_tot[sl]) / max(np.sum(sc_cnt_tot[sl]), 1.0) * 1000.0)
        rz_mean = float(0.5 * (rz_r_sub.mean() + rz_l_sub.mean())) if rz_r_sub.size >= 32 else 0.97
        q3_p95 = float(np.percentile(q3_sub, 95)) if q3_sub.size >= 32 else 0.0
        res = dict(
            name=sc["name"], n_envs=n_per, horizon_s=horizon_sec, obs_hz=obs_hz,
            surv_pct=round(surv_pct, 2), reached_passing_pct=round(pass_pct, 2),
            mean_surv_s=round(mean_sec, 2), mean_handoffs=round(mean_ho, 1),
            mean_self_hits=round(mean_sh, 1), apex_m=round(apex_m, 4),
            net_rise_above_mean_racket_m=round(apex_m - rz_mean, 4),
            racket_z_stroke_r_m=round(stroke_r, 4),
            racket_z_stroke_l_m=round(stroke_l, 4),
            startup_right_z_max_m=round(su_rz_max, 4),
            startup_right_z_p95_m=round(su_rz_p95, 4),
            startup_right_z_med_m=round(su_rz_med, 4),
            startup_vxy_rms_m_s=round(su_vxy_rms, 3),
            startup_omg_rms_deg_s=round(su_omg_rms, 1),
            startup_tilt_rms_deg=round(su_tilt_rms, 2),
            startup_rxy_rms_mm=round(su_rxy_rms, 1),
            startup_spin_rms_rad_s=round(su_spin_rms, 1),
            startup_center_mm=round(self_ctr_mm, 1),
            passing_center_r_mm=round(center_r_mm, 1),
            passing_center_l_mm=round(center_l_mm, 1),
            passing_spin_rms_rad_s=round(pa_spin_rms, 1),
            q_err_j3_p95_deg=round(q3_p95, 2),
            est_flight_ms=round(float(t_fly_ms), 1),
            z_cam_p5_mm=round(zmin_p5_mm, 1), z_cam_min_mm=round(zmin_abs_mm, 1),
            in_fov_pct=round(fov_pct, 2), cliff_drop_pct=round(cliff_pct, 3),
            failure_counts=fc_dict,
        )
        results.append(res)
        print(
            f"  [{sc['name']:30s}] surv={surv_pct:5.1f}% pass={pass_pct:5.1f}% t={mean_sec:4.1f}s "
            f"ho={mean_ho:5.1f} | apex={apex_m:.3f}m suZ={su_rz_max:.3f}/{su_rz_p95:.3f}m "
            f"su[rXY={su_rxy_rms:4.1f}mm vxy={su_vxy_rms:.2f} omg={su_omg_rms:4.0f} spn={su_spin_rms:4.1f} ctr={self_ctr_mm:4.1f}] "
            f"paCtr={center_r_mm:4.1f}/{center_l_mm:4.1f}mm j3p95={q3_p95:4.1f}d fov={fov_pct:5.1f}% | [{fc_str}]",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO / "configs/training/versions/two_arm_d455_scheme_a.toml")
    ap.add_argument("--xml", type=Path, default=REPO / "pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--horizon-sec", type=float, default=60.0)
    ap.add_argument("--force-env-config", action="store_true",
                    help="Override checkpoint's saved task DR config with --config for strict apples-to-apples eval.")
    cli = ap.parse_args()

    dev = jax.devices()[0]
    params, saved_cfg, _ = load_policy_params(cli.ckpt)
    params = jax.device_put(params, dev)
    if cli.force_env_config:
        env_cfg = _resolve_cfg(cli.config)
        cfg = copy.deepcopy(saved_cfg) if saved_cfg is not None else copy.deepcopy(env_cfg)
        for k, v in env_cfg["task"].items():
            if k.startswith("sim2real_"):
                cfg["task"][k] = copy.deepcopy(v)
    else:
        cfg = saved_cfg if saved_cfg is not None else _resolve_cfg(cli.config)
    parity = verify_zero_jax_parity(cli.ckpt, params, cfg)
    print(f"[Parity] max_abs_diff={parity['max_abs_diff']:.2e}, cpu_ms/step={parity['cpu_ms_per_step']} ms, pass={parity['pass']}", flush=True)

    bank_path = REPO / "pingpong_controller/outputs/rl_sim/camera_d455_right_arm_20261224/real_d455_residual_bank.npz"
    bank = dict(np.load(bank_path)) if bank_path.exists() else None

    sc_90 = [
        dict(name="P1_placed_mocap_clean",      dr_scale=0.00, cam_scale=0.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P2_placed_d455_90hz_calm",   dr_scale=0.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P3_placed_d455_90hz_s125",   dr_scale=0.00, cam_scale=1.25, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P4_placed_d455_rt_w08",      dr_scale=1.00, cam_scale=1.00, wind_max=0.8, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P5_placed_d455_rt_w12",      dr_scale=1.00, cam_scale=1.00, wind_max=1.2, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P5b_placed_d455_sp20_stress",dr_scale=1.00, cam_scale=1.00, wind_max=0.8, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.20, use_bank=False),
        dict(name="P_real_twin_lag_latency",    dr_scale=1.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False,
             override_rt_lag=True, kp_mult=0.75, kd_mult=1.30, damp=[0.285, 0.260], pipe_latency_s=0.017, bias_z_m=-0.012, camera_40deg=False),
        dict(name="P_real_twin_40deg_fov",      dr_scale=1.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False,
             override_rt_lag=True, kp_mult=0.75, kd_mult=1.30, damp=[0.285, 0.260], pipe_latency_s=0.017, bias_z_m=-0.012, camera_40deg=True),
        dict(name="P_dec31_real_twin_40deg",    dr_scale=1.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False,
             override_rt_lag=True, kp_mult=0.95, kd_mult=1.05, damp=[0.190, 0.315], pipe_latency_s=0.009, bias_x_m=-0.012, bias_y_m=0.001, bias_z_m=-0.027, grav_y_m_s2=0.40, camera_40deg=True),
        dict(name="P_dec31_hard_asym_40deg",    dr_scale=1.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.15, use_bank=False,
             override_rt_lag=True, kp_mult=0.90, kd_mult=1.12, damp=[0.175, 0.355], pipe_latency_s=0.012, bias_x_m=-0.018, bias_y_m=0.004, bias_z_m=-0.033, grav_y_m_s2=0.45, camera_40deg=True),
        dict(name="P6_placed_real_res_replay",  dr_scale=1.00, cam_scale=0.00, wind_max=0.8, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=True),
        dict(name="T0_toss_gen_d455_90hz",      dr_scale=1.00, cam_scale=1.00, wind_max=0.8, toss_prob=1.0, toss_scale=0.35, short_pass_prob=0.00, use_bank=False),
        dict(name="T1_toss_mod_mocap",          dr_scale=0.50, cam_scale=0.00, wind_max=0.0, toss_prob=1.0, toss_scale=0.70, short_pass_prob=0.00, use_bank=False),
        dict(name="T2_toss_mod_d455_90hz",      dr_scale=1.00, cam_scale=1.00, wind_max=0.8, toss_prob=1.0, toss_scale=0.70, short_pass_prob=0.00, use_bank=False),
        dict(name="T3_toss_full_mocap",         dr_scale=0.50, cam_scale=0.00, wind_max=0.0, toss_prob=1.0, toss_scale=1.00, short_pass_prob=0.00, use_bank=False),
        dict(name="T4_toss_full_d455_90hz",     dr_scale=1.00, cam_scale=1.00, wind_max=1.0, toss_prob=1.0, toss_scale=1.00, short_pass_prob=0.00, use_bank=False),
    ]
    if bank is None:
        sc_90 = [s for s in sc_90 if not s["use_bank"]]
    sc_60 = [
        dict(name="P7_placed_d455_60hz_calm",   dr_scale=0.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P8_placed_d455_60hz_rt_w08", dr_scale=1.00, cam_scale=1.00, wind_max=0.8, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False),
        dict(name="P_dec31_60hz_40deg",         dr_scale=1.00, cam_scale=1.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, short_pass_prob=0.00, use_bank=False,
             override_rt_lag=True, kp_mult=0.95, kd_mult=1.05, damp=[0.190, 0.315], pipe_latency_s=0.009, bias_x_m=-0.012, bias_y_m=0.001, bias_z_m=-0.027, grav_y_m_s2=0.40, camera_40deg=True),
        dict(name="T5_toss_full_d455_60hz",     dr_scale=1.00, cam_scale=1.00, wind_max=0.8, toss_prob=1.0, toss_scale=1.00, short_pass_prob=0.00, use_bank=False),
    ]

    results = []
    results.extend(eval_group(cfg, cli.xml, params, sc_90, obs_hz=90.0, n_per=cli.n_envs, horizon_sec=cli.horizon_sec, bank=bank))
    results.extend(eval_group(cfg, cli.xml, params, sc_60, obs_hz=60.0, n_per=cli.n_envs, horizon_sec=cli.horizon_sec, bank=bank))

    by_name = {r["name"]: r for r in results}
    acceptance = {}
    if "P2_placed_d455_90hz_calm" in by_name and "P_real_twin_lag_latency" in by_name:
        p2, prt = by_name["P2_placed_d455_90hz_calm"], by_name["P_real_twin_lag_latency"]
        gap_cm = round((prt["apex_m"] - p2["apex_m"]) * 100.0, 2)
        acceptance = {
            "p2_surv_pct": p2["surv_pct"],
            "p2_apex_m": p2["apex_m"],
            "p1_startup_rz_max_m": by_name.get("P1_placed_mocap_clean", {}).get("startup_right_z_max_m"),
            "p2_startup_rz_max_m": p2["startup_right_z_max_m"],
            "p2_startup_rz_p95_m": p2["startup_right_z_p95_m"],
            "p2_startup_rxy_rms_mm": p2["startup_rxy_rms_mm"],
            "p2_startup_vxy_rms_m_s": p2["startup_vxy_rms_m_s"],
            "p2_startup_omg_rms_deg_s": p2["startup_omg_rms_deg_s"],
            "p2_startup_spin_rms_rad_s": p2["startup_spin_rms_rad_s"],
            "p2_startup_center_mm": p2["startup_center_mm"],
            "p2_passing_center_r_mm": p2["passing_center_r_mm"],
            "p2_passing_center_l_mm": p2["passing_center_l_mm"],
            "p2_stroke_r_m": p2["racket_z_stroke_r_m"],
            "p2_stroke_l_m": p2["racket_z_stroke_l_m"],
            "p2_q_err_j3_p95_deg": p2["q_err_j3_p95_deg"],
            "rt_lag_surv_pct": prt["surv_pct"],
            "rt_lag_apex_m": prt["apex_m"],
            "apex_gap_rt_minus_p2_cm": gap_cm,
            "apex_gap_pass_le_2p5cm": abs(gap_cm) <= 2.5,
            "rt_40deg_surv_pct": by_name.get("P_real_twin_40deg_fov", {}).get("surv_pct"),
            "rt_40deg_in_fov_pct": by_name.get("P_real_twin_40deg_fov", {}).get("in_fov_pct"),
            "dec31_real_twin_40deg_surv_pct": by_name.get("P_dec31_real_twin_40deg", {}).get("surv_pct"),
            "dec31_hard_asym_40deg_surv_pct": by_name.get("P_dec31_hard_asym_40deg", {}).get("surv_pct"),
            "dec31_60hz_40deg_surv_pct": by_name.get("P_dec31_60hz_40deg", {}).get("surv_pct"),
        }
        print(f"[Acceptance] {json.dumps(acceptance)}", flush=True)

    report = {"checkpoint": str(cli.ckpt), "zero_jax_parity": parity, "acceptance_summary": acceptance, "scenarios": results}
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(report, indent=2))
    print(f"Saved two-arm evaluation report -> {cli.out}")


if __name__ == "__main__":
    main()
