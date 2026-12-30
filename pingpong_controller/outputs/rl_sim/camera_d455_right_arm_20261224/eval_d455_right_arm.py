"""Fast batched 60-second evaluation suite for Scheme-A Right-Arm D455 + Human-Toss Policy.

Batches ALL scenarios sharing the same `obs_hz` into ONE single parallel GPU scan
(11 x 64 = 704 envs for 90 Hz; 3 x 64 = 192 envs for 60 Hz) -> ~10x faster than sequential!
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))

from migrated_stack import load_migrated_v325_stack, setup_sys_path
setup_sys_path()

from pingpong_controller.deployment.d455_ball_tracker import (
    init_ball_tracker_jax,
    step_ball_tracker_jax,
)
from pingpong_controller.deployment.d455_right_arm_runtime import (
    apply_actor_numpy,
    load_actor_weights_numpy,
)
from pingpong_controller.simulation.d455_camera_model import (
    LEGACY_T_WORLD_IR1,
    SCHEME_A_T_WORLD_IR1,
)
from train_d455_right_arm import build_scheme_a_env


def verify_zero_jax_parity(stack, ckpt_path: Path, params) -> dict:
    pi_np = load_actor_weights_numpy(ckpt_path)
    rng = np.random.default_rng(20261225)
    obs = rng.normal(0.0, 0.4, size=(256, 120)).astype(np.float32)
    obs[:, 114:120] = 0.0
    a_jax = np.asarray(stack.ppo.policy_mean(params, jnp.asarray(obs)))
    a_np = apply_actor_numpy(pi_np, obs)
    max_diff = float(np.max(np.abs(a_jax - a_np)))
    x1 = obs[0]
    for _ in range(50):
        apply_actor_numpy(pi_np, x1)
    t0 = time.perf_counter()
    for _ in range(1000):
        apply_actor_numpy(pi_np, x1)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 1000.0
    return {"max_abs_diff": max_diff, "cpu_ms_per_step": round(ms_per_step, 4), "pass": max_diff < 1e-5}


def _set_per_lane_fields(st, *, cam_scale, phys_scale, wind_max, toss_prob, toss_scale):
    def _walk(node):
        f = getattr(node, "_fields", ())
        upd = {}
        if "core" in f:
            upd["core"] = _walk(node.core)
        if "curr_cam_scale" in f:
            upd["curr_cam_scale"] = cam_scale
        if "curr_phys_scale" in f:
            upd["curr_phys_scale"] = phys_scale
        if "curr_toss_prob" in f:
            upd["curr_toss_prob"] = toss_prob
        if "curr_toss_scale" in f:
            upd["curr_toss_scale"] = toss_scale
        if "active_max_speed" in f:
            upd["active_max_speed"] = wind_max
        return node._replace(**upd) if upd else node
    return _walk(st)


def eval_group(stack, params, group_scenarios: list[dict], *, obs_hz: float, n_per: int, horizon_sec: float, pose_deg: float, use_ball_tracker: bool, bank: dict | None):
    n_sc = len(group_scenarios)
    n_total = n_sc * n_per
    print(f"[Eval] Running {n_sc} scenarios x {n_per} envs = {n_total} parallel envs @ {obs_hz:.0f} Hz (tracker={use_ball_tracker}) for {horizon_sec:.0f}s...", flush=True)
    t0 = time.time()

    cam_v = np.concatenate([np.full(n_per, sc["cam_scale"], np.float32) for sc in group_scenarios])
    phys_v = np.concatenate([np.full(n_per, sc["phys_scale"], np.float32) for sc in group_scenarios])
    wind_v = np.concatenate([np.full(n_per, sc["wind_max"], np.float32) for sc in group_scenarios])
    tp_v = np.concatenate([np.full(n_per, sc["toss_prob"], np.float32) for sc in group_scenarios])
    ts_v = np.concatenate([np.full(n_per, sc["toss_scale"], np.float32) for sc in group_scenarios])
    bank_v = np.concatenate([np.full(n_per, sc["use_bank"], bool) for sc in group_scenarios])

    # Optional per-scenario deterministic real-robot lag/COR/latency/40deg overrides
    t_cam_v = np.zeros((n_total, 4, 4), dtype=np.float32)
    override_mask = np.zeros((n_total,), dtype=bool)
    ov_kp = np.ones((n_total,), dtype=np.float32)
    ov_kd = np.ones((n_total,), dtype=np.float32)
    ov_damp = np.full((n_total,), 0.228086, dtype=np.float32)
    ov_lat = np.full((n_total,), 0.017, dtype=np.float32)
    ov_bz = np.full((n_total,), -0.012, dtype=np.float32)
    for k, sc in enumerate(group_scenarios):
        sl = slice(k * n_per, (k + 1) * n_per)
        t_cam_v[sl] = np.asarray(LEGACY_T_WORLD_IR1 if sc.get("camera_40deg", False) else SCHEME_A_T_WORLD_IR1, dtype=np.float32)
        if sc.get("override_rt_lag", False):
            override_mask[sl] = True
            ov_kp[sl] = float(sc.get("kp_mult", 0.75))
            ov_kd[sl] = float(sc.get("kd_mult", 1.30))
            ov_damp[sl] = float(sc.get("damp", 0.285))
            ov_lat[sl] = float(sc.get("pipe_latency_s", 0.017))
            ov_bz[sl] = float(sc.get("bias_z_m", -0.012))

    stage0 = dict(id=6, name="batched_eval", cam_scale=1.0, phys_scale=0.85, wind_max=1.4, toss_prob=0.0, toss_scale=0.0)
    tiers = np.ones((n_total,), dtype=np.int32)
    env, _, _ = build_scheme_a_env(
        stack, n_envs=n_total, obs_hz=obs_hz, stage0=stage0,
        horizon_sec=horizon_sec, pose_deg=pose_deg, lane_tiers=tiers,
        use_ball_tracker=use_ball_tracker, T_world_ir1_per_lane=t_cam_v,
    )

    dev = jax.devices()[0]
    keys = jax.random.split(jax.random.PRNGKey(20261225 + int(obs_hz) * 17), n_total)
    keys2 = jax.vmap(lambda k: jax.random.fold_in(k, 888777))(keys)
    (cam_j, phys_j, wind_j, tp_j, ts_j, bank_j,
     ov_m_j, ov_kp_j, ov_kd_j, ov_damp_j, ov_lat_j, ov_bz_j) = jax.device_put(
        (jnp.asarray(cam_v), jnp.asarray(phys_v), jnp.asarray(wind_v),
         jnp.asarray(tp_v), jnp.asarray(ts_v), jnp.asarray(bank_v),
         jnp.asarray(override_mask), jnp.asarray(ov_kp), jnp.asarray(ov_kd),
         jnp.asarray(ov_damp), jnp.asarray(ov_lat), jnp.asarray(ov_bz)), dev
    )

    dummy_res = jnp.zeros((1, 3), dtype=jnp.float32) if bank is None else jnp.asarray(bank["res_xyz"], dtype=jnp.float32)
    dummy_lat = jnp.full((1,), 0.010, dtype=jnp.float32) if (bank is None or "latency_s" not in bank) else jnp.asarray(bank["latency_s"], dtype=jnp.float32)
    dummy_fr = jnp.ones((1,), dtype=jnp.bool_) if bank is None else jnp.asarray(bank["fresh"], dtype=jnp.bool_)
    bank_len = int(dummy_res.shape[0])
    offsets = jnp.asarray((np.arange(n_total) * 537) % bank_len, dtype=jnp.int32)
    n_steps = int(round(horizon_sec / 0.005))
    # Subsample steady distribution traces every 4 ticks (50 Hz) for exact p5/p95 stroke & J3 q_err quantiles
    sample_stride = 4

    @jax.jit
    def run_all(p):
        st0, o0 = env.reset(keys)
        st1 = _set_per_lane_fields(st0, cam_scale=cam_j, phys_scale=phys_j, wind_max=wind_j, toss_prob=tp_j, toss_scale=ts_j)
        st, obs = env.reset_done(st1, o0, jnp.ones((n_total,), dtype=jnp.bool_), keys2)

        # Apply deterministic real-robot lag/COR/latency overrides on designated stress lanes
        c_core = st.core
        c_upd = {}
        if env.nominal_rmp_kp is not None and hasattr(c_core, "rmp_jnt_kp"):
            c_upd["rmp_jnt_kp"] = jnp.where(ov_m_j[:, None], env.nominal_rmp_kp[None, :] * ov_kp_j[:, None], c_core.rmp_jnt_kp)
        if env.nominal_rmp_kd is not None and hasattr(c_core, "rmp_jnt_kd"):
            c_upd["rmp_jnt_kd"] = jnp.where(ov_m_j[:, None], env.nominal_rmp_kd[None, :] * ov_kd_j[:, None], c_core.rmp_jnt_kd)
        if hasattr(c_core.model, "pair_solref") and c_core.model.pair_solref.ndim == 3 and c_core.model.pair_solref.shape[1] > env.pair_id:
            old_d = c_core.model.pair_solref[:, env.pair_id, 1]
            c_upd["model"] = c_core.model.replace(
                pair_solref=c_core.model.pair_solref.at[:, env.pair_id, 1].set(jnp.where(ov_m_j, ov_damp_j, old_d))
            )
        if c_upd:
            c_core = c_core._replace(**c_upd)
        cp = st.cam_state.params
        new_bias = cp.bias_world.at[:, 2].set(jnp.where(ov_m_j, ov_bz_j, cp.bias_world[:, 2]))
        new_lat = jnp.where(ov_m_j, ov_lat_j, cp.pipe_latency_s)
        new_cam_st = st.cam_state._replace(params=cp._replace(bias_world=new_bias, pipe_latency_s=new_lat))
        st = st._replace(core=c_core, cam_state=new_cam_st)

        bpos0, _ = env._ball_pos_vel(st.core)
        pos_ring0 = jnp.broadcast_to(bpos0[:, None, :], (n_total, 8, 3))
        trk_b0 = jax.vmap(init_ball_tracker_jax)(pos_ring0, jnp.zeros((n_total, 8), dtype=jnp.float32))

        def body(carry, step_i):
            (s, o, alive, hits_f, apex_sum, period_sum, f_cnt, zmin, fov_sum, cliff_sum, steps_alive,
             st_cnt, bxy_sq, rxy_sq, rz_sum, ev_sq, ang_sq, yaw_sq, spin_sq, tlt_sq, ctr_sum, hit_ev_sum,
             c_hit_cnt, c_rz_sum, c_rvz_sum, c_vxy_sum,
             pos_ring, held_p, held_a, trk_b) = carry
            act = stack.ppo.policy_mean(p, o)
            ns, no, _, _, m = env.step(s, act)

            # Physically exact real-hardware log replay: replay real (fresh, latency_s, pure capture-time sensor_err)
            # onto the SIMULATED ball's own trajectory ring + ZOH hold (+ causal tracker when enabled)!
            idx = (offsets + step_i) % bank_len
            bpos, _ = env._ball_pos_vel(ns.core)
            new_ring = jnp.concatenate([bpos[:, None, :], pos_ring[:, :-1, :]], axis=1)
            fr = dummy_fr[idx]
            lat = dummy_lat[idx]
            lag_k = jnp.clip(jnp.rint(lat / 0.005).astype(jnp.int32), 0, 7)
            cap_pos = new_ring[jnp.arange(n_total), lag_k, :]
            new_held_p = jnp.where(fr[:, None], cap_pos + dummy_res[idx], held_p)
            new_held_a = jnp.where(fr, lat, jnp.minimum(held_a + 0.005, 0.25))
            if use_ball_tracker:
                ntrk_b, seen_b, age_b = jax.vmap(
                    lambda t_, mp_, ma_, fr_: step_ball_tracker_jax(t_, mp_, ma_, fr_, dt_ctrl=0.005)
                )(trk_b, new_held_p, new_held_a, fr)
            else:
                ntrk_b, seen_b, age_b = trk_b, new_held_p, new_held_a
            h8p_b = jnp.concatenate([seen_b[:, None, :], s.hist8_pos[:, :-1, :]], axis=1)
            h8a_b = jnp.concatenate([age_b[:, None], s.hist8_age[:, :-1]], axis=1)
            wrp_b = jnp.concatenate([seen_b[:, None, :], s.wind_ring_pos[:, :-1, :]], axis=1)
            wra_b = jnp.concatenate([age_b[:, None], s.wind_ring_age[:, :-1] + 0.005], axis=1)
            wrv_b = jnp.concatenate([jnp.ones((n_total, 1), dtype=jnp.bool_), s.wind_ring_valid[:, :-1]], axis=1)
            no_b = env._build_actor_obs(ns.clean_obs, h8p_b, h8a_b, jnp.ones((n_total,), dtype=jnp.bool_), wrp_b, wra_b, wrv_b)

            no = jnp.where(bank_j[:, None], no_b, no)
            ns = ns._replace(
                hist8_pos=jnp.where(bank_j[:, None, None], h8p_b, ns.hist8_pos),
                hist8_age=jnp.where(bank_j[:, None], h8a_b, ns.hist8_age),
                wind_ring_pos=jnp.where(bank_j[:, None, None], wrp_b, ns.wind_ring_pos),
                wind_ring_age=jnp.where(bank_j[:, None], wra_b, ns.wind_ring_age),
                wind_ring_valid=jnp.where(bank_j[:, None], wrv_b, ns.wind_ring_valid),
            )

            term = m["terminated"] > 0.5
            still = alive & (~term)
            a_f = alive.astype(jnp.float32)
            nh = m["new_hit"] * a_f
            fe = m["d455/flight_apex_event"] * a_f
            new_zmin = jnp.where(alive, jnp.minimum(zmin, m["d455/z_cam_min_m"]), zmin)
            # Steady post-warmup flag (t >= 3.0s) for exact stroke & tracking-error quantiles
            st_live = (m["d455/steady_mask"] > 0.5) & alive & (step_i >= 600)
            c_ev = m["d455/contact_hit_event"] * (alive & (step_i >= 600)).astype(jnp.float32)
            trace = (
                st_live,
                m["d455/steady_racket_z_val"].astype(jnp.float16),
                m["d455/steady_racket_vz_val"].astype(jnp.float16),
                m["d455/steady_q_err_j3_deg"].astype(jnp.float16),
                m["d455/steady_yaw_err_deg"].astype(jnp.float16),
            )
            return (
                ns, no, still,
                hits_f + nh,
                apex_sum + m["d455/flight_apex_z_sum_m"] * a_f,
                period_sum + m["d455/flight_period_sum_s"] * a_f,
                f_cnt + fe,
                new_zmin,
                fov_sum + m["d455/in_fov_rate"] * a_f,
                cliff_sum + m["d455/cliff_drop_rate"] * a_f,
                steps_alive + a_f,
                st_cnt + m["d455/steady_mask"] * a_f,
                bxy_sq + m["d455/steady_ball_xy_sq"] * a_f,
                rxy_sq + m["d455/steady_racket_xy_sq"] * a_f,
                rz_sum + m["d455/steady_racket_z_sum"] * a_f,
                ev_sq + m["d455/steady_ee_vxy_sq"] * a_f,
                ang_sq + m["d455/steady_ang_sq"] * a_f,
                yaw_sq + m["d455/steady_yaw_rate_sq"] * a_f,
                spin_sq + m["d455/steady_ball_spin_sq"] * a_f,
                tlt_sq + m["d455/steady_tilt_sq"] * a_f,
                ctr_sum + m["hit_contact_center_dist_sum"] * a_f,
                hit_ev_sum + m["hit_event_count"] * a_f,
                c_hit_cnt + c_ev,
                c_rz_sum + m["d455/hit_racket_z_sum_m"] * (alive & (step_i >= 600)).astype(jnp.float32),
                c_rvz_sum + m["d455/hit_racket_vz_sum_m_s"] * (alive & (step_i >= 600)).astype(jnp.float32),
                c_vxy_sum + m["d455/hit_ee_vxy_sum_m_s"] * (alive & (step_i >= 600)).astype(jnp.float32),
                new_ring, new_held_p, new_held_a, ntrk_b,
            ), trace

        z0 = jnp.zeros((n_total,), dtype=jnp.float32)
        init = (
            st, obs,
            jnp.ones((n_total,), dtype=jnp.bool_),
            z0, z0, z0, z0,
            jnp.full((n_total,), 9.9, dtype=jnp.float32),
            z0, z0, z0,
            z0, z0, z0, z0, z0, z0, z0, z0, z0, z0, z0,
            z0, z0, z0, z0,
            pos_ring0, bpos0, z0, trk_b0,
        )
        fin, traces = jax.lax.scan(body, init, jnp.arange(n_steps, dtype=jnp.int32))
        traces_sub = jax.tree.map(lambda x: x[::sample_stride], traces)
        return fin[2:26], traces_sub

    outs_raw, traces_raw = jax.device_get(run_all(params))
    outs = [np.asarray(x) for x in outs_raw]
    (alive, hits_f, apex_sum, period_sum, f_cnt, zmin, fov_sum, cliff_sum, steps_alive,
     st_cnt, bxy_sq, rxy_sq, rz_sum, ev_sq, ang_sq, yaw_sq, spin_sq, tlt_sq, ctr_sum, hit_ev_sum,
     c_hit_cnt, c_rz_sum, c_rvz_sum, c_vxy_sum) = outs
    tr_st, tr_rz, tr_rvz, tr_q3, tr_yaw = [np.asarray(x) for x in traces_raw]
    print(f"[Eval] Completed {obs_hz:.0f} Hz batch ({n_total} envs x {horizon_sec:.0f}s) in {time.time()-t0:.1f}s!", flush=True)

    results = []
    for k, sc in enumerate(group_scenarios):
        sl = slice(k * n_per, (k + 1) * n_per)
        al = alive[sl]; hf = hits_f[sl]; asu = apex_sum[sl]; psu = period_sum[sl]
        fc = f_cnt[sl]; zm = zmin[sl]; fs = fov_sum[sl]; cs = cliff_sum[sl]; sa = steps_alive[sl]
        sc_tot = float(np.sum(st_cnt[sl]))
        bxy_rms_mm = float(np.sqrt(np.sum(bxy_sq[sl]) / max(sc_tot, 1.0)) * 1000.0)
        rxy_rms_mm = float(np.sqrt(np.sum(rxy_sq[sl]) / max(sc_tot, 1.0)) * 1000.0)
        rz_mean_m = float(np.sum(rz_sum[sl]) / max(sc_tot, 1.0))
        ev_rms_ms = float(np.sqrt(np.sum(ev_sq[sl]) / max(sc_tot, 1.0)))
        ang_rms_dps = float(np.degrees(np.sqrt(np.sum(ang_sq[sl]) / max(sc_tot, 1.0))))
        yaw_rms_dps = float(np.degrees(np.sqrt(np.sum(yaw_sq[sl]) / max(sc_tot, 1.0))))
        spin_rms = float(np.sqrt(np.sum(spin_sq[sl]) / max(sc_tot, 1.0)))
        tlt_rms_deg = float(np.degrees(np.sqrt(np.sum(tlt_sq[sl]) / max(sc_tot, 1.0))))
        ctr_mm = float(np.sum(ctr_sum[sl]) / max(np.sum(hit_ev_sum[sl]), 1.0) * 1000.0)
        c_cnt_s = float(np.sum(c_hit_cnt[sl]))
        hit_rz_m = float(np.sum(c_rz_sum[sl]) / max(c_cnt_s, 1.0)) if c_cnt_s > 0 else rz_mean_m
        hit_rvz_ms = float(np.sum(c_rvz_sum[sl]) / max(c_cnt_s, 1.0)) if c_cnt_s > 0 else 0.0
        hit_vxy_ms = float(np.sum(c_vxy_sum[sl]) / max(c_cnt_s, 1.0)) if c_cnt_s > 0 else 0.0
        st_sub = tr_st[:, sl]
        rz_sub = tr_rz[:, sl][st_sub].astype(np.float32)
        rvz_sub = tr_rvz[:, sl][st_sub].astype(np.float32)
        q3_sub = tr_q3[:, sl][st_sub].astype(np.float32)
        yaw_sub = tr_yaw[:, sl][st_sub].astype(np.float32)
        stroke_m = float(np.percentile(rz_sub, 95) - np.percentile(rz_sub, 5)) if rz_sub.size >= 32 else 0.0
        rvz_p95_ms = float(np.percentile(rvz_sub, 95)) if rvz_sub.size >= 32 else 0.0
        q_err_j3_p95 = float(np.percentile(q3_sub, 95)) if q3_sub.size >= 32 else 0.0
        yaw_p95_deg = float(np.percentile(yaw_sub, 95)) if yaw_sub.size >= 32 else 0.0
        surv_pct = float(np.mean(al) * 100.0)
        catch_pct = float(np.mean(hf >= 1.0) * 100.0)
        mean_hits = float(np.mean(hf))
        tot_f = float(np.sum(fc))
        apex_m = float(np.sum(asu) / max(tot_f, 1.0))
        net_rise_m = apex_m - hit_rz_m
        t_fly_ms = float(np.sum(psu) / max(tot_f, 1.0) * 1000.0)
        zmin_p5_mm = float(np.percentile(zm, 5) * 1000.0)
        zmin_abs_mm = float(np.min(zm) * 1000.0)
        fov_pct = float(np.sum(fs) / max(np.sum(sa), 1.0) * 100.0)
        cliff_pct = float(np.sum(cs) / max(np.sum(sa), 1.0) * 100.0)
        mean_sec = float(np.mean(sa) * 0.005)
        res = dict(
            name=sc["name"], n_envs=n_per, horizon_s=horizon_sec, obs_hz=obs_hz,
            surv_pct=round(surv_pct, 2), first_catch_pct=round(catch_pct, 2),
            mean_surv_s=round(mean_sec, 2), mean_hits=round(mean_hits, 1),
            apex_m=round(apex_m, 4), period_ms=round(t_fly_ms, 1),
            racket_z_mean_m=round(rz_mean_m, 4),
            racket_z_stroke_m=round(stroke_m, 4),
            racket_vz_p95_m_s=round(rvz_p95_ms, 3),
            hit_racket_z_m=round(hit_rz_m, 4),
            hit_racket_vz_m_s=round(hit_rvz_ms, 3),
            net_rise_above_hit_m=round(net_rise_m, 4),
            q_err_j3_p95_deg=round(q_err_j3_p95, 2),
            ball_xy_rms_mm=round(bxy_rms_mm, 1), racket_xy_rms_mm=round(rxy_rms_mm, 1),
            ee_vxy_rms_m_s=round(ev_rms_ms, 3),
            hit_ee_vxy_m_s=round(hit_vxy_ms, 3),
            ang_rms_deg_s=round(ang_rms_dps, 1),
            yaw_rate_rms_deg_s=round(yaw_rms_dps, 1),
            yaw_drift_p95_deg=round(yaw_p95_deg, 1),
            ball_spin_rms_rad_s=round(spin_rms, 1),
            tilt_rms_deg=round(tlt_rms_deg, 2),
            hit_center_mm=round(ctr_mm, 1),
            z_cam_p5_mm=round(zmin_p5_mm, 1), z_cam_min_mm=round(zmin_abs_mm, 1),
            in_fov_pct=round(fov_pct, 2), cliff_drop_pct=round(cliff_pct, 3),
        )
        results.append(res)
        print(
            f"  [{sc['name']:28s}] surv={surv_pct:5.1f}% t={mean_sec:4.1f}s | "
            f"apex={apex_m:.3f}m rise={net_rise_m*100:4.1f}cm | "
            f"stroke={stroke_m*100:4.1f}cm hitZ={hit_rz_m:.3f} j3p95={q_err_j3_p95:4.1f}d | "
            f"vxy={ev_rms_ms:.2f}(hit={hit_vxy_ms:.2f}) wz={yaw_rms_dps:4.1f}d/s y95={yaw_p95_deg:4.1f}d spn={spin_rms:4.1f} | "
            f"bXY={bxy_rms_mm:4.1f} tlt={tlt_rms_deg:3.1f} fov={fov_pct:5.1f}%",
            flush=True,
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "evaluation_60s.json")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--horizon-sec", type=float, default=60.0)
    ap.add_argument("--pose-deg", type=float, default=0.0, help="<=0 auto-reads pose_limit_deg from checkpoint")
    ap.add_argument("--only-scenarios", type=str, default="", help="Comma-separated scenario names to run (empty=all)")
    cli = ap.parse_args()

    stack = load_migrated_v325_stack(verify_source_manifest=True)
    with cli.ckpt.open("rb") as f:
        saved = pickle.load(f)
    pose_deg = float(cli.pose_deg) if cli.pose_deg > 0 else float(saved.get("pose_limit_deg", 18.0))
    use_ball_tracker = bool(saved.get("use_ball_tracker", False))
    print(f"[Eval] Resolved pose_limit_deg = {pose_deg:.1f} deg, use_ball_tracker = {use_ball_tracker}", flush=True)
    dev = jax.devices()[0]
    params = jax.device_put(jax.tree.map(jnp.asarray, saved["params"]), dev)
    parity = verify_zero_jax_parity(stack, cli.ckpt, params)
    print(f"[Parity] max_abs_diff={parity['max_abs_diff']:.2e}, cpu_ms/step={parity['cpu_ms_per_step']} ms, pass={parity['pass']}", flush=True)

    bank_path = HERE / "real_d455_residual_bank.npz"
    bank = dict(np.load(bank_path)) if bank_path.exists() else None

    sc_90 = [
        dict(name="P1_placed_mocap_clean",      cam_scale=0.00, phys_scale=0.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="P2_placed_d455_90hz_calm",   cam_scale=1.00, phys_scale=0.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="P3_placed_d455_90hz_s125",   cam_scale=1.25, phys_scale=0.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="P4_placed_d455_rt_w08",      cam_scale=1.00, phys_scale=0.85, wind_max=0.8, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="P5_placed_d455_rt_w14",      cam_scale=1.00, phys_scale=0.85, wind_max=1.4, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="P_real_twin_lag_latency",    cam_scale=1.00, phys_scale=0.85, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, use_bank=False,
             override_rt_lag=True, kp_mult=0.75, kd_mult=1.30, damp=0.285, pipe_latency_s=0.017, bias_z_m=-0.012, camera_40deg=False),
        dict(name="P_real_twin_40deg_fov",      cam_scale=1.00, phys_scale=0.85, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, use_bank=False,
             override_rt_lag=True, kp_mult=0.75, kd_mult=1.30, damp=0.285, pipe_latency_s=0.017, bias_z_m=-0.012, camera_40deg=True),
        dict(name="P6_placed_real_res_replay",  cam_scale=0.00, phys_scale=0.85, wind_max=0.8, toss_prob=0.0, toss_scale=0.0, use_bank=True),
        dict(name="T0_toss_gen_d455_90hz",      cam_scale=1.00, phys_scale=0.85, wind_max=0.8, toss_prob=1.0, toss_scale=0.25, use_bank=False),
        dict(name="T1_toss_mod_mocap",          cam_scale=0.00, phys_scale=0.50, wind_max=0.0, toss_prob=1.0, toss_scale=0.60, use_bank=False),
        dict(name="T2_toss_mod_d455_90hz",      cam_scale=1.00, phys_scale=0.85, wind_max=0.8, toss_prob=1.0, toss_scale=0.60, use_bank=False),
        dict(name="T3_toss_full_mocap",         cam_scale=0.00, phys_scale=0.50, wind_max=0.0, toss_prob=1.0, toss_scale=1.00, use_bank=False),
        dict(name="T4_toss_full_d455_90hz",     cam_scale=1.00, phys_scale=0.85, wind_max=1.0, toss_prob=1.0, toss_scale=1.00, use_bank=False),
    ]
    if bank is None:
        sc_90 = [s for s in sc_90 if not s["use_bank"]]
    sc_60 = [
        dict(name="P7_placed_d455_60hz_calm",   cam_scale=1.00, phys_scale=0.00, wind_max=0.0, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="P8_placed_d455_60hz_rt_w10", cam_scale=1.00, phys_scale=0.85, wind_max=1.0, toss_prob=0.0, toss_scale=0.0, use_bank=False),
        dict(name="T5_toss_full_d455_60hz",     cam_scale=1.00, phys_scale=0.85, wind_max=0.8, toss_prob=1.0, toss_scale=1.00, use_bank=False),
    ]

    only = {s.strip() for s in cli.only_scenarios.split(",") if s.strip()}
    if only:
        sc_90 = [s for s in sc_90 if s["name"] in only]
        sc_60 = [s for s in sc_60 if s["name"] in only]

    results = []
    if sc_90:
        results.extend(eval_group(stack, params, sc_90, obs_hz=90.0, n_per=cli.n_envs, horizon_sec=cli.horizon_sec, pose_deg=pose_deg, use_ball_tracker=use_ball_tracker, bank=bank))
    if sc_60:
        results.extend(eval_group(stack, params, sc_60, obs_hz=60.0, n_per=cli.n_envs, horizon_sec=cli.horizon_sec, pose_deg=pose_deg, use_ball_tracker=use_ball_tracker, bank=bank))

    by_name = {r["name"]: r for r in results}
    acceptance = {}
    if "P2_placed_d455_90hz_calm" in by_name and "P_real_twin_lag_latency" in by_name:
        p2, prt = by_name["P2_placed_d455_90hz_calm"], by_name["P_real_twin_lag_latency"]
        gap_cm = round((prt["apex_m"] - p2["apex_m"]) * 100.0, 2)
        acceptance = {
            "p2_surv_pct": p2["surv_pct"],
            "p2_apex_m": p2["apex_m"],
            "p2_racket_z_stroke_m": p2["racket_z_stroke_m"],
            "p2_hit_racket_z_m": p2["hit_racket_z_m"],
            "p2_net_rise_above_hit_m": p2["net_rise_above_hit_m"],
            "p2_q_err_j3_p95_deg": p2["q_err_j3_p95_deg"],
            "rt_lag_surv_pct": prt["surv_pct"],
            "rt_lag_apex_m": prt["apex_m"],
            "rt_lag_net_rise_above_hit_m": prt["net_rise_above_hit_m"],
            "apex_gap_rt_minus_p2_cm": gap_cm,
            "apex_gap_pass_le_2p5cm": abs(gap_cm) <= 2.5,
            "rt_40deg_surv_pct": by_name.get("P_real_twin_40deg_fov", {}).get("surv_pct"),
            "rt_40deg_in_fov_pct": by_name.get("P_real_twin_40deg_fov", {}).get("in_fov_pct"),
        }
        print(f"[Acceptance] {json.dumps(acceptance)}", flush=True)

    report = {
        "checkpoint": str(cli.ckpt),
        "use_ball_tracker": use_ball_tracker,
        "pose_limit_deg": pose_deg,
        "height_tier": saved.get("height_tier", "A"),
        "target_apex_m": saved.get("target_apex_m", 1.415),
        "zero_jax_parity": parity,
        "acceptance_summary": acceptance,
        "scenarios": results,
    }
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(report, indent=2))
    print(f"Saved evaluation report -> {cli.out}")


if __name__ == "__main__":
    main()
