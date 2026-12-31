"""Native MJX/PPO engine for mobile_straight_juggling, launched exclusively via unified training."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import signal
import time

from pingpong_controller.training.artifacts import write_json
from pingpong_controller.training.checkpoints import (
    CheckpointStore,
    append_trace,
    restore_trace,
    resume_env_steps,
    trace_identity,
)
from pingpong_controller.training.curriculum import CURRICULUM_GATE_RULE_VERSION, consecutive_gate_hold
from pingpong_controller.training.telemetry import finish_online_wandb, register_online_wandb

from .spec import (
    CHECKPOINT_SCHEMA,
    OBSERVATION_SCHEMA_EXPLICIT,
    OBSERVATION_SCHEMA_EXPLICIT_D455,
    actor_obs_dim_for_settings,
    critic_obs_dim_for_settings,
    observation_schema_for_settings,
    optimizer_schedule_values,
    stage_spec,
)


def _evaluate_window_gates(window_rows: list[dict[str, float]], spec: dict) -> dict[str, object]:
    """Compute contiguous-window statistics and task-defined gates for one stage."""
    n_win = len(window_rows)
    window_complete = n_win >= int(spec["window_updates"])
    episodes = sum(r["episodes"] for r in window_rows)
    successes = sum(r["successes"] for r in window_rows)
    stat_ep = sum(r["stationary_episodes"] for r in window_rows)
    stat_suc = sum(r["stationary_successes"] for r in window_rows)
    mob_ep = sum(r.get("mobile_episodes", 0.0) for r in window_rows)
    mob_suc = sum(r.get("mobile_successes", 0.0) for r in window_rows)
    mob_trv_sum = sum(r.get("mobile_travel_sum", 0.0) for r in window_rows)
    land_cnt = sum(r["land_err_count"] for r in window_rows)
    land_sum = sum(r["land_err_sum"] for r in window_rows)
    apex_cnt = sum(r["apex_count"] for r in window_rows)
    apex_ok = sum(r["apex_in_band_sum"] for r in window_rows)
    ecc_cnt = sum(r["center_ecc_count"] for r in window_rows)
    ecc_sum = sum(r["center_ecc_sum"] for r in window_rows)
    ang_cnt = sum(r["ang_vel_count"] for r in window_rows)
    ang_sq = sum(r["ang_vel_sq_sum"] for r in window_rows)
    sw_cnt = sum(r.get("posture_step_count", 0.0) for r in window_rows)
    sw_sum = sum(r.get("swivel_deg_sum", 0.0) for r in window_rows)
    elz_sum = sum(r.get("elbow_z_sum", 0.0) for r in window_rows)
    phys_r2_vals = [r["phys_r2_mean"] for r in window_rows if r["phys_active_count"] > 0]

    success_rate = (successes / episodes) if episodes > 0 else float("nan")
    stat_rate = (stat_suc / stat_ep) if stat_ep > 0 else float("nan")
    mob_rate = (mob_suc / mob_ep) if mob_ep > 0 else float("nan")
    mob_travel = (mob_trv_sum / mob_ep) if mob_ep > 0 else float("nan")
    land_err = (land_sum / land_cnt) if land_cnt > 0 else float("nan")
    apex_rate = (apex_ok / apex_cnt) if apex_cnt > 0 else float("nan")
    center_ecc = (ecc_sum / ecc_cnt) if ecc_cnt > 0 else float("nan")
    ang_rms = math.sqrt(ang_sq / ang_cnt) if ang_cnt > 0 else float("nan")
    swivel_deg = (sw_sum / sw_cnt) if sw_cnt > 0 else float("nan")
    elbow_z_m = (elz_sum / sw_cnt) if sw_cnt > 0 else float("nan")
    phys_r2 = (sum(phys_r2_vals) / len(phys_r2_vals)) if phys_r2_vals else float("nan")

    # Declared gates (missing evidence never reduces gate count!)
    gates = {
        "episodes": episodes >= int(spec["min_episodes"]),
        "success_rate": math.isfinite(success_rate) and success_rate >= float(spec["min_success_rate"]),
        "land_err": math.isfinite(land_err) and land_err <= float(spec["max_land_err_m"]),
        "apex_in_band": math.isfinite(apex_rate) and apex_rate >= float(spec["min_apex_in_band"]),
        "angular_rms": math.isfinite(ang_rms) and ang_rms <= float(spec["max_angular_rms_deg_s"]),
    }
    if float(spec["min_stationary_success"]) > 0.0:
        gates["stationary_anchor"] = math.isfinite(stat_rate) and stat_rate >= float(spec["min_stationary_success"])
    if float(spec.get("min_mobile_success", 0.0)) > 0.0:
        gates["mobile_success"] = math.isfinite(mob_rate) and mob_rate >= float(spec["min_mobile_success"])
    if float(spec.get("min_mobile_travel_m", 0.0)) > 0.0:
        gates["mobile_travel"] = math.isfinite(mob_travel) and mob_travel >= float(spec["min_mobile_travel_m"])
    if float(spec["min_phys_id_r2"]) > 0.0:
        gates["phys_id_r2"] = math.isfinite(phys_r2) and phys_r2 >= float(spec["min_phys_id_r2"])
    if float(spec.get("max_center_ecc_m", 0.0)) > 0.0:
        gates["center_ecc"] = math.isfinite(center_ecc) and center_ecc <= float(spec["max_center_ecc_m"])
    if float(spec.get("max_swivel_deg", 0.0)) > 0.0:
        gates["swivel_deg"] = math.isfinite(swivel_deg) and swivel_deg <= float(spec["max_swivel_deg"])

    passed = sum(1 for v in gates.values() if v)
    total = len(gates)
    all_passed = bool(window_complete and passed == total)
    return {
        "window_complete": window_complete,
        "episodes": episodes,
        "success_rate": success_rate,
        "stationary_success_rate": stat_rate,
        "mobile_success_rate": mob_rate,
        "mobile_travel_m": mob_travel,
        "land_err_m": land_err,
        "apex_in_band": apex_rate,
        "center_ecc_m": center_ecc,
        "angular_rms_deg_s": ang_rms,
        "swivel_deg": swivel_deg,
        "elbow_z_m": elbow_z_m,
        "phys_id_r2": phys_r2,
        "gates": gates,
        "gates_passed": passed,
        "gates_total": total,
        "converged": all_passed,
    }


def _best_rank(stage: int, win: dict[str, object]) -> tuple[float, ...] | None:
    """Lexicographic best rank: curriculum stage, gate pass fraction, success rate, -land_err, -center_ecc."""
    if not win["window_complete"]:
        return None
    sr = win["success_rate"]
    le = win["land_err_m"]
    ce = win["center_ecc_m"]
    if not (math.isfinite(sr) and math.isfinite(le) and math.isfinite(ce)):
        return None
    frac = float(win["gates_passed"]) / float(max(int(win["gates_total"]), 1))
    return (float(stage), frac, float(sr), -float(le), -float(ce))


def execute() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()

    if not os.environ.get("PINGPONG_RESOLVED_CONFIG") or not os.environ.get("PINGPONG_WANDB_TEMP_ROOT"):
        raise ValueError("Use python -m pingpong_controller.training run with a versioned TOML")
    if os.environ.get("WANDB_MODE") != "online" or os.environ.get("WANDB_DISABLED", "").lower() in ("true", "1"):
        raise ValueError("Native training requires W&B online")

    import jax
    if jax.config.jax_default_matmul_precision != "highest":
        raise ValueError("mobile_straight_juggling MJX training requires JAX_DEFAULT_MATMUL_PRECISION=highest")
    import jax.numpy as jnp
    import numpy as np
    import wandb

    from pingpong_controller.algorithms.ppo import adam_init
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.simulation.mobile_straight_model import build_mobile_straight_model
    from .environment import MobileStraightJugglingEnv
    from .network import init_histrl_params, make_rollout_and_update

    resolved = json.loads(Path(os.environ["PINGPONG_RESOLVED_CONFIG"]).read_text(encoding="utf-8"))
    c = resolved["training"]
    obs_schema = observation_schema_for_settings(c)
    actor_obs_dim = actor_obs_dim_for_settings(c)
    critic_obs_dim = critic_obs_dim_for_settings(c)
    stage_names = tuple(c["curriculum"]["stage_names"])
    hold_target = int(c["curriculum"]["hold_target"])
    save_latest_every = int(resolved["checkpoints"]["save_latest_every_updates"])
    cleanup_every = int(resolved["checkpoints"]["cleanup_every_updates"])

    snapshot = json.loads((Path.cwd() / "source_snapshot_manifest.json").read_text(encoding="utf-8"))
    code = {
        k: v["sha256"]
        for k, v in snapshot["files"].items()
        if k.endswith(".py")
        and k.startswith(
            (
                "pingpong_controller/training/",
                "pingpong_controller/algorithms/",
                "pingpong_controller/control/",
                "pingpong_controller/simulation/",
                "pingpong_controller/tasks/mobile_straight_juggling/",
            )
        )
    }
    implementation = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()

    saved = None
    destination_stage = None
    if args.resume_from:
        exact = resolved["resume"]["mode"] == "continue"
        with args.resume_from.open("rb") as stream:
            saved = pickle.load(stream)
        saved_obs_schema = saved.get("observation_schema")
        explicit_pair = {OBSERVATION_SCHEMA_EXPLICIT, OBSERVATION_SCHEMA_EXPLICIT_D455}
        obs_schema_ok = (saved_obs_schema == obs_schema) or (
            (not exact) and (saved_obs_schema in explicit_pair) and (obs_schema in explicit_pair)
        )
        if saved.get("schema") != CHECKPOINT_SCHEMA or not obs_schema_ok:
            raise ValueError(
                f"Incompatible mobile_straight_juggling checkpoint schema: "
                f"saved={saved_obs_schema!r}, expected={obs_schema!r}"
            )
        if exact and saved.get("implementation_sha256") != implementation:
            raise ValueError("Exact continuation requires matching task/control/learner implementation")
        prior = dict(saved["training_config"])
        current = dict(c)
        for key in ("max_updates", "wandb_project"):
            prior.pop(key, None)
            current.pop(key, None)
        if exact and prior != current:
            raise ValueError("Exact continuation cannot change configuration")
        target = resolved["resume"]["stage"]
        destination_stage = stage_names.index(target) if target in stage_names else int(target) - 1
        if not 0 <= destination_stage < len(stage_names):
            raise ValueError("Invalid destination stage")
        if exact and destination_stage != saved["stage"]:
            raise ValueError("Exact continuation must retain its checkpoint stage")

    directory = args.save_dir
    directory.mkdir(parents=True, exist_ok=True)
    run_name = directory.parent.name
    stopped = False

    def _stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    run = wandb.init(
        project=c["wandb_project"],
        name=run_name,
        mode="online",
        settings=wandb.Settings(init_timeout=90),
        config={
            "backend": "mjx",
            "task": resolved.get("task", "mobile_straight_juggling"),
            "version": resolved.get("version", "v1"),
            "observation_schema": obs_schema,
            "actor_obs_dim": actor_obs_dim,
        },
    )
    gate = register_online_wandb(run)
    run.define_metric("train/update")
    run.define_metric("*", step_metric="train/update")

    def event(name: str, upd: int, **fields) -> None:
        tail = " ".join(f"{k}={v}" for k, v in fields.items())
        print(f"[train] event={name} run={run_name} update={upd} {tail}".rstrip(), flush=True)
        run.log({"train/update": upd, "train/event": name, **{f"train/event_{k}": v for k, v in fields.items()}})

    event(
        "initializing",
        saved["update"] if saved else 0,
        wandb_url=run.url,
        device="finalization" if saved and saved.get("completed") else str(jax.devices()[0]),
        matmul_precision=jax.config.jax_default_matmul_precision,
    )

    trace = directory / "progress.csv"
    store = CheckpointStore(directory / "checkpoints", run_name)

    from pingpong_controller.training.runner import resume_progress_source

    if saved and saved.get("completed") and resolved["resume"]["mode"] == "continue":
        restore_trace(resume_progress_source(args.resume_from, "mjx"), trace, saved["progress"], saved["update"], env_steps=resume_env_steps(saved))
        store.save({**saved, "wandb_path": run.path, "config_sha256": os.environ["PINGPONG_CONFIG_SHA256"]}, latest=True)
        event("finalizing_completed_checkpoint", saved["update"])
        finish_online_wandb(run)
        write_json(
            directory / "state.json",
            {
                "status": "converged",
                "converged": True,
                "global_update": saved["update"],
                "stage": stage_names[saved["stage"]],
                "hold": saved["hold"],
                "wandb_path": run.path,
                "wandb_url": run.url,
            },
        )
        return

    cpu_model, ids = build_mobile_straight_model(args.xml, c)
    env = MobileStraightJugglingEnv(cpu_model, ids, c)
    n_envs = int(c["n_envs"])
    lanes = jnp.arange(n_envs, dtype=jnp.int32)

    @jax.jit
    def reset_stagger(keys, stg):
        return jax.vmap(lambda k, ln: env.reset(k, ln, stg, stagger=True, n_envs=n_envs))(keys, lanes)

    @jax.jit
    def reset_sync(keys, stg):
        return jax.vmap(lambda k, ln: env.reset(k, ln, stg, stagger=False, n_envs=n_envs))(keys, lanes)

    rollout_fn, update_fn = make_rollout_and_update(env, c)

    rng = jax.random.PRNGKey(int(resolved["seed"]))
    rng, k_init, k_env = jax.random.split(rng, 3)
    params = init_histrl_params(
        k_init,
        hidden_dim=int(c["hidden_dim"]),
        initial_log_std=float(c.get("initial_log_std", -0.5)),
        use_history=bool(c.get("use_history", True)),
        history_encoder=str(c.get("history_encoder", "tcn")),
        hist_len=int(c.get("hist_len", 32)),
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
    )
    learner = TrainState(params, adam_init(params))

    stage = 0
    stage_update = 0
    update = 0
    env_steps = 0
    hold = 0
    completed = False
    elapsed_s = 0.0
    critic_cal_origin = 0
    critic_warmup_updates = int(c.get("critic_warmup_updates", 50))
    window_rows: list[dict[str, float]] = []
    history_rows: list[dict[str, object]] = []

    def _reset_for_stage(stg_idx: int):
        nonlocal rng
        rng, k_sub = jax.random.split(rng)
        lane_keys = jax.random.split(k_sub, n_envs)
        spec_s = stage_spec(c, stg_idx)
        fn = reset_stagger if spec_s["episode_s"] >= 30.0 else reset_sync
        st = fn(lane_keys, jnp.int32(stg_idx))
        jax.block_until_ready(st)
        return st

    def _init_mobile_stage_exploration(lrn, stg_idx: int):
        """Ensure crisp phase-0 and bounded phase-1 exploration when entering/migrating to mobile stages."""
        if float(stage_spec(c, stg_idx)["mobile_prob"]) <= 0.01:
            return lrn
        per_stg = c["curriculum"].get("stage_transition_log_std_by_stage")
        if per_stg:
            row = per_stg[min(max(int(stg_idx), 0), len(per_stg) - 1)]
            p0_lo, p0_hi = float(row[0]) - 0.25, float(row[0])
            p1_lo, p1_hi = (float(row[1]), float(row[2])) if len(row) >= 3 else (float(row[1]) - 0.45, float(row[1]))
        else:
            p0_target, p1_target = map(float, c.get("stage_transition_log_std", [-3.35, -2.90]))
            p0_lo, p0_hi = p0_target - 0.35, p0_target
            p1_lo, p1_hi = p1_target - 0.45, p1_target
        old_ls = lrn.params["log_std"]
        new_row0 = jnp.clip(old_ls[0], jnp.float32(p0_lo), jnp.float32(p0_hi))
        new_row1 = jnp.clip(old_ls[1], jnp.float32(p1_lo), jnp.float32(p1_hi))
        new_ls = jnp.stack([new_row0, new_row1], axis=0)
        new_params = dict(lrn.params, log_std=new_ls)
        new_m = dict(lrn.opt.m, log_std=jnp.zeros_like(new_ls))
        new_v = dict(lrn.opt.v, log_std=jnp.zeros_like(new_ls))
        return TrainState(new_params, lrn.opt._replace(m=new_m, v=new_v))

    if saved:
        stage = int(saved["stage"])
        exact = resolved["resume"]["mode"] == "continue"
        migrate_init = str(c.get("migrate_init_mode", "full")) if not exact else "full"
        if exact or migrate_init == "full":
            learner = jax.device_put(saved["learner"])
        elif migrate_init == "obs_only_fresh_enc":
            # Apples-to-apples migration for multi-seed HistRL, memoryless DR-RL, and encoder/loss ablations:
            # Transfer ONLY the nominal 81-D observation actor reflex (function-preserving Net2WiderNet if hidden_dim > old_h);
            # discard any parent history encoder/id_head/latent slice and keep freshly seed-initialized enc/id_head/Adam!
            import numpy as _np

            rng_np = _np.random.default_rng(int(resolved["seed"]) * 10007 + 31)
            old_p = jax.device_get(saved["learner"].params)
            new_p = jax.device_get(params)
            old_pi = old_p["pi"]
            new_pi = new_p["pi"]
            old_h = int(old_pi["l1"]["w"].shape[1])
            new_h = int(new_pi["l1"]["w"].shape[1])
            obs_d = int(old_pi["l1"]["w"].shape[0]) - 16 if "enc" in old_p else int(old_pi["l1"]["w"].shape[0])

            def _widen_mlp(src_mlp: dict, dst_mlp: dict, in_slice: int, bias_shift: _np.ndarray | None = None) -> dict:
                w1_s = _np.asarray(src_mlp["l1"]["w"][:in_slice, :], dtype=_np.float32)
                b1_s = _np.asarray(src_mlp["l1"]["b"], dtype=_np.float32).copy()
                if bias_shift is not None:
                    b1_s = b1_s + _np.asarray(bias_shift, dtype=_np.float32)
                w2_s = _np.asarray(src_mlp["l2"]["w"], dtype=_np.float32)
                b2_s = _np.asarray(src_mlp["l2"]["b"], dtype=_np.float32)
                wo_s = _np.asarray(src_mlp["out"]["w"], dtype=_np.float32)
                bo_s = _np.asarray(src_mlp["out"]["b"], dtype=_np.float32)
                oh = int(w1_s.shape[1])
                nh = int(dst_mlp["l1"]["w"].shape[1])
                w1_d = _np.asarray(dst_mlp["l1"]["w"], dtype=_np.float32).copy()
                if nh == oh:
                    w1_d[:in_slice, :] = w1_s
                    if w1_d.shape[0] > in_slice:
                        w1_d[in_slice:, :] *= 0.01
                    return {
                        "l1": {"w": w1_d, "b": b1_s.copy()},
                        "l2": {"w": w2_s.copy(), "b": b2_s.copy()},
                        "out": {"w": wo_s.copy(), "b": bo_s.copy()},
                    }
                # Exact function-preserving Net2WiderNet (oh -> nh) with tiny seed-unique symmetry breaking
                extra = nh - oh
                idx1 = rng_np.integers(0, oh, size=extra)
                idx2 = rng_np.integers(0, oh, size=extra)
                cnt1 = _np.ones(oh, dtype=_np.float32)
                for ii in idx1:
                    cnt1[ii] += 1.0
                cnt2 = _np.ones(oh, dtype=_np.float32)
                for ii in idx2:
                    cnt2[ii] += 1.0
                w1_ext = _np.concatenate([w1_s, w1_s[:, idx1]], axis=1)
                b1_ext = _np.concatenate([b1_s, b1_s[idx1]], axis=0)
                w1_ext[:, oh:] += rng_np.normal(0.0, 1e-3, size=w1_ext[:, oh:].shape).astype(_np.float32)
                w1_d[:in_slice, :] = w1_ext
                if w1_d.shape[0] > in_slice:
                    w1_d[in_slice:, :] *= 0.01
                # Split incoming weights of l2 across replicated l1 neurons, then widen l2 output
                w2_in = _np.concatenate([w2_s / cnt1[:, None], w2_s[idx1, :] / cnt1[idx1, None]], axis=0)
                w2_ext = _np.concatenate([w2_in, w2_in[:, idx2]], axis=1)
                b2_ext = _np.concatenate([b2_s, b2_s[idx2]], axis=0)
                w2_ext[:, oh:] += rng_np.normal(0.0, 1e-3, size=w2_ext[:, oh:].shape).astype(_np.float32)
                wo_ext = _np.concatenate([wo_s / cnt2[:, None], wo_s[idx2, :] / cnt2[idx2, None]], axis=0)
                return {
                    "l1": {"w": w1_d, "b": b1_ext},
                    "l2": {"w": w2_ext, "b": b2_ext},
                    "out": {"w": wo_ext, "b": bo_s.copy()},
                }

            # Absorb parent static zero-history bias z0 @ W_z into layer-1 bias b1 so obs-only reflex starts centered
            pi_bias_shift = None
            if "enc" in old_p and int(old_pi["l1"]["w"].shape[0]) > obs_d:
                from .network import encode_history_jax

                old_cfg = saved.get("training_config", {})
                old_enc_mode = str(old_cfg.get("history_encoder", "tcn"))
                old_hlen = int(old_cfg.get("hist_len", 32))
                z0 = _np.asarray(
                    encode_history_jax(
                        jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), old_p["enc"]),
                        jnp.zeros((1, old_hlen, 31), dtype=jnp.float32),
                        history_encoder=old_enc_mode,
                        hist_len=old_hlen,
                    )[0],
                    dtype=_np.float32,
                )
                pi_bias_shift = z0 @ _np.asarray(old_pi["l1"]["w"][obs_d:, :], dtype=_np.float32)

            new_p["pi"] = _widen_mlp(old_pi, new_pi, obs_d, bias_shift=pi_bias_shift)
            if "v" in old_p and int(old_p["v"]["l1"]["w"].shape[0]) == int(new_p["v"]["l1"]["w"].shape[0]):
                new_p["v"] = _widen_mlp(old_p["v"], new_p["v"], int(old_p["v"]["l1"]["w"].shape[0]))
            new_p["log_std"] = _np.asarray(old_p["log_std"], dtype=_np.float32).copy()
            params_init = jax.device_put(jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), new_p))
            learner = TrainState(params_init, adam_init(params_init))
        else:
            raise ValueError(f"Unsupported migrate_init_mode: {migrate_init!r}")
        if exact:
            rng = jax.device_put(saved["rng"])
        update = int(saved["update"])
        stage_update = int(saved["stage_update"])
        env_steps = resume_env_steps(saved)
        hold = int(saved["hold"])
        completed = bool(saved["completed"])
        elapsed_s = float(saved.get("elapsed", 0.0))
        window_rows = list(saved.get("window", []))
        history_rows = list(saved.get("history_rows", []))
        critic_cal_origin = int(saved.get("critic_calibration_origin_update", update))
        restore_trace(resume_progress_source(args.resume_from, "mjx"), trace, saved["progress"], update, env_steps=env_steps)
        if resolved["resume"]["mode"] == "continue":
            state = jax.device_put(saved["environment"])
        else:
            stage = int(destination_stage)
            stage_update = 0
            hold = 0
            completed = False
            window_rows = []
            history_rows = []
            critic_cal_origin = update
            learner = _init_mobile_stage_exploration(learner, stage)
            state = _reset_for_stage(stage)
    else:
        state = _reset_for_stage(stage)

    def _build_payload() -> dict:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "observation_schema": obs_schema,
            "implementation_sha256": implementation,
            "config_sha256": os.environ["PINGPONG_CONFIG_SHA256"],
            "training_config": c,
            "wandb_path": run.path,
            "update": update,
            "stage": stage,
            "stage_update": stage_update,
            "env_steps": env_steps,
            "hold": hold,
            "completed": completed,
            "elapsed": elapsed_s,
            "critic_calibration_origin_update": critic_cal_origin,
            "window": window_rows,
            "history_rows": history_rows[-max(hold_target + 2, 16) :],
            "progress": trace_identity(trace),
            "learner": jax.device_get(learner),
            "environment": jax.device_get(state),
            "rng": jax.device_get(rng),
        }

    max_updates = int(c.get("max_updates", 50000))
    kl_lr_mult = 1.0
    t_compile0 = time.perf_counter()
    event("ready", update, stage=stage_names[stage], n_envs=n_envs, n_steps=int(c["n_steps"]))

    while update < max_updates and not stopped and not completed:
        if gate is not None:
            ok = gate.wait(
                should_stop=lambda: stopped,
                on_pause=lambda: store.save(_build_payload(), latest=True),
            )
            if not ok:
                break

        spec_cur = stage_spec(c, stage)
        lr, ent_coef, std_lr_scale = optimizer_schedule_values(c, stage)
        in_critic_warmup = (update - critic_cal_origin) < critic_warmup_updates and (stage > 0 or saved is not None)
        eff_lr = float(c.get("critic_warmup_learning_rate", 3e-4)) if in_critic_warmup else (lr * kl_lr_mult)
        actor_enabled = 0.0 if in_critic_warmup else 1.0
        hp = jnp.array([eff_lr, ent_coef, std_lr_scale, actor_enabled], dtype=jnp.float32)

        t0 = time.perf_counter()
        state, rng, batch, totals = rollout_fn(learner.params, state, rng, jnp.int32(stage))
        jax.block_until_ready(totals["reward_sum"])
        t_roll = time.perf_counter() - t0

        t1 = time.perf_counter()
        learner, rng, opt_stats = update_fn(learner, batch, rng, hp)
        jax.block_until_ready(opt_stats["loss"])
        t_upd = time.perf_counter() - t1

        dt_iter = t_roll + t_upd
        elapsed_s += dt_iter
        update += 1
        stage_update += 1

        tot_host = {k: (float(v) if v.ndim == 0 else [float(x) for x in v]) for k, v in jax.device_get(totals).items()}
        opt_host = {k: float(v) for k, v in jax.device_get(opt_stats).items()}
        # Standard KL-adaptive LR guard prevents late-stage low-std PPO overshoot
        if not in_critic_warmup:
            akl = opt_host.get("approx_kl", 0.0)
            if math.isfinite(akl):
                if akl > 0.015:
                    kl_lr_mult = max(0.15, kl_lr_mult * 0.85)
                elif akl < 0.004:
                    kl_lr_mult = min(1.0, kl_lr_mult * 1.03)
        active_steps = int(round(tot_host["active_steps"]))
        env_steps += active_steps

        window_rows.append(tot_host)
        max_w = int(spec_cur["window_updates"])
        if len(window_rows) > max_w:
            window_rows = window_rows[-max_w:]

        win = _evaluate_window_gates(window_rows, spec_cur)
        row_for_hold = {
            "stage_update": stage_update,
            "convergence/base_stage_converged": 1.0 if win["converged"] else 0.0,
            "convergence/gate_rule_version": CURRICULUM_GATE_RULE_VERSION,
        }
        history_rows.append(row_for_hold)
        hold = consecutive_gate_hold(history_rows, bool(win["converged"]), hold_target)

        w_start = max(1, update - len(window_rows) + 1)
        trace_row = {
            "schema_version": 1,
            "update": update,
            "env_steps": env_steps,
            "stage": stage_names[stage],
            "stage_update": stage_update,
            "sampled_policy_id": f"u{update - 1}",
            "window_start_update": w_start,
            "window_end_update": update,
            "window_complete": int(win["window_complete"]),
            "convergence/gate_rule_version": CURRICULUM_GATE_RULE_VERSION,
            "convergence/base_stage_converged": int(win["converged"]),
            "gates/passed": int(win["gates_passed"]),
            "gates/total": int(win["gates_total"]),
            "hold": int(hold),
            "hold_target": int(hold_target),
        }
        append_trace(trace, trace_row)

        fps = active_steps / max(dt_iter, 1e-6)
        log_payload = {
            "train/update": update,
            "train/env_steps": env_steps,
            "train/stage_index": stage,
            "train/stage_update": stage_update,
            "train/hold": hold,
            "train/gates_passed": int(win["gates_passed"]),
            "train/gates_total": int(win["gates_total"]),
            "train/window_complete": int(win["window_complete"]),
            "train/critic_warmup": int(in_critic_warmup),
            "perf/rollout_s": t_roll,
            "perf/update_s": t_upd,
            "perf/fps": fps,
            "perf/active_env_step_fraction": active_steps / float(n_envs * int(c["n_steps"])),
            "algorithm/learning_rate": eff_lr,
            "algorithm/entropy_coef": ent_coef,
            "algorithm/policy_loss": opt_host["policy_loss"],
            "algorithm/value_loss": opt_host["value_loss"],
            "algorithm/entropy": opt_host["entropy"],
            "algorithm/approx_kl": opt_host["approx_kl"],
            "algorithm/clip_frac": opt_host["clip_frac"],
            "algorithm/phys_id_mse": opt_host["phys_id_mse"],
            "algorithm/grad_norm": opt_host["grad_norm"],
            "algorithm/action_clip_fraction": tot_host["action_clip_fraction"],
            "task/reward_per_step": tot_host["reward_sum"] / max(active_steps, 1),
            "task/hits": tot_host["hits"],
            "task/max_trk_rad": tot_host["max_trk_rad"],
            "task/max_travel_m": tot_host["max_travel_m"],
            "task/cbf_intervened_rate": tot_host["cbf_intervened"] / max(active_steps, 1),
            "task/window/episodes": win["episodes"],
            "task/window/success_rate": win["success_rate"] if math.isfinite(win["success_rate"]) else 0.0,
            "task/window/land_err_m": win["land_err_m"] if math.isfinite(win["land_err_m"]) else 0.0,
            "task/window/center_ecc_m": win["center_ecc_m"] if math.isfinite(win["center_ecc_m"]) else 0.0,
            "task/window/apex_in_band": win["apex_in_band"] if math.isfinite(win["apex_in_band"]) else 0.0,
            "task/window/angular_rms_deg_s": win["angular_rms_deg_s"] if math.isfinite(win["angular_rms_deg_s"]) else 0.0,
            "task/window/phys_id_r2": win["phys_id_r2"] if math.isfinite(win["phys_id_r2"]) else 0.0,
        }
        if math.isfinite(win["stationary_success_rate"]):
            log_payload["task/window/stationary_success_rate"] = win["stationary_success_rate"]
        if math.isfinite(win["mobile_success_rate"]):
            log_payload["task/window/mobile_success_rate"] = win["mobile_success_rate"]
        if math.isfinite(win["mobile_travel_m"]):
            log_payload["task/window/mobile_travel_m"] = win["mobile_travel_m"]
        if math.isfinite(win["swivel_deg"]):
            log_payload["task/window/swivel_deg"] = win["swivel_deg"]
        if math.isfinite(win["elbow_z_m"]):
            log_payload["task/window/elbow_z_m"] = win["elbow_z_m"]
        d455_s = ""
        if "d455_in_fov_sum" in tot_host:
            denom_act = max(active_steps, 1)
            fov_r = tot_host["d455_in_fov_sum"] / denom_act
            clf_r = tot_host["d455_cliff_drop_sum"] / denom_act
            zmin_m = tot_host["d455_z_cam_min_m"]
            log_payload["d455/in_fov_rate"] = fov_r
            log_payload["d455/cliff_drop_rate"] = clf_r
            log_payload["d455/z_cam_min_m"] = zmin_m
            d455_s = f" fov={100.0 * fov_r:.1f}% clf={100.0 * clf_r:.2f}% zc={zmin_m:.2f}m"
        run.log(log_payload)

        sr_s = f"{100.0 * win['success_rate']:.1f}%" if math.isfinite(win["success_rate"]) else "n/a"
        ms_s = f"{100.0 * win['mobile_success_rate']:.1f}%" if math.isfinite(win["mobile_success_rate"]) else "n/a"
        mt_s = f"{win['mobile_travel_m']:.2f}m" if math.isfinite(win["mobile_travel_m"]) else "n/a"
        le_s = f"{100.0 * win['land_err_m']:.2f}cm" if math.isfinite(win["land_err_m"]) else "n/a"
        ec_s = f"{1000.0 * win['center_ecc_m']:.1f}mm" if math.isfinite(win["center_ecc_m"]) else "n/a"
        ap_s = f"{100.0 * win['apex_in_band']:.1f}%" if math.isfinite(win["apex_in_band"]) else "n/a"
        ag_s = f"{win['angular_rms_deg_s']:.1f}d/s" if math.isfinite(win["angular_rms_deg_s"]) else "n/a"
        sw_s = f"{win['swivel_deg']:+.1f}d" if math.isfinite(win["swivel_deg"]) else "n/a"
        print(
            f"[u={update:05d} s={stage}:{stage_names[stage]} su={stage_update:04d}] "
            f"rew={log_payload['task/reward_per_step']:+.4f} ep={int(win['episodes'])} "
            f"suc={sr_s} mob={ms_s}/{mt_s} land={le_s} ecc={ec_s} sw={sw_s} apex={ap_s} ang={ag_s} r2={log_payload['task/window/phys_id_r2']:.3f} "
            f"gates={win['gates_passed']}/{win['gates_total']} hold={hold}/{hold_target} "
            f"travel={tot_host['max_travel_m']:.2f}m{d455_s} fps={fps:,.0f}",
            flush=True,
        )

        # Checkpoint retention: best immediately on rank improvement, latest every N updates
        rank = _best_rank(stage, win)
        save_latest_now = (update % save_latest_every == 0)
        prune_now = (update % cleanup_every == 0)
        if rank is not None or save_latest_now:
            store.save(_build_payload(), latest=save_latest_now, rank=rank, prune=prune_now)

        # Immediate curriculum advancement at H consecutive all-gate passes
        if hold >= hold_target:
            if stage + 1 < len(stage_names):
                prev_name = stage_names[stage]
                stage += 1
                stage_update = 0
                hold = 0
                window_rows = []
                history_rows = []
                critic_cal_origin = update
                kl_lr_mult = 1.0
                learner = _init_mobile_stage_exploration(learner, stage)
                state = _reset_for_stage(stage)
                event("stage_advanced", update, from_stage=prev_name, to_stage=stage_names[stage])
                store.save(_build_payload(), latest=True, prune=True)
            else:
                completed = True
                event("converged", update, stage=stage_names[stage], hold=hold)
                break

    # Final checkpoint commit, W&B sync confirmation, and state summary
    final_rank = _best_rank(stage, _evaluate_window_gates(window_rows, stage_spec(c, stage))) if window_rows else None
    store.save(_build_payload(), latest=True, rank=final_rank, prune=True)
    event("finished", update, completed=completed, stopped=stopped, stage=stage_names[stage], elapsed_s=round(elapsed_s, 1))
    finish_online_wandb(run)
    write_json(
        directory / "state.json",
        {
            "status": "converged" if completed else ("stopped" if stopped else "budget_exhausted"),
            "converged": completed,
            "global_update": update,
            "env_steps": env_steps,
            "stage": stage_names[stage],
            "stage_index": stage,
            "hold": hold,
            "wandb_path": run.path,
            "wandb_url": run.url,
            "elapsed_s": round(elapsed_s, 2),
        },
    )
