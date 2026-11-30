"""Standalone RTX 4090 MJX PPO Trainer for 7-DoF Task-Conditioned Adaptive RL.

Trains `RL-Hist` (full DR + multi-bounce history adaptation), `RL-NoHist` (full DR,
memoryless ablation), and `RL-NoDR` (nominal physics ablation) using the repository's
canonical JAX PPO core (`pingpong_controller/algorithms/ppo.py`) with asymmetric
actor-critic and 3-phase smooth curriculum (target-hitting -> moving base -> full +/-3.2 deg
mounting bias & contact/PD/sway DR).

Exports pure-NumPy deployable `.pkl` checkpoints for 1 kHz CPU MuJoCo closed-loop evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pingpong_controller.algorithms.ppo import (
    compute_gae,
    init_layer,
    init_params,
    normal_entropy,
    normal_logprob,
    policy_value,
    adam_init,
    adam_step,
)
from pingpong_controller.tasks.mobile_juggling.config import load_verified_config
from pingpong_controller.tasks.mobile_juggling.rl_low_level_env import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    Mobile7DoFRLenv,
)


def make_ppo_update_fn(
    env: Mobile7DoFRLenv,
    *,
    num_envs: int,
    horizon: int,
    hidden_dim: int,
    num_epochs: int,
    num_minibatches: int,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    vf_coef: float,
    ent_coef: float,
    max_grad_norm: float,
):
    batch_size = num_envs * horizon
    mb_size = batch_size // num_minibatches

    def _rollout(params, env_states, a_obs, c_obs, rng, dr_scale, move_scale):
        def _step_fn(carry, _):
            st, ao, co, r_key = carry
            r_key, k_act = jax.random.split(r_key)
            mean, val = policy_value(params, ao, co)
            log_std = jnp.clip(params["log_std"], -3.2, -0.1)
            std = jnp.exp(log_std)
            noise = jax.random.normal(k_act, mean.shape, dtype=jnp.float32)
            act = mean + std * noise
            logp = normal_logprob(act, mean, log_std)

            next_st, next_ao, next_co, rew, done, info = jax.vmap(
                env.step_one, in_axes=(0, 0, None, None)
            )(st, act, dr_scale, move_scale)
            trans = (ao, co, act, logp, val, rew, done, info)
            return (next_st, next_ao, next_co, r_key), trans

        (final_st, final_ao, final_co, _), traj = jax.lax.scan(
            _step_fn, (env_states, a_obs, c_obs, rng), None, length=horizon
        )
        _, last_val = policy_value(params, final_ao, final_co)
        return final_st, final_ao, final_co, traj, last_val

    def _loss_fn(params, mb_ao, mb_co, mb_act, mb_old_logp, mb_adv, mb_ret, mb_old_val):
        mean, val = policy_value(params, mb_ao, mb_co)
        log_std = jnp.clip(params["log_std"], -3.2, -0.1)
        new_logp = normal_logprob(mb_act, mean, log_std)
        ratio = jnp.exp(new_logp - mb_old_logp)
        pg1 = -mb_adv * ratio
        pg2 = -mb_adv * jnp.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
        pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

        val_clip = mb_old_val + jnp.clip(val - mb_old_val, -clip_range, clip_range)
        vf1 = jnp.square(val - mb_ret)
        vf2 = jnp.square(val_clip - mb_ret)
        vf_loss = 0.5 * jnp.mean(jnp.maximum(vf1, vf2))

        ent = jnp.mean(normal_entropy(log_std))
        approx_kl = jnp.mean(mb_old_logp - new_logp)
        total_loss = pg_loss + vf_coef * vf_loss - ent_coef * ent
        return total_loss, (pg_loss, vf_loss, ent, approx_kl)

    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

    @jax.jit
    def train_step(params, opt_state, env_states, a_obs, c_obs, rng, lr, dr_scale, move_scale):
        rng, k_roll, k_shuf = jax.random.split(rng, 3)
        next_st, next_ao, next_co, traj, last_val = _rollout(
            params, env_states, a_obs, c_obs, k_roll, dr_scale, move_scale
        )
        ao_t, co_t, act_t, logp_t, val_t, rew_t, done_t, info_t = traj
        adv_t, ret_t = compute_gae(
            rew_t,
            done_t,
            val_t,
            last_val,
            gamma,
            gae_lambda,
            terminated=done_t & (~info_t["survived"]),
            truncated=info_t["survived"],
            timeout_values=val_t,
            time_limit_bootstrap=True,
        )
        adv_flat = adv_t.reshape(-1)
        adv_norm = (adv_flat - jnp.mean(adv_flat)) / (jnp.std(adv_flat) + 1e-8)

        flat_data = (
            ao_t.reshape(batch_size, ACTOR_OBS_DIM),
            co_t.reshape(batch_size, CRITIC_OBS_DIM),
            act_t.reshape(batch_size, ACT_DIM),
            logp_t.reshape(batch_size),
            adv_norm,
            ret_t.reshape(batch_size),
            val_t.reshape(batch_size),
        )

        def _epoch(carry, e_key):
            p, o = carry
            perm = jax.random.permutation(e_key, batch_size)
            shuf = jax.tree_util.tree_map(lambda x: x[perm].reshape((num_minibatches, mb_size) + x.shape[1:]), flat_data)

            def _mb(c_mb, mb):
                p_m, o_m = c_mb
                (_, aux), grads = grad_fn(p_m, *mb)
                p_new, o_new, _ = adam_step(p_m, grads, o_m, learning_rate=lr, max_grad_norm=max_grad_norm)
                p_new = {**p_new, "log_std": jnp.clip(p_new["log_std"], -3.2, -0.1)}
                return (p_new, o_new), aux

            (p, o), auxs = jax.lax.scan(_mb, (p, o), shuf)
            return (p, o), jax.tree_util.tree_map(jnp.mean, auxs)

        e_keys = jax.random.split(k_shuf, num_epochs)
        (params_new, opt_new), aux_e = jax.lax.scan(_epoch, (params, opt_state), e_keys)
        pg_l, vf_l, ent_l, kl_l = jax.tree_util.tree_map(jnp.mean, aux_e)

        done_f = info_t["done"].astype(jnp.float32)
        n_done = jnp.maximum(jnp.sum(done_f), 1.0)
        surv_rate = jnp.sum(info_t["survived"].astype(jnp.float32) * done_f) / n_done
        ep_ret = jnp.sum(info_t["ep_return"] * done_f) / n_done
        ep_hits = jnp.sum(info_t["ep_hits"] * done_f) / n_done
        valid_land = jnp.maximum(jnp.sum(info_t["ep_land_err_valid"] * done_f), 1.0)
        land_err = jnp.sum(info_t["ep_land_err_mean"] * info_t["ep_land_err_valid"] * done_f) / valid_land

        metrics = {
            "episodes": jnp.sum(done_f),
            "survival_rate": surv_rate,
            "ep_return": ep_ret,
            "ep_hits": ep_hits,
            "land_err_cm": land_err * 100.0,
            "pg_loss": pg_l,
            "vf_loss": vf_l,
            "entropy": ent_l,
            "approx_kl": kl_l,
            "std_mean": jnp.mean(jnp.exp(params_new["log_std"])),
        }
        return params_new, opt_new, next_st, next_ao, next_co, rng, metrics

    return train_step


def save_numpy_checkpoint(path: Path, params: dict, meta: dict) -> None:
    """Export pure-NumPy actor weights (zero JAX dependency at CPU evaluation time)."""
    np_params = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), params)
    payload = {"params": np_params, "meta": meta}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hist", "no_hist", "no_dr"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--updates", type=int, default=450)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-bias-deg", type=float, default=3.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_verified_config()
    env = Mobile7DoFRLenv(cfg, mode=args.mode, episode_s=8.0, max_bias_deg=args.max_bias_deg)
    rng = jax.random.PRNGKey(args.seed)
    rng, k_init, k_reset = jax.random.split(rng, 3)

    params = init_params(k_init, ACTOR_OBS_DIM, ACT_DIM, args.hidden_dim, critic_obs_dim=CRITIC_OBS_DIM)
    # Start cleanly near nominal IK prior with gentle smooth exploration (std ~ 0.165)
    params["log_std"] = jnp.full((ACT_DIM,), -1.8, dtype=jnp.float32)
    opt_state = adam_init(params)

    reset_keys = jax.random.split(k_reset, args.num_envs)
    init_dr = jnp.float32(0.0 if args.mode == "no_dr" else 0.25)
    init_mv = jnp.float32(0.25)
    env_states, a_obs, c_obs = jax.jit(jax.vmap(env.reset_one, in_axes=(0, None, None)))(reset_keys, init_dr, init_mv)

    train_step = make_ppo_update_fn(
        env,
        num_envs=args.num_envs,
        horizon=args.horizon,
        hidden_dim=args.hidden_dim,
        num_epochs=4,
        num_minibatches=16,
        gamma=0.992,
        gae_lambda=0.96,
        clip_range=0.18,
        vf_coef=0.25,
        ent_coef=0.0003,
        max_grad_norm=0.8,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -1e18
    t_start = time.perf_counter()

    print(f"=== Starting 7-DoF MJX PPO | mode={args.mode} | N={args.num_envs} | updates={args.updates} | device={jax.devices()[0]} ===", flush=True)
    for u in range(1, args.updates + 1):
        # Smooth 3-phase curriculum over first 40% of updates, then 60% full-envelope mastery!
        frac = u / float(args.updates)
        if args.mode == "no_dr":
            dr_s = 0.0
        else:
            dr_s = float(min(1.0, 0.25 + 0.75 * min(1.0, (u - 1) / max(1.0, 0.35 * args.updates))))
        mv_s = float(min(1.0, 0.25 + 0.75 * min(1.0, (u - 1) / max(1.0, 0.30 * args.updates))))
        # Cosine LR decay after warmup
        lr_cur = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))

        params, opt_state, env_states, a_obs, c_obs, rng, m = train_step(
            params, opt_state, env_states, a_obs, c_obs, rng,
            jnp.float32(lr_cur), jnp.float32(dr_s), jnp.float32(mv_s),
        )
        if u == 1 or u % 10 == 0 or u == args.updates:
            m_cpu = {k: float(v) for k, v in m.items()}
            elapsed = time.perf_counter() - t_start
            rec = {"update": u, "elapsed_s": round(elapsed, 1), "dr_scale": round(dr_s, 3), "move_scale": round(mv_s, 3), **m_cpu}
            history.append(rec)
            print(
                f"u={u:4d}/{args.updates} ({elapsed:6.1f}s) dr={dr_s:.2f} mv={mv_s:.2f} | "
                f"surv={m_cpu['survival_rate']*100:5.1f}% hits={m_cpu['ep_hits']:4.1f} "
                f"land={m_cpu['land_err_cm']:4.2f}cm ret={m_cpu['ep_return']:6.1f} "
                f"kl={m_cpu['approx_kl']:.4f} std={m_cpu['std_mean']:.3f}",
                flush=True,
            )
            # Track best checkpoint once at full DR & full moving-base envelope
            if (args.mode == "no_dr" or dr_s >= 0.999) and mv_s >= 0.999 and m_cpu["episodes"] >= 50:
                # Combined score: high survival + low landing error + faithful bounce period (~15 hits in 8s)
                score = (
                    100.0 * m_cpu["survival_rate"]
                    - 4.5 * m_cpu["land_err_cm"]
                    - 2.0 * abs(m_cpu["ep_hits"] - 15.0)
                    + 0.04 * m_cpu["ep_return"]
                )
                if score > best_score:
                    best_score = score
                    save_numpy_checkpoint(
                        args.out_dir / "best_policy.pkl",
                        params,
                        {
                            "mode": args.mode,
                            "update": u,
                            "hidden_dim": args.hidden_dim,
                            "actor_obs_dim": ACTOR_OBS_DIM,
                            "act_dim": ACT_DIM,
                            "act_scale": np.asarray(env.act_scale, dtype=np.float32).tolist(),
                            "max_bias_deg": args.max_bias_deg,
                            "metrics": m_cpu,
                        },
                    )
            if u % 50 == 0 or u == args.updates:
                save_numpy_checkpoint(
                    args.out_dir / "latest_policy.pkl",
                    params,
                    {
                        "mode": args.mode,
                        "update": u,
                        "hidden_dim": args.hidden_dim,
                        "actor_obs_dim": ACTOR_OBS_DIM,
                        "act_dim": ACT_DIM,
                        "act_scale": np.asarray(env.act_scale, dtype=np.float32).tolist(),
                        "max_bias_deg": args.max_bias_deg,
                        "metrics": m_cpu,
                    },
                )
                (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"=== Finished mode={args.mode} in {time.perf_counter()-t_start:.1f}s | best_score={best_score:.2f} ===", flush=True)


if __name__ == "__main__":
    main()
