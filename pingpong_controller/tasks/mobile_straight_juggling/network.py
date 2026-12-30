"""HistRL-S2R Policy Network (1D-TCN + 5-D Physics Decoder + Phase-Aware Actor-Critic) & PPO math.

Reuses the tested PPO primitives (``compute_gae``, ``adam_init``, ``adam_step``,
``normal_logprob``, ``normal_entropy``) from ``pingpong_controller.algorithms.ppo``
and enforces ``jax.lax.Precision.HIGHEST`` throughout so JAX and pure-NumPy CPU
inference agree to < 1e-6.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from pingpong_controller.algorithms.ppo import (
    adam_init,
    adam_step,
    compute_gae,
    init_layer,
    init_mlp,
    normal_entropy,
    normal_logprob,
)
from pingpong_controller.algorithms.state import TrainState

from .spec import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    HIST_FEAT_DIM,
    HIST_LEN,
    LATENT_DIM,
    PHYS_ID_DIM,
)


class HistPpoBatch(NamedTuple):
    obs: jax.Array
    critic_obs: jax.Array
    hist: jax.Array
    action: jax.Array
    logp: jax.Array
    advantages: jax.Array
    returns: jax.Array
    values: jax.Array
    valid: jax.Array
    phys_target: jax.Array
    phys_mask: jax.Array


def _ortho_conv1d(key: jax.Array, kernel: int, in_ch: int, out_ch: int, scale: float) -> dict[str, jax.Array]:
    rows = int(kernel * in_ch)
    cols = int(out_ch)
    a = jax.random.normal(key, (max(rows, cols), min(rows, cols)), dtype=jnp.float32)
    q, r = jax.numpy.linalg.qr(a)
    q = q * jnp.sign(jnp.diag(r))
    w_mat = q[:rows, :cols] if rows >= cols else q.T[:rows, :cols]
    w = (w_mat * float(scale)).reshape((kernel, in_ch, out_ch)).astype(jnp.float32)
    b = jnp.zeros((out_ch,), dtype=jnp.float32)
    return {"w": w, "b": b}


def init_histrl_params(
    key: jax.Array,
    hidden_dim: int = 256,
    initial_log_std: float = -0.5,
    *,
    use_history: bool = True,
    history_encoder: str = "tcn",
    hist_len: int = HIST_LEN,
    actor_obs_dim: int = ACTOR_OBS_DIM,
    critic_obs_dim: int = CRITIC_OBS_DIM,
) -> dict[str, Any]:
    """Initialize HistRL-S2R (TCN/MLP/GRU) or memoryless DR-RL actor, privileged critic, and optional 5-D head."""
    keys = jax.random.split(key, 12)
    s2 = math.sqrt(2.0)
    enc_mode = "none" if (not use_history) else str(history_encoder)
    if enc_mode == "none":
        pi = init_mlp(keys[5], int(actor_obs_dim), hidden_dim, ACT_DIM, 0.01)
        v = init_mlp(keys[6], int(critic_obs_dim), hidden_dim, 1, 1.0)
        log_std = jnp.full((2, ACT_DIM), float(initial_log_std), dtype=jnp.float32)
        return {"pi": pi, "v": v, "log_std": log_std}

    if enc_mode == "tcn":
        enc = {
            "c1": _ortho_conv1d(keys[0], 5, HIST_FEAT_DIM, 64, s2),
            "c2": _ortho_conv1d(keys[1], 5, 64, 64, s2),
            "c3": _ortho_conv1d(keys[2], 3, 64, 64, s2),
            "fc": init_layer(keys[3], 64 * 3, LATENT_DIM, 1.0),
        }
    elif enc_mode == "mlp":
        enc = {
            "l1": init_layer(keys[0], int(hist_len) * HIST_FEAT_DIM, 128, s2),
            "l2": init_layer(keys[1], 128, 64, s2),
            "fc": init_layer(keys[3], 64, LATENT_DIM, 1.0),
        }
    elif enc_mode == "gru":
        hdim = 64
        enc = {
            "wx": init_layer(keys[0], HIST_FEAT_DIM, 3 * hdim, 1.0),
            "wh": init_layer(keys[1], hdim, 3 * hdim, 1.0),
            "fc": init_layer(keys[3], hdim * 3, LATENT_DIM, 1.0),
        }
    else:
        raise ValueError(f"Unsupported history_encoder: {enc_mode!r}")

    id_head = init_layer(keys[4], LATENT_DIM, PHYS_ID_DIM, 0.5)
    pi = init_mlp(keys[5], int(actor_obs_dim) + LATENT_DIM, hidden_dim, ACT_DIM, 0.01)
    v = init_mlp(keys[6], int(critic_obs_dim), hidden_dim, 1, 1.0)
    # Row 0: phase 0 (Way-B placed launch & stationary), Row 1: phase 1 (mobile walk)
    log_std = jnp.full((2, ACT_DIM), float(initial_log_std), dtype=jnp.float32)
    return {"enc": enc, "id_head": id_head, "pi": pi, "v": v, "log_std": log_std}


def _mm(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.matmul(x, w, precision=jax.lax.Precision.HIGHEST)


def _apply_mlp_highest(mlp: dict[str, dict[str, jax.Array]], x: jax.Array) -> jax.Array:
    h = jnp.tanh(_mm(x, mlp["l1"]["w"]) + mlp["l1"]["b"])
    h = jnp.tanh(_mm(h, mlp["l2"]["w"]) + mlp["l2"]["b"])
    return _mm(h, mlp["out"]["w"]) + mlp["out"]["b"]


def _conv1d_highest(x: jax.Array, layer: dict[str, jax.Array], stride: int = 1) -> jax.Array:
    y = jax.lax.conv_general_dilated(
        x,
        layer["w"],
        window_strides=(stride,),
        padding="SAME",
        dimension_numbers=("NWC", "WIO", "NWC"),
        precision=jax.lax.Precision.HIGHEST,
    )
    return y + layer["b"][None, None, :]


def encode_history_jax(
    enc: dict[str, Any],
    hist: jax.Array,
    *,
    history_encoder: str = "tcn",
    hist_len: int = HIST_LEN,
) -> jax.Array:
    """Encode 20 Hz history ``[B, L, 31]`` -> ``[B, 16]`` latent ``z_t`` in ``[-1, 1]``."""
    h_in = hist[:, -int(hist_len) :, :]
    if history_encoder == "tcn":
        h = jax.nn.elu(_conv1d_highest(h_in, enc["c1"], stride=1))
        h = jax.nn.elu(_conv1d_highest(h, enc["c2"], stride=2))
        h = jax.nn.elu(_conv1d_highest(h, enc["c3"], stride=2))
        t_tail = min(3, int(h.shape[1]))
        pooled = jnp.concatenate([jnp.mean(h, axis=1), jnp.mean(h[:, -t_tail:, :], axis=1), h[:, -1, :]], axis=-1)
        return jnp.tanh(_mm(pooled, enc["fc"]["w"]) + enc["fc"]["b"])
    if history_encoder == "mlp":
        x_flat = h_in.reshape((h_in.shape[0], -1))
        u = jax.nn.elu(_mm(x_flat, enc["l1"]["w"]) + enc["l1"]["b"])
        u = jax.nn.elu(_mm(u, enc["l2"]["w"]) + enc["l2"]["b"])
        return jnp.tanh(_mm(u, enc["fc"]["w"]) + enc["fc"]["b"])
    if history_encoder == "gru":
        wx, bx = enc["wx"]["w"], enc["wx"]["b"]
        wh, bh = enc["wh"]["w"], enc["wh"]["b"]
        hdim = int(wh.shape[0])
        h0 = jnp.zeros((h_in.shape[0], hdim), dtype=jnp.float32)

        def _gru_step(hs, x_t):
            gx = _mm(x_t, wx) + bx
            gh = _mm(hs, wh) + bh
            r_g = jax.nn.sigmoid(gx[:, :hdim] + gh[:, :hdim])
            z_g = jax.nn.sigmoid(gx[:, hdim : 2 * hdim] + gh[:, hdim : 2 * hdim])
            n_g = jnp.tanh(gx[:, 2 * hdim :] + r_g * gh[:, 2 * hdim :])
            hs_n = (1.0 - z_g) * n_g + z_g * hs
            return hs_n, hs_n

        _, seq_t = jax.lax.scan(_gru_step, h0, jnp.swapaxes(h_in, 0, 1))
        seq = jnp.swapaxes(seq_t, 0, 1)  # [B, L, hdim]
        t_tail = min(3, int(seq.shape[1]))
        pooled = jnp.concatenate([jnp.mean(seq, axis=1), jnp.mean(seq[:, -t_tail:, :], axis=1), seq[:, -1, :]], axis=-1)
        return jnp.tanh(_mm(pooled, enc["fc"]["w"]) + enc["fc"]["b"])
    raise ValueError(f"Unsupported history_encoder: {history_encoder!r}")


def _phase_bounded_mean(raw: jax.Array, phase_is_mobile: jax.Array, linear_frac: float = 0.8) -> jax.Array:
    """Use smooth tanh across both phase 0 and phase 1 for zero-shock handover continuity."""
    del phase_is_mobile, linear_frac
    return jnp.tanh(raw)


def actor_critic_forward(
    params: dict[str, Any],
    obs: jax.Array,
    critic_obs: jax.Array,
    hist: jax.Array,
    min_log_std: float,
    max_log_std: float,
    *,
    history_encoder: str = "tcn",
    hist_len: int = HIST_LEN,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(mean [B,7], log_std [B,7], value [B], z [B,16], pred_phys [B,5])``."""
    if history_encoder == "none" or "enc" not in params:
        z = jnp.zeros((obs.shape[0], LATENT_DIM), dtype=jnp.float32)
        pred_phys = jnp.zeros((obs.shape[0], PHYS_ID_DIM), dtype=jnp.float32)
        x = obs
    else:
        z = encode_history_jax(params["enc"], hist, history_encoder=history_encoder, hist_len=hist_len)
        pred_phys = _mm(z, params["id_head"]["w"]) + params["id_head"]["b"]
        x = jnp.concatenate([obs, z], axis=-1)
    raw_mean = _apply_mlp_highest(params["pi"], x)
    # actor_obs[-2] is phase (0.0=launch/stationary, 1.0=mobile straight walk)
    phase_mobile = obs[..., -2] > 0.5
    mean = _phase_bounded_mean(raw_mean, phase_mobile)
    clipped_std = jnp.clip(params["log_std"], float(min_log_std), float(max_log_std))
    row_idx = phase_mobile.astype(jnp.int32)
    log_std = clipped_std[row_idx]
    value = _apply_mlp_highest(params["v"], critic_obs).squeeze(-1)
    return mean, log_std, value, z, pred_phys


def critic_value_only(params: dict[str, Any], critic_obs: jax.Array) -> jax.Array:
    return _apply_mlp_highest(params["v"], critic_obs).squeeze(-1)


def make_rollout_and_update(env, config: dict[str, Any]):
    """Build JIT-compiled batched rollout and PPO + causal 5-D physics-ID update functions."""
    n_steps = int(config["n_steps"])
    n_envs = int(config["n_envs"])
    minibatch_size = int(config["minibatch_size"])
    update_epochs = int(config["update_epochs"])
    gamma = float(config["gamma"])
    gae_lambda = float(config["gae_lambda"])
    clip_range = float(config["clip_range"])
    vf_coef = float(config["vf_coef"])
    max_grad_norm = float(config["max_grad_norm"])
    min_log_std = float(config["min_log_std"])
    max_log_std = float(config["max_log_std"])
    use_history = bool(config.get("use_history", True))
    history_encoder = "none" if (not use_history) else str(config.get("history_encoder", "tcn"))
    hist_len = int(config.get("hist_len", HIST_LEN))
    phys_id_coef = 0.0 if history_encoder == "none" else float(config.get("phys_id_loss_coef", 0.25))
    adam_b1 = float(config.get("adam_beta1", 0.9))
    adam_b2 = float(config.get("adam_beta2", 0.999))
    adam_eps = float(config.get("adam_epsilon", 1e-5))
    reward_scale = float(config.get("reward_scale", 1.0))

    @jax.jit
    def rollout(params, state, rng, stage):
        aobs, cobs, _ = jax.vmap(env.observe)(state)

        def _step_fn(carry, _):
            st, obs_c, cobs_c, key = carry
            key, k_act = jax.random.split(key)
            hist_c = st.hist_buf
            valid = jax.vmap(env.transition_active)(st)
            mean, log_std, val, _, pred_p_step = actor_critic_forward(
                params,
                obs_c,
                cobs_c,
                hist_c,
                min_log_std,
                max_log_std,
                history_encoder=history_encoder,
                hist_len=hist_len,
            )
            act = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape, dtype=jnp.float32)
            logp = normal_logprob(act, mean, log_std)
            st_n, obs_n, cobs_n, rew, done, m = jax.vmap(env.step, in_axes=(0, 0, None))(st, act, stage)
            return (st_n, obs_n, cobs_n, key), (
                obs_c,
                cobs_c,
                hist_c,
                act,
                logp,
                val,
                rew,
                done,
                valid,
                pred_p_step,
                m,
            )

        (state_n, _, cobs_last, rng_n), traj = jax.lax.scan(
            _step_fn, (state, aobs, cobs, rng), None, length=n_steps
        )
        obs_t, cobs_t, hist_t, act_t, logp_t, val_t, rew_t, done_t, valid_t, pred_p_t, m_t = traj
        last_val = critic_value_only(params, cobs_last)

        # Bootstrap value on clean episode horizon truncation (non-failure success) so long 60s returns stay consistent
        learn_rew = rew_t * jnp.float32(reward_scale)
        truncated = done_t & (m_t["successes"] > 0.5)
        learn_rew = learn_rew + jnp.where(truncated, jnp.float32(gamma) * val_t, jnp.float32(0.0))

        adv, ret = compute_gae(learn_rew, done_t | (~valid_t), val_t, last_val, gamma, gae_lambda)
        cnt = jnp.maximum(jnp.sum(valid_t), jnp.float32(1.0))
        adv_mean = jnp.sum(jnp.where(valid_t, adv, 0.0)) / cnt
        adv_std = jnp.sqrt(jnp.sum(jnp.where(valid_t, (adv - adv_mean) ** 2, 0.0)) / cnt)
        adv_norm = jnp.where(valid_t, (adv - adv_mean) / (adv_std + 1e-8), jnp.float32(0.0))

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        batch = HistPpoBatch(
            obs=flat(obs_t),
            critic_obs=flat(cobs_t),
            hist=flat(hist_t),
            action=flat(act_t),
            logp=flat(logp_t),
            advantages=flat(adv_norm),
            returns=flat(ret),
            values=flat(val_t),
            valid=flat(valid_t),
            phys_target=flat(m_t["phys_id_target"]),
            phys_mask=flat(m_t["phys_id_mask"]),
        )

        # Reuse per-step decoded physics predictions (avoids running Conv1D on full 524k batch at once!)
        pred_p = flat(pred_p_t)
        pmask = batch.phys_mask * batch.valid[:, None].astype(jnp.float32)
        p_cnt = jnp.maximum(jnp.sum(pmask, axis=0), 1.0)
        t_mean = jnp.sum(batch.phys_target * pmask, axis=0) / p_cnt
        ss_res = jnp.sum(((pred_p - batch.phys_target) ** 2) * pmask, axis=0)
        ss_tot = jnp.sum(((batch.phys_target - t_mean[None, :]) ** 2) * pmask, axis=0)
        # Only compute R^2 on dimensions that actually have non-zero variance (e.g. DR > 0)
        r2_per_dim = jnp.where(ss_tot > 1e-4, 1.0 - ss_res / jnp.maximum(ss_tot, 1e-6), jnp.float32(1.0))

        totals = {
            k: (
                jnp.max(v)
                if k in ("max_trk_rad", "max_travel_m")
                else (jnp.min(v) if k == "d455_z_cam_min_m" else jnp.sum(v, axis=(0, 1)))
            )
            for k, v in m_t.items()
            if k not in ("phys_id_target", "phys_id_mask")
        }
        totals["reward_sum"] = jnp.sum(rew_t)
        totals["active_steps"] = jnp.sum(valid_t)
        totals["action_clip_fraction"] = jnp.sum((jnp.abs(act_t) > 1.0) & valid_t[..., None]) / (cnt * ACT_DIM)
        totals["phys_r2_mean"] = jnp.mean(r2_per_dim)
        totals["phys_r2_dims"] = r2_per_dim
        totals["phys_active_count"] = jnp.sum(pmask)
        return state_n, rng_n, batch, totals

    def _loss_fn(params, mini: HistPpoBatch, ent_coef: jax.Array):
        valid = mini.valid.astype(jnp.float32)
        cnt = jnp.maximum(jnp.sum(valid), 1.0)
        mean, log_std, value, _, pred_phys = actor_critic_forward(
            params,
            mini.obs,
            mini.critic_obs,
            mini.hist,
            min_log_std,
            max_log_std,
            history_encoder=history_encoder,
            hist_len=hist_len,
        )
        logp = normal_logprob(mini.action, mean, log_std)
        ratio = jnp.exp(logp - mini.logp)
        pg1 = -mini.advantages * ratio
        pg2 = -mini.advantages * jnp.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
        policy_loss = jnp.sum(jnp.maximum(pg1, pg2) * valid) / cnt

        v_clip = mini.values + jnp.clip(value - mini.values, -clip_range, clip_range)
        vf1 = (value - mini.returns) ** 2
        vf2 = (v_clip - mini.returns) ** 2
        value_loss = 0.5 * jnp.sum(jnp.maximum(vf1, vf2) * valid) / cnt

        ent = jnp.sum(normal_entropy(log_std) * valid) / cnt
        approx_kl = jnp.sum(((ratio - 1.0) - (logp - mini.logp)) * valid) / cnt
        clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > clip_range).astype(jnp.float32) * valid) / cnt

        # Causal 5-D physical identification supervision loss (Proposition 2 masked)
        pmask = mini.phys_mask * valid[:, None]
        p_cnt = jnp.maximum(jnp.sum(pmask), 1.0)
        phys_mse = jnp.sum(((pred_phys - mini.phys_target) ** 2) * pmask) / p_cnt

        total = policy_loss + jnp.float32(vf_coef) * value_loss - ent_coef * ent + jnp.float32(phys_id_coef) * phys_mse
        return total, {
            "loss": total,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": ent,
            "approx_kl": approx_kl,
            "clip_frac": clip_frac,
            "phys_id_mse": phys_mse,
        }

    value_and_grad = jax.value_and_grad(_loss_fn, has_aux=True)
    total_samples = n_envs * n_steps

    @jax.jit
    def update(learner: TrainState, batch: HistPpoBatch, rng: jax.Array, hyperparams: jax.Array):
        lr, ent_coef, std_lr_scale, actor_enabled_f = hyperparams[0], hyperparams[1], hyperparams[2], hyperparams[3]
        actor_enabled = actor_enabled_f > 0.5

        def _mask_actor(updated, original):
            return {
                k: (
                    v
                    if k == "v"
                    else jax.tree_util.tree_map(lambda a, b: jnp.where(actor_enabled, a, b), v, original[k])
                )
                for k, v in updated.items()
            }

        def _epoch(carry, _):
            lrn, key = carry
            key, k_perm = jax.random.split(key)
            perms = jax.random.permutation(k_perm, total_samples).reshape(-1, minibatch_size)

            def _mb(st, idx):
                mini = jax.tree_util.tree_map(lambda x: x[idx], batch)

                def _apply(_):
                    (_, diag), grad = value_and_grad(st.params, mini, ent_coef)
                    grad = _mask_actor(grad, jax.tree_util.tree_map(jnp.zeros_like, grad))
                    params_n, opt_n, gnorm = adam_step(
                        st.params, grad, st.opt, lr, max_grad_norm, beta1=adam_b1, beta2=adam_b2, eps=adam_eps
                    )
                    params_n["log_std"] = jnp.clip(
                        st.params["log_std"] + std_lr_scale * (params_n["log_std"] - st.params["log_std"]),
                        min_log_std,
                        max_log_std,
                    )
                    params_n = _mask_actor(params_n, st.params)
                    opt_n = opt_n._replace(m=_mask_actor(opt_n.m, st.opt.m), v=_mask_actor(opt_n.v, st.opt.v))
                    return TrainState(params_n, opt_n), {**diag, "grad_norm": gnorm}

                def _skip(_):
                    z = jnp.float32(0.0)
                    return st, {
                        "loss": z,
                        "policy_loss": z,
                        "value_loss": z,
                        "entropy": z,
                        "approx_kl": z,
                        "clip_frac": z,
                        "phys_id_mse": z,
                        "grad_norm": z,
                    }

                return jax.lax.cond(jnp.any(mini.valid), _apply, _skip, operand=None)

            lrn_n, mb_stats = jax.lax.scan(_mb, lrn, perms)
            return (lrn_n, key), mb_stats

        (learner_n, rng_n), ep_stats = jax.lax.scan(_epoch, (learner, rng), None, length=update_epochs)
        means = jax.tree_util.tree_map(jnp.mean, ep_stats)
        return learner_n, rng_n, means

    return rollout, update
