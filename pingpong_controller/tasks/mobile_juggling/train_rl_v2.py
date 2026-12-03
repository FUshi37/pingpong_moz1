"""Single-Stage Asymmetric PPO Trainer for Direct 7-DoF Joint-Velocity Mobile Juggling (H3).

Supports four matched-budget modes sharing the identical physics, reward, and 7-DoF velocity interface:
  - `inter_hist`  (Ours)       : Full DR + 1D-TCN over full ball+arm interaction history H_t (32 x 37)
  - `proprio_rma` (RMA)        : Full DR + identical 1D-TCN with exteroceptive ball cols 0:6 masked to 0
  - `dr_memless`  (JuggleRL)   : Full DR + memoryless actor (no history latent)
  - `no_dr`       (Nominal)    : Zero DR + memoryless actor

Pure single-stage end-to-end PPO (no Teacher-Student distillation): the actor trains the 1D-TCN
history encoder and policy head end-to-end from PPO gradients while the asymmetric critic receives
privileged physical parameters `e_phys` (and optional linear probing tracks online bias identifiability).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import load_verified_config
from .rl_juggle_v2_env import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    HIST_BALL_COLS,
    HIST_FEAT_DIM,
    HIST_LEN,
    PHYS_ID_DIM,
    PRIV_DIM,
    DirectJointVelJuggleEnv,
)


LATENT_DIM = 16


# ---------------------------------------------------------------------------
# Pure JAX / NumPy Networks (Asymmetric Actor with 1D-TCN + Privileged Critic)
# ---------------------------------------------------------------------------


def _ortho_init(rng: jax.Array, shape: Tuple[int, ...], scale: float) -> jax.Array:
    """Orthogonal initialization for linear and Conv1D weights."""
    if len(shape) == 2:
        rows, cols = shape
    else:
        # Conv1D weight shape: (kernel_size, in_ch, out_ch)
        rows = int(np.prod(shape[:-1]))
        cols = shape[-1]
    a = jax.random.normal(rng, (rows, cols), dtype=jnp.float32)
    u, _, vt = jnp.linalg.svd(a, full_matrices=False)
    q = u if u.shape == (rows, cols) else vt
    return (scale * q.reshape(shape)).astype(jnp.float32)


def init_params(rng: jax.Array, use_history: bool, hidden: int = 256) -> Dict[str, Any]:
    keys = jax.random.split(rng, 16)
    s2 = math.sqrt(2.0)

    actor_in = ACTOR_OBS_DIM + (LATENT_DIM if use_history else 0)
    params: Dict[str, Any] = {
        "pi": {
            "l1": {"w": _ortho_init(keys[0], (actor_in, hidden), s2), "b": jnp.zeros(hidden, dtype=jnp.float32)},
            "l2": {"w": _ortho_init(keys[1], (hidden, hidden), s2), "b": jnp.zeros(hidden, dtype=jnp.float32)},
            "out": {"w": _ortho_init(keys[2], (hidden, ACT_DIM), 0.01), "b": jnp.zeros(ACT_DIM, dtype=jnp.float32)},
            "log_std": jnp.full((ACT_DIM,), -0.65, dtype=jnp.float32),
        },
        "vf": {
            "l1": {"w": _ortho_init(keys[3], (CRITIC_OBS_DIM, hidden), s2), "b": jnp.zeros(hidden, dtype=jnp.float32)},
            "l2": {"w": _ortho_init(keys[4], (hidden, hidden), s2), "b": jnp.zeros(hidden, dtype=jnp.float32)},
            "out": {"w": _ortho_init(keys[5], (hidden, 1), 1.0), "b": jnp.zeros(1, dtype=jnp.float32)},
        },
    }
    if use_history:
        # Multi-scale shock-aware 3-layer 1D-TCN over (32, 33) @ 20 Hz -> 16-D latent + 85-param linear decoder
        params["enc"] = {
            "c1": {"w": _ortho_init(keys[6], (5, HIST_FEAT_DIM, 64), s2), "b": jnp.zeros(64, dtype=jnp.float32)},
            "c2": {"w": _ortho_init(keys[7], (5, 64, 64), s2), "b": jnp.zeros(64, dtype=jnp.float32)},
            "c3": {"w": _ortho_init(keys[8], (3, 64, 64), s2), "b": jnp.zeros(64, dtype=jnp.float32)},
            "fc": {"w": _ortho_init(keys[9], (64 * 3, LATENT_DIM), 1.0), "b": jnp.zeros(LATENT_DIM, dtype=jnp.float32)},
        }
        params["id_head"] = {
            "w": _ortho_init(keys[10], (LATENT_DIM, PHYS_ID_DIM), 0.5),
            "b": jnp.zeros(PHYS_ID_DIM, dtype=jnp.float32),
        }
    return params


def _conv1d_jax(x: jax.Array, w: jax.Array, b: jax.Array, stride: int = 1) -> jax.Array:
    """x: [B, T, C_in], w: [K, C_in, C_out] -> [B, T_out, C_out] with SAME padding."""
    y = jax.lax.conv_general_dilated(
        x,
        w,
        window_strides=(stride,),
        padding="SAME",
        dimension_numbers=("NWC", "WIO", "NWC"),
    )
    return y + b[None, None, :]


def encode_history_jax(enc: Dict[str, Any], hist: jax.Array) -> jax.Array:
    """hist: [B, 32, 33] -> z: [B, 16] in [-1, 1] via multi-scale (global + recent 0.6 s + latest) pooling."""
    h = jax.nn.elu(_conv1d_jax(hist, enc["c1"]["w"], enc["c1"]["b"], stride=1))
    h = jax.nn.elu(_conv1d_jax(h, enc["c2"]["w"], enc["c2"]["b"], stride=2))   # T=16
    h = jax.nn.elu(_conv1d_jax(h, enc["c3"]["w"], enc["c3"]["b"], stride=2))   # T=8
    pooled = jnp.concatenate([jnp.mean(h, axis=1), jnp.mean(h[:, -3:, :], axis=1), h[:, -1, :]], axis=-1)
    return jnp.tanh(pooled @ enc["fc"]["w"] + enc["fc"]["b"])


def actor_forward_jax(
    params: Dict[str, Any],
    obs: jax.Array,
    hist: jax.Array,
    use_history: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    if use_history:
        z = encode_history_jax(params["enc"], hist)
        x = jnp.concatenate([obs, z], axis=-1)
    else:
        z = jnp.zeros((obs.shape[0], LATENT_DIM), dtype=jnp.float32)
        x = obs
    pi = params["pi"]
    x = jnp.tanh(x @ pi["l1"]["w"] + pi["l1"]["b"])
    x = jnp.tanh(x @ pi["l2"]["w"] + pi["l2"]["b"])
    mean = x @ pi["out"]["w"] + pi["out"]["b"]
    log_std = jnp.clip(pi["log_std"], -2.2, 0.3)
    return mean, log_std, z


def critic_forward_jax(params: Dict[str, Any], cobs: jax.Array) -> jax.Array:
    vf = params["vf"]
    x = jnp.tanh(cobs @ vf["l1"]["w"] + vf["l1"]["b"])
    x = jnp.tanh(x @ vf["l2"]["w"] + vf["l2"]["b"])
    return (x @ vf["out"]["w"] + vf["out"]["b"]).squeeze(-1)


# ---------------------------------------------------------------------------
# Pure NumPy CPU Inference Runtime (Zero JAX dependency for 200 Hz deployment)
# ---------------------------------------------------------------------------


def _conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1) -> np.ndarray:
    """Single-sample SAME-padded Conv1D in pure NumPy. x: [T, C_in], w: [K, C_in, C_out]."""
    T, C_in = x.shape
    K, _, C_out = w.shape
    out_len = (T + stride - 1) // stride
    pad_total = max((out_len - 1) * stride + K - T, 0)
    pad_l = pad_total // 2
    pad_r = pad_total - pad_l
    xp = np.pad(x, ((pad_l, pad_r), (0, 0)), mode="constant")
    # Vectorized strided im2col for tiny (T<=32, K<=5) tensor -> ~0.03 ms!
    s0, s1 = xp.strides
    windows = np.lib.stride_tricks.as_strided(
        xp, shape=(out_len, K, C_in), strides=(s0 * stride, s0, s1)
    )
    out = np.einsum("tkc,kco->to", windows, w, optimize=True) + b[None, :]
    return out.astype(np.float32)


def _elu_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0))).astype(np.float32)


class NumpyDirectJointPolicy:
    """Fast pure-NumPy 200 Hz runtime for Direct 7-DoF Joint-Velocity RL policies."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self.mode: str = str(payload["mode"])
        self.use_history: bool = bool(payload["use_history"])
        self.mask_ball_hist: bool = bool(payload["mask_ball_hist"])
        self.hist_ball_cols: int = int(payload.get("hist_ball_cols", HIST_BALL_COLS))
        self.params = payload["params"]
        self.obs_mean = np.asarray(payload["obs_mean"], dtype=np.float32)
        self.obs_std = np.asarray(payload["obs_std"], dtype=np.float32)
        self._cached_z = np.zeros(LATENT_DIM, dtype=np.float32)

    @classmethod
    def from_checkpoint(cls, path: Path) -> "NumpyDirectJointPolicy":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        return cls(payload)

    def encode_history(self, hist_buf: np.ndarray) -> np.ndarray:
        if not self.use_history:
            return np.zeros(LATENT_DIM, dtype=np.float32)
        h = np.asarray(hist_buf, dtype=np.float32)
        if self.mask_ball_hist:
            h = h.copy()
            h[:, : self.hist_ball_cols] = 0.0
        enc = self.params["enc"]
        h = _elu_np(_conv1d_np(h, enc["c1"]["w"], enc["c1"]["b"], stride=1))
        h = _elu_np(_conv1d_np(h, enc["c2"]["w"], enc["c2"]["b"], stride=2))
        h = _elu_np(_conv1d_np(h, enc["c3"]["w"], enc["c3"]["b"], stride=2))
        if enc["fc"]["w"].shape[0] == h.shape[1] * 3:
            pooled = np.concatenate([np.mean(h, axis=0), np.mean(h[-3:], axis=0), h[-1]], axis=0)
        else:
            pooled = np.concatenate([np.mean(h, axis=0), h[-1]], axis=0)
        z = np.tanh(pooled @ enc["fc"]["w"] + enc["fc"]["b"]).astype(np.float32)
        self._cached_z = z
        return z

    def decode_physics(self, z: np.ndarray | None = None) -> Dict[str, float]:
        """Linearly decode 5-D body-frame physical state theta_hat = W_id z_t + b_id for upward BiSync coupling."""
        if (not self.use_history) or ("id_head" not in self.params):
            return {
                "mount_roll_rad": 0.0,
                "mount_pitch_rad": 0.0,
                "aero_body_x": 0.0,
                "aero_body_y": 0.0,
                "dampratio_delta": 0.0,
                "e_eff": 0.678,
            }
        zv = self._cached_z if z is None else np.asarray(z, dtype=np.float32)
        head = self.params["id_head"]
        raw = (zv @ head["w"] + head["b"]).astype(np.float64)
        mount_roll = float(np.clip(raw[0] * math.radians(5.0), -math.radians(9.5), math.radians(9.5)))
        mount_pitch = float(np.clip(raw[1] * math.radians(5.0), -math.radians(9.5), math.radians(9.5)))
        aero_bx = float(np.clip(raw[2] * 1.0, -2.0, 2.0))
        aero_by = float(np.clip(raw[3] * 1.0, -2.0, 2.0))
        dr_delta = float(np.clip(raw[4] * 0.08, -0.075, 0.115))
        e_eff = float(np.clip(0.678 - 1.32 * dr_delta, 0.50, 0.85))
        return {
            "mount_roll_rad": mount_roll,
            "mount_pitch_rad": mount_pitch,
            "aero_body_x": aero_bx,
            "aero_body_y": aero_by,
            "dampratio_delta": dr_delta,
            "e_eff": e_eff,
        }

    def act(self, actor_obs: np.ndarray, hist_buf: np.ndarray | None = None, recompute_z: bool = True) -> np.ndarray:
        obs_n = np.clip((np.asarray(actor_obs, dtype=np.float32) - self.obs_mean) / self.obs_std, -8.0, 8.0)
        if self.use_history:
            if recompute_z and hist_buf is not None:
                z = self.encode_history(hist_buf)
            else:
                z = self._cached_z
            x = np.concatenate([obs_n, z], axis=0)
        else:
            x = obs_n
        pi = self.params["pi"]
        x = np.tanh(x @ pi["l1"]["w"] + pi["l1"]["b"])
        x = np.tanh(x @ pi["l2"]["w"] + pi["l2"]["b"])
        mean = x @ pi["out"]["w"] + pi["out"]["b"]
        return np.clip(mean, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Adam Optimizer & Running Observation Normalizer
# ---------------------------------------------------------------------------


def _adam_init(params):
    return (
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jnp.int32(0),
    )


def _adam_step(params, grads, opt_state, lr: float, max_grad_norm: float = 0.5):
    m, v, step = opt_state
    step = step + jnp.int32(1)
    gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)) + 1e-12)
    scale = jnp.minimum(1.0, max_grad_norm / (gnorm + 1e-8))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    b1, b2, eps = 0.9, 0.999, 1e-5
    m = jax.tree_util.tree_map(lambda m_, g_: b1 * m_ + (1.0 - b1) * g_, m, grads)
    v = jax.tree_util.tree_map(lambda v_, g_: b2 * v_ + (1.0 - b2) * (g_ * g_), v, grads)
    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    params = jax.tree_util.tree_map(
        lambda p_, m_, v_: p_ - lr * (m_ / bc1) / (jnp.sqrt(v_ / bc2) + eps),
        params,
        m,
        v,
    )
    return params, (m, v, step), gnorm


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------


def train(
    mode: str,
    out_dir: Path,
    *,
    num_envs: int = 2048,
    rollout_len: int = 128,
    num_updates: int = 800,
    lr_init: float = 3e-4,
    lr_final: float = 3e-5,
    ppo_epochs: int = 4,
    num_minibatches: int = 32,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.004,
    vf_coef: float = 0.5,
    id_coef: float = 0.25,
    hidden: int = 256,
    seed: int = 42,
    max_bias_deg: float = 5.5,
    max_aero_acc: float = 1.35,
    log_every: int = 20,
    resume_from: Path | None = None,
    resume_std: float = 0.18,
) -> Path:
    assert mode in ("inter_hist", "proprio_rma", "dr_memless", "no_dr"), f"Unknown mode: {mode}"
    use_history = mode in ("inter_hist", "proprio_rma")
    mask_ball_hist = mode == "proprio_rma"
    enable_dr = mode != "no_dr"

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_verified_config()
    env = DirectJointVelJuggleEnv(cfg, enable_dr=enable_dr, max_bias_deg=max_bias_deg, max_aero_acc=max_aero_acc)

    rng = jax.random.PRNGKey(seed)
    rng, k_param, k_env = jax.random.split(rng, 3)
    params = init_params(k_param, use_history=use_history, hidden=hidden)

    # Running observation normalizer for actor & critic obs
    obs_mean = jnp.zeros(ACTOR_OBS_DIM, dtype=jnp.float32)
    obs_var = jnp.ones(ACTOR_OBS_DIM, dtype=jnp.float32)
    obs_cnt = jnp.float32(1e-4)
    cobs_mean = jnp.zeros(CRITIC_OBS_DIM, dtype=jnp.float32)
    cobs_var = jnp.ones(CRITIC_OBS_DIM, dtype=jnp.float32)
    cobs_cnt = jnp.float32(1e-4)

    if resume_from is not None:
        with Path(resume_from).open("rb") as f:
            ck = pickle.load(f)
        params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), ck["params"])
        # Gently lift std floor on cosine restart for sharp local precision refinement
        if resume_std > 0.0:
            params["pi"]["log_std"] = jnp.maximum(params["pi"]["log_std"], jnp.float32(math.log(resume_std)))
        obs_mean = jnp.asarray(ck["obs_mean"], dtype=jnp.float32)
        obs_var = jnp.asarray(ck["obs_std"], dtype=jnp.float32) ** 2
        obs_cnt = jnp.float32(1e7)
        if "cobs_mean" in ck and "cobs_std" in ck:
            cobs_mean = jnp.asarray(ck["cobs_mean"], dtype=jnp.float32)
            cobs_var = jnp.asarray(ck["cobs_std"], dtype=jnp.float32) ** 2
            cobs_cnt = jnp.float32(1e7)
        else:
            cobs_mean = cobs_mean.at[:ACTOR_OBS_DIM].set(obs_mean)
            cobs_var = cobs_var.at[:ACTOR_OBS_DIM].set(obs_var)
        print(f"[train_rl_v2] Resumed weights & obs stats from {resume_from}", flush=True)

    opt_state = _adam_init(params)

    vmap_reset = jax.jit(jax.vmap(env.reset))
    vmap_step = jax.vmap(env.step)

    env_keys = jax.random.split(k_env, num_envs)
    states, mjx_models, aobs, cobs, privs = vmap_reset(env_keys)

    def _mask_hist(h: jax.Array) -> jax.Array:
        if mask_ball_hist:
            return h.at[..., :HIST_BALL_COLS].set(0.0)
        return h

    def _norm(x, m, v):
        return jnp.clip((x - m) / jnp.sqrt(v + 1e-6), -8.0, 8.0)

    @jax.jit
    def _collect_and_update(
        params,
        opt_state,
        states,
        mjx_models,
        aobs,
        cobs,
        obs_mean,
        obs_var,
        obs_cnt,
        cobs_mean,
        cobs_var,
        cobs_cnt,
        rng,
        lr,
        ent_c,
    ):
        # 1. Collect rollout_len steps across num_envs parallel environments
        def _step_fn(carry, _):
            st, mm, ao, co, rkey = carry
            rkey, k_act = jax.random.split(rkey)
            ao_n = _norm(ao, obs_mean, obs_var)
            co_n = _norm(co, cobs_mean, cobs_var)
            h_in = _mask_hist(st.hist_buf)
            mean, log_std, _ = actor_forward_jax(params, ao_n, h_in, use_history)
            std = jnp.exp(log_std)
            act = mean + std * jax.random.normal(k_act, mean.shape, dtype=jnp.float32)
            logp = -0.5 * jnp.sum(((act - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi), axis=-1)
            val = critic_forward_jax(params, co_n)

            st_n, mm_n, ao_next, co_next, priv_next, rew, done, info = vmap_step(st, mm, act)
            trans = (ao, co, h_in, act, logp, val, rew, done, info)
            return (st_n, mm_n, ao_next, co_next, rkey), trans

        (states, mjx_models, aobs, cobs, rng), traj = jax.lax.scan(
            _step_fn, (states, mjx_models, aobs, cobs, rng), None, length=rollout_len
        )
        b_ao, b_co, b_h, b_act, b_logp, b_val, b_rew, b_done, b_info = traj

        # Update running obs stats (parallel Welford merge)
        flat_ao = b_ao.reshape(-1, ACTOR_OBS_DIM)
        flat_co = b_co.reshape(-1, CRITIC_OBS_DIM)
        n_batch = jnp.float32(flat_ao.shape[0])

        def _merge_stats(m, v, c, x):
            bm = jnp.mean(x, axis=0)
            bv = jnp.var(x, axis=0)
            delta = bm - m
            tot = c + n_batch
            nm = m + delta * (n_batch / tot)
            nv = (v * c + bv * n_batch + (delta ** 2) * (c * n_batch / tot)) / tot
            return nm, nv, tot

        obs_mean, obs_var, obs_cnt = _merge_stats(obs_mean, obs_var, obs_cnt, flat_ao)
        cobs_mean, cobs_var, cobs_cnt = _merge_stats(cobs_mean, cobs_var, cobs_cnt, flat_co)

        # Bootstrap value & GAE
        last_val = critic_forward_jax(params, _norm(cobs, cobs_mean, cobs_var))

        def _gae_step(carry, xs):
            gae, next_v = carry
            rew_t, val_t, done_t = xs
            not_done = 1.0 - done_t.astype(jnp.float32)
            delta = rew_t + gamma * next_v * not_done - val_t
            gae = delta + gamma * gae_lambda * not_done * gae
            return (gae, val_t), gae

        _, adv = jax.lax.scan(
            _gae_step,
            (jnp.zeros(num_envs, dtype=jnp.float32), last_val),
            (b_rew, b_val, b_done),
            reverse=True,
        )
        ret = adv + b_val

        # Flatten batch: [T * N, ...]
        B = rollout_len * num_envs
        ao_f = _norm(b_ao, obs_mean, obs_var).reshape(B, ACTOR_OBS_DIM)
        co_f = _norm(b_co, cobs_mean, cobs_var).reshape(B, CRITIC_OBS_DIM)
        h_f = b_h.reshape(B, HIST_LEN, HIST_FEAT_DIM) if use_history else jnp.zeros((1, 1, 1), dtype=jnp.float32)
        id_tgt_f = b_info["phys_id_target"].reshape(B, PHYS_ID_DIM) if use_history else jnp.zeros((1, PHYS_ID_DIM), dtype=jnp.float32)
        id_msk_f = b_info["phys_id_mask"].reshape(B, PHYS_ID_DIM) if use_history else jnp.zeros((1, PHYS_ID_DIM), dtype=jnp.float32)
        act_f = b_act.reshape(B, ACT_DIM)
        logp_f = b_logp.reshape(B)
        adv_f = adv.reshape(B)
        adv_f = (adv_f - jnp.mean(adv_f)) / (jnp.std(adv_f) + 1e-8)
        ret_f = ret.reshape(B)
        mb_size = B // num_minibatches

        def _ppo_epoch(carry, _):
            p, os_, rk = carry
            rk, k_perm = jax.random.split(rk)
            perm = jax.random.permutation(k_perm, B).reshape(num_minibatches, mb_size)

            def _mb_step(c_mb, idx):
                p_m, os_m = c_mb
                ao_m = ao_f[idx]
                co_m = co_f[idx]
                h_m = h_f[idx] if use_history else h_f
                id_t_m = id_tgt_f[idx] if use_history else id_tgt_f
                id_k_m = id_msk_f[idx] if use_history else id_msk_f
                act_m = act_f[idx]
                old_lp = logp_f[idx]
                adv_m = adv_f[idx]
                ret_m = ret_f[idx]

                def _loss_fn(pp):
                    mean, log_std, z_m = actor_forward_jax(pp, ao_m, h_m, use_history)
                    std = jnp.exp(log_std)
                    lp = -0.5 * jnp.sum(((act_m - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi), axis=-1)
                    ratio = jnp.exp(lp - old_lp)
                    pg1 = -adv_m * ratio
                    pg2 = -adv_m * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                    ent = jnp.mean(jnp.sum(log_std + 0.5 * math.log(2.0 * math.pi * math.e), axis=-1))
                    v_pred = critic_forward_jax(pp, co_m)
                    v_loss = 0.5 * jnp.mean((v_pred - ret_m) ** 2)
                    if use_history and id_coef > 0.0:
                        theta_hat = z_m @ pp["id_head"]["w"] + pp["id_head"]["b"]
                        id_w = jnp.array([1.0, 1.0, 1.0, 1.0, 1.8], dtype=jnp.float32)
                        w_msk = id_k_m * id_w[None, :]
                        id_sq = ((theta_hat - id_t_m) ** 2) * w_msk
                        id_loss = jnp.sum(id_sq) / jnp.maximum(jnp.sum(w_msk), 1.0)
                    else:
                        id_loss = jnp.float32(0.0)
                    loss = pg_loss + vf_coef * v_loss - ent_c * ent + id_coef * id_loss
                    approx_kl = jnp.mean(old_lp - lp)
                    return loss, (pg_loss, v_loss, ent, approx_kl, id_loss)

                (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p_m)
                p_m, os_m, gn = _adam_step(p_m, grads, os_m, lr)
                return (p_m, os_m), (loss, aux[0], aux[1], aux[2], aux[3], aux[4], gn)

            (p, os_), stats = jax.lax.scan(_mb_step, (p, os_), perm)
            return (p, os_, rk), stats

        (params, opt_state, rng), stats = jax.lax.scan(_ppo_epoch, (params, opt_state, rng), None, length=ppo_epochs)

        # Episode metrics over completed episodes in this rollout
        done_f = b_done.astype(jnp.float32)
        n_done = jnp.maximum(jnp.sum(done_f), 1.0)
        mean_ep_ret = jnp.sum(b_info["ep_return"] * done_f) / n_done
        mean_hits = jnp.sum(b_info["hit_count"].astype(jnp.float32) * done_f) / n_done
        surv_rate = jnp.sum(b_info["timed_out"].astype(jnp.float32) * done_f) / n_done
        tot_land_cnt = jnp.maximum(jnp.sum(b_info["land_err_cnt"] * done_f), 1.0)
        mean_land_cm = (jnp.sum(b_info["land_err_sum"] * done_f) / tot_land_cnt) * 100.0
        mean_apex_cm = (jnp.sum(b_info["apex_sum"] * done_f) / tot_land_cnt) * 100.0
        tot_sweet_cnt = jnp.maximum(jnp.sum(b_info["sweet_cnt"] * done_f), 1.0)
        mean_sweet_cm = (jnp.sum(b_info["sweet_sum"] * done_f) / tot_sweet_cnt) * 100.0
        metrics = {
            "ep_ret": mean_ep_ret,
            "hits": mean_hits,
            "surv_pct": surv_rate * 100.0,
            "land_cm": mean_land_cm,
            "apex_cm": mean_apex_cm,
            "sweet_cm": mean_sweet_cm,
            "n_done": jnp.sum(done_f),
            "pg_loss": jnp.mean(stats[1]),
            "v_loss": jnp.mean(stats[2]),
            "kl": jnp.mean(stats[4]),
            "id_loss": jnp.mean(stats[5]),
            "std": jnp.mean(jnp.exp(params["pi"]["log_std"])),
        }
        return (
            params, opt_state, states, mjx_models, aobs, cobs,
            obs_mean, obs_var, obs_cnt, cobs_mean, cobs_var, cobs_cnt,
            rng, metrics,
        )

    print(f"[train_rl_v2] mode={mode} | envs={num_envs} | rollout={rollout_len} | mb={num_minibatches} | updates={num_updates} | seed={seed} | use_hist={use_history} | mask_ball={mask_ball_hist} | dr={enable_dr}", flush=True)
    t_start = time.perf_counter()
    best_score = -1e9
    best_params = None
    best_stats = None
    history_log = []
    latest_path = out_dir / f"{mode}_latest.pkl"
    best_path = out_dir / f"{mode}_best.pkl"

    def _save(path: Path, p, om, os_, com=None, cos_=None):
        payload = {
            "mode": mode,
            "use_history": use_history,
            "mask_ball_hist": mask_ball_hist,
            "enable_dr": enable_dr,
            "seed": seed,
            "num_updates": num_updates,
            "actor_obs_dim": ACTOR_OBS_DIM,
            "hist_len": HIST_LEN,
            "hist_feat_dim": HIST_FEAT_DIM,
            "hist_ball_cols": HIST_BALL_COLS,
            "latent_dim": LATENT_DIM,
            "params": p,
            "obs_mean": om,
            "obs_std": os_,
        }
        if com is not None and cos_ is not None:
            payload["cobs_mean"] = com
            payload["cobs_std"] = cos_
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(payload, f)
        tmp.replace(path)

    ema_score = None
    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
        lr = jnp.float32(lr_final + (lr_init - lr_final) * cos_w)
        # Keep exploration entropy steady across first 70%, then smoothly anneal to 0.35x in final 30%
        ent_frac = max(0.0, (frac - 0.70) / 0.30)
        ent_w = 0.5 * (1.0 + math.cos(math.pi * ent_frac))
        ent_c = jnp.float32(ent_coef * (0.35 + 0.65 * ent_w))
        (
            params, opt_state, states, mjx_models, aobs, cobs,
            obs_mean, obs_var, obs_cnt, cobs_mean, cobs_var, cobs_cnt,
            rng, metrics,
        ) = _collect_and_update(
            params, opt_state, states, mjx_models, aobs, cobs,
            obs_mean, obs_var, obs_cnt, cobs_mean, cobs_var, cobs_cnt,
            rng, lr, ent_c,
        )

        if upd == 1:
            jax.block_until_ready(metrics["ep_ret"])
            t_compile = time.perf_counter() - t_start
            print(f"[train_rl_v2] JIT compiled + update 1 done in {t_compile:.1f}s", flush=True)

        if upd % log_every == 0 or upd == num_updates:
            m_host = {k: float(v) for k, v in metrics.items()}
            elapsed = time.perf_counter() - t_start
            sps = (upd * num_envs * rollout_len) / max(elapsed, 1e-3)
            # EMA-smoothed composite score favoring survival + sharp landing + sweet-spot precision
            score_raw = m_host["surv_pct"] - 2.5 * m_host["land_cm"] - 1.2 * m_host["sweet_cm"]
            ema_score = score_raw if ema_score is None else (0.70 * ema_score + 0.30 * score_raw)
            if upd >= max(50, int(0.55 * num_updates)) and ema_score > best_score and m_host["n_done"] >= 5:
                best_score = ema_score
                best_params = jax.tree_util.tree_map(np.asarray, params)
                best_stats = (np.asarray(obs_mean, dtype=np.float32), np.sqrt(np.asarray(obs_var, dtype=np.float32) + 1e-6))
                _save(best_path, best_params, best_stats[0], best_stats[1])
            if upd % 100 == 0:
                _save(
                    latest_path,
                    jax.tree_util.tree_map(np.asarray, params),
                    np.asarray(obs_mean, dtype=np.float32),
                    np.sqrt(np.asarray(obs_var, dtype=np.float32) + 1e-6),
                )
            history_log.append({"update": upd, "elapsed_s": round(elapsed, 1), **m_host})
            print(
                f"upd={upd:4d}/{num_updates} | {elapsed:6.1f}s | {sps/1e3:6.1f}k sps | "
                f"surv={m_host['surv_pct']:5.1f}% | hits={m_host['hits']:4.1f} | "
                f"apex={m_host['apex_cm']:4.1f}cm | land={m_host['land_cm']:4.2f}cm | sweet={m_host['sweet_cm']:4.2f}cm | "
                f"ret={m_host['ep_ret']:6.1f} | id={m_host['id_loss']:.4f} | kl={m_host['kl']:.4f} | std={m_host['std']:.2f}",
                flush=True,
            )

    final_params = jax.tree_util.tree_map(np.asarray, params)
    final_obs_mean = np.asarray(obs_mean, dtype=np.float32)
    final_obs_std = np.sqrt(np.asarray(obs_var, dtype=np.float32) + 1e-6)

    _save(latest_path, final_params, final_obs_mean, final_obs_std)
    if best_params is not None:
        _save(best_path, best_params, best_stats[0], best_stats[1])
    else:
        _save(best_path, final_params, final_obs_mean, final_obs_std)

    (out_dir / f"{mode}_train_log.json").write_text(
        json.dumps({"mode": mode, "seed": seed, "num_updates": num_updates, "history": history_log}, indent=2),
        encoding="utf-8",
    )
    print(f"[train_rl_v2] Saved {best_path} & {latest_path} in {time.perf_counter()-t_start:.1f}s", flush=True)
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["inter_hist", "proprio_rma", "dr_memless", "no_dr"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--num-minibatches", type=int, default=32)
    ap.add_argument("--num-updates", type=int, default=1000)
    ap.add_argument("--lr-init", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=2e-5)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-bias-deg", type=float, default=5.5)
    ap.add_argument("--max-aero-acc", type=float, default=1.35)
    ap.add_argument("--id-coef", type=float, default=0.25)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--resume-std", type=float, default=0.18)
    args = ap.parse_args()
    train(
        args.mode,
        args.out_dir,
        num_envs=args.num_envs,
        rollout_len=args.rollout_len,
        num_minibatches=args.num_minibatches,
        num_updates=args.num_updates,
        lr_init=args.lr_init,
        lr_final=args.lr_final,
        ent_coef=args.ent_coef,
        id_coef=args.id_coef,
        hidden=args.hidden,
        seed=args.seed,
        max_bias_deg=args.max_bias_deg,
        max_aero_acc=args.max_aero_acc,
        log_every=args.log_every,
        resume_from=args.resume_from,
        resume_std=args.resume_std,
    )


if __name__ == "__main__":
    main()
