"""Reusable PPO mathematics extracted from the historical trainer.

Policy/value networks, Adam, PPO loss and GAE only; no environment or launcher.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .state import CmdpBatch, OptimState, PpoBatch

LOG_2PI = float(np.log(2.0 * np.pi))


def init_layer(key: jax.Array, in_dim: int, out_dim: int, scale: float = np.sqrt(2.0)) -> dict[str, jax.Array]:
    shape = (int(in_dim), int(out_dim))
    if in_dim < out_dim:
        a = jax.random.normal(key, (out_dim, in_dim), dtype=jnp.float32)
        q, r = jnp.linalg.qr(a)
        sign = jnp.sign(jnp.diag(r))
        q = (q * sign).T
    else:
        a = jax.random.normal(key, shape, dtype=jnp.float32)
        q, r = jnp.linalg.qr(a)
        sign = jnp.sign(jnp.diag(r))
        q = q * sign
    w = q[: shape[0], : shape[1]] * float(scale)
    b = jnp.zeros((out_dim,), dtype=jnp.float32)
    return {"w": w, "b": b}

def init_mlp(key: jax.Array, in_dim: int, hidden_dim: int, out_dim: int, out_scale: float) -> dict[str, dict[str, jax.Array]]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "l1": init_layer(k1, in_dim, hidden_dim),
        "l2": init_layer(k2, hidden_dim, hidden_dim),
        "out": init_layer(k3, hidden_dim, out_dim, out_scale),
    }

def init_params(
    key: jax.Array,
    obs_dim: int,
    act_dim: int,
    hidden_dim: int,
    critic_obs_dim: int | None = None,
    actor_branches: int = 1,
) -> dict[str, object]:
    k_pi, k_v = jax.random.split(key)
    value_obs_dim = int(obs_dim if critic_obs_dim is None else critic_obs_dim)
    if actor_branches not in (1, 2):
        raise ValueError('Actor must have one MLP or two phase-selected MLPs')
    pi=init_mlp(k_pi, obs_dim, hidden_dim, act_dim, 0.01)
    if actor_branches==2:
        branches=[init_mlp(key,obs_dim,hidden_dim,act_dim,.01)
                  for key in jax.random.split(k_pi,2)]
        pi=jax.tree_util.tree_map(lambda a,b:jnp.stack((a,b)),*branches)
    return {
        "pi": pi,
        "v": init_mlp(k_v, value_obs_dim, hidden_dim, 1, 1.0),
        "log_std": jnp.full((act_dim,), -0.5, dtype=jnp.float32),
    }

def apply_mlp(params: dict[str, dict[str, jax.Array]], obs: jax.Array) -> jax.Array:
    x = jnp.tanh(obs @ params["l1"]["w"] + params["l1"]["b"])
    x = jnp.tanh(x @ params["l2"]["w"] + params["l2"]["b"])
    return x @ params["out"]["w"] + params["out"]["b"]


def apply_actor(params,obs):
    """Select a trainable MLP with the final categorical phase feature.

    The ordinary two-dimensional weight layout keeps its original path.
    A leading branch axis represents two complete policies with the same
    observation/action contract. Selection never masks an executed action.
    """
    if params['l1']['w'].ndim==2:
        return apply_mlp(params,obs)
    if params['l1']['w'].ndim!=3 or params['l1']['w'].shape[0]!=2:
        raise ValueError('Unsupported conditional actor layout')
    outputs=jax.vmap(lambda branch:apply_mlp(branch,obs))(params)
    outputs=jnp.moveaxis(outputs,0,-2)
    branch=(obs[...,-1]>.5).astype(jnp.int32)
    return jnp.take_along_axis(outputs,branch[...,None,None],axis=-2)[...,0,:]

def policy_components(
    params: dict[str, object],
    obs: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return composite mean, frozen-teacher mean, and bounded correction.

    Standard policies contain only ``pi`` and return the policy unchanged.
    Generic residual policies additionally contain
    ``teacher_pi`` and ``residual_action_scale``; ``pi`` then denotes the
    trainable residual MLP. Historical task-specific gates and observation
    layouts belong to their archived implementations.
    """

    residual_or_mean = apply_actor(params["pi"], obs)
    if "residual_precontact_gate_v1" in params or "teacher_obs_prefix96_v1" in params:
        raise ValueError("Historical task-specific residual layouts are not supported by the shared PPO core")
    if "teacher_pi" not in params:
        zeros = jnp.zeros_like(residual_or_mean)
        return residual_or_mean, zeros, zeros
    teacher_mean = jax.lax.stop_gradient(
        apply_actor(params["teacher_pi"], obs)
    )
    residual_scale = jax.lax.stop_gradient(jnp.asarray(params["residual_action_scale"]))
    correction = residual_scale * jnp.tanh(residual_or_mean)
    return teacher_mean + correction, teacher_mean, correction

def policy_mean(params: dict[str, object], obs: jax.Array) -> jax.Array:
    mean, _, _ = policy_components(params, obs)
    return mean

def value_fn(params: dict[str, object], critic_obs: jax.Array) -> jax.Array:
    return apply_mlp(params["v"], critic_obs).squeeze(-1)

def rescale_value_output(params, old_reward_scale, new_reward_scale):
    """Change critic units while retaining the policy and hidden features."""
    if any(not np.isfinite(x) or x<=0 for x in (old_reward_scale,new_reward_scale)):
        raise ValueError('Reward scales must be positive and finite')
    if old_reward_scale==new_reward_scale:return params
    ratio=new_reward_scale/old_reward_scale
    return {**params,'v':{**params['v'],'out':jax.tree_util.tree_map(lambda x:x*ratio,params['v']['out'])}}


def cmdp_cost_value_fn(
    params: dict[str, object], critic_obs: jax.Array
) -> jax.Array:
    """Predict the undiscounted episodic costs used by constrained PPO."""

    return apply_mlp(params["cmdp_cost_v"], critic_obs)

def policy_value(
    params: dict[str, object],
    obs: jax.Array,
    critic_obs: jax.Array | None = None,
    *, actor_mean_transform=None,
) -> tuple[jax.Array, jax.Array]:
    if critic_obs is None:
        critic_obs = obs
    mean = policy_mean(params, obs)
    if actor_mean_transform is not None:
        mean = actor_mean_transform(mean, obs)
    value = value_fn(params, critic_obs)
    return mean, value

def normal_logprob(action: jax.Array, mean: jax.Array, log_std: jax.Array, mask=None) -> jax.Array:
    inv_std = jnp.exp(-log_std)
    terms = ((action - mean) * inv_std) ** 2 + 2.0 * log_std + LOG_2PI
    if mask is not None:
        terms = jnp.where(mask, terms, 0.)
    return -0.5 * jnp.sum(terms, axis=-1)

def normal_entropy(log_std: jax.Array) -> jax.Array:
    return jnp.sum(log_std + 0.5 * (1.0 + LOG_2PI),axis=-1)

def diagonal_gaussian_kl(
    old_mean: jax.Array,
    old_log_std: jax.Array,
    new_mean: jax.Array,
    new_log_std: jax.Array,
) -> jax.Array:
    """Mean analytic KL(old || new) for diagonal Gaussian policies."""

    terms = diagonal_gaussian_kl_terms(old_mean, old_log_std, new_mean, new_log_std)
    return jnp.mean(jnp.sum(terms, axis=-1))


def diagonal_gaussian_kl_terms(old_mean, old_log_std, new_mean, new_log_std):
    delta = old_log_std - new_log_std
    location = (old_mean - new_mean) * jnp.exp(-new_log_std)
    return .5 * (jnp.expm1(2. * delta) - 2. * delta + jnp.square(location))

def effective_log_std(
    log_std: jax.Array,
    min_log_std: float | None,
    max_log_std: float | None = None,
) -> jax.Array:
    """Return the exploration scale used by rollout and PPO likelihoods.

    A trainable Gaussian scale can otherwise drift toward zero during very
    long curriculum stages.  Applying the same floor to action sampling and
    likelihood evaluation keeps the PPO old/new distributions consistent.
    """

    result = log_std
    if min_log_std is not None:
        result = jnp.maximum(
            result, jnp.asarray(min_log_std, dtype=log_std.dtype)
        )
    if max_log_std is not None:
        result = jnp.minimum(
            result, jnp.asarray(max_log_std, dtype=log_std.dtype)
        )
    return result

def project_policy_log_std(
    params,
    min_log_std: float | None,
    max_log_std: float | None = None,
):
    """Project the stored policy scale to the configured exploration interval."""

    if min_log_std is None and max_log_std is None:
        return params
    projected = dict(params)
    projected["log_std"] = effective_log_std(
        params["log_std"], min_log_std, max_log_std
    )
    return projected


def restart_policy_log_std(params, initial_log_std):
    """Restore exploration only; mean/value parameters and optimizer stay owned by the caller."""
    return dict(params,log_std=jnp.full_like(params["log_std"],initial_log_std))

def adam_init(params) -> OptimState:
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return OptimState(m=zeros, v=zeros, t=jnp.asarray(0, dtype=jnp.int32))

def tree_global_norm(tree) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum([jnp.sum(jnp.square(x)) for x in leaves]))

def adam_step(
    params,
    grads,
    opt: OptimState,
    learning_rate: float,
    max_grad_norm: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-5,
) -> tuple[object, OptimState, jax.Array]:
    grad_norm = tree_global_norm(grads)
    scale = jnp.minimum(1.0, float(max_grad_norm) / (grad_norm + 1e-6))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    t = opt.t + 1
    m = jax.tree_util.tree_map(lambda m_, g: beta1 * m_ + (1.0 - beta1) * g, opt.m, grads)
    v = jax.tree_util.tree_map(lambda v_, g: beta2 * v_ + (1.0 - beta2) * (g * g), opt.v, grads)
    m_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - beta1**t), m)
    v_hat = jax.tree_util.tree_map(lambda x: x / (1.0 - beta2**t), v)
    params = jax.tree_util.tree_map(
        lambda p, mh, vh: p - learning_rate * mh / (jnp.sqrt(vh) + eps),
        params,
        m_hat,
        v_hat,
    )
    return params, OptimState(m=m, v=v, t=t), grad_norm

def counterfactual_vxy_sample_weights(
    obs: jax.Array,
    mode: str,
) -> jax.Array:
    """Weight only the reviewed optional lateral-speed supervision modes."""

    if mode not in {"high_vxy", "low_vxy", "uniform"}:
        raise ValueError(f"unknown counterfactual weighting mode: {mode}")
    if mode == "uniform" or obs.shape[-1] < 25:
        return jnp.ones(obs.shape[:-1], dtype=obs.dtype)
    ball_vxy = jnp.linalg.norm(obs[..., 23:25], axis=-1)
    if mode == "low_vxy":
        return 1.0 + jnp.clip((0.10 - ball_vxy) / 0.10, 0.0, 2.0)
    return 1.0 + jnp.clip(ball_vxy / 0.06, 0.0, 3.0)

def ppo_loss(
    params,
    batch: PpoBatch,
    clip_range: float,
    vf_coef: float,
    ent_coef: float,
    reference_params=None,
    actor_anchor_kl_coef: float = 0.0,
    actor_anchor_obs: jax.Array | None = None,
    actor_anchor_replay_kl_coef: float = 0.0,
    residual_l2_coef: float = 0.0,
    teacher_params=None,
    teacher_distill_obs: jax.Array | None = None,
    teacher_distill_coef: float = 0.0,
    teacher_distill_action_clip: float = 1.0,
    min_log_std: float | None = None,
    max_log_std: float | None = None,
    counterfactual_replay_obs: jax.Array | None = None,
    counterfactual_replay_actions: jax.Array | None = None,
    counterfactual_supervision_coef: float = 0.0,
    counterfactual_focus_tail_rows: int = 0,
    counterfactual_focus_prob: float = 0.0,
    counterfactual_vxy_weight_mode: str = "high_vxy",
    noise_invariance_clean_obs: jax.Array | None = None,
    noise_invariance_noisy_obs: jax.Array | None = None,
    noise_invariance_coef: float = 0.0,
    action_feedback_sensitivity_coef: float = 0.0,
    action_feedback_perturb_scale: float = 0.0,
    action_feedback_obs_starts: tuple[int, ...] = (),
    cmdp_batch: CmdpBatch | None = None,
    cmdp_cost_vf_coef: float = 0.0,
    actor_mean_transform=None,
    actor_log_std_transform=None,
    actor_mean_bound_coef: float = 0.0,
    actor_mean_bound: float = 1.0,
    actor_regularizer=None,
    actor_parameter_regularizer=None,
    actor_likelihood_mask=None,
    actor_reference_loss=None,
    masked_policy_loss_fraction: float = 0.,
    actor_target_coef: float = 0.,
    actor_target_use_raw_mean: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    if not np.isfinite(actor_mean_bound_coef) or actor_mean_bound_coef<0:
        raise ValueError("Actor mean bound coefficient must be finite and nonnegative")
    if not np.isfinite(actor_mean_bound) or actor_mean_bound<=0:
        raise ValueError("Actor mean bound must be finite and positive")
    if not np.isfinite(actor_target_coef) or actor_target_coef<0:
        raise ValueError("Actor target coefficient must be finite and nonnegative")
    def actor_mean(parameters,observations):
        raw=policy_mean(parameters,observations)
        return raw if actor_mean_transform is None else actor_mean_transform(raw,observations)
    valid=batch.valid
    if valid is not None:
        # Exclude placeholders before nonlinear likelihood arithmetic too;
        # multiplying an overflowing invalid ratio by zero is not sufficient.
        def safe(x):
            mask=valid.reshape(valid.shape+(1,)*(x.ndim-valid.ndim))
            return jnp.where(mask,x,0.)
        batch=batch._replace(obs=safe(batch.obs),critic_obs=safe(batch.critic_obs),action=safe(batch.action),
            old_logp=safe(batch.old_logp),advantages=safe(batch.advantages),returns=safe(batch.returns),old_values=safe(batch.old_values))
    def sampled_mean(x):
        if valid is None:return jnp.mean(x)
        mask=valid.reshape(valid.shape+(1,)*(x.ndim-valid.ndim))
        per_sample=int(np.prod(x.shape[valid.ndim:]))
        return jnp.sum(jnp.where(mask,x,0.))/jnp.maximum(jnp.sum(valid)*per_sample,1)
    mean, _, residual_correction = policy_components(params, batch.obs)
    target_mean=mean
    if actor_mean_transform is not None:
        mean=actor_mean_transform(mean,batch.obs)
    if not actor_target_use_raw_mean:target_mean=mean
    actor_target_mse=jnp.asarray(0.,dtype=mean.dtype)
    if actor_target_coef>0:
        if (batch.actor_targets is None or batch.actor_target_mask is None
                or batch.actor_targets.shape!=mean.shape or batch.actor_target_mask.shape!=mean.shape):
            raise ValueError('Actor targets and an explicit per-action mask must match policy means')
        target_mask=batch.actor_target_mask.astype(bool)
        if valid is not None:target_mask=target_mask&valid[...,None]
        target=jnp.where(target_mask,jax.lax.stop_gradient(batch.actor_targets),0.)
        prediction=jnp.where(target_mask,target_mean,0.)
        actor_target_mse=jnp.sum((prediction-target)**2)/jnp.maximum(jnp.sum(target_mask),1)
    actor_target_regularization=actor_target_coef*actor_target_mse
    mean_out_of_bounds_fraction=sampled_mean((jnp.abs(mean)>actor_mean_bound).astype(mean.dtype))
    mean_bound_penalty=jnp.asarray(0.,dtype=mean.dtype)
    if actor_mean_bound_coef>0:
        # Penalize the effective distribution mean, never exploratory draws.
        # This retains a direct gradient when actuator clipping hides changes
        # in large means; already bounded task transforms receive zero cost.
        excess=jnp.maximum(jnp.abs(mean)-actor_mean_bound,0.)
        mean_bound_penalty=actor_mean_bound_coef*sampled_mean(jnp.square(excess))
    value = value_fn(params, batch.critic_obs)
    log_std = effective_log_std(params["log_std"], min_log_std, max_log_std)
    if actor_log_std_transform is not None:
        log_std=actor_log_std_transform(log_std,batch.obs)
    actor_regularization = jnp.asarray(0., dtype=mean.dtype)
    if actor_regularizer is not None:
        actor_regularization = actor_regularizer(mean, log_std, batch.obs, valid)
    parameter_regularization = (jnp.asarray(0., dtype=mean.dtype) if actor_parameter_regularizer is None
                                else actor_parameter_regularizer(params))
    parameter_terms=parameter_regularization if isinstance(parameter_regularization,dict) else {}
    if isinstance(parameter_regularization,dict):
        parameter_regularization=sum(parameter_terms.values(),jnp.asarray(0.,dtype=mean.dtype))
    startup_anchor = passing_anchor = replay_anchor = anchor_cost = jnp.asarray(0., dtype=mean.dtype)
    if actor_reference_loss is not None:
        anchor_cost, startup_anchor, passing_anchor, replay_anchor = actor_reference_loss(params, mean, log_std, batch.obs, valid)
    likelihood_mask = actor_likelihood_mask(batch.obs) if actor_likelihood_mask is not None else None
    logp = normal_logprob(batch.action, mean, log_std, likelihood_mask)
    log_ratio=logp-batch.old_logp
    if valid is not None:log_ratio=jnp.where(valid,log_ratio,0.)
    ratio = jnp.exp(log_ratio)
    pg1 = ratio * batch.advantages
    pg2 = jnp.clip(ratio, 1.0 - float(clip_range), 1.0 + float(clip_range)) * batch.advantages
    surrogate = jnp.minimum(pg1, pg2)
    policy_loss = -sampled_mean(surrogate)
    masked_policy_sample_fraction = jnp.asarray(0., dtype=mean.dtype)
    if likelihood_mask is not None:
        masked_samples = ~jnp.all(likelihood_mask, axis=-1)
        masked_policy_sample_fraction = sampled_mean(masked_samples)
        included = jnp.ones_like(masked_samples) if valid is None else valid
        groups = jnp.stack((included & masked_samples, included & ~masked_samples)).reshape(2, -1)
        counts = jnp.sum(groups, axis=1)
        group_means = jnp.sum(jnp.where(groups, surrogate.reshape(1, -1), 0.), axis=1) / jnp.maximum(counts, 1)
        weights = jnp.asarray((masked_policy_loss_fraction, 1. - masked_policy_loss_fraction)) * (counts > 0)
        balanced = -jnp.sum(weights * group_means) / jnp.maximum(jnp.sum(weights), 1e-8)
        # Orchestration can change the group allocation at a course boundary
        # without rebuilding PPO. Zero preserves the ordinary sampled mean.
        policy_loss = jnp.where(masked_policy_loss_fraction > 0, balanced, policy_loss)
    value_loss = 0.5 * sampled_mean((batch.returns - value) ** 2)
    cmdp_cost_value_loss = jnp.asarray(0.0, dtype=value.dtype)
    if cmdp_batch is not None:
        cost_value = cmdp_cost_value_fn(params, batch.critic_obs)
        cmdp_cost_value_loss = 0.5 * jnp.mean(
            jnp.square(cmdp_batch.cost_returns - cost_value)
        )
    entropy = normal_entropy(log_std) if likelihood_mask is None else jnp.sum(
        jnp.where(likelihood_mask, log_std + .5 * (1. + LOG_2PI), 0.), axis=-1)
    if entropy.ndim:entropy=sampled_mean(entropy)
    if valid is not None:entropy=jnp.where(jnp.any(valid),entropy,0.)
    actor_anchor_kl = jnp.asarray(0.0, dtype=mean.dtype)
    actor_anchor_current_kl = jnp.asarray(0.0, dtype=mean.dtype)
    actor_anchor_replay_kl = jnp.asarray(0.0, dtype=mean.dtype)
    actor_anchor_regularization = jnp.asarray(0.0, dtype=mean.dtype)
    residual_rms = jnp.sqrt(sampled_mean(jnp.square(residual_correction)))
    residual_abs_max = jnp.max(jnp.abs(residual_correction))
    residual_regularization = float(residual_l2_coef) * sampled_mean(
        jnp.square(residual_correction)
    )
    teacher_distill_mse = jnp.asarray(0.0, dtype=mean.dtype)
    teacher_distill_regularization = jnp.asarray(0.0, dtype=mean.dtype)
    teacher_target_clip_fraction = jnp.asarray(0.0, dtype=mean.dtype)
    counterfactual_supervision_mse = jnp.asarray(0.0, dtype=mean.dtype)
    counterfactual_supervision_regularization = jnp.asarray(0.0, dtype=mean.dtype)
    noise_invariance_mse = jnp.asarray(0.0, dtype=mean.dtype)
    noise_invariance_regularization = jnp.asarray(0.0, dtype=mean.dtype)
    action_feedback_sensitivity_mse = jnp.asarray(0.0, dtype=mean.dtype)
    action_feedback_sensitivity_regularization = jnp.asarray(
        0.0, dtype=mean.dtype
    )
    if (
        counterfactual_replay_obs is not None
        and counterfactual_replay_actions is not None
        and float(counterfactual_supervision_coef) > 0.0
    ):
        counterfactual_mean = actor_mean(params, counterfactual_replay_obs)
        counterfactual_targets = jax.lax.stop_gradient(
            jnp.clip(counterfactual_replay_actions, -1.0, 1.0)
        )
        per_sample_sq = jnp.sum(
            jnp.square(counterfactual_mean - counterfactual_targets),
            axis=-1,
        )
        sample_weight = counterfactual_vxy_sample_weights(
            counterfactual_replay_obs, counterfactual_vxy_weight_mode
        )
        counterfactual_supervision_mse = jnp.mean(sample_weight * per_sample_sq)
        counterfactual_supervision_regularization = (
            float(counterfactual_supervision_coef) * counterfactual_supervision_mse
        )
    if (
        noise_invariance_clean_obs is not None
        and noise_invariance_noisy_obs is not None
        and float(noise_invariance_coef) > 0.0
    ):
        # The clean member is a moving stop-gradient target.  PPO and the
        # counterfactual labels retain the useful physical response; this term
        # only suppresses the local action change caused by the measured
        # AR(1)/post-hit lateral-velocity disturbance of the same state.
        clean_mean = jax.lax.stop_gradient(
            actor_mean(params, noise_invariance_clean_obs)
        )
        noisy_mean = actor_mean(params, noise_invariance_noisy_obs)
        noise_invariance_mse = jnp.mean(
            jnp.sum(jnp.square(noisy_mean - clean_mean), axis=-1)
        )
        noise_invariance_regularization = (
            float(noise_invariance_coef) * noise_invariance_mse
        )
    if (
        float(action_feedback_sensitivity_coef) > 0.0
        and float(action_feedback_perturb_scale) > 0.0
        and action_feedback_obs_starts
    ):
        # Preserve the actual rollout/deployment observation exactly.  The
        # paired branches add a small coherent per-joint offset to every copy
        # of previous-action/action-history in the temporal observation.  A
        # moving stop-gradient target suppresses only the local actor
        # sensitivity to that audited feedback channel; it does not imitate a
        # teacher, recorded action, or altered observation distribution.
        rows = jnp.arange(batch.obs.shape[0], dtype=jnp.int32)[:, None]
        joints = jnp.arange(7, dtype=jnp.int32)[None, :]
        signs = jnp.where(
            jnp.bitwise_and(jnp.right_shift(rows, joints), 1) == 0,
            -1.0,
            1.0,
        ).astype(batch.obs.dtype)
        perturb = float(action_feedback_perturb_scale) * signs
        plus_obs = batch.obs
        minus_obs = batch.obs
        for start in action_feedback_obs_starts:
            plus_obs = plus_obs.at[:, int(start) : int(start) + 7].add(perturb)
            minus_obs = minus_obs.at[:, int(start) : int(start) + 7].add(-perturb)
        clean_mean = jax.lax.stop_gradient(mean)
        plus_mean = actor_mean(params, plus_obs)
        minus_mean = actor_mean(params, minus_obs)
        action_feedback_sensitivity_mse = 0.5 * jnp.mean(
            jnp.sum(
                jnp.square(plus_mean - clean_mean)
                + jnp.square(minus_mean - clean_mean),
                axis=-1,
            )
        )
        action_feedback_sensitivity_regularization = (
            float(action_feedback_sensitivity_coef)
            * action_feedback_sensitivity_mse
        )
    if (
        teacher_params is not None
        and teacher_distill_obs is not None
        and float(teacher_distill_coef) > 0.0
    ):
        teacher_mean = jax.lax.stop_gradient(
            policy_mean(teacher_params, teacher_distill_obs)
        )
        action_clip = float(teacher_distill_action_clip)
        if action_clip > 0.0:
            teacher_target_clip_fraction = jnp.mean(
                (jnp.abs(teacher_mean) > action_clip).astype(jnp.float32)
            )
            teacher_mean = jnp.clip(teacher_mean, -action_clip, action_clip)
        student_teacher_domain_mean = actor_mean(params, teacher_distill_obs)
        teacher_distill_mse = jnp.mean(
            jnp.square(student_teacher_domain_mean - teacher_mean)
        )
        teacher_distill_regularization = (
            float(teacher_distill_coef) * teacher_distill_mse
        )
    if reference_params is not None and (
        float(actor_anchor_kl_coef) > 0.0
        or float(actor_anchor_replay_kl_coef) > 0.0
    ):
        # Compare the two distributions under the same exploration bounds used
        # by rollout/PPO.  Without this, a configured log-std bound creates a
        # large non-zero "anchor" KL even when params and reference_params are
        # exactly identical.
        reference_log_std = jax.lax.stop_gradient(
            effective_log_std(reference_params["log_std"], min_log_std, max_log_std)
        )
        reference_var = jnp.exp(2.0 * reference_log_std)
        current_var = jnp.exp(2.0 * log_std)

        def anchor_kl(obs: jax.Array) -> jax.Array:
            current_mean = actor_mean(params, obs)
            reference_mean = jax.lax.stop_gradient(actor_mean(reference_params, obs))
            return jnp.mean(jnp.sum(
                log_std
                - reference_log_std
                + (reference_var + jnp.square(reference_mean - current_mean))
                / (2.0 * current_var)
                - 0.5,
                axis=-1,
            ))

        actor_anchor_current_kl = anchor_kl(batch.obs)
        actor_anchor_kl = actor_anchor_current_kl
        actor_anchor_regularization = (
            float(actor_anchor_kl_coef) * actor_anchor_current_kl
        )
        if actor_anchor_obs is not None:
            actor_anchor_replay_kl = anchor_kl(actor_anchor_obs)
            if float(actor_anchor_replay_kl_coef) > 0.0:
                actor_anchor_regularization = (
                    actor_anchor_regularization
                    + float(actor_anchor_replay_kl_coef) * actor_anchor_replay_kl
                )
            else:
                # Preserve the original equal-domain averaging behavior when
                # no independent replay coefficient is requested.
                actor_anchor_kl = 0.5 * (
                    actor_anchor_current_kl + actor_anchor_replay_kl
                )
                actor_anchor_regularization = (
                    float(actor_anchor_kl_coef) * actor_anchor_kl
                )
    loss = (
        policy_loss
        + float(vf_coef) * value_loss
        + float(cmdp_cost_vf_coef) * cmdp_cost_value_loss
        - ent_coef * entropy
        + actor_anchor_regularization
        + residual_regularization
        + teacher_distill_regularization
        + counterfactual_supervision_regularization
        + noise_invariance_regularization
        + action_feedback_sensitivity_regularization
        + mean_bound_penalty
        + actor_regularization
        + parameter_regularization
        + anchor_cost
        + actor_target_regularization
    )
    approx_kl = sampled_mean(batch.old_logp - logp)
    clip_frac = sampled_mean((jnp.abs(ratio - 1.0) > float(clip_range)).astype(jnp.float32))
    aux = {
        "loss": loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "cmdp/cost_value_loss": cmdp_cost_value_loss,
        "entropy": entropy,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
        "mean_bound_penalty": mean_bound_penalty,
        "actor_regularization": actor_regularization,
        "actor_parameter_regularization": parameter_regularization,
        **{f'actor_parameter_regularization/{name}':value for name,value in parameter_terms.items()},
        "actor_target_mse": actor_target_mse,
        "actor_target_regularization": actor_target_regularization,
        "startup_right_anchor_kl": startup_anchor,
        "passing_anchor_kl": passing_anchor,
        "startup_reference_replay_kl": replay_anchor,
        "masked_policy_sample_fraction": masked_policy_sample_fraction,
        "mean_out_of_bounds_fraction": mean_out_of_bounds_fraction,
        "actor_anchor_kl": actor_anchor_kl,
        "actor_anchor_current_kl": actor_anchor_current_kl,
        "actor_anchor_replay_kl": actor_anchor_replay_kl,
        "actor_anchor_regularization": actor_anchor_regularization,
        "residual_rms": residual_rms,
        "residual_abs_max": residual_abs_max,
        "residual_regularization": residual_regularization,
        "teacher_distill_mse": teacher_distill_mse,
        "teacher_distill_regularization": teacher_distill_regularization,
        "teacher_target_clip_fraction": teacher_target_clip_fraction,
        "counterfactual_supervision_mse": counterfactual_supervision_mse,
        "counterfactual_supervision_regularization": counterfactual_supervision_regularization,
        "noise_invariance_mse": noise_invariance_mse,
        "noise_invariance_regularization": noise_invariance_regularization,
        "action_feedback_sensitivity_mse": action_feedback_sensitivity_mse,
        "action_feedback_sensitivity_regularization": action_feedback_sensitivity_regularization,
    }
    return loss, aux

def compute_gae(
    rewards: jax.Array,
    dones: jax.Array,
    values: jax.Array,
    last_value: jax.Array,
    gamma: float,
    gae_lambda: float,
    *,
    terminated: jax.Array | None = None,
    truncated: jax.Array | None = None,
    timeout_values: jax.Array | None = None,
    time_limit_bootstrap: bool = False,
) -> tuple[jax.Array, jax.Array]:
    if time_limit_bootstrap:
        if terminated is None or truncated is None or timeout_values is None:
            raise ValueError(
                "time-limit bootstrap requires terminated, truncated, and timeout_values"
            )
        terminated = terminated.astype(bool)
        truncated = truncated.astype(bool)
    else:
        terminated = dones.astype(bool)
        truncated = jnp.zeros_like(dones, dtype=bool)
        timeout_values = jnp.zeros_like(values)

    def scan_fn(carry, xs):
        next_adv, next_value = carry
        reward, done, is_terminated, is_truncated, timeout_value, value = xs
        # A time-limit boundary ends the GAE trace so advantages never leak
        # into the reset episode, but it is not an MDP terminal: bootstrap the
        # value of the physical pre-reset state.  True task failures retain a
        # zero bootstrap target.
        bootstrap_value = jnp.where(is_truncated, timeout_value, next_value)
        bootstrap_mask = 1.0 - is_terminated.astype(jnp.float32)
        trace_mask = 1.0 - done.astype(jnp.float32)
        delta = reward + float(gamma) * bootstrap_mask * bootstrap_value - value
        adv = delta + float(gamma) * float(gae_lambda) * trace_mask * next_adv
        return (adv, value), adv

    init = (jnp.zeros_like(last_value), last_value)
    _, adv_rev = jax.lax.scan(
        scan_fn,
        init,
        (
            rewards[::-1],
            dones[::-1],
            terminated[::-1],
            truncated[::-1],
            timeout_values[::-1],
            values[::-1],
        ),
    )
    advantages = adv_rev[::-1]
    returns = advantages + values
    return advantages, returns
