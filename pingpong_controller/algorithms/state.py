"""Dependency-free checkpoint state types with stable package identities."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import jax


class OptimState(NamedTuple):
    m: object
    v: object
    t: jax.Array


class TrainState(NamedTuple):
    params: object
    opt: OptimState


class RunnerState(NamedTuple):
    env_state: object
    obs: jax.Array
    critic_obs: jax.Array
    rng: jax.Array
    running_return: jax.Array
    running_length: jax.Array


class Transition(NamedTuple):
    obs: jax.Array
    critic_obs: jax.Array
    action: jax.Array
    logp: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    timeout_value: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array
    new_hit: jax.Array
    hit_count: jax.Array
    metrics: dict[str, jax.Array]


class PpoBatch(NamedTuple):
    obs: jax.Array
    critic_obs: jax.Array
    action: jax.Array
    old_logp: jax.Array
    advantages: jax.Array
    returns: jax.Array
    old_values: jax.Array
    valid: object = None
    actor_targets: object = None
    actor_target_mask: object = None


class CmdpBatch(NamedTuple):
    cost_returns: jax.Array
