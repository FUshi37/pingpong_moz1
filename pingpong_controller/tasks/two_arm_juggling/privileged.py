"""Dynamic execution context for the joint critic, in receiver/idle order."""

import jax
import jax.numpy as jnp

from .interface import joint_frame,position_frame,angular_velocity_frame
from .spec import (CRITIC_BASE_DIM,CRITIC_DIM,CRITIC_REFERENCE_HISTORY_STEPS,
                   CRITIC_DELAY_HISTORY_TICKS,CRITIC_PRIVILEGED_BLOCKS,STAGE_NAMES)


def racket_world_velocities(env,state):
    """Exact hinge-chain velocities at the current kinematic site positions.

    The robot root is fixed. Kinematics is refreshed after integration, whereas
    cvel can still describe the pre-integration velocity stage.
    """
    data=state.data
    axes=data.xaxis[env.jids].reshape(2,7,3)
    anchors=data.xanchor[env.jids].reshape(2,7,3)
    velocity=data.qvel[env.dqids].reshape(2,7)
    offset=data.site_xpos[env.sites][:,None,:]-anchors
    linear=jnp.sum(jnp.cross(axes,offset)*velocity[...,None],axis=1)
    angular=jnp.sum(axes*velocity[...,None],axis=1)
    return linear,angular


def execution_context(env,state,physical_q,origin):
    """Append dynamic privileged features without changing actor inputs."""
    data=state.data;receiver=state.next_arm;rmp=state.rmp
    scale=env.t["observation_reference_scale_rad"]
    def arms(values):return jnp.where(receiver==1,values[::-1],values)
    def position(values):return joint_frame(values-physical_q,receiver,env.mirror_signs)/scale
    def speed(values):return joint_frame(values,receiver,env.mirror_signs)/env.vmax
    def acceleration(values):return joint_frame(values,receiver,env.mirror_signs)/env.amax

    ball,_=env.ball(state)
    # Free-joint rotational qvel is body-local; transform it before applying
    # the axial-vector receiver reflection.
    spin=data.xmat[env.ball_body]@data.qvel[env.ball_dq+3:env.ball_dq+6]
    linear,angular=racket_world_velocities(env,state)
    valid=state.stable_valid>0
    half_band=(env.t["apex_band_m"][1]-env.t["apex_band_m"][0])*.5
    center=env.t["center_threshold_m"]
    task=jnp.concatenate([
        jnp.atleast_1d(jnp.where(state.launched,state.flight_ecc,0.)/center),
        arms(state.contact_ecc)/center,
        jnp.where(valid,(state.stable_heights-env.t["apex_target_m"])/half_band,0.),
        jnp.where(valid,state.stable_ecc/center,0.),
        state.stable_valid,jnp.atleast_1d(state.apex_seen.astype(jnp.float32)),
    ])
    delay=jnp.asarray(env.c["rmp_output_delay_ticks"])
    applied=state.delay_ring[(state.delay_tick-1-delay)%env.ring_length,:,jnp.arange(7)].T
    planner=jnp.concatenate([position(rmp.q).ravel(),speed(rmp.qd).ravel(),
        acceleration(rmp.qdd).ravel(),position(rmp.command_q).ravel(),
        speed(rmp.command_qd).ravel(),acceleration(rmp.command_qdd).ravel(),
        position(rmp.accepted_target).ravel()])
    estimate=jnp.concatenate([position(rmp.target_x[...,0]).ravel(),
        speed(rmp.target_x[...,1]).ravel(),acceleration(rmp.target_x[...,2]).ravel()])
    units=jnp.stack([jnp.full_like(env.vmax,scale),env.vmax,env.amax],axis=-1)
    diagonal=jnp.diagonal(rmp.target_covariance,axis1=-2,axis2=-1)
    covariance=arms(jnp.log1p(jnp.maximum(diagonal,0.)/units[None,...]**2)).ravel()
    filtered=jnp.concatenate([position(jnp.mean(rmp.target_q_buffer,axis=-2)).ravel(),
        speed(jnp.mean(rmp.target_qd_buffer,axis=-2)).ravel(),
        acceleration(jnp.mean(rmp.target_qdd_buffer,axis=-2)).ravel()])
    tick_scale=env.t["critic_rmp_tick_scale_ticks"]
    clocks=jnp.concatenate([arms(jnp.minimum(rmp.ticks_since_target_update,tick_scale)/tick_scale),
        jnp.array([rmp.target_buffer_index/max(rmp.target_q_buffer.shape[-2]-1,1),
                   rmp.output_buffer_index/max(rmp.output_q_buffer.shape[-2]-1,1)])])
    assert state.delay_ring.shape==(CRITIC_DELAY_HISTORY_TICKS,2,7)
    queue=state.delay_ring[(state.delay_tick+jnp.arange(CRITIC_DELAY_HISTORY_TICKS))%env.ring_length]
    assert state.reference_history.shape==(CRITIC_REFERENCE_HISTORY_STEPS,2,7)
    # Release-relative rewards retain a pose from before the current queues.
    # Identical current kinematics can otherwise have different reward/value.
    sender=jnp.maximum(state.flight_sender,0)
    release_active=(state.phase==1)&state.flight_active&(state.flight_phase==1)
    release_xy=position_frame(state.flight_release_site-data.site_xpos[env.sites[sender]],receiver)[:2]/env.position_scale[:2]
    release_normal=position_frame(state.flight_release_normal-data.site_xmat[env.sites[sender],:,2],receiver)
    # In startup the same scalar resolves the first three ramped targets.
    # The actor's existing phase bit makes its two meanings unambiguous.
    reward_phase=jnp.where(state.phase==0,jnp.minimum(state.flight_id,4)/4.,release_active.astype(jnp.float32))
    release_context=jnp.concatenate([jnp.atleast_1d(reward_phase),
        jnp.where(release_active,jnp.concatenate([release_xy,release_normal]),jnp.zeros(5))])
    # Identical clocks and kinematics can belong to different bootstrap
    # reward phases. Preserve that counter until every count-based reward
    # and stability threshold has expired, without adding an actor input.
    handoff_cap=max(2,env.r.get('bootstrap_handoff_progress_limit',8),
        env.r.get('bootstrap_cycle_stability_start_handoffs',0),
        env.r.get('passing_stability_start_handoffs',0))
    handoff_phase=jnp.atleast_1d(jnp.minimum(state.handoffs,handoff_cap)/handoff_cap)
    blocks=(
        (position_frame(ball,receiver)-origin)/env.position_scale,
        angular_velocity_frame(spin,receiver)/env.t["critic_ball_spin_scale_rad_s"],
        position_frame(linear,receiver,swap_arms=True).ravel()/env.t["critic_racket_velocity_scale_m_s"],
        angular_velocity_frame(angular,receiver,swap_arms=True).ravel()/env.t["critic_racket_angular_scale_rad_s"],
        task,position(applied).ravel(),planner,estimate,covariance,filtered,clocks,
        jax.vmap(position)(queue).ravel(),jax.vmap(position)(state.reference_history).ravel(),
        release_context,
        # The same placed-start physics precedes different goals: self hold
        # or passing. Time-to-go alone aliases these states before stability.
        jax.nn.one_hot(state.stage,len(STAGE_NAMES)),
        handoff_phase,
    )
    for block,(_,size) in zip(blocks,CRITIC_PRIVILEGED_BLOCKS):assert block.shape==(size,)
    features=jnp.concatenate(blocks)
    assert features.shape==(CRITIC_DIM-CRITIC_BASE_DIM,)
    return features
