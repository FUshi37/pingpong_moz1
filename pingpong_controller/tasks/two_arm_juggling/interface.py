"""Invertible receiver/idle ordering for the joint policy's sensor interface.

The physical controller and all event/safety state stay in right/left order.
The physical receiver label remains observed, allowing learned arm asymmetry.
"""

import jax.numpy as jnp
import jax
from functools import partial

from .spec import ACT_DIM,OBS_DIM


def actor_training_parameter_mask(settings):
    """Protect an acquired phase branch during another task's training only."""
    if not (settings.get('freeze_startup_branch_in_bridge',False)
            or settings.get('freeze_startup_branch_in_full_task',False)
            or settings.get('freeze_inactive_phase_branch',False)):
        return None
    def mask(params,hyperparameters):
        startup_trainable=hyperparameters[5]>.5
        passing_trainable=hyperparameters[6]>.5 if hyperparameters.shape[0]>6 else jnp.asarray(True)
        tree=jax.tree_util.tree_map(lambda value:jnp.ones_like(value,dtype=bool),params)
        def branches(value):
            enabled=jnp.array([startup_trainable,passing_trainable])
            return jnp.broadcast_to(enabled.reshape((2,)+(1,)*(value.ndim-1)),value.shape)
        tree['pi']=jax.tree_util.tree_map(branches,params['pi'])
        tree['log_std']=branches(params['log_std'])
        return tree
    return mask


def bound_startup_mean(mean,observation):
    """Bound the Gaussian mean for the new startup skill; passing stays raw.

    This transforms the mean, not the Gaussian draw. Rollout and PPO must use
    the same function, while physical velocity clipping/integration is unchanged.
    """
    return jnp.where(observation[...,-1:]<.5,jnp.tanh(mean),mean)


def phase_bounded_mean(mean,observation,*,linear_fraction=.8):
    """Preserve startup and the passing core; smoothly bound passing tails.

    The C1 rational tail has nonzero polynomial gradients. This transforms
    the Gaussian location, not its draws or their log-density coordinates.
    """
    magnitude=jnp.abs(mean)
    span=1-linear_fraction
    denominator=jnp.maximum(magnitude+1-2*linear_fraction,span)
    tail=jnp.sign(mean)*(1-span**2/denominator)
    passing=jnp.where(magnitude<=linear_fraction,mean,tail)
    return jnp.where(observation[...,-1:]<.5,jnp.tanh(mean),passing)


def actor_mean_transform(settings):
    """Select the same resolved location transform for sampling and PPO."""
    if settings['actor_mean_transform']=='startup_tanh':
        return bound_startup_mean
    if settings['actor_mean_transform']=='phase_bounded':
        return partial(phase_bounded_mean,linear_fraction=settings.get('actor_mean_linear_fraction',.8))
    raise ValueError('Unknown task actor mean transform')


def phase_log_std(log_std,observation,*,startup_scale=1.,startup_right_scale=1.,minimum=-jnp.inf):
    """Separate startup exploration from the already learned passing noise."""
    startup=log_std[0]+jnp.log(startup_scale)
    if startup_right_scale != 1.:
        startup=startup+jnp.where(startup_actor_likelihood_mask(observation),jnp.log(startup_right_scale),0.)
    startup=jnp.maximum(startup,minimum)
    return jnp.where(observation[...,-1:]<.5,startup,log_std[1])


def actor_log_std_transform(settings):
    return partial(phase_log_std,startup_scale=settings.get('actor_startup_std_scale',1.),
                   startup_right_scale=settings.get('actor_startup_right_std_scale',1.),
                   minimum=settings['min_log_std']) if settings.get('actor_std_transform','shared')=='phase' else None


def startup_executed_action_targets(observation,next_observation,done,valid,*,raw=False):
    """Fit only startup right means to factual executed velocity commands.

    Next observations expose the previous executed action in receiver order.
    Exclude auto-resets and role changes; no target enters policy execution.
    """
    targets=next_observation[...,3*ACT_DIM:4*ACT_DIM]
    if raw:
        # Startup uses tanh in both supported Gaussian location transforms.
        # Fit its inverse before saturation, without changing that transform.
        targets=jnp.arctanh(jnp.clip(targets,-1.+1e-5,1.-1e-5))
    same_role=jnp.all(observation[...,-3:-1]==next_observation[...,-3:-1],axis=-1)
    eligible=(observation[...,-1]<.5)&valid&~done&same_role
    mask=eligible[...,None]&(jnp.arange(ACT_DIM)<ACT_DIM//2)
    return targets,mask


def startup_left_rest_loss(mean, log_std, observation, valid, *, coefficient,
                           reference_tracking=0., position_error_scale=None, velocity_limits=None,
                           teacher_damping=0.,
                           passing_coefficient=0., passing_variance_coefficient=0.):
    """Startup rest plus optional passing penalties with independent phase masks."""
    startup = observation[..., -1] < .5
    if valid is not None:
        startup = startup & valid
    # Observation ends with the receiver one-hot and the phase bit. A left
    # receiver puts the left arm first. Reflection signs cancel when squared.
    joints = ACT_DIM // 2
    left_first = observation[..., -2:-1] > .5
    left_mean = jnp.where(left_first, mean[..., :joints], mean[..., joints:])
    left_log_std = jnp.where(left_first, log_std[..., :joints], log_std[..., joints:])
    location_cost = jnp.square(left_mean)
    if reference_tracking > 0:
        # The actor sees measured position relative to prepare and the tracking
        # error. Their sum is the integrated action reference relative to prepare.
        reference_offset = observation[..., :ACT_DIM] + position_error_scale * observation[..., 2*ACT_DIM:3*ACT_DIM]
        left_offset = jnp.where(left_first, reference_offset[..., :joints], reference_offset[..., joints:])
        correction = jnp.clip(-left_offset / (.25 * velocity_limits), -.2, .2)
        if teacher_damping > 0:
            velocity=observation[...,ACT_DIM:2*ACT_DIM]
            left_velocity=jnp.where(left_first,velocity[...,:joints],velocity[...,joints:])
            # The sensor interface already supplies dq/vmax. Dividing by
            # vmax again gives the braking target inconsistent units.
            correction=jnp.clip(-left_offset/(.25*velocity_limits)-teacher_damping*left_velocity,-.2,.2)
        location_cost = (1. - reference_tracking) * location_cost + reference_tracking * (left_mean - correction)**2
    expected_squared = location_cost + jnp.exp(2 * left_log_std)
    per_sample = jnp.mean(expected_squared, axis=-1)
    cost=coefficient*jnp.sum(jnp.where(startup,per_sample,0.))/jnp.maximum(startup.sum(),1)
    if passing_coefficient > 0 or passing_variance_coefficient > 0:
        passing=observation[...,-1]>=.5
        if valid is not None:
            passing=passing&valid
        # The canonical receiver is first throughout passing. The other
        # seven raw Gaussian requests still execute through RMP and PD.
        if passing_coefficient > 0:
            idle_expected=jnp.mean(mean[...,joints:]**2+jnp.exp(2*log_std[...,joints:]),axis=-1)
            cost+=passing_coefficient*jnp.sum(jnp.where(passing,idle_expected,0.))/jnp.maximum(passing.sum(),1)
        if passing_variance_coefficient > 0:
            # This term has no path through actor means or shared features.
            # Both arms keep their independently learned passing means.
            variance=jnp.mean(jnp.exp(2*log_std),axis=-1)
            cost+=passing_variance_coefficient*jnp.sum(jnp.where(passing,variance,0.))/jnp.maximum(passing.sum(),1)
    return cost


def startup_orientation_teacher(mean,linear_jacobian,angular_jacobian,rotation_error,velocity_limits,*,gain,max_step):
    """Small orientation correction within the reference's translation nullspace.

    The teacher is used by a training loss only. Its velocity correction keeps
    all three Cartesian translation components, including the learned Z stroke.
    One common scale preserves that property when limiting the teaching step.
    """
    dot=lambda a,b:jnp.matmul(a,b,precision=jax.lax.Precision.HIGHEST)
    linear=linear_jacobian*velocity_limits
    angular=angular_jacobian*velocity_limits
    nullspace=jnp.eye(ACT_DIM//2)-dot(linear.T,jnp.linalg.solve(
        dot(linear,linear.T)+1e-7*jnp.eye(3),linear))
    allowed=dot(angular,nullspace)
    error=dot(angular,mean)+gain*rotation_error
    correction=dot(allowed.T,jnp.linalg.solve(dot(allowed,allowed.T)+1e-5*jnp.eye(3),error))
    scale=jnp.minimum(1.,max_step/jnp.maximum(jnp.max(jnp.abs(correction)),1e-8))
    room=jnp.where(correction>0,1.+mean,1.-mean)
    scale=jnp.minimum(scale,jnp.min(room/jnp.maximum(jnp.abs(correction),1e-8)))
    return jax.lax.stop_gradient(mean-jnp.maximum(scale,0.)*correction)


def startup_right_orientation_regularizer(settings,environment):
    """Teach a quiet right-paddle reference without changing policy execution."""
    coefficient=settings.get('startup_right_orientation_loss_coef',0.)
    if coefficient<=0:return None
    if environment is None:raise ValueError('Startup orientation imitation requires the task kinematics')
    from mujoco import mjx
    env=environment
    reference_scale=settings['task']['observation_reference_scale_rad']
    prepared=mjx.kinematics(env.model,env.template.replace(qpos=env.template.qpos.at[env.qids].set(env.prepare.ravel())))
    reference_rotation=prepared.site_xmat[env.sites[0]]
    signs=jnp.asarray(settings['task']['mirror_joint_signs'])
    joints=env.ids['joints'][:7]
    gain=settings.get('startup_right_orientation_teacher_gain',4.)
    step=settings.get('startup_right_orientation_teacher_step',.1)

    def teacher(mean,reference):
        qpos=env.template.qpos.at[env.qids].set(env.prepare.at[0].set(reference).ravel())
        data=mjx.kinematics(env.model,env.template.replace(qpos=qpos))
        axes=data.xaxis[joints]
        linear=jnp.cross(axes,data.site_xpos[env.sites[0]]-data.xanchor[joints]).T
        angular=axes.T
        rotation=data.site_xmat[env.sites[0]]
        error=.5*jnp.sum(jnp.cross(reference_rotation.T,rotation.T),axis=0)
        return startup_orientation_teacher(mean,linear,angular,error,env.vmax,gain=gain,max_step=step)

    def loss(mean,log_std,observation,valid):
        startup=observation[...,-1]<.5
        if valid is not None:startup=startup&valid
        left_first=observation[...,-2:-1] > .5
        # Receiver ordering is an involution. Before passing the right receiver
        # is first; retaining the inverse mapping also makes synthetic cases safe.
        right_mean=jnp.where(left_first,mean[...,7:]*signs,mean[...,:7])
        right_log_std=jnp.where(left_first,log_std[...,7:],log_std[...,:7])
        reference=observation[...,:ACT_DIM]+reference_scale*observation[...,2*ACT_DIM:3*ACT_DIM]+env.prepare.ravel()
        right_reference=jnp.where(left_first,reference[...,7:]*signs,reference[...,:7])
        right_reference=jnp.where(startup[...,None],right_reference,env.prepare[0])
        # A flat reference can oppose the servo lead needed for a flat actual
        # paddle. Zero teaching step keeps variance regularization alone;
        # physical trajectory rewards then choose the compensating mean.
        target=(jax.lax.stop_gradient(right_mean) if step==0 else
                jax.vmap(teacher)(right_mean.reshape(-1,7),right_reference.reshape(-1,7)).reshape(right_mean.shape))
        squared=jnp.mean((right_mean-target)**2+jnp.exp(2*right_log_std),axis=-1)
        return coefficient*jnp.sum(jnp.where(startup,squared,0.))/jnp.maximum(startup.sum(),1)
    return loss


def actor_regularizer(settings,environment=None):
    coefficient = settings.get('startup_left_rest_loss_coef', 0.)
    tracking = settings.get('startup_left_reference_tracking', 0.)
    passing = 0. if settings.get('passing_idle_rest_head_only',False) else settings.get('passing_idle_rest_loss_coef',0.)
    variance=settings.get('passing_variance_loss_coef',0.)
    if tracking > 0:
        base=partial(startup_left_rest_loss, coefficient=coefficient, reference_tracking=tracking,passing_coefficient=passing,passing_variance_coefficient=variance,
                       teacher_damping=settings.get('startup_left_teacher_damping',0.),
                       position_error_scale=settings['task']['observation_reference_scale_rad'],
                       velocity_limits=jnp.deg2rad(jnp.asarray(settings['control']['vmax_degrees'])))
    else:
        base=partial(startup_left_rest_loss, coefficient=coefficient,passing_coefficient=passing,passing_variance_coefficient=variance) if coefficient > 0 or passing > 0 or variance > 0 else None
    orientation=startup_right_orientation_regularizer(settings,environment)
    if orientation is None:return base
    if base is None:return orientation
    return lambda mean,log_std,observation,valid:base(mean,log_std,observation,valid)+orientation(mean,log_std,observation,valid)


def startup_actor_likelihood_mask(observation):
    """Include every joint in passing and only the physical right arm in startup PPO."""
    left_first = observation[..., -2:-1] > .5
    first_half = jnp.arange(ACT_DIM) < ACT_DIM // 2
    physical_left = left_first == first_half
    return (observation[..., -1:] >= .5) | ~physical_left


def receiver_near_contact(observation,position_scale):
    """Use actor position history to protect strikes, leaving waiting free."""
    target=jnp.concatenate([observation[...,106:108],jnp.zeros_like(observation[...,106:107])],axis=-1)
    gap=(observation[...,56:59]-observation[...,80:83]-target)*jnp.asarray(position_scale)
    descending=observation[...,58]<=observation[...,70]
    return (descending & (jnp.linalg.norm(gap[...,:2],axis=-1)<.15)
            & (gap[...,2]>=-.02) & (gap[...,2]<=.25))


def passing_idle_head_penalty(settings,params,log_std,observation,valid,mean_transform):
    """Fit the idle output head without changing shared/receiving features."""
    from pingpong_controller.algorithms.ppo import policy_mean
    frozen_pi=dict(params['pi'],
        l1=jax.tree_util.tree_map(jax.lax.stop_gradient,params['pi']['l1']),
        l2=jax.tree_util.tree_map(jax.lax.stop_gradient,params['pi']['l2']))
    head_mean=mean_transform(policy_mean(dict(params,pi=frozen_pi),observation),observation)
    return startup_left_rest_loss(head_mean,log_std,observation,valid,coefficient=0.,
        passing_coefficient=settings.get('passing_idle_rest_loss_coef',0.))


def anchored_actor_loss(settings, reference, mean_transform, std_transform, replay=None):
    """Hold the useful outputs near a frozen Gaussian on the sampled observations."""
    from pingpong_controller.algorithms.ppo import diagonal_gaussian_kl_terms, effective_log_std, policy_mean

    coefficient = settings['phase_policy_anchor_kl_coef']
    replay_coef = settings.get('startup_reference_replay_kl_coef', 0.)
    if reference is None:
        if coefficient>0 or replay_coef>0:raise ValueError('An enabled policy/replay reference requires verified reference parameters')
        if not settings.get('passing_idle_rest_head_only',False):return None
        def head_only(params,mean,log_std,observation,valid):
            penalty=passing_idle_head_penalty(settings,params,log_std,observation,valid,mean_transform)
            zero=jnp.asarray(0.,dtype=mean.dtype)
            return penalty,zero,zero,zero
        return head_only
    reference_log_std = effective_log_std(reference['log_std'], settings['min_log_std'], settings['max_log_std'])
    if settings.get('actor_startup_right_std_scale', 1.) != 1.:
        # A sampling-only multiplier must not amplify the protected-mean
        # gradient or teach the optimizer to restore the old exploration scale.
        std_transform = actor_log_std_transform(dict(settings, actor_startup_right_std_scale=1.))
        compare_base_scale = True
    else:
        compare_base_scale = False

    def loss(params, mean, log_std, observation, valid):
        protected = startup_actor_likelihood_mask(observation)
        passing = observation[..., -1] >= .5
        scope=settings.get('passing_anchor_scope','joint')
        receiver_only=scope in ('receiver','receiver_near_contact')
        if receiver_only:
            protected=protected & ((observation[..., -1:]<.5)|(jnp.arange(ACT_DIM)<ACT_DIM//2))
        startup = ~passing
        if scope=='receiver_near_contact':
            passing=passing & receiver_near_contact(observation,settings['task']['observation_position_scale_m'])
        if valid is not None:
            startup = startup & valid
            passing = passing & valid
        reference_mean = mean_transform(policy_mean(reference, observation), observation)
        reference_scale = std_transform(reference_log_std, observation)
        base_log_std = effective_log_std(params['log_std'], settings['min_log_std'], settings['max_log_std'])
        compared_scale = std_transform(base_log_std, observation) if compare_base_scale else log_std
        # Remove the quiet arm from both sides before the KL, including its variance ratio.
        terms = diagonal_gaussian_kl_terms(jnp.where(protected, reference_mean, 0.),
            jnp.where(protected, reference_scale, 0.), jnp.where(protected, mean, 0.),
            jnp.where(protected, compared_scale, 0.))
        per_sample = jnp.sum(terms, axis=-1)
        startup_kl = jnp.sum(jnp.where(startup, per_sample, 0.)) / jnp.maximum(startup.sum() * (ACT_DIM // 2), 1)
        passing_dimensions=ACT_DIM//2 if receiver_only else ACT_DIM
        passing_kl = jnp.sum(jnp.where(passing, per_sample, 0.)) / jnp.maximum(passing.sum() * passing_dimensions, 1)
        replay_kl = jnp.asarray(0., dtype=mean.dtype)
        if replay is not None:
            # The replay contains only right-receiver startup states. Its
            # left-arm features describe rest, while labels come from the
            # reference's successful native motion with the true observation.
            replay_observation, replay_mean, replay_reference_scale = replay
            right = slice(0, ACT_DIM // 2)
            prediction = mean_transform(policy_mean(params, replay_observation), replay_observation)[..., right]
            fitted_scale = std_transform(base_log_std, replay_observation)[..., right]
            replay_kl = jnp.mean(diagonal_gaussian_kl_terms(replay_mean, replay_reference_scale, prediction, fitted_scale))
        passing_anchor_weight=settings.get('passing_anchor_kl_multiplier',1.)
        startup_anchor_weight=settings.get('startup_anchor_kl_multiplier',1.)
        penalty = coefficient * (startup_anchor_weight*startup_kl + passing_anchor_weight*passing_kl) + replay_coef * replay_kl
        if settings.get('passing_idle_rest_head_only',False):
            penalty+=passing_idle_head_penalty(settings,params,log_std,observation,valid,mean_transform)
        return penalty, startup_kl, passing_kl, replay_kl

    return loss


def startup_replay_observation(observation, prepare_observation):
    """Replace physical-left startup sensor features in the training replay only."""
    # Startup always uses the native right-receiver order. Preserve all ball,
    # right arm, target, clock and phase features from the actual trajectory.
    left_features = tuple(i for start, end in ((7, 14), (21, 28), (35, 42), (49, 56), (89, 98))
                          for i in range(start, end))
    indices = jnp.asarray(left_features)
    return observation.at[..., indices].set(prepare_observation[..., indices])


def first_launch_reference_mask(state):
    """Only the placed launch and its first real return, in physical R order."""
    first=(~state.launched)|((state.flight_id==1)&state.flight_active)
    return (state.phase==0)&(state.next_arm==0)&first


def startup_phase_teacher_targets(settings,reference,launch_teacher,mean_transform):
    """Teach explicitly scoped visited states without changing sampled actions."""
    from pingpong_controller.algorithms.ppo import policy_mean
    from .spec import LAUNCH_STABLE_STAGE,SELF_AIR_STAGE,BRIDGE_STAGE
    scale=settings['task']['observation_reference_scale_rad']
    limits=jnp.deg2rad(jnp.asarray(settings['control']['vmax_degrees']))
    tracking=settings.get('startup_left_reference_tracking',0.)
    damping=settings.get('startup_left_teacher_damping',0.)
    scope=settings.get('startup_phase_teacher_scope','first_flight')
    full_startup=scope in ('startup','startup_first_pass')
    def targets(state,observation,done,valid,primary_stage):
        # Labels use the valid pre-action state, including an action whose
        # outcome ends the episode. `done` belongs to that future outcome;
        # excluding it would hide precisely the failing action's feedback.
        enabled=valid&(primary_stage==LAUNCH_STABLE_STAGE)
        first_pass=jnp.zeros_like(valid)
        if scope=='startup_first_pass':
            # The native teacher qualifies the right arm's first delivery,
            # not the left arm's preparation for that delivery. Its old left
            # motion can turn away before the first release and force a large
            # reversal on approach. Leave that arm to the task reward.
            first_pass=(valid&(primary_stage>=BRIDGE_STAGE)&(state.stage==primary_stage)
                        &(state.phase==1)&~state.pass_started)
        startup=(state.phase==0)&(state.next_arm==0)
        primary=startup&(state.stage==LAUNCH_STABLE_STAGE)
        air=startup&(state.stage==SELF_AIR_STAGE)
        taught=primary if full_startup else primary&first_launch_reference_mask(state)
        passing=(state.phase==1)&(state.stage==7)
        base=mean_transform(policy_mean(reference,observation),observation)
        launch=mean_transform(policy_mean(launch_teacher,observation),observation)
        target=jnp.where((taught|first_pass)[...,None],launch,base)
        offset=observation[...,:ACT_DIM]+scale*observation[...,2*ACT_DIM:3*ACT_DIM]
        velocity=observation[...,ACT_DIM:2*ACT_DIM]
        rest=tracking*jnp.clip(-offset[...,7:]/(.25*limits)-damping*velocity[...,7:],-.2,.2)
        target=target.at[...,7:].set(jnp.where((primary|air)[...,None],rest,target[...,7:]))
        right=(enabled&(taught|air|passing))|first_pass
        left=enabled&(primary|air|passing)
        mask=jnp.concatenate([jnp.broadcast_to(right[...,None],target[...,:7].shape),
                              jnp.broadcast_to(left[...,None],target[...,7:].shape)],axis=-1)
        return jax.lax.stop_gradient(target),mask
    return targets


def first_flight_reference_indices(steps,seed,dt):
    """Retain the reset and short launch stroke instead of mostly free flight."""
    import numpy as np
    steps=np.asarray(steps)
    if len(steps)<64:raise ValueError('Too few qualified first-flight samples')
    early_steps=round(.1/dt)
    pools=[np.flatnonzero(steps==0),np.flatnonzero((steps>0)&(steps<=early_steps)),
           np.flatnonzero(steps>early_steps)]
    weights=np.asarray([.25,.25,.5])*np.asarray([len(pool)>0 for pool in pools])
    weights/=weights.sum()
    count=min(1024,len(steps));counts=np.floor(count*weights).astype(int)
    counts[np.argmax(weights)]+=count-int(counts.sum())
    rng=np.random.default_rng(seed)
    selected=np.concatenate([rng.choice(pool,n,replace=n>len(pool))
                             for pool,n in zip(pools,counts) if n])
    return rng.permutation(selected)


def collect_startup_reference_replay(env, settings, reference, mean_transform, std_transform, seed,*,first_flight=False):
    """Capture right-arm labels from successful native self-juggling starts."""
    import jax
    import numpy as np
    from pingpong_controller.algorithms.ppo import effective_log_std, policy_mean
    from .spec import STAGE_NAMES,SELF_AIR_STAGE,LAUNCH_STABLE_STAGE

    lane_count = 16
    lanes = jnp.arange(lane_count)
    stage = jnp.asarray(LAUNCH_STABLE_STAGE if first_flight else STAGE_NAMES.index(settings.get('startup_reference_replay_stage','launch_300s')))
    duration=settings['task']['startup_timeout_s']
    if first_flight:duration+=settings['task']['launch_stable_hold_s']
    native_limit = round(duration / settings['control']['dt'])
    reference_scale = effective_log_std(reference['log_std'], settings['min_log_std'], settings['max_log_std'])
    label_std_transform = actor_log_std_transform(dict(settings, actor_startup_right_std_scale=1.))

    @jax.jit
    def collect(key):
        initial = jax.vmap(lambda lane: env.reset(lane, stage, stagger=False))(lanes)
        prepared_obs = jax.vmap(env.observe)(initial)[0]

        def step(carry, _):
            state, finished, qualified, key = carry
            key, noise = jax.random.split(key)
            obs = jax.vmap(env.observe)(state)[0]
            mean = mean_transform(policy_mean(reference, obs), obs)
            log_std = std_transform(reference_scale, obs)
            label_log_std = label_std_transform(reference_scale, obs) if settings.get('startup_reference_replay_mode','rest_left')=='native' else log_std
            perturbation = jax.random.normal(noise, mean.shape).at[0].set(0.)
            action = mean + jnp.exp(log_std) * perturbation
            nxt, _, _, _, failed_or_done, metrics = jax.vmap(env.step, in_axes=(0, 0, None))(state, action, stage)
            active = (~finished) & (state.phase == 0) & (state.next_arm == 0)
            use = active
            if first_flight:use=use&first_launch_reference_mask(state)
            success=(metrics['successes']>0 if first_flight else
                     jnp.where(stage==SELF_AIR_STAGE,metrics['successes']>0,~failed_or_done & (nxt.phase==1)))
            qualified = qualified | (active & success)
            finished = finished | failed_or_done | (nxt.phase == 1)
            right = slice(0, ACT_DIM // 2)
            return (nxt, finished, qualified, key), (obs, mean[..., right], label_log_std[..., right], use)

        carry, data = jax.lax.scan(step, (initial, jnp.zeros(lane_count, bool),
                                        jnp.zeros(lane_count, bool), key), None, length=native_limit)
        obs, mean, log_std, use = data
        replay_obs = startup_replay_observation(obs, prepared_obs) if not first_flight and settings.get('startup_reference_replay_mode','rest_left')=='rest_left' else obs
        return replay_obs, mean, log_std, use & carry[2]

    replay_obs, mean, log_std, mask = jax.device_get(collect(jax.random.PRNGKey(seed)))
    steps, lane = np.where(mask)
    if len(steps) < (64 if first_flight else 1024):
        raise ValueError('The fixed policy supplied too few native successful startup samples')
    selected = (first_flight_reference_indices(steps,seed,settings['control']['dt']) if first_flight else
                np.random.default_rng(seed).choice(len(steps), min(1024,len(steps)), replace=False))
    return tuple(array[steps[selected], lane[selected]] for array in (replay_obs, mean, log_std))


def startup_launch_mean_regularizer(settings,replay,mean_transform):
    """Fit successful first-flight means, leaving the other skills to their losses."""
    import numpy as np
    from pingpong_controller.algorithms.ppo import policy_mean
    coefficient=settings.get('startup_launch_reference_mean_coef',0.)
    if coefficient<=0:return None
    if replay is None:raise ValueError('Startup launch fitting needs saved native reference samples')
    observation,mean,log_std=map(np.asarray,replay);n=len(observation)
    if (n<64 or observation.shape!=(n,OBS_DIM) or mean.shape!=(n,7) or log_std.shape!=mean.shape
            or not all(np.all(np.isfinite(x)) for x in (observation,mean,log_std))
            or not np.all(observation[:,-1]<.5) or not np.all(observation[:,-3:-1]==[1.,0.])):
        raise ValueError('Invalid native first-flight reference samples')
    observation,mean=map(jnp.asarray,(observation,mean))
    return lambda params:coefficient*jnp.mean((mean_transform(policy_mean(params,observation),observation)[...,:7]-mean)**2)


def reference_parameter_regularizer(settings,passing_replay,launch_replay,mean_transform):
    passing=passing_reference_mean_regularizer(settings,passing_replay,mean_transform)
    launch=startup_launch_mean_regularizer(settings,launch_replay,mean_transform)
    if launch is None:return passing
    def loss(params):
        terms={'startup_launch_reference':launch(params)}
        if passing is not None:terms['passing_reference']=passing(params)
        return terms
    return loss


def passing_reference_mean_regularizer(settings, replay, mean_transform):
    """Protect factual passing means without querying a teacher on new states."""
    from pingpong_controller.algorithms.ppo import policy_mean
    import numpy as np

    coefficient=settings.get('passing_reference_replay_mean_coef',0.)
    if coefficient<=0:return None
    if replay is None:raise ValueError('Passing mean protection requires saved successful native reference samples')
    observation,mean,log_std=map(np.asarray,replay)
    n=len(observation)
    dimensions=ACT_DIM if settings.get('passing_reference_replay_scope','receiver')=='joint' else ACT_DIM//2
    if (n<64 or observation.shape!=(n,OBS_DIM) or mean.shape!=(n,dimensions)
            or log_std.shape!=mean.shape or not all(np.all(np.isfinite(a)) for a in (observation,mean,log_std))
            or not np.all(observation[:,-1]>=.5)):
        raise ValueError('Invalid passing mean reference samples')
    observation,mean,log_std=map(jnp.asarray,(observation,mean,log_std))
    bound=settings.get('passing_reference_replay_mean_bound',0.)
    if bound>0:
        # Keep historical samples intact. Only the training target changes:
        # preserving an unachievable Gaussian location beyond the actuator
        # clip conflicts with bringing the student's means back into range.
        mean=jnp.clip(mean,-bound,bound)
    precision=jnp.exp(-2*log_std)
    def loss(params):
        prediction=mean_transform(policy_mean(params,observation),observation)[...,:dimensions]
        return .5*coefficient*jnp.mean((prediction-mean)**2*precision)
    return loss


def passing_reference_replay_rule(settings):
    return ('joint_native_mean_v1' if settings.get('passing_reference_replay_scope','receiver')=='joint'
            else 'first_two_handoffs_receiver_mean_v1')


def passing_reference_qualified(totals,qualified,failed,settings):
    """Reject failed, unmeasured or inaccurate native reference trajectories.

    Short reference samples check actual mean height and contact accuracy;
    they do not constitute long-episode graduation or gate evidence.
    """
    count=totals['apex_count'];contacts=totals['center_count']
    height=totals['apex_sum']/jnp.maximum(count,1.)
    center=totals['center_sum']/jnp.maximum(contacts,1.)
    band=settings['task']['apex_band_m']
    measured=jnp.all((count>0)&(contacts>0),axis=-1)
    quality=jnp.all((height>=band[0])&(height<=band[1])&
                    (center<=settings['curriculum']['center_final_m']),axis=-1)
    finite=jnp.all(jnp.isfinite(height)&jnp.isfinite(center),axis=-1)
    return qualified&~failed&measured&quality&finite


def collect_passing_reference_replay(env, settings, reference, mean_transform, std_transform, seed):
    """Keep measured inputs and labels from a declared acquired passing skill.

    These fixed samples protect a cold start. They are auxiliary-loss data,
    never curriculum evidence, and do not query the old policy on new states.
    """
    import numpy as np
    from pingpong_controller.algorithms.ppo import effective_log_std,policy_mean
    from .spec import STAGE_NAMES

    lane_count=16
    lanes=jnp.arange(lane_count)
    stage=jnp.asarray(STAGE_NAMES.index(settings.get('passing_reference_replay_stage','launch_300s')))
    joint=settings.get('passing_reference_replay_scope','receiver')=='joint'
    samples=settings.get('passing_reference_replay_samples',512)
    duration=settings['task']['startup_timeout_s']+3*settings['task']['handoff_timeout_s']
    length=round(duration/settings['control']['dt'])
    reference_scale=effective_log_std(reference['log_std'],settings['min_log_std'],settings['max_log_std'])
    @jax.jit
    def collect(key):
        initial=jax.vmap(lambda lane:env.reset(lane,stage,stagger=False))(lanes)
        totals={name:jnp.zeros((lane_count,2)) for name in ('apex_count','apex_sum','center_count','center_sum')}
        def step(carry,_):
            state,finished,qualified,failed,totals,key=carry
            key,noise=jax.random.split(key)
            obs=jax.vmap(env.observe)(state)[0]
            mean=mean_transform(policy_mean(reference,obs),obs)
            scale=std_transform(reference_scale,obs)
            action=mean+jnp.exp(scale)*jax.random.normal(noise,mean.shape).at[0].set(0.)
            nxt,_,_,_,done,metrics=jax.vmap(env.step,in_axes=(0,0,None))(state,action,stage)
            use=(~finished)&(state.phase==1)
            if not joint:use=use&receiver_near_contact(obs,settings['task']['observation_position_scale_m'])
            else:use=use&~done
            complete=(nxt.handoffs>=2)&~done
            qualified=qualified|((~finished)&complete)
            failed=failed|((~finished)&done&(metrics['successes']==0))
            totals={name:value+jnp.where((~finished)[:,None],metrics[name],0.) for name,value in totals.items()}
            finished=finished|done|(complete&~jnp.asarray(joint))
            action_slice=slice(None) if joint else slice(0,ACT_DIM//2)
            return (nxt,finished,qualified,failed,totals,key),(obs,mean[...,action_slice],scale[...,action_slice],use)
        carry,data=jax.lax.scan(step,(initial,jnp.zeros(lane_count,bool),jnp.zeros(lane_count,bool),
                                     jnp.zeros(lane_count,bool),totals,key),
                                None,length=length)
        obs,mean,scale,use=data
        qualified=passing_reference_qualified(carry[4],carry[2],carry[3],settings) if joint else carry[2]
        return obs,mean,scale,use&qualified
    obs,mean,scale,mask=jax.device_get(collect(jax.random.PRNGKey(seed)))
    steps,lanes=np.where(mask)
    if len(steps)<64:raise ValueError('The reference supplied too few qualified native passing samples')
    selected=np.random.default_rng(seed).choice(len(steps),min(samples,len(steps)),replace=False)
    return tuple(array[steps[selected],lanes[selected]] for array in (obs,mean,scale))


def initialize_startup_left_exploration(params,settings):
    """Initialize quiet-arm exploration without constraining learned outputs.

    Called only at initialization/migration or an explicit course restart.
    The PPO parameter remains trainable; passing and every mean stay exact.
    """
    maximum=settings.get('startup_left_initial_log_std_max',0.)
    if settings.get('actor_std_transform','shared')!='phase':return params
    scales=jnp.asarray(params['log_std'])
    return dict(params,log_std=scales.at[0,ACT_DIM//2:].set(
        jnp.minimum(scales[0,ACT_DIM//2:],maximum)))


def restart_task_exploration(params,value,settings):
    from pingpong_controller.algorithms.ppo import restart_policy_log_std
    scope=settings.get('startup_exploration_restart_scope','phase')
    scales=jnp.asarray(params['log_std'])
    if scope=='right':
        if settings.get('actor_std_transform','shared')!='phase':
            raise ValueError('Right-only startup exploration requires separate phase noise')
        # Startup always receives with the physical right arm first. Keep the
        # learned resting left distribution and all passing noise untouched.
        return initialize_startup_left_exploration(
            dict(params,log_std=scales.at[0,:ACT_DIM//2].set(value)),settings)
    if scope!='phase':raise ValueError('Unknown startup exploration restart scope')
    if settings.get('actor_std_transform','shared')=='phase':
        return initialize_startup_left_exploration(
            dict(params,log_std=scales.at[0].set(value)),settings)
    return restart_policy_log_std(params,value)


def joint_frame(values,receiver,mirror_signs):
    """Map two seven-joint arrays between policy and physical order (involution)."""
    return jnp.where(receiver==1,values[::-1]*mirror_signs,values)


def position_frame(values,receiver,*,swap_arms=False):
    mirrored=(values[::-1] if swap_arms else values)*jnp.array([-1.,1.,1.])
    return jnp.where(receiver==1,mirrored,values)


def angular_velocity_frame(values,receiver,*,swap_arms=False):
    """Angular velocity is an axial vector under the receiver reflection."""
    mirrored=(values[::-1] if swap_arms else values)*jnp.array([1.,-1.,-1.])
    return jnp.where(receiver==1,mirrored,values)


def rotation_frame(rotations,receiver,local_axis_signs):
    mirrored=rotations[::-1]*jnp.array([-1.,1.,1.])[None,:,None]*local_axis_signs[None,None,:]
    return jnp.where(receiver==1,mirrored,rotations)
