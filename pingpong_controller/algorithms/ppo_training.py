"""Batched rollout and PPO updates using the shared, tested learner math."""

import jax
import jax.numpy as jnp

from .ppo import (adam_step, compute_gae, normal_logprob, policy_value, ppo_loss,
                  value_fn, effective_log_std, project_policy_log_std, policy_mean,
                  diagonal_gaussian_kl_terms)
from .state import PpoBatch, TrainState


def make_rollout(env, config, *, actor_mean_transform=None, actor_log_std_transform=None,
                 actor_likelihood_mask=None, actor_target_fn=None, actor_state_target_fn=None):
    if actor_target_fn is not None and actor_state_target_fn is not None:
        raise ValueError('Choose one actor target provider')
    # A task may sample retained skills alongside its active curriculum task.
    # All trajectories still use the same on-policy sampling, GAE and PPO.
    step=getattr(env,"training_step",env.step)
    def rollout(params,state,rng,stage):
        obs,critic=jax.vmap(env.observe)(state)
        def sample(carry,_):
            s,obs,critic,key=carry
            key,noise=jax.random.split(key)
            mean,value=policy_value(params,obs,critic,actor_mean_transform=actor_mean_transform)
            valid=jax.vmap(env.transition_active)(s)
            log_std=effective_log_std(params["log_std"],config["min_log_std"],config["max_log_std"])
            if actor_log_std_transform is not None:log_std=actor_log_std_transform(log_std,obs)
            action=mean+jnp.exp(log_std)*jax.random.normal(noise,mean.shape)
            mask=None if actor_likelihood_mask is None else actor_likelihood_mask(obs)
            logp=normal_logprob(action,mean,log_std,mask)
            # PPO stores the Gaussian draw; clipping happens only at the actuator boundary.
            previous_state=s
            s,next_obs,next_critic,reward,done,metrics=jax.vmap(step,in_axes=(0,0,None))(s,action,stage)
            if actor_state_target_fn is not None:
                targets,target_mask=actor_state_target_fn(previous_state,obs,done,valid,stage)
            else:
                targets,target_mask=(None,None) if actor_target_fn is None else actor_target_fn(obs,next_obs,done,valid)
            return (s,next_obs,next_critic,key),(obs,critic,action,logp,value,reward,done,metrics,valid,targets,target_mask)
        (state,_,critic,rng),trajectory=jax.lax.scan(sample,(state,obs,critic,rng),None,length=config["n_steps"])
        obs,critic_obs,action,logp,values,rewards,dones,metrics,valid,targets,target_mask=trajectory
        last=value_fn(params,critic)
        reward_scale=config.get('reward_scale',1.)
        learning_rewards=rewards if reward_scale==1. else rewards*reward_scale
        if config.get("task",{}).get("sim2real_enabled",False) and float(config["task"].get("sim2real_episode_duration_s",0.))>0.:
            truncated=dones&(metrics["successes"]>0.5)&(stage>=11)
            learning_rewards=learning_rewards+jnp.where(truncated,config["gamma"]*values,0.)
        advantages,returns=compute_gae(learning_rewards,dones|~valid,values,last,config["gamma"],config["gae_lambda"])
        # One normalization over the actual complete rollout, not per minibatch.
        count=jnp.maximum(jnp.sum(valid),1)
        average=jnp.sum(jnp.where(valid,advantages,0.))/count
        spread=jnp.sqrt(jnp.sum(jnp.where(valid,(advantages-average)**2,0.))/count)
        advantages=jnp.where(valid,(advantages-average)/(spread+1e-8),0.)
        flatten=lambda x:x.reshape((-1,)+x.shape[2:])
        batch=PpoBatch(*map(flatten,(obs,critic_obs,action,logp,advantages,returns,values,valid)),
                       actor_targets=None if targets is None else flatten(targets),
                       actor_target_mask=None if target_mask is None else flatten(target_mask))
        totals={k:(jnp.min(v) if k in ("clearance_min","self_clearance_min") else jnp.max(v) if k=="episode_handoffs_max"
                   else jnp.sum(v,axis=(0,1))) for k,v in metrics.items()}
        totals["reward_sum"]=jnp.sum(rewards)
        totals["active_steps"]=jnp.sum(valid)
        totals["action_clip_fraction"]=jnp.sum((jnp.abs(action)>1)&valid[...,None])/(count*action.shape[-1])
        return state,rng,batch,totals
    return jax.jit(rollout)


def make_update(config, *, actor_mean_transform=None, actor_log_std_transform=None,
                actor_regularizer=None, actor_likelihood_mask=None, actor_reference_loss=None,
                actor_parameter_regularizer=None, actor_target_coef=0., actor_target_use_raw_mean=False,
                actor_parameter_mask=None):
    minibatch=config["minibatch_size"]
    count=config["n_envs"]*config["n_steps"]
    target_kl=config.get('target_kl',0.)
    backtracking_steps=config.get('target_kl_backtracking_steps',0)
    loss=lambda params,batch,entropy,phase_fraction:ppo_loss(params,batch,config["clip_range"],config["vf_coef"],entropy,
                                    min_log_std=config["min_log_std"],max_log_std=config["max_log_std"],
                                    actor_mean_transform=actor_mean_transform,
                                    actor_log_std_transform=actor_log_std_transform,
                                    actor_mean_bound_coef=config.get("actor_mean_bound_coef",0.),
                                    actor_regularizer=actor_regularizer,
                                    actor_parameter_regularizer=actor_parameter_regularizer,
                                    actor_likelihood_mask=actor_likelihood_mask,
                                    actor_reference_loss=actor_reference_loss,
                                    actor_target_coef=actor_target_coef,
                                    actor_target_use_raw_mean=actor_target_use_raw_mean,
                                    masked_policy_loss_fraction=phase_fraction)
    value_grad=jax.value_and_grad(loss,has_aux=True)
    base_diagnostic_keys = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_frac', 'mean_bound_penalty',
                       'mean_out_of_bounds_fraction', 'actor_regularization', 'actor_parameter_regularization', 'startup_right_anchor_kl', 'passing_anchor_kl',
                       'startup_reference_replay_kl', 'masked_policy_sample_fraction',
                       'actor_target_mse', 'actor_target_regularization')
    def update(learner,batch,rng,hyperparameters):
        # Orchestration supplies the current learning rate, entropy coefficient
        # and log-std parameter-group multiplier. No task/stage logic lives here.
        learning_rate,entropy,std_lr_scale=hyperparameters[:3]
        actor_enabled=hyperparameters[3]>.5 if hyperparameters.shape[0]>3 else jnp.asarray(True)
        parameter_mask=None if actor_parameter_mask is None else actor_parameter_mask(learner.params,hyperparameters)
        phase_fraction=(hyperparameters[4] if hyperparameters.shape[0]>4
                        else config.get("startup_policy_loss_fraction",0.))
        reference_params=learner.params
        diagnostic_keys=base_diagnostic_keys
        if actor_parameter_regularizer is not None:
            terms=actor_parameter_regularizer(learner.params)
            if isinstance(terms,dict):
                diagnostic_keys+=tuple(f'actor_parameter_regularization/{name}' for name in terms)
        def proposal_kl(params,mini):
            valid=jnp.ones(mini.obs.shape[0],bool) if mini.valid is None else mini.valid
            obs=jnp.where(valid[...,None],mini.obs,0.)
            def distribution(p):
                mean=policy_mean(p,obs)
                if actor_mean_transform is not None:mean=actor_mean_transform(mean,obs)
                std=effective_log_std(p['log_std'],config['min_log_std'],config['max_log_std'])
                if actor_log_std_transform is not None:std=actor_log_std_transform(std,obs)
                return mean,std
            old_mean,old_std=distribution(reference_params)
            mean,std=distribution(params)
            terms=diagonal_gaussian_kl_terms(old_mean,old_std,mean,std)
            mask=jnp.ones_like(mean,dtype=bool) if actor_likelihood_mask is None else jnp.broadcast_to(actor_likelihood_mask(obs),mean.shape)
            per_sample=jnp.sum(jnp.where(mask,terms,0.),axis=-1)
            # Keep fully observed and partially masked likelihood groups
            # separate: a small retained group must not hide a large update.
            full=jnp.all(mask,axis=-1)
            def group_mean(group):
                included=valid&group
                return jnp.sum(jnp.where(included,per_sample,0.))/jnp.maximum(jnp.sum(included),1)
            return jnp.maximum(group_mean(full),group_mean(~full))
        def actor_where(updated,original):
            def select(key,value):
                if key in ('v','cost_v'):return value
                if parameter_mask is None:
                    return jax.tree_util.tree_map(lambda a,b:jnp.where(actor_enabled,a,b),value,original[key])
                return jax.tree_util.tree_map(lambda a,b,m:jnp.where(actor_enabled&m,a,b),
                                              value,original[key],parameter_mask[key])
            return {key:select(key,value) for key,value in updated.items()}
        def epoch(carry,_):
            learner,key,halted=carry
            key,shuffle=jax.random.split(key)
            permutation=jax.random.permutation(shuffle,count).reshape(-1,minibatch)
            def gradient_step(carry,indices):
                learner,halted=carry
                mini=jax.tree_util.tree_map(lambda x:x[indices],batch)
                def apply(_):
                    (value,diagnostics),grad=value_grad(learner.params,mini,entropy,phase_fraction)
                    # Frozen parameters must neither affect gradient clipping nor
                    # drift through old Adam momentum. Preserve both moments too.
                    grad=actor_where(grad,jax.tree_util.tree_map(jnp.zeros_like,grad))
                    params,opt,norm=adam_step(learner.params,grad,learner.opt,learning_rate,config["max_grad_norm"],
                                         beta1=config["adam_beta1"],beta2=config["adam_beta2"],eps=config["adam_epsilon"])
                    params["log_std"]=learner.params["log_std"]+std_lr_scale*(params["log_std"]-learner.params["log_std"])
                    params=project_policy_log_std(params,config["min_log_std"],config["max_log_std"])
                    params=actor_where(params,learner.params)
                    opt=opt._replace(m=actor_where(opt.m,learner.opt.m),v=actor_where(opt.v,learner.opt.v))
                    proposed=TrainState(params,opt)
                    kl=jnp.asarray(0.)
                    proposed_kl=kl
                    step_scale=jnp.asarray(1.)
                    accepted=jnp.asarray(True)
                    if target_kl>0:
                        kl=jax.lax.cond(actor_enabled,lambda _:proposal_kl(params,mini),lambda _:jnp.asarray(0.),None)
                        proposed_kl=kl
                        finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(proposed)]))
                        accepted=finite&jnp.isfinite(kl)&(kl<=target_kl)
                        if backtracking_steps:
                            def retry(carry):
                                attempt,scale,_,_,ok=carry
                                return finite&~ok&(attempt<backtracking_steps)
                            def shrink(carry):
                                attempt,scale,_,_,_=carry
                                scale=scale*.5
                                trial=jax.tree_util.tree_map(lambda old,new:old+scale*(new-old),learner.params,params)
                                trial_kl=proposal_kl(trial,mini)
                                ok=jnp.isfinite(trial_kl)&(trial_kl<=target_kl)
                                return attempt+1,scale,trial,trial_kl,ok
                            _,step_scale,selected,kl,accepted=jax.lax.while_loop(retry,shrink,
                                (jnp.asarray(0),step_scale,params,kl,accepted))
                            # Adam moments depend on the gradient, not the
                            # learning rate. This is the same proposed Adam
                            # step with a smaller effective learning rate.
                            proposed=TrainState(selected,opt)
                        # Commit parameters and Adam together; a rejected
                        # proposal must leave no stale optimizer update behind.
                        proposed=jax.tree_util.tree_map(lambda a,b:jnp.where(accepted,a,b),proposed,learner)
                    active={k:diagnostics[k] for k in diagnostic_keys}
                    return (proposed,~accepted),dict(active,loss=value,grad_norm=norm,minibatch_data_fraction=jnp.asarray(1.),
                        policy_kl_proposed=jnp.nan_to_num(proposed_kl,nan=1e6,posinf=1e6,neginf=1e6),
                        policy_kl_accepted=jnp.where(accepted,kl,0.),
                        policy_kl_rejected=(~accepted).astype(jnp.float32),applied_minibatches=accepted.astype(jnp.float32),
                        policy_step_scale=jnp.where(accepted,step_scale,0.),
                        backtracked_minibatches=(accepted&(step_scale<1.)).astype(jnp.float32))
                def skip(_):
                    return (learner,halted),{k:jnp.asarray(0.) for k in (*diagnostic_keys,'loss','grad_norm','minibatch_data_fraction',
                        'policy_kl_proposed','policy_kl_accepted','policy_kl_rejected','applied_minibatches','policy_step_scale','backtracked_minibatches')}
                active=~halted if mini.valid is None else ~halted&jnp.any(mini.valid)
                return jax.lax.cond(active,apply,skip,operand=None)
            (learner,halted),stats=jax.lax.scan(gradient_step,(learner,halted),permutation)
            return (learner,key,halted),stats
        (learner,rng,_),stats=jax.lax.scan(epoch,(learner,rng,jnp.asarray(False)),None,length=config["update_epochs"])
        means=jax.tree_util.tree_map(jnp.mean,stats)
        if target_kl>0:
            attempts=jnp.maximum(jnp.sum(stats['minibatch_data_fraction']),1.)
            for key in (*diagnostic_keys,'loss','grad_norm'):
                means[key]=jnp.sum(stats[key])/attempts
        means['policy_kl_proposed']=jnp.max(stats['policy_kl_proposed'])
        means['policy_kl_accepted']=jnp.max(stats['policy_kl_accepted'])
        means['policy_kl_rejected']=jnp.sum(stats['policy_kl_rejected'])
        means['applied_minibatches']=jnp.sum(stats['applied_minibatches'])
        means['backtracked_minibatches']=jnp.sum(stats['backtracked_minibatches'])
        means['policy_step_scale']=jnp.sum(stats['policy_step_scale'])/jnp.maximum(means['applied_minibatches'],1.)
        return learner,rng,means
    return jax.jit(update)
