"""Native MJX/PPO execution, launched exclusively by the unified workflow."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import signal
import subprocess
import time


def critic_calibration_origin(saved,mode,update,updates):
    """Keep calibration progress across exact continuation; migrations start anew."""
    if not saved or mode!='continue':return update
    origin=saved.get('critic_calibration_origin_update')
    if origin is None:
        if updates:raise ValueError('Exact continuation requires saved critic calibration origin')
        return update
    if type(origin) is not int or not 0<=origin<=update:
        raise ValueError('Invalid critic calibration origin')
    return origin


def warm_start_exploration(learner,settings,source_stage_name,destination_stage):
    """Apply course-entry exploration once when a migration changes courses.

    Same-course migrations retain learned noise; exact continuation does not
    call this initializer. Compare names because historical course indices can
    differ. The task owns the restart scope and quiet-arm initialization.
    """
    from pingpong_controller.algorithms.ppo import project_policy_log_std
    from pingpong_controller.tasks.two_arm_juggling.spec import exploration_restart_log_std
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        initialize_startup_left_exploration,restart_task_exploration)
    params=project_policy_log_std(learner.params,settings['min_log_std'],settings['max_log_std'])
    params=initialize_startup_left_exploration(params,settings)
    passing_restart=settings.get('passing_warm_start_log_std',0.)
    if passing_restart<0:
        params=dict(params,log_std=params['log_std'].at[1].set(passing_restart))
    startup_right_restart=settings.get('startup_right_warm_start_log_std',0.)
    if startup_right_restart<0:
        half=params['log_std'].shape[-1]//2
        params=dict(params,log_std=params['log_std'].at[0,:half].set(startup_right_restart))
    target_name=settings['curriculum']['stage_names'][destination_stage]
    restart=None if source_stage_name==target_name else exploration_restart_log_std(settings,destination_stage)
    if restart is not None:params=restart_task_exploration(params,restart,settings)
    return learner._replace(params=params),restart


def execute():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml",type=Path,required=True)
    parser.add_argument("--save-dir",type=Path,required=True)
    parser.add_argument("--resume-from",type=Path)
    parser.add_argument("--startup-launch-reference",type=Path)
    args=parser.parse_args()
    if not os.environ.get("PINGPONG_RESOLVED_CONFIG") or not os.environ.get("PINGPONG_WANDB_TEMP_ROOT"):
        raise ValueError("Use python -m pingpong_controller.training run with a versioned TOML")
    if os.environ.get("WANDB_MODE") not in ("online","offline") or os.environ.get("WANDB_DISABLED","").lower() in ("true","1"):
        raise ValueError("Native training requires W&B online or explicit offline mode")
    import jax
    if jax.config.jax_default_matmul_precision != "highest":
        raise ValueError("Two-arm MJX training requires JAX_DEFAULT_MATMUL_PRECISION=highest")
    import jax.numpy as jnp
    import numpy as np
    import wandb
    from pingpong_controller.algorithms.ppo import init_params,adam_init,project_policy_log_std,restart_policy_log_std,effective_log_std,rescale_value_output
    from pingpong_controller.algorithms.ppo_training import make_rollout,make_update
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count,rehearsal_statistics,GATE_RULE_VERSION,motion_statistics
    from pingpong_controller.tasks.two_arm_juggling.spec import OBS_DIM,ACT_DIM,CRITIC_DIM,OBSERVATION_SCHEMA,SIM2REAL_CURRICULA,LAUNCH_STABLE_STAGE,optimizer_schedule_values,exploration_restart_log_std,startup_policy_loss_fraction,startup_branch_trainable,passing_branch_trainable
    from pingpong_controller.tasks.two_arm_juggling.interface import (actor_mean_transform,actor_log_std_transform,
        actor_regularizer,anchored_actor_loss,startup_actor_likelihood_mask,collect_startup_reference_replay,
        collect_passing_reference_replay,reference_parameter_regularizer,passing_reference_replay_rule,
        restart_task_exploration,initialize_startup_left_exploration,startup_executed_action_targets,
        startup_phase_teacher_targets,actor_training_parameter_mask)
    from pingpong_controller.training.artifacts import write_json
    from pingpong_controller.training.checkpoints import CheckpointStore,append_trace,trace_identity,restore_trace,resume_env_steps
    from pingpong_controller.training.telemetry import register_online_wandb,finish_online_wandb

    resolved=json.loads(Path(os.environ["PINGPONG_RESOLVED_CONFIG"]).read_text())
    c=resolved["training"]
    if os.environ.get("WANDB_MODE")!=c.get("wandb_mode","online"):
        raise ValueError("WANDB_MODE must match resolved training.wandb_mode")
    STAGE_NAMES=tuple(c['curriculum']['stage_names'])
    snapshot=json.loads((Path.cwd()/"source_snapshot_manifest.json").read_text())
    code={k:v["sha256"] for k,v in snapshot["files"].items() if k.endswith(".py") and k.startswith((
          "pingpong_controller/training/","pingpong_controller/algorithms/","pingpong_controller/control/",
          "pingpong_controller/simulation/","pingpong_controller/tasks/"))}
    implementation=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    saved=None;adapter_identity=None;destination_stage=None;actor_reference=None
    if args.resume_from:
        exact=resolved["resume"]["mode"]=="continue"
        if resolved['resume'].get('adapter','none') in ('two_arm_v8_critic_append','two_arm_v8_sampled_critic_append'):
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_v8_warm_start
            saved,adapter_identity=load_v8_warm_start(args.resume_from,c,
                sampled_policy=resolved['resume']['adapter']=='two_arm_v8_sampled_critic_append')
        elif resolved['resume'].get('adapter','none')=='two_arm_v10_release_context':
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_release_context_warm_start
            saved,adapter_identity=load_release_context_warm_start(args.resume_from,c)
        elif resolved['resume'].get('adapter','none')=='two_arm_v11_phase_actor':
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_phase_actor_warm_start
            saved,adapter_identity=load_phase_actor_warm_start(args.resume_from,c,args.startup_launch_reference)
        elif resolved['resume'].get('adapter','none')=='two_arm_v11_task_context':
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_task_context_warm_start
            saved,adapter_identity=load_task_context_warm_start(args.resume_from,c)
        elif resolved['resume'].get('adapter','none')=='two_arm_v12_restore_startup_reference':
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_startup_reference_warm_start
            saved,adapter_identity=load_startup_reference_warm_start(args.resume_from,c)
        elif resolved['resume'].get('adapter','none')=='two_arm_v12_handoff_context':
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_handoff_context_warm_start
            saved,adapter_identity=load_handoff_context_warm_start(args.resume_from,c)
        else:
            with args.resume_from.open("rb") as stream:saved=pickle.load(stream)
        if saved["schema"]!="two-arm-mjx-full-v1" or (adapter_identity is None and saved["observation_schema"]!=OBSERVATION_SCHEMA):
            raise ValueError("Incompatible task or policy interface")
        if exact and saved.get("implementation_sha256")!=implementation:
            raise ValueError("Exact continuation requires matching task/control/learner implementation")
        prior=dict(saved["training_config"]);current=dict(c)
        for key in ("max_updates","wandb_project"):
            prior.pop(key);current.pop(key)
        if exact and prior!=current:raise ValueError("Exact continuation cannot change task/control/learner configuration")
        if saved["training_config"]["hidden_dim"]!=c["hidden_dim"]:
            raise ValueError("Migration must retain network dimensions")
        target=resolved['resume']['stage']
        destination_stage=STAGE_NAMES.index(target) if target in STAGE_NAMES else int(target)-1
        if not 0<=destination_stage<len(STAGE_NAMES):raise ValueError('Invalid destination stage')
        if exact and destination_stage!=saved['stage']:
            raise ValueError("Exact continuation must retain its checkpoint stage")
    if (c.get('phase_policy_anchor_kl_coef', 0.) > 0 or c.get('passing_reference_replay_mean_coef',0.)>0
            or c.get('startup_launch_reference_mean_coef',0.)>0):
        if saved is None:
            raise ValueError('Phase policy anchoring requires a verified parent policy')
        from pingpong_controller.tasks.two_arm_juggling.spec import compatible_reference_distribution
        prior = saved['training_config']
        mean_replay_only=(c.get('phase_policy_anchor_kl_coef',0.)==0
                          and c.get('startup_reference_replay_kl_coef',0.)==0)
        if not compatible_reference_distribution(prior,c,startup_only=mean_replay_only):
            raise ValueError('Phase policy anchoring requires matching parent distribution transforms')
        refresh = not exact and c.get('phase_policy_reference_mode','retained')=='parent'
        actor_reference = None if refresh else saved.get('actor_loss_reference')
        if actor_reference is None:
            if exact:
                raise ValueError('Exact continuation requires the saved phase policy reference')
            actor_reference = {'params': {k: saved['learner'].params[k] for k in ('pi', 'log_std')},
                               'checkpoint_sha256': resolved['resume']['sha256'], 'update': saved['update']}
    directory=args.save_dir;directory.mkdir(parents=True,exist_ok=True)
    run_name=directory.parent.name
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    run=wandb.init(project=c["wandb_project"],name=run_name,mode=c.get("wandb_mode","online"),
                   settings=wandb.Settings(init_timeout=90),config={"backend":"mjx","observation_schema":OBSERVATION_SCHEMA})
    gate=register_online_wandb(run)
    run.define_metric("train/update")
    run.define_metric("*",step_metric="train/update")
    def event(name,update,**fields):
        print(f"[train] event={name} run={run_name} update={update} "+" ".join(f"{k}={v}" for k,v in fields.items()),flush=True)
        run.log({"train/update":update,"train/event":name,**{f"train/event_{k}":v for k,v in fields.items()}})
    event("initializing",saved["update"] if saved else 0,wandb_url=run.url,device="finalization" if saved and saved["completed"] else str(jax.devices()[0]),
          matmul_precision=jax.config.jax_default_matmul_precision)
    if saved and saved["completed"] and resolved["resume"]["mode"]=="continue":
        restore_trace(args.resume_from.with_name("progress.csv"),directory/"progress.csv",saved["progress"],saved["update"],env_steps=resume_env_steps(saved))
        store=CheckpointStore(directory/"checkpoints",run_name)
        store.save({**saved,"wandb_path":run.path,"config_sha256":os.environ["PINGPONG_CONFIG_SHA256"]},latest=True)
        event("finalizing_completed_checkpoint",saved["update"])
        finish_online_wandb(run)
        write_json(directory/"state.json",{"status":"converged","converged":True,"global_update":saved["update"],
                   "stage":STAGE_NAMES[saved["stage"]],"hold":saved["hold"],"wandb_path":run.path,"wandb_url":run.url})
        return
    model,ids=build_model(args.xml,c)
    env=TwoArmJuggling(model,ids,c)
    lanes=jnp.arange(c["n_envs"],dtype=jnp.int32)
    s2r_curr=c["task"].get("sim2real_curriculum","none")
    s2r_stages=SIM2REAL_CURRICULA[s2r_curr] if s2r_curr!="none" else ()
    s2r_stage=int(c["task"].get("sim2real_start_stage",0)) if s2r_curr!="none" else 0
    s2r_stage_u=0;s2r_recent=[];s2r_full_stage=11
    reset=jax.jit(jax.vmap(lambda lane,stage:env.reset_for_training(lane,stage,stagger=True),in_axes=(0,None)))
    if s2r_curr!="none":
        reset_s2r_stagger=jax.jit(jax.vmap(
            lambda lane,stg,k,w,sc,vf,cs,wm,tp,ts:env.reset_for_training(
                lane,stg,stagger=True,key=k,warm_w=w,dr_scale=sc,vff_scale=vf,
                cam_scale=cs,wind_max=wm,toss_prob=tp,toss_scale=ts),
            in_axes=(0,None,0,None,None,None,None,None,None,None)))
        reset_s2r_sync=jax.jit(jax.vmap(
            lambda lane,stg,k,w,sc,vf,cs,wm,tp,ts:env.reset_for_training(
                lane,stg,stagger=False,key=k,warm_w=w,dr_scale=sc,vff_scale=vf,
                cam_scale=cs,wind_max=wm,toss_prob=tp,toss_scale=ts),
            in_axes=(0,None,0,None,None,None,None,None,None,None)))
    stage=0;stage_update=0;update=0;env_steps=0;hold=0;window=[];completed=False;elapsed=0.
    rng=jax.random.PRNGKey(resolved["seed"])
    def reset_lanes(stg,*,stagger_flag=True):
        nonlocal rng
        if s2r_curr!="none":
            spec=s2r_stages[s2r_stage]
            rng,k_all=jax.random.split(rng)
            lane_keys=jax.random.split(k_all,c["n_envs"])
            fn=reset_s2r_stagger if stagger_flag else reset_s2r_sync
            return fn(lanes,jnp.asarray(stg),lane_keys,
                      jnp.asarray(spec["warm_w"],dtype=jnp.float32),
                      jnp.asarray(spec["dr_scale"],dtype=jnp.float32),
                      jnp.asarray(spec.get("vff_scale",1.0),dtype=jnp.float32),
                      jnp.asarray(spec.get("cam_scale",c["task"].get("sim2real_cam_scale",0.0)),dtype=jnp.float32),
                      jnp.asarray(spec.get("wind_max",c["task"].get("sim2real_wind_max_m_s",0.0)),dtype=jnp.float32),
                      jnp.asarray(spec.get("toss_prob",c["task"].get("sim2real_toss_prob",0.0)),dtype=jnp.float32),
                      jnp.asarray(spec.get("toss_scale",c["task"].get("sim2real_toss_scale",0.0)),dtype=jnp.float32))
        return reset(lanes,jnp.asarray(stg))
    rng,key=jax.random.split(rng)
    params=init_params(key,OBS_DIM,ACT_DIM,c["hidden_dim"],critic_obs_dim=CRITIC_DIM,
                       actor_branches=c.get('actor_branches',1))
    std_shape=(2,ACT_DIM) if c.get('actor_std_transform','shared')=='phase' else (ACT_DIM,)
    params["log_std"]=jnp.full(std_shape,c["initial_log_std"],dtype=jnp.float32)
    params=initialize_startup_left_exploration(params,c)
    if actor_reference is not None:
        expected = {k: params[k] for k in ('pi', 'log_std')}
        if jax.tree_util.tree_map(np.shape, actor_reference['params']) != jax.tree_util.tree_map(np.shape, expected):
            raise ValueError('Phase policy reference must match the actor and exploration heads')
        run.config.update({'phase_policy_reference': {k: actor_reference[k] for k in ('checkpoint_sha256', 'update')}},
                          allow_val_change=False)
    learner=TrainState(params,adam_init(params))
    state=reset_lanes(stage,stagger_flag=(s2r_curr=="none" or s2r_stages[s2r_stage]["mode"]!="startup"))
    jax.block_until_ready(state)
    trace=directory/"progress.csv"
    store=CheckpointStore(directory/"checkpoints",run_name)
    sampled_params=learner.params;sampled_policy_id="u0";last_rank=None;candidate=None;inflight=None;migration=None
    if saved:
        stage=saved["stage"]
        expected_shapes=jax.tree_util.tree_map(np.shape,learner)
        saved_shapes=jax.tree_util.tree_map(np.shape,saved["learner"])
        if expected_shapes!=saved_shapes:raise ValueError("Migration learner/optimizer structure mismatch")
        learner=jax.device_put(saved["learner"])
        if resolved["resume"]["mode"]=="continue":
            state=jax.device_put(saved["environment"])
            s2r_stage=int(saved.get("s2r_stage",0));s2r_stage_u=int(saved.get("s2r_stage_u",0))
        rng=jax.device_put(saved["rng"]);update=saved["update"];stage_update=saved["stage_update"]
        env_steps=resume_env_steps(saved)
        window=saved["window"];hold=saved["hold"];completed=saved["completed"];elapsed=saved["elapsed"]
        # Best is ranked within the new run; the parent remains an immutable input.
        sampled_params=jax.device_put(saved["sampled_policy_params"]);sampled_policy_id=saved["sampled_policy_id"]
        restore_trace(args.resume_from.with_name("progress.csv"),trace,saved["progress"],update,env_steps=env_steps)
        if resolved["resume"]["mode"]=="warm_start":
            s2r_full_stage=destination_stage
            stage=LAUNCH_STABLE_STAGE if (s2r_curr!="none" and s2r_stages[s2r_stage]["mode"]=="startup") else destination_stage
            prior_reward_scale=saved['training_config'].get('reward_scale',1.)
            reward_scale=c.get('reward_scale',1.)
            learner=learner._replace(params=rescale_value_output(learner.params,prior_reward_scale,reward_scale))
            state=reset_lanes(stage,stagger_flag=(s2r_curr=="none" or s2r_stages[s2r_stage]["mode"]!="startup"))
            jax.block_until_ready(state)
            stage_update=0;window=[];hold=0;completed=False
            sampled_params=learner.params;sampled_policy_id=f"u{update}"
            source_stage_name=saved["training_config"]["curriculum"]["stage_names"][saved["stage"]]
            learner,restarted_std=warm_start_exploration(learner,c,source_stage_name,stage)
            if s2r_curr!="none":
                learner=TrainState(learner.params,adam_init(learner.params))
            sampled_params=learner.params
            migration={"mode":"warm_start","parent_implementation_sha256":saved["implementation_sha256"],
                       "source_stage_index":saved["stage"],
                       "source_stage_name":saved["training_config"]["curriculum"]["stage_names"][saved["stage"]],
                       "destination_stage_index":stage,"destination_stage_name":STAGE_NAMES[stage],
                       "implementation_sha256":implementation,"retained":["learner","rng","global_update","trace_prefix"],
                       "reset":["environment","control","stage_update","window","hold"],
                       "env_steps":env_steps,"sampler_from":{k:saved["training_config"][k] for k in ("n_envs","n_steps","minibatch_size")},
                       "sampler_to":{k:c[k] for k in ("n_envs","n_steps","minibatch_size")},
                       "policy_log_std_projection":[c["min_log_std"],c["max_log_std"]]}
            migration['startup_left_initial_log_std_max']=c.get('startup_left_initial_log_std_max',0.)
            migration['passing_warm_start_log_std']=c.get('passing_warm_start_log_std',0.)
            migration['startup_right_warm_start_log_std']=c.get('startup_right_warm_start_log_std',0.)
            migration['entry_exploration_restart_log_std']=restarted_std
            if restarted_std is not None:
                event("exploration_restarted",update,stage=STAGE_NAMES[stage],log_std=restarted_std,
                      scope=('startup_right' if c.get('startup_exploration_restart_scope','phase')=='right' else 'startup') if c.get('actor_std_transform')=='phase' else 'shared',
                      optimizer_reset=False,mean_value_retained=True)
            migration['reward_units']={'parent_scale':prior_reward_scale,'scale':reward_scale,
                'critic_output_ratio':reward_scale/prior_reward_scale,'optimizer':'retained_with_critic_calibration'}
            if adapter_identity is not None:
                migration['interface_adapter']=adapter_identity
                if adapter_identity['optimizer']=='phase_block_migration':
                    migration['retained']=adapter_identity['retained']
                    migration['reset']+=adapter_identity['reset']
                    migration['initialized']=adapter_identity['initialized']
                elif adapter_identity['optimizer']!='retained':
                    migration['retained']=['sampled_policy_params','rng','global_update','trace_prefix']
                    migration['reset'].append('optimizer')
            migration['gate_rule_version_from']=saved.get('gate_rule_version',2)
            migration['gate_rule_version_to']=GATE_RULE_VERSION
            if actor_reference is not None:
                migration['phase_policy_reference'] = {k: actor_reference[k] for k in ('checkpoint_sha256', 'update')}
            run.config.update({"migration":migration},allow_val_change=False)
        event("resumed",update,stage=STAGE_NAMES[stage],completed=completed,mode=resolved["resume"]["mode"])

    calibration_updates=c.get('critic_warmup_updates',0)
    calibration_origin=critic_calibration_origin(saved,resolved['resume']['mode'] if saved else 'none',
                                                 update,calibration_updates)
    if calibration_updates and update-calibration_origin<calibration_updates:
        event('critic_calibration_started',update,stage=STAGE_NAMES[stage],updates=calibration_updates,
              actor_weights_and_adam_retained=True)

    def payload():
        safe_learner,safe_state,safe_rng=(learner,state,rng) if inflight is None else inflight
        return {"schema":"two-arm-mjx-full-v1","observation_schema":OBSERVATION_SCHEMA,
                'gate_rule_version':GATE_RULE_VERSION,
                "config_sha256":os.environ["PINGPONG_CONFIG_SHA256"],"training_config":c,
                "implementation_sha256":implementation,
                "learner":jax.device_get(safe_learner),"environment":jax.device_get(safe_state),"rng":np.asarray(safe_rng),
                "update":update,"env_steps":env_steps,"stage":stage,"stage_update":stage_update,"window":window,"hold":hold,
                "completed":completed,"elapsed":elapsed,"progress":trace_identity(trace),
                "sampled_policy_params":jax.device_get(sampled_params),"sampled_policy_id":sampled_policy_id,
                "ranking_evidence":candidate,
                "migration":migration,
                "actor_loss_reference":actor_reference,
                "critic_calibration_origin_update":calibration_origin,
                "best_rank":store.best_rank,"wandb_path":run.path,
                **({"s2r_stage":s2r_stage,"s2r_stage_u":s2r_stage_u} if s2r_curr!="none" else {})}
    def save(*,rank=None,latest=True,prune=False):
        path=store.save(payload(),latest=latest,rank=rank,prune=prune)
        if path:event("checkpoint",update,file=path.name,
            latest=store.registry['roles'].get('latest')==path.stem,
            best=store.registry['roles'].get('best')==path.stem)
    def process_state(status):
        write_json(directory/"state.json",{"status":status,"converged":completed,"global_update":update,
                   "env_steps":env_steps,"stage":STAGE_NAMES[stage],"hold":hold,"hold_target":c["curriculum"]["hold_updates"],
                   "migration":migration,"wandb_path":run.path,"wandb_url":run.url})
    mean_transform=actor_mean_transform(c)
    std_transform=actor_log_std_transform(c)
    replay = None
    if c.get('startup_reference_replay_kl_coef', 0.) > 0:
        replay = actor_reference.get('startup_replay')
        if replay is None:
            if exact:
                raise ValueError('Exact continuation requires the saved startup reference replay')
            event('collect_startup_reference', update, reference_update=actor_reference['update'])
            replay_std_settings = c if c.get('startup_reference_replay_mode','rest_left')=='native' else dict(c, actor_startup_right_std_scale=1.)
            base_std_transform = actor_log_std_transform(replay_std_settings)
            replay = collect_startup_reference_replay(env,c,jax.device_put(actor_reference['params']),
                                                       mean_transform,base_std_transform,resolved['seed'])
            actor_reference = {**actor_reference, 'startup_replay': replay}
            actor_reference['startup_replay_mode'] = c.get('startup_reference_replay_mode','rest_left')
            actor_reference['startup_replay_stage'] = c.get('startup_reference_replay_stage','launch_300s')
        if actor_reference.get('startup_replay_stage','launch_300s')!=c.get('startup_reference_replay_stage','launch_300s'):
            raise ValueError('Startup replay course differs from its saved successful reference')
        event('startup_reference_ready', update, replay_samples=len(replay[0]))
    passing_replay=None
    if c.get('passing_reference_replay_mean_coef',0.)>0:
        passing_replay=actor_reference.get('passing_replay')
        if passing_replay is None:
            if exact:raise ValueError('Exact continuation requires the saved passing mean reference replay')
            event('collect_passing_reference',update,reference_update=actor_reference['update'])
            passing_replay=collect_passing_reference_replay(env,c,jax.device_put(actor_reference['params']),
                mean_transform,std_transform,resolved['seed'])
            actor_reference={**actor_reference,'passing_replay':passing_replay,
                             'passing_replay_rule':passing_reference_replay_rule(c),
                             'passing_replay_stage':c.get('passing_reference_replay_stage','launch_300s'),
                             'passing_replay_scope':c.get('passing_reference_replay_scope','receiver')}
        if (actor_reference.get('passing_replay_rule')!=passing_reference_replay_rule(c)
                or actor_reference.get('passing_replay_stage','launch_300s')!=c.get('passing_reference_replay_stage','launch_300s')
                or actor_reference.get('passing_replay_scope','receiver')!=c.get('passing_reference_replay_scope','receiver')):
            raise ValueError('Unknown passing mean replay contract')
        event('passing_reference_ready',update,replay_samples=len(passing_replay[0]))
        run.config.update({'passing_reference_replay':{'checkpoint_sha256':actor_reference['checkpoint_sha256'],
            'update':actor_reference['update'],'samples':len(passing_replay[0]),
            'rule':actor_reference['passing_replay_rule'],
            'stage':actor_reference.get('passing_replay_stage','launch_300s'),
            'scope':actor_reference.get('passing_replay_scope','receiver')}},allow_val_change=False)
    launch_replay=None
    if c.get('startup_launch_reference_mean_coef',0.)>0:
        origin=actor_reference.get('startup_launch_reference_origin',{})
        reuse=(origin.get('checkpoint_sha256')==c['startup_launch_reference_sha256']
               and origin.get('scope')=='placed_first_flight_balanced_v2'
               and origin.get('collection_implementation_sha256')==implementation)
        if reuse:launch_replay=actor_reference.get('startup_launch_replay')
        if launch_replay is None:
            if saved is not None and resolved['resume']['mode']=='continue':
                raise ValueError('Exact continuation requires its matching native launch replay')
            if args.startup_launch_reference is None:
                raise ValueError('The native launch reference input was not admitted by the runner')
            from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_startup_launch_reference
            reference,origin=load_startup_launch_reference(args.startup_launch_reference,c)
            event('collect_launch_reference',update,reference_update=origin['update'],scope=origin['scope'])
            launch_replay=collect_startup_reference_replay(env,c,jax.device_put(reference),
                mean_transform,std_transform,resolved['seed'],first_flight=True)
            origin={**origin,'collection_implementation_sha256':implementation,'samples':len(launch_replay[0])}
            actor_reference={**actor_reference,'startup_launch_replay':launch_replay,
                             'startup_launch_reference_origin':origin}
        event('launch_reference_ready',update,reference_update=origin['update'],replay_samples=len(launch_replay[0]))
        run.config.update({'startup_launch_reference':origin},allow_val_change=False)
    parameter_regularizer=reference_parameter_regularizer(c,passing_replay,launch_replay,mean_transform)
    phase_teacher_coef=c.get('startup_phase_teacher_mean_coef',0.)
    state_targets=None
    if phase_teacher_coef>0:
        from pingpong_controller.tasks.two_arm_juggling.checkpoint import prepare_startup_phase_teacher
        actor_reference,teacher=prepare_startup_phase_teacher(args.startup_launch_reference,c,
            actor_reference,exact=resolved['resume']['mode']=='continue',
            base_actor=jax.device_get({key:learner.params[key] for key in ('pi','log_std')}),
            base_identity={'checkpoint_sha256':resolved['resume']['sha256'],'update':update})
        origin=actor_reference['startup_phase_teacher_origin']
        base_origin=actor_reference['startup_phase_base_teacher_origin']
        state_targets=startup_phase_teacher_targets(c,jax.device_put(actor_reference['startup_phase_base_teacher']),
            jax.device_put(teacher),mean_transform)
        event('online_phase_teacher_ready',update,reference_update=origin['update'],
              base_reference_update=base_origin['update'],
              active_stage=('launch_stable_and_first_pass' if c.get('startup_phase_teacher_scope')=='startup_first_pass'
                            else 'launch_stable'))
        run.config.update({'startup_phase_teacher':origin,'startup_phase_base_teacher':base_origin},allow_val_change=False)
    process_state("initializing")
    save()
    likelihood_mask = startup_actor_likelihood_mask if c.get('startup_left_rest_loss_coef',0.)>0 else None
    reference_loss = anchored_actor_loss(c,None if actor_reference is None else jax.device_put(actor_reference['params']),
        mean_transform,std_transform,jax.device_put(replay))
    raw_targets=c.get('startup_executed_action_loss_domain','bounded')=='raw'
    targets=lambda obs,nxt,done,valid:startup_executed_action_targets(obs,nxt,done,valid,raw=raw_targets)
    rollout=make_rollout(env,c,actor_mean_transform=mean_transform,actor_log_std_transform=std_transform,
                         actor_likelihood_mask=likelihood_mask,
                         actor_target_fn=targets if c.get('startup_executed_action_loss_coef',0.)>0 else None,
                         actor_state_target_fn=state_targets)
    optimize=make_update(c,actor_mean_transform=mean_transform,actor_log_std_transform=std_transform,
                         actor_regularizer=actor_regularizer(c,env),actor_likelihood_mask=likelihood_mask,
                         actor_reference_loss=reference_loss,actor_parameter_regularizer=parameter_regularizer,
                         actor_target_coef=phase_teacher_coef or c.get('startup_executed_action_loss_coef',0.),
                         actor_target_use_raw_mean=raw_targets if phase_teacher_coef<=0 else False,
                         actor_parameter_mask=actor_training_parameter_mask(c))
    compiled_rollout=None;compiled_update=None
    compile_s=0.
    try:
        while update<c["max_updates"] and not stopped and not completed:
            if not gate.wait(should_stop=lambda:stopped,on_pause=lambda:save()):break
            if compiled_rollout is None:
                event("compile_start",update,component="rollout")
                start=time.monotonic()
                compiled_rollout=rollout.lower(learner.params,state,rng,jnp.asarray(stage)).compile()
                compile_s+=time.monotonic()-start
                event("compile_done",update,component="rollout",seconds=round(compile_s,3))
                if stopped:break
            start=time.monotonic()
            inflight=(learner,state,rng)
            sampled_params=learner.params;sampled_policy_id=f"u{update}"
            state,rng,batch,totals=compiled_rollout(learner.params,state,rng,jnp.asarray(stage))
            jax.block_until_ready((state,rng,batch,totals))
            sample_s=time.monotonic()-start
            steps=int(jax.device_get(totals["active_steps"]))
            if steps<=0:raise RuntimeError("A learner update requires genuine active transitions")
            # Connectivity failure at this boundary pauses updates too. The full
            # in-flight rollout is not committed as a complete learner update.
            if not gate.wait(should_stop=lambda:stopped,on_pause=lambda:save()):
                learner,state,rng=inflight;inflight=None
                break
            optimizer_values=optimizer_schedule_values(c,stage,stage_update)
            cutoff=c["curriculum"]["precision_after_updates_by_stage"][stage]
            if cutoff>0 and stage_update==cutoff:
                event("optimizer_refined",update,stage=STAGE_NAMES[stage],stage_update=stage_update,
                      learning_rate=optimizer_values[0],std_learning_rate=optimizer_values[0]*optimizer_values[2])
            calibrating=update-calibration_origin<calibration_updates
            if calibration_updates and update-calibration_origin==calibration_updates:
                event('critic_calibration_done',update,stage=STAGE_NAMES[stage])
            if calibrating:
                optimizer_values=[c.get('critic_warmup_learning_rate',c['learning_rate']),0.,0.]
            policy_fraction=startup_policy_loss_fraction(c,stage)
            startup_trainable=startup_branch_trainable(c,stage)
            passing_trainable=passing_branch_trainable(c,stage)
            optimizer_parameters=jnp.asarray([*optimizer_values,float(not calibrating),policy_fraction,float(startup_trainable),float(passing_trainable)])
            if compiled_update is None:
                event("compile_start",update,component="ppo")
                start=time.monotonic();compiled_update=optimize.lower(learner,batch,rng,optimizer_parameters).compile()
                compile_s+=time.monotonic()-start
                event("compile_done",update,component="ppo",total_seconds=round(compile_s,3))
            start=time.monotonic()
            learner,rng,diagnostics=compiled_update(learner,batch,rng,optimizer_parameters)
            jax.block_until_ready((learner,rng,diagnostics))
            batch=None
            update_s=time.monotonic()-start
            stats=jax.device_get(totals);diag=jax.device_get(diagnostics)
            totals=None;diagnostics=None
            if not all(np.all(np.isfinite(v)) for v in (*stats.values(),*diag.values())):
                raise FloatingPointError("Nonfinite rollout/learner diagnostics")
            inflight=None
            update+=1;env_steps+=steps;stage_update+=1;elapsed+=sample_s+update_s
            sampled_stage=stage
            window.append({"update":update,"metrics":{k:np.asarray(v).tolist() for k,v in stats.items()}})
            window=window[-c["curriculum"]["window_updates"][stage]:]
            metrics,complete,passed,rank=window_statistics(window,stage,c)
            total_gates=gate_count(stage,c)
            hold=hold+1 if complete and passed==total_gates else 0
            s2r_tag="";s2r_advance=False
            if s2r_curr!="none":
                s2r_spec=s2r_stages[s2r_stage]
                if not calibrating:
                    s2r_stage_u+=1
                    s2r_recent.append((float(stats["startup_stable_count"]),float(stats["startup_failure_count"]),
                                       float(stats["episodes"]),float(stats["successes"]),
                                       float(stats.get("placed_episodes",0.)),float(stats.get("placed_successes",0.)),
                                       float(stats.get("toss_episodes",0.)),float(stats.get("toss_successes",0.)),
                                       float(stats.get("mocap_episodes",0.)),float(stats.get("mocap_successes",0.)),
                                       float(stats.get("cam_episodes",0.)),float(stats.get("cam_successes",0.))))
                    cap=6 if s2r_spec["mode"]=="startup" else 10
                    if len(s2r_recent)>cap:
                        s2r_recent=s2r_recent[-cap:]
                st_ok=sum(x[0] for x in s2r_recent);st_fail=sum(x[1] for x in s2r_recent);st_n=st_ok+st_fail
                st_rate=st_ok/st_n if st_n>0 else 0.
                ep_n=sum(x[2] for x in s2r_recent);ep_ok=sum(x[3] for x in s2r_recent)
                ep_rate=ep_ok/ep_n if ep_n>0 else 0.
                pl_n=sum(x[4] for x in s2r_recent);pl_ok=sum(x[5] for x in s2r_recent);pl_rate=pl_ok/pl_n if pl_n>0 else ep_rate
                ts_n=sum(x[6] for x in s2r_recent);ts_ok=sum(x[7] for x in s2r_recent);ts_rate=ts_ok/ts_n if ts_n>0 else 0.
                mc_n=sum(x[8] for x in s2r_recent);mc_ok=sum(x[9] for x in s2r_recent);mc_rate=mc_ok/mc_n if mc_n>0 else ep_rate
                cm_n=sum(x[10] for x in s2r_recent);cm_ok=sum(x[11] for x in s2r_recent);cm_rate=cm_ok/cm_n if cm_n>0 else ep_rate
                vff_val=float(s2r_spec.get("vff_scale",1.0))
                cam_val=float(s2r_spec.get("cam_scale",0.0))
                wind_val=float(s2r_spec.get("wind_max",0.0))
                toss_val=float(s2r_spec.get("toss_prob",0.0))
                metrics.update({"s2r/stage_id":s2r_stage,"s2r/stage_update":s2r_stage_u,
                                "s2r/warm_w":s2r_spec["warm_w"],"s2r/dr_scale":s2r_spec["dr_scale"],
                                "s2r/vff_scale":vff_val,"s2r/cam_scale":cam_val,"s2r/wind_max":wind_val,"s2r/toss_prob":toss_val,
                                "s2r/startup_ok_rate":st_rate,"s2r/startup_outcomes":st_n,
                                "s2r/recent_success_rate":ep_rate,"s2r/recent_episodes":ep_n,
                                "s2r/placed_surv":pl_rate,"s2r/toss_surv":ts_rate,
                                "s2r/mocap_surv":mc_rate,"s2r/cam_surv":cm_rate})
                s2r_tag=f" s2r={s2r_spec['name']}(u{s2r_stage_u},dr={s2r_spec['dr_scale']:.2f},cam={cam_val:.2f},w={wind_val:.1f},tp={toss_val:.2f},ep={ep_rate:.3f}/{int(ep_n)},pl={pl_rate:.3f},ts={ts_rate:.3f},mc={mc_rate:.3f},cm={cm_rate:.3f})"
                if calibrating:
                    rank=None
                elif s2r_spec["mode"]=="episode" and s2r_stage_u>=15 and ep_n>=500 and ep_rate>=0.65:
                    # Anti-forgetting ranking: protect placed & mocap alongside toss & camera!
                    q_floor=min(pl_rate,mc_rate,cm_rate,ts_rate) if (toss_val>0 and ts_n>=100) else min(pl_rate,mc_rate,cm_rate)
                    rank=(float(s2r_stage),float(q_floor),float(ep_rate),float(st_rate),*(rank or ()))
                elif s2r_spec["mode"]=="startup" and st_n>=2000 and st_rate>=0.80:
                    rank=(float(s2r_stage),float(st_rate),*(rank or ()))
                else:
                    rank=None
                if not calibrating and s2r_stage<len(s2r_stages)-1:
                    if s2r_spec["mode"]=="startup":
                        s2r_advance=(s2r_stage_u>=s2r_spec["min_u"] and st_n>=s2r_spec["min_n"] and st_rate>=s2r_spec["req_surv"])
                    else:
                        req_pl=float(s2r_spec.get("req_placed",s2r_spec["req_surv"]))
                        req_ts=float(s2r_spec.get("req_toss",0.0))
                        if req_ts>0.0 and toss_val>0.0:
                            s2r_advance=(s2r_stage_u>=s2r_spec["min_u"] and pl_n>=400 and ts_n>=400
                                         and pl_rate>=req_pl and ts_rate>=req_ts and mc_rate>=min(req_pl+0.01,0.98) and cm_rate>=req_ts)
                        else:
                            s2r_advance=(s2r_stage_u>=s2r_spec["min_u"] and ep_n>=s2r_spec["min_n"] and ep_rate>=s2r_spec["req_surv"])
            last_rank=rank
            candidate={"sampled_policy_id":sampled_policy_id,"sampled_stage":stage,
                       "window_start_update":window[0]["update"],"window_end_update":update,
                       "complete":complete,"passed":passed,"total":total_gates,"rank":rank}
            primary_steps=float(stats.get('primary_active_steps',steps))
            metrics['algorithm/reward_scale']=c.get('reward_scale',1.)
            metrics['algorithm/scaled_reward_mean']=float(stats['reward_sum'])/steps*c.get('reward_scale',1.)
            metrics.update({"train/update":update,"train/env_steps":env_steps,"curriculum/stage":stage+1,
                'curriculum/gate_rule_version':GATE_RULE_VERSION,
                "curriculum/stage_name":STAGE_NAMES[stage],
                "curriculum/stage_update":stage_update,"curriculum/hold":hold,"curriculum/hold_target":c["curriculum"]["hold_updates"],
                "time/active_s":elapsed,"time/compilation_s":compile_s,"time/sampling_s":sample_s,"time/ppo_s":update_s,
                "perf/sampling_fps":steps/sample_s,"perf/end_to_end_fps":steps/(sample_s+update_s),
                "perf/active_env_step_fraction":steps/(c["n_envs"]*c["n_steps"]),
                "perf/host_peak_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                "train/sampled_policy_id":sampled_policy_id,"task/reward_mean":float(stats["reward_sum"])/steps,
                "task/handoffs":float(stats["handoffs"]),"task/self_hits":float(stats["self_hits"]),
                "task/clearance_min_m":float(stats["clearance_min"]),
                "task/self_clearance_min_m":float(stats["self_clearance_min"]),
                "task/projection_cost_mean":float(stats["projection_sum"])/steps})
            metrics['train/primary_env_steps_this_update']=primary_steps
            if 'primary_reward_sum' in stats:
                metrics['task/primary_reward_mean']=float(stats['primary_reward_sum'])/max(primary_steps,1.)
                metrics['task/projection_cost_mean']=float(stats['projection_sum'])/max(primary_steps,1.)
            metrics.update(rehearsal_statistics(stats,stage,c))
            std_log=effective_log_std(learner.params['log_std'],c['min_log_std'],c['max_log_std'])
            if std_transform is not None:
                std_log=std_transform(std_log,jnp.zeros((2,OBS_DIM)).at[1,-1].set(1.))
            std=np.exp(np.asarray(std_log))
            metrics["algorithm/action_std_mean"]=float(np.mean(std));metrics["algorithm/action_std_max"]=float(np.max(std))
            if std.ndim==2:
                metrics['algorithm/startup_action_std_mean']=float(np.mean(std[0]))
                metrics['algorithm/passing_action_std_mean']=float(np.mean(std[1]))
                for i,phase in enumerate(('startup','passing')):
                    metrics[f'algorithm/{phase}_receiver_action_std_mean']=float(np.mean(std[i,:7]))
                    metrics[f'algorithm/{phase}_idle_action_std_mean']=float(np.mean(std[i,7:]))
            metrics["algorithm/action_clip_fraction"]=float(stats["action_clip_fraction"])
            for k,v in diag.items():metrics["algorithm/"+k]=float(v)
            metrics['algorithm/value_loss_raw_units']=float(diag['value_loss'])/c.get('reward_scale',1.)**2
            metrics.update({"algorithm/learning_rate":optimizer_values[0],"algorithm/entropy_coefficient":optimizer_values[1],
                            "algorithm/startup_policy_loss_fraction":policy_fraction,
                            "algorithm/startup_branch_trainable":int(startup_trainable and not calibrating),
                            "algorithm/passing_branch_trainable":int(passing_trainable and not calibrating),
                            "algorithm/std_learning_rate":0. if calibrating else optimizer_values[0]*optimizer_values[2],
                            "algorithm/actor_learning_rate":0. if calibrating else optimizer_values[0],
                            "algorithm/critic_learning_rate":optimizer_values[0],
                            "algorithm/critic_calibration_active":int(calibrating),
                            "algorithm/critic_calibration_remaining_updates":max(0,calibration_updates-(update-calibration_origin))})
            for k in ("reward_main","reward_cost","reward_shaping","reward_handoff","reward_self","reward_self_sustain","reward_self_center","reward_self_precision_height","reward_self_height","reward_self_preparation_success","reward_self_preparation_launch_quality","reward_startup_stable_transition","reward_height","reward_launch","reward_flight_guidance","reward_receiving_guidance","reward_self_receiving_guidance","reward_velocity_guidance","reward_departure_height_guidance","reward_departure_landing_guidance","reward_departure_center_guidance","reward_first_pass_height_error","reward_startup_left_command_cost","reward_idle_readiness_cost","reward_startup_left_motion_cost","reward_startup_left_quiet","reward_startup_left_reference_cost","reward_passing_outward_tilt_cost","reward_wrist_midline_approach_cost","reward_startup_progress"):
                metrics["task/"+k]=float(stats[k])/max(primary_steps,1.)
            metrics['task/reward_waiting_racket_motion_cost']=float(stats['reward_waiting_racket_motion_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_quiet_contact']=float(stats['reward_passing_quiet_contact'])/max(primary_steps,1.)
            metrics['task/reward_waiting_racket_pose_cost']=float(stats['reward_waiting_racket_pose_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_impact_hold_cost']=float(stats['reward_passing_impact_hold_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_receiver_normal_hold_cost']=float(stats['reward_passing_receiver_normal_hold_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_reference_hold_cost']=float(stats['reward_passing_reference_hold_cost'])/max(primary_steps,1.)
            metrics['task/reward_startup_reference_xy_cost']=float(stats['reward_startup_reference_xy_cost'])/max(primary_steps,1.)
            metrics['task/reward_startup_reference_z_cost']=float(stats['reward_startup_reference_z_cost'])/max(primary_steps,1.)
            metrics['task/reward_startup_height_barrier_cost']=float(stats['reward_startup_height_barrier_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_height_margin_cost']=float(stats['reward_passing_height_margin_cost'])/max(primary_steps,1.)
            metrics['task/reward_self_clearance_cost']=float(stats['reward_self_clearance_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_inward_y_cost']=float(stats['reward_passing_inward_y_cost'])/max(primary_steps,1.)
            metrics['task/reward_height_floor_withheld']=float(stats['reward_height_floor_withheld'])/max(primary_steps,1.)
            for i,(direction,count) in enumerate(zip(('right_to_left','left_to_right'),stats['height_floor_rejected_handoffs'])):
                metrics['task/height_floor_rejected_handoffs/'+direction]=float(count)
                if c['reward'].get('handoff_apex_floor_enabled',False) and stats['apex_count'][i]>0:
                    metrics['task/apex_below_min_fraction/'+direction]=float(count/stats['apex_count'][i])
            for term in ('reward_startup_prelaunch_request_cost','reward_startup_preparation',
                         'reward_startup_impulse','reward_startup_first_departure','reward_startup_launch_velocity',
                         'reward_startup_early_racket_xy_cost','reward_startup_early_ball_xy_cost'):
                metrics['task/'+term]=float(stats[term])/max(primary_steps,1.)
            stable_credit=float(stats['reward_self_preparation_success'])+float(stats['reward_startup_stable_transition'])
            precision_discount=c['reward']['self_preparation_success_bonus']*float(stats['startup_stable_count'])-stable_credit
            metrics['task/startup/preparation_precision_discount_per_step']=max(0.,precision_discount)/max(primary_steps,1.)
            metrics['task/reward_startup_right_stability_cost']=float(stats['reward_startup_right_stability_cost'])/max(primary_steps,1.)
            for term in ('reward_startup_right_angular_cost','reward_startup_right_flatness_cost',
                         'reward_startup_right_horizontal_cost','reward_passing_ball_spin_cost','reward_startup_ball_spin_cost'):
                metrics['task/'+term]=float(stats[term])/max(primary_steps,1.)
            metrics['task/reward_self_contact_center_excess']=float(stats['reward_self_contact_center_excess'])/max(primary_steps,1.)
            metrics['task/reward_self_apex_event']=float(stats['reward_self_apex_event'])/max(primary_steps,1.)
            metrics['task/reward_passing_apex_margin_cost']=float(stats['reward_passing_apex_margin_cost'])/max(primary_steps,1.)
            metrics['task/reward_startup_xy_anchor_cost']=float(stats['reward_startup_xy_anchor_cost'])/max(primary_steps,1.)
            metrics['task/reward_passing_cycle_stability_cost']=float(stats['reward_passing_cycle_stability_cost'])/max(primary_steps,1.)
            for term in ('reward_passing_cycle_xy_cost','reward_passing_cycle_angular_cost'):
                metrics['task/'+term]=float(stats[term])/max(primary_steps,1.)
            metrics['task/reward_passing_cycle_baseline']=float(stats['reward_passing_cycle_baseline'])/max(primary_steps,1.)
            metrics['task/reward_passing_joint_readiness_cost']=float(stats['reward_passing_joint_readiness_cost'])/max(primary_steps,1.)
            metrics['task/reward_first_pass_trajectory']=float(stats['reward_first_pass_trajectory'])/max(primary_steps,1.)
            metrics['task/reward_first_handoff_center']=float(stats['reward_first_handoff_center'])/max(primary_steps,1.)
            metrics['task/reward_self_departure_lateral_error']=float(stats['reward_self_departure_lateral_error'])/max(primary_steps,1.)
            metrics['task/reward_self_departure_height_error']=float(stats['reward_self_departure_height_error'])/max(primary_steps,1.)
            for term in ('reward_self_departure_height_guidance','reward_self_departure_landing_guidance',
                         'reward_self_departure_center_guidance'):
                metrics['task/'+term]=float(stats[term])/max(primary_steps,1.)
            metrics['task/reward_self_interception_error']=float(stats['reward_self_interception_error'])/max(primary_steps,1.)
            metrics['task/reward_first_pass_interception_error']=float(stats['reward_first_pass_interception_error'])/max(primary_steps,1.)
            metrics['task/reward_first_left_interception_x_error']=float(stats['reward_first_left_interception_x_error'])/max(primary_steps,1.)
            metrics['task/reward_bootstrap_return_xy_error']=float(stats['reward_bootstrap_return_xy_error'])/max(primary_steps,1.)
            metrics['task/reward_bootstrap_return_progress']=float(stats['reward_bootstrap_return_progress'])/max(primary_steps,1.)
            metrics['task/reward_bootstrap_second_return_progress']=float(stats['reward_bootstrap_second_return_progress'])/max(primary_steps,1.)
            second_return_count=float(stats['second_right_return_y_prediction_count'])
            if second_return_count:
                metrics['task/second_right_return/predicted_y_error_mean_m']=float(stats['second_right_return_y_prediction_sum'])/second_return_count
                metrics['task/second_right_return/inward_fraction']=float(stats['second_right_return_y_inward_count'])/second_return_count
            metrics['task/reward_bootstrap_departure_spin_cost']=float(stats['reward_bootstrap_departure_spin_cost'])/max(primary_steps,1.)
            metrics['task/reward_bootstrap_handoff_progress']=float(stats['reward_bootstrap_handoff_progress'])/max(primary_steps,1.)
            metrics.update(motion_statistics(stats))
            for i,value in enumerate(stats["failure_counts"]):metrics[f"task/failures/{i}"]=float(value)
            try:
                gpu=subprocess.run(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits","-i",os.environ["CUDA_VISIBLE_DEVICES"]],capture_output=True,text=True,timeout=3)
                memory,util=map(float,gpu.stdout.strip().split(","))
                metrics["perf/gpu_memory_used_mb"]=memory;metrics["perf/gpu_utilization_percent"]=util
            except (OSError,ValueError,subprocess.TimeoutExpired):pass
            allocator_stats=jax.devices()[0].memory_stats() or {}
            if "peak_bytes_in_use" in allocator_stats:
                metrics["perf/gpu_allocator_peak_mib"]=float(allocator_stats["peak_bytes_in_use"])/(1024**2)
            row={"schema_version":1,"update":update,"env_steps":env_steps,"stage":STAGE_NAMES[stage],
                 "stage_update":stage_update,"sampled_policy_id":sampled_policy_id,"window_start_update":window[0]["update"],
                 "window_end_update":update,"window_complete":int(complete),"convergence/gate_rule_version":GATE_RULE_VERSION,
                 "convergence/base_stage_converged":int(complete and passed==total_gates),"gates/passed":passed,
                 "gates/total":total_gates,"hold":hold,"hold_target":c["curriculum"]["hold_updates"]}
            append_trace(trace,row)
            run.log(metrics)
            rate=metrics.get("task/episode_success_rate")
            def gate_value(name,scale=1.):
                value=metrics.get("gates/"+name+"/value")
                return "n/a" if value is None else f"{float(value)*scale:.4f}"
            quality_text=(f"apex_rl_m={gate_value('right_to_left_apex_mean')} apex_lr_m={gate_value('left_to_right_apex_mean')} "
                          f"band_rl={gate_value('right_to_left_apex_band_fraction')} band_lr={gate_value('left_to_right_apex_band_fraction')} "
                          f"center_r_mm={gate_value('right_eccentricity_mean',1000.)} center_l_mm={gate_value('left_eccentricity_mean',1000.)} "
                          f"self_apex_m={metrics.get('task/right_self/apex_mean_m','n/a')} self_band={metrics.get('task/right_self/apex_band_fraction','n/a')}")
            print(f"[train] event=update run={run_name} update={update} env_steps={env_steps} stage={STAGE_NAMES[stage]} stage_update={stage_update} gates={passed}/{total_gates} hold={hold}/{c['curriculum']['hold_updates']} elapsed_s={elapsed:.2f} fps={steps/sample_s:.0f} success={'n/a' if rate is None else f'{rate:.4f}'} handoffs={float(stats['handoffs']):.0f} self_hits={float(stats['self_hits']):.0f} clearance_m={float(stats['clearance_min']):.4f} self_clr_m={float(stats['self_clearance_min']):.4f} {quality_text}{s2r_tag}",flush=True)
            advance=(hold>=c["curriculum"]["hold_updates"]) if s2r_curr=="none" else False
            if s2r_advance:
                prev_mode=s2r_stages[s2r_stage]["mode"]
                s2r_stage+=1;s2r_stage_u=0;s2r_recent=[];window=[];hold=0
                nxt_spec=s2r_stages[s2r_stage]
                if prev_mode=="startup" and nxt_spec["mode"]=="episode":
                    stage=s2r_full_stage;stage_update=0
                    learner=TrainState(learner.params,adam_init(learner.params))
                    if calibration_updates:
                        calibration_origin=update
                        event("critic_calibration_started",update,stage=STAGE_NAMES[stage],updates=calibration_updates,
                              actor_weights_and_adam_retained=True)
                    state=reset_lanes(stage,stagger_flag=(s2r_curr=="none" or s2r_stages[s2r_stage]["mode"]!="startup"))
                elif prev_mode=="episode" and nxt_spec["mode"]=="episode":
                    # Smoothly update DR targets in-place so active passing lanes finish naturally
                    # and reset into the new DR level without a synchronized phase=0 blackout.
                    state=state._replace(
                        dr_warm_w=jnp.full_like(state.dr_warm_w,nxt_spec["warm_w"]),
                        dr_scale=jnp.full_like(state.dr_scale,nxt_spec["dr_scale"]),
                        dr_vff_scale=jnp.full_like(state.dr_vff_scale,nxt_spec.get("vff_scale",1.0)),
                        dr_cam_scale=jnp.full_like(state.dr_cam_scale,nxt_spec.get("cam_scale",0.0)),
                        dr_wind_max=jnp.full_like(state.dr_wind_max,nxt_spec.get("wind_max",0.0)),
                        dr_toss_prob=jnp.full_like(state.dr_toss_prob,nxt_spec.get("toss_prob",0.0)),
                        dr_toss_scale=jnp.full_like(state.dr_toss_scale,nxt_spec.get("toss_scale",0.0)),
                    )
                else:
                    state=reset_lanes(stage,stagger_flag=False)
                jax.block_until_ready(state)
                event("s2r_stage_advanced",update,s2r_stage=nxt_spec["name"],stage=STAGE_NAMES[stage],warm_w=nxt_spec["warm_w"],dr_scale=nxt_spec["dr_scale"],vff_scale=nxt_spec.get("vff_scale",1.0))
            elif s2r_curr!="none" and calibrating and calibration_updates and update-calibration_origin==calibration_updates:
                s2r_recent=[]
                state=reset_lanes(stage,stagger_flag=(s2r_curr=="none" or s2r_stages[s2r_stage]["mode"]!="startup"))
                jax.block_until_ready(state)
            if advance:
                if stage==len(STAGE_NAMES)-1:
                    completed=True
                    event("converged",update,stage=STAGE_NAMES[stage])
                else:
                    stage+=1;stage_update=0;hold=0;window=[]
                    if c.get('critic_warmup_on_stage_change',False):calibration_origin=update
                    state=reset_lanes(stage);jax.block_until_ready(state)
                    restarted_std=exploration_restart_log_std(c,stage)
                    if restarted_std is not None:
                        learner=learner._replace(params=restart_task_exploration(learner.params,restarted_std,c))
                        event("exploration_restarted",update,stage=STAGE_NAMES[stage],log_std=restarted_std,
                              scope=('startup_right' if c.get('startup_exploration_restart_scope','phase')=='right' else 'startup') if c.get('actor_std_transform')=='phase' else 'shared',
                              optimizer_reset=False,mean_value_retained=True)
                    event("stage_advanced",update,stage=STAGE_NAMES[stage])
                    if calibration_updates and c.get('critic_warmup_on_stage_change',False):
                        event('critic_calibration_started',update,stage=STAGE_NAMES[stage],updates=calibration_updates,
                              actor_weights_and_adam_retained=True)
            # Ranking uses the sampled stage/policy, even if next stage has reset.
            latest=completed or stopped or update%resolved["checkpoints"]["save_latest_every_updates"]==0
            save(rank=rank,latest=latest,prune=update%resolved["checkpoints"]["cleanup_every_updates"]==0)
            process_state("converged_pending_sync" if completed else "training")
        save(rank=last_rank,latest=True,prune=True)
        reason="converged" if completed else "interrupted" if stopped else "budget_exhausted"
        event("stopped",update,reason=reason)
        process_state(reason+"_pending_sync")
        finish_online_wandb(run)
        process_state(reason)
    except BaseException:
        # The last registered valid checkpoint is retained on numerical failure.
        process_state("failed_pending_sync")
        try:
            save(latest=True)
        except Exception:
            pass
        try:
            finish_online_wandb(run)
        except Exception:
            pass
        raise


def main():
    import faulthandler
    faulthandler.enable()
    try:
        execute()
    except BaseException:
        import sys
        wandb=sys.modules.get("wandb")
        if wandb is not None and wandb.run is not None:
            from pingpong_controller.training.telemetry import finish_online_wandb
            try:finish_online_wandb(wandb.run)
            except Exception:pass
        raise


if __name__=="__main__":main()
