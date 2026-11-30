from __future__ import annotations


import numpy as np
import pytest
from pingpong_controller.tasks.two_arm_juggling.spec import BRIDGE_STAGE, FINAL_STAGE, CRITIC_DIM


def test_conditional_actor_preserves_phase_functions_and_isolates_gradients():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,apply_mlp,policy_mean
    p=init_params(jax.random.PRNGKey(87),3,2,4,critic_obs_dim=5,actor_branches=2)
    obs=jnp.array([[.2,-.1,0.],[-.3,.4,1.]])
    expected=jnp.stack([apply_mlp(jax.tree_util.tree_map(lambda a:a[i],p['pi']),obs[i]) for i in range(2)])
    np.testing.assert_allclose(policy_mean(p,obs),expected,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(policy_mean(p,obs[0]),expected[0],rtol=1e-6,atol=1e-7)
    for phase in (0,1):
        g=jax.grad(lambda pi:policy_mean(dict(p,pi=pi),obs[phase]).sum())(p['pi'])
        leaves=jax.tree_util.tree_leaves(g)
        assert sum(float(jnp.sum(jnp.abs(x[phase]))) for x in leaves)>0
        for leaf in leaves:np.testing.assert_array_equal(leaf[1-phase],0.)
    assert p['v']['l1']['w'].shape==(5,4)
    # The shared PPO optimizer must accept the extra parameter axis. With
    # zero initial momentum, a phase-0 minibatch leaves phase 1 exact.
    from pingpong_controller.algorithms.ppo import adam_init,normal_logprob
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState,PpoBatch
    samples=jnp.repeat(obs[:1],4,axis=0);means=policy_mean(p,samples);actions=means+.1
    batch=PpoBatch(samples,jnp.zeros((4,5)),actions,normal_logprob(actions,means,p['log_std']),
        jnp.ones(4),jnp.ones(4),jnp.zeros(4),jnp.ones(4,bool))
    config=dict(n_envs=2,n_steps=2,minibatch_size=4,update_epochs=1,clip_range=.12,vf_coef=.05,
        min_log_std=-8.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    updated,_,diagnostics=make_update(config)(TrainState(p,adam_init(p)),batch,jax.random.PRNGKey(88),
        jnp.array([.001,0.,1.,1.]))
    for layer in p['pi']:
        for key in ('w','b'):
            np.testing.assert_array_equal(updated.params['pi'][layer][key][1],p['pi'][layer][key][1])
    assert not np.array_equal(updated.params['pi']['out']['b'][0],p['pi']['out']['b'][0])
    assert all(np.all(np.isfinite(x)) for x in diagnostics.values())


def test_phase_actor_migration_preserves_both_skills_and_optimizer_blocks(tmp_path):
    import pickle
    from pathlib import Path
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.training.artifacts import sha256
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_mean
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.spec import OBSERVATION_SCHEMA
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_phase_actor_warm_start
    c=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    def checkpoint(seed,startup_std,passing_std):
        p=init_params(jax.random.PRNGKey(seed),114,14,256,critic_obs_dim=CRITIC_DIM)
        p['log_std']=jnp.stack((jnp.full(14,startup_std),jnp.full(14,passing_std)))
        opt=adam_init(p)._replace(m=jax.tree_util.tree_map(lambda a:jnp.full_like(a,.2),p),
            v=jax.tree_util.tree_map(lambda a:jnp.full_like(a,.3+seed*.01),p),t=jnp.array(123))
        return {'schema':'two-arm-mjx-full-v1','observation_schema':OBSERVATION_SCHEMA,
            'training_config':c,'learner':jax.device_get(TrainState(p,opt)),'update':40+seed,
            'stage':9,'rng':np.array([7,8],np.uint32),'progress':{'bytes':17,'sha256':'trace'},
            'sampled_policy_params':jax.device_get(p)}
    base=checkpoint(11,-2.,-4.);teacher=checkpoint(12,-3.,-5.)
    parent_path=tmp_path/'parent.pkl';parent_path.write_bytes(pickle.dumps(base))
    teacher_path=tmp_path/'startup.pkl';teacher_path.write_bytes(pickle.dumps(teacher))
    settings=dict(c,actor_branches=2,startup_launch_reference_sha256=sha256(teacher_path))
    migrated,identity=load_phase_actor_warm_start(parent_path,settings,teacher_path)
    p=migrated['learner'].params;opt=migrated['learner'].opt
    for layer in p['pi']:
        for key in ('w','b'):
            np.testing.assert_array_equal(p['pi'][layer][key][0],teacher['learner'].params['pi'][layer][key])
            np.testing.assert_array_equal(p['pi'][layer][key][1],base['learner'].params['pi'][layer][key])
            np.testing.assert_array_equal(opt.m['pi'][layer][key],0.)
            np.testing.assert_array_equal(opt.v['pi'][layer][key][0],teacher['learner'].opt.v['pi'][layer][key])
            np.testing.assert_array_equal(opt.v['pi'][layer][key][1],base['learner'].opt.v['pi'][layer][key])
    for a,b in zip(jax.tree_util.tree_leaves(p['v']),jax.tree_util.tree_leaves(base['learner'].params['v'])):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(jax.tree_util.tree_leaves(opt.m['v']),jax.tree_util.tree_leaves(base['learner'].opt.m['v'])):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(p['log_std'][0],teacher['learner'].params['log_std'][0])
    np.testing.assert_array_equal(p['log_std'][1],base['learner'].params['log_std'][1])
    np.testing.assert_array_equal(opt.m['log_std'][0],0.)
    np.testing.assert_array_equal(opt.m['log_std'][1],base['learner'].opt.m['log_std'][1])
    assert int(opt.t)==int(base['learner'].opt.t)
    assert migrated['progress']==base['progress'] and migrated['update']==base['update']
    np.testing.assert_array_equal(migrated['rng'],base['rng'])
    assert identity['startup_reference']['checkpoint_sha256']==sha256(teacher_path)
    assert identity['parent_checkpoint_sha256']==sha256(parent_path)
    obs=jnp.zeros((2,114)).at[1,-1].set(1.)
    np.testing.assert_allclose(policy_mean(p,obs)[0],policy_mean(teacher['learner'].params,obs[0]),atol=1e-6)
    np.testing.assert_allclose(policy_mean(p,obs)[1],policy_mean(base['learner'].params,obs[1]),atol=1e-6)
    assert sha256(parent_path)==identity['parent_checkpoint_sha256']
    with pytest.raises(ValueError,match='admitted startup'):
        load_phase_actor_warm_start(parent_path,settings,None)


def test_startup_branch_training_freeze_preserves_parameters_and_nonzero_adam_moments():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_value,normal_logprob
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState,PpoBatch
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_training_parameter_mask
    from pingpong_controller.tasks.two_arm_juggling.spec import startup_branch_trainable
    settings=dict(freeze_startup_branch_in_bridge=True)
    assert not startup_branch_trainable(settings,BRIDGE_STAGE)
    assert startup_branch_trainable(settings,BRIDGE_STAGE+1)
    assert startup_branch_trainable({},BRIDGE_STAGE)
    assert actor_training_parameter_mask({}) is None
    p=init_params(jax.random.PRNGKey(89),3,2,4,critic_obs_dim=5,actor_branches=2)
    p['log_std']=jnp.stack((p['log_std'],p['log_std']))
    std=lambda values,obs:jnp.where(obs[...,-1:]<.5,values[0],values[1])
    obs=jnp.array([[.2,-.1,0.],[.4,.2,0.],[-.3,.4,1.],[-.1,-.4,1.]])
    critic=jnp.full((4,5),.2)
    mean,value=policy_value(p,obs,critic);action=mean+.1
    batch=PpoBatch(obs,critic,action,normal_logprob(action,mean,std(p['log_std'],obs)),
        jnp.ones(4),value+2.,value,jnp.ones(4,bool))
    opt=adam_init(p)._replace(m=jax.tree_util.tree_map(lambda a:jnp.full_like(a,.2),p),
        v=jax.tree_util.tree_map(lambda a:jnp.full_like(a,.3),p),t=jnp.array(4))
    learner=TrainState(p,opt)
    config=dict(n_envs=4,n_steps=1,minibatch_size=4,update_epochs=2,clip_range=.12,vf_coef=.05,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-8)
    update=make_update(config,actor_log_std_transform=std,
        actor_parameter_mask=actor_training_parameter_mask(settings))
    frozen,_,stats=update(learner,batch,jax.random.PRNGKey(90),jnp.array([.001,0.,1.,1.,0.,0.]))
    for before,after in ((p,frozen.params),(opt.m,frozen.opt.m),(opt.v,frozen.opt.v)):
        for key in ('pi','log_std'):
            for a,b in zip(jax.tree_util.tree_leaves(before[key]),jax.tree_util.tree_leaves(after[key])):
                np.testing.assert_array_equal(a[0],b[0])
        assert any(np.any(np.asarray(a)[1]!=np.asarray(b)[1]) for a,b in zip(
            jax.tree_util.tree_leaves(before['pi']),jax.tree_util.tree_leaves(after['pi'])))
    assert int(frozen.opt.t)==6
    assert not np.array_equal(frozen.params['log_std'][1],p['log_std'][1])
    assert not np.array_equal(frozen.params['v']['out']['b'],p['v']['out']['b'])
    assert all(np.all(np.isfinite(x)) for x in stats.values())
    # A later task can explicitly release the startup branch, without a new
    # compiled optimizer or any execution-time action mask.
    released,_,_=update(learner,batch,jax.random.PRNGKey(90),jnp.array([.001,0.,1.,1.,0.,1.]))
    assert not np.array_equal(released.params['pi']['out']['b'][0],p['pi']['out']['b'][0])
    assert not np.array_equal(released.params['log_std'][0],p['log_std'][0])
    calibrated,_,_=update(learner,batch,jax.random.PRNGKey(90),jnp.array([.001,0.,1.,0.,0.,1.]))
    for before,after in ((p,calibrated.params),(opt.m,calibrated.opt.m),(opt.v,calibrated.opt.v)):
        for key in ('pi','log_std'):
            for a,b in zip(jax.tree_util.tree_leaves(before[key]),jax.tree_util.tree_leaves(after[key])):
                np.testing.assert_array_equal(a,b)
    assert not np.array_equal(calibrated.params['v']['out']['b'],p['v']['out']['b'])


def test_restore_startup_reference_preserves_passing_critic_counter_and_causal_inputs(tmp_path):
    import copy,pickle
    from pathlib import Path
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.training.artifacts import sha256
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_mean
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.spec import OBSERVATION_SCHEMA
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_startup_reference_warm_start
    c=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    c=dict(c,actor_branches=2,actor_std_transform='phase',startup_restore_reference_sha256='ab'*32)
    p=init_params(jax.random.PRNGKey(91),114,14,256,critic_obs_dim=CRITIC_DIM,actor_branches=2)
    p['log_std']=jnp.full((2,14),-3.)
    reference=init_params(jax.random.PRNGKey(92),114,14,256,critic_obs_dim=CRITIC_DIM,actor_branches=2)
    reference={key:reference[key] for key in ('pi','log_std')};reference['log_std']=jnp.full((2,14),-4.)
    opt=adam_init(p)._replace(m=jax.tree_util.tree_map(lambda a:jnp.full_like(a,.2),p),
        v=jax.tree_util.tree_map(lambda a:jnp.full_like(a,.3),p),t=jnp.array(123))
    source={'schema':'two-arm-mjx-full-v1','observation_schema':OBSERVATION_SCHEMA,
        'training_config':c,'learner':jax.device_get(TrainState(p,opt)),'update':17,'stage':BRIDGE_STAGE,
        'rng':np.array([7,8],np.uint32),'progress':{'bytes':17,'sha256':'trace'},
        'sampled_policy_params':jax.device_get(p),'environment':('old physics',),
        'actor_loss_reference':{'params':jax.device_get(reference),'checkpoint_sha256':'ab'*32,'update':10}}
    path=tmp_path/'source.pkl';path.write_bytes(pickle.dumps(source));original_sha=sha256(path)
    got,identity=load_startup_reference_warm_start(path,c)
    new=got['learner'];old=source['learner']
    for layer in p['pi']:
        for key in ('w','b'):
            np.testing.assert_array_equal(new.params['pi'][layer][key][0],reference['pi'][layer][key][0])
            np.testing.assert_array_equal(new.params['pi'][layer][key][1],p['pi'][layer][key][1])
            np.testing.assert_array_equal(new.opt.m['pi'][layer][key][0],0.)
            np.testing.assert_array_equal(new.opt.m['pi'][layer][key][1],opt.m['pi'][layer][key][1])
    np.testing.assert_array_equal(new.params['log_std'][0],reference['log_std'][0])
    np.testing.assert_array_equal(new.params['log_std'][1],p['log_std'][1])
    np.testing.assert_array_equal(new.opt.m['log_std'][0],0.)
    np.testing.assert_array_equal(new.opt.m['log_std'][1],opt.m['log_std'][1])
    for a,b in zip(jax.tree_util.tree_leaves(new.opt.v),jax.tree_util.tree_leaves(old.opt.v)):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(jax.tree_util.tree_leaves(new.params['v']),jax.tree_util.tree_leaves(old.params['v'])):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(jax.tree_util.tree_leaves(new.opt.m['v']),jax.tree_util.tree_leaves(old.opt.m['v'])):
        np.testing.assert_array_equal(a,b)
    assert int(new.opt.t)==123 and got['progress']==source['progress'] and got['update']==17
    np.testing.assert_array_equal(got['rng'],source['rng'])
    assert got['actor_loss_reference'] is not None and got['environment'] is None
    assert identity['startup_reference_update']==10 and identity['parent_checkpoint_sha256']==original_sha
    assert sha256(path)==original_sha
    obs=jnp.zeros((4,114)).at[2:,-1].set(1.)
    np.testing.assert_array_equal(policy_mean(new.params,obs)[:2],policy_mean(reference,obs)[:2])
    np.testing.assert_array_equal(policy_mean(new.params,obs)[2:],policy_mean(p,obs)[2:])
    with pytest.raises(ValueError,match='SHA-256'):
        load_startup_reference_warm_start(path,dict(c,startup_restore_reference_sha256='cd'*32))
    changed=copy.deepcopy(c);changed['task']['observation_age_scale_s']*=2
    with pytest.raises(ValueError,match='semantics'):load_startup_reference_warm_start(path,changed)
    malformed=copy.deepcopy(source);malformed['actor_loss_reference']['params']['log_std'][0,0]=np.nan
    path.write_bytes(pickle.dumps(malformed))
    with pytest.raises(ValueError,match='exploration'):load_startup_reference_warm_start(path,c)


def test_first_pass_interception_cost_tracks_physical_contact_center_and_is_bounded():
    from types import SimpleNamespace
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import first_pass_interception_cost
    state=SimpleNamespace(phase=jnp.array(1),pass_started=jnp.array(False),launched=jnp.array(False),
        last_hit_ticks=jnp.array(0),flight_active=jnp.array(False),flight_phase=jnp.array(1),contact=jnp.zeros(2,bool))
    physics=dict(ball_radius=.02,racket_half_thickness=.001,gravity=9.81)
    reward=dict(first_pass_interception_cost_per_s=40.,first_pass_interception_deadband_m=.0015,
        first_pass_interception_scale_m=.02)
    site=jnp.array([-.3,-.6,1.]);normal=jnp.array([.2,0.,np.sqrt(.96)]);v=jnp.array([.2,-.1,0.])
    t=jnp.sqrt(2*(1.425-site[2]-.021*normal[2])/9.81)
    ball=jnp.concatenate((site[:2]+.021*normal[:2]-v[:2]*t,jnp.array([1.425])))
    def score(position,ball_position=ball):
        return first_pass_interception_cost(state,ball_position,v,position,normal,BRIDGE_STAGE,{},physics,reward,.72)
    assert float(score(site))==0.
    shifts=(.001,.01,.04,.1,10.)
    costs=[float(score(site.at[0].add(x))) for x in shifts]
    assert costs[0]==0. and np.all(np.diff(costs)>0) and costs[-1]<=40.
    assert float(jax.grad(lambda x:score(site.at[0].add(x)))(.04))>0
    translation=jnp.array([.7,-.2,0.])
    np.testing.assert_allclose(score(site+translation,ball+translation),score(site),atol=1e-6)
    # A plane too high to intercept does not erase the first positional cue.
    assert np.isfinite(score(site,jnp.array([-.2,-.6,.9])))
    assert float(score(site,jnp.array([-.2,-.6,.9])))>0


def test_first_pass_interception_cost_ends_at_contact_and_preserves_acquired_phases():
    from types import SimpleNamespace
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import first_pass_interception_cost
    fields=dict(phase=jnp.array(1),pass_started=jnp.array(False),launched=jnp.array(False),
        last_hit_ticks=jnp.array(0),flight_active=jnp.array(False),flight_phase=jnp.array(1),contact=jnp.zeros(2,bool))
    physics=dict(ball_radius=.02,racket_half_thickness=.001,gravity=9.81)
    reward=dict(first_pass_interception_cost_per_s=40.,first_pass_interception_deadband_m=.0015,
        first_pass_interception_scale_m=.02)
    def cost(stage=BRIDGE_STAGE,**changed):
        return float(first_pass_interception_cost(SimpleNamespace(**dict(fields,**changed)),
            jnp.array([.04,0.,1.425]),jnp.zeros(3),jnp.array([0.,0.,1.]),jnp.array([0.,0.,1.]),
            stage,{},physics,reward,.72))
    assert cost()>0
    assert cost(phase=jnp.array(0))==cost(stage=7)==0.
    assert cost(last_hit_ticks=jnp.array(250))==0.
    assert cost(contact=jnp.array([True,False]))==0.
    assert cost(pass_started=jnp.array(True),launched=jnp.array(True))==0.
    assert cost(stage=FINAL_STAGE,launched=jnp.array(True),flight_active=jnp.array(True),
        flight_phase=jnp.array(0),last_hit_ticks=jnp.array(250))>0
    assert cost(stage=FINAL_STAGE,launched=jnp.array(True),flight_active=jnp.array(False),
        flight_phase=jnp.array(0),last_hit_ticks=jnp.array(250))==0.
    assert cost(stage=FINAL_STAGE,launched=jnp.array(True),flight_active=jnp.array(True),
        flight_phase=jnp.array(1),last_hit_ticks=jnp.array(250))==0.


def test_first_left_interception_uses_only_x_during_the_first_native_passing_flight():
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import first_left_interception_x_cost

    fields=dict(phase=1,pass_started=True,flight_active=True,flight_phase=1,
                flight_sender=0,flight_receiver=1,handoffs=0,contact=jnp.zeros(2,bool))
    physics=dict(ball_radius=.02,racket_half_thickness=.001,gravity=9.81)
    reward=dict(first_left_interception_x_cost_per_s=30.,first_pass_interception_deadband_m=.0015,
                first_pass_interception_scale_m=.02)
    nominal=jnp.array([.23,-.55,1.05])
    ball=nominal+jnp.array([-.10,.040,.375])
    velocity=jnp.array([.30,0.,0.])
    descent=jnp.sqrt(2*(.375-.021)/physics['gravity'])
    x=ball[0]+descent*velocity[0]
    aligned=nominal.at[0].set(x)

    def cost(site=aligned,stage=FINAL_STAGE,**changes):
        state=SimpleNamespace(**dict(fields,**changes))
        return first_left_interception_x_cost(state,ball,velocity,site,nominal,stage,physics,reward)

    assert float(cost())==0.
    assert float(cost(aligned+jnp.array([0.,.05,-.07])))==0.
    outside=aligned.at[0].add(.04)
    assert 0<float(cost(outside))<30.
    assert float(jax.grad(lambda value:cost(outside.at[0].set(value)))(outside[0]))>0.
    assert float(cost(outside.at[0].add(10.)))<=30.
    for inactive in ({'phase':0},{'pass_started':False},{'flight_active':False},
                     {'flight_phase':0},{'flight_sender':1},{'flight_receiver':0},
                     {'handoffs':1},{'contact':jnp.array([False,True])}):
        assert float(cost(outside,**inactive))==0.
    assert float(cost(outside,stage=BRIDGE_STAGE))==0.
    assert float(cost(outside,stage=FINAL_STAGE+1))==pytest.approx(float(cost(outside)))


def test_named_parameter_losses_are_added_once_with_correct_gradients():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,policy_mean,normal_logprob,ppo_loss
    from pingpong_controller.algorithms.state import PpoBatch
    p=init_params(jax.random.PRNGKey(192),3,2,4,critic_obs_dim=5)
    obs=jnp.zeros((8,3));critic=jnp.zeros((8,5));action=policy_mean(p,obs)
    batch=PpoBatch(obs,critic,action,normal_logprob(action,action,p['log_std']),
        jnp.zeros(8),jnp.zeros(8),jnp.zeros(8),jnp.ones(8,bool))
    terms=lambda q:{'first':.3*q['pi']['out']['b'][0]**2,'second':.2*q['pi']['out']['b'][0]}
    def loss(theta,callback):
        q=dict(p,pi=dict(p['pi'],out=dict(p['pi']['out'],b=p['pi']['out']['b'].at[0].set(theta))))
        return ppo_loss(q,batch,.1,0.,0.,actor_parameter_regularizer=callback)
    baseline,_=loss(.4,None);value,aux=loss(.4,terms)
    assert float(value-baseline)==pytest.approx(.3*.4**2+.2*.4,abs=1e-6)
    assert float(aux['actor_parameter_regularization/first'])==pytest.approx(.3*.4**2)
    assert float(aux['actor_parameter_regularization/second'])==pytest.approx(.2*.4)
    gradient=jax.grad(lambda theta:loss(theta,terms)[0]-loss(theta,None)[0])(.4)
    assert float(gradient)==pytest.approx(2*.3*.4+.2,abs=1e-6)
    empty,_=loss(.4,lambda q:{})
    assert float(empty)==pytest.approx(float(baseline))


def test_first_flight_reference_is_qualified_by_later_episode_success():
    from pathlib import Path
    from types import SimpleNamespace
    from typing import NamedTuple
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        collect_startup_reference_replay,actor_mean_transform,actor_log_std_transform)
    c=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    c={**c,'task':dict(c['task'],startup_timeout_s=.02,launch_stable_hold_s=.025)}
    class State(NamedTuple):
        clock:object;phase:object;next_arm:object;launched:object;flight_id:object;flight_active:object
    def state(clock):
        return State(clock,jnp.array(0),jnp.array(0),clock>=1,
            jnp.where(clock<1,0,jnp.where(clock<=4,1,2)),(clock>=1)&(clock!=4))
    def observe(st):
        obs=jnp.zeros(114).at[0].set(st.clock).at[-3].set(1.)
        return obs,obs
    def step(st,action,stage):
        nxt=state(st.clock+1);done=nxt.clock==8
        return nxt,*observe(nxt),jnp.array(0.),done,{'successes':done.astype(jnp.float32)}
    env=SimpleNamespace(reset=lambda lane,stage,stagger=False:state(jnp.array(0)),observe=observe,step=step)
    params=init_params(jax.random.PRNGKey(81),114,14,256)
    params['log_std']=jnp.full((2,14),-5.)
    obs,mean,scale=collect_startup_reference_replay(env,c,params,actor_mean_transform(c),actor_log_std_transform(c),1,first_flight=True)
    assert obs.shape==(64,114) and mean.shape==scale.shape==(64,7)
    np.testing.assert_array_equal(np.unique(obs[:,0]),[0.,1.,2.,3.])
    np.testing.assert_array_equal(obs[:,-3:],np.tile([1.,0.,0.],(64,1)))


def test_first_flight_sampling_preserves_the_launch_stroke():
    from pingpong_controller.tasks.two_arm_juggling.interface import first_flight_reference_indices
    steps=np.repeat(np.arange(200),16)
    selected=first_flight_reference_indices(steps,19,.005)
    np.testing.assert_array_equal(selected,first_flight_reference_indices(steps,19,.005))
    assert len(selected)==1024
    assert np.count_nonzero(steps[selected]==0)==256
    assert np.count_nonzero((steps[selected]>0)&(steps[selected]<=20))==256
    assert np.count_nonzero(steps[selected]>20)==512
    # A short first flight can omit later strata; retain only qualified rows.
    short=np.repeat(np.arange(4),16)
    indices=first_flight_reference_indices(short,19,.005)
    assert len(indices)==64 and np.count_nonzero(short[indices]==0)==32
    assert np.all((indices>=0)&(indices<len(short)))


def test_online_startup_teacher_uses_native_roles_and_stops_after_course_10():
    from pathlib import Path
    from types import SimpleNamespace
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_phase_teacher_targets,actor_mean_transform
    c=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    def constant(value):
        p=init_params(jax.random.PRNGKey(91),114,14,4)
        p['pi']['out']['w']=jnp.zeros_like(p['pi']['out']['w']);p['pi']['out']['b']=jnp.full(14,value)
        return p
    n=7;obs=jnp.zeros((n,114)).at[:,-3].set(1.).at[3,-1].set(1.)
    # Sensor dq is already normalized. Correcting a displaced idle reference
    # uses the same target as the existing left-arm imitation loss.
    obs=obs.at[0,7:14].set(.001).at[0,21:28].set(.01)
    state=SimpleNamespace(stage=jnp.array([9,9,8,7,9,9,9]),phase=jnp.array([0,0,0,1,0,0,0]),
        next_arm=jnp.array([0,0,0,0,0,0,1]),launched=jnp.array([False,True,True,True,False,False,False]),
        flight_id=jnp.array([0,2,2,2,0,0,0]),flight_active=jnp.array([False,True,True,True,False,False,False]))
    done=jnp.array([False,False,False,False,True,False,False]);valid=jnp.array([True,True,True,True,True,False,True])
    fn=startup_phase_teacher_targets(c,constant(.1),constant(.3),actor_mean_transform(c))
    target,mask=fn(state,obs,done,valid,jnp.array(9))
    expected=np.zeros((n,14),bool);expected[[0,2,3,4],:]=True;expected[1,7:]=True
    np.testing.assert_array_equal(mask,expected)
    np.testing.assert_allclose(target[0,:7],np.tanh(.3),rtol=1e-6)
    np.testing.assert_allclose(target[2,:7],np.tanh(.1),rtol=1e-6)
    np.testing.assert_allclose(target[3,:],.1,rtol=1e-6)
    # The terminal outcome does not invalidate the preceding real sensor
    # state. Its target must come from that state, never the reset state.
    np.testing.assert_allclose(target[4,:7],np.tanh(.3),rtol=1e-6)
    correction=-.001/(.25*np.deg2rad(c['control']['vmax_degrees']))-.5*.01
    np.testing.assert_allclose(target[0,7:],correction,rtol=1e-6)
    _,off=fn(state,obs,done,valid,jnp.array(10));assert not np.any(off)
    # The opt-in complete startup teacher closes the post-first-catch gap;
    # rehearsal sources, physical left rest and course boundaries stay exact.
    full=startup_phase_teacher_targets(dict(c,startup_phase_teacher_scope='startup'),
        constant(.1),constant(.3),actor_mean_transform(c))
    full_target,full_mask=full(state,obs,done,valid,jnp.array(9))
    expected[1,:7]=True
    np.testing.assert_array_equal(full_mask,expected)
    np.testing.assert_allclose(full_target[1,:7],np.tanh(.3),rtol=1e-6)
    np.testing.assert_array_equal(full_target[2:],target[2:])
    _,off=full(state,obs,done,valid,jnp.array(10));assert not np.any(off)


@pytest.mark.parametrize('primary',[10,11,12])
def test_online_first_pass_teacher_stops_at_first_release_and_excludes_rehearsal(primary):
    from pathlib import Path
    from types import SimpleNamespace
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_phase_teacher_targets,actor_mean_transform
    c=Experiment.load(Path('configs/training/versions/two_arm_v2.toml')).training
    c=dict(c,startup_phase_teacher_scope='startup_first_pass')
    p=init_params(jax.random.PRNGKey(92),114,14,4)
    p['pi']['out']['w']=jnp.zeros_like(p['pi']['out']['w']);p['pi']['out']['b']=jnp.full(14,.3)
    obs=jnp.zeros((7,114)).at[:,-3].set(1.).at[:,-1].set(1.)
    state=SimpleNamespace(stage=jnp.array([primary,primary,7,primary,primary,primary,9]),
        phase=jnp.array([1,1,1,0,1,1,0]),next_arm=jnp.zeros(7,jnp.int32),
        launched=jnp.ones(7,bool),flight_id=jnp.array([1,2,2,1,1,1,1]),flight_active=jnp.ones(7,bool),
        pass_started=jnp.array([False,True,False,False,False,False,False]))
    done=jnp.array([False,False,False,False,False,True,False]);valid=jnp.array([True,True,True,True,False,True,True])
    target,mask=startup_phase_teacher_targets(c,p,p,actor_mean_transform(c))(state,obs,done,valid,jnp.array(primary))
    expected=np.zeros((7,14),bool);expected[[0,5],:7]=True
    np.testing.assert_array_equal(mask,expected)
    np.testing.assert_allclose(np.asarray(target)[[0,5]],.3,rtol=1e-6)
    # A teacher qualified for startup need not qualify the first pass. The
    # startup-only scope removes these on-policy passing labels entirely;
    # the preceding startup-role test retains its native preparation labels.
    _,startup_only=startup_phase_teacher_targets(dict(c,startup_phase_teacher_scope='startup'),
        p,p,actor_mean_transform(c))(state,obs,done,valid,jnp.array(primary))
    assert not np.any(startup_only)
    # Halving the run coefficient when removing seven target dimensions
    # preserves the qualified right-arm gradient exactly. The first-pass
    # teacher must exert no gradient on the receiving arm's preparation.
    old_mask=jnp.repeat(jnp.any(mask,axis=-1,keepdims=True),14,axis=-1)
    def teacher_loss(mean,weight,selected):
        return weight*jnp.sum(jnp.where(selected,(mean-target)**2,0.))/jnp.maximum(selected.sum(),1)
    mean=jnp.full_like(target,.17)
    old_gradient=jax.grad(teacher_loss)(mean,20.,old_mask)
    gradient=jax.grad(teacher_loss)(mean,10.,mask)
    np.testing.assert_array_equal(gradient[...,:7],old_gradient[...,:7])
    np.testing.assert_array_equal(gradient[...,7:],0.)


def test_launch_mean_reference_fits_only_right_startup_outputs():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_launch_mean_regularizer
    p=init_params(jax.random.PRNGKey(62),114,14,256)
    obs=np.zeros((64,114),np.float32);obs[:,-3]=1.
    replay=(obs,np.full((64,7),.2,np.float32),np.full((64,7),-4.,np.float32))
    transform=lambda mean,observation:jnp.tanh(mean)
    loss=startup_launch_mean_regularizer({'startup_launch_reference_mean_coef':.5},replay,transform)
    g=jax.grad(loss)(p)
    assert np.linalg.norm(np.asarray(g['pi']['out']['b'][:7]))>0
    np.testing.assert_array_equal(g['pi']['out']['b'][7:],0.)
    np.testing.assert_array_equal(g['log_std'],0.)
    passing=obs.copy();passing[:,-1]=1.
    with pytest.raises(ValueError,match='first-flight'):
        startup_launch_mean_regularizer({'startup_launch_reference_mean_coef':.5},(passing,*replay[1:]),transform)


def test_launch_reference_authenticates_before_loading_and_checks_actor_contract(tmp_path):
    import pickle
    from copy import deepcopy
    from pathlib import Path
    from types import SimpleNamespace
    import jax
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.training.artifacts import sha256
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.tasks.two_arm_juggling.spec import OBSERVATION_SCHEMA
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_startup_launch_reference,prepare_startup_phase_teacher
    c=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    path=tmp_path/'teacher.pkl';path.write_bytes(b'not a pickle')
    with pytest.raises(ValueError,match='SHA-256'):
        load_startup_launch_reference(path,dict(c,startup_launch_reference_sha256='0'*64))
    p=init_params(jax.random.PRNGKey(77),114,14,256,critic_obs_dim=CRITIC_DIM)
    if c['actor_std_transform']=='phase':
        import jax.numpy as jnp
        p['log_std']=jnp.full((2,14),-5.)
    source={'schema':'two-arm-mjx-full-v1','observation_schema':OBSERVATION_SCHEMA,
        'training_config':deepcopy(c),'learner':SimpleNamespace(params=jax.device_get(p)),'update':17,'stage':9}
    path.write_bytes(pickle.dumps(source))
    settings=dict(c,startup_launch_reference_sha256=sha256(path))
    actor,identity=load_startup_launch_reference(path,settings)
    assert set(actor)=={'pi','log_std'} and identity['update']==17
    np.testing.assert_array_equal(actor['pi']['l1']['w'],p['pi']['l1']['w'])
    bounded_actor,_=load_startup_launch_reference(path,dict(settings,
        actor_mean_transform='phase_bounded',actor_mean_linear_fraction=.98))
    for original,bounded in zip(jax.tree_util.tree_leaves(actor),jax.tree_util.tree_leaves(bounded_actor)):
        np.testing.assert_array_equal(original,bounded)
    base_actor={'pi':deepcopy(p['pi']),'log_std':p['log_std']}
    base_actor['pi']['out']['b']=np.full(14,.2,np.float32)
    base_identity={'checkpoint_sha256':'1'*64,'update':29}
    context,teacher=prepare_startup_phase_teacher(path,settings,{'retained':'base'},exact=False,
        base_actor=base_actor,base_identity=base_identity)
    assert context['retained']=='base' and context['startup_phase_teacher_origin']['checkpoint_sha256']==sha256(path)
    assert context['startup_phase_base_teacher_origin']['update']==29
    assert context['startup_phase_base_teacher_origin']['checkpoint_sha256']=='1'*64
    np.testing.assert_array_equal(context['startup_phase_base_teacher']['pi']['out']['b'],base_actor['pi']['out']['b'])
    assert not np.array_equal(context['startup_phase_base_teacher']['pi']['out']['b'],teacher['pi']['out']['b'])
    reused,same=prepare_startup_phase_teacher(None,settings,context,exact=True)
    assert reused is context and same is teacher
    full_settings=dict(settings,startup_phase_teacher_scope='startup')
    with pytest.raises(ValueError,match='Exact continuation'):
        prepare_startup_phase_teacher(None,full_settings,context,exact=True)
    full_context,_=prepare_startup_phase_teacher(path,full_settings,context,exact=False,
        base_actor=base_actor,base_identity=base_identity)
    assert full_context['startup_phase_teacher_origin']['primary_scope']=='startup'
    prepare_startup_phase_teacher(None,full_settings,full_context,exact=True)
    # Warm starts protect the selected parent, not the older retained replay
    # teacher. Exact continuation must keep its saved teacher unchanged.
    newer={'pi':deepcopy(base_actor['pi']),'log_std':p['log_std']}
    newer['pi']['out']['b']=np.full(14,.4,np.float32)
    migrated,_=prepare_startup_phase_teacher(None,settings,context,exact=False,
        base_actor=newer,base_identity={'checkpoint_sha256':'2'*64,'update':30})
    assert migrated['startup_phase_base_teacher_origin']['update']==30
    assert context['startup_phase_base_teacher_origin']['update']==29
    continued,_=prepare_startup_phase_teacher(None,settings,context,exact=True,
        base_actor=newer,base_identity={'checkpoint_sha256':'2'*64,'update':30})
    np.testing.assert_array_equal(continued['startup_phase_base_teacher']['pi']['out']['b'],base_actor['pi']['out']['b'])
    incomplete={k:v for k,v in context.items() if k!='startup_phase_base_teacher'}
    with pytest.raises(ValueError,match='selected base teacher'):
        prepare_startup_phase_teacher(None,settings,incomplete,exact=True)
    with pytest.raises(ValueError,match='saved online phase teacher'):
        prepare_startup_phase_teacher(path,settings,{},exact=True)
    source['training_config']['control']['vmax_degrees'][0]+=1.
    path.write_bytes(pickle.dumps(source))
    with pytest.raises(ValueError,match='input semantics'):
        load_startup_launch_reference(path,dict(settings,startup_launch_reference_sha256=sha256(path)))


def test_joint_rmp_batched_constant_reference_does_not_create_motion() -> None:
    import jax
    import jax.numpy as jnp
    from pingpong_controller.control.recovered_rmp_jax import (
        JointRMPParams,init_joint_rmp_state,joint_rmp_step,
    )
    # Non-binary fractions expose reduced GPU product precision. The leading
    # batch dimensions reproduce the planner layout used by both arms.
    q=jnp.array([.09112947,-.7248379,.4562342,1.4817053,.8570571,-.3141105,.1669526],dtype=jnp.float32)
    target=jnp.broadcast_to(jnp.stack((q,-q)),(32,2,7))
    state=init_joint_rmp_state(target)
    params=JointRMPParams()
    def run(s):
        def advance(s,_):
            s=joint_rmp_step(s,target,jnp.full((2,7),-3.),jnp.full((2,7),3.),
                jnp.ones(7)*4.,jnp.ones(7)*30.,jnp.ones(7)*1000.,params,.001,
                servo_steps=5,target_update_delay_steps=3)
            return s,(s.command_q,s.target_x[...,1])
        return jax.lax.scan(advance,s,None,length=1000)
    # The control implementation must remain precise even when its caller
    # uses the GPU's fastest default for neural-network multiplication.
    with jax.default_matmul_precision('default'):
        _,(commands,velocity)=jax.jit(run)(state)
    np.testing.assert_allclose(commands,np.broadcast_to(np.asarray(target),commands.shape),atol=8e-7,rtol=0.)
    assert np.max(np.abs(velocity))<1e-8
    assert np.sqrt(np.mean(np.diff(np.asarray(commands),axis=0)**2))/.005<1e-5


def _two_arm_event_fixture(contact_arm=None):
    """Exercise event settlement without running a simulator or a trainer."""
    from pathlib import Path
    from types import SimpleNamespace
    import jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling,TaskState
    root=Path(__file__).resolve().parents[1]
    c=Experiment.load(root/"configs/training/versions/two_arm_v1.toml").training
    env=object.__new__(TwoArmJuggling)
    env.settings=c;env.p=c["physics"];env.t=c["task"];env.r=c["reward"]
    env.sites=jnp.array([0,1]);env.rackets=jnp.array([1,2]);env.ids={"ball":0}
    env.ball_q=0;env.ball_dq=0
    nominal=np.array([env.t["nominal_right_site_m"],np.array(env.t["nominal_right_site_m"])*[-1,1,1]])
    env.nominal=jnp.array(nominal)
    arm=0 if contact_arm is None else contact_arm
    ball=env.nominal[arm]+jnp.array([0.,0.,.021])
    d=SimpleNamespace(qpos=jnp.r_[ball,jnp.array([1.,0.,0.,0.])],qvel=jnp.array([0.,0.,-1.,0.,0.,0.]),
        site_xpos=env.nominal,site_xmat=jnp.tile(jnp.eye(3),(2,1,1)),
        contact=SimpleNamespace(dist=jnp.array([1. if contact_arm is None else -.001]),
            geom1=jnp.array([0]),geom2=jnp.array([arm+1]),pos=env.nominal[arm][None,:],
            frame=jnp.array([[[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]])))
    fields={name:jnp.array(0.) for name in TaskState._fields}
    fields.update(data=d,phase=jnp.array(1),next_arm=jnp.array(1),flight_active=jnp.array(True),
        flight_sender=jnp.array(0),flight_receiver=jnp.array(1),flight_phase=jnp.array(1),
        flight_ticks=jnp.array(560),flight_height=jnp.array(1.425),flight_ecc=jnp.array(0.),
        flight_kernel=env.kernel(0),apex_seen=jnp.array(True),stable_heights=jnp.full(5,1.425),
        stable_ecc=jnp.zeros(5),stable_valid=jnp.ones(5),stable_count=jnp.array(0),
        contact=jnp.zeros(2,dtype=bool),contact_ecc=jnp.zeros(2),launched=jnp.array(True),
        pass_started=jnp.array(True),handoffs=jnp.array(0))
    return env,TaskState(**fields)


@pytest.mark.parametrize('normal_cosine',[1.,.5,0.,-1.])
def test_handoff_height_guidance_uses_real_face_alignment_without_changing_native_quality(normal_cosine):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    point=env.nominal[1]+jnp.array([-.074,0.,env.p['racket_half_thickness']])
    # Keep the native contact point fixed while moving the sphere around the
    # cap/rim corner. This is the geometry whose eccentricity is nearly flat.
    normal=jnp.array([-jnp.sqrt(1-normal_cosine**2),0.,normal_cosine])
    front_normal=normal.at[2].set(abs(normal_cosine))
    s.data.qpos=s.data.qpos.at[:3].set(point+env.p['ball_radius']*front_normal)
    s.data.contact.pos=point[None,:]
    tangent=jnp.array([0.,1.,0.])
    s.data.contact.frame=jnp.stack([normal,tangent,jnp.cross(normal,tangent)])[None,:,:]
    arrived,reward,wrong,m=env._events(s,*env.ball(s),BRIDGE_STAGE)
    assert not bool(wrong) and int(arrived.handoffs)==1 and float(m['handoffs'])==1
    assert float(m['apex_count'][0])==1 and float(m['apex_sum'][0])==pytest.approx(1.425)
    assert float(m['center_count'][1])==1 and float(m['center_sum'][1])==pytest.approx(.074,abs=1e-6)
    maximum=env.r['handoff_height_per_s']*float(s.flight_age)
    assert float(m['reward_height'])==pytest.approx(maximum*abs(normal_cosine),abs=1e-6)
    assert 0<=float(m['reward_height'])<=maximum+1e-6
    assert float(reward)==pytest.approx(float(m['reward_handoff']+m['reward_height']),abs=1e-6)
    assert not bool(env.goal_reached(arrived,BRIDGE_STAGE))


def test_face_height_factor_does_not_change_startup_self_bounce_reward():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_sender=jnp.array(0),
        flight_receiver=jnp.array(0),flight_phase=jnp.array(0))
    _,flat,wrong,flat_metrics=env._events(s,*env.ball(s),8)
    s.data.contact.frame=jnp.eye(3)[None,:,:]
    _,rim,rim_wrong,rim_metrics=env._events(s,*env.ball(s),8)
    assert not bool(wrong) and not bool(rim_wrong)
    assert float(flat_metrics['self_hits'])==float(rim_metrics['self_hits'])==1
    np.testing.assert_array_equal(np.asarray(flat),np.asarray(rim))
    for key in ('reward_self','reward_self_sustain','reward_self_height','self_center_sum','self_apex_sum'):
        np.testing.assert_array_equal(np.asarray(flat_metrics[key]),np.asarray(rim_metrics[key]))
    assert float(flat_metrics['reward_height'])==float(rim_metrics['reward_height'])==0


def test_two_arm_handoff_is_settled_once_at_real_receiver_contact():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    ball,vel=env.ball(s)
    arrived,reward,wrong,metrics=env._events(s,ball,vel,0)
    np.testing.assert_allclose(float(reward),(8+4)*.56,rtol=1e-6)
    np.testing.assert_allclose(float(metrics["reward_height"]),4*.56,rtol=1e-6)
    assert not bool(wrong) and int(arrived.handoffs)==1
    assert float(metrics["apex_count"][0])==1
    _,duplicate,wrong,metrics=env._events(arrived,ball,vel,0)
    assert float(duplicate)==0 and not bool(wrong)
    np.testing.assert_array_equal(np.asarray(metrics["center_count"]),[0,0])
    env,s=_two_arm_event_fixture(0)
    _,reward,wrong,metrics=env._events(s,*env.ball(s),0)
    assert bool(wrong) and float(reward)==0 and float(metrics["handoffs"])==0


@pytest.mark.parametrize("violation",["backface","simultaneous"])
def test_invalid_receiver_contact_never_counts_as_a_handoff(violation):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1 if violation=="backface" else 0)
    if violation=="backface":
        s.data.qpos=s.data.qpos.at[2].set(env.nominal[1,2]-.021)
    else:
        s=s._replace(next_arm=jnp.array(0),flight_receiver=jnp.array(0),flight_sender=jnp.array(1))
        s.data.contact.dist=jnp.array([-.001,-.001])
        s.data.contact.geom1=jnp.array([0,0]);s.data.contact.geom2=jnp.array([1,2])
        s.data.contact.pos=env.nominal
    arrived,reward,wrong,m=env._events(s,*env.ball(s),FINAL_STAGE)
    assert bool(wrong) and float(reward)==0 and int(arrived.handoffs)==0
    assert float(m['handoffs'])==float(m['self_hits'])==0
    for field in ('apex_count','apex_sum','apex_in_band','center_count','center_sum','flights_launched'):
        np.testing.assert_array_equal(m[field],[0,0])
    for field in ('reward_handoff','reward_height','reward_velocity_guidance'):
        assert float(m[field])==0


def test_vertical_pass_bridge_needs_two_actual_handoffs_and_never_prepays_reset_credit():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(0)
    env.r=dict(env.r,velocity_guidance_per_s=18.)
    s=s._replace(phase=jnp.array(1),next_arm=jnp.array(0),flight_active=jnp.array(False),
        flight_sender=jnp.array(-1),flight_receiver=jnp.array(0),launched=jnp.array(False),
        pass_started=jnp.array(False),elapsed_ticks=jnp.array(280),flight_ticks=jnp.array(0))
    arrived,reward,wrong,m=env._events(s,*env.ball(s),BRIDGE_STAGE)
    assert not bool(wrong) and float(reward)==0 and float(m['handoffs'])==0
    np.testing.assert_array_equal(m['apex_count'],[0,0])
    assert not bool(env.goal_reached(arrived,BRIDGE_STAGE))
    env_data=arrived.data;env_data.contact.dist=jnp.array([1.])
    env_data.qpos=env_data.qpos.at[:3].set(env.nominal[0]+jnp.array([0.,0.,.1]))
    outgoing,_=nominal_flight_velocity(env.ball(arrived)[0],env.nominal[1]+jnp.array([0.,0.,.021]),1.425,9.81,.01)
    env_data.qvel=env_data.qvel.at[:3].set(outgoing)
    launched,reward,wrong,m=env._events(arrived,*env.ball(arrived),BRIDGE_STAGE)
    assert not bool(wrong) and bool(launched.pass_started) and int(launched.next_arm)==1
    np.testing.assert_array_equal(launched.flight_release_site,env.nominal[0])
    np.testing.assert_array_equal(launched.flight_release_normal,[0.,0.,1.])
    assert float(reward)==0 and float(m['handoffs'])==0 and float(m['reward_launch'])==0
    assert float(m['reward_velocity_guidance'])==pytest.approx(18*.28,rel=1e-6)
    _,_,_,held=env._events(arrived._replace(elapsed_ticks=jnp.array(9000)),*env.ball(arrived),BRIDGE_STAGE)
    assert float(held['reward_velocity_guidance'])==pytest.approx(18*.28,rel=1e-6)
    assert float(env._events(launched,*env.ball(launched),BRIDGE_STAGE)[3]['reward_velocity_guidance'])==0
    env_data.contact.dist=jnp.array([-.001]);env_data.contact.geom2=jnp.array([2]);env_data.contact.pos=env.nominal[1][None,:]
    env_data.qpos=env_data.qpos.at[:3].set(env.nominal[1]+jnp.array([0.,0.,.021]));env_data.qvel=env_data.qvel.at[2].set(-1.)
    left,_,wrong,m=env._events(launched._replace(flight_ticks=jnp.array(560),flight_height=jnp.array(1.425)),*env.ball(launched),BRIDGE_STAGE)
    assert not bool(wrong) and int(left.handoffs)==1 and not bool(env.goal_reached(left,BRIDGE_STAGE))
    env_data.contact.dist=jnp.array([1.]);env_data.qpos=env_data.qpos.at[:3].set(env.nominal[1]+jnp.array([0.,0.,.1]))
    outgoing,_=nominal_flight_velocity(env.ball(left)[0],env.nominal[0]+jnp.array([0.,0.,.021]),1.425,9.81,.01)
    env_data.qvel=env_data.qvel.at[:3].set(outgoing)
    returned,_,wrong,_=env._events(left,*env.ball(left),BRIDGE_STAGE)
    assert not bool(wrong) and int(returned.next_arm)==0 and not bool(env.goal_reached(returned,BRIDGE_STAGE))
    np.testing.assert_array_equal(returned.flight_release_site,env.nominal[1])
    env_data.contact.dist=jnp.array([-.001]);env_data.contact.geom2=jnp.array([1]);env_data.contact.pos=env.nominal[0][None,:]
    env_data.qpos=env_data.qpos.at[:3].set(env.nominal[0]+jnp.array([0.,0.,.021]));env_data.qvel=env_data.qvel.at[2].set(-1.)
    right,_,wrong,_=env._events(returned._replace(flight_ticks=jnp.array(560),flight_height=jnp.array(1.425)),*env.ball(returned),BRIDGE_STAGE)
    assert not bool(wrong) and int(right.handoffs)==2 and bool(env.goal_reached(right,BRIDGE_STAGE))
    success,bonus=env.completion(right,BRIDGE_STAGE,jnp.array(False))
    assert bool(success) and float(bonus)==0
    assert float(env.startup_transition_credit(s,right,BRIDGE_STAGE,jnp.array(False)))==0
    incoming_upper=np.sqrt(2*(env.t['air_reset_height_m']-env.t['ball_floor_m'])/9.81)
    flight_upper=2*np.sqrt(2*(env.t['ball_ceiling_m']-env.t['ball_floor_m'])/9.81)
    bound=(env.r['receiving_guidance_per_s']+18)*incoming_upper+(env.r['flight_guidance_per_s']+env.r['receiving_guidance_per_s'])*flight_upper
    assert bound<env.r['failure_cost']


@pytest.mark.parametrize('stage',[0,6,7])
@pytest.mark.parametrize('receiver',[0,1])
def test_precision_air_initial_guide_uses_real_first_catch_without_fabricating_handoffs(stage,receiver):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(receiver)
    env.r=dict(env.r,velocity_guidance_per_s=18.,final_departure_guidance='separable_ballistic',
        passing_velocity_center_metric='native_exit',passing_velocity_centering=True,
        final_first_departure_quality_weights=[.8,.15,.05],final_first_departure_height_error_per_s=2.)
    s=s._replace(phase=jnp.array(1),next_arm=jnp.array(receiver),flight_active=jnp.array(False),
        flight_sender=jnp.array(-1),flight_receiver=jnp.array(receiver),launched=jnp.array(False),
        pass_started=jnp.array(False),elapsed_ticks=jnp.array(280),flight_ticks=jnp.array(0))
    caught,main,wrong,m=env._events(s,*env.ball(s),stage)
    assert not bool(wrong) and float(main)==0 and float(m['handoffs'])==0
    np.testing.assert_array_equal(m['apex_count'],[0.,0.])
    caught.data.contact.dist=jnp.array([1.])
    ball=env.nominal[receiver]+jnp.array([0.,0.,.05]);target=env.nominal[1-receiver]+jnp.array([0.,0.,.021])
    caught.data.qpos=caught.data.qpos.at[:3].set(ball)
    caught.data.qvel=caught.data.qvel.at[:3].set(nominal_flight_velocity(ball,target,1.425,9.81,.01)[0])
    old=env._events(caught,*env.ball(caught),stage)
    assert float(old[3]['reward_velocity_guidance'])==0
    env.r=dict(env.r,precision_air_initial_departure_guidance=stage>=6,air_initial_departure_guidance=stage<6,
               first_pass_trajectory_per_s=40.)
    launched,main,wrong,m=env._events(caught,*env.ball(caught),stage)
    for field in launched._fields:
        if field!='data':np.testing.assert_array_equal(getattr(launched,field),getattr(old[0],field))
    assert not bool(wrong) and float(main)==0 and float(m['handoffs'])==0
    assert bool(launched.pass_started) and int(launched.next_arm)==1-receiver
    if stage>=6:
        np.testing.assert_allclose([m[k] for k in ('reward_departure_height_guidance','reward_departure_landing_guidance',
            'reward_departure_center_guidance')],18*.28*np.array([.4,.4,.2]),rtol=2e-6)
    assert float(m['reward_velocity_guidance'])==pytest.approx(18*.28,rel=2e-6)
    assert float(m['reward_first_pass_trajectory'])==pytest.approx(40*.28,rel=2e-6)
    assert float(m['first_pass_trajectory_count'])==1.
    assert float(m['first_pass_trajectory_landing_error_sum'])<1e-6
    # Air practice keeps ordinary passing weights and receives no autonomous
    # first-pass cost. A long held contact cannot inflate the frozen time.
    assert float(m['reward_first_pass_height_error'])==0
    held=env._events(caught._replace(elapsed_ticks=jnp.array(9000)),*env.ball(caught),stage)[3]
    assert float(held['reward_velocity_guidance'])==float(m['reward_velocity_guidance'])
    assert float(held['reward_first_pass_trajectory'])==float(m['reward_first_pass_trajectory'])
    no_catch=env._events(caught._replace(last_hit_ticks=jnp.array(0)),*env.ball(caught),stage)[3]
    assert float(no_catch['reward_velocity_guidance'])==0
    assert float(no_catch['reward_first_pass_trajectory'])==0
    duplicate=env._events(launched,*env.ball(launched),stage)[3]
    assert float(duplicate['reward_velocity_guidance'])==0
    assert float(duplicate['reward_first_pass_trajectory'])==0
    np.testing.assert_array_equal(m['apex_count'],[0.,0.])


@pytest.mark.parametrize('phase,started,launched',[(0,False,False),(0,False,True),(1,False,True),(1,True,True)])
@pytest.mark.parametrize('height_mode',['target','band'])
def test_air_initial_guide_preserves_every_full_task_reward_phase(phase,started,launched,height_mode):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,final_departure_guidance='separable_ballistic',final_handoff_reward='separable',
        passing_velocity_center_metric='native_exit',final_first_departure_quality_weights=[.8,.15,.05],
        final_first_departure_height_error_per_s=2.)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_active=jnp.array(False),
        contact=jnp.array([True,False]),pass_started=jnp.array(started),launched=jnp.array(launched))
    ball=env.nominal[0]+jnp.array([0.,0.,.05]);target=env.nominal[0 if phase==0 else 1]+jnp.array([0.,0.,.021])
    s.data.qpos=s.data.qpos.at[:3].set(ball);s.data.qvel=s.data.qvel.at[:3].set(nominal_flight_velocity(ball,target,1.425,9.81,.01)[0])
    old=env._events(s,*env.ball(s),FINAL_STAGE)
    env.r=dict(env.r,precision_air_initial_departure_guidance=True,air_initial_departure_guidance=True)
    new=env._events(s,*env.ball(s),FINAL_STAGE)
    np.testing.assert_array_equal(old[1],new[1])
    for key in old[3]:np.testing.assert_array_equal(old[3][key],new[3][key])
    env.r=dict(env.r,first_pass_trajectory_per_s=40.,first_pass_trajectory_height_mode=height_mode)
    enabled=env._events(s,*env.ball(s),FINAL_STAGE)[3]
    expected=40*.56 if phase==1 and not started else 0.
    assert float(enabled['reward_first_pass_trajectory'])==pytest.approx(expected,rel=2e-6)


def test_self_ballistic_guidance_keeps_height_and_center_gradients_when_landing_is_wrong():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_departure_qualities
    env,_=_two_arm_event_fixture(None)
    ball=env.nominal[0]+jnp.array([0.,0.,.05])
    target=env.nominal[0]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
    settings=dict(env.r,self_departure_height_scale_m=.1,self_departure_landing_scale_m=.075,
                  self_center_scale_m=.01,final_departure_forward_fraction=.5)
    def quality(v,e=.003):
        return self_departure_qualities(ball,v,target,e,e**2,1.425,env.p,settings,.8)[0]
    low=jnp.array([.2,.2,2.])
    centered_velocity=low.at[:2].set(0.)
    assert float(quality(low)[0])==float(quality(centered_velocity)[0])
    assert float(quality(low)[1])<float(quality(centered_velocity)[1])
    gradient=jax.jacrev(quality)(low)
    assert gradient[0,2]>0. and gradient[0,0]==0. and gradient[0,1]==0.
    assert gradient[1,0]<0. and gradient[1,1]<0. and gradient[1,2]==0.
    assert float(quality(low)[1])==float(quality(low.at[2].set(4.))[1])
    raised=self_departure_qualities(ball.at[2].set(1.3),low,target,.003,.003**2,1.425,env.p,settings,.8)[0]
    assert float(raised[1])==float(quality(low)[1])
    assert jnp.all(gradient[2]==0.)
    assert float(quality(low,.001)[2])>float(quality(low,.01)[2])
    values=np.asarray(quality(low))
    assert np.all((values>=0)&(values<=1))
    # Merely increasing predicted flight time cannot multiply this quality.
    assert np.all(np.isfinite(jax.jacrev(quality)(jnp.array([0.,0.,0.]))))


@pytest.mark.parametrize('stage,phase,launched,eligible',[
    (8,0,False,True),(FINAL_STAGE,0,False,False),
    (FINAL_STAGE,0,True,True),(FINAL_STAGE,1,True,False),(BRIDGE_STAGE,1,True,False)])
@pytest.mark.parametrize('face_floor',[0.,1.])
def test_self_ballistic_guidance_is_causal_once_and_does_not_change_passing(stage,phase,launched,eligible,face_floor):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_active=jnp.array(False),
        contact=jnp.array([True,False]),launched=jnp.array(launched),pass_started=jnp.array(False),
        last_hit_ticks=jnp.array(280),elapsed_ticks=jnp.array(280),flight_ticks=jnp.array(560))
    s.data.qpos=s.data.qpos.at[:3].set(env.nominal[0]+jnp.array([0.,0.,.05]))
    s.data.qvel=s.data.qvel.at[:3].set(jnp.array([.2,0.,2.]))
    before=env._events(s,*env.ball(s),stage)
    env.r=dict(env.r,self_departure_guidance='separable_ballistic',self_velocity_guidance_per_s=120.,self_departure_face_floor=face_floor)
    after=env._events(s,*env.ball(s),stage)
    keys=('reward_self_departure_height_guidance','reward_self_departure_landing_guidance',
          'reward_self_departure_center_guidance')
    extra=set(keys)|{'reward_velocity_guidance','self_ballistic_departures',
        'self_departure_predicted_apex_sum','self_departure_landing_valid_count',
        'self_departure_landing_error_sum','self_departure_nominal_xy_error_sum'}
    for field in before[3].keys()-extra:np.testing.assert_array_equal(before[3][field],after[3][field])
    for field in after[0]._fields:
        if field!='data':np.testing.assert_array_equal(getattr(before[0],field),getattr(after[0],field))
    assert float(after[3]['self_ballistic_departures'])==float(eligible)
    if eligible:
        parts=sum(float(after[3][k]) for k in keys)
        assert 0.<parts<=120.*(.28 if not launched else .56)
        assert parts==pytest.approx(float(after[3]['reward_velocity_guidance']),rel=1e-6)
    elif phase==1:np.testing.assert_array_equal(before[3]['reward_velocity_guidance'],after[3]['reward_velocity_guidance'])
    else:assert float(after[3]['reward_velocity_guidance'])==0.
    repeated=env._events(after[0],*env.ball(after[0]),stage)
    assert float(repeated[3]['self_ballistic_departures'])==0.
    for key in keys:assert float(repeated[3][key])==0.


def test_self_rim_rebound_keeps_height_and_xy_feedback_without_hiding_contact_error():
    import jax
    import jax.numpy as jnp
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_departure_qualities,self_contact_center_excess_cost
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    env,_=_two_arm_event_fixture(None)
    target=env.nominal[0]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
    ball=target+jnp.array([0.,0.,.035])
    settings=dict(env.r,self_departure_height_scale_m=.1,self_departure_landing_scale_m=.075)
    def qualities(v,e,floor):
        return self_departure_qualities(ball,v,target,e,e**2,1.425,env.p,
                                       dict(settings,self_departure_face_floor=floor),.8)
    velocity=jnp.array([.2,.2,1.])
    rim=env.p['racket_radius']+.01
    old=qualities(velocity,rim,0.)
    new=qualities(velocity,rim,1.)
    np.testing.assert_array_equal(old[0][:2],0.)
    assert 0<float(new[0][0])<1 and 0<float(new[0][1])<1
    assert float(new[4])==0. # Report real coverage, never fabricate a face contact.
    gradient=jax.jacrev(lambda v:qualities(v,rim,1.)[0])(velocity)
    assert gradient[0,2]>0 and gradient[1,0]<0 and gradient[1,1]<0
    assert gradient[1,2]==0 # No incentive to lower the apex to shorten the XY clock.
    centered_old=qualities(velocity,.002,0.)
    centered_new=qualities(velocity,.002,1.)
    for a,b in zip(centered_old,centered_new):np.testing.assert_array_equal(a,b)
    for index in range(1,6):np.testing.assert_array_equal(old[index],new[index])
    penalty=lambda e:self_contact_center_excess_cost(e,2.5,.0015,.02)
    assert float(penalty(rim))>float(penalty(.003))+30.
    cfg=deepcopy(env.settings);cfg['reward']['self_departure_face_floor']=1.;validate_config(cfg)
    for value in (-.1,1.1,float('nan'),float('inf')):
        cfg['reward']['self_departure_face_floor']=value
        with pytest.raises(ValueError,match='Self departure face floor'):validate_config(cfg)


def test_self_trajectory_improvement_outweighs_a_small_source_contact_tradeoff():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_departure_qualities,self_contact_center_excess_cost
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    from copy import deepcopy
    env,_=_two_arm_event_fixture(None)
    settings=dict(env.r,self_center_scale_m=.01,self_departure_height_scale_m=.1,
                  self_departure_landing_scale_m=.075)
    target=env.nominal[0]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
    ball=target+jnp.array([0.,0.,.04])
    duration=2*jnp.sqrt(2*(1.425-target[2])/env.p['gravity'])
    vz=jnp.sqrt(2*env.p['gravity']*(1.425-ball[2]))
    def quality(error,ecc):
        v=jnp.array([error/duration,0.,vz])
        return self_departure_qualities(ball,v,target,ecc,ecc**2,1.425,env.p,settings,.8)[0]
    bad=quality(.12,.002);better=quality(.095,.007)
    previous=jnp.array([.4,.4,.2]);repaired=jnp.array([.5,.5,0.])
    assert float(previous@better)<float(previous@bad)
    penalty=lambda e:self_contact_center_excess_cost(e,2.5,.0015,.02)
    bad_net=120*.28*(repaired@bad)-penalty(.002)
    better_net=120*.28*(repaired@better)-penalty(.007)
    assert float(better_net)>float(bad_net)+1.
    cfg=deepcopy(env.settings);cfg['reward'].update(settings,self_departure_guidance='separable_ballistic',
                                                  self_departure_quality_weights=[.5,.5,0.])
    validate_config(cfg)


def test_real_long_self_catch_has_positive_progress_without_hiding_center_error():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    env.r=dict(env.r,self_contact_center_excess_cost=2.5,self_contact_center_excess_radius_m=.0015,
               self_contact_center_excess_scale_m=.02,self_center_scale_m=.01,self_bounce_per_s=7.)
    s=s._replace(phase=jnp.array(0),flight_phase=jnp.array(0),next_arm=jnp.array(0),
        flight_receiver=jnp.array(0),flight_sender=jnp.array(0),flight_height=jnp.array(1.347),
        flight_ecc=jnp.array(.002),flight_ticks=jnp.array(450),pass_started=jnp.array(False))
    def settle(ecc,rate,ticks=450):
        env.r=dict(env.r,self_sustain_per_s=rate)
        s.data.contact.pos=env.nominal[0][None,:]+jnp.array([[ecc,0.,0.]])
        result=env._events(s._replace(flight_ticks=jnp.array(ticks)),*env.ball(s),8)
        net=result[1]+result[3]['reward_self_contact_center_excess']
        return net,result
    previous,_=settle(.073,2.)
    repaired,received=settle(.073,80.)
    assert float(previous)<-20. and float(repaired)>0.
    assert float(received[3]['self_hits'])==1. and not bool(received[2])
    assert float(received[3]['reward_self_contact_center_excess'])<-30.
    assert float(received[3]['reward_self_sustain'])==pytest.approx(80*.45)
    centered,_=settle(.002,80.)
    assert float(centered)>float(repaired)+30.
    _,invalid=settle(.073,80.,ticks=10)
    assert bool(invalid[2]) and float(invalid[3]['self_hits'])==0.
    assert float(invalid[3]['reward_self_sustain'])==0.


def test_projected_self_contact_error_recovers_the_signal_beyond_a_fixed_native_rim():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    env.r=dict(env.r,self_contact_center_metric='native_projected',self_contact_center_excess_cost=2.5,
               self_contact_center_excess_radius_m=.0015,self_contact_center_excess_scale_m=.02,
               self_sustain_per_s=120.,self_center_scale_m=.01,self_bounce_per_s=7.)
    s=s._replace(phase=jnp.array(0),flight_phase=jnp.array(0),next_arm=jnp.array(0),
        flight_receiver=jnp.array(0),flight_sender=jnp.array(0),flight_height=jnp.array(1.425),
        flight_ecc=jnp.array(.002),flight_ticks=jnp.array(450),pass_started=jnp.array(False))
    s.data.contact.pos=env.nominal[0][None,:]+jnp.array([[.073,0.,0.]])
    def contact(projected):
        s.data.qpos=s.data.qpos.at[:3].set(env.nominal[0]+jnp.array([projected,0.,.021]))
        return env._events(s,*env.ball(s),8)
    far=contact(.09);near=contact(.08)
    assert float(far[3]['self_center_sum'])==float(near[3]['self_center_sum'])
    assert float(far[3]['self_center_sum'])==pytest.approx(.073,abs=1e-7)
    assert float(far[3]['self_projected_center_sum'])==pytest.approx(.09,abs=1e-7)
    assert float(near[3]['self_projected_center_sum'])==pytest.approx(.08,abs=1e-7)
    assert float(near[3]['reward_self_contact_center_excess']-far[3]['reward_self_contact_center_excess'])>10.
    assert float(far[1]+far[3]['reward_self_contact_center_excess'])>0.
    # Actual face-centered contact keeps its native error and penalty.
    s.data.contact.pos=env.nominal[0][None,:]+jnp.array([[.002,0.,0.]])
    centered=contact(.002)
    env.r=dict(env.r,self_contact_center_metric='native')
    original=contact(.002)
    assert float(centered[3]['reward_self_contact_center_excess'])==pytest.approx(float(original[3]['reward_self_contact_center_excess']),abs=1e-7)


def test_self_center_flight_clock_preserves_short_recovery_without_paying_hit_frequency():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    env.r=dict(env.r,self_contact_center_metric='native_projected',self_contact_center_clock='flight_time',
        self_contact_center_excess_cost=2.5,self_contact_center_excess_radius_m=.0015,
        self_contact_center_excess_scale_m=.02,self_sustain_per_s=120.)
    s=s._replace(phase=jnp.array(0),flight_phase=jnp.array(0),next_arm=jnp.array(0),
        flight_receiver=jnp.array(0),flight_sender=jnp.array(0),flight_height=jnp.array(1.12),
        flight_ecc=jnp.array(.002),pass_started=jnp.array(False))
    s.data.contact.pos=env.nominal[0][None,:]+jnp.array([[.073,0.,0.]])
    s.data.qpos=s.data.qpos.at[:3].set(env.nominal[0]+jnp.array([.09,0.,.021]))
    nominal_z=float(env.nominal[0,2])+env.p['ball_radius']+env.p['racket_half_thickness']
    reference=2*np.sqrt(2*(env.t['apex_target_m']-nominal_z)/env.p['gravity'])
    full=2.5*((.09-.0015)/.02)**2
    def settle(ticks):
        return env._events(s._replace(flight_ticks=jnp.array(ticks)),*env.ball(s),8)
    for ticks in (40,80,100,160,450,560):
        received=settle(ticks);m=received[3]
        assert float(m['self_hits'])==1. and not bool(received[2])
        assert float(m['reward_self_contact_center_excess'])==pytest.approx(-full*(ticks*.001)/reference,rel=2e-6)
        assert float(m['reward_self_sustain']+m['reward_self_contact_center_excess'])>0.
    # Two half-duration catches have exactly the same base credit and cost.
    for key in ('reward_self_sustain','reward_self_contact_center_excess'):
        assert 2*float(settle(80)[3][key])==pytest.approx(float(settle(160)[3][key]),rel=2e-6)
    invalid=settle(10)
    assert bool(invalid[2]) and float(invalid[3]['self_hits'])==0.
    assert float(invalid[3]['reward_self_sustain'])==0.
    assert float(invalid[3]['reward_self_contact_center_excess'])==pytest.approx(-full,rel=2e-6)
    # A synthetic initial delivery uses only its observed incoming time and
    # cannot collect any completed-self-flight foundation.
    initial=s._replace(flight_active=jnp.array(False),launched=jnp.array(False),elapsed_ticks=jnp.array(270))
    first=env._events(initial,*env.ball(initial),8)
    assert float(first[3]['reward_self_contact_center_excess'])==pytest.approx(-full*.27/reference,rel=2e-6)
    assert float(first[3]['reward_self_sustain'])==0.


@pytest.mark.parametrize('phase,launched,scope,eligible',[
    (0,False,'initial',True),(0,True,'initial',False),
    (0,True,'all',True),(1,False,'initial',False),(1,True,'initial',False)])
def test_initial_self_lateral_cost_does_not_penalize_later_recoveries_or_passing(phase,launched,scope,eligible):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,self_departure_lateral_error_per_s=120.,self_departure_lateral_error_scale_m=.075,
               self_departure_lateral_error_cap=25.,self_departure_lateral_error_scope=scope)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_active=jnp.array(False),
        contact=jnp.array([True,False]),launched=jnp.array(launched),pass_started=jnp.array(False),
        last_hit_ticks=jnp.array(280),elapsed_ticks=jnp.array(280),flight_ticks=jnp.array(560))
    s.data.qpos=s.data.qpos.at[:3].set(env.nominal[0]+jnp.array([0.,0.,.05]))
    s.data.qvel=s.data.qvel.at[:3].set(jnp.array([.2,0.,2.]))
    before=env._events(s,*env.ball(s),8)
    env.r=dict(env.r,self_departure_lateral_error_per_s=0.)
    after=env._events(s,*env.ball(s),8)
    assert float(before[3]['self_departure_lateral_error_count'])==float(eligible)
    assert (float(before[3]['reward_self_departure_lateral_error'])<0)==eligible
    for field in before[0]._fields:
        if field!='data':np.testing.assert_array_equal(getattr(before[0],field),getattr(after[0],field))
    changed={'reward_self_departure_lateral_error','self_departure_lateral_error_count',
             'self_departure_lateral_velocity_error_squared_sum'}
    for key in before[3].keys()-changed:np.testing.assert_array_equal(before[3][key],after[3][key])
    repeated=env._events(before[0],*env.ball(before[0]),8)
    assert float(repeated[3]['reward_self_departure_lateral_error'])==0.


def test_self_departure_lateral_cost_has_a_bounded_gradient_without_a_vertical_tradeoff():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_departure_lateral_error_cost
    physics={'gravity':9.81}
    reward=dict(departure_minimum_rise_m=.01,self_departure_lateral_error_per_s=1.,
                self_departure_lateral_error_scale_m=.15,self_departure_lateral_error_cap=25.)
    ball=jnp.array([-.21,-.5,1.1]);target=jnp.array([-.21,-.5,1.046])
    score=lambda v:self_departure_lateral_error_cost(ball,v,target,1.425,physics,reward,.28)
    velocity=jnp.array([1.08,.18,1.88]);gradient=np.asarray(jax.grad(score)(velocity))
    assert -7.<float(score(velocity))<-1.
    assert gradient[0]<-1. and gradient[1]<0. and gradient[2]==0.
    assert float(score(velocity.at[2].set(.1)))==float(score(velocity.at[2].set(5.)))
    changed_height=self_departure_lateral_error_cost(ball.at[2].set(1.3),velocity,target,1.425,physics,reward,.28)
    assert float(changed_height)==float(score(velocity))
    assert float(score(jnp.array([0.,0.,2.])))==0.
    assert np.all(np.isfinite(jax.grad(score)(jnp.array([0.,0.,2.]))))
    assert float(score(jnp.array([10.,10.,2.])))==pytest.approx(-7.)
    half=self_departure_lateral_error_cost(ball,velocity,target,1.425,physics,reward,.14)
    assert float(half)==pytest.approx(float(score(velocity))/2)
    disabled=dict(reward,self_departure_lateral_error_per_s=0.)
    assert float(self_departure_lateral_error_cost(ball,velocity,target,1.425,physics,disabled,.28))==0.


def test_self_height_cost_is_independent_of_horizontal_velocity_and_tracks_both_sides():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import departure_height_error_cost
    def score(v):
        height=1.1+jnp.maximum(v[2],0.)**2/(2*9.81)
        return departure_height_error_cost(height,1.425,.28,2.,.1,9.)
    low=jnp.array([1.1,.2,1.8]);high=jnp.array([1.1,.2,3.])
    lo_grad=np.asarray(jax.grad(score)(low));hi_grad=np.asarray(jax.grad(score)(high))
    np.testing.assert_array_equal(lo_grad[:2],[0.,0.])
    assert lo_grad[2]>0 and hi_grad[2]<0
    assert float(score(low.at[:2].set(jnp.array([10.,-10.]))))==float(score(low))
    target=low.at[2].set(jnp.sqrt(2*9.81*(1.425-1.1)))
    assert float(score(target))==pytest.approx(0.,abs=1e-10)
    assert float(score(jnp.array([0.,0.,10.])))==pytest.approx(-2*.28*9)


def test_self_interception_cost_restores_far_receivers_without_a_pose_escape():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_interception_error_cost
    p=dict(gravity=9.81,ball_radius=.02,racket_half_thickness=.001)
    r=dict(self_interception_error_per_s=1.,self_interception_error_scale_m=.1,self_interception_error_cap=25.)
    nominal=jnp.array([-.214,-.516,1.025]);ball=jnp.array([-.154,-.501,1.43]);velocity=jnp.array([0.,0.,0.])
    score=lambda site:self_interception_error_cost(ball,velocity,site,nominal,p,r)
    site=jnp.array([-.35,-.50,1.1]);gradient=np.asarray(jax.grad(score)(site))
    assert float(score(site))<-3. and gradient[0]>30. and gradient[2]==0.
    assert float(score(site.at[2].set(1.5)))==float(score(site))
    assert float(score(site.at[:2].set(ball[:2])))==pytest.approx(0.,abs=1e-10)
    assert float(score(site.at[0].set(-2.)))==pytest.approx(-25.)
    invalid_ball=ball.at[2].set(.5)
    fallback=self_interception_error_cost(invalid_ball,velocity,site,nominal,p,r)
    assert float(fallback)==float(score(site))
    disabled=dict(r,self_interception_error_per_s=0.)
    assert float(self_interception_error_cost(ball,velocity,site,nominal,p,disabled))==0.


@pytest.mark.parametrize('stage,phase,active,launched,enabled,scope,flight_id',[
    (8,0,True,True,True,'all',1),(8,0,False,False,True,'all',0),
    (9,0,False,False,False,'all',0),(9,0,True,True,True,'all',1),
    (FINAL_STAGE,1,True,True,False,'all',1),
    (FINAL_STAGE,0,True,True,True,'placed_first_flight',1),
    (FINAL_STAGE,0,True,True,False,'placed_first_flight',2),
    (8,0,True,True,False,'placed_first_flight',1)])
def test_self_interception_cost_changes_only_self_recovery_reward(stage,phase,active,launched,enabled,scope,flight_id):
    import jax.numpy as jnp
    from pathlib import Path
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    fixture,_=_two_arm_event_fixture()
    root=Path(__file__).resolve().parents[1]
    model,ids=build_model(root/'pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml',fixture.settings)
    env=TwoArmJuggling(model,ids,fixture.settings)
    state=env.reset(jnp.array(0),jnp.array(stage),stagger=False)
    ball=state.data.site_xpos[env.sites[0]]+jnp.array([.11,0.,.20])
    data=state.data.replace(qpos=state.data.qpos.at[env.ball_q:env.ball_q+3].set(ball),
        qvel=state.data.qvel.at[env.ball_dq:env.ball_dq+3].set(jnp.array([.1,0.,-1.])))
    state=state._replace(data=data,phase=jnp.array(phase),flight_phase=jnp.array(phase),
        elapsed_ticks=jnp.array(280),last_hit_ticks=jnp.array(280),flight_active=jnp.array(active),
        flight_ticks=jnp.array(200),flight_id=jnp.array(flight_id),
        launched=jnp.array(launched),next_arm=jnp.array(0))
    off=env.step(state,jnp.zeros(14),jnp.array(stage))
    env.r=dict(env.r,self_interception_error_per_s=1.,self_interception_error_scale_m=.1,
        self_interception_error_cap=25.,self_interception_error_scope=scope)
    on=env.step(state,jnp.zeros(14),jnp.array(stage))
    assert not bool(off[4]) and not bool(on[4])
    cost=float(on[5]['reward_self_interception_error'])
    assert (cost<0)==enabled
    assert float(on[3]-off[3])==pytest.approx(cost,abs=2e-5)
    for key in off[5].keys()-{'reward_self_interception_error'}:
        np.testing.assert_array_equal(off[5][key],on[5][key])
    np.testing.assert_array_equal(off[0].data.qpos,on[0].data.qpos)
    np.testing.assert_array_equal(off[0].data.qvel,on[0].data.qvel)
    np.testing.assert_array_equal(off[0].qref,on[0].qref)


@pytest.mark.parametrize('cost_kind',['lateral','height'])
@pytest.mark.parametrize('stage,phase,launched,eligible',[
    (8,0,False,True),(FINAL_STAGE,0,False,False),
    (FINAL_STAGE,0,True,True),(FINAL_STAGE,1,True,False),(BRIDGE_STAGE,1,True,False)])
def test_self_departure_error_cost_only_uses_causal_self_releases(stage,phase,launched,eligible,cost_kind):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_active=jnp.array(False),
        contact=jnp.array([True,False]),launched=jnp.array(launched),pass_started=jnp.array(False),
        last_hit_ticks=jnp.array(280),elapsed_ticks=jnp.array(280),flight_ticks=jnp.array(560))
    s.data.qpos=s.data.qpos.at[:3].set(env.nominal[0]+jnp.array([0.,0.,.05]))
    s.data.qvel=s.data.qvel.at[:3].set(jnp.array([.8,0.,2.]))
    before=env._events(s,*env.ball(s),stage)
    env.r=dict(env.r,**{f'self_departure_{cost_kind}_error_per_s':1.,
               f'self_departure_{cost_kind}_error_scale_m':.15,
               f'self_departure_{cost_kind}_error_cap':25.})
    after=env._events(s,*env.ball(s),stage)
    np.testing.assert_array_equal(before[1],after[1])
    for field in after[0]._fields:
        if field!='data':np.testing.assert_array_equal(getattr(before[0],field),getattr(after[0],field))
    extras={'reward_self_departure_lateral_error','reward_self_departure_height_error','self_departure_lateral_error_count',
            'self_departure_lateral_velocity_error_squared_sum'}
    for field in before[3].keys()-extras:np.testing.assert_array_equal(before[3][field],after[3][field])
    metric=f'reward_self_departure_{cost_kind}_error'
    assert float(after[3]['self_departure_lateral_error_count'])==float(eligible and cost_kind=='lateral')
    assert (float(after[3][metric])<0)==eligible
    held=env._events(s._replace(elapsed_ticks=jnp.array(9000)),*env.ball(s),stage)
    assert float(held[3][metric])==float(after[3][metric])
    duplicate=env._events(after[0],*env.ball(after[0]),stage)
    assert float(duplicate[3][metric])==0.
    if not launched:
        no_clock=env._events(s._replace(last_hit_ticks=jnp.array(0)),*env.ball(s),stage)
        assert float(no_clock[3][metric])==0.


@pytest.mark.parametrize('cost_kind',['lateral','height'])
def test_self_departure_error_cost_changes_reward_once_without_changing_physics(cost_kind):
    import jax.numpy as jnp
    from pathlib import Path
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    fixture,_=_two_arm_event_fixture()
    root=Path(__file__).resolve().parents[1]
    model,ids=build_model(root/'pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml',fixture.settings)
    env=TwoArmJuggling(model,ids,fixture.settings)
    state=env.reset(jnp.array(0),jnp.array(8),stagger=False)
    ball=state.data.site_xpos[env.sites[0]]+jnp.array([0.,0.,.05])
    data=state.data.replace(qpos=state.data.qpos.at[env.ball_q:env.ball_q+3].set(ball),
        qvel=state.data.qvel.at[env.ball_dq:env.ball_dq+3].set(jnp.array([.8,0.,2.])))
    state=state._replace(data=data,contact=jnp.array([True,False]),elapsed_ticks=jnp.array(280),
        last_hit_ticks=jnp.array(280),flight_active=jnp.array(False),flight_ticks=jnp.array(0),launched=jnp.array(False))
    off=env.step(state,jnp.zeros(14),jnp.array(8))
    env.r=dict(env.r,**{f'self_departure_{cost_kind}_error_per_s':1.,
        f'self_departure_{cost_kind}_error_scale_m':.15,
        f'self_departure_{cost_kind}_error_cap':25.})
    on=env.step(state,jnp.zeros(14),jnp.array(8))
    assert not bool(off[4]) and not bool(on[4])
    cost=float(on[5][f'reward_self_departure_{cost_kind}_error'])
    assert cost<0
    assert float(on[5]['self_departure_lateral_error_count'])==float(cost_kind=='lateral')
    assert float(on[3]-off[3])==pytest.approx(cost,abs=2e-5)
    np.testing.assert_array_equal(off[0].data.qpos,on[0].data.qpos)
    np.testing.assert_array_equal(off[0].data.qvel,on[0].data.qvel)
    np.testing.assert_array_equal(off[0].qref,on[0].qref)


def test_first_pass_trajectory_requires_both_height_and_landing_quality():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import first_pass_trajectory_reward
    r=dict(first_pass_trajectory_per_s=40.,final_departure_height_scale_m=.1,
           final_departure_landing_scale_m=.075)
    score=lambda h,e,valid=True:first_pass_trajectory_reward(h,e,valid,.28,1.425,r)
    assert float(score(1.425,0.))==pytest.approx(11.2)
    assert float(score(1.325,0.))==pytest.approx(5.6,rel=2e-6)
    assert float(score(1.425,.075))==pytest.approx(5.6,rel=2e-6)
    assert 0<float(score(1.415,.175))<2.
    assert 0<float(score(1.20,0.))<2.
    assert float(score(1.425,0.,False))==0.
    assert float(jax.grad(lambda e:score(1.425,e))(jnp.array(0.)))==0.
    assert float(jax.grad(lambda e:score(1.425,e))(jnp.array(.175)))<0.
    precise=dict(r,kernel_final=[.04,.04,.03,.004,.06])
    high_arc=first_pass_trajectory_reward(1.50,0.,True,.28,1.425,precise)
    near_target=first_pass_trajectory_reward(1.425,.075,True,.28,1.425,precise)
    assert float(high_arc)<float(near_target)
    plateau=dict(precise,first_pass_trajectory_height_mode='band')
    band_score=lambda h,e,valid=True:first_pass_trajectory_reward(h,e,valid,.28,1.425,plateau,band=(1.4,1.5))
    for h in (1.4,1.425,1.485,1.5):
        assert float(band_score(h,.075))==pytest.approx(5.6,rel=2e-6)
    assert float(band_score(1.37,.075))==pytest.approx(2.8,rel=2e-6)
    assert float(band_score(1.53,.075))==pytest.approx(2.8,rel=2e-6)
    assert float(band_score(1.485,.108))>float(band_score(1.444,.133))
    assert float(band_score(1.485,0.,False))==0.
    assert float(jax.grad(lambda h:band_score(h,.075))(jnp.array(1.485)))==0.
    assert float(jax.grad(lambda h:band_score(h,.075))(jnp.array(1.38)))>0.
    assert float(jax.grad(lambda e:band_score(1.485,e))(jnp.array(.133)))<0.
    with pytest.raises(ValueError,match='actual course height band'):
        first_pass_trajectory_reward(1.425,0.,True,.28,1.425,plateau)


def test_air_bridge_first_pass_and_full_task_pending_use_integer_deadlines():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    incoming=s._replace(pass_started=jnp.array(False),phase=jnp.array(1),contact=jnp.array([True,False]))
    for stage in (0,BRIDGE_STAGE):
        assert not bool(env.handoff_timed_out(incoming._replace(elapsed_ticks=jnp.array(800)),stage))
        assert bool(env.handoff_timed_out(incoming._replace(elapsed_ticks=jnp.array(801)),stage))
    pending=incoming._replace(stable_time_ticks=jnp.array(1000))
    assert not bool(env.handoff_timed_out(pending._replace(elapsed_ticks=jnp.array(1800)),FINAL_STAGE))
    assert bool(env.handoff_timed_out(pending._replace(elapsed_ticks=jnp.array(1801)),FINAL_STAGE))
    passing=s._replace(pass_started=jnp.array(True),last_hit_ticks=jnp.array(500))
    assert not bool(env.handoff_timed_out(passing._replace(elapsed_ticks=jnp.array(1300)),BRIDGE_STAGE))
    assert bool(env.handoff_timed_out(passing._replace(elapsed_ticks=jnp.array(1301)),BRIDGE_STAGE))


def test_bridge_coarse_gates_do_not_relax_the_final_task():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics
    env,_=_two_arm_event_fixture(None)
    z={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    z.update(episodes=60.,successes=60.,apex_sum=np.array([130.,150.]),apex_count=np.array([100.,100.]),
        apex_in_band=np.array([80.,80.]),center_sum=np.array([2.1,2.1]),center_count=np.array([100.,100.]))
    records=[{'update':u,'metrics':deepcopy(z)} for u in range(1,245)]
    m,complete,passed,_=window_statistics(records[:4],BRIDGE_STAGE,env.settings)
    assert complete and passed==m['curriculum/gates_total']==7
    assert 'task/startup/stable_success_rate' not in m
    m,complete,passed,_=window_statistics(records,FINAL_STAGE,env.settings)
    assert complete and passed==1 and m['curriculum/gates_total']==7


def test_bridge_apex_quality_override_preserves_other_scales_and_courses():
    import jax,jax.numpy as jnp
    env,_=_two_arm_event_fixture(None)
    original=[np.asarray(env.kernel(stage)).copy() for stage in range(FINAL_STAGE+1)]
    env.r=dict(env.r,bridge_apex_quality_scale_m=.03)
    kernel=jax.jit(env.kernel)
    for stage,previous in enumerate(original):
        expected=previous.copy()
        if stage==BRIDGE_STAGE:expected[2]=.03
        np.testing.assert_array_equal(kernel(jnp.array(stage)),expected)
    env.r=dict(env.r,bridge_apex_quality_scale_m=0.)
    for stage,previous in enumerate(original):np.testing.assert_array_equal(env.kernel(stage),previous)


@pytest.mark.parametrize('receiver',[0,1])
def test_bridge_apex_quality_override_prices_real_flight_height_symmetrically(receiver):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(receiver)
    s=s._replace(next_arm=jnp.array(receiver),flight_receiver=jnp.array(receiver),
                 flight_sender=jnp.array(1-receiver),handoffs=jnp.array(3))
    for height in (1.405,1.425):
        env.r=dict(env.r,bridge_apex_quality_scale_m=0.)
        old=env._events(s._replace(flight_height=jnp.array(height),flight_kernel=env.kernel(BRIDGE_STAGE)),
                        *env.ball(s),BRIDGE_STAGE)
        env.r=dict(env.r,bridge_apex_quality_scale_m=.03)
        new=env._events(s._replace(flight_height=jnp.array(height),flight_kernel=env.kernel(BRIDGE_STAGE)),
                        *env.ball(s),BRIDGE_STAGE)
        assert not bool(old[2]) and not bool(new[2])
        assert float(new[3]['handoffs'])==float(old[3]['handoffs'])==1.
        for name in ('apex_sum','apex_count','apex_in_band','center_sum','center_count'):
            np.testing.assert_array_equal(new[3][name],old[3][name])
        old_credit=float(old[3]['reward_handoff']);new_credit=float(new[3]['reward_handoff'])
        assert old_credit>0
        if height==1.425:assert new_credit==pytest.approx(old_credit,rel=1e-6)
        else:assert new_credit/old_credit==pytest.approx(np.exp(-(.02/.03)**2+(.02/.2)**2),rel=2e-5)


def test_bridge_apex_quality_override_changes_only_departure_reward_context():
    import jax.numpy as jnp
    env,s=_departure_exit_fixture(.01)
    old=env._events(s,*env.ball(s),BRIDGE_STAGE)
    env.r=dict(env.r,bridge_apex_quality_scale_m=.03)
    new=env._events(s,*env.ball(s),BRIDGE_STAGE)
    assert float(new[0].flight_kernel[2])==pytest.approx(.03)
    np.testing.assert_array_equal(new[0].flight_kernel[jnp.array([0,1,3,4])],old[0].flight_kernel[jnp.array([0,1,3,4])])
    for name in old[0]._fields:
        if name not in ('data','flight_kernel'):np.testing.assert_array_equal(getattr(new[0],name),getattr(old[0],name))
    for name in old[3]:np.testing.assert_array_equal(new[3][name],old[3][name])
    assert float(new[1])==float(old[1]) and bool(new[2])==bool(old[2])


def test_low_self_catch_has_time_credit_without_fake_or_repeated_contacts():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
        flight_phase=jnp.array(0),flight_height=jnp.array(1.17),flight_kernel=env.kernel(8),
        flight_ticks=jnp.array(200),pass_started=jnp.array(False))
    arrived,reward,wrong,m=env._events(s,*env.ball(s),8)
    assert not bool(wrong) and float(m['self_hits'])==1 and float(m['handoffs'])==0
    # A real centered catch still has native-centering feedback when its apex
    # is low. Precision-height credit stays separate from the broad lift term.
    assert float(m['reward_self_center'])==pytest.approx(.2*env.r['self_bounce_per_s']*.75)
    assert float(m['reward_self_precision_height'])<1e-20
    assert float(m['reward_self'])==pytest.approx(float(m['reward_self_center']+m['reward_self_precision_height']))
    assert float(m['reward_self_sustain'])==pytest.approx(.2*env.r['self_sustain_per_s'])
    assert float(m['reward_self_height'])==pytest.approx(.2*env.r['self_height_per_s']/(1+((1.17-1.425)/.15)**2),rel=1e-5)
    assert float(reward)==pytest.approx(float(m['reward_self']+m['reward_self_sustain']+m['reward_self_height']))
    _,repeat,wrong,m=env._events(arrived,*env.ball(arrived),8)
    assert not bool(wrong) and float(repeat)==0 and float(m['reward_self_sustain'])==0
    assert float(m['reward_self_height'])==0
    assert float(m['reward_self_center'])==float(m['reward_self_precision_height'])==0
    # Initial resting contact and too-short recontacts are not genuine catches.
    initial=s._replace(flight_active=jnp.array(False),launched=jnp.array(False))
    _,credit,wrong,m=env._events(initial,*env.ball(initial),8)
    assert not bool(wrong) and float(credit)==0 and float(m['reward_self_sustain'])==0
    assert float(m['self_center_count'])==0 and float(m['reward_self_height'])==0
    assert float(m['reward_self_center'])==float(m['reward_self_precision_height'])==0
    short=s._replace(flight_ticks=jnp.array(10))
    _,credit,wrong,m=env._events(short,*env.ball(short),8)
    assert bool(wrong) and float(credit)==0 and float(m['reward_self_sustain'])==0
    assert float(m['reward_self_center'])==float(m['reward_self_precision_height'])==0
    # A wrong-arm contact never receives startup time credit.
    wrong_arm=s._replace(next_arm=jnp.array(1))
    _,credit,wrong,m=env._events(wrong_arm,*env.ball(wrong_arm),8)
    assert bool(wrong) and float(credit)==0 and float(m['reward_self_sustain'])==0
    assert float(m['reward_self_center'])==float(m['reward_self_precision_height'])==0
    # Splitting one real airborne second into shorter valid flights earns
    # exactly the same sustain credit, without a fixed per-hit payment.
    for ticks in (50,100,200,500):
        _,_,_,m=env._events(s._replace(flight_ticks=jnp.array(ticks)),*env.ball(s),8)
        assert float(m['reward_self_sustain'])/(ticks*.001)==pytest.approx(env.r['self_sustain_per_s'])


def test_fifth_stable_apex_keeps_current_flight_right_receiver_then_starts_pass():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
                 flight_phase=jnp.array(0),apex_seen=jnp.array(False),stable_count=jnp.array(4),
                 pass_started=jnp.array(False),flight_id=jnp.array(6),elapsed_ticks=jnp.array(3000))
    s.data.qvel=s.data.qvel.at[2].set(-.01)
    stable,_,wrong,_=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),FINAL_STAGE)
    assert not bool(wrong) and int(stable.phase)==1
    assert int(stable.next_arm)==0 and int(stable.flight_receiver)==0 and int(stable.flight_phase)==0
    credit=env.startup_transition_credit(s,stable,FINAL_STAGE,jnp.array(False))
    assert float(credit)==300.
    assert float(env.startup_transition_credit(s,stable,FINAL_STAGE,jnp.array(True)))==0
    assert float(env.startup_transition_credit(s,stable,9,jnp.array(False)))==0
    assert float(env.startup_transition_credit(stable,stable,FINAL_STAGE,jnp.array(False)))==0
    assert not bool(env.completion(stable,FINAL_STAGE,jnp.array(False))[0])
    assert float(env.completion(stable,FINAL_STAGE,jnp.array(False))[1])==0
    env.r=dict(env.r,self_contact_center_excess_cost=2.5)
    stable.data.contact.dist=jnp.array([-.001])
    stable.data.contact.pos=stable.data.contact.pos.at[0,0].add(.020)
    arrived,_,wrong,events=env._events(stable,*env.ball(stable),FINAL_STAGE)
    assert not bool(wrong) and not bool(arrived.flight_active)
    assert float(events['self_center_count'])==1.
    assert float(events['self_center_sum'])>0.
    assert float(events['reward_self_contact_center_excess'])<0.
    np.testing.assert_array_equal(events['center_count'],np.zeros(2))
    np.testing.assert_array_equal(events['center_sum'],np.zeros(2))
    assert float(events['handoffs'])==0.
    _,_,_,repeat=env._events(arrived,*env.ball(arrived),FINAL_STAGE)
    assert float(repeat['reward_self_contact_center_excess'])==0.
    arrived.data.contact.dist=jnp.array([1.])
    arrived.data.qpos=arrived.data.qpos.at[2].set(env.nominal[0,2]+.1)
    arrived.data.qvel=arrived.data.qvel.at[2].set(2.)
    launched,_,wrong,_=env._events(arrived,*env.ball(arrived),FINAL_STAGE)
    assert bool(launched.pass_started) and bool(launched.flight_active)
    assert int(launched.next_arm)==1 and int(launched.flight_receiver)==1 and int(launched.flight_phase)==1
    assert float(env.startup_transition_credit(arrived,launched,FINAL_STAGE,jnp.array(False)))==0


@pytest.mark.parametrize("missing",["height","centering","fifth_apex","valid_window","deadline"])
def test_final_startup_cannot_collect_transition_credit_without_true_stability(missing):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
        flight_phase=jnp.array(0),apex_seen=jnp.array(False),stable_count=jnp.array(4),
        pass_started=jnp.array(False),elapsed_ticks=jnp.array(3000))
    changes={"height":dict(flight_height=jnp.array(1.38)),
             "centering":dict(stable_ecc=jnp.full(5,.006),flight_ecc=jnp.array(.006)),
             "fifth_apex":dict(stable_count=jnp.array(3)),
             "valid_window":dict(stable_valid=jnp.zeros(5)),
             "deadline":dict(elapsed_ticks=jnp.array(10001))}
    s=s._replace(**changes[missing]);s.data.qvel=s.data.qvel.at[2].set(-.01)
    ns,_,_,_=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),FINAL_STAGE)
    assert int(ns.phase)==0 and not bool(ns.pass_started)
    assert float(env.startup_transition_credit(s,ns,FINAL_STAGE,jnp.array(False)))==0


def test_two_arm_contact_quality_uses_actual_flight_and_time_weighting():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import flight_quality
    env,_=_two_arm_event_fixture(None)
    q=flight_quality(1.425,0.,0.,env.nominal[0],env.nominal[0],env.kernel(0),1.425)
    assert float(q)==pytest.approx(1.)
    # Equal-quality one second of flight earns the same main reward at any rate.
    for duration in (.1,.2,.5):assert 8*duration*float(q)/duration==pytest.approx(8.)
    off=flight_quality(1.425,.03,.03,env.nominal[0],env.nominal[0],env.kernel(0),1.425)
    assert float(off)==pytest.approx(np.exp(-1),rel=1e-6)


@pytest.mark.parametrize("stage,phase,bonus",[(0,1,0.),(8,0,0.),(9,0,.5),(FINAL_STAGE,0,.5),(FINAL_STAGE,1,0.)])
def test_autonomous_launch_bonus_is_never_paid_for_air_deliveries(stage,phase,bonus):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_active=jnp.array(False),
                 contact=jnp.array([True,False]),pass_started=jnp.array(False),launched=jnp.array(False))
    s.data.qpos=s.data.qpos.at[2].set(env.nominal[0,2]+.1)
    s.data.qvel=s.data.qvel.at[2].set(2.)
    launched,reward,wrong,m=env._events(s,*env.ball(s),stage)
    assert bool(launched.launched) and not bool(wrong)
    assert float(reward)==pytest.approx(bonus)
    assert float(m["reward_launch"])==pytest.approx(bonus)
    _,repeat,_,m=env._events(launched,*env.ball(launched),stage)
    assert float(repeat)==0 and float(m["reward_launch"])==0


def test_contact_hysteresis_releases_far_backside_but_keeps_soft_contact():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.environment import retained_contact
    env,_=_two_arm_event_fixture(None)
    local=jnp.array([[0.,0.,-.10],[0.,0.,.017],[0.,0.,.03],[.12,0.,.01]])
    mask=retained_contact(local,jnp.ones(4,dtype=bool),env.p,env.t)
    np.testing.assert_array_equal(np.asarray(mask),[False,True,False,False])


def test_first_placed_apex_is_measured_once_and_survives_later_self_returns():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.environment import TaskState
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),flight_phase=jnp.array(0),
        flight_id=jnp.array(1),flight_height=jnp.array(1.173),apex_seen=jnp.array(False))
    s.data.qpos=s.data.qpos.at[2].set(1.173)
    s.data.qvel=s.data.qvel.at[2].set(-.01)
    measured,_,wrong,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),9)
    assert not bool(wrong)
    assert float(measured.first_launch_height)==pytest.approx(1.173)
    assert float(m['first_launch_apex_count'])==1 and float(m['first_launch_apex_in_band'])==0
    _,_,_,repeat=env._events(measured,*env.ball(measured),9)
    assert float(repeat['first_launch_apex_count'])==0
    later=measured._replace(flight_id=jnp.array(2),flight_height=jnp.array(1.425),apex_seen=jnp.array(False))
    later.data.qpos=later.data.qpos.at[2].set(1.425)
    returned,_,_,m=env._events(later,env.ball(later)[0],jnp.array([0.,0.,.01]),9)
    assert float(m['self_apex_count'])==1 and float(m['first_launch_apex_count'])==0
    assert float(returned.first_launch_height)==pytest.approx(1.173)
    for state,stage in ((s,8),(s._replace(flight_active=jnp.array(False)),9),
                        (s._replace(flight_phase=jnp.array(1)),FINAL_STAGE)):
        measured,_,_,m=env._events(state,env.ball(state)[0],jnp.array([0.,0.,.01]),stage)
        assert float(measured.first_launch_height)==0 and float(m['first_launch_apex_count'])==0
    # Positional historical state objects remain inspectable; execution still
    # rejects their old observation schema instead of silently continuing.
    assert float(TaskState(*s[:-2]).first_launch_height)==0
    assert float(TaskState(*measured[:-1]).reference_history)==0


def test_optional_first_launch_quality_is_disabled_and_retains_its_event_contract():
    import jax
    from pingpong_controller.tasks.two_arm_juggling.rewards import preparation_launch_quality_reward
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    env,_=_two_arm_event_fixture(None)
    assert env.r['self_preparation_launch_quality_bonus']==0
    validate_config(env.settings)
    scale=env.r['self_preparation_launch_height_scale_m'];gain=300.
    assert float(preparation_launch_quality_reward(1.425,True,9,1.425,0.,scale))==0
    credit=lambda h,success=True,stage=9:preparation_launch_quality_reward(h,success,stage,1.425,gain,scale)
    low=float(credit(1.173));good=float(credit(1.425))
    assert 0<low<float(credit(1.4))<good==gain
    assert float(credit(1.7))<good and float(jax.grad(credit)(1.173))>0
    for height in (1.173,1.425,1.7):
        assert float(credit(height,False))==0
        assert float(credit(height,True,8))==float(credit(height,True,FINAL_STAGE))==0
    for missing in (0.,-1.,float('nan'),float('inf')):assert float(credit(missing))==0
    # This is additional to the original success bonus, never a discount that
    # could make a failed ten-second guidance loop preferable to a low-first win.
    assert env.r['self_preparation_success_bonus']+low>env.r['self_preparation_success_bonus']
    for key,invalids in (('self_preparation_launch_quality_bonus',(-1.,float('inf'),float('nan'))),
                        ('self_preparation_launch_height_scale_m',(0.,-1.,float('inf'),float('nan')))):
        for invalid in invalids:
            with pytest.raises(ValueError,match='first-launch quality'):
                validate_config(dict(env.settings,reward=dict(env.r,**{key:invalid})))


def test_preparation_precision_credit_aligns_terminal_preference_without_changing_task_rules():
    from copy import deepcopy
    from pathlib import Path
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import preparation_precision_credit
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    from pingpong_controller.training.config import Experiment
    base=6000.;fraction=.3;scale=.003;target=.003
    credit=lambda ecc:preparation_precision_credit(base,ecc,target,fraction,scale)
    assert float(credit(.002))==float(credit(.003))==base
    assert 5000<float(credit(.0055))<float(credit(.004))<base
    assert float(jax.grad(credit)(.004))<0
    assert float(preparation_precision_credit(base,.0055,target,0.,scale))==base
    # A half-second faster, coarse stable window used to beat a precise one
    # on completion credit alone. The candidate reverses that preference.
    early=.9995**round(2.4/.005);later=.9995**round(2.9/.005)
    assert base*early>base*later
    assert float(credit(.003))*later>float(credit(.0055))*early
    env,s=_two_arm_event_fixture(None)
    env.settings=deepcopy(env.settings)
    env.settings['curriculum']['center_final_m']=target
    env.r=dict(env.r,self_preparation_success_bonus=base,
        self_preparation_precision_fraction=fraction,self_preparation_precision_scale_m=scale)
    ready=s._replace(phase=jnp.asarray(0),stable_count=jnp.asarray(5),stable_valid=jnp.ones(5),
        stable_ecc=jnp.full(5,.0055),elapsed_ticks=jnp.asarray(3000),stable_time_ticks=jnp.asarray(0))
    succeeded,paid=env.completion(ready,8,jnp.asarray(False))
    assert bool(succeeded) and float(paid)==pytest.approx(float(credit(.0055)))
    assert not bool(env.completion(ready._replace(stable_count=jnp.asarray(4)),8,jnp.asarray(False))[0])
    assert float(env.completion(ready,8,jnp.asarray(True))[1])==0
    for stage in (FINAL_STAGE,FINAL_STAGE+1):
        passed=ready._replace(phase=jnp.asarray(1),stable_time_ticks=jnp.asarray(3000))
        assert float(env.startup_transition_credit(ready,passed,stage,jnp.asarray(False)))==pytest.approx(float(paid))
        assert float(env.startup_transition_credit(passed,passed,stage,jnp.asarray(False)))==0
        assert float(env.startup_transition_credit(ready,passed,stage,jnp.asarray(True)))==0
    # No autonomous transition height participates in this credit.
    low=ready._replace(stable_count=jnp.asarray(0),stable_valid=jnp.zeros(5),first_launch_height=jnp.asarray(1.14))
    assert float(env.completion(low,9,jnp.asarray(False))[1])==0
    cfg=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    candidate=deepcopy(cfg);candidate['reward']['self_preparation_precision_fraction']=fraction
    validate_config(candidate)
    candidate['reward']['self_preparation_precision_fraction']=.8
    with pytest.raises(ValueError,match='Actual stable preparation'):validate_config(candidate)


@pytest.mark.parametrize("stage",[8,9])
def test_self_preparation_requires_five_actual_apices_without_starting_passing(stage):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
        flight_phase=jnp.array(0),apex_seen=jnp.array(False),stable_count=jnp.array(4),
        pass_started=jnp.array(False),elapsed_ticks=jnp.array(3000),flight_id=jnp.array(6 if stage==9 else 5))
    s.data.qvel=s.data.qvel.at[2].set(-.01)
    assert not bool(env.goal_reached(s,stage))
    stable,_,wrong,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    assert not bool(wrong) and int(stable.phase)==0 and int(stable.next_arm)==0
    assert not bool(stable.pass_started) and bool(env.goal_reached(stable,stage))
    assert float(m['self_apex_count'])==1 and float(m['self_apex_sum'])==pytest.approx(1.425)
    np.testing.assert_array_equal(m['apex_count'],[0,0])
    _,_,_,duplicate=env._events(stable,*env.ball(stable),stage)
    assert float(duplicate['self_apex_count'])==0
    success,bonus=env.completion(stable,stage,jnp.array(False))
    assert bool(success) and float(bonus)==env.r['self_preparation_success_bonus']
    assert float(env.completion(stable,stage,jnp.array(True))[1])==0
    assert not bool(env.completion(stable,stage,jnp.array(True))[0])
    # Deadline is inclusive for a fifth real apex, but never permits a late one.
    assert bool(env.goal_reached(stable._replace(elapsed_ticks=jnp.array(10000)),stage))
    assert not bool(env.goal_reached(stable._replace(elapsed_ticks=jnp.array(10001)),stage))
    assert not bool(env.goal_reached(stable._replace(stable_valid=jnp.zeros(5)),stage))
    assert not bool(env.goal_reached(stable._replace(stable_ecc=jnp.full(5,.006)),stage))
    # A low first launch does not disqualify a later genuine stable window.
    assert bool(env.goal_reached(stable._replace(first_launch_height=jnp.array(1.206)),stage))
    assert not bool(env.goal_reached(stable,FINAL_STAGE))
    assert float(env.completion(stable,FINAL_STAGE,jnp.array(False))[1])==0
    low,_,_,m=env._events(s._replace(flight_height=jnp.array(1.38)),env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    assert int(low.stable_count)==0 and not bool(env.goal_reached(low,stage))
    assert float(m['self_apex_count'])==1 and float(m['self_apex_in_band'])==0
    # A reset ball at its apex has no real outgoing flight and cannot add a hit.
    initial=s._replace(flight_active=jnp.array(False),launched=jnp.array(False),stable_count=jnp.array(0))
    initial,_,_,m=env._events(initial,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    assert float(m['self_apex_count'])==0 and int(initial.stable_count)==0


@pytest.mark.parametrize('stage',[9,FINAL_STAGE,FINAL_STAGE+1])
def test_v321_launch_ramp_excludes_three_transitions_then_requires_five_steady_apices(stage):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_apex_target
    env,s=_two_arm_event_fixture(None)
    env.t=dict(env.t,startup_apex_schedule_m=[1.14,1.249,1.4,1.425])
    for index,expected in enumerate(env.t['startup_apex_schedule_m']):
        assert float(self_apex_target(index,stage,env.t,departure=True))==pytest.approx(expected)
        assert float(self_apex_target(index+1,stage,env.t))==pytest.approx(expected)
    assert float(self_apex_target(0,8,env.t,departure=True))==pytest.approx(1.425)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
        flight_phase=jnp.array(0),flight_sender=jnp.array(0),stable_count=jnp.array(0),
        stable_heights=jnp.zeros(5),stable_ecc=jnp.zeros(5),stable_valid=jnp.zeros(5),
        stable_time_ticks=jnp.array(0),pass_started=jnp.array(False),elapsed_ticks=jnp.array(1000))
    s.data.qvel=s.data.qvel.at[2].set(-.01)
    for flight_id in range(1,9):
        # Even an in-band transition must not help the five-bounce window.
        height=1.425 if flight_id!=1 else 1.14
        s=s._replace(flight_id=jnp.array(flight_id),flight_height=jnp.array(height),flight_ecc=jnp.array(.001),
                     apex_seen=jnp.array(False),flight_active=jnp.array(True),elapsed_ticks=s.elapsed_ticks+500)
        s,_,wrong,metrics=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
        assert not bool(wrong)
        assert int(s.stable_count)==max(0,flight_id-3)
        assert float(metrics['self_transition_apex_count'])==float(flight_id<=3)
        assert float(metrics['self_apex_count'])==float(flight_id>3)
        assert int(s.phase)==int(stage>=FINAL_STAGE and flight_id==8)
    assert int(s.stable_time_ticks)>0


def test_preparation_gate_counts_keep_transient_diagnostics_and_require_complete_evidence():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count
    env,_=_two_arm_event_fixture(None)
    z={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    z.update(episodes=17.,successes=17.,self_apex_sum=142.5,self_apex_count=100.,
             self_apex_in_band=100.,self_center_sum=.4,self_center_count=100.,
             startup_stable_count=17.,startup_stable_apex_sum=17*5*1.425,
             startup_stable_apex_count=17*5.,startup_stable_apex_in_band=17*5.)
    records=[{'update':u,'metrics':deepcopy(z)} for u in range(1,13)]
    for stage in (8,9):
        m,complete,passed,rank=window_statistics(records,stage,env.settings)
        expected=4 if stage==8 else 2
        assert complete and passed==gate_count(stage)==m['curriculum/gates_total']==expected
        assert rank[0]==stage and rank[1]==1. and m['task/right_self/apex_mean_m']==pytest.approx(1.425)
        assert ('gates/right_self_apex_mean/value' in m)==(stage==8)
        assert m['gates/right_eccentricity_mean/value']==pytest.approx(.004)
        assert not window_statistics(records[:-1],stage,env.settings)[1]
        fewer=deepcopy(records)
        for row in fewer:row['metrics']['episodes']=16.;row['metrics']['successes']=16.
        assert not window_statistics(fewer,stage,env.settings)[1]

        missing=deepcopy(records)
        for row in missing:row['metrics']['startup_stable_apex_count']=0.
        m,complete,passed,rank=window_statistics(missing,stage,env.settings)
        assert not complete and passed==0 and rank is None and m['curriculum/gates_total']==expected
        hole=deepcopy(records);hole[5]['update']+=1
        assert not window_statistics(hole,stage,env.settings)[1]
    # The final stage still demands its whole window and both real directions.
    final=[{'update':u,'metrics':deepcopy(z)} for u in range(1,245)]
    for row in final:
        row['metrics'].update(startup_stable_count=17.,startup_stable_time_sum_s=51.)
    m,complete,passed,rank=window_statistics(final,FINAL_STAGE,env.settings)
    assert not complete and passed==0 and rank is None and m['curriculum/gates_total']==7
    assert m['task/startup/stable_success_rate']==1.
    assert m['task/startup/stable_time_mean_s']==3.


@pytest.mark.parametrize('motion_metric,squared_field',[
    ('passing_idle_angular_rms_deg_s','passing_idle_angular_velocity_squared_s'),
    ('passing_waiting_angular_rms_deg_s','passing_waiting_angular_velocity_squared_s'),
    ('passing_right_angular_rms_deg_s','passing_right_angular_velocity_squared_s'),
    ('passing_left_angular_rms_deg_s','passing_left_angular_velocity_squared_s')])
def test_final_motion_gates_require_measured_evidence_in_the_same_window(motion_metric,squared_field):
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count
    env,_=_two_arm_event_fixture(None)
    settings=deepcopy(env.settings)
    settings['curriculum']['window_updates'][-1]=4
    settings['curriculum']['motion_limits']={motion_metric:30.,'startup_left_displacement_rms_m':.01}
    values={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    values.update(episodes=100.,successes=100.,apex_count=np.array([100.,100.]),
                  apex_sum=np.array([142.5,142.5]),apex_in_band=np.array([100.,100.]),
                  center_count=np.array([100.,100.]),center_sum=np.array([.1,.1]),
                  passing_idle_motion_exposure_s=1.,passing_idle_angular_velocity_squared_s=np.deg2rad(20.)**2,
                  passing_waiting_motion_exposure_s=1.,passing_waiting_angular_velocity_squared_s=np.deg2rad(20.)**2,
                  startup_left_motion_exposure_s=1.,startup_left_displacement_squared_s=.005**2)
    values[squared_field]=np.deg2rad(20.)**2
    rows=[{'update':i,'metrics':deepcopy(values)} for i in range(4)]
    metrics,complete,passed,rank=window_statistics(rows,11,settings)
    assert complete and passed==gate_count(11,settings)==9 and rank[1]==1.
    settings['curriculum'].update(success_rate=.95,final_success_rate=1.)
    rows[-1]['metrics']['successes']=99.
    separated=window_statistics(rows,11,settings)[0]
    assert separated['gates/episode_success/threshold']==1. and not separated['gates/episode_success/passed']
    rows[-1]['metrics']['successes']=100.
    assert metrics['gates/'+motion_metric+'/value']==pytest.approx(20.)
    assert metrics['task/window/passing/waiting_angular_velocity_rms_deg_s']==pytest.approx(20.)
    # Pool squared motion and its own exposure, rather than averaging RMS
    # numbers from unequal-sized startup/steady cohorts.
    unequal=deepcopy(rows)
    unequal[-1]['metrics']['passing_waiting_motion_exposure_s']=4.
    unequal[-1]['metrics']['passing_waiting_angular_velocity_squared_s']=4.*np.deg2rad(10.)**2
    measured=window_statistics(unequal,11,settings)[0]
    assert measured['task/window/passing/waiting_angular_velocity_rms_deg_s']==pytest.approx(np.sqrt((3*20.**2+4*10.**2)/7))
    if 'waiting' in motion_metric:
        for row in rows:row['metrics']['passing_idle_angular_velocity_squared_s']=np.deg2rad(1000.)**2
        assert window_statistics(rows,11,settings)[2]==9
    rows[-1]['metrics'][squared_field]=np.deg2rad(100.)**2
    assert window_statistics(rows,11,settings)[2]==8
    for row in rows:del row['metrics']['startup_left_displacement_squared_s']
    metrics,complete,passed,_=window_statistics(rows,11,settings)
    assert complete and passed==7 and not metrics['gates/startup_left_displacement_rms_m/valid']


def test_final_startup_center_gate_cannot_be_hidden_by_precise_passing_or_rehearsal():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count
    env,_=_two_arm_event_fixture(None);settings=deepcopy(env.settings)
    settings['curriculum'].update(startup_center_final_gate=True,center_final_m=.003)
    settings['curriculum']['window_updates'][-1]=4
    values={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    values.update(episodes=100.,successes=100.,apex_count=np.array([100.,100.]),
        apex_sum=np.array([142.5,142.5]),apex_in_band=np.array([100.,100.]),
        center_count=np.array([100.,100.]),center_sum=np.array([.1,.1]),
        self_center_count=100.,self_center_sum=.2)
    rows=[{'update':i,'metrics':deepcopy(values)} for i in range(4)]
    metrics,complete,passed,rank=window_statistics(rows,11,settings)
    assert complete and passed==gate_count(11,settings)==8 and rank[1]==1.
    assert metrics['gates/startup_self_eccentricity_mean/value']==pytest.approx(.002)
    rows[-1]['metrics']['self_center_sum']=.8
    metrics,complete,passed,rank=window_statistics(rows,11,settings)
    assert complete and passed==7 and not metrics['gates/startup_self_eccentricity_mean/passed']
    assert metrics['gates/right_eccentricity_mean/passed'] and metrics['gates/left_eccentricity_mean/passed']
    for row in rows:
        row['metrics']['self_center_count']=0.
        row['metrics']['rehearsal_self_center_count']=1e6
    metrics,complete,passed,rank=window_statistics(rows,11,settings)
    assert not complete and passed==0 and rank is None and metrics['curriculum/gates_total']==8
    assert not metrics['gates/startup_self_eccentricity_mean/valid']


def test_all_motion_gates_require_their_own_exposure_and_cannot_silently_drop():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count
    from pingpong_controller.tasks.two_arm_juggling.spec import MOTION_LIMIT_METRICS
    env,_=_two_arm_event_fixture(None);settings=deepcopy(env.settings)
    settings['curriculum']['window_updates'][-1]=4
    settings['curriculum']['motion_limits']={name:1. for name in MOTION_LIMIT_METRICS}
    z={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    z.update(episodes=100.,successes=100.,apex_count=np.array([100.,100.]),
             apex_sum=np.array([142.5,142.5]),apex_in_band=np.array([100.,100.]),
             center_count=np.array([100.,100.]),center_sum=np.array([.1,.1]))
    for numerator,denominator,scale in MOTION_LIMIT_METRICS.values():
        z[denominator]=1.;z[numerator]=(.5/scale)**2
    rows=[{'update':i,'metrics':deepcopy(z)} for i in range(4)]
    all_count=7+len(MOTION_LIMIT_METRICS)
    assert window_statistics(rows,11,settings)[2]==gate_count(11,settings)==all_count
    for name,(numerator,denominator,_) in MOTION_LIMIT_METRICS.items():
        missing=deepcopy(rows)
        for row in missing:row['metrics'][denominator]=0.
        metrics,complete,passed,rank=window_statistics(missing,11,settings)
        assert complete and passed<all_count and rank[1]<1.
        assert not metrics['gates/'+name+'/valid']


def test_low_startup_apices_do_not_relax_stable_episode_or_final_passing_gates():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics
    env,_=_two_arm_event_fixture(None)
    z={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    # Twenty low transition apices plus five real stable apices per episode.
    z.update(episodes=20.,successes=20.,self_apex_sum=167.04,self_apex_count=120.,
             self_apex_in_band=100.,self_center_sum=.4,self_center_count=100.,
             startup_stable_count=20.,startup_stable_apex_sum=142.5,
             startup_stable_apex_count=100.,startup_stable_apex_in_band=100.)
    records=[{'update':u,'metrics':deepcopy(z)} for u in range(1,13)]
    m,complete,passed,rank=window_statistics(records,9,env.settings)
    assert complete and passed==m['curriculum/gates_total']==2 and rank[1]==1.
    assert m['task/right_self/apex_mean_m']==pytest.approx(1.392)
    assert m['task/right_self/apex_band_fraction']==pytest.approx(5/6)
    assert not any(k.startswith('gates/right_self_apex_') for k in m)
    # Success remains the native ten-second/five-stable-apex condition; neither
    # a low success rate nor poor true contact centering can be waived.
    bad=deepcopy(records)
    for row in bad:row['metrics']['successes']=18.
    assert window_statistics(bad,9,env.settings)[2]==1
    for row in bad:row['metrics']['successes']=20.;row['metrics']['self_center_sum']=.6
    assert window_statistics(bad,9,env.settings)[2]==1
    # Air-delivery preparation follows the same transition/stable distinction.
    m,complete,passed,rank=window_statistics(records,8,env.settings)
    assert complete and passed==4 and rank[1]==1.
    assert m['gates/right_self_apex_mean/value']==pytest.approx(1.425)
    assert m['gates/right_self_apex_band_fraction/value']==1.
    assert m['task/right_self/apex_mean_m']==pytest.approx(1.392)
    corrupt=deepcopy(records)
    for row in corrupt:row['metrics']['startup_stable_apex_in_band']=98.
    assert window_statistics(corrupt,8,env.settings)[2]==3
    z.update(apex_sum=np.array([142.5,142.5]),apex_count=np.array([100.,100.]),
             apex_in_band=np.array([100.,100.]),center_sum=np.array([.4,.4]),
             center_count=np.array([100.,100.]))
    final=[{'update':u,'metrics':deepcopy(z)} for u in range(1,245)]
    m,complete,passed,rank=window_statistics(final,FINAL_STAGE,env.settings)
    assert complete and passed==m['curriculum/gates_total']==7
    for row in final:row['metrics']['apex_in_band'][0]=98.
    m,complete,passed,rank=window_statistics(final,FINAL_STAGE,env.settings)
    assert complete and passed==6 and m['curriculum/gates_total']==7
    assert not m['gates/right_to_left_apex_band_fraction/passed']


def test_self_height_credit_has_a_low_arc_gradient_and_preparation_cannot_farm_timeout():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    env,s=_two_arm_event_fixture(0)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
        flight_phase=jnp.array(0),flight_kernel=env.kernel(8),pass_started=jnp.array(False))
    def credit(h,ticks=200):
        return env._events(s._replace(flight_height=h,flight_ticks=jnp.array(ticks)),*env.ball(s),8)[3]['reward_self_height']
    assert float(jax.grad(credit)(1.11))>.5
    assert float(credit(1.425))>float(credit(1.2))>float(credit(1.11))>0
    for ticks in (50,100,200,500):
        assert float(credit(1.2,ticks))/(ticks*.001)==pytest.approx(float(credit(1.2))/.2,rel=1e-6)
    assert float(credit(1.425,10))==0
    maximum_rate=sum(env.r[k] for k in ('flight_guidance_per_s','self_receiving_guidance_per_s',
        'self_bounce_per_s','self_sustain_per_s','self_height_per_s','self_velocity_guidance_per_s'))
    failed_upper=maximum_rate*env.t['startup_timeout_s']+env.r['startup_lift_progress_gain']+env.r['launch_bonus']-env.r['failure_cost']
    assert env.r['self_preparation_success_bonus']>failed_upper
    unsafe=dict(env.settings,reward=dict(env.r,self_preparation_success_bonus=failed_upper))
    with pytest.raises(ValueError,match='Actual stable preparation'):validate_config(unsafe)


def test_completed_self_quality_keeps_native_center_and_precision_gradients_independent():
    import jax
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_flight_reward
    env,_=_two_arm_event_fixture(None)
    def reward(h,e,duration=.56):
        return self_flight_reward(h,e,e,env.kernel(8),1.425,duration,
            env.r['self_bounce_per_s'],env.r['self_center_scale_m'],env.r['self_quality_weights'])
    total,center,precise=reward(1.17,.04)
    assert float(center)>0 and float(precise)<1e-20
    assert float(reward(1.17,.035)[0])>float(total)
    assert float(jax.grad(lambda e:reward(1.17,e)[0])(.04)) < -1.
    # Tight height feedback remains present even with a badly eccentric hit.
    assert float(reward(1.425,.06)[2])>float(reward(1.48,.06)[2])
    assert float(jax.grad(lambda h:reward(h,.06)[0])(1.415))>1.
    for duration in (.04,.2,.56):
        total,center,precise=reward(1.425,0.,duration)
        assert float(total)==pytest.approx(duration*env.r['self_bounce_per_s'])
        assert float(total)==pytest.approx(float(center+precise))
    assert float(reward(1.42,.03,.1)[0]+reward(1.42,.03,.2)[0])==pytest.approx(float(reward(1.42,.03,.3)[0]))


def test_synthetic_vertical_self_delivery_gets_preparation_guidance_without_fake_flights():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_active=jnp.array(False),launched=jnp.array(False))
    site=env.nominal[0];ball=site+jnp.array([0.,0.,.4]);v=jnp.zeros(3);normal=jnp.array([0.,0.,1.])
    def score(stage,contact=False):
        return receiving_guidance(s._replace(contact=jnp.array([contact,False])),ball,v,site,normal,env.nominal,stage,env.t,env.p,env.r)[0]
    assert float(score(8))>0 and float(score(8,True))==0
    assert float(score(9))==float(score(FINAL_STAGE))==0


def test_missing_outgoing_flight_cannot_refresh_progress_by_same_arm_recontact():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    s=s._replace(flight_active=jnp.array(False),pass_started=jnp.array(True),launched=jnp.array(True),
                 contact=jnp.zeros(2,dtype=bool),last_hit_ticks=jnp.array(100))
    arrived,reward,wrong,m=env._events(s,*env.ball(s),1)
    assert bool(wrong) and float(reward)==0 and float(m["handoffs"])==0
    assert int(arrived.last_hit_ticks)==100
    np.testing.assert_array_equal(np.asarray(m["center_count"]),[0,0])
    # The one initial incoming catch remains legal and never creates a handoff.
    initial=s._replace(launched=jnp.array(False),pass_started=jnp.array(False))
    arrived,_,wrong,m=env._events(initial._replace(elapsed_ticks=jnp.array(900)),*env.ball(initial),1)
    assert not bool(wrong) and float(m["handoffs"])==0
    assert int(arrived.last_hit_ticks)==100


@pytest.mark.parametrize('launch_z',[1.026,1.108,1.25])
def test_passing_departure_tolerance_tracks_capture_distance_and_preserves_self(launch_z):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity,departure_velocity_quality
    env,_=_two_arm_event_fixture(None)
    reward=dict(env.r,passing_departure_xy_scale_m=.075)
    ball=jnp.array([-.335,-.529,launch_z]);target=env.nominal[1]+jnp.array([0.,0.,.021])
    desired,duration=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    quality=lambda dx,passing=True:departure_velocity_quality(ball,desired.at[0].add(dx/duration),target,1.425,env.p,reward,passing=passing)[0]
    assert float(quality(0.))==pytest.approx(1.)
    assert float(quality(.075))==pytest.approx(.5,abs=1e-6)
    assert float(quality(.15))==pytest.approx(.2,abs=1e-6)
    assert float(jax.grad(quality)(.15))<0
    # Neither self-discovery nor the native Euclidean diagnostic changes.
    actual=desired+jnp.array([-.3,-.1,.05])
    old=departure_velocity_quality(ball,actual,target,1.425,env.p,env.r)
    own=departure_velocity_quality(ball,actual,target,1.425,env.p,reward)
    passing=departure_velocity_quality(ball,actual,target,1.425,env.p,reward,passing=True)
    np.testing.assert_array_equal(own,old)
    assert float(passing[1])==float(old[1]) and float(passing[0])<float(old[0])
    self_reward = dict(reward, self_departure_xy_scale_m=.05)
    misplaced = desired.at[0].add(.05 / duration)
    tightened = departure_velocity_quality(ball, misplaced, target, 1.425, env.p, self_reward)
    assert float(tightened[0]) == pytest.approx(.5, abs=1e-6)
    np.testing.assert_array_equal(departure_velocity_quality(ball, actual, target, 1.425, env.p, self_reward, passing=True), passing)


def test_departure_quality_measures_opposite_arm_without_avoidable_contact_cost():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity,departure_velocity_quality
    env,s=_two_arm_event_fixture(None)
    ball=env.nominal[1]+jnp.array([0.,0.,.021]);target=env.nominal[0]+jnp.array([0.,0.,.021])
    desired,duration=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    assert float(desired[0])<0 and float(desired[2])>0
    quality,error=departure_velocity_quality(ball,desired,target,1.425,env.p,env.r)
    assert float(quality)==pytest.approx(1.) and float(error)==pytest.approx(0.)
    bad=jnp.array([-1.8,-1.2,2.])
    worse,_=departure_velocity_quality(ball,bad,target,1.425,env.p,env.r)
    assert 0<float(worse)<.5
    s=s._replace(next_arm=jnp.array(0),flight_active=jnp.array(False),contact=jnp.array([True,False]))
    s.data.qpos=s.data.qpos.at[2].set(env.nominal[0,2]+.1)
    s.data.qvel=s.data.qvel.at[2].set(-1.)
    state,reward,_,m=env._events(s,*env.ball(s),1)
    assert not bool(state.flight_active) and float(m["departure_error_sum"][0])>0
    assert float(reward)==0 and float(m["reward_launch"])==0


def test_receiving_normal_follows_pass_impulse_and_guides_misses_before_contact():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity,receiving_normal_quality
    env,_=_two_arm_event_fixture(None)
    for arm in (0,1):
        receiver=env.nominal[arm]+jnp.array([0.,0.,.021])
        target=env.nominal[1-arm]+jnp.array([0.,0.,.021])
        outgoing,_=nominal_flight_velocity(receiver,target,1.425,9.81,.01)
        incoming=-outgoing
        normal=(outgoing-incoming)/jnp.linalg.norm(outgoing-incoming)
        # The ideal normal redirects an equal-speed elastic incoming pass.
        reflected=incoming-2*jnp.dot(incoming,normal)*normal
        np.testing.assert_allclose(np.asarray(reflected),np.asarray(outgoing),atol=1e-6)
        ball=receiver.at[2].set(1.1)
        velocity=incoming.at[2].set(-jnp.sqrt(2*9.81*(1.425-1.1)))
        quality,angle,valid=receiving_normal_quality(ball,velocity,normal,receiver,target,1.425,env.p,env.r)
        assert bool(valid) and float(quality)==pytest.approx(1.,abs=1e-6)
        assert float(angle)<.05
        # A steeply turned receiving face has lower interception quality.
        tilted=jnp.array([jnp.sign(normal[0])*jnp.sqrt(.75),0.,.5])
        miss,_,_=receiving_normal_quality(ball,velocity,tilted,receiver,target,1.425,env.p,env.r)
        assert float(miss)<float(quality)
        assert abs(float(normal[0]))>.2  # The target is not a horizontal reference.
        # No receiving credit on the rising departure or an invalid arc.
        rate,_,valid=receiving_normal_quality(receiver,outgoing,tilted,receiver,target,1.425,env.p,env.r)
        assert not bool(valid) and float(rate)==0.
        rate,_,valid=receiving_normal_quality(receiver.at[2].add(-1.),jnp.zeros(3),tilted,receiver,target,1.425,env.p,env.r)
        assert not bool(valid) and float(rate)==0.
        late=receiver.at[2].add(-.04)
        _,_,valid=receiving_normal_quality(late,incoming,normal,receiver,target,1.425,env.p,env.r)
        assert bool(valid),"Ducking below the nominal plane must not disable receiving guidance"


def test_self_receiving_guidance_has_correct_target_and_no_held_ball_credit():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0))
    site=env.nominal[0];ball=site+jnp.array([0.,0.,.25]);v=jnp.array([0.,0.,-1.])
    normal=jnp.array([0.,0.,1.])
    def guide(state,position=site,n=normal):
        return receiving_guidance(state,ball,v,position,n,env.nominal,8,env.t,env.p,env.r)
    good,angle,enabled,err,valid=guide(s)
    assert bool(enabled) and bool(valid)
    assert float(good)==pytest.approx(env.r['self_receiving_guidance_per_s'])
    assert float(angle)==pytest.approx(0.) and float(err)<1e-7
    # The measured 10 cm miss retains discovery feedback, while moving the
    # paddle under the ball and correcting its normal both improve the score.
    missed,_,_,err,_=guide(s,site+jnp.array([.1,0.,0.]))
    assert 0<float(missed)<float(good) and float(err)==pytest.approx(.1,abs=1e-6)
    tilted=jnp.array([.4,0.,np.sqrt(.84)])
    assert float(guide(s,n=tilted)[0])<float(good)
    assert float(guide(s._replace(flight_active=jnp.array(False)))[0])==0
    assert float(guide(s._replace(contact=jnp.array([True,False])))[0])==0


def test_self_interception_improves_when_chasing_a_feasible_off_nominal_ball():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0))
    nominal=env.nominal[0]
    # A measured failure mode: the ball lands 13 cm away, while a 6 cm
    # correction remains within the nominal workspace and on the right side.
    ball=nominal+jnp.array([.13,0.,.25]);v=jnp.array([0.,0.,-1.]);normal=jnp.array([0.,0.,1.])
    def score(offset):
        site=nominal.at[0].add(offset)
        return receiving_guidance(s,ball,v,site,normal,env.nominal,8,env.t,env.p,env.r)[0]
    scores=np.asarray([score(x) for x in (0.,.02,.04,.06)])
    assert np.all(np.diff(scores)>0)
    assert float(jax.grad(score)(0.))>0
    # The remaining shared nominal-region preference must not undo recovery.
    region_increase=.5*env.r['region_cost_per_s']*(.06/env.r['region_xy_cost_scale_m'])**2
    assert float(scores[-1]-scores[0])>region_increase


def test_startup_recovery_guides_a_high_invalid_plane_back_to_nominal_pose():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0))
    nominal=env.nominal[0];ball=nominal+jnp.array([0.,0.,.11]);v=jnp.array([0.,0.,-.8])
    normal=jnp.array([0.,0.,1.])
    def score(site,ball=ball,v=v):
        return receiving_guidance(s,ball,v,site,normal,env.nominal,8,env.t,env.p,env.r)
    high=nominal+jnp.array([0.,0.,.12])
    bad,_,enabled,_,valid=score(high)
    good,_,_,_,_=score(nominal)
    assert bool(enabled) and not bool(valid)
    assert float(bad)>0 and float(good-bad)>1.5
    # Preparation starts immediately after a real high launch, before its
    # descent enters the passing-only 0.35-second receiving window.
    early=score(nominal,nominal+jnp.array([0.,0.,.025]),jnp.array([0.,0.,2.7]))
    assert bool(early[2]) and float(early[0])>0


def test_startup_progress_rewards_correct_landing_without_repeated_bonus():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_lift_progress,startup_trajectory_quality
    env,_=_two_arm_event_fixture(None);nominal=env.nominal[0]
    ball=nominal+jnp.array([0.,0.,.025]);v=jnp.array([.6,.4,2.]);scale=env.r['self_intercept_scale_m']
    quality=lambda vx:startup_trajectory_quality(ball,v.at[0].set(vx),nominal,env.p,scale)
    assert float(jax.grad(quality)(.6))<0
    wrong=float(quality(.6));correct=float(startup_trajectory_quality(ball,jnp.array([0.,0.,2.]),nominal,env.p,scale))
    assert 0<wrong<.2 and correct==pytest.approx(1.)
    placed=float(nominal[2])+.021;predicted=float(ball[2])+2.**2/(2*9.81);gain=env.r['startup_lift_progress_gain']
    peak,r1=startup_lift_progress(0.,predicted,placed,1.425,True,gain,wrong)
    peak,r2=startup_lift_progress(peak,predicted,placed,1.425,True,gain,correct)
    _,r3=startup_lift_progress(peak,predicted,placed,1.425,True,gain,wrong)
    assert float(r2)>float(r1) and float(r3)==0
    assert float(r1+r2)<=gain






def test_first_handoff_center_has_a_broad_gradient_and_requires_real_first_catch():
    from types import SimpleNamespace
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import first_handoff_center_reward
    r=dict(first_handoff_center_per_s=200.,first_handoff_center_scale_m=.04)
    s=SimpleNamespace(phase=1,handoffs=0,flight_sender=0,flight_age=.56)
    score=lambda ecc,state=s,stage=FINAL_STAGE,cross=True:first_handoff_center_reward(state,stage,cross,ecc,r,.8)
    assert float(score(0.))==pytest.approx(112.)
    assert float(score(.04))==pytest.approx(56.)
    assert 0<float(score(.075))<float(score(.05))<float(score(.025))<float(score(.003))
    assert float(jax.grad(score)(jnp.array(.05)))<0.
    assert float(score(.05,cross=False))==0.
    for field,value in [('phase',0),('handoffs',1),('flight_sender',1)]:
        assert float(score(.05,SimpleNamespace(**dict(vars(s),**{field:value}))))==0.
    for stage in (0,7,8,9):assert float(score(.05,stage=stage))==0.
    for stage in (BRIDGE_STAGE,BRIDGE_STAGE+1,FINAL_STAGE):assert float(score(.05,stage=stage))>0.
    assert float(score(0.,SimpleNamespace(**dict(vars(s),flight_age=10.))))==pytest.approx(160.)


def test_first_handoff_center_settles_once_preserves_contact_and_exempts_low_startup_and_rehearsal():
    import jax,jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    s.data.contact.pos=s.data.contact.pos.at[0,0].add(.05)
    s.data.qpos=s.data.qpos.at[0].add(.05)
    old=env._events(s,*env.ball(s),FINAL_STAGE)
    env.r=dict(env.r,first_handoff_center_per_s=200.,first_handoff_center_scale_m=.04,
               handoff_apex_floor_enabled=True)
    new=env._events(s,*env.ball(s),FINAL_STAGE)
    expected=112/(1+(.05/.04)**2)
    assert not bool(new[2]) and float(new[3]['handoffs'])==1.
    assert float(new[3]['reward_first_handoff_center'])==pytest.approx(expected,rel=2e-6)
    assert float(new[1]-old[1])==pytest.approx(expected,rel=2e-6)
    for a,b in zip(jax.tree_util.tree_leaves(old[0]),jax.tree_util.tree_leaves(new[0])):
        np.testing.assert_array_equal(a,b)
    for key in old[3]:
        if key!='reward_first_handoff_center':np.testing.assert_array_equal(old[3][key],new[3][key])
    again=env._events(new[0],*env.ball(new[0]),FINAL_STAGE)
    assert float(again[3]['reward_first_handoff_center'])==0.
    low=s._replace(flight_height=jnp.array(1.39))
    assert float(env._events(low,*env.ball(low),FINAL_STAGE)[3]['reward_first_handoff_center'])==0.
    assert float(env._events(s,*env.ball(s),7)[3]['reward_first_handoff_center'])==0.
    startup=s._replace(phase=jnp.array(0))
    assert float(env._events(startup,*env.ball(startup),FINAL_STAGE)[3]['reward_first_handoff_center'])==0.


def test_bootstrap_handoff_progress_is_finite_and_requires_real_return_evidence():
    from types import SimpleNamespace
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_handoff_progress_reward
    r=dict(bootstrap_handoff_progress_per_s=300.,bootstrap_handoff_progress_limit=8)
    s=SimpleNamespace(phase=jnp.array(1),handoffs=jnp.array(1),flight_age=jnp.array(.56))
    score=lambda state=s,stage=BRIDGE_STAGE,cross=True:bootstrap_handoff_progress_reward(state,stage,cross,r,.8)
    assert float(score())==pytest.approx(168.,abs=2e-5)
    assert float(score(cross=False))==0.
    assert float(score(SimpleNamespace(**dict(vars(s),phase=0))))==0.
    for n in (0,8,9,100):
        assert float(score(SimpleNamespace(**dict(vars(s),handoffs=n))))==0.
    for stage in (0,7,8,9):assert float(score(stage=stage))==0.
    for stage in (BRIDGE_STAGE,BRIDGE_STAGE+1,BRIDGE_STAGE+2):assert float(score(stage=stage))>0.
    assert float(score(SimpleNamespace(**dict(vars(s),flight_age=10.))))==pytest.approx(240.)
    assert float(bootstrap_handoff_progress_reward(s,BRIDGE_STAGE,True,{},.8))==0.
    centered=SimpleNamespace(**dict(vars(s),flight_ecc=jnp.array(.003)))
    settings=dict(r,bootstrap_handoff_center_scale_m=.04)
    weighted=lambda source,arrival,cross=True:bootstrap_handoff_progress_reward(
        SimpleNamespace(**dict(vars(centered),flight_ecc=source)),BRIDGE_STAGE,cross,
        settings,.8,receiver_ecc=arrival)
    assert float(weighted(0.,0.))==pytest.approx(float(score()))
    expected=168*np.exp(-.5*(.003/.04)**2)*np.exp(-.5*(.005/.04)**2)
    assert float(weighted(.003,.005))==pytest.approx(expected,rel=1e-6)
    assert 0<float(weighted(.075,.075))<float(weighted(.04,.04))<float(weighted(.003,.005))
    assert float(weighted(.003,.005,cross=False))==0.
    with pytest.raises(ValueError,match='native arrival'):
        bootstrap_handoff_progress_reward(centered,BRIDGE_STAGE,True,settings,.8)


def test_bootstrap_handoff_progress_settles_once_without_changing_contact_or_flight_state():
    import jax,jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    s=s._replace(next_arm=jnp.array(0),flight_sender=jnp.array(1),flight_receiver=jnp.array(0),handoffs=jnp.array(1))
    old=env._events(s,*env.ball(s),BRIDGE_STAGE)
    env.r=dict(env.r,bootstrap_handoff_progress_per_s=300.,bootstrap_handoff_progress_limit=8)
    new=env._events(s,*env.ball(s),BRIDGE_STAGE)
    assert not bool(new[2]) and float(new[3]['handoffs'])==1.
    assert float(new[3]['reward_bootstrap_handoff_progress'])==pytest.approx(168.,abs=2e-5)
    assert float(new[1]-old[1])==pytest.approx(168.,abs=2e-5)
    for field in s._fields:
        for a,b in zip(jax.tree_util.tree_leaves(getattr(old[0],field)),jax.tree_util.tree_leaves(getattr(new[0],field))):
            np.testing.assert_array_equal(a,b)
    for k in old[3]:
        if k!='reward_bootstrap_handoff_progress':np.testing.assert_array_equal(old[3][k],new[3][k])
    env.r=dict(env.r,bootstrap_handoff_center_scale_m=.04)
    weighted=env._events(s,*env.ball(s),BRIDGE_STAGE)
    arrival=float(new[3]['center_sum'][0]/new[3]['center_count'][0])
    expected=168*np.exp(-.5*(float(s.flight_ecc)/.04)**2)*np.exp(-.5*(arrival/.04)**2)
    assert float(weighted[3]['reward_bootstrap_handoff_progress'])==pytest.approx(expected,rel=1e-6)
    assert float(weighted[1]-old[1])==pytest.approx(expected,rel=1e-6)
    for a,b in zip(jax.tree_util.tree_leaves(old[0]),jax.tree_util.tree_leaves(weighted[0])):
        np.testing.assert_array_equal(a,b)
    env.r=dict(env.r,bootstrap_handoff_center_scale_m=0.)
    _,duplicate,wrong,m=env._events(new[0],*env.ball(new[0]),BRIDGE_STAGE)
    assert not bool(wrong) and float(duplicate)==0. and float(m['reward_bootstrap_handoff_progress'])==0.
    invalid=s._replace(next_arm=jnp.array(1))
    _,_,wrong,m=env._events(invalid,*env.ball(invalid),BRIDGE_STAGE)
    assert bool(wrong) and float(m['reward_bootstrap_handoff_progress'])==0.


def test_bootstrap_receiving_kernel_resolves_small_errors_only_on_first_left_approach():
    from types import SimpleNamespace
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_receiving_normal_quality
    state=SimpleNamespace(phase=jnp.array(1),pass_started=jnp.array(True),handoffs=jnp.array(0),next_arm=jnp.array(1))
    settings=dict(bootstrap_receiving_normal_sigma_deg=3.)
    def old(angle):return jnp.cos(jnp.deg2rad(angle))**2
    def score(angle,s=state,stage=BRIDGE_STAGE,approaching=True):
        return bootstrap_receiving_normal_quality(old(angle),angle,approaching,s,stage,settings)
    assert float(old(5.))==pytest.approx(.9924039,rel=1e-6)
    assert float(score(0.))==1. and float(score(3.))==pytest.approx(np.exp(-.5),rel=1e-6)
    assert float(score(5.))==pytest.approx(np.exp(-.5*(5/3)**2),rel=1e-6)
    assert abs(float(jax.grad(score)(5.)))>40*abs(float(jax.grad(old)(5.)))
    assert float(score(5.,approaching=False))==0.
    for changed in ({'phase':0},{'pass_started':False},{'handoffs':1},{'handoffs':2},{'next_arm':0}):
        other=SimpleNamespace(**dict(vars(state),**changed))
        np.testing.assert_array_equal(score(5.,s=other),old(5.))
    np.testing.assert_array_equal(score(5.,stage=7),old(5.))
    for stage in (BRIDGE_STAGE,BRIDGE_STAGE+1,BRIDGE_STAGE+2):
        assert 0<float(score(5.,stage=stage))<1.
    np.testing.assert_array_equal(bootstrap_receiving_normal_quality(old(5.),5.,True,state,BRIDGE_STAGE,{}),old(5.))


def test_bootstrap_receiving_long_tail_retains_far_field_and_near_field_feedback():
    from types import SimpleNamespace
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_receiving_normal_quality
    state=SimpleNamespace(phase=jnp.array(1),pass_started=jnp.array(True),handoffs=jnp.array(0),next_arm=jnp.array(1))
    def old(angle):return jnp.clip(jnp.cos(jnp.deg2rad(angle)),0.,1.)**2
    def evaluate(angle,kind,width):
        return bootstrap_receiving_normal_quality(old(angle),angle,True,state,BRIDGE_STAGE,
            dict(bootstrap_receiving_normal_kernel=kind,bootstrap_receiving_normal_sigma_deg=width))
    tail=lambda angle:evaluate(angle,'cauchy',5.)
    narrow=lambda angle:evaluate(angle,'gaussian',3.)
    for angle in (0.,3.,5.,14.,20.,90.,120.):
        assert 0<=float(tail(angle))<=float(old(angle))
        assert float(tail(angle))==pytest.approx(float(old(angle)/(1+(angle/5)**2)),rel=1e-6)
    assert float(tail(0.))==1.
    assert abs(float(jax.grad(tail)(5.)))>30*abs(float(jax.grad(old)(5.)))
    assert abs(float(jax.grad(tail)(14.)))>100*abs(float(jax.grad(narrow)(14.)))
    np.testing.assert_array_equal(bootstrap_receiving_normal_quality(old(14.),14.,True,state,7,
        dict(bootstrap_receiving_normal_kernel='cauchy',bootstrap_receiving_normal_sigma_deg=5.)),old(14.))


def test_bootstrap_receiving_kernel_preserves_intercept_timing_and_rate_cap():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance,nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(1),next_arm=jnp.array(1),pass_started=jnp.array(True),
        handoffs=jnp.array(0),flight_active=jnp.array(True),contact=jnp.zeros(2,bool))
    offset=jnp.array([0.,0.,.021]);receiver=env.nominal[1]+offset;target=env.nominal[0]+offset
    ball=receiver+jnp.array([0.,0.,.25]);velocity=jnp.array([.4,0.,-1.])
    incoming=velocity.at[2].set(-jnp.sqrt(velocity[2]**2+2*env.p['gravity']*(ball[2]-receiver[2])))
    outgoing,_=nominal_flight_velocity(receiver,target,1.425,env.p['gravity'],.01)
    desired=outgoing-incoming;desired/=jnp.linalg.norm(desired)
    angle=jnp.deg2rad(5.);rotation=jnp.array([[jnp.cos(angle),0.,jnp.sin(angle)],[0.,1.,0.],[-jnp.sin(angle),0.,jnp.cos(angle)]])
    normal=rotation@desired
    r=dict(env.r,passing_alignment_lead_s=.8,passing_alignment_floor=.5)
    old=receiving_guidance(s,ball,velocity,env.nominal[1],normal,env.nominal,BRIDGE_STAGE,env.t,env.p,r)
    new=receiving_guidance(s,ball,velocity,env.nominal[1],normal,env.nominal,BRIDGE_STAGE,env.t,env.p,
        dict(r,bootstrap_receiving_normal_sigma_deg=3.))
    assert bool(old[2]) and 0<float(new[0])<float(old[0])<=r['receiving_guidance_per_s']
    np.testing.assert_allclose(new[1:],old[1:],rtol=1e-6)
    expected_ratio=np.exp(-.5*(float(old[1])/3)**2)/np.cos(np.deg2rad(float(old[1])))**2
    assert float(new[0]/old[0])==pytest.approx(expected_ratio,rel=2e-6)
    strong=receiving_guidance(s,ball,velocity,env.nominal[1],normal,env.nominal,BRIDGE_STAGE,env.t,env.p,
        dict(r,bootstrap_receiving_normal_sigma_deg=3.,bootstrap_receiving_guidance_per_s=80.))
    assert float(strong[0])==pytest.approx(40*float(new[0]),rel=2e-6)
    assert float(strong[0])<=80.
    np.testing.assert_array_equal(strong[1:],new[1:])
    for stage,state in ((7,s),(BRIDGE_STAGE,s._replace(handoffs=jnp.array(2))),
                        (BRIDGE_STAGE,s._replace(phase=jnp.array(0)))):
        a=receiving_guidance(state,ball,velocity,env.nominal[1],normal,env.nominal,stage,env.t,env.p,r)
        b=receiving_guidance(state,ball,velocity,env.nominal[1],normal,env.nominal,stage,env.t,env.p,
            dict(r,bootstrap_receiving_normal_sigma_deg=3.,bootstrap_receiving_guidance_per_s=80.))
        np.testing.assert_array_equal(a,b)


def test_bootstrap_receiving_assistance_rejects_uncaught_reward_farming():
    from pathlib import Path
    from pingpong_controller.training.config import Experiment
    path=Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml'
    old=Experiment.load(path).training
    receiving=['training.reward.bootstrap_receiving_guidance_per_s=80.0',
        'training.reward.bootstrap_receiving_normal_sigma_deg=5.0',
        'training.reward.bootstrap_receiving_normal_kernel="cauchy"']
    with pytest.raises(ValueError,match='uncaught-delivery'):
        Experiment.load(path,overrides=receiving)
    c=Experiment.load(path,overrides=receiving+['training.reward.failure_cost=100.0',
        'training.reward.safety_failure_cost=150.0']).training
    for field in ('control','physics','curriculum'):assert c[field]==old[field]
    for field in ('self_failure_cost','self_safety_failure_cost'):assert c['reward'][field]==old['reward'][field]
    assert c['reward']['failure_cost']==100. and c['reward']['safety_failure_cost']==150.


def test_passing_receiving_guidance_preserves_existing_product_and_widths():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import (
        receiving_guidance,receiving_normal_quality,receiving_intercept_quality)
    env,s=_two_arm_event_fixture(None)
    offset=jnp.array([0.,0.,.021]);s=s._replace(next_arm=jnp.array(0))
    site=env.nominal[0]+jnp.array([.02,0.,0.]);ball=env.nominal[0]+jnp.array([0.,0.,.25])
    v=jnp.array([.2,0.,-1.]);normal=jnp.array([0.,0.,1.])
    for stage in (0,5,6,8):
        rate,angle,enabled,error,valid=receiving_guidance(s,ball,v,site,normal,env.nominal,stage,env.t,env.p,env.r)
        align,old_angle,approaching=receiving_normal_quality(ball,v,normal,env.nominal[0]+offset,
            env.nominal[1]+offset,1.425,env.p,env.r)
        scale=env.r['receiver_intercept_final_scale_m'] if stage>=6 else env.r['receiver_intercept_scale_m']
        intercept,old_error,old_valid=receiving_intercept_quality(ball,v,site,normal,env.p,
            dict(env.r,receiver_intercept_scale_m=scale),.8)
        np.testing.assert_allclose([rate,angle,error],[2*align*intercept,old_angle,old_error],rtol=1e-6)
        assert bool(enabled)==bool(approaching) and bool(valid)==bool(old_valid)


def test_interception_uses_actual_tilted_plane_and_does_not_hide_invalid_faces():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_intercept_quality
    env,_=_two_arm_event_fixture(None)
    site=env.nominal[1]
    normal=jnp.array([.25,-.1,1.]);normal=normal/jnp.linalg.norm(normal)
    point=site+.021*normal
    velocity=jnp.array([.2,.1,-1.]);time=.2
    ball=point-velocity*time+jnp.array([0.,0.,.5*9.81*time*time])
    quality,error,valid=receiving_intercept_quality(ball,velocity,site,normal,env.p,env.r,.8)
    assert bool(valid) and float(error)<1e-6 and float(quality)==pytest.approx(1.)
    # Correct normal alone cannot hide a 15 cm tangential receiver displacement.
    tangent=jnp.array([normal[2],0.,-normal[0]]);tangent/=jnp.linalg.norm(tangent)
    quality,error,valid=receiving_intercept_quality(ball,velocity,site+.15*tangent,normal,env.p,env.r,.8)
    assert bool(valid) and float(error)==pytest.approx(.15,abs=1e-6)
    assert float(quality)==pytest.approx(.1,rel=1e-6)
    # Vertical racket planes use the finite linear root rather than divide by nz.
    quality,error,valid=receiving_intercept_quality(jnp.array([.2,0.,1.2]),jnp.array([-1.,0.,0.]),
        jnp.array([0.,0.,1.]),jnp.array([1.,0.,0.]),env.p,env.r,.8)
    assert bool(valid) and np.isfinite(float(quality)) and np.isfinite(float(error))
    quality,_,valid=receiving_intercept_quality(ball,velocity,site,-normal,env.p,env.r,.8)
    assert not bool(valid) and float(quality)==0.
    quality,_,valid=receiving_intercept_quality(ball,velocity,site,normal,env.p,env.r,.05)
    assert not bool(valid) and float(quality)==0.


@pytest.mark.parametrize('racket_velocity',[(1.2,-.4,.5),(-.8,.5,-.2)])
def test_moving_racket_interception_matches_known_center_and_relative_motion(racket_velocity):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_intercept_quality
    env,_=_two_arm_event_fixture(None)
    normal=jnp.array([.25,-.1,1.]);normal/=jnp.linalg.norm(normal)
    site=env.nominal[1];velocity=jnp.array([-.3,.1,-1.]);site_velocity=jnp.array(racket_velocity)
    time=.15
    # Construct a real ballistic path through the translating face center.
    ball=site+site_velocity*time+.021*normal-velocity*time+jnp.array([0.,0.,.5*9.81*time*time])
    intercept=jax.jit(lambda b,v,p,n,pv:receiving_intercept_quality(b,v,p,n,env.p,env.r,.8,site_velocity=pv))
    quality,error,valid=intercept(ball,velocity,site,normal,site_velocity)
    assert bool(valid) and float(error)<1e-6 and float(quality)==pytest.approx(1.)
    _,stationary_error,_=intercept(ball,velocity,site,normal,jnp.zeros(3))
    assert float(stationary_error)>.05
    # A common horizontal velocity does not change relative interception.
    common=jnp.array([.6,-.2,0.])
    other=intercept(ball,velocity+common,site,normal,site_velocity+common)
    for a,b in zip((quality,error,valid),other):
        np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=1e-6)


def test_zero_racket_velocity_preserves_stationary_interception_and_invalid_cases():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_intercept_quality
    env,_=_two_arm_event_fixture(None)
    site=env.nominal[1];normal=jnp.array([.25,-.1,1.]);normal/=jnp.linalg.norm(normal)
    cases=[(site+jnp.array([.02,0.,.25]),jnp.array([.2,.1,-1.]),normal,.8),
           (site+jnp.array([.02,0.,.25]),jnp.array([.2,.1,-1.]),-normal,.8),
           (site+jnp.array([.02,0.,.25]),jnp.array([.2,.1,-1.]),normal,.01)]
    for ball,velocity,n,horizon in cases:
        old=receiving_intercept_quality(ball,velocity,site,n,env.p,env.r,horizon)
        zero=receiving_intercept_quality(ball,velocity,site,n,env.p,env.r,horizon,site_velocity=jnp.zeros(3))
        for a,b in zip(old,zero):np.testing.assert_array_equal(np.asarray(a),np.asarray(b))


def test_startup_guidance_ignores_passing_racket_motion_prediction():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,state=_two_arm_event_fixture(None)
    state=state._replace(phase=jnp.array(0),flight_active=jnp.array(True),
        contact=jnp.array([False,False]),next_arm=jnp.array(0))
    ball=env.nominal[0]+jnp.array([0.,0.,.25]);velocity=jnp.array([.2,0.,-1.]);normal=jnp.array([0.,0.,1.])
    for stage in (8,9,FINAL_STAGE):
        old=receiving_guidance(state,ball,velocity,env.nominal[0],normal,env.nominal,stage,env.t,env.p,env.r)
        moving=receiving_guidance(state,ball,velocity,env.nominal[0],normal,env.nominal,stage,env.t,env.p,env.r,
            site_velocity=jnp.array([1.,-.4,.3]))
        for a,b in zip(old,moving):np.testing.assert_array_equal(np.asarray(a),np.asarray(b))


def test_timed_vertical_bridge_continues_beyond_first_right_return():
    from copy import deepcopy
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    env.settings=deepcopy(env.settings)
    env.settings['curriculum']['durations_s'][BRIDGE_STAGE]=5.
    s=s._replace(phase=jnp.array(1),pass_started=jnp.array(True),handoffs=jnp.array(2),
                 pass_start_ticks=jnp.array(100),elapsed_ticks=jnp.array(1500),last_hit_ticks=jnp.array(1500))
    assert not bool(env.goal_reached(s,BRIDGE_STAGE))
    assert not bool(env.goal_reached(s._replace(handoffs=jnp.array(3)),BRIDGE_STAGE))
    assert not bool(env.goal_reached(s._replace(elapsed_ticks=jnp.array(5099)),BRIDGE_STAGE))
    end=s._replace(elapsed_ticks=jnp.array(5100),last_hit_ticks=jnp.array(5000),handoffs=jnp.array(9))
    assert bool(env.goal_reached(end,BRIDGE_STAGE))
    assert not bool(env.goal_reached(end._replace(pass_started=jnp.array(False)),BRIDGE_STAGE))
    assert not bool(env.goal_reached(end._replace(handoffs=jnp.array(1)),BRIDGE_STAGE))
    assert not bool(env.completion(end,BRIDGE_STAGE,jnp.array(True))[0])
    assert bool(env.handoff_timed_out(end._replace(last_hit_ticks=jnp.array(4299)),BRIDGE_STAGE))
    # The original single round-trip course keeps its two actual arrivals.
    assert bool(env.goal_reached(s,0))


def test_round_trip_requires_two_real_handoffs_and_timed_goal_uses_integer_ticks():
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    s=s._replace(flight_id=jnp.array(1))
    arrived,_,wrong,_=env._events(s,*env.ball(s),0)
    assert not bool(wrong) and int(arrived.handoffs)==1
    assert not bool(env.goal_reached(arrived,0))
    arrived.data.contact.dist=jnp.array([1.])
    arrived.data.qpos=arrived.data.qpos.at[2].set(env.nominal[1,2]+.1)
    arrived.data.qvel=arrived.data.qvel.at[2].set(2.)
    released,_,wrong,m=env._events(arrived,*env.ball(arrived),0)
    assert not bool(wrong) and not bool(env.goal_reached(released,0))
    assert int(released.handoffs)==1 and int(released.flight_id)==2
    assert float(m["handoffs"])==0 and float(m["departure_quality_sum"][1])>0
    np.testing.assert_array_equal(np.asarray(m["flights_launched"]),[0,1])
    assert not bool(env.goal_reached(released._replace(handoffs=jnp.array(0)),0))
    released=released._replace(flight_ticks=jnp.array(560),flight_height=jnp.array(1.425))
    released.data.qpos=released.data.qpos.at[:3].set(env.nominal[0]+jnp.array([0.,0.,.021]))
    released.data.qvel=released.data.qvel.at[2].set(-1.)
    released.data.contact.dist=jnp.array([-.001]);released.data.contact.geom2=jnp.array([1])
    released.data.contact.pos=env.nominal[0][None,:]
    returned,_,wrong,m=env._events(released,*env.ball(released),0)
    assert not bool(wrong) and int(returned.handoffs)==2 and bool(env.goal_reached(returned,0))
    assert float(m["handoffs"])==1
    timed=released._replace(pass_start_ticks=jnp.array(200),elapsed_ticks=jnp.array(2199))
    assert not bool(env.goal_reached(timed,1))
    assert bool(env.goal_reached(timed._replace(elapsed_ticks=jnp.array(2200)),1))
    assert not bool(env.goal_reached(timed._replace(elapsed_ticks=jnp.array(2200),pass_started=jnp.array(False)),1))


@pytest.mark.parametrize('angle_deg',[0.,16.,24.])
def test_passing_region_rewards_share_the_ball_center_target_and_preserve_startup(angle_deg):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    env.r=dict(env.r,passing_region_reference='ball_contact',final_handoff_reward='separable',
               final_handoff_quality_weights=[0.,0.,0.,0.,1.])
    angle=np.deg2rad(angle_deg)
    rotations=jnp.asarray([[[np.cos(a),0.,np.sin(a)],[0.,1.,0.],[-np.sin(a),0.,np.cos(a)]] for a in (angle,-angle)])
    s.data.site_xmat=rotations
    target=env.region_reference(s)
    gap=env.p['ball_radius']+env.p['racket_half_thickness']
    ball_target=env.nominal+jnp.array([0.,0.,gap])
    np.testing.assert_allclose(target+gap*rotations[:,:,2],ball_target,atol=1e-7)
    np.testing.assert_array_equal(env.region_reference(s._replace(phase=jnp.asarray(0))),env.nominal)
    s.data.site_xpos=target
    s.data.qpos=s.data.qpos.at[:3].set(ball_target[1])
    s.data.contact.pos=(target[1]+env.p['racket_half_thickness']*rotations[1,:,2])[None,:]
    s.data.contact.frame=s.data.contact.frame.at[0,0].set(rotations[1,:,2])
    _,_,wrong,m=env._events(s,*env.ball(s),FINAL_STAGE)
    assert not bool(wrong) and float(m['handoffs'])==1.
    expected=s.flight_age*env.r['handoff_final_per_s']
    assert float(m['reward_handoff'])==pytest.approx(float(expected),rel=1e-6)
    corrected_potential=float(env.potential(s,FINAL_STAGE))
    # A frozen absolute site target instead penalizes this physically centered
    # tilted contact. The actual contact/eccentricity decision is unchanged.
    env.r=dict(env.r,passing_region_reference='site')
    _,_,old_wrong,old=env._events(s,*env.ball(s),FINAL_STAGE)
    assert bool(old_wrong)==bool(wrong)
    np.testing.assert_array_equal(m['center_sum'],old['center_sum'])
    if angle_deg>0:
        assert float(old['reward_handoff'])<float(m['reward_handoff'])
        assert float(env.potential(s,FINAL_STAGE))<corrected_potential


@pytest.mark.parametrize('handoffs',[0,1,2])
def test_first_round_trip_metrics_count_only_real_initial_full_task_contacts(handoffs):
    import jax.numpy as jnp
    receiver=1-handoffs%2
    env,s=_two_arm_event_fixture(receiver)
    s=s._replace(next_arm=jnp.asarray(receiver),flight_receiver=jnp.asarray(receiver),
        flight_sender=jnp.asarray(1-receiver),handoffs=jnp.asarray(handoffs))
    _,_,wrong,m=env._events(s,*env.ball(s),FINAL_STAGE)
    assert not bool(wrong)
    expected=np.eye(2)[1-receiver]*(handoffs<2)
    np.testing.assert_array_equal(m['initial_handoff_apex_count'],expected)
    np.testing.assert_allclose(m['initial_handoff_apex_sum'],expected*1.425,atol=1e-7)
    np.testing.assert_array_equal(m['initial_handoff_center_count'],np.eye(2)[receiver]*(handoffs<2))
    bad=env._events(s._replace(next_arm=jnp.asarray(1-receiver)),*env.ball(s),FINAL_STAGE)
    assert bool(bad[2])
    np.testing.assert_array_equal(bad[3]['initial_handoff_apex_count'],0.)
    air=env._events(s,*env.ball(s),7)[3]
    np.testing.assert_array_equal(air['initial_handoff_apex_count'],0.)


def test_first_round_trip_quality_is_visible_without_adding_advancement_gates():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count
    env,_=_two_arm_event_fixture(None);c=deepcopy(env.settings);c['curriculum']['window_updates'][FINAL_STAGE]=2
    m={k:np.asarray(v) for k,v in empty_metrics().items()}
    m.update(episodes=100.,successes=100.,apex_count=np.array([1000.,1000.]),apex_sum=np.array([1425.,1425.]),
        apex_in_band=np.array([1000.,1000.]),center_sum=np.array([1.,1.]),center_count=np.array([1000.,1000.]),
        initial_handoff_apex_count=np.array([1.,1.]),initial_handoff_apex_sum=np.array([1.36,1.38]),
        initial_handoff_apex_in_band=np.array([0.,0.]),initial_handoff_center_count=np.array([1.,1.]),
        initial_handoff_center_sum=np.array([.006,.031]))
    values,complete,passed,rank=window_statistics([dict(update=i,metrics=m) for i in (1,2)],FINAL_STAGE,c)
    assert complete and passed==gate_count(FINAL_STAGE,c)==7
    prefix='task/first_round_trip/right_to_left/'
    assert values[prefix+'apex_mean_m']==pytest.approx(1.36)
    assert values[prefix+'receiver_eccentricity_mean_m']==pytest.approx(.031)
    assert values[prefix+'apex_band_fraction']==0.
    legacy={k:v for k,v in m.items() if not k.startswith('initial_handoff_')}
    _,old_complete,old_passed,old_rank=window_statistics([dict(update=i,metrics=legacy) for i in (1,2)],FINAL_STAGE,c)
    assert old_complete and old_passed==passed and old_rank==rank


def test_full_task_duration_courses_share_startup_and_real_handoff_rules():
    from copy import deepcopy
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.spec import is_autonomous_stage,STAGE_NAMES
    from pingpong_controller.tasks.two_arm_juggling.metrics import gate_count
    env,s=_two_arm_event_fixture(1)
    env.settings=deepcopy(env.settings)
    cu=env.settings['curriculum']
    cu['stage_names']=list(STAGE_NAMES)
    cu['durations_s']=cu['durations_s'][:11]+[300.,1200.]
    assert gate_count(11,env.settings)==gate_count(12,env.settings)
    settled=[]
    for stage,duration in ((11,300.),(12,1200.)):
        assert bool(is_autonomous_stage(jnp.asarray(stage)))
        nxt,reward,wrong,metrics=env._events(s,*env.ball(s),stage)
        settled.append((nxt,float(reward),bool(wrong),metrics))
        start=s._replace(phase=jnp.asarray(0),pass_started=jnp.asarray(False))
        ready=start._replace(phase=jnp.asarray(1),stable_time_ticks=jnp.asarray(3000))
        assert float(env.startup_transition_credit(start,ready,stage,jnp.asarray(False)))==env.r['self_preparation_success_bonus']
        assert float(env.startup_transition_credit(ready,ready,stage,jnp.asarray(False)))==0.
        assert bool(env.handoff_timed_out(ready._replace(elapsed_ticks=jnp.asarray(3801)),stage))
        final=s._replace(handoffs=jnp.asarray(2),pass_started=jnp.asarray(True),
            pass_start_ticks=jnp.asarray(100),elapsed_ticks=jnp.asarray(round(duration*1000)+99))
        assert not bool(env.goal_reached(final,stage))
        assert bool(env.goal_reached(final._replace(elapsed_ticks=final.elapsed_ticks+1),stage))
        assert not bool(env.completion(final._replace(elapsed_ticks=final.elapsed_ticks+1),stage,jnp.asarray(True))[0])
    assert settled[0][1:3]==settled[1][1:3]
    for field in ('phase','next_arm','handoffs','flight_id','flight_phase'):
        np.testing.assert_array_equal(getattr(settled[0][0],field),getattr(settled[1][0],field))
    for field in settled[0][3]:
        np.testing.assert_array_equal(settled[0][3][field],settled[1][3][field])


def test_velocity_guidance_uses_frozen_incoming_time_without_hold_or_contact_farming():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    ball=env.nominal[0]+jnp.array([0.,0.,.1]);target=env.nominal[1]+jnp.array([0.,0.,.021])
    velocity,_=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    s.data.qpos=s.data.qpos.at[:3].set(ball);s.data.qvel=s.data.qvel.at[:3].set(velocity)
    s=s._replace(next_arm=jnp.array(0),flight_active=jnp.array(False),contact=jnp.array([True,False]),
                 flight_ticks=jnp.array(560),elapsed_ticks=jnp.array(1400),last_hit_ticks=jnp.array(800))
    for ticks in (40,200,560):
        launched,_,_,m=env._events(s._replace(flight_ticks=jnp.array(ticks)),ball,velocity,0)
        assert float(m["reward_velocity_guidance"])==pytest.approx(6*ticks*.001,rel=1e-6)
        _,_,_,duplicate=env._events(launched,ball,velocity,0)
        assert float(duplicate["reward_velocity_guidance"])==0.
    initial=s._replace(launched=jnp.array(False),flight_ticks=jnp.array(0),last_hit_ticks=jnp.array(280))
    _,_,_,m=env._events(initial,ball,velocity,0)
    assert float(m["reward_velocity_guidance"])==0.
    # Waiting longer after the catch cannot inflate the already observed time.
    _,_,_,waited=env._events(initial._replace(elapsed_ticks=jnp.array(700)),ball,velocity,0)
    assert float(waited["reward_velocity_guidance"])==pytest.approx(float(m["reward_velocity_guidance"]))
    # Self returns aim at the right nominal point, using real incoming time.
    self_target=env.nominal[0]+jnp.array([0.,0.,.021])
    self_velocity,_=nominal_flight_velocity(ball,self_target,1.425,9.81,.01)
    s.data.qvel=s.data.qvel.at[:3].set(self_velocity)
    self_state=s._replace(phase=jnp.array(0),pass_started=jnp.array(False))
    _,_,_,self_hit=env._events(self_state,ball,self_velocity,8)
    assert float(self_hit["reward_velocity_guidance"])==pytest.approx(6*.56,rel=1e-6)
    # The first vertical synthetic delivery gets a once-only outgoing signal.
    initial=self_state._replace(launched=jnp.array(False),flight_ticks=jnp.array(0),last_hit_ticks=jnp.array(280))
    released,_,_,first=env._events(initial,ball,self_velocity,8)
    assert float(first["reward_velocity_guidance"])==pytest.approx(6*.28,rel=1e-6)
    _,_,_,repeat=env._events(released,ball,self_velocity,8)
    assert float(repeat["reward_velocity_guidance"])==0.
    _,_,_,held=env._events(initial._replace(elapsed_ticks=jnp.array(9000)),ball,self_velocity,8)
    assert float(held["reward_velocity_guidance"])==pytest.approx(float(first["reward_velocity_guidance"]))
    for stage in (9,FINAL_STAGE):
        _,_,_,placed=env._events(initial,ball,self_velocity,stage)
        assert float(placed["reward_velocity_guidance"])==0.
    s.data.qvel=s.data.qvel.at[:3].set(velocity)
    _,_,_,off_target=env._events(initial,ball,velocity,8)
    assert 0<float(off_target["reward_velocity_guidance"])<float(first["reward_velocity_guidance"])
    s.data.qvel=s.data.qvel.at[2].set(-.5)
    _,_,_,downward=env._events(s,ball,s.data.qvel[:3],0)
    assert 0<float(downward["reward_velocity_guidance"])<6*.56
    _,_,_,first_downward=env._events(initial,ball,s.data.qvel[:3],8)
    assert float(first_downward["reward_velocity_guidance"])==0.


def test_receiver_frame_preserves_joint_control_probability_and_history_order(monkeypatch):
    from types import SimpleNamespace
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import joint_frame,position_frame,rotation_frame,angular_velocity_frame
    from pingpong_controller.algorithms.ppo import normal_logprob
    import pingpong_controller.tasks.two_arm_juggling.environment as module
    signs=jnp.array([-1.,1.,-1.,-1.,-1.,1.,-1.]);a=jnp.arange(14,dtype=jnp.float32).reshape(2,7)/20
    physical=joint_frame(a,1,signs)
    np.testing.assert_allclose(np.asarray(joint_frame(physical,1,signs)),a)
    np.testing.assert_allclose(np.asarray(physical[1]),np.asarray(a[0]*signs))
    np.testing.assert_allclose(np.asarray(physical[0]),np.asarray(a[1]*signs))
    mean=a*.2;ls=jnp.linspace(-1.,0.,14).reshape(2,7)
    np.testing.assert_allclose(float(normal_logprob(a.ravel(),mean.ravel(),ls.ravel())),
        float(normal_logprob(physical.ravel(),joint_frame(mean,1,signs).ravel(),ls[::-1].ravel())),rtol=1e-6)
    history=jnp.arange(24,dtype=jnp.float32).reshape(8,3)
    changed=position_frame(history,1)
    np.testing.assert_array_equal(np.asarray(changed[:,0]),-np.asarray(history[:,0]))
    np.testing.assert_array_equal(np.asarray(changed[:,1:]),np.asarray(history[:,1:]))
    R=jnp.stack([jnp.eye(3),jnp.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])])
    local=jnp.array([1.,-1.,1.]);mapped=rotation_frame(R,1,local)
    np.testing.assert_allclose(np.asarray(rotation_frame(mapped,1,local)),R)
    np.testing.assert_allclose(np.linalg.det(np.asarray(mapped)),1.)
    omega=jnp.array([1.,2.,3.]);point=jnp.array([.2,-.3,.4])
    np.testing.assert_allclose(np.cross(angular_velocity_frame(omega,1),position_frame(point,1)),
        position_frame(jnp.cross(omega,point),1),rtol=1e-6,atol=1e-6)
    # Verify the actual actuator boundary gets physical R/L velocities, before
    # any RMP/integration or safety computation, including the +/-1 clipping.
    env=object.__new__(module.TwoArmJuggling);env.mirror_signs=signs
    env.model=None;env.guard=None;env.c={};env.vmax=jnp.ones(7);env.qmin=-jnp.ones((2,7));env.qmax=jnp.ones((2,7));env.dt=.005
    state=SimpleNamespace(next_arm=jnp.array(1),phase=jnp.array(1),data=None,qref=None,rmp=None,delay_ring=None)
    captured=[]
    class BoundaryReached(Exception):pass
    def boundary(*args,**kwargs):captured.append(np.asarray(args[6]));raise BoundaryReached
    monkeypatch.setattr(module,"project_joint_command",boundary)
    with pytest.raises(BoundaryReached):env._active_step(state,a.ravel()*3,0)
    np.testing.assert_allclose(captured[0],np.clip(np.asarray(physical.ravel()*3),-1,1))


def test_airborne_guidance_is_bounded_time_credit_without_reset_or_contact_bonus():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import airborne_guidance,nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    source=env.nominal[0]+jnp.array([0.,0.,.021]);target=env.nominal[1]+jnp.array([0.,0.,.021])
    outgoing,_=nominal_flight_velocity(source,target,1.425,9.81,.01)
    ball=source.at[:2].add(outgoing[:2]*outgoing[2]/9.81).at[2].set(1.425)
    velocity=outgoing.at[2].set(0.)
    score=lambda state,v:airborne_guidance(state,ball,v,env.nominal,env.kernel(0),env.t,env.p,env.r["flight_target_scale_m"])
    assert float(score(s,velocity))==pytest.approx(1.,abs=1e-6)
    assert float(score(s._replace(flight_active=jnp.array(False)),velocity))==0.
    assert float(score(s,velocity.at[0].set(-velocity[0])))<.7
    # A wrong-way launch still has a measurable incentive to reverse vx.
    import jax
    wrong=jnp.array([-1.2,.4,2.36]);launch=source.at[2].set(1.113)
    sensitivity=jax.grad(lambda vx:airborne_guidance(s,launch,wrong.at[0].set(vx),env.nominal,env.kernel(0),env.t,env.p,env.r["flight_target_scale_m"]))(-1.2)
    assert float(sensitivity)>.05
    low=s._replace(flight_height=jnp.array(1.))
    low_ball=source.at[2].set(1.);low_velocity=jnp.array([.7,0.,.2])
    low_score=lambda vz:airborne_guidance(low,low_ball,low_velocity.at[2].set(vz),env.nominal,env.kernel(0),env.t,env.p,env.r["flight_target_scale_m"])
    assert float(low_score(.2))>0 and float(jax.grad(low_score)(.2))>0
    # Reward scales with actual flight time, without a per-launch prepayment.
    for duration in (.04,.2,.56):
        earned=env.r["flight_guidance_per_s"]*duration*float(score(s,velocity))
        assert earned/duration==pytest.approx(4.)
    # Even maximally good guidance before a failed .8 s handoff cannot repay
    # its failure penalty; real completed-flight credit is still necessary.
    assert (env.r["flight_guidance_per_s"]+env.r["receiving_guidance_per_s"]+env.r["velocity_guidance_per_s"])*.8<env.r["failure_cost"]


def test_air_reset_is_opposite_arm_pass_and_critic_clocks_remain_bounded():
    from pathlib import Path
    import jax
    import jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    from pingpong_controller.tasks.two_arm_juggling.rewards import predicted_descent
    root=Path(__file__).resolve().parents[1]
    cfg=Experiment.load(root/"configs/training/versions/two_arm_v1.toml")
    model,ids=build_model(root/cfg.xml,cfg.training)
    env=TwoArmJuggling(model,ids,cfg.training)
    reset=jax.jit(env.reset)
    observations=[];privileged=[]
    for receiver in (0,1):
        state=reset(receiver,0)
        ball,velocity=env.ball(state)
        assert abs(float(ball[0]))<1e-6
        assert float(velocity[0])*(-1 if receiver==0 else 1)>0
        target=env.nominal[receiver]
        landing,valid=predicted_descent(ball,velocity,target[2]+.021,9.81)
        assert bool(valid)
        np.testing.assert_allclose(np.asarray(landing),np.asarray(target[:2]),atol=2e-6)
        assert not bool(state.flight_active) and int(state.handoffs)==0
        long=state._replace(elapsed_ticks=jnp.array(300000),pass_start_ticks=jnp.array(0),
                            last_hit_ticks=jnp.array(299500),flight_ticks=jnp.array(500))
        obs,critic=env.observe(long)
        observations.append(np.asarray(obs));privileged.append(np.asarray(critic))
        assert obs.shape==(114,) and critic.shape==(CRITIC_DIM,)
        clocks=np.asarray(critic[117:121])
        assert np.all((clocks>=0)&(clocks<=1))
        np.testing.assert_allclose(clocks,[300/310.8,1.,.625,.625],atol=1e-6)
    # Mirrored receivers start with the same continuous policy features. The
    # physical side flag is deliberately retained to model real arm asymmetry.
    np.testing.assert_allclose(observations[0][:111],observations[1][:111],atol=2e-6)
    np.testing.assert_array_equal(observations[0][111:113],[1,0])
    np.testing.assert_array_equal(observations[1][111:113],[0,1])
    np.testing.assert_allclose(privileged[0][114:],privileged[1][114:],atol=2e-6)
    startup=reset(0,8)
    np.testing.assert_allclose(np.asarray(env.ball(startup)[1]),0.,atol=1e-8)
    placed=reset(0,9)
    obs,critic=env.observe(placed)
    measured_obs,measured_critic=env.observe(placed._replace(first_launch_height=jnp.array(1.419)))
    np.testing.assert_array_equal(obs,measured_obs)
    np.testing.assert_array_equal(np.delete(critic,132),np.delete(measured_critic,132))
    assert float(critic[132])==0 and float(measured_critic[132])==pytest.approx(1.419/1.425)
    # Deterministic activation changes only when a lane begins sampling. Its
    # physical initial state and full episode duration remain untouched.
    stagger=jax.jit(lambda lane,stage:env.reset(lane,stage,stagger=True))
    lane=cfg.training['n_envs']-1
    delayed=stagger(jnp.asarray(lane),jnp.asarray(6));immediate=reset(lane,6)
    assert int(delayed.activation_steps)==24000 and int(delayed.elapsed_ticks)==0
    assert int(delayed.goal_ticks)==int(immediate.goal_ticks)==120000
    np.testing.assert_allclose(delayed.data.qpos,immediate.data.qpos,atol=1e-7,rtol=0)
    np.testing.assert_allclose(delayed.data.qvel,immediate.data.qvel,atol=1e-7,rtol=0)
    assert int(stagger(jnp.asarray(0),jnp.asarray(8)).activation_steps)==0
    assert int(stagger(jnp.asarray(lane),jnp.asarray(5)).activation_steps)==0


@pytest.fixture(scope="module")
def numeric_two_arm_environment():
    from pathlib import Path
    import jax
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    root=Path(__file__).resolve().parents[1]
    cfg=Experiment.load(root/"configs/training/versions/two_arm_v1.toml")
    model,ids=build_model(root/cfg.xml,cfg.training)
    env=TwoArmJuggling(model,ids,cfg.training)
    return cfg,model,ids,env,jax.jit(env.reset)


def test_startup_pose_initializes_every_control_queue_without_changing_passing_or_left_pose(numeric_two_arm_environment):
    from copy import deepcopy
    from pathlib import Path
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    from pingpong_controller.control.recovered_rmp_jax import init_joint_rmp_state
    from pingpong_controller.tasks.two_arm_juggling.spec import SELF_AIR_STAGE,LAUNCH_STABLE_STAGE,BRIDGE_STAGE,FINAL_STAGE,validate_config
    _,model,ids,_,_=numeric_two_arm_environment
    cfg=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml')
    base=deepcopy(cfg.training)
    base['task']['startup_right_prepare_degrees']=[]
    base['task']['startup_prepare_autonomous_only']=False
    legacy=TwoArmJuggling(model,ids,base)
    settings=deepcopy(base)
    degrees=[5.515655531972926,-43.37473553063498,26.70297358057805,86.98926922711702,
             47.392267736545634,-15.011291767214288,8.441406681572248]
    settings['task']['startup_right_prepare_degrees']=degrees
    validate_config(settings)
    env=TwoArmJuggling(model,ids,settings);reset=jax.jit(env.reset);old_reset=jax.jit(legacy.reset)
    np.testing.assert_array_equal(env.prepare,legacy.prepare)
    np.testing.assert_array_equal(env.guard.prepare_rotations,legacy.guard.prepare_rotations)
    expected=env.startup_prepare
    expected_rmp=init_joint_rmp_state(expected,target_filter_length=env.params.target_filter_length,
                                    output_filter_length=env.params.output_filter_length)
    for stage in (SELF_AIR_STAGE,LAUNCH_STABLE_STAGE,FINAL_STAGE):
        state=reset(jnp.array(0),jnp.array(stage));old=old_reset(jnp.array(0),jnp.array(stage))
        np.testing.assert_allclose(state.data.qpos[env.qids].reshape(2,7),expected,atol=1e-7)
        np.testing.assert_array_equal(state.data.ctrl[env.aids],expected.ravel())
        np.testing.assert_array_equal(state.qref,expected)
        np.testing.assert_array_equal(state.delay_ring,jnp.broadcast_to(expected,state.delay_ring.shape))
        np.testing.assert_array_equal(state.reference_history,jnp.broadcast_to(expected,state.reference_history.shape))
        for a,b in zip(jax.tree_util.tree_leaves(state.rmp),jax.tree_util.tree_leaves(expected_rmp)):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(state.qref[1],old.qref[1])
        np.testing.assert_allclose(state.data.site_xpos[env.sites],old.data.site_xpos[env.sites],atol=2e-6)
        np.testing.assert_allclose(state.data.site_xmat[env.sites[0],:,2],[0,0,1],atol=1e-6)
        assert bool(env.guard.valid(state.data,.05))
        assert env.observe(state)[0].shape==(114,)
    for stage in (7,BRIDGE_STAGE):
        a=reset(jnp.array(0),jnp.array(stage));b=old_reset(jnp.array(0),jnp.array(stage))
        for field in ('qpos','qvel','ctrl'):
            np.testing.assert_array_equal(getattr(a.data,field),getattr(b.data,field))
        for field in ('qref','rmp','delay_ring','reference_history','previous_action','ball_history','age_history'):
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a,field)),jax.tree_util.tree_leaves(getattr(b,field))):
                np.testing.assert_array_equal(x,y)
        # A selectable pose prevents some constant folding in mjx.forward.
        # Bound derived solver roundoff separately from authoritative inputs.
        np.testing.assert_allclose(a.data.qacc,b.data.qacc,atol=.1,rtol=0)
        np.testing.assert_allclose(a.data.site_xpos,b.data.site_xpos,atol=1e-6,rtol=0)
        np.testing.assert_allclose(a.data.site_xmat,b.data.site_xmat,atol=1e-6,rtol=0)
        for x,y in zip(env.observe(a),legacy.observe(b)):np.testing.assert_allclose(x,y,atol=2e-6,rtol=0)


def test_level_startup_pose_and_orientation_reference_are_autonomous_only(numeric_two_arm_environment):
    from copy import deepcopy
    from pathlib import Path
    import jax,jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    from pingpong_controller.control.two_arm_safety import relative_roll_pitch
    _,model,ids,_,_=numeric_two_arm_environment
    settings=deepcopy(Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training)
    settings['task']['startup_prepare_autonomous_only']=True
    settings['task']['startup_right_prepare_degrees']=[5.515655531972926,-43.37473553063498,26.70297358057805,86.98926922711702,47.392267736545634,-15.011291767214288,8.441406681572248]
    env=TwoArmJuggling(model,ids,settings)
    old=deepcopy(settings);old['task']['startup_right_prepare_degrees']=[];old['task']['startup_prepare_autonomous_only']=False
    baseline=TwoArmJuggling(model,ids,old)
    reset=jax.jit(env.reset);legacy=jax.jit(baseline.reset)
    for stage in (9,11,12):
        st=reset(jnp.array(0),jnp.array(stage));ref=env.startup_orientation_reference(jnp.array(stage))
        np.testing.assert_allclose(st.data.site_xpos[env.sites[0]],env.nominal[0],atol=1e-6)
        np.testing.assert_allclose(st.data.site_xmat[env.sites[0],:,2],[0,0,1],atol=1e-6)
        np.testing.assert_allclose(relative_roll_pitch(ref,st.data.site_xmat[env.sites]),0.,atol=1e-6)
        np.testing.assert_array_equal(st.qref[1],baseline.prepare[1])
        assert float(env.guard.distances(st.data).min())>.05
    for stage in (7,8,10):
        st=reset(jnp.array(0),jnp.array(stage));before=legacy(jnp.array(0),jnp.array(stage))
        for field in ('qpos','qvel','ctrl'):
            np.testing.assert_array_equal(getattr(st.data,field),getattr(before.data,field))
        for field in ('qref','delay_ring','reference_history','ball_history','age_history'):
            np.testing.assert_array_equal(getattr(st,field),getattr(before,field))
        np.testing.assert_array_equal(env.startup_orientation_reference(jnp.array(stage)),baseline.guard.prepare_rotations)
    step=jax.jit(lambda st,stage:(baseline.step(st,jnp.zeros(14),stage),env.step(st,jnp.zeros(14),stage)))
    for stage in (7,8,10):
        common=legacy(jnp.array(0),jnp.array(stage));a,b=step(common,jnp.array(stage))
        for field in ('qpos','qvel','ctrl'):
            np.testing.assert_allclose(getattr(a[0].data,field),getattr(b[0].data,field),atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(a[0].qref,b[0].qref,atol=1e-7,rtol=0.)
        np.testing.assert_allclose(a[1],b[1],atol=1e-6,rtol=0.)
        np.testing.assert_allclose(a[3],b[3],atol=1e-6,rtol=0.)
        np.testing.assert_array_equal(a[4],b[4])


def test_mjx_fixed_root_arm_dynamics_remain_independent_at_full_precision(numeric_two_arm_environment):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx
    _,_,_,env,reset=numeric_two_arm_environment
    state=reset(jnp.array(0),jnp.array(1))
    direction=jnp.array([.11,-.23,.37,-.41,.53,-.67,.79])
    def simulate(left_offset):
        arms=env.prepare.at[1].add(left_offset*direction)
        data=state.data.replace(
            qpos=state.data.qpos.at[env.qids].set(arms.ravel()).at[env.ball_q:env.ball_q+3].set(jnp.array([10.,10.,20.])),
            qvel=jnp.zeros_like(state.data.qvel),ctrl=state.data.ctrl.at[env.aids].set(arms.ravel()))
        data=mjx.forward(env.model,data)
        def step(data,tick):
            right=arms[0]+.02*jnp.sin(.01131*tick+jnp.arange(7)*.3)
            data=mjx.step(env.model,data.replace(ctrl=data.ctrl.at[env.aids[:7]].set(right)))
            return data,data.qpos[env.qids[:7]]
        return jax.lax.scan(step,data,jnp.arange(500))[1]
    # With a fixed root and no contacts, left-arm parameters cannot influence
    # the right arm's physical trajectory. Test the actual MJX/PD integration.
    with jax.default_matmul_precision('highest'):
        positions=jax.jit(jax.vmap(simulate))(jnp.array([0.,.001,.01,.03]))
    positions=np.asarray(positions)
    np.testing.assert_allclose(positions,np.broadcast_to(positions[:1],positions.shape),atol=6e-7,rtol=0.)


def test_startup_pose_boundary_preserves_feasible_vertical_strokes(numeric_two_arm_environment):
    from copy import deepcopy
    import jax,jax.numpy as jnp,mujoco
    from scipy.optimize import least_squares
    from mujoco import mjx
    from pingpong_controller.control.two_arm_safety import relative_roll_pitch,project_joint_command
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    _,model,ids,original,_=numeric_two_arm_environment
    settings=deepcopy(original.settings)
    settings['control']['startup_orientation_limit_deg']=2.
    settings['control']['startup_orientation_margin_deg']=.1
    env=TwoArmJuggling(model,ids,settings)
    state=jax.jit(env.reset)(jnp.array(0),jnp.array(9));reference=np.asarray(env.guard.prepare_rotations[0])
    limit=np.deg2rad(env.c['startup_orientation_limit_deg']-env.c['startup_orientation_margin_deg'])
    angle=limit+2e-6
    pitch=np.array([[np.cos(angle),0.,np.sin(angle)],[0.,1.,0.],[-np.sin(angle),0.,np.cos(angle)]])
    target=reference@pitch;native=mujoco.MjData(model);qids=np.asarray(ids['q'][:7]);site=ids['sites'][0]
    def residual(q):
        native.qpos[qids]=q;mujoco.mj_kinematics(model,native)
        return np.r_[100*(native.site_xpos[site]-np.asarray(env.nominal[0])),
                     (native.site_xmat[site].reshape(3,3)-target).ravel()]
    fit=least_squares(residual,np.asarray(env.prepare[0],float),xtol=1e-12,ftol=1e-12,gtol=1e-12)
    assert np.linalg.norm(residual(fit.x))<1e-7
    qref=state.qref.at[0].set(jnp.asarray(fit.x))
    data=mjx.kinematics(env.model,state.data.replace(qpos=state.data.qpos.at[env.qids].set(qref.ravel())))
    axes=data.xaxis[env.jids[:7]];lever=data.site_xpos[env.sites[0]]-data.xanchor[env.jids[:7]]
    jacobian=jnp.concatenate((jnp.cross(axes,lever).T,axes.T),axis=0)*env.vmax
    def stroke(speed):
        desired=jnp.array([0.,0.,speed,0.,0.,0.])
        action=jacobian.T@jnp.linalg.solve(jacobian@jacobian.T+1e-6*jnp.eye(6),desired)
        q,*_=project_joint_command(env.model,data,env.guard,qref,state.rmp,state.delay_ring,
            jnp.r_[action,jnp.zeros(7)],env.vmax,env.qmin,env.qmax,env.dt,startup=True)
        executed=jacobian@((q[0]-qref[0])/(env.dt*env.vmax))
        pose=mjx.kinematics(env.model,data.replace(qpos=data.qpos.at[env.qids].set(q.ravel())))
        return executed,relative_roll_pitch(env.guard.prepare_rotations,pose.site_xmat[env.sites])
    executed,angles=jax.jit(jax.vmap(stroke))(jnp.array([.2,-.2]))
    np.testing.assert_allclose(np.asarray(executed[:,2]),[.2,-.2],atol=1e-4,rtol=0.)
    assert float(jnp.max(jnp.abs(angles)))<=limit+5e-7


def test_startup_pose_projection_bounds_both_arms_and_releases_in_passing(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    from pingpong_controller.control.two_arm_safety import GeometryGuard,project_joint_command,relative_roll_pitch
    _,model,ids,env,reset=numeric_two_arm_environment
    settings=copy.deepcopy(env.settings)
    settings['control']['startup_orientation_limit_deg']=2.
    guard=GeometryGuard(model,ids,settings)
    state=reset(jnp.array(0),jnp.array(9))
    actions=jax.random.uniform(jax.random.PRNGKey(9037),(32,14),minval=-1.,maxval=1.)
    def project(active,reference,action,selected_guard):
        data=mjx.kinematics(env.model,state.data.replace(qpos=state.data.qpos.at[env.qids].set(reference.ravel())))
        return project_joint_command(env.model,data,selected_guard,reference,state.rmp,state.delay_ring,
                                     action,env.vmax,env.qmin,env.qmax,env.dt,startup=active)
    new=jax.jit(jax.vmap(lambda action:project(False,state.qref,action,guard)))(actions)
    old=jax.jit(jax.vmap(lambda action:project(False,state.qref,action,env.guard)))(actions)
    for a,b in zip(new,old):np.testing.assert_array_equal(a,b)
    # Repeat extreme requests, including reversals, so the reference reaches
    # both angular boundaries. Verify exact FK, not the linearized estimate.
    def advance(reference,index):
        target,executed,*_=project(True,reference,actions[(index//12)%32],guard)
        data=mjx.kinematics(env.model,state.data.replace(qpos=state.data.qpos.at[env.qids].set(target.ravel())))
        angles=relative_roll_pitch(guard.prepare_rotations,data.site_xmat[env.sites])
        return target,(angles,executed,target)
    _,(angles,executed,targets)=jax.jit(lambda:jax.lax.scan(advance,state.qref,jnp.arange(192)))()
    assert np.max(np.abs(np.rad2deg(angles)))<=1.902
    assert np.max(np.abs(executed))<=1.00002
    assert np.linalg.norm(np.asarray(targets[-1]-state.qref))>.01
    assert np.all(np.isfinite(targets))
    # Near an angular boundary, preserve the intended vertical stroke rather
    # than introducing XY motion while leveling the paddle.
    import mujoco as mj
    from scipy.optimize import least_squares
    native=mj.MjData(model);native.qpos[:]=np.asarray(state.data.qpos)
    indices=np.asarray(ids['q'][:7]);site=int(ids['sites'][0]);origin=np.asarray(state.data.site_xpos[site])
    ref_rotation=np.asarray(guard.prepare_rotations[0]);angle=np.deg2rad(1.8)
    turn=np.array([[1.,0.,0.],[0.,np.cos(angle),-np.sin(angle)],[0.,np.sin(angle),np.cos(angle)]])
    target_rotation=ref_rotation@turn
    def residual(q):
        native.qpos[indices]=q;mj.mj_forward(model,native)
        return np.r_[native.site_xpos[site]-origin,(native.site_xmat[site].reshape(3,3)-target_rotation).ravel()]
    fit=least_squares(residual,np.asarray(state.qref[0]),xtol=1e-11,gtol=1e-11,ftol=1e-11)
    assert np.linalg.norm(fit.fun)<1e-6
    residual(fit.x)
    translation=np.zeros((3,model.nv));rotation=np.zeros_like(translation)
    mj.mj_jacSite(model,native,translation,rotation,site)
    dofs=np.asarray(ids['dq'][:7]);jacobian=np.r_[translation[:,dofs],rotation[:,dofs]]
    desired=np.r_[0.,0.,.1,ref_rotation@np.array([.5,.5,0.])]
    velocity=np.linalg.lstsq(jacobian,desired,rcond=None)[0]
    requested=np.r_[velocity/np.asarray(env.vmax),np.zeros(7)]
    assert np.max(np.abs(requested))<1.
    reference=state.qref.at[0].set(fit.x)
    target,*_=jax.jit(lambda:project(True,reference,jnp.asarray(requested),guard))()
    delta=np.asarray(target-reference)[0]
    np.testing.assert_allclose(translation[:,dofs]@delta,np.array([0.,0.,.1*env.dt]),atol=2e-7)


def test_startup_reference_height_bound_preserves_tangent_motion_and_releases_passing(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    import mujoco as mj
    from mujoco import mjx
    from scipy.optimize import least_squares
    from pingpong_controller.control.two_arm_safety import GeometryGuard,project_joint_command,relative_roll_pitch
    _,model,ids,env,reset=numeric_two_arm_environment
    settings=copy.deepcopy(env.settings)
    settings['control'].update(startup_orientation_limit_deg=2.,startup_reference_z_min_m=1.005,startup_reference_z_max_m=1.035,
                               startup_reference_z_margin_m=.0005)
    guard=GeometryGuard(model,ids,settings)
    baseline_settings=copy.deepcopy(settings)
    baseline_settings['control'].update(startup_reference_z_min_m=0.,startup_reference_z_max_m=0.)
    baseline=GeometryGuard(model,ids,baseline_settings)
    state=reset(jnp.asarray(0),jnp.asarray(9))
    def project(startup,reference,action,selected_guard):
        data=mjx.kinematics(env.model,state.data.replace(qpos=state.data.qpos.at[env.qids].set(reference.ravel())))
        return project_joint_command(env.model,data,selected_guard,reference,state.rmp,state.delay_ring,
                                     action,env.vmax,env.qmin,env.qmax,env.dt,startup=startup)
    actions=jax.random.uniform(jax.random.PRNGKey(319),(32,14),minval=-1.,maxval=1.)
    capped=jax.jit(jax.vmap(lambda a:project(False,state.qref,a,guard)))(actions)
    original=jax.jit(jax.vmap(lambda a:project(False,state.qref,a,baseline)))(actions)
    for a,b in zip(capped,original):np.testing.assert_array_equal(a,b)
    # Reach both height boundaries with a known upward Cartesian request;
    # arbitrary joint noise can move downwards for the entire short scan.
    initial_native=mj.MjData(model);initial_native.qpos[:]=np.asarray(state.data.qpos)
    mj.mj_forward(model,initial_native)
    upward=[]
    for arm in range(2):
        linear=np.zeros((3,model.nv));angular=np.zeros_like(linear)
        mj.mj_jacSite(model,initial_native,linear,angular,int(ids['sites'][arm]))
        dofs=np.asarray(ids['dq'][arm*7:(arm+1)*7])
        velocity=np.linalg.lstsq(np.r_[linear[:,dofs],angular[:,dofs]],
            np.array([0.,0.,.25,0.,0.,0.]),rcond=None)[0]
        upward.extend(velocity/np.asarray(env.vmax))
    assert np.max(np.abs(upward))<1.
    actions=actions.at[0].set(jnp.asarray(upward))
    def step(reference,index):
        request=jnp.where(index<32,actions[0],jnp.where(index<160,-actions[0],actions[1+((index-160)//8)%31]))
        target,executed,*_=project(True,reference,request,guard)
        data=mjx.kinematics(env.model,state.data.replace(qpos=state.data.qpos.at[env.qids].set(target.ravel())))
        return target,(data.site_xpos[env.sites,2],executed,
                       relative_roll_pitch(guard.prepare_rotations,data.site_xmat[env.sites]))
    _,(heights,executed,angles)=jax.jit(lambda:jax.lax.scan(step,state.qref,jnp.arange(256)))()
    limit=1.035-.0005
    lower=1.005+.0005
    assert np.max(heights)<=limit+2e-6
    assert np.all(np.max(heights,axis=0)>limit-.004)
    assert np.min(heights)>=lower-2e-6
    assert np.all(np.min(heights,axis=0)<lower+.004)
    assert np.max(np.abs(executed))<=1.00002
    assert np.max(np.abs(np.rad2deg(angles)))<=1.902
    # At the height boundary, an outward Z request must not suppress a safe
    # lateral stroke or inject a paddle rotation. Check the actual Jacobian.
    native=mj.MjData(model);native.qpos[:]=np.asarray(state.data.qpos)
    qids=np.asarray(ids['q'][:7]);dofs=np.asarray(ids['dq'][:7]);site=int(ids['sites'][0])
    rotation=np.asarray(state.data.site_xmat[site]);position=np.asarray(state.data.site_xpos[site]).copy()
    position[2]=limit-2e-6
    def residual(q):
        native.qpos[qids]=q;mj.mj_forward(model,native)
        return np.r_[native.site_xpos[site]-position,
                     (native.site_xmat[site].reshape(3,3)-rotation).ravel()]
    fit=least_squares(residual,np.asarray(state.qref[0]),xtol=1e-12,gtol=1e-12,ftol=1e-12)
    assert np.linalg.norm(fit.fun)<1e-6
    residual(fit.x)
    linear=np.zeros((3,model.nv));angular=np.zeros_like(linear)
    mj.mj_jacSite(model,native,linear,angular,site)
    jacobian=np.r_[linear[:,dofs],angular[:,dofs]]
    velocity=np.linalg.lstsq(jacobian,np.array([.04,0.,.15,0.,0.,0.]),rcond=None)[0]
    requested=np.r_[velocity/np.asarray(env.vmax),np.zeros(7)]
    assert np.max(np.abs(requested))<1.
    reference=state.qref.at[0].set(fit.x)
    target,*_=jax.jit(lambda:project(True,reference,jnp.asarray(requested),guard))()
    delta=np.asarray(target-reference)[0]
    np.testing.assert_allclose(linear[:2,dofs]@delta,np.array([.04*env.dt,0.]),atol=3e-7)
    assert float(linear[2,dofs]@delta)<2e-6
    np.testing.assert_allclose(angular[:,dofs]@delta,0.,atol=3e-6)
    # The height limit is independent of the optional attitude limit.
    no_angle_settings=copy.deepcopy(settings);no_angle_settings['control']['startup_orientation_limit_deg']=0.
    no_angle=GeometryGuard(model,ids,no_angle_settings)
    target,*_=jax.jit(lambda:project(True,reference,jnp.asarray(requested),no_angle))()
    data=mjx.kinematics(env.model,state.data.replace(qpos=state.data.qpos.at[env.qids].set(target.ravel())))
    assert float(data.site_xpos[site,2])<=limit+2e-6


def test_actual_startup_height_check_reads_both_physical_paddles(numeric_two_arm_environment):
    import copy
    import jax.numpy as jnp
    from pingpong_controller.control.two_arm_safety import GeometryGuard
    _,model,ids,env,reset=numeric_two_arm_environment
    settings=copy.deepcopy(env.settings)
    settings['control'].update(startup_reference_z_min_m=1.,startup_reference_z_max_m=1.15,
        startup_height_termination_enabled=True)
    guard=GeometryGuard(model,ids,settings)
    state=reset(jnp.asarray(0),jnp.asarray(8))
    assert bool(guard.startup_height_valid(state.data))
    # Reference state is unchanged: actual RMP/PD tracking cannot bypass the
    # physical check, including a violation by the otherwise idle left paddle.
    for arm in (0,1):
        for height,valid in ((.9999,False),(1.,True),(1.15,True),(1.1501,False)):
            data=state.data.replace(site_xpos=state.data.site_xpos.at[env.sites[arm],2].set(height))
            assert bool(guard.startup_height_valid(data))==valid
    # Placed-start return room must not change the acquired self-air boundary.
    settings=copy.deepcopy(settings)
    settings['control'].update(startup_reference_z_min_m=.95,startup_air_reference_z_min_m=1.)
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    from pingpong_controller.control.two_arm_safety import project_joint_command
    scoped=GeometryGuard(model,ids,settings)
    probe=object.__new__(TwoArmJuggling);probe.c=settings['control']
    assert float(probe.startup_height_lower(8))==1.
    for stage in (9,11,12):assert float(probe.startup_height_lower(stage))==pytest.approx(.95)
    data=state.data.replace(site_xpos=state.data.site_xpos.at[env.sites[0],2].set(.98))
    assert bool(scoped.startup_height_valid(data))
    assert not bool(scoped.startup_height_valid(data,lower=jnp.array(1.)))
    import jax
    actions=jax.random.uniform(jax.random.PRNGKey(681),(8,14),minval=-1.,maxval=1.)
    def projected(selected,lower):
        return jax.jit(jax.vmap(lambda action:project_joint_command(env.model,state.data,selected,
            state.qref,state.rmp,state.delay_ring,action,env.vmax,env.qmin,env.qmax,env.dt,
            startup=True,startup_z_min_m=lower)))(actions)
    for a,b in zip(projected(guard,None),projected(scoped,jnp.array(1.))):
        np.testing.assert_array_equal(a,b)
    settings['control']['startup_height_termination_enabled']=False
    disabled=GeometryGuard(model,ids,settings)
    assert bool(disabled.startup_height_valid(data))


def test_cycle_stability_prefers_fixed_inward_tilt_without_penalizing_vertical_stroke():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import cycle_stability_cost
    normal=jnp.array([.27,0.,np.sqrt(1.-.27**2)])
    zero=jnp.zeros(3)
    cost=lambda velocity,omega,n:cycle_stability_cost(velocity,omega,n,normal,6.)
    assert float(cost(zero,zero,normal))==0.
    assert float(cost(jnp.array([0.,0.,.8]),zero,normal))==0.
    assert float(cost(zero,zero,jnp.array([0.,0.,1.])))>0.
    assert float(cost(zero,zero,normal.at[0].multiply(-1)))>0.
    assert 0<float(cost(jnp.ones(3)*10,jnp.ones(3)*10,-normal))<6.
    gradient=jax.grad(lambda n:cost(zero,zero,n))(jnp.array([0.,0.,1.]))
    assert float(gradient[0])<0.  # Gradient descent tilts inward, never upright.


def test_separate_cycle_costs_preserve_legacy_math_and_expose_the_xy_rotation_trade():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import cycle_motion_cost_parts,cycle_stability_cost
    up=jnp.array([0.,0.,1.]);zero=jnp.zeros(3)
    v=jnp.array([[.15,-.02,.8],[-.08,.04,-.6]])
    w=jnp.array([[.4,.2,0.],[0.,-.3,.6]])
    for flags in ({},{'linear_tail':True},{'quadratic':True}):
        parts=cycle_motion_cost_parts(v,w,32.,**flags)
        legacy=cycle_stability_cost(v,w,up,up,32.,orientation_weight=0.,**flags)
        assert float(parts.sum())==pytest.approx(float(legacy),rel=2e-6)
        weighted=cycle_motion_cost_parts(v,w,32.,angular_multiplier=8.,**flags)
        np.testing.assert_array_equal(weighted[0],parts[0])
        assert float(weighted[1])==pytest.approx(float(8*parts[1]),rel=2e-6)
        np.testing.assert_array_equal(cycle_motion_cost_parts(up*.8,zero,32.,angular_multiplier=8.,**flags),0.)
    # Measured trade: the common objective rewards a shorter XY stroke even
    # though rotation increases. Independent angular pricing reverses it.
    def measured(xy,angular,multiplier):
        linear=jnp.array([.03+.075*np.sqrt(xy/8),0.,.8])
        omega=jnp.array([0.,.1+.35*np.sqrt(angular/8),0.])
        return float(cycle_motion_cost_parts(linear,omega,32.,angular_multiplier=multiplier,quadratic=True).sum())
    assert measured(4.969,8.023,1)<measured(10.334,5.877,1)
    assert measured(4.969,8.023,8)>measured(10.334,5.877,8)


def test_startup_linear_tail_preserves_large_error_feedback_and_vertical_strokes():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import cycle_stability_cost
    up=jnp.array([0.,0.,1.]);zero=jnp.zeros(3)
    cost=lambda speed,tail:cycle_stability_cost(jnp.array([speed,0.,0.]),zero,up,up,4.,linear_tail=tail)
    assert float(cycle_stability_cost(up*.8,zero,up,up,4.,linear_tail=True))==0.
    assert float(cost(1.,True))>float(cost(.3,True))>float(cost(.3,False))
    assert float(jax.grad(lambda speed:cost(speed,True))(1.))>20*float(jax.grad(lambda speed:cost(speed,False))(1.))
    assert float(cost(-.3,True))==pytest.approx(float(cost(.3,True)))


def test_motion_only_cycle_cost_has_no_pose_pull_and_does_not_reward_fast_flips():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import cycle_stability_cost
    up=jnp.array([0.,0.,1.]);zero=jnp.zeros(3)
    cost=lambda normal,omega:cycle_stability_cost(up*.8,omega,normal,up,6.,linear_tail=True,orientation_weight=0.)
    for degrees in (0.,15.8,20.,35.):
        normal=jnp.array([jnp.sin(jnp.deg2rad(degrees)),0.,jnp.cos(jnp.deg2rad(degrees))])
        assert float(cost(normal,zero))==0.
        np.testing.assert_array_equal(jax.grad(lambda n:cost(n,zero))(normal),0.)
    angle=jnp.deg2rad(20.)
    slow=.2*cost(up,up*(angle/.2));fast=.02*cost(up,up*(angle/.02))
    assert float(fast)>float(slow)>0.


def test_explicit_startup_motion_cost_matches_v321_units_and_preserves_vertical_strokes():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_right_stability_components
    settings=dict(startup_right_angular_cost_per_s=15.,startup_right_flatness_cost_per_s=9.6,
                  startup_right_horizontal_cost_per_s=3.75)
    up=jnp.array([0.,0.,1.]);zero=jnp.zeros(3)
    cost=lambda v,w,n:startup_right_stability_components(v,w,n,jnp.array(0),settings)
    np.testing.assert_array_equal(cost(up*.8,zero,up),np.zeros(3))
    for axis in np.eye(3):
        # Full angular norm includes spin about the paddle normal.
        np.testing.assert_allclose(cost(zero,jnp.array(axis)*.45,up),[15.,0.,0.],atol=5e-6)
    normal=lambda deg:jnp.array([jnp.sin(jnp.deg2rad(deg)),0.,jnp.cos(jnp.deg2rad(deg))])
    np.testing.assert_allclose(cost(zero,zero,normal(1.)),[0.,9.6,0.],atol=3e-3)
    np.testing.assert_allclose(cost(zero,zero,normal(3.)),[0.,102.4,0.],atol=3e-3)
    assert float(cost(zero,zero,normal(.1))[1])==0.
    # A rapid return cannot evade the integrated angular travel charge.
    angle=jnp.deg2rad(20.)
    assert float(.02*cost(zero,up*angle/.02,up)[0])>float(.2*cost(zero,up*angle/.2,up)[0])>0.


def test_explicit_startup_motion_cost_has_no_passing_pose_or_velocity_gradient():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_right_stability_components
    settings=dict(startup_right_angular_cost_per_s=2.25,startup_right_flatness_cost_per_s=1.44,
                  startup_right_horizontal_cost_per_s=3.75)
    tilt=jnp.deg2rad(17.)
    normal=jnp.array([jnp.sin(tilt),0.,jnp.cos(tilt)])
    velocity=jnp.array([.2,-.1,.7]);omega=jnp.array([.4,-.8,.2])
    fn=lambda v,w,n:jnp.sum(startup_right_stability_components(v,w,n,jnp.array(1),settings))
    assert float(fn(velocity,omega,normal))==0.
    for gradient in jax.grad(fn,argnums=(0,1,2))(velocity,omega,normal):
        np.testing.assert_array_equal(gradient,np.zeros(3))


def test_quiet_contact_credit_preserves_vertical_strokes_and_rewards_real_flight_time():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_quiet_contact_bonus
    settings=dict(passing_quiet_contact_bonus_per_s=12.)
    zero=jnp.zeros(3)
    def credit(v=zero,w=zero,h=1.425,source=0.,arrival=0.,face=1.,seconds=.56,valid=True,target=1.425):
        return passing_quiet_contact_bonus(v,w,h,source,arrival,face,seconds,valid,settings,
            apex_target_m=target,height_scale_m=.025,center_scale_m=.01,flight_limit_s=.8)
    best=float(credit())
    assert best==pytest.approx(6.72)
    for vertical in (-3.,0.,3.):assert float(credit(v=jnp.array([0.,0.,vertical])))==pytest.approx(best)
    for axis in np.eye(3):assert 0<float(credit(w=jnp.asarray(axis)))<best
    assert 0<float(credit(v=jnp.array([.3,0.,.7])))<best
    assert float(credit(v=jnp.array([.3,0.,.7])))==pytest.approx(float(credit(v=jnp.array([-.3,0.,-.7]))))
    assert float(credit(h=1.3))<best*.05
    assert float(credit(source=.02))==pytest.approx(float(credit(arrival=.02)))
    assert float(credit(source=.02))<best
    assert float(credit(face=0.))==float(credit(valid=False))==float(credit(seconds=-1.))==0.
    assert float(credit(seconds=2.))==pytest.approx(12.*.8)
    assert float(credit(seconds=.14))/.14==pytest.approx(best/.56)
    assert float(credit(h=1.55,target=1.55))==pytest.approx(best)
    assert float(jax.grad(lambda x:credit(w=jnp.array([0.,0.,x])))(.8))<0.
    for gradient in jax.grad(lambda v,w:credit(v=v,w=w),argnums=(0,1))(zero,zero):
        np.testing.assert_array_equal(gradient,np.zeros(3))
    np.testing.assert_array_equal(jax.grad(lambda v:credit(v=v,valid=False))(zero),np.zeros(3))


def test_passing_ball_spin_cost_preserves_low_spin_solution_and_startup():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_ball_spin_cost
    settings=dict(passing_ball_spin_cost_per_s=.5,passing_ball_spin_deadband_rad_s=10.,
                  passing_ball_spin_scale_rad_s=20.)
    fn=lambda spin,phase,hits:passing_ball_spin_cost(spin,phase,hits,settings)
    for sign in (-1.,1.):
        assert float(fn(jnp.array([0.,sign*4.706,0.]),1,2))==0.
    high=jnp.array([-70.,0.,0.])
    assert float(fn(high,1,2))==pytest.approx(4.)
    assert float(fn(high,0,100))==0.
    assert float(fn(high,1,1))==0.
    for axis in np.eye(3):
        assert float(fn(jnp.asarray(axis)*70.,1,2))==pytest.approx(4.)
    gradient=jax.grad(lambda spin:fn(spin,1,2))(high)
    assert float(gradient[0])<0.  # Gradient descent removes negative spin.
    np.testing.assert_array_equal(jax.grad(lambda spin:fn(spin,0,100))(high),np.zeros(3))
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_departure_spin_cost
    settings=dict(settings,bootstrap_departure_spin_cost=20.)
    for axis in np.eye(3):
        assert float(bootstrap_departure_spin_cost(jnp.asarray(axis)*4.706,settings))==0.
        assert float(bootstrap_departure_spin_cost(jnp.asarray(axis)*40.,settings))==pytest.approx(45.)
    assert float(jax.grad(lambda v:bootstrap_departure_spin_cost(v,settings))(high)[0])<0.
    # Gate the event on actual first-right / first-left releases, not a
    # flight-time clock, reference pose, repeated contact or native rehearsal.
    for stage in (7,9,10,11,12):
        for arm,count in ((0,0),(1,1),(0,2),(1,0),(0,1)):
            env,s=_departure_exit_fixture(.01)
            if arm==0:
                mirror=jnp.array([-1.,1.,1.])
                s.data.qpos=s.data.qpos.at[:3].set(s.data.qpos[:3]*mirror)
                s.data.qvel=s.data.qvel.at[:3].set(s.data.qvel[:3]*mirror)
            s=s._replace(handoffs=jnp.array(count),next_arm=jnp.array(arm),
                contact=jnp.arange(2)==arm,contact_ecc=jnp.array([.006,.006]))
            s.data.qvel=s.data.qvel.at[3:6].set(jnp.array([40.,0.,0.]))
            old=env._events(s,*env.ball(s),stage)
            env.r=dict(env.r,bootstrap_departure_spin_cost=20.)
            ns,main,wrong,m=env._events(s,*env.ball(s),stage)
            expected=-45. if stage>=10 and count<2 and count==arm else 0.
            assert float(m['reward_bootstrap_departure_spin_cost'])==pytest.approx(expected)
            assert float(main)==float(old[1]) and bool(wrong)==bool(old[2])
            for name in old[3]:
                if name!='reward_bootstrap_departure_spin_cost':np.testing.assert_array_equal(old[3][name],m[name])
            for name in ns._fields:
                if name!='data':np.testing.assert_array_equal(getattr(old[0],name),getattr(ns,name))
            duplicate=env._events(ns,*env.ball(ns),stage)[3]
            assert float(duplicate['reward_bootstrap_departure_spin_cost'])==0.
            assert float(env._events(s._replace(phase=jnp.array(0)),*env.ball(s),stage)[3]['reward_bootstrap_departure_spin_cost'])==0.


def test_startup_ball_spin_cost_is_rotation_invariant_and_released_in_passing():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_ball_spin_cost
    settings=dict(startup_ball_spin_cost_per_s=1.,startup_ball_spin_deadband_rad_s=10.,
                  startup_ball_spin_scale_rad_s=20.)
    for axis in np.eye(3):
        assert float(startup_ball_spin_cost(jnp.asarray(axis)*40.,0,settings))==pytest.approx(2.25)
        assert float(startup_ball_spin_cost(jnp.asarray(axis)*4.7,0,settings))==0.
    spin=jnp.array([-40.,0.,0.])
    assert float(jax.grad(lambda x:startup_ball_spin_cost(x,0,settings))(spin)[0])<0.
    assert float(startup_ball_spin_cost(spin,1,settings))==0.
    np.testing.assert_array_equal(jax.grad(lambda x:startup_ball_spin_cost(x,1,settings))(spin),np.zeros(3))


def test_startup_orientation_teacher_keeps_translation_and_bounds_the_teaching_step(numeric_two_arm_environment):
    import mujoco as mj
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_orientation_teacher
    _,model,ids,env,reset=numeric_two_arm_environment
    state=reset(jnp.array(0),jnp.array(9));data=mj.MjData(model)
    data.qpos[:]=np.asarray(state.data.qpos);mj.mj_forward(model,data)
    translation=np.zeros((3,model.nv));rotation=np.zeros_like(translation)
    mj.mj_jacSite(model,data,translation,rotation,int(ids['sites'][0]))
    dofs=np.asarray(ids['dq'][:7]);linear=jnp.asarray(translation[:,dofs]);angular=jnp.asarray(rotation[:,dofs]);vmax=env.vmax
    teacher=lambda mean,error:startup_orientation_teacher(mean,linear,angular,error,vmax,gain=4.,max_step=.1)
    for raw in (jnp.array([.03,-.02,.04,.01,-.03,.02,.01]),jnp.full(7,.99)):
        target=jax.jit(teacher)(raw,jnp.array([.01,-.02,.03]));delta=target-raw
        assert np.max(np.abs(delta))<=.100001 and np.max(np.abs(target))<=1.000001
        np.testing.assert_allclose(linear@(vmax*delta),jnp.zeros(3),atol=3e-6)
        before=angular@(vmax*raw)+4.*jnp.array([.01,-.02,.03])
        after=angular@(vmax*target)+4.*jnp.array([.01,-.02,.03])
        assert float(jnp.linalg.norm(after))<float(jnp.linalg.norm(before))
    # All legitimate translational directions, especially the learned vertical
    # stroke, are zero-error solutions. No action is changed at execution.
    jac=np.r_[np.asarray(linear),np.asarray(angular)]
    for velocity in ([0.,0.,.2],[.05,-.03,.1]):
        joint=np.linalg.lstsq(jac,np.r_[velocity,[0.,0.,0.]],rcond=None)[0]
        mean=jnp.asarray(joint)/vmax;target=teacher(mean,jnp.zeros(3))
        np.testing.assert_allclose(target,mean,atol=2e-6)


def test_startup_orientation_imitation_uses_reference_and_releases_passing(numeric_two_arm_environment):
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_regularizer
    _,_,_,env,reset=numeric_two_arm_environment
    settings=dict(env.settings,actor_std_transform='phase',startup_left_rest_loss_coef=0.,
                  startup_right_orientation_loss_coef=1.,startup_right_orientation_teacher_gain=4.,
                  startup_right_orientation_teacher_step=.1)
    regularizer=actor_regularizer(settings,env)
    observation=env.observe(reset(jnp.array(0),jnp.array(9)))[0]
    obs=jnp.stack([observation,observation.at[-1].set(1.),observation])
    valid=jnp.array([True,True,False]);mean=jnp.tile(jnp.linspace(-.07,.07,14),(3,1));std=jnp.full((3,14),-3.)
    value,(dm,ds)=jax.jit(jax.value_and_grad(regularizer,argnums=(0,1)))(mean,std,obs,valid)
    assert np.isfinite(value) and float(value)>0.
    assert float(jnp.linalg.norm(dm[0,:7]))>1e-5 and bool(jnp.all(ds[0,:7]>0))
    np.testing.assert_array_equal(dm[0,7:],0.);np.testing.assert_array_equal(ds[0,7:],0.)
    np.testing.assert_array_equal(dm[1:],0.);np.testing.assert_array_equal(ds[1:],0.)
    # A measured-joint change with opposite tracking error preserves qref.
    changed=obs.at[0,:7].add(.03).at[0,28:35].add(-.03/env.t['observation_reference_scale_rad'])
    assert float(regularizer(mean,std,changed,valid))==pytest.approx(float(value),rel=1e-5,abs=1e-7)
    assert float(regularizer(mean,std,obs.at[:,-1].set(1.),valid))==0.
    assert float(regularizer(mean,std,obs,jnp.zeros(3,bool)))==0.
    # Mirroring/receiver reordering still selects the physical right arm.
    mirrored=obs.at[0,-3].set(0.).at[0,-2].set(1.)
    signs=jnp.asarray(env.t['mirror_joint_signs'])
    switched=mean.at[0,:7].set(mean[0,7:]*signs).at[0,7:].set(mean[0,:7]*signs)
    assert float(regularizer(switched,std,mirrored,valid))==pytest.approx(float(value),rel=1e-5,abs=1e-7)
    # Servo compensation can require a moving reference while the actual
    # paddle stays flat. The variance-only mode must not pull those means.
    variance_only=actor_regularizer(dict(settings,startup_right_orientation_teacher_step=0.),env)
    variance_value,(variance_dm,variance_ds)=jax.jit(jax.value_and_grad(variance_only,argnums=(0,1)))(mean,std,obs,valid)
    assert float(variance_value)==pytest.approx(float(jnp.mean(jnp.exp(2*std[0,:7]))))
    np.testing.assert_array_equal(variance_dm,0.)
    assert bool(jnp.all(variance_ds[0,:7]>0))
    np.testing.assert_array_equal(variance_ds[0,7:],0.)
    np.testing.assert_array_equal(variance_ds[1:],0.)
    assert float(variance_only(mean,std,obs.at[:,-1].set(1.),valid))==0.
    assert float(variance_only(mean,std,obs,jnp.zeros(3,bool)))==0.


def test_startup_xy_anchor_covers_initial_stroke_and_releases_passing():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_xy_anchor_cost
    cost=lambda p,phase,hits:startup_xy_anchor_cost(p,phase,hits,2,4.,.4,.002,.02)
    assert float(cost(jnp.array([.001,0.,.5]),0,0))==0.
    assert float(cost(jnp.array([0.,0.,.5]),0,0))==0.  # Vertical launch remains free.
    p=jnp.array([0.,.05,.1])
    for hits in (0,1,2):assert float(cost(p,0,hits))==pytest.approx(22.4,abs=1e-5)
    assert float(cost(p,0,3))==pytest.approx(2.24,abs=1e-5)
    assert float(cost(p,1,0))==0.
    assert float(jax.grad(lambda y:cost(p.at[1].set(y),0,0))(.05))>0.
    # The linear tail is C1 at two scales and keeps a nonzero slope farther out.
    grad=jax.grad(lambda y:cost(p.at[1].set(y),0,0))
    assert float(grad(.042-1e-6))==pytest.approx(float(grad(.042+1e-6)),rel=1e-4)
    assert float(grad(.2))==pytest.approx(float(grad(.08)))


@pytest.mark.parametrize('phase,stage',[(0,9),(1,7)])
def test_self_failure_override_preserves_physics_and_passing(numeric_two_arm_environment,phase,stage):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,base,_=numeric_two_arm_environment
    candidate=copy.copy(base)
    candidate.r=dict(base.r,self_failure_cost=100.,self_safety_failure_cost=150.)
    s=base.reset(jnp.array(0),jnp.array(stage),stagger=False)
    q=s.data.qpos.at[base.ball_q:base.ball_q+3].set(base.nominal[0].at[2].set(.79))
    s=s._replace(data=mjx.forward(base.model,s.data.replace(qpos=q)),phase=jnp.array(phase))
    a=jax.jit(base.step)(s,jnp.zeros(14),jnp.array(stage))
    b=jax.jit(candidate.step)(s,jnp.zeros(14),jnp.array(stage))
    assert bool(a[4]) and bool(b[4]) and float(a[5]['failure_counts'][1])==1.
    assert float(b[3]-a[3])==pytest.approx(-80. if phase==0 else 0.,abs=1e-5)
    for field in s._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_array_equal(x,y)


def test_native_rim_projection_changes_reward_without_changing_contact_dynamics(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,base,reset=numeric_two_arm_environment
    native=copy.copy(base);native.r=dict(base.r,self_contact_center_excess_cost=2.5,
        self_contact_center_excess_radius_m=.0015,self_contact_center_excess_scale_m=.02,
        self_sustain_per_s=120.,self_contact_center_metric='native')
    projected=copy.copy(native);projected.r=dict(native.r,self_contact_center_metric='native_projected')
    s=reset(jnp.array(0),jnp.array(8))
    R=s.data.site_xmat[base.sites[0]]
    ball=s.data.site_xpos[base.sites[0]]+.085*R[:,0]+.016*R[:,2]
    data=s.data.replace(qpos=s.data.qpos.at[base.ball_q:base.ball_q+3].set(ball),
        qvel=s.data.qvel.at[base.ball_dq:base.ball_dq+3].set(-R[:,2]))
    s=s._replace(data=mjx.forward(base.model,data),phase=jnp.array(0),flight_phase=jnp.array(0),
        next_arm=jnp.array(0),flight_sender=jnp.array(0),flight_receiver=jnp.array(0),
        flight_active=jnp.array(True),flight_ticks=jnp.array(450),flight_height=jnp.array(1.425),
        launched=jnp.array(True),pass_started=jnp.array(False))
    a=jax.jit(native.step)(s,jnp.zeros(14),jnp.array(8))
    b=jax.jit(projected.step)(s,jnp.zeros(14),jnp.array(8))
    assert float(a[5]['self_hits'])==1. and float(b[5]['self_hits'])==1.
    assert float(b[5]['self_projected_center_sum'])>float(b[5]['self_center_sum'])+.005
    delta=float(b[5]['reward_self_contact_center_excess']-a[5]['reward_self_contact_center_excess'])
    assert delta<-1. and float(b[3]-a[3])==pytest.approx(delta,abs=1e-4)
    for field in s._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('phase,stage',[(0,8),(1,7)])
def test_flight_weighted_centering_changes_only_reward_and_keeps_passing_exact(numeric_two_arm_environment,phase,stage):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,base,reset=numeric_two_arm_environment
    contact=copy.copy(base);contact.r=dict(base.r,self_contact_center_excess_cost=2.5,
        self_contact_center_excess_radius_m=.0015,self_contact_center_excess_scale_m=.02,
        self_sustain_per_s=120.,self_contact_center_metric='native_projected',self_contact_center_clock='contact')
    timed=copy.copy(contact);timed.r=dict(contact.r,self_contact_center_clock='flight_time')
    s=reset(jnp.array(0),jnp.array(stage));R=s.data.site_xmat[base.sites[0]]
    ball=s.data.site_xpos[base.sites[0]]+.085*R[:,0]+.016*R[:,2]
    data=s.data.replace(qpos=s.data.qpos.at[base.ball_q:base.ball_q+3].set(ball),
        qvel=s.data.qvel.at[base.ball_dq:base.ball_dq+3].set(-R[:,2]))
    s=s._replace(data=mjx.forward(base.model,data),phase=jnp.array(phase),flight_phase=jnp.array(phase),
        next_arm=jnp.array(0),flight_sender=jnp.array(phase),flight_receiver=jnp.array(0),
        flight_active=jnp.array(True),flight_ticks=jnp.array(100),flight_height=jnp.array(1.425),
        launched=jnp.array(True),pass_started=jnp.array(phase==1))
    a=jax.jit(contact.step)(s,jnp.zeros(14),jnp.array(stage))
    b=jax.jit(timed.step)(s,jnp.zeros(14),jnp.array(stage))
    delta=float(b[5]['reward_self_contact_center_excess']-a[5]['reward_self_contact_center_excess'])
    if phase==0:
        assert float(a[5]['self_hits'])==float(b[5]['self_hits'])==1.
        nominal_z=float(base.nominal[0,2])+base.p['ball_radius']+base.p['racket_half_thickness']
        reference=2*np.sqrt(2*(base.t['apex_target_m']-nominal_z)/base.p['gravity'])
        ratio=float(b[5]['self_completed_time_sum_s'])/reference
        assert float(b[5]['reward_self_contact_center_excess'])==pytest.approx(float(a[5]['reward_self_contact_center_excess'])*ratio,rel=2e-5)
        assert delta>10.
    else:
        assert delta==0.
    assert float(b[3]-a[3])==pytest.approx(delta,abs=1e-4)
    for field in s._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('phase,stage',[(0,9),(1,7)])
def test_startup_xy_anchor_changes_only_phase_zero_reward(numeric_two_arm_environment,phase,stage):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,base,_=numeric_two_arm_environment
    candidate=copy.copy(base);candidate.r=dict(base.r,startup_xy_anchor_per_s=4.,startup_xy_anchor_late_per_s=.4)
    s=base.reset(jnp.array(0),jnp.array(stage),stagger=False)
    changed=s.data.qpos.at[base.qids[0]].add(.03)
    s=s._replace(data=mjx.forward(base.model,s.data.replace(qpos=changed)),phase=jnp.array(phase))
    a=jax.jit(base.step)(s,jnp.zeros(14),jnp.array(stage));b=jax.jit(candidate.step)(s,jnp.zeros(14),jnp.array(stage))
    delta=float(b[5]['reward_startup_xy_anchor_cost'])
    assert (delta<0)==(phase==0)
    assert float(b[3]-a[3])==pytest.approx(delta,abs=1e-5)
    for field in s._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('phase,flight_ticks,wrong,expected',[(0,560,False,-3.705625),(0,10,True,-3.705625),(1,560,False,0.)])
def test_self_center_excess_settles_once_including_failed_physical_contacts(phase,flight_ticks,wrong,expected):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(0)
    env.r=dict(env.r,self_contact_center_excess_cost=1.,self_contact_center_excess_radius_m=.0015,
        self_contact_center_excess_scale_m=.02)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_phase=jnp.array(0),
        flight_ticks=jnp.array(flight_ticks))
    point=env.nominal[0]+jnp.array([.04,0.,0.])
    s.data.contact.pos=point[None,:];s.data.qpos=s.data.qpos.at[:3].set(point+jnp.array([0.,0.,.021]))
    ns,_,bad,m=env._events(s,*env.ball(s),9)
    assert bool(bad)==wrong
    assert float(m['reward_self_contact_center_excess'])==pytest.approx(expected,abs=1e-5)
    _,_,_,repeat=env._events(ns,*env.ball(ns),9)
    assert float(repeat['reward_self_contact_center_excess'])==0.


@pytest.mark.parametrize('stage,flight_id,height,phase,expected',[
    (9,1,1.14,0,1.),(9,2,1.249,0,1.),(9,3,1.4,0,1.),
    (9,4,1.425,0,4.),(9,4,1.225,0,-2.4),(8,1,1.425,0,4.),(7,4,1.425,1,0.)])
def test_self_apex_event_is_immediate_signed_once_and_keeps_transition_exemption(stage,flight_id,height,phase,expected):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_apex_target
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,self_apex_event_gain=4.,self_transition_apex_event_gain=1.,self_apex_event_scale_m=.1)
    env.t=dict(env.t,startup_apex_schedule_m=[1.14,1.249,1.4,1.425])
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(0),flight_sender=jnp.array(0),
        flight_phase=jnp.array(phase),flight_id=jnp.array(flight_id),apex_seen=jnp.array(False),flight_height=jnp.array(height))
    s.data.qpos=s.data.qpos.at[2].set(height);s.data.qvel=s.data.qvel.at[2].set(-.01)
    ns,_,_,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    target=float(self_apex_target(flight_id,stage,env.t))
    placed=float(env.nominal[0,2])+env.p['ball_radius']+env.p['racket_half_thickness']
    reference_age=np.sqrt(2*max(target-placed,env.r['departure_minimum_rise_m'])/env.p['gravity'])
    assert float(m['reward_self_apex_event'])==pytest.approx(expected*float(s.flight_age)/reference_age,abs=1e-5)
    if stage==9 and flight_id<=3:
        assert float(m['self_transition_apex_count'])==1. and float(m['self_apex_count'])==0.
    _,_,_,repeat=env._events(ns,env.ball(ns)[0],jnp.array([0.,0.,.01]),stage)
    assert float(repeat['reward_self_apex_event'])==0.


@pytest.mark.parametrize('stage,flight_id,scale',[(9,1,.1),(9,2,.1),(9,3,.1),(9,4,.03),(8,1,.03)])
def test_steady_apex_reward_width_does_not_tighten_the_placed_transition(stage,flight_id,scale):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_apex_target,self_apex_event_reward
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,self_apex_event_gain=4.,self_transition_apex_event_gain=1.,
        self_apex_event_scale_m=.03,self_transition_apex_event_scale_m=.1)
    env.t=dict(env.t,startup_apex_schedule_m=[1.14,1.249,1.4,1.425])
    target=float(self_apex_target(flight_id,stage,env.t));height=target+.02
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_sender=jnp.array(0),
        flight_phase=jnp.array(0),flight_id=jnp.array(flight_id),apex_seen=jnp.array(False),flight_height=jnp.array(height))
    s.data.qpos=s.data.qpos.at[2].set(height);s.data.qvel=s.data.qvel.at[2].set(-.01)
    ns,_,_,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    gain=1. if stage==9 and flight_id<=3 else 4.
    placed=float(env.nominal[0,2])+env.p['ball_radius']+env.p['racket_half_thickness']
    reference_age=np.sqrt(2*max(target-placed,env.r['departure_minimum_rise_m'])/env.p['gravity'])
    expected=self_apex_event_reward(height,target,gain,scale,s.flight_age,reference_age)
    assert float(m['reward_self_apex_event'])==pytest.approx(float(expected),abs=2e-5)
    if stage==9 and flight_id<=3:
        assert float(m['self_transition_apex_count'])==1. and float(m['self_apex_count'])==0.
    _,_,_,repeat=env._events(ns,env.ball(ns)[0],jnp.array([0.,0.,.01]),stage)
    assert float(repeat['reward_self_apex_event'])==0.


def test_passing_apex_margin_cost_is_one_sided_bounded_and_has_a_floor_margin():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_apex_margin_cost
    cost=lambda h:passing_apex_margin_cost(h,1.40,.025,400.)
    assert float(cost(1.40))==pytest.approx(200.,abs=.002)
    assert float(cost(1.41))==pytest.approx(400.*.6**2/(1+.6**2),abs=.002)
    assert 0.<float(cost(1.42))<float(cost(1.41))<float(cost(1.39))<400.
    for h in (1.425,1.45,1.50,1.65):
        assert float(cost(h))==0.
        assert float(jax.grad(cost)(jnp.asarray(h)))==0.
    assert float(jax.grad(cost)(jnp.asarray(1.41)))<0.
    assert float(passing_apex_margin_cost(1.39,1.40,.025,0.))==0.


@pytest.mark.parametrize('stage,sender,height,phase,started,active,expected',[
    (7,0,1.40,1,True,True,-200.),(7,1,1.40,1,True,True,-200.),
    (10,0,1.40,1,True,True,-200.),(10,1,1.40,1,True,True,-200.),
    (11,0,1.40,1,True,True,-200.),(12,1,1.40,1,True,True,-200.),
    (10,0,1.425,1,True,True,0.),(11,1,1.50,1,True,True,0.),
    (9,0,1.14,0,False,True,0.),(9,0,1.249,0,False,True,0.),
    (9,0,1.40,0,False,True,0.),(9,0,1.39,0,False,True,0.),
    (11,0,1.14,0,False,True,0.),(8,0,1.39,0,False,True,0.),
    (10,0,1.39,1,False,False,0.),
])
def test_passing_apex_margin_cost_settles_once_and_exempts_startup_and_reset(
        stage,sender,height,phase,started,active,expected):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,passing_apex_margin_cost=400.,passing_apex_margin_m=.025)
    s=s._replace(phase=jnp.array(phase),next_arm=jnp.array(1-sender),
        flight_sender=jnp.array(sender),flight_phase=jnp.array(phase),
        flight_id=jnp.array(1),apex_seen=jnp.array(False),flight_height=jnp.array(height),
        pass_started=jnp.array(started),flight_active=jnp.array(active))
    s.data.qpos=s.data.qpos.at[2].set(height);s.data.qvel=s.data.qvel.at[2].set(-.01)
    ns,_,_,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    assert float(m['reward_passing_apex_margin_cost'])==pytest.approx(expected,abs=.002)
    _,_,_,again=env._events(ns,env.ball(ns)[0],jnp.array([0.,0.,.01]),stage)
    assert float(again['reward_passing_apex_margin_cost'])==0.


def test_passing_apex_margin_cost_changes_reward_only_in_a_native_physics_step(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,base,_=numeric_two_arm_environment
    candidate=copy.copy(base);candidate.r=dict(base.r,passing_apex_margin_cost=400.,passing_apex_margin_m=.025)
    s=base.reset(jnp.array(0),jnp.array(7),stagger=False)
    position=jnp.mean(base.nominal,axis=0).at[2].set(1.405)
    d=s.data.replace(qpos=s.data.qpos.at[base.ball_q:base.ball_q+3].set(position),
        qvel=s.data.qvel.at[base.ball_dq:base.ball_dq+3].set(jnp.array([0.,0.,.002])))
    s=s._replace(data=d,flight_active=jnp.array(True),flight_phase=jnp.array(1),
        flight_sender=jnp.array(0),flight_id=jnp.array(1),apex_seen=jnp.array(False),
        flight_height=jnp.array(1.405),pass_started=jnp.array(True),launched=jnp.array(True),
        elapsed_ticks=jnp.array(100),last_hit_ticks=jnp.array(100),flight_ticks=jnp.array(200))
    original=jax.jit(base.step)(s,jnp.zeros(14),jnp.array(7))
    changed=jax.jit(candidate.step)(s,jnp.zeros(14),jnp.array(7))
    assert not bool(original[4]) and not bool(changed[4])
    cost=float(changed[5]['reward_passing_apex_margin_cost'])
    assert cost<0.
    assert float(changed[3]-original[3])==pytest.approx(cost,abs=2e-5)
    assert float(changed[5]['reward_cost']-original[5]['reward_cost'])==pytest.approx(cost,abs=2e-5)
    for field in s._fields:
        if field!='episode_return':
            for a,b in zip(jax.tree_util.tree_leaves(getattr(original[0],field)),jax.tree_util.tree_leaves(getattr(changed[0],field))):
                np.testing.assert_array_equal(a,b)
    again=jax.jit(candidate.step)(changed[0],jnp.zeros(14),jnp.array(7))
    assert float(again[5]['reward_passing_apex_margin_cost'])==0.


def test_apex_event_time_weight_prevents_short_flight_reward_farming():
    import jax
    from pingpong_controller.tasks.two_arm_juggling.rewards import self_apex_event_reward
    reward=lambda height,age:self_apex_event_reward(height,1.425,4.,.1,age,.28)
    for height in (1.425,1.225):
        for age in (.05,.1,.28):
            assert float(reward(height,age)/age)==pytest.approx(float(reward(height,.28)/.28))
        assert float(reward(height,.1)+reward(height,.18))==pytest.approx(float(reward(height,.28)))
    assert float(reward(1.425,0.))==0.
    assert float(jax.grad(lambda height:reward(height,.28))(1.25))>0.


def test_self_center_cost_survives_terminal_mask_without_changing_physics(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    base=copy.copy(original);base.guard=copy.copy(original.guard)
    base.guard.ball_forbidden=lambda data,ball,radius:jnp.asarray(True)
    candidate=copy.copy(base)
    candidate.r=dict(base.r,self_contact_center_excess_cost=1.,self_contact_center_excess_radius_m=.0015,
        self_contact_center_excess_scale_m=.02)
    s=base.reset(jnp.array(0),jnp.array(9),stagger=False)
    ball=base.nominal[0]+jnp.array([.04,0.,.0199])
    s=s._replace(data=s.data.replace(qpos=s.data.qpos.at[base.ball_q:base.ball_q+3].set(ball)))
    a=jax.jit(base.step)(s,jnp.zeros(14),jnp.array(9))
    b=jax.jit(candidate.step)(s,jnp.zeros(14),jnp.array(9))
    assert bool(a[4]) and bool(b[4])
    assert float(b[5]['reward_self_contact_center_excess'])<0.
    delta=b[5]['reward_self_contact_center_excess']
    assert float(b[3]-a[3])==pytest.approx(float(delta),abs=1e-5)
    assert float(b[5]['reward_cost']-a[5]['reward_cost'])==pytest.approx(float(delta),abs=1e-5)
    for x,y in zip(jax.tree_util.tree_leaves(a[0]),jax.tree_util.tree_leaves(b[0])):
        np.testing.assert_array_equal(x,y)


def test_passing_joint_readiness_preserves_startup_and_prefers_inward_reference():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_joint_readiness_cost
    reference=jnp.array([[.1,-.8,.4,1.5,.9,-.13,.2],[-.1,-.8,-.4,-1.5,-.9,-.13,-.2]])
    cost=lambda q,phase,hits:passing_joint_readiness_cost(q,reference,phase,hits,.35,6.)
    assert float(cost(reference,1,2))==0.
    drift=reference+.2
    assert float(cost(drift,0,20))==0.
    assert float(cost(drift,1,1))==0.
    assert 0<float(cost(drift,1,2))<6.
    assert np.all(np.asarray(jax.grad(lambda q:cost(q,1,2))(drift))>0.)
    signs=jnp.array([-1.,1.,-1.,-1.,-1.,1.,-1.])
    mirrored=passing_joint_readiness_cost(drift[::-1]*signs,reference[::-1]*signs,1,2,.35,6.)
    assert float(mirrored)==pytest.approx(float(cost(drift,1,2)))


def test_near_contact_reference_frees_idle_early_flight_and_ascending_outputs():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        receiver_near_contact,anchored_actor_loss,bound_startup_mean,actor_log_std_transform)
    params,batch=_mean_bound_fixture(phase=1.,raw_mean=.4)
    params['log_std']=jnp.full((2,14),-1.)
    obs=batch.obs.at[:,-1].set(1.)
    obs=obs.at[:,106].set(-.8).at[:,80].set(.1).at[:,56].set(-.7)
    obs=obs.at[:,58].set(.4).at[:,70].set(.5)
    obs=obs.at[1,58].set(.8).at[1,70].set(.9)
    obs=obs.at[2,70].set(.2)
    expected=np.ones(16,dtype=bool);expected[1:3]=False
    np.testing.assert_array_equal(receiver_near_contact(obs,[.25,.1,.4]),expected)
    settings=dict(actor_std_transform='phase',actor_startup_std_scale=.5,
        min_log_std=-5.,max_log_std=0.,phase_policy_anchor_kl_coef=.001,
        passing_anchor_kl_multiplier=200.,passing_anchor_scope='receiver_near_contact',
        task=dict(observation_position_scale_m=[.25,.1,.4]))
    transform=actor_log_std_transform(settings)
    mean=bound_startup_mean(jnp.full((16,14),.4),obs)
    scale=transform(params['log_std'],obs)
    anchor=anchored_actor_loss(settings,params,bound_startup_mean,transform)
    valid=jnp.arange(16)<4
    change=jnp.zeros_like(mean).at[0,7:].set(.4).at[1:3,:].set(.4)
    assert float(anchor(params,mean+change,scale,obs,valid)[0])==0.
    change=change.at[3,:7].set(.1)
    gradient=jax.grad(lambda mu:anchor(params,mu,scale,obs,valid)[0])(mean+change)
    assert np.all(np.asarray(gradient[3,:7])>0.)
    np.testing.assert_array_equal(gradient[3,7:],0.)
    np.testing.assert_array_equal(gradient[1:3],0.)
    assert float(anchor(params,mean+change,scale,obs,jnp.zeros(16,bool))[0])==0.


def test_passing_joint_reference_has_centered_face_and_geometric_clearance(numeric_two_arm_environment):
    from pathlib import Path
    from types import SimpleNamespace
    import mujoco as mj
    import jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.control.two_arm_safety import GeometryGuard
    _,model,ids,_,_=numeric_two_arm_environment
    settings=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v2.toml').training
    q=np.deg2rad(settings['task']['right_passing_prepare_degrees'])
    q=np.stack([q,q*np.asarray(settings['task']['mirror_joint_signs'])])
    native=mj.MjData(model);native.qpos[ids['q']]=q.ravel();mj.mj_forward(model,native)
    guard=GeometryGuard(model,ids,settings)
    data=SimpleNamespace(geom_xmat=jnp.asarray(native.geom_xmat.reshape(-1,3,3)),
        geom_xpos=jnp.asarray(native.geom_xpos),site_xpos=jnp.asarray(native.site_xpos))
    assert bool(guard.valid(data,.05))
    assert float(jnp.min(guard.distances(data)))>.20
    assert float(jnp.min(guard.pair_distances(data,guard.self_left,guard.self_right)))>.06
    normals=native.site_xmat[ids['sites']].reshape(2,3,3)[:,:,2]
    distance=settings['physics']['ball_radius']+settings['physics']['racket_half_thickness']
    targets=np.asarray(guard.nominal)+np.array([0.,0.,distance])
    np.testing.assert_allclose(native.site_xpos[ids['sites']]+distance*normals,targets,atol=1e-6)
    assert normals[0,0]>.25 and normals[1,0]<-.25


def test_left_default_pose_imitation_damps_motion_only_before_passing():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_left_rest_loss
    obs=jnp.zeros((2,114)).at[1,-1].set(1.)
    # Startup: qref is +.01 rad from prepare and measured dq is +.08 rad/s.
    # The observation holds dq/vmax=.02, not physical rad/s.
    obs=obs.at[0,7:14].set(.01).at[0,21:28].set(.02)
    mean=jnp.zeros((2,14));scales=jnp.full_like(mean,-5.)
    loss=lambda mu:startup_left_rest_loss(mu,scales,obs,None,coefficient=24.,reference_tracking=1.,
          position_error_scale=.35,velocity_limits=jnp.ones(7)*4.,teacher_damping=.5)
    gradient=jax.grad(loss)(mean)
    assert np.all(np.asarray(gradient[0,7:])>0.)
    np.testing.assert_array_equal(gradient[0,:7],0.)
    np.testing.assert_array_equal(gradient[1],0.)
    target=mean.at[0,7:].set(-.02)
    # Position feedback is -.01 and braking is -.5*(.08/4)=-.01.
    assert float(loss(target))==pytest.approx(24.*np.exp(-10),rel=1e-5)
    np.testing.assert_allclose(jax.grad(loss)(target),0.,atol=1e-7)
    assert float(loss(target))<float(loss(mean))
    # The same normalized velocity at a different physical speed limit has
    # the same braking fraction. Only position feedback changes with vmax.
    braking_obs=obs.at[0,7:14].set(0.)
    limits=jnp.linspace(1.,4.,7)
    braking=lambda mu:startup_left_rest_loss(mu,scales,braking_obs,None,coefficient=24.,reference_tracking=1.,
          position_error_scale=.35,velocity_limits=limits,teacher_damping=.5)
    np.testing.assert_allclose(jax.grad(braking)(mean.at[0,7:].set(-.01)),0.,atol=1e-7)


def test_quiet_arm_variance_can_learn_below_old_floor_without_changing_reference_coordinates():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_log_std_transform,startup_left_rest_loss
    from pingpong_controller.tasks.two_arm_juggling.spec import compatible_reference_distribution
    old=dict(actor_mean_transform='startup_tanh',actor_std_transform='phase',actor_startup_std_scale=.5,
             min_log_std=-5.,max_log_std=0.)
    new=dict(old,min_log_std=-8.)
    assert compatible_reference_distribution(old,new)
    assert not compatible_reference_distribution(new,old)
    assert not compatible_reference_distribution(old,dict(new,actor_mean_transform='phase_bounded'))
    bounded=dict(new,actor_mean_transform='phase_bounded',actor_mean_linear_fraction=.98)
    assert compatible_reference_distribution(old,bounded,startup_only=True)
    assert not compatible_reference_distribution(bounded,old,startup_only=True)
    assert not compatible_reference_distribution(old,dict(bounded,actor_std_transform='shared'),startup_only=True)
    assert not compatible_reference_distribution(old,dict(bounded,actor_mean_transform='unknown'),startup_only=True)
    obs=jnp.zeros((1,114));mean=jnp.zeros((1,14));base=jnp.full((2,14),-4.4)
    def penalty(settings,scale):
        std=actor_log_std_transform(settings)(scale,obs)
        return startup_left_rest_loss(mean,std,obs,None,coefficient=24.)
    before=jax.grad(lambda scale:penalty(old,scale))(base)
    after=jax.grad(lambda scale:penalty(new,scale))(base)
    np.testing.assert_array_equal(before[0,7:],0.)
    assert np.all(np.asarray(after[0,7:])>0.)
    np.testing.assert_array_equal(after[1],0.)


def critic_block(values,name):
    from pingpong_controller.tasks.two_arm_juggling.spec import CRITIC_BASE_DIM,CRITIC_PRIVILEGED_BLOCKS
    start=CRITIC_BASE_DIM
    for key,size in CRITIC_PRIVILEGED_BLOCKS:
        if key==name:return np.asarray(values[start:start+size])
        start+=size
    raise AssertionError(name)


def test_privileged_velocities_match_native_mujoco_without_actor_information_leak(numeric_two_arm_environment):
    import jax.numpy as jnp
    import mujoco as mj
    from mujoco import mjx
    from pingpong_controller.tasks.two_arm_juggling.privileged import racket_world_velocities
    cfg,model,ids,env,reset=numeric_two_arm_environment
    s=reset(0,9)
    qpos=s.data.qpos.at[env.ball_q+3:env.ball_q+7].set(jnp.array([np.sqrt(.5),0.,np.sqrt(.5),0.]))
    qvel=s.data.qvel.at[env.dqids].set(jnp.linspace(-.7,.7,14))
    qvel=qvel.at[env.ball_dq+3:env.ball_dq+6].set(jnp.array([2.,-3.,4.]))
    # Deliberately refresh kinematics alone, matching the post-integration
    # environment path; a stale cvel must not silently replace current qvel.
    s=s._replace(data=mjx.kinematics(env.model,s.data.replace(qpos=qpos,qvel=qvel)))
    native=mj.MjData(model);native.qpos[:]=np.asarray(qpos);native.qvel[:]=np.asarray(qvel)
    native.ctrl[:]=np.asarray(s.data.ctrl);mj.mj_forward(model,native)
    linear,angular=racket_world_velocities(env,s)
    for arm,site in enumerate(ids['sites']):
        velocity=np.zeros(6);mj.mj_objectVelocity(model,native,mj.mjtObj.mjOBJ_SITE,int(site),velocity,0)
        np.testing.assert_allclose(linear[arm],velocity[3:],rtol=2e-5,atol=2e-6)
        np.testing.assert_allclose(angular[arm],velocity[:3],rtol=2e-5,atol=2e-6)
    ball_velocity=np.zeros(6);mj.mj_objectVelocity(model,native,mj.mjtObj.mjOBJ_BODY,env.ball_body,ball_velocity,0)
    actor,critic=env.observe(s)
    np.testing.assert_allclose(critic_block(critic,'true_ball_spin')*env.t['critic_ball_spin_scale_rad_s'],ball_velocity[:3],atol=2e-6)
    np.testing.assert_allclose(critic_block(critic,'racket_linear_velocity').reshape(2,3)*env.t['critic_racket_velocity_scale_m_s'],linear,atol=2e-6)
    _,left=env.observe(s._replace(next_arm=jnp.array(1)))
    np.testing.assert_allclose(critic_block(left,'true_ball_spin')*env.t['critic_ball_spin_scale_rad_s'],ball_velocity[:3]*[1,-1,-1],atol=2e-6)
    np.testing.assert_allclose(critic_block(left,'racket_angular_velocity').reshape(2,3)*env.t['critic_racket_angular_scale_rad_s'],np.asarray(angular)[::-1]*[1,-1,-1],atol=2e-6)
    private=s._replace(reference_history=s.reference_history+.01,delay_ring=s.delay_ring+.02,
        rmp=s.rmp._replace(q=s.rmp.q+.03),data=s.data.replace(qpos=s.data.qpos.at[env.ball_q].add(.01)))
    private_actor,private_critic=env.observe(private)
    np.testing.assert_array_equal(actor,private_actor)
    np.testing.assert_array_equal(critic[:133],private_critic[:133])
    assert not np.array_equal(critic[133:],private_critic[133:])
    assert critic.shape==(CRITIC_DIM,) and np.all(np.isfinite(critic))


def test_critic_distinguishes_identical_startup_physics_with_different_future_goals(numeric_two_arm_environment):
    from pingpong_controller.tasks.two_arm_juggling.spec import FINAL_STAGE,LAUNCH_STABLE_STAGE,CRITIC_DIM
    _,_,_,env,reset=numeric_two_arm_environment
    # The actor has identical real-world inputs, but the self-hold course
    # and full task have different rewards/dynamics once stability is reached.
    hold=reset(0,LAUNCH_STABLE_STAGE);passing=reset(0,FINAL_STAGE)
    a,va=env.observe(hold);b,vb=env.observe(passing)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(va[:866],vb[:866])
    assert va.shape==vb.shape==(CRITIC_DIM,)
    np.testing.assert_array_equal(critic_block(va,'curriculum_task'),np.eye(13)[LAUNCH_STABLE_STAGE])
    np.testing.assert_array_equal(critic_block(vb,'curriculum_task'),np.eye(13)[FINAL_STAGE])
    assert not np.array_equal(va,vb)


def test_critic_distinguishes_handoff_reward_phases_with_identical_physics(numeric_two_arm_environment):
    import copy
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_handoff_progress_reward
    _,_,_,original,reset=numeric_two_arm_environment
    env=copy.copy(original)
    env.r=dict(original.r,bootstrap_handoff_progress_per_s=300.,bootstrap_handoff_progress_limit=8,
               bootstrap_handoff_center_scale_m=0.)
    s=reset(0,BRIDGE_STAGE)._replace(phase=jnp.array(1),next_arm=jnp.array(0),
        launched=jnp.array(True),pass_started=jnp.array(True),flight_active=jnp.array(True),
        flight_phase=jnp.array(1),flight_sender=jnp.array(1),flight_receiver=jnp.array(0),
        elapsed_ticks=jnp.array(4500),pass_start_ticks=jnp.array(265),last_hit_ticks=jnp.array(3950),
        flight_ticks=jnp.array(550),flight_height=jnp.array(1.425),flight_ecc=jnp.array(.003))
    # Equal parity preserves sender/receiver. Different older flight durations
    # can reach the same clocks, current queues and physical state at count 7/9.
    a=s._replace(handoffs=jnp.array(7),flight_id=jnp.array(8))
    b=s._replace(handoffs=jnp.array(9),flight_id=jnp.array(10))
    oa,va=env.observe(a);ob,vb=env.observe(b)
    np.testing.assert_array_equal(oa,ob)
    np.testing.assert_array_equal(va[:-1],vb[:-1])
    np.testing.assert_allclose(critic_block(va,'handoff_reward_phase'),[7/8])
    np.testing.assert_allclose(critic_block(vb,'handoff_reward_phase'),[1.])
    assert float(bootstrap_handoff_progress_reward(a,BRIDGE_STAGE,True,env.r,.8))==pytest.approx(165.)
    assert float(bootstrap_handoff_progress_reward(b,BRIDGE_STAGE,True,env.r,.8))==0.
    # Configured later thresholds also remain distinguishable. The appended
    # feature never shifts the established 879-input prefix or actor sensors.
    env.r=dict(env.r,passing_stability_start_handoffs=12)
    later=env.observe(b)[1]
    np.testing.assert_array_equal(later[:-1],vb[:-1])
    np.testing.assert_allclose(critic_block(later,'handoff_reward_phase'),[9/12])


def test_privileged_queues_and_variances_preserve_causal_order_and_receiver_frame(numeric_two_arm_environment):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    cfg,_,_,env,reset=numeric_two_arm_environment
    s=reset(0,9);q=np.asarray(s.data.qpos[env.qids]).reshape(2,7)
    ring=q[None,:,:]+np.arange(280,dtype=np.float32).reshape(20,2,7)*1e-4
    history=q[None,:,:]+np.arange(168,dtype=np.float32).reshape(12,2,7)*2e-4
    variance=jnp.arange(1,43,dtype=jnp.float32).reshape(2,7,3)*.001
    covariance=jnp.eye(3)[None,None,:,:]*variance[...,None,:]
    s=s._replace(delay_ring=jnp.asarray(ring),delay_tick=jnp.array(35),reference_history=jnp.asarray(history),
        rmp=s.rmp._replace(target_covariance=covariance,ticks_since_target_update=jnp.array([3,7]),
                          target_buffer_index=jnp.array(8),output_buffer_index=jnp.array(31)))
    units=np.stack([np.full(7,env.t['observation_reference_scale_rad']),np.asarray(env.vmax),np.asarray(env.amax)],axis=-1)
    signs=np.asarray(env.mirror_signs);delays=cfg.training['control']['rmp_output_delay_ticks']
    applied=np.array([[ring[(34-delays[j])%20,arm,j] for j in range(7)] for arm in range(2)])
    queue=np.concatenate([ring[15:],ring[:15]])
    for receiver in (0,1):
        _,critic=env.observe(s._replace(next_arm=jnp.array(receiver)))
        expected_queue=(queue-q)/env.t['observation_reference_scale_rad']
        expected_history=(history-q)/env.t['observation_reference_scale_rad']
        expected_applied=(applied-q)/env.t['observation_reference_scale_rad']
        expected_variance=np.asarray(variance)
        if receiver:
            expected_queue=expected_queue[:,::-1,:]*signs
            expected_history=expected_history[:,::-1,:]*signs
            expected_applied=expected_applied[::-1]*signs
            expected_variance=expected_variance[::-1]
        np.testing.assert_allclose(critic_block(critic,'delay_reference_queue'),expected_queue.ravel(),atol=1e-6)
        np.testing.assert_allclose(critic_block(critic,'reference_history'),expected_history.ravel(),atol=1e-6)
        np.testing.assert_allclose(critic_block(critic,'applied_reference_error'),expected_applied.ravel(),atol=1e-6)
        recovered=np.expm1(critic_block(critic,'rmp_target_covariance').reshape(2,7,3))*units[None,:,:]**2
        np.testing.assert_allclose(recovered,expected_variance,rtol=2e-6,atol=1e-8)
        ticks=[.07,.03] if receiver else [.03,.07]
        np.testing.assert_allclose(critic_block(critic,'rmp_clocks'),ticks+[8/9,31/34],atol=1e-6)
    with pytest.raises(ValueError,match='twelve'):
        validate_config(dict(cfg.training,task=dict(env.t,critic_command_history_steps=11)))
    with pytest.raises(ValueError,match='twenty-slot'):
        validate_config(dict(cfg.training,control=dict(env.c,rmp_output_delay_ticks=[20]*7)))


def test_release_reward_context_resolves_history_alias_without_changing_actor_or_prefix(numeric_two_arm_environment):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_impact_hold_cost
    _,_,_,env,reset=numeric_two_arm_environment
    s=reset(0,9)
    site=s.data.site_xpos[env.sites[0]];normal=s.data.site_xmat[env.sites[0],:,2]
    s=s._replace(phase=jnp.array(1),flight_active=jnp.array(True),flight_phase=jnp.array(1),
        flight_sender=jnp.array(0),flight_release_site=site,flight_release_normal=normal)
    tilted=jnp.array([jnp.sin(.2),0.,jnp.cos(.2)])
    other=s._replace(flight_release_site=site+jnp.array([.02,.01,0.]),flight_release_normal=tilted)
    actor,critic=env.observe(s);other_actor,other_critic=env.observe(other)
    np.testing.assert_array_equal(actor,other_actor)
    np.testing.assert_array_equal(critic[:860],other_critic[:860])
    original=critic_block(critic,'flight_reward_context');changed=critic_block(other_critic,'flight_reward_context')
    np.testing.assert_array_equal(original,jnp.array([1.,0.,0.,0.,0.,0.]))
    expected=jnp.concatenate([jnp.ones(1),jnp.array([.02,.01])/env.position_scale[:2],tilted-normal])
    np.testing.assert_allclose(changed,expected,atol=2e-6)
    reward=dict(env.r,passing_impact_hold_cost_per_s=1.)
    before=passing_impact_hold_cost(site,normal,site,normal,jnp.array(True),reward)
    after=passing_impact_hold_cost(site,normal,other.flight_release_site,other.flight_release_normal,jnp.array(True),reward)
    assert float(before)==0. and float(after)>0.
    _,mirrored=env.observe(other._replace(next_arm=jnp.array(1)))
    np.testing.assert_allclose(critic_block(mirrored,'flight_reward_context'),expected*jnp.array([1.,-1.,1.,-1.,1.,1.]),atol=2e-6)
    for inactive in (other._replace(phase=jnp.array(0)),other._replace(flight_active=jnp.array(False)),
                     other._replace(flight_phase=jnp.array(0))):
        _,values=env.observe(inactive)
        np.testing.assert_array_equal(critic_block(values,'flight_reward_context'),jnp.zeros(6))
    startup=s._replace(phase=jnp.array(0),flight_phase=jnp.array(0),flight_id=jnp.array(2))
    startup_actor,startup_critic=env.observe(startup)
    _,later=env.observe(startup._replace(flight_id=jnp.array(5)))
    np.testing.assert_array_equal(startup_critic[:860],later[:860])
    np.testing.assert_array_equal(critic_block(startup_critic,'flight_reward_context'),jnp.array([.5,0.,0.,0.,0.,0.]))
    np.testing.assert_array_equal(critic_block(later,'flight_reward_context'),jnp.array([1.,0.,0.,0.,0.,0.]))


def test_reference_history_advances_only_with_active_policy_steps_and_clears_at_reset(numeric_two_arm_environment):
    import jax
    import jax.numpy as jnp
    _,_,_,env,reset=numeric_two_arm_environment
    s=reset(0,9);step=jax.jit(env.step)
    action=jnp.linspace(-.04,.04,14)
    first,_,_,_,done,m=step(s,action,jnp.array(9))
    assert not bool(done) and float(m['episodes'])==0 and int(first.delay_tick)==5
    assert not np.array_equal(first.qref,s.qref)
    np.testing.assert_array_equal(first.reference_history[:-1],s.reference_history[1:])
    np.testing.assert_array_equal(first.reference_history[-1],first.qref)
    second,_,_,_,done,_=step(first,-action*.5,jnp.array(9))
    assert not bool(done)
    np.testing.assert_array_equal(second.reference_history[-2],first.qref)
    np.testing.assert_array_equal(second.reference_history[-1],second.qref)
    waiting=second._replace(activation_steps=jnp.array(2))
    frozen,_,_,reward,done,_=step(waiting,action*20,jnp.array(9))
    assert float(reward)==0 and not bool(done)
    for actual,expected in zip(jax.tree_util.tree_leaves(frozen),jax.tree_util.tree_leaves(waiting._replace(activation_steps=jnp.array(1)))):
        np.testing.assert_array_equal(actual,expected)
    below=second._replace(data=second.data.replace(qpos=second.data.qpos.at[env.ball_q+2].set(.7)),
                          first_launch_height=jnp.array(1.419))
    restarted,_,_,_,done,m=step(below,jnp.zeros(14),jnp.array(9))
    assert bool(done) and float(m['episodes'])==1
    np.testing.assert_array_equal(restarted.reference_history,jnp.broadcast_to(env.prepare,(12,2,7)))
    assert float(restarted.first_launch_height)==0 and int(restarted.delay_tick)==0


def test_completed_flight_height_credit_survives_center_error_and_scales_with_time():
    from pingpong_controller.tasks.two_arm_juggling.rewards import settled_flight_reward
    import jax
    env,_=_two_arm_event_fixture(None)
    def credit(height,duration,ecc):
        return settled_flight_reward(height,ecc,ecc,env.nominal[0],env.nominal[0],env.kernel(0),1.425,duration,8.,4.)
    previous=0.
    for height in (1.09,1.2,1.35,1.425):
        total,joint,aux=map(float,credit(height,.55,.05))
        assert total>previous
        previous=total
        assert float(credit(height,.55,0.)[2])==pytest.approx(aux)
    assert float(credit(1.09,.55,.05)[2])>.1
    assert float(jax.grad(lambda h:credit(h,.55,.05)[0])(1.09))>0
    for duration in (.1,.2,.5):
        np.testing.assert_allclose(float(credit(1.3,duration,.02)[0])/duration,
                                   float(credit(1.3,1.,.02)[0]),rtol=1e-6)
    env,s=_two_arm_event_fixture(None)
    _,reward,wrong,m=env._events(s,*env.ball(s),0)
    assert not bool(wrong) and float(reward)==0 and float(m["reward_height"])==0


def test_precision_reward_keeps_real_handoffs_and_tightens_center_incentive():
    env,s=_two_arm_event_fixture(1)
    _,early,wrong,a=env._events(s,*env.ball(s),0)
    _,precise,wrong,b=env._events(s,*env.ball(s),6)
    assert not bool(wrong)
    assert float(a["handoffs"])==float(b["handoffs"])==1.
    assert float(early)==pytest.approx((8+4)*.56)
    assert float(precise)==pytest.approx((24+4)*.56)
    np.testing.assert_array_equal(a["center_count"],b["center_count"])
    np.testing.assert_allclose(a["reward_height"],b["reward_height"])
    # Failed/incomplete arrivals still have no real-handoff credit.
    env,s=_two_arm_event_fixture(0)
    _,r,wrong,m=env._events(s,*env.ball(s),6)
    assert bool(wrong) and float(r)==0 and float(m["handoffs"])==0


def test_precision_cold_return_keeps_height_gradient_without_widening_main_quality():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import settled_flight_reward,airborne_guidance
    env,s=_two_arm_event_fixture(1)
    kernel=env.kernel(6);floor=env.r["height_guidance_min_sigma_m"]
    s=s._replace(flight_height=jnp.array(1.33),flight_kernel=kernel)
    _,reward,wrong,m=env._events(s,*env.ball(s),6)
    assert not bool(wrong) and float(m["handoffs"])==1.
    # The narrow 3 cm real-quality kernel is retained; only auxiliary height
    # credit has a useful slope at the measured 1.33 m cold-return failure.
    np.testing.assert_allclose(m["reward_handoff"],24*.56*np.exp(-(.095/.03)**2),rtol=2e-5)
    assert float(m["reward_height"])>.8 and float(reward)>.8
    def actual(height,width):
        return settled_flight_reward(height,0.,0.,env.nominal[1],env.nominal[1],kernel,1.425,.56,24.,4.,width)[0]
    assert float(jax.grad(lambda h:actual(h,floor))(1.33))>10.
    assert float(jax.grad(lambda h:actual(h,0.))(1.33))<1.
    ball=env.nominal[1]+jnp.array([0.,0.,.021]);velocity=jnp.array([0.,0.,jnp.sqrt(2*9.81*(1.33-ball[2]))])
    state=s._replace(flight_height=jnp.array(1.046),flight_active=jnp.array(True))
    score=lambda vz:airborne_guidance(state,ball,velocity.at[2].set(vz),env.nominal,kernel,env.t,env.p,.4,floor)
    assert float(jax.grad(score)(velocity[2]))>.1
    assert float(airborne_guidance(state._replace(flight_active=jnp.array(False)),ball,velocity,
        env.nominal,kernel,env.t,env.p,.4,floor))==0.


def test_startup_lift_progress_is_bounded_once_and_failed_launch_cannot_profit():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_lift_progress
    env,_=_two_arm_event_fixture(None);gain=env.r['startup_lift_progress_gain']
    placed=1.046;peak=jnp.array(0.);total=0.
    for height in [1.056,1.046,1.056,1.07,1.07,1.5,1.08,1.5]:
        before=peak;peak,credit=startup_lift_progress(peak,height,placed,1.425,True,gain)
        assert float(peak)>=float(before) and float(credit)>=0
        if height in (1.046,1.08):assert float(credit)==0.
        total+=float(credit)
    assert float(peak)==1. and total==pytest.approx(gain,abs=1e-6)
    # Disabled phases and repeated peaks cannot earn extra progress. The
    # record is never reset by a later self flight.
    p,r=startup_lift_progress(0.,2.,placed,1.425,False,gain)
    assert float(p)==float(r)==0.
    _,r=startup_lift_progress(peak,3.,placed,1.425,True,gain)
    assert float(r)==0.
    # Actual contact settling loses height before a small upward impulse. Its
    # linear velocity fraction supplies feedback even below the reset height.
    target_speed=np.sqrt(2*env.p['gravity']*(1.425-placed))
    predicted=placed-.001+.07**2/(2*env.p['gravity'])
    assert predicted<placed
    score=lambda fraction:startup_lift_progress(0.,predicted,placed,1.425,True,gain,1.,fraction)[1]
    peak,credit=startup_lift_progress(0.,predicted,placed,1.425,True,gain,1.,.07/target_speed)
    assert float(credit)==pytest.approx(gain*.07/target_speed,rel=1e-6)
    assert float(jax.grad(score)(.07/target_speed))>0
    _,repeat=startup_lift_progress(peak,predicted,placed,1.425,True,gain,1.,.07/target_speed)
    assert float(repeat)==0
    # Height and velocity share ONE record. Shaking, clipping or improving
    # either component cannot create a second gain budget.
    total=float(credit)
    for height,fraction in [(placed-.001,.02),(placed,2.),(1.5,0.),(placed,2.)]:
        peak,credit=startup_lift_progress(peak,height,placed,1.425,True,gain,1.,fraction)
        total+=float(credit)
    assert float(peak)==1. and total==pytest.approx(gain,abs=1e-6)
    for quality,eligible in [(0.,True),(1.,False)]:
        _,credit=startup_lift_progress(0.,predicted,placed,1.425,eligible,gain,quality,1.)
        assert float(credit)==0.
    g=env.p['gravity'];ceiling=env.t['ball_ceiling_m']
    flight_upper=2*np.sqrt(2*(ceiling-env.t['ball_floor_m'])/g)
    # Before any genuine self catch, the one-time bonus plus maximum airborne
    # airborne AND self-receiving guidance cannot repay the failure penalty.
    # No completed self flight exists, so sustain/quality settlement is zero.
    failed_upper=gain+env.r['launch_bonus']+(env.r['flight_guidance_per_s']+env.r['self_receiving_guidance_per_s']-env.r['startup_cost_per_s'])*flight_upper
    assert failed_upper<env.r['failure_cost']
    incoming_upper=np.sqrt(2*(env.t['air_reset_height_m']-env.t['ball_floor_m'])/g)
    self_air_upper=(env.r['self_receiving_guidance_per_s']+env.r['self_velocity_guidance_per_s'])*incoming_upper+(env.r['flight_guidance_per_s']+env.r['self_receiving_guidance_per_s']-env.r['startup_cost_per_s'])*flight_upper
    assert self_air_upper<env.r['failure_cost']
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    unsafe=dict(env.settings,reward=dict(env.r,startup_lift_progress_gain=9.))
    with pytest.raises(ValueError,match='negative net credit'):
        validate_config(unsafe)


def test_placed_impulse_progress_does_not_pay_for_carried_height():
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_lift_progress
    # A slow lift to the target while still supported is not a ballistic throw.
    _,carried=startup_lift_progress(0.,1.14,1.046,1.14,True,16.,1.,.1,height_eligible=False)
    assert float(carried)==pytest.approx(1.6)
    peak,impulse=startup_lift_progress(0.,1.046,1.046,1.14,True,16.,1.,.7,height_eligible=False)
    assert float(impulse)>float(carried)
    _,airborne=startup_lift_progress(peak,1.14,1.046,1.14,True,16.,1.,.7,height_eligible=True)
    assert float(impulse+airborne)==pytest.approx(16.)


def test_preparatory_stroke_uses_one_shared_budget_and_only_centered_held_placed_ball():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_preparation_progress,startup_lift_progress
    env,_=_two_arm_event_fixture(None)
    r=dict(env.r,startup_preparation_fraction=.5,startup_preparation_depth_m=.04,
           startup_first_departure_center_scale_m=.025)
    site=env.nominal[0];ball=site+jnp.array([0.,0.,.021]);normal=jnp.array([0.,0.,1.])
    score=lambda ref,b=ball,held=True,phase=0,launched=False,stage=9:startup_preparation_progress(
        ref,b,site,normal,held,phase,launched,stage,site,env.p,r)
    assert float(score(site[2]))==0.
    preparation=score(site[2]-.04)
    assert float(preparation)==pytest.approx(.5)
    for values in ({'held':False},{'phase':1},{'launched':True},{'stage':8},{'stage':7}):
        assert float(score(site[2]-.04,**values))==0.
    assert float(score(site[2]-.04,b=ball+jnp.array([0.,0.,.03])))==0.
    assert float(score(site[2]-.04,b=ball+jnp.array([.08,0.,0.])))<.005
    preparation_peak=preparation
    preparation_credit=16.*preparation_peak
    assert float(preparation_credit)==pytest.approx(8.)
    assert float(16.*jnp.maximum(preparation-preparation_peak,0.))==0.
    # Preparation cannot mask the first small positive upward impulse.
    # Two records own disjoint portions of the SAME total sixteen points.
    peak,first=startup_lift_progress(0.,1.04,1.046,1.14,True,8.,velocity_fraction=.1,height_eligible=False)
    assert float(first)==pytest.approx(.8)
    _,rest=startup_lift_progress(peak,1.14,1.046,1.14,True,8.)
    assert float(preparation_credit+first+rest)==pytest.approx(16.)


def test_prelaunch_reference_height_penalty_leaves_the_downstroke_free():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_reference_height_cost
    cost=lambda h:startup_reference_height_cost(h,1.025,0,5.,0.,.04,upward_only=True)
    for h in (.95,.99,1.025):assert float(cost(h))==0.
    assert float(cost(1.04))>0 and float(jax.grad(cost)(jnp.array(1.04)))>0
    assert float(cost(1.06))<float(cost(1.10))
    assert float(startup_reference_height_cost(1.1,1.025,1,5.,0.,.04,upward_only=True))==0.


def test_prelaunch_request_cost_has_local_feedback_and_releases_after_preparation():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_prelaunch_request_cost
    r={'startup_preparation_fraction':.25,'startup_prelaunch_request_cost_per_s':2.,
       'startup_prelaunch_request_scale_m_s':.25}
    cost=lambda v,peak=0.,phase=0,launched=False,stage=9:startup_prelaunch_request_cost(v,peak,phase,launched,stage,r)
    for v in (-2.,-.1,0.):assert float(cost(v))==0.
    assert 0.<float(cost(.1))<float(cost(.3))<float(cost(1.8))
    assert float(jax.grad(cost)(jnp.array(.1)))>0.
    assert float(jax.grad(cost)(jnp.array(1.8)))>0.
    assert float(cost(.3,.125))==pytest.approx(float(cost(.3))*.5)
    assert float(cost(.3,.25))==0.
    stronger=dict(r,startup_prelaunch_request_cost_per_s=20.)
    assert float(startup_prelaunch_request_cost(.3,0.,0,False,9,stronger))==pytest.approx(10.*float(cost(.3)))
    for stage in (9,11,12):assert float(cost(.3,stage=stage))>0.
    for values in ({'phase':1},{'launched':True},{'stage':8},{'stage':7},{'stage':10}):
        assert float(cost(1.8,**values))==0.


def test_physical_launch_rewards_match_v321_units_and_release_phase_scopes():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_physical_launch_components
    env,_=_two_arm_event_fixture(None)
    r=dict(env.r,startup_launch_velocity_per_s=12.,startup_launch_velocity_target_m_s=.8,
        startup_launch_velocity_window_s=.35,startup_autonomous_xy_anchor_rates_per_s=[3000.,160.,100.],
        startup_early_racket_xy_cost_per_s=840.,startup_early_ball_xy_cost_per_s=75.,
        startup_early_ball_xy_deadband_m_s=.01,startup_early_ball_xy_scale_m_s=.025)
    def score(vz=0.,hits=0,t=.1,phase=0,stage=9,xy=0.,rxy=0.,bxy=0.):
        return np.asarray(startup_physical_launch_components(jnp.array([rxy,0.,vz]),
            jnp.array([bxy,0.,0.]),jnp.array([xy,0.]),jnp.asarray(hits),t,phase,stage,r))
    assert score()[0]==0.
    assert score(vz=.4)[0]==pytest.approx(6.)
    assert score(vz=.8)[0]==pytest.approx(12.)
    assert score(vz=2.)[0]==pytest.approx(12.)
    assert score(vz=-.8)[0]==pytest.approx(-12.)
    assert score(vz=.8,t=.351)[0]==0. and score(vz=.8,hits=1)[0]==0.
    assert score(xy=.001)[1]==0.
    assert score(xy=.022,hits=0)[1]==pytest.approx(3000.)
    assert score(xy=.022,hits=2)[1]==pytest.approx(160.)
    assert score(xy=.025,hits=3)[1]==pytest.approx(100.*(np.sqrt(2.)-1.))
    assert score(rxy=.1)[2]==pytest.approx(840.*(np.sqrt(2.)-1.))
    assert score(bxy=.035)[3]==pytest.approx(75.*(np.sqrt(2.)-1.))
    np.testing.assert_array_equal(score(hits=3,rxy=.1,bxy=.1)[2:],0.)
    for stage,phase in ((8,0),(7,1),(10,1),(11,1),(12,1)):
        np.testing.assert_array_equal(score(vz=.8,xy=.04,rxy=.1,bxy=.1,stage=stage,phase=phase),0.)
    for stage in (9,11,12):assert score(vz=.8,stage=stage)[0]>0.
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    bad=dict(env.settings,control=dict(env.settings['control'],startup_reference_z_min_m=.95),
        reward=dict(env.r,startup_launch_velocity_per_s=12.,startup_preparation_fraction=.25))
    with pytest.raises(ValueError,match='cannot require'):
        validate_config(bad)


def test_first_placed_departure_credit_is_centered_once_and_excludes_other_courses():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_first_departure_reward
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,startup_first_departure_gain=32.,startup_first_departure_center_scale_m=.025)
    ball=env.nominal[0]+jnp.array([0.,0.,.026]);target=env.nominal[0]+jnp.array([0.,0.,.021])
    height=1.14;v=jnp.array([0.,0.,jnp.sqrt(2*env.p['gravity']*(height-ball[2]))])
    credit=lambda vy,r2:startup_first_departure_reward(ball,v.at[1].set(vy),target,r2,height,True,env.p,env.r,.8)
    assert float(credit(0.,0.))==pytest.approx(32.,rel=1e-6)
    assert float(credit(.4,0.))<float(credit(.1,0.))<float(credit(0.,0.))
    assert float(jax.grad(lambda y:credit(y,0.))(.1))<0
    assert float(credit(0.,(env.p['racket_radius']+.001)**2))==0
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_active=jnp.array(False),
                 launched=jnp.array(False),pass_started=jnp.array(False),flight_id=jnp.array(0),
                 contact=jnp.array([True,False]))
    s.data.qpos=s.data.qpos.at[:3].set(ball);s.data.qvel=s.data.qvel.at[:3].set(v)
    after,_,_,m=env._events(s,ball,v,9)
    assert float(m['reward_startup_first_departure'])>0 and int(after.flight_id)==1
    _,_,_,again=env._events(after,ball,v,9)
    assert float(again['reward_startup_first_departure'])==0
    for stage,phase in ((8,0),(7,1)):
        _,_,_,other=env._events(s._replace(phase=jnp.array(phase)),ball,v,stage)
        assert float(other['reward_startup_first_departure'])==0


def test_startup_replay_qualifies_only_successful_air_self_episodes():
    import jax
    import jax.numpy as jnp
    from typing import NamedTuple
    from pingpong_controller.algorithms.ppo import init_params,policy_mean
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        collect_startup_reference_replay,actor_mean_transform,actor_log_std_transform)
    class ReplayState(NamedTuple):
        lane: object
        ticks: object
        phase: object
        next_arm: object
    class Env:
        def reset(self,lane,stage,stagger=False):
            return ReplayState(lane,jnp.array(0),jnp.array(0),jnp.array(0))
        def observe(self,s):
            return jnp.zeros(114).at[0].set(s.ticks*.001).at[1].set(s.lane),jnp.zeros(1)
        def step(self,s,action,stage):
            end=s.ticks>=140
            ns=s._replace(ticks=s.ticks+1)
            # Successful self-air episodes terminate in phase=0. The other
            # lanes fail; their observations must never become reference data.
            return ns,*self.observe(ns),jnp.array(0.),end,{'successes':(end&(s.lane%2==0)).astype(float)}
    fixture,_=_two_arm_event_fixture(None)
    c=dict(fixture.settings,actor_std_transform='phase',startup_reference_replay_stage='self_air_stable',
           startup_reference_replay_mode='native')
    params=init_params(jax.random.PRNGKey(199),114,14,4)
    params['log_std']=jnp.full((2,14),-2.)
    mt=actor_mean_transform(c);lt=actor_log_std_transform(c)
    obs,mean,scale=collect_startup_reference_replay(Env(),c,params,mt,lt,199)
    assert obs.shape==(1024,114) and mean.shape==scale.shape==(1024,7)
    assert np.all(np.asarray(obs[:,1],int)%2==0) and np.max(obs[:,0])<=.14001
    np.testing.assert_allclose(mean,mt(policy_mean(params,jnp.asarray(obs)),jnp.asarray(obs))[:,:7],rtol=1e-6,atol=1e-6)


def test_placed_startup_progress_cannot_be_completed_by_later_self_flights():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import (
        startup_lift_progress,startup_progress_eligible)
    env,s=_two_arm_event_fixture(None)
    initial=s._replace(phase=jnp.array(0),launched=jnp.array(False),
        flight_id=jnp.array(0),flight_active=jnp.array(False))
    outgoing=initial._replace(launched=jnp.array(True),flight_id=jnp.array(1),flight_active=jnp.array(True))
    arrived=outgoing._replace(flight_active=jnp.array(False))
    second=outgoing._replace(flight_id=jnp.array(2))
    for stage in (9,FINAL_STAGE):
        assert bool(startup_progress_eligible(initial,stage,.07))
        assert bool(startup_progress_eligible(outgoing,stage,1.5))
        for state in (arrived,second,second._replace(flight_id=jnp.array(3)),
                      outgoing._replace(phase=jnp.array(1))):
            assert not bool(startup_progress_eligible(state,stage,3.))
        for speed in (-1.,0.):assert not bool(startup_progress_eligible(outgoing,stage,speed))
    assert not bool(startup_progress_eligible(initial,8,3.))
    placed=1.046;gain=env.r['startup_lift_progress_gain']
    peak,low=startup_lift_progress(0.,1.165,placed,1.425,
        startup_progress_eligible(outgoing,9,1.5),gain,1.,.55)
    # A good later return cannot erase the incentive to raise a low first
    # launch, including the first catch before the second release is observed.
    for state in (arrived,second):
        peak,credit=startup_lift_progress(peak,1.425,placed,1.425,
            startup_progress_eligible(state,9,3.),gain,1.,1.)
        assert float(credit)==0.
    assert float(peak)==pytest.approx(.55)
    _,high=startup_lift_progress(0.,1.425,placed,1.425,
        startup_progress_eligible(outgoing,9,3.),gain,1.,1.)
    assert 0<float(low)<float(high)==gain


def test_startup_prediction_has_discovery_range_but_actual_contact_quality_stays_tight():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import airborne_guidance,flight_quality
    env,s=_two_arm_event_fixture(None)
    s=s._replace(flight_phase=jnp.array(0),flight_receiver=jnp.array(0),flight_sender=jnp.array(0),flight_height=jnp.array(1.05))
    ball=env.nominal[0]+jnp.array([0.,0.,.025]);velocity=jnp.array([.8,0.,2.5]);kernel=env.kernel(8)
    score=lambda vx:airborne_guidance(s,ball,velocity.at[0].set(vx),env.nominal,kernel,env.t,env.p,
        env.r['flight_target_scale_m'],env.r['height_guidance_min_sigma_m'])
    assert float(jax.grad(score)(.8))<-.1
    shifted=env.nominal[0]+jnp.array([.3,0.,0.])
    assert float(flight_quality(1.425,0.,0.,shifted,env.nominal[0],kernel,1.425))<1e-10


def test_exploration_restart_preserves_mean_value_optimizer_and_prior_parameters():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init,restart_policy_log_std,policy_mean,value_fn,normal_logprob
    from pingpong_controller.algorithms.state import TrainState
    params=init_params(jax.random.PRNGKey(65),3,2,4)
    params['log_std']=jnp.full((2,),-4.)
    learner=TrainState(params,adam_init(params));obs=jnp.ones((8,3))
    restarted=learner._replace(params=restart_policy_log_std(learner.params,-.5))
    assert restarted.opt is learner.opt
    np.testing.assert_array_equal(params['log_std'],[-4.,-4.])
    np.testing.assert_array_equal(restarted.params['log_std'],[-.5,-.5])
    np.testing.assert_array_equal(policy_mean(restarted.params,obs),policy_mean(params,obs))
    np.testing.assert_array_equal(value_fn(restarted.params,obs),value_fn(params,obs))
    mean=policy_mean(params,obs)
    assert not np.allclose(normal_logprob(mean,mean,params['log_std']),
                           normal_logprob(mean,mean,restarted.params['log_std']))
    from pingpong_controller.tasks.two_arm_juggling.spec import exploration_restart_log_std,validate_config
    env,_=_two_arm_event_fixture(None);c=env.settings
    assert exploration_restart_log_std(c,8)==-.5
    assert exploration_restart_log_std(c,9)==0.
    assert all(exploration_restart_log_std(c,i) is None for i in (0,7,BRIDGE_STAGE,FINAL_STAGE))
    placed=learner._replace(params=restart_policy_log_std(learner.params,exploration_restart_log_std(c,9)))
    assert placed.opt is learner.opt
    np.testing.assert_array_equal(placed.params['log_std'],[0.,0.])
    np.testing.assert_array_equal(policy_mean(placed.params,obs),policy_mean(params,obs))
    np.testing.assert_array_equal(value_fn(placed.params,obs),value_fn(params,obs))
    unsafe=dict(c,curriculum=dict(c['curriculum'],exploration_restarts=[[8,-.5],[9,1.]]))
    with pytest.raises(ValueError,match='bounded log-std restarts'):
        validate_config(unsafe)
    retained=dict(c,actor_std_transform='phase',startup_left_rest_loss_coef=.05,phase_policy_anchor_kl_coef=.1,
                  curriculum=dict(c['curriculum'],exploration_restarts=[]))
    validate_config(retained)
    assert all(exploration_restart_log_std(retained,i) is None for i in range(12))


def test_warm_start_exploration_matches_first_course_entry_without_repeating_same_course():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import restart_task_exploration
    from pingpong_controller.training.mjx_engine import warm_start_exploration
    env,_=_two_arm_event_fixture(None)
    c=dict(env.settings,actor_std_transform='phase',startup_exploration_restart_scope='right',
           startup_left_initial_log_std_max=-6.,min_log_std=-8.,max_log_std=0.)
    params=init_params(jax.random.PRNGKey(689),114,14,4)
    params['log_std']=jnp.full((2,14),-2.5).at[0,7:].set(-7.)
    learner=TrainState(params,adam_init(params)._replace(t=jnp.array(1234)))
    entered,restart=warm_start_exploration(learner,c,'self_air_stable',9)
    assert restart==0. and entered.opt is learner.opt
    expected=restart_task_exploration(params,0.,c)
    for a,b in zip(jax.tree_util.tree_leaves(entered.params),jax.tree_util.tree_leaves(expected)):
        np.testing.assert_array_equal(a,b)
    for key in ('pi','v'):
        for a,b in zip(jax.tree_util.tree_leaves(entered.params[key]),jax.tree_util.tree_leaves(params[key])):
            np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(entered.params['log_std'][0,7:],params['log_std'][0,7:])
    np.testing.assert_array_equal(entered.params['log_std'][1],params['log_std'][1])
    # The same course may have a different historical index. Names decide
    # whether this is a new entry, not reset stage-update counters.
    retained,restart=warm_start_exploration(learner,c,'launch_stable',9)
    assert restart is None and retained.opt is learner.opt
    np.testing.assert_array_equal(retained.params['log_std'],params['log_std'])
    disabled=dict(c,curriculum=dict(c['curriculum'],exploration_restarts=[]))
    retained,restart=warm_start_exploration(learner,disabled,'self_air_stable',9)
    assert restart is None
    np.testing.assert_array_equal(retained.params['log_std'],params['log_std'])


def test_startup_mean_transform_keeps_passing_and_historical_policy_raw():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,policy_value
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean
    params=init_params(jax.random.PRNGKey(116),114,14,4)
    params['pi']['out']['w']=jnp.zeros_like(params['pi']['out']['w'])
    params['pi']['out']['b']=jnp.linspace(-3.,3.,14)
    obs=jnp.zeros((2,114)).at[1,-1].set(1.)
    historical,_=policy_value(params,obs)
    actual,_=policy_value(params,obs,actor_mean_transform=bound_startup_mean)
    np.testing.assert_array_equal(actual[1],historical[1])
    assert np.max(np.abs(actual[0]))<1.
    assert np.max(np.abs(historical[0]))==3.
    gradient=jax.grad(lambda x:jnp.sum(bound_startup_mean(x,obs[0])))(historical[0])
    assert np.all(np.isfinite(gradient)) and np.all(np.asarray(gradient)>0)


@pytest.mark.parametrize('transform_name',['startup_tanh','phase_bounded'])
def test_startup_mean_transform_is_shared_by_rollout_ppo_and_update(transform_name):
    from typing import NamedTuple
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_mean,normal_logprob,ppo_loss
    from pingpong_controller.algorithms.ppo_training import make_rollout,make_update
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_mean_transform
    bound_startup_mean=actor_mean_transform(dict(actor_mean_transform=transform_name,actor_mean_linear_fraction=.8))
    class State(NamedTuple):phase:object
    class Env:
        def observe(self,s):
            obs=jnp.zeros(114).at[-1].set(s.phase)
            return obs,obs
        def transition_active(self,s):return jnp.asarray(True)
        def step(self,s,action,stage):
            obs,critic=self.observe(s)
            return s,obs,critic,jnp.asarray(0.),jnp.asarray(False),empty_metrics()
    c=dict(n_envs=2,n_steps=2,minibatch_size=4,update_epochs=1,gamma=.9995,gae_lambda=.995,
        min_log_std=-5.,max_log_std=0.,clip_range=.12,vf_coef=.05,max_grad_norm=.5,
        adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    params=init_params(jax.random.PRNGKey(117),114,14,4)
    params['pi']['out']['w']=jnp.zeros_like(params['pi']['out']['w'])
    params['pi']['out']['b']=jnp.full(14,2.5)
    state=State(jnp.array([0.,1.]))
    _,key,batch,_=make_rollout(Env(),c,actor_mean_transform=bound_startup_mean)(params,state,jax.random.PRNGKey(118),jnp.array(8))
    raw=policy_mean(params,batch.obs);mean=bound_startup_mean(raw,batch.obs)
    np.testing.assert_allclose(batch.old_logp,normal_logprob(batch.action,mean,params['log_std']),atol=1e-6)
    assert np.max(np.abs(np.asarray(batch.old_logp-normal_logprob(batch.action,raw,params['log_std']))))>1.
    _,stats=ppo_loss(params,batch,.12,.05,0.,actor_mean_transform=bound_startup_mean)
    # JIT fusion can reorder FP32 density sums by a few ULPs. A missing mean
    # transform instead changes these log densities by tens of points.
    assert float(stats['approx_kl'])==pytest.approx(0.,abs=5e-6) and float(stats['clip_frac'])==0
    learner=TrainState(params,adam_init(params))
    updated,_,stats=make_update(c,actor_mean_transform=bound_startup_mean)(learner,batch,key,jnp.array([0.,0.,1.]))
    assert float(stats['approx_kl'])==pytest.approx(0.,abs=5e-6)
    for old,new in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(updated.params)):
        np.testing.assert_array_equal(old,new)


@pytest.mark.parametrize('linear_fraction',[.8,.95,.98])
def test_phase_bounded_mean_preserves_core_startup_and_continuous_nonzero_tail_gradient(linear_fraction):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import phase_bounded_mean
    raw=jnp.array([-20.,-4.1,-2.3,-linear_fraction,-.3,0.,.3,linear_fraction,2.3,4.1,20.])
    obs=jnp.zeros(114).at[-1].set(1.)
    fn=jax.jit(lambda x:phase_bounded_mean(x,obs,linear_fraction=linear_fraction))
    mean=fn(raw);gradient=jax.jit(jax.grad(lambda x:jnp.sum(fn(x))))(raw)
    assert np.all(np.abs(mean)<=1) and np.all(np.diff(mean)>0)
    np.testing.assert_allclose(mean,-fn(-raw),atol=1e-7)
    core=np.abs(np.asarray(raw))<=linear_fraction
    np.testing.assert_array_equal(np.asarray(mean)[core],np.asarray(raw)[core])
    assert np.all(np.asarray(gradient)>0) and np.all(np.isfinite(gradient))
    np.testing.assert_allclose(np.asarray(gradient)[core],1.,atol=1e-6)
    boundary=jax.grad(lambda x:fn(jnp.atleast_1d(x))[0])
    epsilon=1e-6*(1-linear_fraction)
    assert float(boundary(linear_fraction-epsilon))==pytest.approx(float(boundary(linear_fraction+epsilon)),abs=2e-5)
    np.testing.assert_array_equal(phase_bounded_mean(raw,obs.at[-1].set(0.)),jnp.tanh(raw))


@pytest.mark.parametrize('linear_fraction',[.8,.95,.98])
def test_phase_bounded_mean_restores_executed_variation_for_saturated_gaussian_location(linear_fraction):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import phase_bounded_mean
    raw=jnp.array([4.1]);obs=jnp.ones(114);noise=.073*jax.random.normal(jax.random.PRNGKey(539),(16384,1))
    old=jnp.clip(raw+noise,-1,1)
    new=jnp.clip(phase_bounded_mean(raw,obs,linear_fraction=linear_fraction)+noise,-1,1)
    assert float(jnp.std(old))==0
    assert float(jnp.std(new))>.02 and float(jnp.mean(new<1))>.4


@pytest.mark.parametrize('linear_fraction',[.8,.95,.98])
def test_phase_bounded_ppo_uses_location_gradient_and_preserves_actor_critic_shapes(linear_fraction):
    from functools import partial
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,policy_value,normal_logprob,adam_init,ppo_loss
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import PpoBatch,TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import phase_bounded_mean
    phase_bounded_mean=partial(phase_bounded_mean,linear_fraction=linear_fraction)
    params=init_params(jax.random.PRNGKey(540),114,14,4,critic_obs_dim=860)
    params['pi']['out']['w']=jnp.zeros_like(params['pi']['out']['w'])
    params['pi']['out']['b']=jnp.full(14,2.3);params['log_std']=jnp.full(14,-2.6)
    obs=jnp.zeros((16,114)).at[:,-1].set(1.);critic=jnp.zeros((16,860))
    mean,value=policy_value(params,obs,critic,actor_mean_transform=phase_bounded_mean)
    epsilon=jnp.linspace(-2.,2.,16)
    actions=mean+jnp.exp(params['log_std'])*epsilon[:,None]
    batch=PpoBatch(obs,critic,actions,normal_logprob(actions,mean,params['log_std']),-epsilon,value,value)
    def loss(p):return ppo_loss(p,batch,.12,.05,0.,actor_mean_transform=phase_bounded_mean,actor_mean_bound_coef=.05)
    (_,metrics),gradient=jax.jit(jax.value_and_grad(loss,has_aux=True))(params)
    assert float(metrics['approx_kl'])==pytest.approx(0.,abs=5e-6)
    assert float(metrics['mean_bound_penalty'])==0 and float(metrics['mean_out_of_bounds_fraction'])==0
    assert np.all(np.asarray(gradient['pi']['out']['b'])>0)
    c=dict(n_envs=4,n_steps=4,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.05,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5,
        actor_mean_bound_coef=.05)
    learner=TrainState(params,adam_init(params))
    updated,_,_=make_update(c,actor_mean_transform=phase_bounded_mean)(learner,batch,jax.random.PRNGKey(541),jnp.array([.001,0.,1.]))
    after,_=policy_value(updated.params,obs,critic,actor_mean_transform=phase_bounded_mean)
    assert np.all(np.asarray(after)<np.asarray(mean))
    assert jax.tree_util.tree_structure(params)==jax.tree_util.tree_structure(updated.params)


def test_precision_critic_resolves_remaining_time_at_long_episode_boundaries():
    from pathlib import Path
    import jax.numpy as jnp
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    root=Path(__file__).resolve().parents[1]
    cfg=Experiment.load(root/"configs/training/versions/two_arm_v1.toml")
    model,ids=build_model(root/cfg.xml,cfg.training)
    env=TwoArmJuggling(model,ids,cfg.training)
    state=env.reset(jnp.asarray(0),jnp.asarray(6))
    assert int(state.goal_ticks)==120000
    for elapsed,remaining in [(100000,1.),(115000,.5),(119000,.1),(120000,0.),(121000,0.)]:
        trial=state._replace(pass_started=jnp.array(True),pass_start_ticks=jnp.array(0),elapsed_ticks=jnp.array(elapsed))
        actor,critic=env.observe(trial)
        assert float(critic[117])==pytest.approx(remaining,abs=1e-6)
        # This is privileged value information, with no actor timer channel.
        np.testing.assert_array_equal(actor,env.observe(state)[0])
    startup=env.reset(jnp.asarray(1),jnp.asarray(8))._replace(elapsed_ticks=jnp.array(5000))
    assert float(env.observe(startup)[1][117])==pytest.approx(.5,abs=1e-6)
    assert int(startup.phase)==0 and int(startup.next_arm)==0 and int(startup.stable_count)==0
    ball,velocity=env.ball(startup)
    np.testing.assert_allclose(ball[:2],env.nominal[0,:2],atol=1e-7)
    assert float(ball[2])==pytest.approx(1.425)
    np.testing.assert_array_equal(velocity,np.zeros(3))
    for stage in (9,FINAL_STAGE):
        placed=env.reset(jnp.asarray(1),jnp.asarray(stage))
        ball,velocity=env.ball(placed)
        expected=placed.data.site_xpos[env.sites[0]]+placed.data.site_xmat[env.sites[0],:,2]*.0212
        np.testing.assert_allclose(ball,expected,atol=1e-7)
        np.testing.assert_array_equal(velocity,np.zeros(3))
        assert int(placed.phase)==0 and int(placed.next_arm)==0
        assert not bool(placed.launched) and not bool(placed.flight_active) and not bool(env.goal_reached(placed,stage))
    bridge=env.reset(jnp.asarray(1),jnp.asarray(BRIDGE_STAGE),stagger=True)
    ball,velocity=env.ball(bridge)
    np.testing.assert_allclose(ball,env.nominal[0].at[2].set(1.425),atol=1e-7)
    np.testing.assert_array_equal(velocity,np.zeros(3))
    assert int(bridge.phase)==1 and int(bridge.next_arm)==0 and int(bridge.activation_steps)==0
    assert not bool(bridge.launched) and not bool(bridge.flight_active) and not bool(bridge.pass_started)
    assert not bool(env.goal_reached(bridge,BRIDGE_STAGE))
    actor,critic=env.observe(bridge)
    assert actor.shape==(114,) and critic.shape==(CRITIC_DIM,)
    np.testing.assert_allclose(env.kernel(BRIDGE_STAGE),cfg.training['reward']['kernel_early'])
    np.testing.assert_allclose(env.band(BRIDGE_STAGE),[1.20,1.65])


def test_ppo_runtime_schedule_preserves_likelihood_and_scales_only_std_parameter_step():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_value,normal_logprob,ppo_loss
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState,PpoBatch
    c=dict(n_envs=4,n_steps=4,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.05,
           min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    params=init_params(jax.random.PRNGKey(1),3,2,4)
    obs=jax.random.normal(jax.random.PRNGKey(2),(16,3));mean,value=policy_value(params,obs,obs)
    action=mean+jnp.exp(params['log_std'])*jax.random.normal(jax.random.PRNGKey(3),mean.shape)
    batch=PpoBatch(obs,obs,action,normal_logprob(action,mean,params['log_std']),jnp.linspace(-1,1,16),value+1,value)
    learner=TrainState(params,adam_init(params));update=make_update(c);key=jax.random.PRNGKey(4)
    slow,rng1,_=update(learner,batch,key,jnp.array([.0001,.0003,1.]))
    fast,rng2,_=update(learner,batch,key,jnp.array([.0001,.0003,8.]))
    for tree in ('pi','v'):
        for a,b in zip(jax.tree_util.tree_leaves(slow.params[tree]),jax.tree_util.tree_leaves(fast.params[tree])):
            np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(fast.params['log_std']-params['log_std'],8*(slow.params['log_std']-params['log_std']),atol=1e-7)
    np.testing.assert_array_equal(rng1,rng2)
    assert int(fast.opt.t)==1
    def grad(entropy):
        return jax.grad(lambda p:ppo_loss(p,batch,.12,.05,entropy,min_log_std=-5.,max_log_std=0.)[0])(params)
    g0=jax.jit(grad)(jnp.array(0.));g1=jax.jit(grad)(jnp.array(.1))
    np.testing.assert_allclose(g1['log_std']-g0['log_std'],-.1,atol=1e-6)


def test_self_precision_schedule_uses_full_stage_updates_and_preserves_std_step():
    from pathlib import Path
    from copy import deepcopy
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.tasks.two_arm_juggling.spec import optimizer_schedule_values
    c=Experiment.load(Path(__file__).resolve().parents[1]/'configs/training/versions/two_arm_v1.toml').training
    for stage in (8,9):
        before=optimizer_schedule_values(c,stage,349)
        at=optimizer_schedule_values(c,stage,350)
        assert before==pytest.approx([3e-4,0.,8.])
        assert at==pytest.approx([1e-4,0.,24.])
        assert before[0]*before[2]==pytest.approx(at[0]*at[2])
        # The saved completed-update counter determines the same effective
        # parameters; batch/minibatch sizes never change the refinement time.
        changed=deepcopy(c)
        changed.update(n_envs=2048,n_steps=128,minibatch_size=16384)
        assert optimizer_schedule_values(changed,stage,350)==pytest.approx(at)
        assert optimizer_schedule_values(c,stage,351)==pytest.approx(at)
    for stage,expected in ((0,[3e-4,3e-4,1.]),(6,[1e-4,0.,8.]),(BRIDGE_STAGE,[1e-4,0.,8.]),(FINAL_STAGE,[1e-4,0.,8.])):
        assert optimizer_schedule_values(c,stage,0)==pytest.approx(expected)
        assert optimizer_schedule_values(c,stage,1000)==pytest.approx(expected)
    # Same-course warm-start resets the statistics age. Explicit per-run
    # overrides must retain the parent's precision step without double scaling.
    warm=deepcopy(c);target=optimizer_schedule_values(c,9,765)
    warm['curriculum']['precision_after_updates_by_stage'][9]=0
    warm['curriculum']['optimizer_by_stage'][9]=[target[0]/c['learning_rate'],0.,target[2]]
    for age in (0,350,1000):assert optimizer_schedule_values(warm,9,age)==pytest.approx(target)
    assert optimizer_schedule_values(warm,FINAL_STAGE,0)==pytest.approx(optimizer_schedule_values(c,FINAL_STAGE,0))


def test_waiting_lane_freezes_all_episode_and_control_state_until_activation():
    from typing import NamedTuple
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling,empty_metrics
    class Paused(NamedTuple):
        activation_steps: object
        elapsed_ticks: object
        qref: object
        phi: object
    env=object.__new__(TwoArmJuggling)
    env.observe=lambda s:(jnp.atleast_1d(s.qref),jnp.atleast_1d(s.qref))
    def active(s,action,stage):
        ns=s._replace(elapsed_ticks=s.elapsed_ticks+5,qref=s.qref+jnp.sum(action))
        obs,critic=env.observe(ns)
        return ns,obs,critic,jnp.asarray(3.),jnp.asarray(False),empty_metrics()
    env._active_step=active;step=jax.jit(env.step)
    s=Paused(jnp.asarray(2),jnp.asarray(0),jnp.asarray(0.),jnp.asarray(.9))
    for remaining in [1,0]:
        s,_,_,r,done,m=step(s,jnp.array([100.]),jnp.asarray(6))
        assert int(s.activation_steps)==remaining and int(s.elapsed_ticks)==0
        assert float(s.qref)==0. and float(s.phi)==pytest.approx(.9)
        assert float(r)==0. and not bool(done) and float(m['episodes'])==0.
    s,_,_,r,_,_=step(s,jnp.array([1.]),jnp.asarray(6))
    assert int(s.elapsed_ticks)==5 and float(s.qref)==1. and float(r)==3.


def test_rollout_excludes_waiting_steps_from_advantages_and_transition_counts():
    from typing import NamedTuple
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.algorithms.ppo_training import make_rollout
    class State(NamedTuple):
        activation_steps: object
        position: object
    class Env:
        def transition_active(self,s):return s.activation_steps==0
        def observe(self,s):return jnp.atleast_1d(s.position),jnp.atleast_1d(s.position)
        def step(self,s,action,stage):
            valid=self.transition_active(s)
            ns=State(jnp.maximum(s.activation_steps-1,0),s.position+valid)
            obs,critic=self.observe(ns)
            return ns,obs,critic,valid.astype(jnp.float32),jnp.asarray(False),{'episodes':jnp.asarray(0.)}
    c=dict(n_steps=4,min_log_std=-5.,max_log_std=0.,gamma=.9,gae_lambda=.95)
    params=init_params(jax.random.PRNGKey(44),1,1,4)
    state=State(jnp.array([2,0]),jnp.zeros(2))
    result,_,batch,totals=make_rollout(Env(),c)(params,state,jax.random.PRNGKey(45),jnp.asarray(6))
    np.testing.assert_array_equal(batch.valid,[False,True,False,True,True,True,True,True])
    assert int(totals['active_steps'])==6 and float(totals['reward_sum'])==6.
    assert float(totals['episodes'])==0.
    np.testing.assert_array_equal(result.position,[2.,4.])
    np.testing.assert_array_equal(np.asarray(batch.advantages)[~np.asarray(batch.valid)],0.)
    assert float(jnp.mean(batch.advantages[batch.valid]))==pytest.approx(0.,abs=1e-6)
    assert float(jnp.std(batch.advantages[batch.valid]))==pytest.approx(1.,abs=1e-6)


def test_reward_units_rescale_critic_returns_without_changing_policy_advantages_or_physics():
    from typing import NamedTuple
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,rescale_value_output,value_fn,ppo_loss
    from pingpong_controller.algorithms.ppo_training import make_rollout
    class State(NamedTuple):
        activation_steps: object
        position: object
    class Env:
        def transition_active(self,s):return s.activation_steps==0
        def observe(self,s):return jnp.atleast_1d(s.position),jnp.atleast_1d(s.position)
        def step(self,s,action,stage):
            valid=self.transition_active(s)
            ns=State(jnp.maximum(s.activation_steps-1,0),s.position+valid)
            reward=jnp.where(valid,jnp.where(ns.position==3.,6000.,2.+action[0]**2),0.)
            return ns,*self.observe(ns),reward,(ns.position==3.)&valid,{'episodes':jnp.asarray(0.)}
    cfg=dict(n_steps=8,min_log_std=-5.,max_log_std=0.,gamma=.9995,gae_lambda=.995)
    params=init_params(jax.random.PRNGKey(618),1,1,4)
    scaled=rescale_value_output(params,1.,.05)
    assert rescale_value_output(params,1.,1.) is params
    for section in ('pi','log_std'):
        for x,y in zip(jax.tree_util.tree_leaves(params[section]),jax.tree_util.tree_leaves(scaled[section])):np.testing.assert_array_equal(x,y)
    observations=jnp.arange(4,dtype=jnp.float32)[:,None]
    np.testing.assert_allclose(value_fn(scaled,observations),value_fn(params,observations)*.05,rtol=2e-6,atol=1e-7)
    state=State(jnp.array([2,0]),jnp.zeros(2));key=jax.random.PRNGKey(619)
    original=make_rollout(Env(),cfg)(params,state,key,jnp.asarray(8))
    changed=make_rollout(Env(),dict(cfg,reward_scale=.05))(scaled,state,key,jnp.asarray(8))
    for x,y in zip(jax.tree_util.tree_leaves(original[:2]),jax.tree_util.tree_leaves(changed[:2])):np.testing.assert_array_equal(x,y)
    a,b=original[2],changed[2]
    for field in ('obs','critic_obs','action','old_logp','valid'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
    np.testing.assert_allclose(b.advantages,a.advantages,rtol=3e-6,atol=2e-6)
    np.testing.assert_allclose(b.returns,a.returns*.05,rtol=3e-6,atol=2e-6)
    np.testing.assert_allclose(b.old_values,a.old_values*.05,rtol=3e-6,atol=2e-6)
    for k in original[3]:np.testing.assert_array_equal(original[3][k],changed[3][k])
    loss=lambda p,b:ppo_loss(p,b,.12,.05,0.)
    (_,da),ga=jax.value_and_grad(loss,has_aux=True)(params,a)
    (_,db),gb=jax.value_and_grad(loss,has_aux=True)(scaled,b)
    assert float(db['value_loss']/da['value_loss'])==pytest.approx(.05**2,rel=5e-6)
    for x,y in zip(jax.tree_util.tree_leaves(ga['pi']),jax.tree_util.tree_leaves(gb['pi'])):np.testing.assert_allclose(x,y,rtol=5e-6,atol=2e-6)
    for bad in (0.,-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError,match='positive and finite'):rescale_value_output(params,1.,bad)


def test_executed_action_targets_skip_reset_waiting_passing_and_role_changes():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_executed_action_targets
    obs=jnp.zeros((5,114)).at[:,111].set(1.).at[2,-1].set(1.)
    nxt=obs.at[:,42:56].set(jnp.arange(14,dtype=jnp.float32)/14)
    nxt=nxt.at[3,111:113].set(jnp.array([0.,1.]))
    done=jnp.array([False,True,False,False,False]);valid=jnp.array([True,True,True,True,False])
    targets,mask=startup_executed_action_targets(obs,nxt,done,valid)
    np.testing.assert_array_equal(targets,nxt[:,42:56])
    expected=np.zeros((5,14),bool);expected[0,:7]=True
    np.testing.assert_array_equal(mask,expected)


def test_rollout_action_targets_preserve_sampling_rng_gae_and_terminal_boundaries():
    from typing import NamedTuple
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.algorithms.ppo_training import make_rollout
    from pingpong_controller.tasks.two_arm_juggling.interface import startup_executed_action_targets
    class State(NamedTuple):
        activation: object
        phase: object
        tick: object
        executed: object
    class Env:
        def transition_active(self,s):return s.activation==0
        def observe(self,s):
            o=jnp.zeros(114).at[42:56].set(s.executed).at[111].set(1.).at[-1].set(s.phase)
            return o,o
        def step(self,s,action,stage):
            active=self.transition_active(s);tick=s.tick+active
            done=active&(tick>=3)
            executed=jnp.where(active,jnp.clip(action,-.2,.2),s.executed)
            ns=State(jnp.maximum(s.activation-1,0),s.phase,jnp.where(done,0,tick),jnp.where(done,0.,executed))
            o,v=self.observe(ns)
            return ns,o,v,active.astype(jnp.float32),done,{'episodes':done.astype(jnp.float32)}
    params=init_params(jax.random.PRNGKey(8031),114,14,4)
    c=dict(n_steps=5,min_log_std=-5.,max_log_std=0.,gamma=.99,gae_lambda=.995)
    state=State(jnp.array([1,0]),jnp.array([0.,1.]),jnp.zeros(2,dtype=jnp.int32),jnp.zeros((2,14)))
    rng=jax.random.PRNGKey(8032)
    plain=make_rollout(Env(),c)(params,state,rng,jnp.array(8))
    fitted=make_rollout(Env(),c,actor_target_fn=startup_executed_action_targets)(params,state,rng,jnp.array(8))
    for index in (0,1,3):
        for a,b in zip(jax.tree_util.tree_leaves(plain[index]),jax.tree_util.tree_leaves(fitted[index])):
            np.testing.assert_array_equal(a,b)
    for a,b in zip(plain[2][:8],fitted[2][:8]):np.testing.assert_array_equal(a,b)
    assert plain[2].actor_targets is None and plain[2].actor_target_mask is None
    expected=np.zeros((10,14),bool);expected[[2,4,8],:7]=True
    np.testing.assert_array_equal(fitted[2].actor_target_mask,expected)
    np.testing.assert_array_equal(np.asarray(fitted[2].actor_targets)[[2,4,8]],np.clip(np.asarray(plain[2].action)[[2,4,8]],-.2,.2))
    def state_targets(st,obs,done,valid,stage):
        target=jnp.broadcast_to(st.tick[:,None],(2,14)).astype(jnp.float32)
        mask=jnp.broadcast_to((valid&~done&(stage==8))[:,None],target.shape)
        return target,mask
    visited=make_rollout(Env(),c,actor_state_target_fn=state_targets)(params,state,rng,jnp.array(8))
    for index in (0,1,3):
        for a,b in zip(jax.tree_util.tree_leaves(plain[index]),jax.tree_util.tree_leaves(visited[index])):
            np.testing.assert_array_equal(a,b)
    for a,b in zip(plain[2][:8],visited[2][:8]):np.testing.assert_array_equal(a,b)
    ticks=np.array([0,0,0,1,1,2,2,0,0,1])
    np.testing.assert_array_equal(visited[2].actor_targets,np.tile(ticks[:,None],(1,14)))
    expected=np.ones((10,14),bool);expected[[0,5,6],:]=False
    np.testing.assert_array_equal(visited[2].actor_target_mask,expected)
    with pytest.raises(ValueError,match='one actor target'):
        make_rollout(Env(),c,actor_target_fn=startup_executed_action_targets,actor_state_target_fn=state_targets)


def test_raw_executed_action_fitting_escapes_tanh_saturation_without_variance_or_value_gradients():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import ppo_loss
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean,startup_executed_action_targets
    params,batch=_mean_bound_fixture(phase=0.,raw_mean=4.5)
    obs=batch.obs.at[:,111].set(1.)
    nxt=obs.at[:,42:56].set(jnp.linspace(-1.,1.,14))
    targets,mask=startup_executed_action_targets(obs,nxt,jnp.zeros(16,bool),jnp.ones(16,bool),raw=True)
    assert np.all(np.isfinite(targets))
    np.testing.assert_allclose(jnp.tanh(targets),jnp.clip(nxt[:,42:56],-1.+1e-5,1.-1e-5),atol=1e-6)
    batch=batch._replace(obs=obs,actor_targets=jnp.zeros_like(targets),actor_target_mask=mask)
    def loss(p,raw):
        return ppo_loss(p,batch,.12,0.,0.,actor_mean_transform=bound_startup_mean,
                        actor_target_coef=.5,actor_target_use_raw_mean=raw)[0]
    raw=jax.grad(lambda p:loss(p,True))(params)
    bounded=jax.grad(lambda p:loss(p,False))(params)
    assert np.linalg.norm(raw['pi']['out']['b'])>1000*np.linalg.norm(bounded['pi']['out']['b'])
    np.testing.assert_allclose(raw['pi']['out']['b'][:7],4.5/7,rtol=1e-6)
    np.testing.assert_array_equal(raw['pi']['out']['b'][7:],0.)
    np.testing.assert_array_equal(raw['log_std'],0.)
    for x in jax.tree_util.tree_leaves(raw['v']):np.testing.assert_array_equal(x,0.)


def _mean_bound_fixture(phase=1.,raw_mean=4.5):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,policy_value,normal_logprob
    from pingpong_controller.algorithms.state import PpoBatch
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean
    params=init_params(jax.random.PRNGKey(501),114,14,4,critic_obs_dim=860)
    params['pi']['out']['w']=jnp.zeros_like(params['pi']['out']['w'])
    params['pi']['out']['b']=jnp.full(14,raw_mean)
    obs=jnp.zeros((16,114)).at[:,-1].set(phase);critic=jnp.zeros((16,860))
    mean,value=policy_value(params,obs,critic,actor_mean_transform=bound_startup_mean)
    # Large exploratory draws must not become the target of mean regularization.
    action=mean+3.
    batch=PpoBatch(obs,critic,action,normal_logprob(action,mean,params['log_std']),
        jnp.zeros(16),jax.lax.stop_gradient(value),value)
    return params,batch


@pytest.mark.parametrize('raw',[False,True])
def test_ppo_executed_targets_fit_only_masked_means_without_changing_variance_or_value(raw):
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import ppo_loss,adam_init
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import PpoBatch,TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean
    params,batch=_mean_bound_fixture(phase=0.,raw_mean=0.)
    mask=jnp.zeros((16,14),bool).at[0,:7].set(True)
    targets=jnp.full((16,14),jnp.nan).at[0,:7].set(.25)
    batch=batch._replace(actor_targets=targets,actor_target_mask=mask,valid=jnp.ones(16,bool))
    options=dict(actor_mean_transform=bound_startup_mean,actor_target_coef=.5,actor_target_use_raw_mean=raw)
    loss=lambda p:ppo_loss(p,batch,.12,0.,0.,**options)
    (value,stats),grad=jax.jit(jax.value_and_grad(loss,has_aux=True))(params)
    assert float(value)==pytest.approx(.5*.25**2)
    assert float(stats['actor_target_mse'])==pytest.approx(.25**2)
    np.testing.assert_allclose(grad['pi']['out']['b'][:7],-.25/7,rtol=1e-6)
    np.testing.assert_array_equal(grad['pi']['out']['b'][7:],0.)
    np.testing.assert_array_equal(grad['log_std'],0.)
    for x in jax.tree_util.tree_leaves(grad['v']):np.testing.assert_array_equal(x,0.)
    labels_grad=jax.grad(lambda labels:ppo_loss(params,batch._replace(actor_targets=labels),.12,0.,0.,**options)[0])(targets)
    np.testing.assert_array_equal(labels_grad,0.)
    empty=batch._replace(actor_target_mask=jnp.zeros_like(mask))
    (zero,_),empty_grad=jax.value_and_grad(lambda p:ppo_loss(p,empty,.12,0.,0.,**options),has_aux=True)(params)
    assert float(zero)==0.
    for x in jax.tree_util.tree_leaves(empty_grad):np.testing.assert_array_equal(x,0.)
    legacy=PpoBatch(*batch[:8])
    assert legacy.actor_targets is None and legacy.actor_target_mask is None
    off=ppo_loss(params,batch,.12,0.,0.,actor_mean_transform=bound_startup_mean)
    old=ppo_loss(params,legacy,.12,0.,0.,actor_mean_transform=bound_startup_mean)
    for key in off[1]:np.testing.assert_array_equal(off[1][key],old[1][key])
    with pytest.raises(ValueError,match='explicit per-action mask'):
        ppo_loss(params,legacy,.12,0.,0.,**options)
    # Critic calibration freezes this auxiliary gradient and the actor's Adam.
    config=dict(n_envs=16,n_steps=1,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.05,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-8)
    learner=TrainState(params,adam_init(params))
    update=make_update(config,actor_mean_transform=bound_startup_mean,actor_target_coef=.5,actor_target_use_raw_mean=raw)
    calibrated,_,_=update(learner,batch._replace(returns=batch.old_values+1.),jax.random.PRNGKey(8041),jnp.array([.001,0.,1.,0.]))
    for key in ('pi','log_std'):
        for a,b in zip(jax.tree_util.tree_leaves(calibrated.params[key]),jax.tree_util.tree_leaves(params[key])):np.testing.assert_array_equal(a,b)
        for name in ('m','v'):
            for a,b in zip(jax.tree_util.tree_leaves(getattr(calibrated.opt,name)[key]),jax.tree_util.tree_leaves(getattr(learner.opt,name)[key])):np.testing.assert_array_equal(a,b)
    assert any(np.any(np.asarray(a)!=np.asarray(b)) for a,b in zip(jax.tree_util.tree_leaves(calibrated.params['v']),jax.tree_util.tree_leaves(params['v'])))


def test_passing_reference_mean_replay_protects_only_factual_receiver_means():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import ppo_loss,policy_mean,normal_logprob
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        bound_startup_mean,passing_reference_mean_regularizer)
    params,batch=_mean_bound_fixture(phase=0.,raw_mean=.4)
    observations=jnp.tile(batch.obs,(4,1)).at[:,-1].set(1.)
    labels=bound_startup_mean(policy_mean(params,observations),observations)[:,:7]
    replay=(observations,labels,jnp.full_like(labels,-1.))
    regularizer=passing_reference_mean_regularizer(dict(passing_reference_replay_mean_coef=.02),replay,bound_startup_mean)
    assert float(regularizer(params))==0.
    drifted=dict(params,pi=dict(params['pi'],out=dict(params['pi']['out'],
        b=params['pi']['out']['b'].at[:7].add(.1).at[7:].add(.7))),log_std=params['log_std']+.8)
    expected=.5*.02*.1**2*np.exp(2)
    value,gradient=jax.jit(jax.value_and_grad(regularizer))(drifted)
    assert float(value)==pytest.approx(expected,rel=2e-6)
    np.testing.assert_allclose(gradient['pi']['out']['b'][:7],.02*.1*np.exp(2)/7,rtol=2e-6)
    np.testing.assert_array_equal(gradient['pi']['out']['b'][7:],0.)
    np.testing.assert_array_equal(gradient['log_std'],0.)
    for leaf in jax.tree_util.tree_leaves(gradient['v']):np.testing.assert_array_equal(leaf,0.)
    # A startup-only on-policy batch still receives factual passing protection;
    # the fixed reference observations, rather than current states, define it.
    current_mean=bound_startup_mean(policy_mean(drifted,batch.obs),batch.obs)
    batch=batch._replace(action=current_mean,old_logp=normal_logprob(current_mean,current_mean,drifted['log_std']))
    _,baseline=ppo_loss(drifted,batch,.12,0.,0.,actor_mean_transform=bound_startup_mean)
    total,stats=ppo_loss(drifted,batch,.12,0.,0.,actor_mean_transform=bound_startup_mean,
                        actor_parameter_regularizer=regularizer)
    assert float(stats['actor_parameter_regularization'])==pytest.approx(expected,rel=2e-6)
    assert float(total-baseline['loss'])==pytest.approx(expected,rel=2e-6)
    # This term cannot pin the variance to an old exploration schedule.
    np.testing.assert_array_equal(jax.grad(regularizer)(drifted)['log_std'],0.)
    with pytest.raises(ValueError,match='saved successful'):
        passing_reference_mean_regularizer(dict(passing_reference_replay_mean_coef=.02),None,bound_startup_mean)
    with pytest.raises(ValueError,match='Invalid passing'):
        passing_reference_mean_regularizer(dict(passing_reference_replay_mean_coef=.02),
            (observations.at[:,-1].set(0.),labels,replay[2]),bound_startup_mean)
    high,_=_mean_bound_fixture(phase=1.,raw_mean=1.4)
    high_labels=jnp.full_like(labels,1.4)
    high_replay=(observations,high_labels,replay[2])
    legacy=passing_reference_mean_regularizer(dict(passing_reference_replay_mean_coef=.02),high_replay,bound_startup_mean)
    bounded=passing_reference_mean_regularizer(dict(passing_reference_replay_mean_coef=.02,
        passing_reference_replay_mean_bound=1.),high_replay,bound_startup_mean)
    assert float(legacy(high))==pytest.approx(0.,abs=1e-7)
    clipped_value,clipped_gradient=jax.jit(jax.value_and_grad(bounded))(high)
    assert float(clipped_value)==pytest.approx(.5*.02*.4**2*np.exp(2),rel=2e-6)
    assert np.all(np.asarray(clipped_gradient['pi']['out']['b'][:7])>0)
    np.testing.assert_array_equal(clipped_gradient['pi']['out']['b'][7:],0.)
    np.testing.assert_array_equal(clipped_gradient['log_std'],0.)
    for leaf in jax.tree_util.tree_leaves(clipped_gradient['v']):np.testing.assert_array_equal(leaf,0.)
    np.testing.assert_array_equal(high_replay[1],high_labels)
    in_range=passing_reference_mean_regularizer(dict(passing_reference_replay_mean_coef=.02,
        passing_reference_replay_mean_bound=1.),replay,bound_startup_mean)
    assert float(in_range(drifted))==pytest.approx(float(regularizer(drifted)),rel=2e-6)


def test_joint_passing_replay_protects_receiving_and_waiting_means_but_not_noise():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import policy_mean
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean,passing_reference_mean_regularizer
    params,batch=_mean_bound_fixture(phase=0.,raw_mean=.4)
    obs=jnp.tile(batch.obs,(4,1)).at[:,-1].set(1.)
    labels=policy_mean(params,obs)
    replay=(obs,labels,jnp.full_like(labels,-1.))
    settings=dict(passing_reference_replay_mean_coef=10.,passing_reference_replay_scope='joint')
    loss=passing_reference_mean_regularizer(settings,replay,bound_startup_mean)
    assert float(loss(params))==0.
    changed=dict(params,pi=dict(params['pi'],out=dict(params['pi']['out'],
        b=params['pi']['out']['b'].at[:7].add(.1).at[7:].add(.2))),log_std=params['log_std']+1.)
    value,g=jax.jit(jax.value_and_grad(loss))(changed)
    assert float(value)==pytest.approx(.5*10.*(.1**2+.2**2)/2*np.exp(2),rel=2e-6)
    np.testing.assert_allclose(g['pi']['out']['b'][:7],10*.1*np.exp(2)/14,rtol=2e-6)
    np.testing.assert_allclose(g['pi']['out']['b'][7:],10*.2*np.exp(2)/14,rtol=2e-6)
    np.testing.assert_array_equal(g['log_std'],0.)
    for leaf in jax.tree_util.tree_leaves(g['v']):np.testing.assert_array_equal(leaf,0.)
    with pytest.raises(ValueError,match='Invalid passing'):
        passing_reference_mean_regularizer(settings,(obs,labels[:,:7],replay[2][:,:7]),bound_startup_mean)


def test_joint_reference_collection_rejects_failed_inaccurate_and_unmeasured_lanes():
    from typing import NamedTuple
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import collect_passing_reference_replay,bound_startup_mean
    params,_=_mean_bound_fixture(phase=1.,raw_mean=.1)
    class State(NamedTuple):
        lane: object
        ticks: object
        handoffs: object
        phase: object
    class Env:
        def reset(self,lane,stage,stagger=False):
            return State(lane,jnp.asarray(0),jnp.asarray(0),jnp.asarray(1))
        def observe(self,state):
            obs=jnp.zeros(114).at[0].set(state.lane).at[-1].set(1.)
            return obs,jnp.zeros(866)
        def step(self,state,action,stage):
            nxt=State(state.lane,state.ticks+1,state.handoffs+1,state.phase)
            bad=(state.lane>=8)&(state.lane<12)
            done=bad&(state.ticks==1)
            counts=jnp.ones(2)*jnp.where(state.lane>=12,0.,1.)
            error=jnp.where((state.lane>=4)&(state.lane<8),.01,.002)
            metrics=dict(successes=jnp.asarray(0.),apex_count=counts,apex_sum=counts*1.425,
                         center_count=counts,center_sum=counts*error)
            return nxt,*self.observe(nxt),jnp.asarray(0.),done,metrics
    settings=dict(min_log_std=-8.,max_log_std=0.,passing_reference_replay_scope='joint',
        passing_reference_replay_stage='air_300s',passing_reference_replay_samples=128,
        task=dict(startup_timeout_s=.1,handoff_timeout_s=.1,apex_band_m=[1.4,1.45]),
        control=dict(dt=.01),curriculum=dict(center_final_m=.003))
    transform=lambda std,obs:jnp.broadcast_to(std,obs.shape[:-1]+(14,))
    obs,mean,std=collect_passing_reference_replay(Env(),settings,params,bound_startup_mean,transform,7)
    assert obs.shape==(128,114) and mean.shape==std.shape==(128,14)
    assert np.all(obs[:,0]<4) and np.all(obs[:,-1]==1.)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))


def test_critic_calibration_updates_value_without_moving_actor_or_its_adam():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    params,batch=_mean_bound_fixture(phase=1.,raw_mean=.4)
    batch=batch._replace(returns=batch.old_values+2.,advantages=jnp.ones(16),valid=jnp.ones(16,bool))
    opt=adam_init(params)._replace(m=jax.tree_util.tree_map(lambda x:jnp.full_like(x,.05),params),
        v=jax.tree_util.tree_map(lambda x:jnp.full_like(x,.03),params),t=jnp.asarray(127))
    learner=TrainState(params,opt)
    cfg=dict(n_envs=4,n_steps=4,minibatch_size=4,update_epochs=2,clip_range=.12,vf_coef=.1,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    update=make_update(cfg);key=jax.random.PRNGKey(614)
    calibrated,next_key,stats=update(learner,batch,key,jnp.array([.001,.001,8.,0.]))
    for section in ('pi','log_std'):
        for original,changed in ((learner.params,calibrated.params),(learner.opt.m,calibrated.opt.m),(learner.opt.v,calibrated.opt.v)):
            for x,y in zip(jax.tree_util.tree_leaves(original[section]),jax.tree_util.tree_leaves(changed[section])):np.testing.assert_array_equal(x,y)
    assert any(not np.array_equal(x,y) for x,y in zip(jax.tree_util.tree_leaves(params['v']),jax.tree_util.tree_leaves(calibrated.params['v'])))
    assert int(calibrated.opt.t)==135
    assert np.isfinite(float(stats['value_loss']))
    assert not np.array_equal(key,next_key)
    resumed,_,_=update(calibrated,batch,next_key,jnp.array([.001,0.,8.,1.]))
    assert any(not np.array_equal(x,y) for x,y in zip(jax.tree_util.tree_leaves(calibrated.params['pi']),jax.tree_util.tree_leaves(resumed.params['pi'])))
    empty,_,_=update(learner,batch._replace(valid=jnp.zeros(16,bool)),key,jnp.array([.001,0.,8.,0.]))
    for x,y in zip(jax.tree_util.tree_leaves(learner),jax.tree_util.tree_leaves(empty)):np.testing.assert_array_equal(x,y)


def test_explicit_actor_enabled_update_preserves_legacy_three_value_api():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    params,batch=_mean_bound_fixture(phase=1.,raw_mean=.4)
    batch=batch._replace(returns=batch.old_values+2.,advantages=jnp.ones(16))
    cfg=dict(n_envs=4,n_steps=4,minibatch_size=8,update_epochs=2,clip_range=.12,vf_coef=.1,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    update=make_update(cfg);learner=TrainState(params,adam_init(params));key=jax.random.PRNGKey(615)
    legacy=update(learner,batch,key,jnp.array([.001,0.,8.]))
    explicit=update(learner,batch,key,jnp.array([.001,0.,8.,1.]))
    for x,y in zip(jax.tree_util.tree_leaves(legacy),jax.tree_util.tree_leaves(explicit)):np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-6)


def test_ppo_kl_guard_rejects_large_proposals_with_atomic_adam_rollback():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init,normal_logprob,policy_mean
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    params,batch=_mean_bound_fixture(phase=1.,raw_mean=.4)
    action=policy_mean(params,batch.obs)+.2
    batch=batch._replace(action=action,old_logp=normal_logprob(action,policy_mean(params,batch.obs),params['log_std']),
        advantages=jnp.ones(16),returns=batch.old_values+2.,valid=jnp.ones(16,bool))
    cfg=dict(n_envs=4,n_steps=4,minibatch_size=8,update_epochs=2,clip_range=.12,vf_coef=.1,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    learner=TrainState(params,adam_init(params));key=jax.random.PRNGKey(616)
    ordinary=make_update(cfg);guarded=make_update(dict(cfg,target_kl=.02))
    large=jnp.array([.5,0.,8.,1.])
    moved,_,_=ordinary(learner,batch,key,large)
    assert any(not np.array_equal(x,y) for x,y in zip(jax.tree_util.tree_leaves(moved),jax.tree_util.tree_leaves(learner)))
    rejected,next_key,stats=guarded(learner,batch,key,large)
    for x,y in zip(jax.tree_util.tree_leaves(rejected),jax.tree_util.tree_leaves(learner)):np.testing.assert_array_equal(x,y)
    assert float(stats['policy_kl_proposed'])>.02 and float(stats['policy_kl_rejected'])==1.
    assert float(stats['applied_minibatches'])==0. and not np.array_equal(key,next_key)
    small=jnp.array([1e-6,0.,1.,1.])
    expected=ordinary(learner,batch,key,small);actual=guarded(learner,batch,key,small)
    for x,y in zip(jax.tree_util.tree_leaves(expected[:2]),jax.tree_util.tree_leaves(actual[:2])):np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-6)
    assert float(actual[2]['policy_kl_rejected'])==0. and float(actual[2]['applied_minibatches'])==4.
    # Calibration may change value/Adam while retaining the complete actor.
    calibrated,_,cal=guarded(learner,batch,key,large.at[3].set(0.))
    assert int(calibrated.opt.t)==4 and float(cal['policy_kl_rejected'])==0.
    for section in ('pi','log_std'):
        for original,changed in ((learner.params,calibrated.params),(learner.opt.m,calibrated.opt.m),(learner.opt.v,calibrated.opt.v)):
            for x,y in zip(jax.tree_util.tree_leaves(original[section]),jax.tree_util.tree_leaves(changed[section])):np.testing.assert_array_equal(x,y)
    empty,_,stats=guarded(learner,batch._replace(valid=jnp.zeros(16,bool)),key,large)
    for x,y in zip(jax.tree_util.tree_leaves(empty),jax.tree_util.tree_leaves(learner)):np.testing.assert_array_equal(x,y)
    assert float(stats['applied_minibatches'])==0. and float(stats['policy_kl_rejected'])==0.


def test_ppo_kl_backtracking_commits_a_smaller_step_with_matching_adam():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init,normal_logprob,policy_mean
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    params,batch=_mean_bound_fixture(phase=1.,raw_mean=.4)
    action=policy_mean(params,batch.obs)+.2
    batch=batch._replace(action=action,old_logp=normal_logprob(action,policy_mean(params,batch.obs),params['log_std']),
        advantages=jnp.ones(16),returns=batch.old_values+2.,valid=jnp.ones(16,bool))
    cfg=dict(n_envs=16,n_steps=1,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.1,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    learner=TrainState(params,adam_init(params));key=jax.random.PRNGKey(620);hyper=jnp.array([.05,0.,8.,1.])
    full,_,_=make_update(dict(cfg,target_kl=1e6))(learner,batch,key,hyper)
    changed,_,stats=make_update(dict(cfg,target_kl=.02,target_kl_backtracking_steps=8))(learner,batch,key,hyper)
    alpha=float(stats['policy_step_scale'])
    assert 0<alpha<1 and float(stats['policy_kl_proposed'])>.02
    assert 0<float(stats['policy_kl_accepted'])<=.02
    assert float(stats['backtracked_minibatches'])==1 and float(stats['policy_kl_rejected'])==0
    assert int(changed.opt.t)==1 and float(stats['applied_minibatches'])==1
    expected=jax.tree_util.tree_map(lambda old,new:old+alpha*(new-old),learner.params,full.params)
    for x,y in zip(jax.tree_util.tree_leaves(expected),jax.tree_util.tree_leaves(changed.params)):np.testing.assert_allclose(x,y,rtol=2e-6,atol=1e-7)
    for x,y in zip(jax.tree_util.tree_leaves(full.opt),jax.tree_util.tree_leaves(changed.opt)):np.testing.assert_array_equal(x,y)


def test_ppo_kl_guard_checks_small_likelihood_groups_and_ignores_masked_actions():
    import jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init,policy_mean,diagonal_gaussian_kl_terms
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    params,batch=_mean_bound_fixture(phase=0.,raw_mean=0.)
    obs=batch.obs.at[-1,-1].set(1.)
    batch=batch._replace(obs=obs,valid=jnp.ones(16,bool))
    cfg=dict(n_envs=16,n_steps=1,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.1,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    mask=lambda obs:jnp.broadcast_to(jnp.arange(14)<7,obs.shape[:-1]+(14,))|(obs[...,-1:]>0.5)
    std=lambda log_std,obs:jnp.broadcast_to(log_std,obs.shape[:-1]+(14,))+jnp.where(obs[...,-1:]>0.5,jnp.log(.01),0.)
    regularizer=lambda p:-jnp.sum(p['pi']['out']['b'][:7])
    learner=TrainState(params,adam_init(params));key=jax.random.PRNGKey(617);hyper=jnp.array([.001,0.,0.,1.])
    common=dict(actor_likelihood_mask=mask,actor_log_std_transform=std,actor_parameter_regularizer=regularizer)
    moved,_,_=make_update(dict(cfg,target_kl=1e6),**common)(learner,batch,key,hyper)
    terms=diagonal_gaussian_kl_terms(policy_mean(params,obs),std(params['log_std'],obs),
        policy_mean(moved.params,obs),std(moved.params['log_std'],obs))
    kl=jnp.sum(jnp.where(mask(obs),terms,0.),axis=-1)
    assert float(jnp.mean(kl))<.02 and float(kl[-1])>.02
    rejected,_,stats=make_update(dict(cfg,target_kl=.02),**common)(learner,batch,key,hyper)
    assert float(stats['policy_kl_rejected'])==1.
    for x,y in zip(jax.tree_util.tree_leaves(rejected),jax.tree_util.tree_leaves(learner)):np.testing.assert_array_equal(x,y)
    startup=batch._replace(obs=obs.at[-1,-1].set(0.))
    quiet=dict(common,actor_parameter_regularizer=lambda p:-jnp.sum(p['pi']['out']['b'][7:]))
    changed,_,stats=make_update(dict(cfg,target_kl=.02),**quiet)(learner,startup,key,hyper)
    assert float(stats['policy_kl_rejected'])==0. and float(stats['policy_kl_proposed'])<1e-7
    assert not np.array_equal(changed.params['pi']['out']['b'][7:],params['pi']['out']['b'][7:])


@pytest.mark.parametrize('named',[False,True])
def test_ppo_update_applies_fixed_parameter_replay_and_skips_invalid_batches(named):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    params,batch=_mean_bound_fixture(phase=1.,raw_mean=.4)
    config=dict(n_envs=4,n_steps=4,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=0.,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    regularizer=(lambda p:{'first':.25*jnp.mean(p['pi']['out']['b']**2),
                           'second':.75*jnp.mean(p['pi']['out']['b']**2)}) if named else lambda p:jnp.mean(p['pi']['out']['b']**2)
    update=make_update(config,actor_parameter_regularizer=regularizer)
    learner=TrainState(params,adam_init(params))
    learned,_,stats=update(learner,batch,jax.random.PRNGKey(37),jnp.array([.001,0.,1.]))
    assert float(stats['actor_parameter_regularization'])==pytest.approx(.16)
    if named:
        assert float(stats['actor_parameter_regularization/first'])==pytest.approx(.04)
        assert float(stats['actor_parameter_regularization/second'])==pytest.approx(.12)
    assert bool(jnp.all(learned.params['pi']['out']['b']<params['pi']['out']['b']))
    skipped,_,stats=update(learner,batch._replace(valid=jnp.zeros(16,bool)),jax.random.PRNGKey(37),jnp.array([.001,0.,1.]))
    for a,b in zip(jax.tree_util.tree_leaves(skipped),jax.tree_util.tree_leaves(learner)):
        np.testing.assert_array_equal(a,b)
    assert float(stats['actor_parameter_regularization'])==0.


@pytest.mark.parametrize('phase,raw_mean',[(1.,4.5),(1.,-4.5),(0.,4.5),(1.,.5)])
def test_mean_bound_penalty_corrects_effective_mean_without_direct_std_or_value_gradient(phase,raw_mean):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import ppo_loss
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean
    params,batch=_mean_bound_fixture(phase,raw_mean)
    def loss(p,coef):
        return ppo_loss(p,batch,.12,.05,0.,actor_mean_transform=bound_startup_mean,actor_mean_bound_coef=coef)
    (value,metrics),grad=jax.jit(jax.value_and_grad(lambda p:loss(p,.01),has_aux=True))(params)
    active=phase==1. and abs(raw_mean)>1.
    expected=.01*(abs(raw_mean)-1.)**2 if active else 0.
    expected_grad=.02*(abs(raw_mean)-1.)*np.sign(raw_mean)/14 if active else 0.
    assert float(value)==pytest.approx(expected,abs=1e-7)
    assert float(metrics['mean_bound_penalty'])==pytest.approx(expected,abs=1e-7)
    assert float(metrics['mean_out_of_bounds_fraction'])==float(active)
    np.testing.assert_allclose(grad['pi']['out']['b'],expected_grad,atol=1e-7)
    np.testing.assert_array_equal(grad['log_std'],jnp.zeros(14))
    for leaf in jax.tree_util.tree_leaves(grad['v']):np.testing.assert_array_equal(leaf,jnp.zeros_like(leaf))
    default,default_metrics=loss(params,0.)
    assert float(default)==0 and float(default_metrics['mean_bound_penalty'])==0
    for bad in (-.01,float('nan'),float('inf')):
        with pytest.raises(ValueError,match='coefficient'):loss(params,bad)


def test_compiled_update_applies_mean_bound_coefficient_and_preserves_std_and_value():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init,policy_mean
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import bound_startup_mean
    params,batch=_mean_bound_fixture()
    c=dict(n_envs=4,n_steps=4,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.05,
        min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5)
    learner=TrainState(params,adam_init(params));key=jax.random.PRNGKey(502);hyper=jnp.array([.001,0.,8.])
    baseline,_,zero=make_update(c,actor_mean_transform=bound_startup_mean)(learner,batch,key,hyper)
    for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(baseline.params)):
        np.testing.assert_array_equal(a,b)
    changed,_,stats=make_update(dict(c,actor_mean_bound_coef=.01),actor_mean_transform=bound_startup_mean)(learner,batch,key,hyper)
    assert float(stats['mean_bound_penalty'])>0 and float(zero['mean_bound_penalty'])==0
    assert float(stats['mean_out_of_bounds_fraction'])==1
    assert np.all(np.asarray(policy_mean(changed.params,batch.obs))<4.5)
    np.testing.assert_array_equal(changed.params['log_std'],params['log_std'])
    for a,b in zip(jax.tree_util.tree_leaves(changed.params['v']),jax.tree_util.tree_leaves(params['v'])):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('target_coef',[0.,.5])
def test_masked_ppo_matches_unpadded_data_and_empty_minibatch_does_not_change_adam(target_coef):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_value,normal_logprob,ppo_loss
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import PpoBatch,TrainState
    params=init_params(jax.random.PRNGKey(46),3,2,4)
    params['pi']['out']['b']=jnp.array([3.,-2.])
    obs=jax.random.normal(jax.random.PRNGKey(47),(8,3));mean,value=policy_value(params,obs,obs)
    action=mean+.2
    original=PpoBatch(obs,obs,action,normal_logprob(action,mean,params['log_std']),jnp.linspace(-1,1,8),value+1,value)
    if target_coef:
        original=original._replace(actor_targets=mean-.1,actor_target_mask=jnp.ones_like(mean,dtype=bool))
    pad=lambda x:jnp.concatenate([x,jnp.full_like(x,1e20)])
    padded=jax.tree_util.tree_map(pad,original)._replace(valid=jnp.array([True]*8+[False]*8))
    loss=lambda p,b:ppo_loss(p,b,.12,.05,.0003,min_log_std=-5.,max_log_std=0.,actor_mean_bound_coef=.01,actor_target_coef=target_coef)[0]
    f=jax.jit(jax.value_and_grad(loss))
    a,ga=f(params,original);b,gb=f(params,padded)
    np.testing.assert_allclose(a,b,atol=1e-6)
    for x,y in zip(jax.tree_util.tree_leaves(ga),jax.tree_util.tree_leaves(gb)):
        assert np.all(np.isfinite(y));np.testing.assert_allclose(x,y,atol=1e-6)
    c=dict(n_envs=4,n_steps=4,minibatch_size=16,update_epochs=1,clip_range=.12,vf_coef=.05,
           min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5,
           actor_mean_bound_coef=.01)
    learner=TrainState(params,adam_init(params))
    empty=padded._replace(valid=jnp.zeros(16,dtype=bool))
    unchanged,_,stats=make_update(c,actor_target_coef=target_coef)(learner,empty,jax.random.PRNGKey(48),jnp.array([.0001,0.,8.]))
    for x,y in zip(jax.tree_util.tree_leaves(learner),jax.tree_util.tree_leaves(unchanged)):
        np.testing.assert_array_equal(x,y)
    assert float(stats['minibatch_data_fraction'])==0.
    assert float(stats['mean_bound_penalty'])==float(stats['mean_out_of_bounds_fraction'])==0


def test_two_arm_clearance_segments_cover_parallel_and_degenerate_cases():
    import jax.numpy as jnp
    from pingpong_controller.control.two_arm_safety import segment_distance
    a0=jnp.array([[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]])
    a1=jnp.array([[1.,0.,0.],[0.,0.,0.],[1.,1.,0.]])
    b0=jnp.array([[0.,1.,0.],[0.,0.,2.],[0.,1.,0.]])
    b1=jnp.array([[1.,1.,0.],[0.,0.,2.],[1.,0.,0.]])
    np.testing.assert_allclose(np.asarray(segment_distance(a0,a1,b0,b1)),[1.,2.,0.],atol=1e-6)


def test_v321_soft_rubber_contact_is_not_a_forbidden_visual_wood_collision():
    from pathlib import Path
    from types import SimpleNamespace
    import jax.numpy as jnp
    mj=pytest.importorskip("mujoco")
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.control.two_arm_safety import GeometryGuard
    root=Path(__file__).resolve().parents[1]
    cfg=Experiment.load(root/"configs/training/versions/two_arm_v1.toml")
    m,ids=build_model(root/cfg.xml,cfg.training)
    guard=GeometryGuard(m,ids,cfg.training)
    d=mj.MjData(m)
    q=np.deg2rad(cfg.training["task"]["right_prepare_degrees"])
    q=np.r_[q,q*np.array(cfg.training["task"]["mirror_joint_signs"])]
    d.qpos[ids["q"]]=q;d.ctrl[ids["actuators"]]=q
    d.qpos[ids["ball_q"]:ids["ball_q"]+3]=cfg.training["task"]["nominal_right_site_m"]
    d.qpos[ids["ball_q"]+2]=1.425
    found=False
    for _ in range(320):
        mj.mj_step(m,d);mj.mj_forward(m,d)
        ball=d.qpos[ids["ball_q"]:ids["ball_q"]+3]
        g=ids["wood"][0]
        local=d.geom_xmat[g].reshape(3,3).T@(ball-d.geom_xpos[g])
        if d.ncon and .005<local[2]<.025:
            proxy=SimpleNamespace(geom_xmat=jnp.asarray(d.geom_xmat.reshape(-1,3,3)),geom_xpos=jnp.asarray(d.geom_xpos),site_xpos=jnp.asarray(d.site_xpos))
            assert not bool(guard.ball_forbidden(proxy,jnp.asarray(ball),.02))
            assert bool(guard.valid(proxy,.05))
            found=True;break
    assert found,"The calibrated compliant contact must actually be exercised"


@pytest.mark.parametrize('receiver',[0,1])
def test_passing_preparation_starts_at_real_departure_with_separate_horizon(receiver):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance,nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(1),next_arm=jnp.array(receiver))
    ball=env.nominal[1-receiver]+jnp.array([0.,0.,.021])
    target=env.nominal[receiver]+jnp.array([0.,0.,.021])
    velocity,duration=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    # First airborne policy tick, clear of solver contact/plane roundoff.
    ball=ball+.005*velocity-jnp.array([0.,0.,.5*9.81*.005**2])
    velocity=velocity.at[2].add(-9.81*.005)
    normal=jnp.array([0.,0.,1.]);site=env.nominal[receiver]
    def evaluate(contact,lead):
        return receiving_guidance(s._replace(contact=contact),ball,velocity,site,normal,env.nominal,
            10,env.t,env.p,dict(env.r,passing_alignment_lead_s=lead),site_velocity=jnp.zeros(3))
    evaluate=jax.jit(evaluate)
    late=evaluate(jnp.array([False,False]),.35)
    full=evaluate(jnp.array([False,False]),.8)
    assert .35<float(duration)<.8
    assert float(late[0])==0 and not bool(late[2])
    assert 1.5<float(full[0])<=env.r['receiving_guidance_per_s'] and bool(full[2])
    assert float(full[3])<3e-6 and bool(full[4])
    held=evaluate(jnp.array([True,False]),.8)
    assert float(held[0])==0 and not bool(held[2])

@pytest.mark.parametrize('stage',[8,9,11])
def test_passing_horizon_does_not_change_startup_or_self_recovery(stage):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0))
    def evaluate(lead,velocity):
        return receiving_guidance(s,env.nominal[0]+jnp.array([0.,0.,.025]),velocity,
            env.nominal[0],jnp.array([0.,0.,1.]),env.nominal,stage,env.t,env.p,
            dict(env.r,passing_alignment_lead_s=lead),site_velocity=jnp.array([.4,.2,.1]))
    evaluate=jax.jit(evaluate)
    for velocity in (jnp.array([0.,0.,2.7]),jnp.array([.1,0.,-1.])):
        old,new=evaluate(.35,velocity),evaluate(.8,velocity)
        for a,b in zip(old,new):np.testing.assert_array_equal(a,b)

@pytest.mark.parametrize('angle',[0.,.6,1.2])
def test_ball_guard_oriented_wall_matches_native_distance_without_false_capsule(angle):
    import jax
    import jax.numpy as jnp
    import mujoco as mj
    from pathlib import Path
    from types import SimpleNamespace
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.simulation.two_arm_model import build_model
    from pingpong_controller.control.two_arm_safety import GeometryGuard
    root=Path(__file__).resolve().parents[1]
    cfg=Experiment.load(root/'configs/training/versions/two_arm_v1.toml')
    model,ids=build_model(root/cfg.xml,cfg.training)
    wall=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'front_wall')
    model.geom_quat[wall]=[np.cos(angle/2),0.,0.,np.sin(angle/2)]
    data=mj.MjData(model)
    guard=GeometryGuard(model,ids,cfg.training)
    guard.ball_guard_indices=jnp.asarray(np.flatnonzero(np.asarray(guard.geoms)==wall))
    assert guard.ball_guard_indices.size==1
    for local in ([-.71,-.5,.275],[-.6,-.5,0.],[-.06,-.5,0.],[-.08,0.,0.],[0.,0.,0.]):
        mj.mj_forward(model,data)
        ball=data.geom_xpos[wall]+data.geom_xmat[wall].reshape(3,3)@np.asarray(local)
        data.qpos[ids['ball_q']:ids['ball_q']+3]=ball
        mj.mj_forward(model,data)
        native=mj.mj_geomDistance(model,data,ids['ball'],wall,10.,None)
        proxy=SimpleNamespace(geom_xmat=jnp.asarray(data.geom_xmat.reshape(-1,3,3)),
            geom_xpos=jnp.asarray(data.geom_xpos))
        # Pass arrays rather than an unregistered SimpleNamespace into JIT.
        result=jax.jit(lambda mat,pos,b:guard.ball_forbidden(
            SimpleNamespace(geom_xmat=mat,geom_xpos=pos),b,.02))(
                proxy.geom_xmat,proxy.geom_xpos,jnp.asarray(ball))
        assert bool(result)==(native<0), (angle,local,native)


@pytest.mark.parametrize('receiver',[0,1])
def test_invalid_plane_retains_correct_normal_gradient_without_intercept_credit(receiver):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance,nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    s=s._replace(next_arm=jnp.array(receiver))
    offset=jnp.array([0.,0.,.021])
    ball=env.nominal[1-receiver]+offset
    v,_=nominal_flight_velocity(ball,env.nominal[receiver]+offset,1.425,9.81,.01)
    ball=ball+.005*v-jnp.array([0.,0.,.5*9.81*.005**2]);v=v.at[2].add(-9.81*.005)
    sign=1. if receiver else -1.
    def evaluate(angle,floor,held=False):
        n=jnp.array([sign*jnp.sin(angle),0.,jnp.cos(angle)])
        return receiving_guidance(s._replace(contact=jnp.array([held,False])),ball,v,
            env.nominal[receiver],n,env.nominal,10,env.t,env.p,
            dict(env.r,passing_alignment_lead_s=.8,passing_alignment_floor=floor),jnp.zeros(3))
    old=evaluate(.55,0.);new=evaluate(.55,.5)
    assert bool(new[2]) and not bool(new[4]) and not bool(old[4])
    assert float(old[0])==0 and 0<float(new[0])<env.r['receiving_guidance_per_s']
    assert float(new[3])>0  # Invalid prediction is not reported as a perfect hit.
    assert float(jax.grad(lambda angle:evaluate(angle,0.)[0])(.55))==0
    assert float(jax.jit(jax.grad(lambda angle:evaluate(angle,.5)[0]))(.55))<-.1
    assert float(evaluate(.55,.5,True)[0])==0

@pytest.mark.parametrize('stage',[8,9,11])
def test_passing_alignment_floor_preserves_all_self_recovery_outputs(stage):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0))
    def evaluate(floor,velocity):
        return receiving_guidance(s,env.nominal[0]+jnp.array([.04,0.,.025]),velocity,
            env.nominal[0],jnp.array([0.,0.,1.]),env.nominal,stage,env.t,env.p,
            dict(env.r,passing_alignment_lead_s=.8,passing_alignment_floor=floor),jnp.array([.2,.1,.4]))
    for v in (jnp.array([0.,0.,2.7]),jnp.array([.1,0.,-1.])):
        for a,b in zip(evaluate(0.,v),evaluate(.5,v)):np.testing.assert_array_equal(a,b)

@pytest.mark.parametrize('receiver',[0,1])
def test_alignment_floor_preserves_perfect_pass_upper_bound_and_failure_margin(receiver):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiving_guidance,nominal_flight_velocity
    env,s=_two_arm_event_fixture(None);s=s._replace(next_arm=jnp.array(receiver))
    offset=jnp.array([0.,0.,.021]);impact=env.nominal[receiver]+offset
    departing,_=nominal_flight_velocity(env.nominal[1-receiver]+offset,impact,1.425,9.81,.01)
    incoming=departing.at[2].set(-departing[2])
    outgoing,_=nominal_flight_velocity(impact,env.nominal[1-receiver]+offset,1.425,9.81,.01)
    normal=outgoing-incoming;normal=normal/jnp.linalg.norm(normal)
    site=impact-.021*normal
    ball=impact-.06*incoming-jnp.array([0.,0.,.5*9.81*.06**2]);v=incoming+jnp.array([0.,0.,9.81*.06])
    for floor in (0.,.5,1.):
        rate,_,enabled,error,valid=receiving_guidance(s,ball,v,site,normal,env.nominal,10,env.t,env.p,
            dict(env.r,passing_alignment_lead_s=.8,passing_alignment_floor=floor),jnp.zeros(3))
        assert bool(enabled) and bool(valid) and float(error)<1e-6
        assert float(rate)==pytest.approx(env.r['receiving_guidance_per_s'],abs=1e-6)
    assert (env.r['flight_guidance_per_s']+env.r['receiving_guidance_per_s']+18)*.8<env.r['failure_cost']


@pytest.mark.parametrize('eccentricity',[0.,.02,.04,.074])
def test_passing_velocity_assistance_uses_frozen_native_source_eccentricity(eccentricity):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(None);env.r=dict(env.r,velocity_guidance_per_s=18.,passing_velocity_centering=True)
    s=s._replace(contact=jnp.array([False,True]),next_arm=jnp.array(1),flight_active=jnp.array(False),
        contact_ecc=jnp.array([0.,eccentricity]))
    ball=env.nominal[1]+jnp.array([0.,0.,.05]);target=env.nominal[0]+jnp.array([0.,0.,.021])
    v,_=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    s.data.qpos=s.data.qpos.at[:3].set(ball);s.data.qvel=s.data.qvel.at[:3].set(v)
    outgoing,reward,wrong,m=env._events(s,*env.ball(s),10)
    factor=np.exp(-.5*(eccentricity/float(env.kernel(10)[3]))**2)
    assert float(m['reward_velocity_guidance'])==pytest.approx(18*.56*factor,rel=2e-6)
    assert int(outgoing.next_arm)==0 and int(outgoing.flight_sender)==1 and bool(outgoing.flight_active)
    assert float(m['passing_departures'][1])==1 and float(m['handoffs'])==0 and not bool(wrong)
    assert float(reward)==0  # This helper is added once by the caller.
    env.r=dict(env.r,passing_velocity_centering=False)
    baseline,_,_,old_metrics=env._events(s,*env.ball(s),10)
    assert baseline.data is outgoing.data
    for field in baseline._fields:
        if field!='data':np.testing.assert_array_equal(getattr(baseline,field),getattr(outgoing,field))
    for key in old_metrics:
        if key!='reward_velocity_guidance':np.testing.assert_array_equal(old_metrics[key],m[key])
    env.r=dict(env.r,passing_velocity_centering=True)
    _,_,_,duplicate=env._events(outgoing,*env.ball(outgoing),10)
    assert float(duplicate['reward_velocity_guidance'])==0

@pytest.mark.parametrize('metric',['native','native_exit'])
def test_passing_source_centering_preserves_self_departure_and_disabled_contract(metric):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,passing_velocity_center_metric=metric)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0),flight_active=jnp.array(False),
        contact=jnp.array([True,False]),contact_ecc=jnp.array([.074,0.]))
    ball=env.nominal[0]+jnp.array([0.,0.,.05]);target=env.nominal[0]+jnp.array([0.,0.,.021])
    v,_=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    s.data.qpos=s.data.qpos.at[:3].set(ball);s.data.qvel=s.data.qvel.at[:3].set(v)
    old=env._events(s,*env.ball(s),9)
    env.r=dict(env.r,passing_velocity_centering=True)
    new=env._events(s,*env.ball(s),9)
    for key in old[3]:np.testing.assert_array_equal(old[3][key],new[3][key])
    np.testing.assert_array_equal(old[1],new[1])


def _departure_exit_fixture(offset,angle=0.):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_two_arm_event_fixture(None)
    env.r=dict(env.r,velocity_guidance_per_s=18.,passing_velocity_centering=True,passing_velocity_center_metric='native_exit')
    s=s._replace(contact=jnp.array([False,True]),next_arm=jnp.array(1),flight_active=jnp.array(False),contact_ecc=jnp.array([0.,.0735]))
    cosine,sine=np.cos(angle),np.sin(angle)
    rotation=jnp.array([[cosine,0.,sine],[0.,1.,0.],[-sine,0.,cosine]])
    s.data.site_xmat=s.data.site_xmat.at[1].set(rotation)
    ball=env.nominal[1]+rotation@jnp.array([offset,0.,.05])
    target=env.nominal[0]+jnp.array([0.,0.,.021]);v,_=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    s.data.qpos=s.data.qpos.at[:3].set(ball);s.data.qvel=s.data.qvel.at[:3].set(v)
    return env,s

def test_native_capture_scaled_departure_changes_only_passing_velocity_quality():
    import jax.numpy as jnp
    env,s=_departure_exit_fixture(.04)
    s.data.qvel=s.data.qvel.at[0].add(.3)
    old=env._events(s,*env.ball(s),BRIDGE_STAGE)
    env.r=dict(env.r,passing_departure_xy_scale_m=.075)
    new=env._events(s,*env.ball(s),BRIDGE_STAGE)
    assert float(new[3]['reward_velocity_guidance'])<.5*float(old[3]['reward_velocity_guidance'])
    for field in old[0]._fields:
        if field!='data':np.testing.assert_array_equal(getattr(old[0],field),getattr(new[0],field))
    changed={'reward_velocity_guidance','departure_quality_sum','passing_departure_quality_sum'}
    for name in old[3]:
        if name not in changed:np.testing.assert_array_equal(old[3][name],new[3][name])
    assert float(old[1])==float(new[1]) and bool(old[2])==bool(new[2])


def test_bootstrap_return_xy_cost_has_direct_gradient_fixed_clock_and_bound():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_return_xy_cost,nominal_flight_velocity,departure_velocity_quality
    env,_=_two_arm_event_fixture(None)
    r=dict(env.r,bootstrap_return_xy_error_per_s=20.,bootstrap_return_xy_scale_m_s=.5,
        passing_departure_xy_scale_m=.075)
    source=jnp.array([.2,-.5,1.047]);target=jnp.array([-.2,-.5,1.047])
    desired,duration=nominal_flight_velocity(source,target,1.425,9.81,r['departure_minimum_rise_m'])
    velocity=desired.at[0].set(-.19)
    cost=lambda v,b=source:bootstrap_return_xy_cost(b,v,source,target,1.425,env.p,r,.53)
    assert float(cost(desired))==pytest.approx(0.,abs=1e-10)
    gradient=jax.grad(cost)(velocity)
    old_gradient=jax.grad(lambda v:18*.53*departure_velocity_quality(source,v,target,1.425,env.p,r,passing=True)[0])(velocity)
    assert float(gradient[0])<0 and abs(float(gradient[0]))>3*abs(float(old_gradient[0]))
    assert float(gradient[2])==0 and np.all(np.isfinite(gradient))
    np.testing.assert_allclose(cost(velocity),cost(velocity.at[2].set(.2),source.at[2].set(1.3)),atol=1e-7)
    for vx in (-100.,-.19,100.):assert -20*.53<=float(cost(velocity.at[0].set(vx)))<=0
    assert float(bootstrap_return_xy_cost(source,velocity,source,target,1.425,env.p,r,.265))==pytest.approx(.5*float(cost(velocity)),rel=1e-6)
    mirror=jnp.array([-1.,1.,1.]);shift=jnp.array([.4,-.2,.3])
    np.testing.assert_allclose(bootstrap_return_xy_cost(source*mirror,velocity*mirror,source*mirror,target*mirror,1.425,env.p,r,.53),cost(velocity),atol=1e-6)
    # Translating the entire task includes translating its apex reference.
    np.testing.assert_allclose(bootstrap_return_xy_cost(source+shift,velocity,source+shift,target+shift,1.425+shift[2],env.p,r,.53),cost(velocity),atol=2e-6)


def test_bootstrap_return_progress_uses_actual_flight_quality_and_rejects_rims():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_return_progress_reward,nominal_flight_velocity
    env,_=_two_arm_event_fixture(None)
    r=dict(env.r,bootstrap_return_progress_per_s=450.,bootstrap_return_xy_scale_m_s=.5,
        bootstrap_return_progress_height_scale_m=.1,bootstrap_return_progress_center_scale_m=.04)
    target=env.nominal[0]+jnp.array([0.,0.,.021])
    ball=env.nominal[1]+jnp.array([0.,0.,.05])
    ideal,_=nominal_flight_velocity(ball,target,1.425,env.p['gravity'],.01)
    def score(v,b=ball,t=target,h=1.425,ecc=0.,exit_squared=0.,incoming=.53):
        return bootstrap_return_progress_reward(b,v,t,h,ecc,exit_squared,env.p,r,incoming,.8)
    assert float(score(ideal))==pytest.approx(450*.53,rel=1e-6)
    assert float(score(ideal,incoming=.265))==pytest.approx(450*.265,rel=1e-6)
    assert float(score(ideal,incoming=10.))==pytest.approx(450*.8,rel=1e-6)
    assert float(score(ideal,incoming=-1.))==0.
    # Recompute the real flight duration after changing release height. An
    # exactly aimed arc is equally good, without a fixed nominal-speed target.
    for dz in (-.05,.08):
        b=ball.at[2].add(dz);v,_=nominal_flight_velocity(b,target,1.425,env.p['gravity'],.01)
        assert float(score(v,b=b))==pytest.approx(450*.53,rel=2e-6)
    perturbed=ideal.at[0].add(.2)
    assert 0<float(score(perturbed))<float(score(ideal))
    broad_xy_slope=float(jax.grad(lambda vx:score(perturbed.at[0].set(vx)))(perturbed[0]))
    assert broad_xy_slope<0
    assert float(score(ideal.at[2].multiply(.75)))<float(score(ideal))
    assert float(score(ideal,ecc=.075))==0.
    assert float(score(ideal,exit_squared=.075**2))==0.
    assert 0<float(score(ideal,ecc=.065))<.15*float(score(ideal))
    assert float(score(ideal.at[2].set(-.1)))==0.
    assert float(score(ideal.at[2].set(10.)))==0.
    assert float(score(ideal.at[:2].multiply(-1.)))==0.
    mirror=jnp.array([-1.,1.,1.]);shift=jnp.array([.7,-.3,.2])
    np.testing.assert_allclose(score(perturbed*mirror,b=ball*mirror,t=target*mirror),score(perturbed),rtol=2e-6)
    np.testing.assert_allclose(score(perturbed,b=ball+shift,t=target+shift,h=1.625),score(perturbed),rtol=2e-6)
    # A narrow preferred-height scale provides a larger correction for the
    # observed 1.385 m return, without changing the ideal trajectory reward.
    low,_=nominal_flight_velocity(ball,target,1.385,env.p['gravity'],.01)
    broad=float(score(low));broad_gradient=float(jax.grad(lambda vz:score(low.at[2].set(vz)))(low[2]))
    narrow=dict(r,bootstrap_return_progress_height_scale_m=.025)
    def narrow_score(v):return bootstrap_return_progress_reward(ball,v,target,1.425,0.,0.,env.p,narrow,.53,.8)
    assert float(narrow_score(low))<.4*broad
    assert float(jax.grad(lambda vz:narrow_score(low.at[2].set(vz)))(low[2]))>1.5*broad_gradient>0
    assert float(narrow_score(ideal))==pytest.approx(450*.53,rel=1e-6)
    precise_xy=dict(r,bootstrap_return_xy_scale_m_s=.30)
    def xy_score(v):return bootstrap_return_progress_reward(ball,v,target,1.425,0.,0.,env.p,precise_xy,.53,.8)
    assert float(xy_score(ideal))==pytest.approx(float(score(ideal)),rel=1e-6)
    assert 0<float(xy_score(perturbed))<float(score(perturbed))
    precise_slope=jax.grad(lambda vx:xy_score(perturbed.at[0].set(vx)))(perturbed[0])
    assert float(precise_slope)<broad_xy_slope


def test_bootstrap_return_progress_continuous_direction_has_feedback_before_reversal():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_return_progress_reward,nominal_flight_velocity
    env,_=_two_arm_event_fixture(None)
    r=dict(env.r,bootstrap_return_progress_per_s=450.,bootstrap_return_progress_height_scale_m=.1,
        bootstrap_return_progress_center_scale_m=.04,bootstrap_return_xy_scale_m_s=.5)
    smooth=dict(r,bootstrap_return_progress_direction_mode='continuous')
    ball=env.nominal[1]+jnp.array([0.,0.,.05]);target=env.nominal[0]+jnp.array([0.,0.,.021])
    ideal,_=nominal_flight_velocity(ball,target,1.425,env.p['gravity'],.01)
    def score(v,settings=smooth,b=ball,t=target,ecc=0.,exit_squared=0.):
        return bootstrap_return_progress_reward(b,v,t,1.425,ecc,exit_squared,env.p,settings,.53,.8)
    wrong=ideal.at[0].set(.25)
    assert float(score(wrong,settings=r))==0.
    assert float(jax.grad(lambda vx:score(wrong.at[0].set(vx),settings=r))(wrong[0]))==0.
    assert 0.<float(score(wrong))<float(score(ideal))
    assert float(jax.grad(lambda vx:score(wrong.at[0].set(vx)))(wrong[0]))<0.
    values=jax.vmap(lambda vx:score(wrong.at[0].set(vx)))(jnp.linspace(.25,ideal[0],21))
    assert np.all(np.diff(np.asarray(values))>0.)
    assert float(score(wrong.at[0].set(-1e-6)))==pytest.approx(float(score(wrong.at[0].set(1e-6))),rel=2e-5)
    assert float(score(ideal))==float(score(ideal,settings=r))
    assert float(score(wrong.at[2].set(-.1)))==0.
    assert float(score(wrong.at[2].set(10.)))==0.
    assert float(score(wrong,ecc=.075))==0.
    assert float(score(wrong,exit_squared=.075**2))==0.
    mirror=jnp.array([-1.,1.,1.])
    np.testing.assert_allclose(score(wrong*mirror,b=ball*mirror,t=target*mirror),score(wrong),rtol=2e-6)


@pytest.mark.parametrize('stage',[BRIDGE_STAGE,FINAL_STAGE,FINAL_STAGE+1])
def test_bootstrap_return_progress_continuous_direction_keeps_real_events_and_pays_once(stage):
    import jax.numpy as jnp
    env,s=_departure_exit_fixture(.01)
    env.r=dict(env.r,bootstrap_return_xy_error_per_s=0.,bootstrap_return_progress_per_s=450.)
    s=s._replace(handoffs=jnp.array(1),contact_ecc=jnp.array([0.,.006]))
    s.data.qvel=s.data.qvel.at[0].set(jnp.abs(s.data.qvel[0]))
    old=env._events(s,*env.ball(s),stage)
    env.r=dict(env.r,bootstrap_return_progress_direction_mode='continuous')
    new=env._events(s,*env.ball(s),stage)
    assert float(old[3]['reward_bootstrap_return_progress'])==0.
    assert float(new[3]['reward_bootstrap_return_progress'])>0.
    for name in old[3]:
        if name!='reward_bootstrap_return_progress':np.testing.assert_array_equal(old[3][name],new[3][name])
    assert float(new[3]['handoffs'])==0.
    np.testing.assert_array_equal(new[3]['apex_count'],jnp.zeros(2))
    assert int(new[0].handoffs)==1 and int(new[0].next_arm)==0
    for name in old[0]._fields:
        if name=='data':assert old[0].data is new[0].data
        else:np.testing.assert_array_equal(getattr(old[0],name),getattr(new[0],name))
    assert float(env._events(new[0],*env.ball(new[0]),stage)[3]['reward_bootstrap_return_progress'])==0.
    assert float(env._events(s._replace(phase=jnp.array(0)),*env.ball(s._replace(phase=jnp.array(0))),stage)[3]['reward_bootstrap_return_progress'])==0.
    assert float(env._events(s,*env.ball(s),7)[3]['reward_bootstrap_return_progress'])==0.


@pytest.mark.parametrize('stage,handoffs,eligible',[
    (7,2,False),(10,2,False),(11,1,False),(11,2,True),(11,3,False),(12,2,True)])
def test_second_right_return_credit_prices_only_inward_y_error(stage,handoffs,eligible):
    import jax.numpy as jnp

    env,state=_departure_exit_fixture(.01)
    mirror=jnp.array([-1.,1.,1.])
    state.data.qpos=state.data.qpos.at[:3].multiply(mirror)
    state.data.qvel=state.data.qvel.at[:3].multiply(mirror)
    state=state._replace(handoffs=jnp.array(handoffs),contact=jnp.array([True,False]),
        next_arm=jnp.array(0),contact_ecc=jnp.array([.006,0.]))
    base=dict(env.r,bootstrap_second_return_progress_per_s=900.)
    term='reward_bootstrap_second_return_progress'
    yd=state.data.qvel[1]
    for dy in (0.,-.18,.18):
        state.data.qvel=state.data.qvel.at[1].set(yd+dy)
        env.r=base
        old=env._events(state,*env.ball(state),stage)
        env.r=dict(base,bootstrap_second_return_inward_y_margin_m=.03)
        new=env._events(state,*env.ball(state),stage)
        result=new[3]
        assert float(result['second_right_return_y_prediction_count'])==float(eligible)
        fraction=float(result['second_right_return_y_inward_count'])
        if dy>0. and eligible:
            assert fraction==1.
            assert float(result[term])<.5*float(old[3][term])
        else:
            assert fraction==0.
            np.testing.assert_array_equal(result[term],old[3][term])
        for key in result:
            if key!=term and not key.startswith('second_right_return_y_'):
                np.testing.assert_array_equal(result[key],old[3][key])
        assert int(new[0].handoffs)==int(old[0].handoffs)
        replay=env._events(new[0],*env.ball(new[0]),stage)[3]
        assert float(replay['second_right_return_y_prediction_count'])==0.


def test_bootstrap_return_progress_is_once_only_on_genuine_first_left_return():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_return_progress_reward,nominal_flight_velocity
    for stage in (7,9,10,11,12):
        for count in (0,1,2):
            env,s=_departure_exit_fixture(.01)
            env.r=dict(env.r,bootstrap_return_xy_error_per_s=0.,bootstrap_return_progress_per_s=450.,
                bootstrap_return_progress_height_scale_m=.1,bootstrap_return_progress_center_scale_m=.04,
                bootstrap_second_return_progress_height_scale_m=.025)
            s=s._replace(handoffs=jnp.array(count),contact_ecc=jnp.array([0.,.006]))
            ns,_,_,m=env._events(s,*env.ball(s),stage)
            value=float(m['reward_bootstrap_return_progress'])
            if stage>=10 and count==1:
                target=env.nominal[0]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
                expected=bootstrap_return_progress_reward(*env.ball(s),target,env.t['apex_target_m'],.006,.01**2,
                    env.p,env.r,s.flight_age,env.t['handoff_timeout_s'])
                assert value>0 and value==pytest.approx(float(expected),rel=1e-6)
            else:assert value==0
            assert float(m['reward_bootstrap_return_xy_error'])==0
            duplicate=env._events(ns,*env.ball(ns),stage)[3]
            assert float(duplicate['reward_bootstrap_return_progress'])==0
    # The optional next-right guide uses identical ballistic quality while
    # preserving every physical event and all original reward components.
    for stage in (7,9,10,11,12):
        for count in (0,1,2,3):
            env,s=_departure_exit_fixture(.01)
            mirror=jnp.array([-1.,1.,1.])
            s.data.qpos=s.data.qpos.at[:3].set(s.data.qpos[:3]*mirror)
            s.data.qvel=s.data.qvel.at[:3].set(s.data.qvel[:3]*mirror)
            target=env.nominal[1]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
            low,_=nominal_flight_velocity(s.data.qpos[:3],target,1.385,env.p['gravity'],.01)
            s.data.qvel=s.data.qvel.at[:3].set(low)
            s=s._replace(handoffs=jnp.array(count),contact=jnp.array([True,False]),
                next_arm=jnp.array(0),contact_ecc=jnp.array([.006,0.]))
            old=env._events(s,*env.ball(s),stage)
            env.r=dict(env.r,bootstrap_second_return_progress_per_s=450.,bootstrap_second_return_progress_height_scale_m=.025)
            ns,main,wrong,m=env._events(s,*env.ball(s),stage)
            value=float(m['reward_bootstrap_second_return_progress'])
            if stage>=10 and count==2:
                target=env.nominal[1]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
                expected=bootstrap_return_progress_reward(*env.ball(s),target,env.t['apex_target_m'],.006,.01**2,
                    env.p,dict(env.r,bootstrap_return_progress_per_s=450.,bootstrap_return_progress_height_scale_m=.025),s.flight_age,env.t['handoff_timeout_s'])
                assert value>0 and value==pytest.approx(float(expected),rel=1e-6)
            else:assert value==0
            assert float(main)==float(old[1]) and bool(wrong)==bool(old[2])
            for name in old[3]:
                if name!='reward_bootstrap_second_return_progress':
                    np.testing.assert_array_equal(old[3][name],m[name])
            for name in ns._fields:
                if name!='data':np.testing.assert_array_equal(getattr(old[0],name),getattr(ns,name))
            duplicate=env._events(ns,*env.ball(ns),stage)[3]
            assert float(duplicate['reward_bootstrap_second_return_progress'])==0
            self_state=s._replace(phase=jnp.array(0))
            assert float(env._events(self_state,*env.ball(self_state),stage)[3]['reward_bootstrap_second_return_progress'])==0


def test_bootstrap_return_xy_cost_is_once_only_on_vertical_start_first_return():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_return_xy_cost
    for stage in (7,9,10,11,12):
        for count in (0,1,2):
            env,s=_departure_exit_fixture(.01)
            env.r=dict(env.r,bootstrap_return_xy_error_per_s=20.,bootstrap_return_xy_scale_m_s=.5)
            s=s._replace(handoffs=jnp.array(count))
            s.data.qvel=s.data.qvel.at[0].add(.5)
            ns,_,_,m=env._events(s,*env.ball(s),stage)
            value=float(m['reward_bootstrap_return_xy_error'])
            if stage>=10 and count==1:
                source=env.nominal[1]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
                target=env.nominal[0]+jnp.array([0.,0.,env.p['ball_radius']+env.p['racket_half_thickness']])
                expected=bootstrap_return_xy_cost(*env.ball(s),source,target,env.t['apex_target_m'],env.p,env.r,s.flight_age)
                assert value<0 and value==pytest.approx(float(expected),rel=1e-6)
            else:assert value==0
            duplicate=env._events(ns,*env.ball(ns),stage)[3]
            assert float(duplicate['reward_bootstrap_return_xy_error'])==0


def test_ballistic_departure_guides_height_and_actual_landing_independently():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import ballistic_departure_qualities,nominal_flight_velocity
    env,_=_two_arm_event_fixture(None)
    ball=env.nominal[0]+jnp.array([0.,0.,.05]);target=env.nominal[1]+jnp.array([0.,0.,.021])
    desired,duration=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    def score(v,ecc=0.,exit_offset=0.,source=.01):
        return ballistic_departure_qualities(ball,v,target,ecc,exit_offset**2,source,1.425,env.p,env.r,.8)
    good,apex,error,valid,face=score(desired)
    np.testing.assert_allclose(good,[1.,1.,.01],rtol=1e-6)
    assert float(apex)==pytest.approx(1.425) and float(error)<1e-6 and bool(valid) and float(face)==1.
    # Height still has a slope when both XY and source centering are poor.
    low=desired.at[2].multiply(.75).at[0].add(1.)
    derivative=jax.grad(lambda vz:score(low.at[2].set(vz))[0][0])(low[2])
    assert float(derivative)>0 and float(score(low)[0][0])<float(good[0])
    assert float(score(low)[0][2])==pytest.approx(.01)
    # The actual shorter arc, rather than desired airtime, determines landing.
    low=desired.at[2].multiply(.75)
    actual_time=(float(low[2])+np.sqrt(float(low[2])**2+2*9.81*float(ball[2]-target[2])))/9.81
    expected=np.linalg.norm(np.asarray(ball[:2]+low[:2]*actual_time-target[:2]))
    actual=score(low)
    assert expected>.01 and float(actual[2])==pytest.approx(expected,abs=1e-6)
    assert float(actual[0][1])==pytest.approx(1/(1+(expected/.075)**2),rel=2e-6)
    # A single landing-scale error halves only the landing component.
    shifted=score(desired.at[0].add(.075/duration))[0]
    np.testing.assert_allclose(shifted,[1.,.5,.01],rtol=2e-6)


@pytest.mark.parametrize('radius,face',[(0.,1.),(.055,1.),(.065,.5),(.075,0.),(.09,0.)])
def test_ballistic_departure_rejects_rim_height_farming(radius,face):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import ballistic_departure_qualities,nominal_flight_velocity
    env,_=_two_arm_event_fixture(None)
    ball=env.nominal[0]+jnp.array([0.,0.,.05]);target=env.nominal[1]+jnp.array([0.,0.,.021])
    v,_=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    for eccentricity,exit_squared in ((radius,0.),(0.,radius**2)):
        q,_,_,_,f=ballistic_departure_qualities(ball,v,target,eccentricity,exit_squared,.3,1.425,env.p,env.r,.8)
        np.testing.assert_allclose(q,[face,face,.3],atol=1e-6)
        assert float(f)==pytest.approx(face,abs=1e-6)


def _separable_departure_fixture():
    import jax.numpy as jnp
    env,s=_departure_exit_fixture(0.)
    env.r=dict(env.r,final_departure_guidance='separable_ballistic')
    return env,s._replace(contact_ecc=jnp.zeros(2),pass_started=jnp.array(False))


def test_final_departure_pays_once_for_observed_flight_not_hold_or_prediction():
    import jax.numpy as jnp
    env,s=_separable_departure_fixture()
    outgoing,main,wrong,m=env._events(s,*env.ball(s),FINAL_STAGE)
    assert not bool(wrong) and float(main)==0 and float(m['handoffs'])==0
    assert float(m['reward_velocity_guidance'])==pytest.approx(18*.56,rel=2e-6)
    parts=[m[k] for k in ('reward_departure_height_guidance','reward_departure_landing_guidance','reward_departure_center_guidance')]
    np.testing.assert_allclose(parts,np.array([.4,.4,.2])*18*.56,rtol=2e-6)
    assert float(m['first_pass_departure_count'])==1
    assert float(m['first_pass_predicted_apex_sum'])==pytest.approx(1.425,abs=1e-6)
    # A release above the target plane has no measured apex/handoff yet.
    np.testing.assert_array_equal(m['apex_count'],[0.,0.])
    later=env._events(s._replace(elapsed_ticks=jnp.array(9000)),*env.ball(s),FINAL_STAGE)[3]
    assert float(later['reward_velocity_guidance'])==float(m['reward_velocity_guidance'])
    half=env._events(s._replace(flight_ticks=jnp.array(280)),*env.ball(s),FINAL_STAGE)[3]
    assert float(half['reward_velocity_guidance'])==pytest.approx(.5*float(m['reward_velocity_guidance']))
    duplicate=env._events(outgoing,*env.ball(outgoing),FINAL_STAGE)[3]
    for k in ('reward_velocity_guidance','reward_departure_height_guidance','first_pass_departure_count'):
        assert float(duplicate[k])==0
    s.data.qvel=s.data.qvel.at[2].set(-.2)
    bad=env._events(s,*env.ball(s),FINAL_STAGE)[3]
    assert float(bad['reward_velocity_guidance'])==0 and float(bad['first_pass_departure_count'])==0
    assert (18+env.r['flight_guidance_per_s']+env.r['receiving_guidance_per_s'])*.8<env.r['failure_cost']


def test_bootstrap_departure_landing_credit_preserves_real_events():
    import jax
    import jax.numpy as jnp

    env,state=_separable_departure_fixture()
    state=state._replace(pass_started=jnp.asarray(True),handoffs=jnp.asarray(3))
    base=env.r
    enabled=dict(base,bootstrap_departure_landing_per_s=120.)
    pairs=((11,3,True),(FINAL_STAGE,7,True),(11,0,False),(11,8,False),(7,3,False))
    terms={'reward_velocity_guidance','reward_departure_landing_guidance'}
    for stage,handoffs,eligible in pairs:
        candidate=state._replace(handoffs=jnp.asarray(handoffs))
        env.r=base
        before=env._events(candidate,*env.ball(candidate),stage)
        env.r=enabled
        after=env._events(candidate,*env.ball(candidate),stage)
        expected=120.*.56 if eligible else 0.
        for key in before[3]:
            difference=np.asarray(after[3][key])-np.asarray(before[3][key])
            np.testing.assert_allclose(difference,expected if key in terms else 0.,rtol=2e-6,atol=3e-5)
        for a,b in zip(jax.tree_util.tree_leaves(before[:3]),jax.tree_util.tree_leaves(after[:3])):
            np.testing.assert_array_equal(a,b)
        assert float(env._events(after[0],*env.ball(after[0]),stage)[3]['reward_velocity_guidance'])==0.
    ball,_=env.ball(state)
    low_vz=jnp.sqrt(2.*env.p['gravity']*(1.39-ball[2]))
    state.data.qvel=state.data.qvel.at[2].set(low_vz)
    env.r=base
    before=env._events(state,*env.ball(state),FINAL_STAGE)[3]
    env.r=enabled
    after=env._events(state,*env.ball(state),FINAL_STAGE)[3]
    assert float(after['reward_departure_landing_guidance'])==float(before['reward_departure_landing_guidance'])


@pytest.mark.parametrize('stage,phase',[(5,1),(BRIDGE_STAGE,1),(8,0),(9,0),(FINAL_STAGE,0)])
def test_separable_final_departure_preserves_other_courses_and_all_startup(stage,phase):
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import nominal_flight_velocity
    env,s=_separable_departure_fixture()
    if phase==0:
        s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_phase=jnp.array(0),contact=jnp.array([True,False]))
        ball=env.nominal[0]+jnp.array([0.,0.,.05]);target=env.nominal[0]+jnp.array([0.,0.,.021])
        s.data.qpos=s.data.qpos.at[:3].set(ball)
        s.data.qvel=s.data.qvel.at[:3].set(nominal_flight_velocity(ball,target,1.425,9.81,.01)[0])
    env.r=dict(env.r,final_handoff_reward='separable',final_first_departure_quality_weights=[.8,.15,.05],
        final_departure_forward_fraction=.5)
    enabled=env._events(s,*env.ball(s),stage)
    env.r=dict(env.r,final_departure_guidance='velocity',final_handoff_reward='product')
    old=env._events(s,*env.ball(s),stage)
    for field in old[0]._fields:
        if field!='data':np.testing.assert_array_equal(getattr(old[0],field),getattr(enabled[0],field))
    for key in old[3]:np.testing.assert_array_equal(old[3][key],enabled[3][key])
    assert float(old[1])==float(enabled[1]) and bool(old[2])==bool(enabled[2])


def test_ballistic_departure_invalid_landing_stays_missing_and_finite():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import ballistic_departure_qualities
    env,_=_two_arm_event_fixture(None)
    for z,vz in ((.9,.1),(1.1,-1.),(1.1,9.)):
        q,apex,error,valid,face=ballistic_departure_qualities(jnp.array([0.,0.,z]),jnp.array([0.,0.,vz]),
            jnp.array([.4,0.,1.046]),0.,0.,1.,1.425,env.p,env.r,.8)
        assert not bool(valid) and float(q[1])==0
        assert np.isfinite(np.asarray(q)).all() and np.isfinite(float(error)) and np.isfinite(float(apex))


def test_final_height_discovery_requires_progress_toward_the_other_arm():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import ballistic_departure_qualities,nominal_flight_velocity
    env,_=_two_arm_event_fixture(None)
    r=dict(env.r,final_departure_forward_fraction=.5)
    ball=env.nominal[0]+jnp.array([0.,0.,.05]);target=env.nominal[1]+jnp.array([0.,0.,.021])
    desired,_=nominal_flight_velocity(ball,target,1.425,9.81,.01)
    def score(fraction):
        v=desired.at[:2].multiply(fraction)
        return ballistic_departure_qualities(ball,v,target,0.,0.,1.,1.425,env.p,r,.8)[0][0]
    assert float(score(1.))==pytest.approx(1.)
    assert float(score(.5))==pytest.approx(1.)
    assert float(score(.25))==pytest.approx(.5)
    assert float(score(0.))==float(score(-1.))==0


def test_real_handoff_reward_has_independent_discovery_bounded_by_observed_time():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import separable_handoff_reward
    env,_=_two_arm_event_fixture(None);weights=env.r['final_handoff_quality_weights'];kernel=env.kernel(FINAL_STAGE)
    def score(h=1.425,source=0.,receiver=0.,alignment=1.,duration=.56):
        return separable_handoff_reward(h,source,receiver,env.nominal[1],env.nominal[1],kernel,
            1.425,duration,24.,alignment,env.p,weights)
    assert float(score())==pytest.approx(24*.56,rel=1e-6)
    assert float(score(duration=.28))==pytest.approx(.5*float(score()),rel=1e-6)
    # Low but genuine handoffs keep progress/centering feedback instead of
    # making all credit disappear inside a narrow height-center product.
    assert float(score(h=1.27,source=.012,receiver=.03))>24*.56*weights[0]
    derivative=jax.grad(lambda e:score(h=1.27,source=.012,receiver=e))(.03)
    assert float(derivative)<0
    # Even a perfect apex does not revive the height term at the receiving
    # rim or when the sender's native contact is at its rim.
    height_peak=24*.56*weights[1]
    assert float(score()-score(alignment=0.))==pytest.approx(height_peak,rel=1e-6)
    assert float(score(source=.075)-score(h=1.27,source=.075))==pytest.approx(0.,abs=1e-6)


@pytest.mark.parametrize('stage',[7,BRIDGE_STAGE,FINAL_STAGE])
def test_separable_handoff_changes_precision_settlement_not_native_measurement(stage):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(1)
    s=s._replace(flight_height=jnp.array(1.27),flight_ecc=jnp.array(.012))
    old=env._events(s,*env.ball(s),stage)
    env.r=dict(env.r,final_handoff_reward='separable')
    new=env._events(s,*env.ball(s),stage)
    for field in old[0]._fields:
        if field!='data':np.testing.assert_array_equal(getattr(old[0],field),getattr(new[0],field))
    for key in old[3]:
        if key!='reward_handoff':np.testing.assert_array_equal(old[3][key],new[3][key])
    assert float(new[3]['handoffs'])==1 and float(new[3]['apex_sum'][0])==pytest.approx(1.27)
    assert float(new[3]['apex_in_band'][0])==(1. if stage==BRIDGE_STAGE else 0.)
    if stage!=BRIDGE_STAGE:
        assert float(new[3]['reward_handoff'])>float(old[3]['reward_handoff'])+1
        assert float(new[1]-old[1])==pytest.approx(float(new[3]['reward_handoff']-old[3]['reward_handoff']),abs=1e-6)
    else:assert float(new[1])==float(old[1])
    duplicate=env._events(new[0],*env.ball(new[0]),stage)[3]
    assert float(duplicate['reward_handoff'])==0


@pytest.mark.parametrize('height',[1.27,1.425])
def test_precision_rehearsal_and_full_task_agree_on_shared_passing_reward(height):
    import jax.numpy as jnp
    # Both tasks share 300 s passing and the genuine handoff/departure amounts.
    # Bootstrap hold eligibility and privileged task identity are separate.
    env,s=_two_arm_event_fixture(1)
    env.r=dict(env.r,final_handoff_reward='separable',final_departure_guidance='separable_ballistic',
        passing_velocity_center_metric='native_exit',final_departure_forward_fraction=.5,
        final_first_departure_quality_weights=[.8,.15,.05])
    s=s._replace(flight_height=jnp.array(height),flight_ecc=jnp.array(.012))
    a=env._events(s,*env.ball(s),7);b=env._events(s,*env.ball(s),FINAL_STAGE)
    np.testing.assert_array_equal(a[1],b[1])
    # Full-task initial handoffs have separate diagnostic counters. They
    # never affect reward or the shared physical quality measurements.
    initial=('initial_handoff_apex_sum','initial_handoff_apex_count','initial_handoff_apex_in_band',
             'initial_handoff_center_sum','initial_handoff_center_count')
    for key in a[3]:
        if key not in initial:np.testing.assert_array_equal(a[3][key],b[3][key])
    for key in initial:np.testing.assert_array_equal(a[3][key],0.)
    np.testing.assert_allclose(b[3]['initial_handoff_apex_sum'],[height,0.],atol=1e-6)
    np.testing.assert_array_equal(b[3]['initial_handoff_apex_count'],[1.,0.])
    np.testing.assert_array_equal(b[3]['initial_handoff_apex_in_band'],[float(1.4<=height<=1.45),0.])
    np.testing.assert_array_equal(b[3]['initial_handoff_center_count'],[0.,1.])
    env,s=_departure_exit_fixture(.01);s=s._replace(contact_ecc=jnp.array([0.,.01]))
    env.r=dict(env.r,final_handoff_reward='separable',final_departure_guidance='separable_ballistic',
        final_departure_forward_fraction=.5,final_first_departure_quality_weights=[.8,.15,.05])
    a=env._events(s,*env.ball(s),7);b=env._events(s,*env.ball(s),FINAL_STAGE)
    np.testing.assert_array_equal(a[1],b[1])
    for key in a[3]:np.testing.assert_array_equal(a[3][key],b[3][key])


def test_first_pass_height_weights_do_not_repeat_during_continued_passing():
    import jax.numpy as jnp
    env,s=_separable_departure_fixture()
    env.r=dict(env.r,final_first_departure_quality_weights=[.8,.15,.05])
    s.data.qvel=s.data.qvel.at[0].add(.2)
    first=env._events(s,*env.ball(s),FINAL_STAGE)[3]
    repeated=env._events(s._replace(pass_started=jnp.array(True)),*env.ball(s),FINAL_STAGE)[3]
    ratios=[.8/.4,.15/.4,.05/.2]
    for key,factor in zip(('reward_departure_height_guidance','reward_departure_landing_guidance','reward_departure_center_guidance'),ratios):
        assert float(first[key])==pytest.approx(factor*float(repeated[key]),rel=1e-6)
    assert float(first['first_pass_departure_count'])==1 and float(repeated['first_pass_departure_count'])==0


def test_first_pass_height_error_has_a_low_arc_gradient_and_fixed_bound():
    import jax
    from pingpong_controller.tasks.two_arm_juggling.rewards import departure_height_error_cost
    score=lambda h,t=.56:departure_height_error_cost(h,1.425,t,4.,.1,9.)
    assert float(score(1.425))==0
    assert float(score(1.27))==pytest.approx(-4*.56*1.55**2,rel=1e-6)
    assert float(jax.grad(score)(1.27))==pytest.approx(2*4*.56*.155/.1**2,rel=1e-6)
    assert float(score(1.27,.28))==pytest.approx(.5*float(score(1.27)))
    assert float(score(0.))==float(score(3.))==pytest.approx(-4*.56*9,rel=1e-6)


def test_first_pass_height_error_is_event_only_and_cannot_escape_through_the_rim():
    import jax.numpy as jnp
    env,s=_separable_departure_fixture()
    env.r=dict(env.r,final_first_departure_height_error_per_s=4.)
    s.data.qvel=s.data.qvel.at[2].multiply(.8)
    outgoing,_,_,m=env._events(s,*env.ball(s),FINAL_STAGE)
    predicted=env.ball(s)[0][2]+env.ball(s)[1][2]**2/(2*env.p['gravity'])
    expected=-4*.56*((float(predicted)-1.425)/.1)**2
    assert float(m['reward_first_pass_height_error'])==pytest.approx(expected,rel=1e-6)
    rim=env._events(s._replace(contact_ecc=jnp.array([0.,.075])),*env.ball(s),FINAL_STAGE)[3]
    assert float(rim['reward_departure_height_guidance'])==0
    assert float(rim['reward_first_pass_height_error'])==float(m['reward_first_pass_height_error'])
    repeated=env._events(s._replace(pass_started=jnp.array(True)),*env.ball(s),FINAL_STAGE)[3]
    duplicate=env._events(outgoing,*env.ball(outgoing),FINAL_STAGE)[3]
    assert float(repeated['reward_first_pass_height_error'])==float(duplicate['reward_first_pass_height_error'])==0
    for stage in (7,BRIDGE_STAGE):
        own=env._events(s._replace(phase=jnp.array(0)),*env.ball(s),stage)[3]
        assert float(own['reward_first_pass_height_error'])==0




def test_native_exit_guidance_improves_outside_rim_even_when_native_point_is_constant():
    scores=[]
    for offset in (.075,.085,.095):
        env,s=_departure_exit_fixture(offset)
        _,_,wrong,m=env._events(s,*env.ball(s),10)
        factor=1/(1+.5*(.0735**2+offset**2)/float(env.kernel(10)[3])**2)
        assert not bool(wrong) and float(m['passing_departures'][1])==1
        assert float(m['reward_velocity_guidance'])==pytest.approx(18*.56*factor,rel=2e-6)
        assert float(m['passing_departure_exit_offset_sum'][1])==pytest.approx(offset,abs=1e-6)
        assert float(m['passing_departure_center_quality_sum'][1])==pytest.approx(factor,rel=2e-6)
        assert float(m['handoffs'])==0 and float(s.contact_ecc[1])==pytest.approx(.0735)
        scores.append(float(m['reward_velocity_guidance']))
    assert np.all(np.diff(scores)<0)
    env,s=_departure_exit_fixture(0.)
    _,_,_,m=env._events(s,*env.ball(s),10)
    assert float(m['passing_departure_center_quality_sum'][1])<.3

@pytest.mark.parametrize('angle',[-.6,0.,.4])
def test_native_exit_guidance_is_in_actual_paddle_frame(angle):
    env,s=_departure_exit_fixture(.085,angle)
    _,_,_,m=env._events(s,*env.ball(s),10)
    expected=1/(1+.5*(.0735**2+.085**2)/float(env.kernel(10)[3])**2)
    assert float(m['passing_departure_exit_offset_sum'][1])==pytest.approx(.085,abs=1e-6)
    assert float(m['passing_departure_center_quality_sum'][1])==pytest.approx(expected,rel=2e-6)

def test_exit_projection_diagnostics_preserve_native_gates_and_skip_missing_old_data():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics
    env,_=_two_arm_event_fixture(None);records=[]
    for update in range(4):
        m={k:np.asarray(v) for k,v in empty_metrics().items()}
        m.update(episodes=np.array(100.),successes=np.array(100.),apex_count=np.array([100.,100.]),
            apex_sum=np.array([142.5,142.5]),apex_in_band=np.array([100.,100.]),
            center_count=np.array([200.,100.]),center_sum=np.array([2.,7.3]),
            passing_departures=np.array([100.,100.]),passing_departure_exit_offset_sum=np.array([1.,3.]),
            passing_departure_center_quality_sum=np.array([90.,50.]))
        records.append(dict(update=update,metrics=m))
    metrics,complete,passed,_=window_statistics(records,10,env.settings)
    assert complete and passed==6 and not metrics['gates/left_eccentricity_mean/passed']
    assert metrics['task/left/passing_departure_exit_offset_mean_m']==pytest.approx(.03)
    assert metrics['task/left/passing_source_center_quality_mean']==pytest.approx(.5)
    old=deepcopy(records)
    for record in old:
        record['metrics'].pop('passing_departure_exit_offset_sum');record['metrics'].pop('passing_departure_center_quality_sum')
    legacy,complete,passed,_=window_statistics(old,10,env.settings)
    assert complete and passed==6
    assert 'task/left/passing_departure_exit_offset_mean_m' not in legacy


def _compute(**kwargs):
    jax = pytest.importorskip("jax")
    from pingpong_controller.algorithms.ppo import compute_gae

    result = compute_gae(**kwargs)
    return tuple(np.asarray(jax.device_get(value)) for value in result)


def test_time_limit_bootstraps_terminal_physical_state_but_cuts_trace() -> None:
    jnp = pytest.importorskip("jax.numpy")
    advantages, returns = _compute(
        rewards=jnp.asarray([[0.0], [0.0]]),
        dones=jnp.asarray([[False], [True]]),
        values=jnp.asarray([[1.0], [2.0]]),
        last_value=jnp.asarray([3.0]),
        gamma=0.9,
        gae_lambda=1.0,
        terminated=jnp.asarray([[False], [False]]),
        truncated=jnp.asarray([[False], [True]]),
        timeout_values=jnp.asarray([[0.0], [10.0]]),
        time_limit_bootstrap=True,
    )

    # t=1: 0 + .9*10 - 2 = 7.  The trace stops at done, so no reset episode
    # advantage can leak backward.  t=0 then sees the ordinary next value 2.
    np.testing.assert_allclose(advantages[:, 0], [7.1, 7.0], rtol=1e-6)
    np.testing.assert_allclose(returns[:, 0], [8.1, 9.0], rtol=1e-6)


def test_true_termination_ignores_timeout_value() -> None:
    jnp = pytest.importorskip("jax.numpy")
    advantages, _ = _compute(
        rewards=jnp.asarray([[0.0]]),
        dones=jnp.asarray([[True]]),
        values=jnp.asarray([[2.0]]),
        last_value=jnp.asarray([3.0]),
        gamma=0.9,
        gae_lambda=1.0,
        terminated=jnp.asarray([[True]]),
        truncated=jnp.asarray([[False]]),
        timeout_values=jnp.asarray([[10.0]]),
        time_limit_bootstrap=True,
    )
    np.testing.assert_allclose(advantages[:, 0], [-2.0], rtol=1e-6)


def test_legacy_mode_preserves_done_as_zero_value_terminal() -> None:
    jnp = pytest.importorskip("jax.numpy")
    advantages, _ = _compute(
        rewards=jnp.asarray([[0.0]]),
        dones=jnp.asarray([[True]]),
        values=jnp.asarray([[2.0]]),
        last_value=jnp.asarray([3.0]),
        gamma=0.9,
        gae_lambda=1.0,
        time_limit_bootstrap=False,
    )
    np.testing.assert_allclose(advantages[:, 0], [-2.0], rtol=1e-6)


def test_min_log_std_is_shared_by_effective_scale_and_checkpoint_projection() -> None:
    jnp = pytest.importorskip("jax.numpy")
    from pingpong_controller.algorithms.ppo import effective_log_std, project_policy_log_std

    raw = jnp.asarray([-5.2, -4.5, -3.8], dtype=jnp.float32)
    expected = np.asarray([-4.5, -4.5, -3.8], dtype=np.float32)

    np.testing.assert_allclose(np.asarray(effective_log_std(raw, -4.5)), expected)
    params = {"log_std": raw, "other": jnp.asarray([1.0], dtype=jnp.float32)}
    projected = project_policy_log_std(params, -4.5)
    np.testing.assert_allclose(np.asarray(projected["log_std"]), expected)
    np.testing.assert_allclose(np.asarray(projected["other"]), [1.0])
    np.testing.assert_allclose(np.asarray(params["log_std"]), np.asarray(raw))


def test_bounded_exploration_uses_same_distribution_for_sampling_and_ppo():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import (init_params,policy_mean,normal_logprob,
        effective_log_std,project_policy_log_std,ppo_loss)
    from pingpong_controller.algorithms.state import PpoBatch
    params=init_params(jax.random.PRNGKey(3),3,2,8)
    params["log_std"]=jnp.array([-5.,.3])
    obs=jnp.zeros((16,3));mean=policy_mean(params,obs)
    bounded=effective_log_std(params["log_std"],-3.,0.)
    action=mean+jnp.exp(bounded)*jax.random.normal(jax.random.PRNGKey(4),mean.shape)
    old=normal_logprob(action,mean,bounded)
    batch=PpoBatch(obs,obs,action,old,jnp.ones(16),jnp.zeros(16),jnp.zeros(16))
    _,stats=ppo_loss(params,batch,.12,.05,.0003,min_log_std=-3.,max_log_std=0.)
    assert float(stats["approx_kl"])==pytest.approx(0.,abs=1e-7)
    assert float(stats["clip_frac"])==0
    projected=project_policy_log_std(params,-3.,0.)
    np.testing.assert_allclose(np.asarray(projected["log_std"]),[-3.,0.])


def test_diagonal_gaussian_kl_is_zero_for_same_policy_and_positive_after_move() -> None:
    jnp = pytest.importorskip("jax.numpy")
    from pingpong_controller.algorithms.ppo import diagonal_gaussian_kl

    old_mean = jnp.asarray([[0.0, 1.0], [0.5, -0.5]], dtype=jnp.float32)
    old_log_std = jnp.asarray([-1.0, -0.5], dtype=jnp.float32)
    same = diagonal_gaussian_kl(old_mean, old_log_std, old_mean, old_log_std)
    moved = diagonal_gaussian_kl(
        old_mean,
        old_log_std,
        old_mean + 0.25,
        old_log_std + 0.1,
    )

    np.testing.assert_allclose(np.asarray(same), 0.0, atol=1e-7)
    assert float(moved) > 0.0


def test_ppo_actor_anchor_kl_is_zero_at_reference_and_positive_after_drift() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from pingpong_controller.algorithms.ppo import PpoBatch, init_params, normal_logprob, policy_mean, ppo_loss

    reference = init_params(jax.random.PRNGKey(7), obs_dim=3, act_dim=2, hidden_dim=8)
    obs = jnp.asarray(
        [[0.2, -0.1, 0.3], [-0.4, 0.5, 0.1], [0.0, 0.2, -0.3], [0.7, 0.1, -0.2]],
        dtype=jnp.float32,
    )
    action = policy_mean(reference, obs)
    batch = PpoBatch(
        obs=obs,
        critic_obs=obs,
        action=action,
        old_logp=normal_logprob(action, action, reference["log_std"]),
        advantages=jnp.zeros((4,), dtype=jnp.float32),
        returns=jnp.zeros((4,), dtype=jnp.float32),
        old_values=jnp.zeros((4,), dtype=jnp.float32),
    )
    _loss, same_aux = ppo_loss(reference, batch, 0.2, 0.5, 0.0, reference, 1.0)
    drifted = dict(reference)
    drifted_pi = dict(reference["pi"])
    drifted_out = dict(reference["pi"]["out"])
    drifted_out["b"] = drifted_out["b"] + 0.2
    drifted_pi["out"] = drifted_out
    drifted["pi"] = drifted_pi
    _loss, drifted_aux = ppo_loss(drifted, batch, 0.2, 0.5, 0.0, reference, 1.0)
    replay_obs = obs * 1.7 + 0.1
    _loss, replay_aux = ppo_loss(
        drifted,
        batch,
        0.2,
        0.5,
        0.0,
        reference,
        1.0,
        replay_obs,
    )
    assert float(same_aux["actor_anchor_kl"]) == pytest.approx(0.0, abs=1e-6)
    assert float(drifted_aux["actor_anchor_kl"]) > 0.0
    assert float(replay_aux["actor_anchor_current_kl"]) > 0.0
    assert float(replay_aux["actor_anchor_replay_kl"]) > 0.0
    assert float(replay_aux["actor_anchor_kl"]) == pytest.approx(
        0.5
        * (
            float(replay_aux["actor_anchor_current_kl"])
            + float(replay_aux["actor_anchor_replay_kl"])
        )
    )


@pytest.mark.parametrize('source_width',[132,860,866,879])
def test_critic_append_migration_preserves_policy_values_and_adam_prefix(source_width):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init,policy_value,normal_logprob
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import expand_critic_prefix
    from pingpong_controller.tasks.two_arm_juggling.spec import CRITIC_DIM
    params=init_params(jax.random.PRNGKey(615),114,14,256,critic_obs_dim=source_width)
    opt=adam_init(params)
    opt=opt._replace(m=jax.tree_util.tree_map(lambda x:jnp.ones_like(x)*.12,opt.m),
                     v=jax.tree_util.tree_map(lambda x:jnp.ones_like(x)*.31,opt.v),t=jnp.array(712))
    original=TrainState(params,opt);expanded=expand_critic_prefix(original,source_width=source_width)
    obs=jax.random.normal(jax.random.PRNGKey(616),(8,114))
    oldcritic=jax.random.normal(jax.random.PRNGKey(617),(8,source_width))
    critic=jnp.concatenate((oldcritic,jax.random.normal(jax.random.PRNGKey(618),(8,CRITIC_DIM-source_width))),axis=1)
    a,va=policy_value(original.params,obs,oldcritic);b,vb=policy_value(expanded.params,obs,critic)
    np.testing.assert_array_equal(a,b)
    # Zero padding changes CUDA GEMM tiling and float32 accumulation order.
    # Parameter/Adam prefixes remain bit-exact below; values allow roundoff.
    np.testing.assert_allclose(va,vb,atol=1e-5,rtol=1e-5)
    np.testing.assert_array_equal(normal_logprob(a+.2,a,params['log_std']),normal_logprob(a+.2,b,expanded.params['log_std']))
    for before,after in zip((original.params,original.opt.m,original.opt.v),(expanded.params,expanded.opt.m,expanded.opt.v)):
        np.testing.assert_array_equal(before['v']['l1']['w'],after['v']['l1']['w'][:source_width])
        np.testing.assert_array_equal(after['v']['l1']['w'][source_width:],0)
        for key in ('pi','log_std'):
            for x,y in zip(jax.tree_util.tree_leaves(before[key]),jax.tree_util.tree_leaves(after[key])):np.testing.assert_array_equal(x,y)
    assert int(expanded.opt.t)==712
    with pytest.raises(ValueError):expand_critic_prefix(expanded,source_width=source_width)


def test_historical_warm_start_discards_old_environment_and_rejects_changed_input_units(tmp_path):
    import pickle
    import jax
    from pingpong_controller.algorithms.ppo import init_params,adam_init
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_v8_warm_start
    env,s=_two_arm_event_fixture();settings=env.settings
    params=init_params(jax.random.PRNGKey(619),114,14,256,critic_obs_dim=132)
    source=dict(schema='two-arm-mjx-full-v1',observation_schema='two_arm_receiver_frame_v8',
        training_config=settings,learner=TrainState(params,adam_init(params)),environment=s,
        update=17,rng=np.array([1,2]),progress={'bytes':1,'sha256':'test'})
    path=tmp_path/'old.pkl';path.write_bytes(pickle.dumps(source))
    got,identity=load_v8_warm_start(path,settings)
    assert got['environment'] is None and got['update']==17 and got['progress']==source['progress']
    assert identity['critic_inputs_to']==CRITIC_DIM
    changed=dict(settings,task=dict(settings['task'],observation_reference_scale_rad=.5))
    with pytest.raises(ValueError,match='semantics'):load_v8_warm_start(path,changed)
    source['observation_schema']='two_arm_receiver_frame_v7';path.write_bytes(pickle.dumps(source))
    with pytest.raises(ValueError,match='v8 contract'):load_v8_warm_start(path,settings)


def test_release_context_warm_start_preserves_full_learner_rng_and_causal_progress(tmp_path):
    import copy,pickle,jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_release_context_warm_start
    env,state=_two_arm_event_fixture();settings=env.settings
    params=init_params(jax.random.PRNGKey(620),114,14,256,critic_obs_dim=860)
    if settings.get('actor_std_transform','shared')=='phase':params=dict(params,log_std=jnp.stack([params['log_std'],params['log_std']]))
    optimizer=adam_init(params)
    optimizer=optimizer._replace(m=jax.tree_util.tree_map(lambda x:jnp.ones_like(x)*.12,optimizer.m),
        v=jax.tree_util.tree_map(lambda x:jnp.ones_like(x)*.31,optimizer.v),t=jnp.array(712))
    learner=TrainState(params,optimizer)
    source=dict(schema='two-arm-mjx-full-v1',observation_schema='two_arm_receiver_frame_v10',
        training_config=settings,learner=learner,environment=state,update=17,env_steps=1234,
        rng=np.array([1,2]),progress={'bytes':1,'sha256':'test'},
        actor_loss_reference={'params':{'pi':params['pi'],'log_std':params['log_std']},'update':13})
    path=tmp_path/'old.pkl';path.write_bytes(pickle.dumps(source));got,identity=load_release_context_warm_start(path,settings)
    assert got['environment'] is None and got['update']==17 and got['env_steps']==1234 and got['progress']==source['progress']
    np.testing.assert_array_equal(got['rng'],source['rng'])
    for before,after in zip(jax.tree_util.tree_leaves(source['actor_loss_reference']),jax.tree_util.tree_leaves(got['actor_loss_reference'])):np.testing.assert_array_equal(before,after)
    for before,after in zip((learner.params,learner.opt.m,learner.opt.v),(got['learner'].params,got['learner'].opt.m,got['learner'].opt.v)):
        np.testing.assert_array_equal(after['v']['l1']['w'][:860],before['v']['l1']['w'])
        np.testing.assert_array_equal(after['v']['l1']['w'][860:],0.)
        for branch in ('pi','log_std'):
            for x,y in zip(jax.tree_util.tree_leaves(before[branch]),jax.tree_util.tree_leaves(after[branch])):np.testing.assert_array_equal(x,y)
    assert int(got['learner'].opt.t)==712
    assert identity['critic_inputs_from']==860 and identity['critic_inputs_to']==CRITIC_DIM and identity['optimizer']=='retained'
    changed=copy.deepcopy(settings);changed['task']['critic_racket_velocity_scale_m_s']*=2
    with pytest.raises(ValueError,match='semantics'):load_release_context_warm_start(path,changed)
    changed=copy.deepcopy(settings);changed['actor_startup_std_scale']*=2
    with pytest.raises(ValueError,match='distribution'):load_release_context_warm_start(path,changed)
    source['observation_schema']='two_arm_receiver_frame_v9';path.write_bytes(pickle.dumps(source))
    with pytest.raises(ValueError,match='v10 contract'):load_release_context_warm_start(path,settings)


@pytest.mark.parametrize('branches',[1,2])
@pytest.mark.parametrize('source_schema,source_width',[
    ('two_arm_receiver_frame_v11',866),('two_arm_receiver_frame_v12',879)])
def test_task_context_warm_start_preserves_actor_optimizer_and_causal_trace(tmp_path,branches,source_schema,source_width):
    import copy,pickle,jax,jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_task_context_warm_start,load_handoff_context_warm_start
    from pingpong_controller.tasks.two_arm_juggling.spec import CRITIC_DIM
    env,state=_two_arm_event_fixture();settings=copy.deepcopy(env.settings);settings['actor_branches']=branches
    load=load_handoff_context_warm_start if source_width==879 else load_task_context_warm_start
    params=init_params(jax.random.PRNGKey(621),114,14,256,critic_obs_dim=source_width,actor_branches=branches)
    if settings.get('actor_std_transform','shared')=='phase':
        params=dict(params,log_std=jnp.stack([params['log_std'],params['log_std']]))
    opt=adam_init(params)._replace(t=jnp.array(712))
    opt=opt._replace(m=jax.tree_util.tree_map(lambda x:jnp.ones_like(x)*.12,opt.m),
        v=jax.tree_util.tree_map(lambda x:jnp.ones_like(x)*.31,opt.v))
    learner=TrainState(params,opt)
    source=dict(schema='two-arm-mjx-full-v1',observation_schema=source_schema,
        training_config=settings,learner=learner,environment=state,update=17,env_steps=1234,
        rng=np.array([1,2]),progress={'bytes':1,'sha256':'test'},actor_loss_reference={'update':13},
        sampled_policy_params=params)
    path=tmp_path/'v11.pkl';path.write_bytes(pickle.dumps(source))
    got,identity=load(path,settings)
    assert got['environment'] is None and got['update']==17 and got['progress']==source['progress']
    np.testing.assert_array_equal(got['rng'],source['rng'])
    for before,after in zip((learner.params,learner.opt.m,learner.opt.v),(got['learner'].params,got['learner'].opt.m,got['learner'].opt.v)):
        np.testing.assert_array_equal(after['v']['l1']['w'][:source_width],before['v']['l1']['w'])
        np.testing.assert_array_equal(after['v']['l1']['w'][source_width:],0.)
        for key in ('pi','log_std'):
            for x,y in zip(jax.tree_util.tree_leaves(before[key]),jax.tree_util.tree_leaves(after[key])):
                np.testing.assert_array_equal(x,y)
    assert int(got['learner'].opt.t)==712 and got['actor_loss_reference']==source['actor_loss_reference']
    assert identity['critic_inputs_from']==source_width and identity['critic_inputs_to']==CRITIC_DIM
    np.testing.assert_array_equal(got['sampled_policy_params']['v']['l1']['w'][:source_width],params['v']['l1']['w'])
    np.testing.assert_array_equal(got['sampled_policy_params']['v']['l1']['w'][source_width:],0.)
    changed=copy.deepcopy(settings);changed['task']['critic_racket_velocity_scale_m_s']*=2
    with pytest.raises(ValueError,match='semantics'):load(path,changed)
    changed=copy.deepcopy(settings);changed['actor_branches']=3-branches
    with pytest.raises(ValueError,match='branches'):load(path,changed)
    changed=copy.deepcopy(settings);changed['actor_startup_std_scale']*=2
    with pytest.raises(ValueError,match='distribution'):load(path,changed)
    source['observation_schema']='two_arm_receiver_frame_v10';path.write_bytes(pickle.dumps(source))
    with pytest.raises(ValueError,match=source_schema.rsplit('_',1)[1]+' contract'):load(path,settings)


def test_rehearsal_cohorts_keep_primary_lanes_and_ignore_other_stage_rows():
    from types import MethodType
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    env,_=_two_arm_event_fixture();settings=env.settings
    settings['n_envs']=16
    settings['curriculum']['rehearsal']=[[8,7,.25],[9,7,.25],[9,8,.125],[10,7,.25],[10,9,.25]]
    env.reset=MethodType(lambda self,lane,stage,stagger=False:stage,env)
    for stage,expected in [(7,[7]*16),(8,[7]*4+[8]*12),(9,[7]*4+[8]*2+[9]*10),(10,[7]*4+[9]*4+[10]*8)]:
        actual=[int(env.reset_for_training(jnp.array(i),jnp.array(stage))) for i in range(16)]
        assert actual==expected
    settings['curriculum']['rehearsal']=[[8,7,.75],[8,6,.25]]
    with pytest.raises(ValueError,match='primary lanes'):validate_config(settings)


def test_rehearsal_metrics_cannot_pass_primary_curriculum_but_rewards_train():
    from types import MethodType
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,rehearsal_statistics
    from pingpong_controller.tasks.two_arm_juggling.spec import STAGE_NAMES
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture();settings=env.settings
    settings['curriculum']['rehearsal']=[[10,7,.25]]
    def step(self,state,action,stage):
        m=empty_metrics();m['episodes']=jnp.array(1.);m['successes']=jnp.array(1.)
        m['clearance_min']=jnp.array(.22);m['apex_count']=jnp.ones(2);m['apex_sum']=jnp.ones(2)*1.425
        m['apex_in_band']=jnp.ones(2);m['center_count']=jnp.ones(2);m['center_sum']=jnp.ones(2)*.002
        m['passing_idle_motion_exposure_s']=jnp.array(2.)
        m['passing_ball_spin_squared_s']=jnp.array(800.)
        m['passing_contact_motion_count']=jnp.array(4.)
        m['passing_contact_horizontal_velocity_squared_sum']=jnp.array(.01)
        m['passing_contact_angular_velocity_squared_sum']=jnp.array(.04)
        m['passing_right_angular_velocity_squared_s']=jnp.array(2.*np.deg2rad(12.)**2)
        m['passing_left_angular_velocity_squared_s']=jnp.array(2.*np.deg2rad(8.)**2)
        m['passing_right_horizontal_velocity_squared_s']=jnp.array(2.*.04**2)
        m['passing_left_horizontal_velocity_squared_s']=jnp.array(2.*.02**2)
        m['passing_waiting_motion_exposure_s']=jnp.array(1.5)
        m['passing_waiting_angular_velocity_squared_s']=jnp.array(1.5*np.deg2rad(5.)**2)
        m['passing_waiting_linear_velocity_squared_s']=jnp.array(1.5*.03**2)
        m['passing_hold_exposure_s']=jnp.array(1.8)
        m['passing_hold_normal_change_squared_s']=jnp.array(1.8*np.deg2rad(.8)**2)
        m['passing_hold_xy_excursion_squared_s']=jnp.array(1.8*.004**2)
        return state,jnp.zeros(114),jnp.zeros(860),jnp.array(8.),jnp.array(True),m
    env.step=MethodType(step,env)
    _,_,_,reward,done,m=env.training_step(s._replace(stage=jnp.array(7)),jnp.zeros(14),jnp.array(10))
    assert float(reward)==8. and bool(done)
    assert float(m['episodes'])==0 and float(m['successes'])==0 and float(m['primary_active_steps'])==0
    assert float(m['rehearsal_episodes'][7])==1 and float(m['rehearsal_successes'][7])==1
    assert float(m['passing_ball_spin_squared_s'])==0.
    assert float(m['rehearsal_passing_ball_spin_squared_s'][7])==800.
    rehearsal=rehearsal_statistics(m,10,settings)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/ball_spin_rms_rad_s']==pytest.approx(20.)
    assert float(m['passing_contact_motion_count'])==0.
    assert float(m['rehearsal_passing_contact_motion_count'][7])==4.
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/contact_horizontal_velocity_rms_m_s']==pytest.approx(.05)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/contact_angular_velocity_rms_deg_s']==pytest.approx(np.rad2deg(.1))
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/right_angular_velocity_rms_deg_s']==pytest.approx(12.)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/left_angular_velocity_rms_deg_s']==pytest.approx(8.)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/right_horizontal_velocity_rms_m_s']==pytest.approx(.04)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/left_horizontal_velocity_rms_m_s']==pytest.approx(.02)
    assert float(m['passing_hold_exposure_s'])==0.
    assert float(m['rehearsal_passing_hold_exposure_s'][7])==pytest.approx(1.8)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/waiting_angular_velocity_rms_deg_s']==pytest.approx(5.)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/waiting_linear_velocity_rms_m_s']==pytest.approx(.03)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/hold_normal_change_rms_deg']==pytest.approx(.8)
    assert rehearsal['task/rehearsal/'+STAGE_NAMES[7]+'/passing/hold_xy_excursion_rms_m']==pytest.approx(.004)
    assert float(m['clearance_min'])==10.
    records=[dict(update=i,metrics={k:np.asarray(v) for k,v in m.items()}) for i in range(1,5)]
    metrics,complete,passed,rank=window_statistics(records,10,settings)
    assert not complete and passed==0 and rank is None
    _,_,_,_,_,primary=env.training_step(s._replace(stage=jnp.array(10)),jnp.zeros(14),jnp.array(10))
    assert float(primary['episodes'])==1 and float(primary['primary_active_steps'])==1
    np.testing.assert_array_equal(primary['rehearsal_episodes'],0)


def test_rehearsal_rollout_keeps_anchor_samples_in_ppo_and_bootstraps_own_task():
    from typing import NamedTuple
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params
    from pingpong_controller.algorithms.ppo_training import make_rollout
    class State(NamedTuple):
        stage: object
        position: object
    class Env:
        def transition_active(self,s):return jnp.array(True)
        def observe(self,s):return jnp.atleast_1d(s.position),jnp.atleast_1d(s.position)
        def step(self,s,a,stage):raise AssertionError('Must use task sampler hook')
        def training_step(self,s,a,stage):
            ns=State(s.stage,s.position+1);o,c=self.observe(ns)
            return ns,o,c,s.stage.astype(float),jnp.array(False),{'episodes':(s.stage==stage).astype(float)}
    settings=dict(n_steps=2,min_log_std=-5.,max_log_std=0.,gamma=.9,gae_lambda=.95)
    params=init_params(jax.random.PRNGKey(620),1,1,4)
    state=State(jnp.array([7,8]),jnp.zeros(2))
    state,_,batch,totals=make_rollout(Env(),settings)(params,state,jax.random.PRNGKey(621),jnp.array(8))
    assert int(totals['active_steps'])==4 and float(totals['reward_sum'])==30.
    assert float(totals['episodes'])==2 and bool(jnp.all(batch.valid))
    np.testing.assert_array_equal(state.stage,[7,8])


@pytest.mark.parametrize('stage,duration',[(11,300.),(12,1200.)])
def test_primary_activation_spreads_cold_starts_without_delaying_rehearsal(numeric_two_arm_environment,stage,duration):
    import copy
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.spec import STAGE_NAMES
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);env.settings=copy.deepcopy(original.settings);env.settings['n_envs']=32
    cu=env.settings['curriculum'];cu['stage_names']=list(STAGE_NAMES)
    cu['durations_s']=cu['durations_s'][:11]+[300.,1200.]
    cu['rehearsal']=[[11,7,.125],[11,9,.125],[12,7,.125],[12,9,.125]]
    cu['stagger_span_fraction']=1.
    lanes=jnp.arange(32)
    # One compiled graph shares the identical physical forward calculation;
    # separate kernels may round derived solver caches slightly differently.
    state,immediate=jax.jit(jax.vmap(lambda lane:(
        env.reset_for_training(lane,jnp.asarray(stage),stagger=True),
        env.reset_for_training(lane,jnp.asarray(stage),stagger=False))))(lanes)
    np.testing.assert_array_equal(state.stage,np.r_[np.full(4,7),np.full(4,9),np.full(24,stage)])
    np.testing.assert_array_equal(state.activation_steps[:8],0)
    expected=np.floor(np.arange(24,dtype=np.float32)/23*(duration/env.dt)).astype(np.int32)
    np.testing.assert_array_equal(state.activation_steps[8:],expected)
    assert int(state.activation_steps[8])==0 and int(state.activation_steps[-1])==round(duration/env.dt)
    assert int(jax.vmap(env.transition_active)(state).sum())==9
    # Only activation timing changes. Lane identity, physical reset, controller,
    # observation history and all episode clocks retain the real initial state.
    for field in state._fields:
        if field=='activation_steps':continue
        for x,y in zip(jax.tree_util.tree_leaves(getattr(state,field)),jax.tree_util.tree_leaves(getattr(immediate,field))):
            np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(immediate.activation_steps,0)


def test_rehearsal_actual_reset_preserves_distinct_task_state_in_checkpoint(numeric_two_arm_environment):
    import copy,pickle
    import jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);env.settings=copy.deepcopy(original.settings)
    env.settings['n_envs']=16;env.settings['curriculum']['rehearsal']=[[9,7,.25]]
    anchor=env.reset_for_training(jnp.array(0),jnp.array(9),stagger=False)
    primary=env.reset_for_training(jnp.array(8),jnp.array(9),stagger=False)
    assert int(anchor.stage)==7 and int(anchor.phase)==1 and int(anchor.goal_ticks)==300000
    assert int(primary.stage)==9 and int(primary.phase)==0
    assert abs(float(env.ball(anchor)[1][0]))>.1
    np.testing.assert_array_equal(env.ball(primary)[1],0.)
    restored=pickle.loads(pickle.dumps((anchor,primary)))
    for before,after in zip((anchor,primary),restored):
        assert int(before.stage)==int(after.stage) and int(after.elapsed_ticks)==0
        np.testing.assert_array_equal(before.delay_ring,after.delay_ring)
        np.testing.assert_array_equal(before.reference_history,after.reference_history)


def test_sampled_critic_adapter_keeps_qualified_passing_distribution_and_resets_unmatched_adam(tmp_path):
    import pickle
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,adam_init
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.checkpoint import load_v8_warm_start
    from pingpong_controller.tasks.two_arm_juggling.interface import phase_log_std,restart_task_exploration
    env,_=_two_arm_event_fixture();settings=dict(env.settings,actor_std_transform='phase')
    sampled=init_params(jax.random.PRNGKey(633),114,14,256,critic_obs_dim=132)
    sampled['log_std']=jnp.arange(14,dtype=float)/100-2.
    updated=dict(sampled,log_std=jnp.zeros(14))
    opt=adam_init(updated)._replace(t=jnp.array(64))
    source=dict(schema='two-arm-mjx-full-v1',observation_schema='two_arm_receiver_frame_v8',
        training_config=env.settings,learner=TrainState(updated,opt),environment=None,
        sampled_policy_params=sampled,sampled_policy_id='u99')
    path=tmp_path/'qualified.pkl';path.write_bytes(pickle.dumps(source))
    got,identity=load_v8_warm_start(path,settings,sampled_policy=True)
    learner=got['learner'];std=learner.params['log_std']
    assert std.shape==(2,14) and int(learner.opt.t)==0
    np.testing.assert_array_equal(std[1],sampled['log_std'])
    np.testing.assert_array_equal(std[0],np.full(14,settings['initial_log_std']))
    for leaf in jax.tree_util.tree_leaves((learner.opt.m,learner.opt.v)):np.testing.assert_array_equal(leaf,0.)
    obs=jnp.zeros((2,114)).at[1,-1].set(1.)
    np.testing.assert_array_equal(phase_log_std(std,obs),std)
    restarted=restart_task_exploration(dict(learner.params,log_std=jnp.asarray(std)),0.,settings)
    np.testing.assert_array_equal(restarted['log_std'][0],0.)
    np.testing.assert_array_equal(restarted['log_std'][1],sampled['log_std'])
    quiet=jnp.asarray(std).at[0,7:].set(-6.)
    right=restart_task_exploration(dict(learner.params,log_std=quiet),0.,
        dict(settings,startup_exploration_restart_scope='right'))
    np.testing.assert_array_equal(right['log_std'][0,:7],0.)
    np.testing.assert_array_equal(right['log_std'][0,7:],quiet[0,7:])
    np.testing.assert_array_equal(right['log_std'][1],quiet[1])
    for a,b in zip(jax.tree_util.tree_leaves(right['pi']),jax.tree_util.tree_leaves(learner.params['pi'])):
        np.testing.assert_array_equal(a,b)
    from pingpong_controller.tasks.two_arm_juggling.interface import initialize_startup_left_exploration
    initialized=initialize_startup_left_exploration(learner.params,dict(settings,startup_left_initial_log_std_max=-6.))
    np.testing.assert_array_equal(initialized['log_std'][0,7:],-6.)
    np.testing.assert_array_equal(initialized['log_std'][0,:7],std[0,:7])
    np.testing.assert_array_equal(initialized['log_std'][1],std[1])
    for key in ('pi','v'):
        for a,b in zip(jax.tree_util.tree_leaves(initialized[key]),jax.tree_util.tree_leaves(learner.params[key])):
            np.testing.assert_array_equal(a,b)
    quieter=dict(initialized,log_std=initialized['log_std'].at[0,7:].set(-7.))
    retained=initialize_startup_left_exploration(quieter,dict(settings,startup_left_initial_log_std_max=-6.))
    np.testing.assert_array_equal(retained['log_std'][0,7:],-7.)
    restarted=restart_task_exploration(learner.params,0.,dict(settings,startup_exploration_restart_scope='right',startup_left_initial_log_std_max=-6.))
    np.testing.assert_array_equal(restarted['log_std'][0,7:],-6.)
    np.testing.assert_array_equal(restarted['log_std'][0,:7],0.)
    np.testing.assert_array_equal(restarted['log_std'][1],std[1])
    assert identity['parameter_source']=='sampled_policy_params' and identity['source_sampled_policy_id']=='u99'
    assert identity['optimizer']=='reset_missing_matching_sampled_state'


@pytest.mark.parametrize('startup_scale',[1.,.5])
def test_phase_exploration_ppo_likelihood_entropy_and_inactive_gradients_are_consistent(startup_scale):
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,policy_mean,normal_logprob,normal_entropy,ppo_loss
    from pingpong_controller.algorithms.state import PpoBatch
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_log_std_transform
    transform=actor_log_std_transform(dict(actor_std_transform='phase',actor_startup_std_scale=startup_scale,min_log_std=-5.))
    params=init_params(jax.random.PRNGKey(634),114,14,4,critic_obs_dim=860)
    params['log_std']=jnp.stack((jnp.full(14,-.5),jnp.full(14,-2.)))
    obs=jnp.zeros((8,114)).at[4:,-1].set(1.)
    mean=policy_mean(params,obs);std=transform(params['log_std'],obs)
    action=mean+jnp.exp(std)*.2
    oldlogp=normal_logprob(action,mean,std)
    batch=PpoBatch(obs,jnp.zeros((8,860)),action,oldlogp,jnp.linspace(-1.,1.,8),jnp.zeros(8),jnp.zeros(8),jnp.ones(8,bool))
    loss=lambda p,b:ppo_loss(p,b,.2,0.,0.,actor_log_std_transform=transform)
    _,d=loss(params,batch)
    assert float(d['approx_kl'])==pytest.approx(0.,abs=1e-7)
    assert float(d['entropy'])==pytest.approx(float(jnp.mean(normal_entropy(std))),abs=1e-5)
    passing=batch._replace(obs=obs.at[:,-1].set(1.),action=mean+jnp.exp(params['log_std'][1])*.2)
    passing=passing._replace(old_logp=normal_logprob(passing.action,mean,params['log_std'][1]))
    grad=jax.grad(lambda p:loss(p,passing)[0])(params)
    np.testing.assert_array_equal(grad['log_std'][0],0.)
    assert bool(jnp.any(grad['log_std'][1]!=0))


@pytest.mark.parametrize('startup_scale',[1.,.5])
def test_phase_exploration_rollout_stores_matching_gaussian_draw_and_logprob(startup_scale):
    from typing import NamedTuple
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import init_params,policy_mean,normal_logprob
    from pingpong_controller.algorithms.ppo_training import make_rollout
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_log_std_transform
    transform=actor_log_std_transform(dict(actor_std_transform='phase',actor_startup_std_scale=startup_scale,min_log_std=-5.))
    class State(NamedTuple):
        phase: object
    class Env:
        def transition_active(self,s):return jnp.array(True)
        def observe(self,s):return jnp.zeros(114).at[-1].set(s.phase),jnp.zeros(860)
        def step(self,s,a,stage):
            o,c=self.observe(s)
            return s,o,c,jnp.array(0.),jnp.array(False),{'episodes':jnp.array(0.)}
    params=init_params(jax.random.PRNGKey(635),114,14,4,critic_obs_dim=860)
    params['log_std']=jnp.stack((jnp.full(14,-.5),jnp.full(14,-2.)))
    c=dict(n_steps=2,min_log_std=-5.,max_log_std=0.,gamma=.99,gae_lambda=.95)
    _,_,batch,_=make_rollout(Env(),c,actor_log_std_transform=transform)(params,State(jnp.array([0.,1.])),jax.random.PRNGKey(636),jnp.array(8))
    expected=normal_logprob(batch.action,policy_mean(params,batch.obs),transform(params['log_std'],batch.obs))
    np.testing.assert_allclose(batch.old_logp,expected,atol=2e-6)


def test_startup_precision_noise_preserves_passing_and_respects_effective_floor():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_log_std_transform
    transform=actor_log_std_transform(dict(actor_std_transform='phase',actor_startup_std_scale=.5,min_log_std=-5.))
    std=jnp.stack((jnp.linspace(-5.,-.5,14),jnp.linspace(-3.,-.1,14)))
    obs=jnp.zeros((2,114)).at[1,-1].set(1.)
    got=transform(std,obs)
    np.testing.assert_array_equal(got[1],std[1])
    np.testing.assert_allclose(jnp.exp(got[0,3:]),.5*jnp.exp(std[0,3:]),rtol=1e-6)
    assert float(got[0,0])==-5. and bool(jnp.all(got>=-5.))
    gradient=jax.grad(lambda a:jnp.sum(transform(a,obs[:1])))(std)
    np.testing.assert_array_equal(gradient[1],0.)
    assert float(gradient[0,0])==0. and float(gradient[0,-1])==1.


@pytest.mark.parametrize('stage',[9,FINAL_STAGE,FINAL_STAGE+1])
def test_autonomous_lift_is_measured_but_five_stable_apices_start_after_it(stage):
    import jax.numpy as jnp
    env,s=_two_arm_event_fixture(None)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),
        flight_phase=jnp.array(0),flight_id=jnp.array(1),apex_seen=jnp.array(False),
        stable_count=jnp.array(0),stable_heights=jnp.zeros(5),stable_valid=jnp.zeros(5),stable_ecc=jnp.zeros(5),
        pass_started=jnp.array(False),elapsed_ticks=jnp.array(400),stable_time_ticks=jnp.array(0))
    s.data.qvel=s.data.qvel.at[2].set(-.01)
    s,_,_,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
    assert float(m['first_launch_apex_count'])==1 and float(m['self_apex_count'])==1
    assert int(s.stable_count)==0 and int(s.phase)==0 and float(s.stable_valid.sum())==0.
    for i in range(2,7):
        s=s._replace(flight_id=jnp.array(i),flight_active=jnp.array(True),apex_seen=jnp.array(False),
            elapsed_ticks=jnp.array(i*550),flight_height=jnp.array(1.425),flight_ecc=jnp.array(.004))
        s,_,_,m=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),stage)
        assert int(s.stable_count)==i-1
        assert int(s.phase)==(1 if stage>=FINAL_STAGE and i==6 else 0)
    assert int(s.stable_time_ticks)==3300 and float(s.stable_valid.sum())==5.


def test_placed_hold_uses_first_stable_clock_and_rewards_that_event_exactly_once():
    import jax.numpy as jnp
    from copy import deepcopy
    import math
    from pingpong_controller.tasks.two_arm_juggling.spec import validate_config
    env,s=_two_arm_event_fixture(None);env.t=dict(env.t,launch_stable_hold_s=20.)
    settings=deepcopy(env.settings);settings['task']=env.t
    settings['curriculum']['durations_s'][9]=30.
    with pytest.raises(ValueError,match='statistics window must cover startup'):
        validate_config(settings)
    settings['curriculum']['window_updates'][9]=math.ceil(30./(settings['n_steps']*settings['control']['dt']))
    validate_config(settings)
    s=s._replace(phase=jnp.array(0),next_arm=jnp.array(0),flight_receiver=jnp.array(0),flight_phase=jnp.array(0),
        flight_id=jnp.array(6),apex_seen=jnp.array(False),stable_count=jnp.array(4),pass_started=jnp.array(False),
        elapsed_ticks=jnp.array(3000),stable_time_ticks=jnp.array(0))
    s.data.qvel=s.data.qvel.at[2].set(-.01)
    first,_,_,_=env._events(s,env.ball(s)[0],jnp.array([0.,0.,.01]),9)
    assert int(first.stable_time_ticks)==3000 and not bool(env.goal_reached(first,9))
    assert float(env.startup_transition_credit(s,first,9,jnp.array(False)))==300.
    assert float(env.startup_transition_credit(s,first,9,jnp.array(True)))==0.
    later=first._replace(flight_id=jnp.array(7),apex_seen=jnp.array(False),elapsed_ticks=jnp.array(3550))
    later,_,_,_=env._events(later,env.ball(later)[0],jnp.array([0.,0.,.01]),9)
    assert int(later.stable_time_ticks)==3000
    assert float(env.startup_transition_credit(first,later,9,jnp.array(False)))==0.
    assert not bool(env.goal_reached(later._replace(elapsed_ticks=jnp.array(22999)),9))
    done=later._replace(elapsed_ticks=jnp.array(23000))
    success,credit=env.completion(done,9,jnp.array(False))
    assert bool(success) and float(credit)==0.  # The 300-point milestone was already paid.
    assert not bool(env.completion(done,9,jnp.array(True))[0])
    late=done._replace(stable_time_ticks=jnp.array(10001),elapsed_ticks=jnp.array(30001))
    assert not bool(env.goal_reached(late,9))
    assert not bool(env.handoff_timed_out(done._replace(last_hit_ticks=jnp.array(22200)),9))
    assert bool(env.handoff_timed_out(done._replace(last_hit_ticks=jnp.array(22199)),9))


def test_held_preparation_checks_actual_stable_period_height_without_transition_height_gate():
    from copy import deepcopy
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics,gate_count
    env,_=_two_arm_event_fixture(None)
    settings=dict(env.settings,task=dict(env.t,launch_stable_hold_s=20.))
    z={k:np.asarray(v).copy() for k,v in empty_metrics().items()}
    z.update(episodes=20.,successes=20.,self_apex_sum=120.,self_apex_count=100.,self_apex_in_band=0.,
        self_center_sum=.4,self_center_count=100.,startup_stable_count=20.,
        startup_stable_apex_sum=142.5,startup_stable_apex_count=100.,startup_stable_apex_in_band=100.)
    records=[dict(update=i,metrics=deepcopy(z)) for i in range(1,13)]
    m,complete,passed,_=window_statistics(records,9,settings)
    assert complete and passed==gate_count(9,settings)==4
    assert m['task/right_self/apex_mean_m']==pytest.approx(1.2)
    assert m['gates/right_self_apex_mean/value']==pytest.approx(1.425)
    for r in records:r['metrics']['startup_stable_apex_in_band']=98.
    assert window_statistics(records,9,settings)[2]==3


def test_native_hold_survives_startup_deadline_and_cannot_wait_with_a_held_ball(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);env.t=dict(original.t,launch_stable_hold_s=20.)
    env.settings=copy.deepcopy(original.settings);env.settings['task']=env.t
    env.settings['curriculum']['durations_s'][9]=30.
    s=env.reset(jnp.array(0),jnp.array(9),stagger=False)
    s=s._replace(contact=jnp.array([True,False]),phase=jnp.array(0),launched=jnp.array(True))
    step=jax.jit(env.step)
    held=s._replace(elapsed_ticks=jnp.array(9999),stable_time_ticks=jnp.array(3000),last_hit_ticks=jnp.array(9999))
    ns,_,_,_,done,m=step(held,jnp.zeros(14),jnp.array(9))
    assert not bool(done) and int(ns.elapsed_ticks)==10004
    assert float(m['reward_startup_stable_transition'])==0.
    timed=s._replace(elapsed_ticks=jnp.array(9999),stable_time_ticks=jnp.array(0),last_hit_ticks=jnp.array(9999))
    _,_,_,_,done,m=step(timed,jnp.zeros(14),jnp.array(9))
    assert bool(done) and float(m['failure_counts'][3])==1.
    stalled=held._replace(elapsed_ticks=jnp.array(10000),last_hit_ticks=jnp.array(9199))
    _,_,_,_,done,m=step(stalled,jnp.zeros(14),jnp.array(9))
    assert bool(done) and float(m['failure_counts'][2])==1.
    assert float(m['preparation_hold_failed_count'])==1. and float(m['startup_failure_count'])==0.
    finish=held._replace(elapsed_ticks=jnp.array(22999),last_hit_ticks=jnp.array(22999))
    _,_,_,_,done,m=step(finish,jnp.zeros(14),jnp.array(9))
    assert bool(done) and float(m['successes'])==1.
    assert float(m['preparation_hold_count'])==1. and float(m['preparation_hold_time_sum_s'])==pytest.approx(20.)
    assert float(m['reward_self_preparation_success'])==0. and float(m['reward_startup_stable_transition'])==0.


def test_critic_resolves_the_entire_variable_start_hold_without_actor_information_change(numeric_two_arm_environment):
    import copy
    import jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);env.t=dict(original.t,launch_stable_hold_s=20.)
    env.settings=copy.deepcopy(original.settings);env.settings['task']=env.t
    env.settings['curriculum']['durations_s'][9]=30.
    base=env.reset(jnp.array(0),jnp.array(9),stagger=False)
    base=base._replace(elapsed_ticks=jnp.array(5000),stable_time_ticks=jnp.array(1000))
    actor,critic=env.observe(base)
    actor2,critic2=env.observe(base._replace(stable_time_ticks=jnp.array(3000)))
    np.testing.assert_array_equal(actor,actor2)
    np.testing.assert_array_equal(np.delete(critic,117),np.delete(critic2,117))
    assert float(critic[117])==pytest.approx(.8,abs=1e-6)
    assert float(critic2[117])==pytest.approx(.9,abs=1e-6)
    _,late=env.observe(base._replace(elapsed_ticks=jnp.array(20000),stable_time_ticks=jnp.array(3000)))
    assert float(late[117])==pytest.approx(.15,abs=1e-6)
    _,starting=env.observe(base._replace(stable_time_ticks=jnp.array(0)))
    assert float(starting[117])==pytest.approx(.5,abs=1e-6)


@pytest.mark.parametrize('term',['reward_first_pass_height_error','reward_bootstrap_return_xy_error','reward_bootstrap_return_progress','reward_bootstrap_second_return_progress','reward_bootstrap_departure_spin_cost','reward_passing_apex_margin_cost','reward_first_pass_trajectory','reward_first_handoff_center'])
def test_native_reward_counts_first_pass_height_error_exactly_once(numeric_two_arm_environment,term):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);native=env._events
    amount=2. if term in ('reward_first_pass_trajectory','reward_first_handoff_center') else -2.
    def with_cost(*args):
        st,main,wrong,m=native(*args)
        m[term]=jnp.where(st.elapsed_ticks==1,amount,0.)
        if term=='reward_first_handoff_center':main+=m[term]
        return st,main,wrong,m
    env._events=with_cost
    s=env.reset(jnp.array(0),jnp.array(7),stagger=False)
    _,_,_,reward,done,m=jax.jit(env.step)(s,jnp.zeros(14),jnp.array(7))
    assert not bool(done) and float(m[term])==amount
    terms=('reward_main','reward_cost','reward_shaping','reward_flight_guidance',
        'reward_receiving_guidance','reward_self_receiving_guidance','reward_velocity_guidance',
        'reward_startup_progress','reward_first_pass_height_error','reward_first_pass_trajectory','reward_bootstrap_return_xy_error','reward_bootstrap_return_progress','reward_bootstrap_second_return_progress')
    assert float(reward)==pytest.approx(float(sum(m[k] for k in terms)),abs=1e-6)


def test_failed_native_step_discards_final_departure_credit(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);env.r=dict(original.r,final_departure_guidance='separable_ballistic')
    terms=('reward_departure_height_guidance','reward_departure_landing_guidance','reward_departure_center_guidance',
        'reward_first_pass_height_error','reward_first_pass_trajectory','reward_bootstrap_return_xy_error','reward_bootstrap_return_progress',
        'reward_bootstrap_second_return_progress',
        'reward_bootstrap_handoff_progress','reward_first_handoff_center')
    native=env._events
    def with_departure(*args):
        st,main,wrong,m=native(*args)
        # A new release on the very step that violates a hard deadline must
        # not escape the failure mask, regardless of its predicted quality.
        for term in terms:m[term]=jnp.asarray(1.)
        m['reward_velocity_guidance']=jnp.asarray(3.)
        m['reward_bootstrap_departure_spin_cost']=jnp.asarray(-2.)
        m['reward_passing_apex_margin_cost']=jnp.asarray(-3.)
        return st,main,wrong,m
    env._events=with_departure
    s=env.reset(jnp.array(0),jnp.array(FINAL_STAGE),stagger=False)
    s=s._replace(elapsed_ticks=jnp.array(9999),stable_time_ticks=jnp.array(0))
    _,_,_,_,done,m=jax.jit(env.step)(s,jnp.zeros(14),jnp.array(FINAL_STAGE))
    assert bool(done) and float(m['failure_counts'][3])==1
    for term in (*terms,'reward_velocity_guidance'):assert float(m[term])==0
    # A physically emitted bad spin remains a cost on a failed strike; only
    # speculative positive departure credit is discarded on failure.
    assert float(m['reward_bootstrap_departure_spin_cost'])==-2.
    assert float(m['reward_passing_apex_margin_cost'])==-3.


def test_extended_final_goal_counts_1200_seconds_after_departure(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    env=copy.copy(original);env.settings=copy.deepcopy(original.settings)
    env.settings['curriculum']['durations_s'][FINAL_STAGE]=1200
    s=env.reset(jnp.array(0),jnp.array(FINAL_STAGE),stagger=False)
    assert int(s.goal_ticks)==1200000
    s=s._replace(phase=jnp.array(1),pass_started=jnp.array(True),pass_start_ticks=jnp.array(3439),handoffs=jnp.array(2140))
    reached=jax.jit(lambda elapsed:env.goal_reached(s._replace(elapsed_ticks=elapsed),FINAL_STAGE))
    assert not bool(reached(jnp.array(303439)))
    assert not bool(reached(jnp.array(1203438)))
    assert bool(reached(jnp.array(1203439)))
    # Keep the established ten-second terminal clock resolution; changing
    # duration must not rescale the actor or its privileged critic prefix.
    actor,critic=env.observe(s._replace(elapsed_ticks=jnp.array(1198439)))
    assert actor.shape==(114,) and critic.shape==(CRITIC_DIM,)
    assert float(critic[117])==pytest.approx(.5,abs=1e-6)


def test_higher_success_target_keeps_all_seven_gates_in_one_window():
    import copy
    from pathlib import Path
    from pingpong_controller.training.config import Experiment
    from pingpong_controller.tasks.two_arm_juggling.environment import empty_metrics
    from pingpong_controller.tasks.two_arm_juggling.metrics import window_statistics
    c=copy.deepcopy(Experiment.load(Path('configs/training/versions/two_arm_v1.toml')).training)
    c['curriculum']['window_updates'][FINAL_STAGE]=2;c['curriculum']['success_rate']=1.
    m={k:np.asarray(v) for k,v in empty_metrics().items()}
    m.update(episodes=np.array(500.),successes=np.array(499.),apex_count=np.array([500.,500.]),
        apex_sum=np.array([712.5,712.5]),apex_in_band=np.array([500.,500.]),
        center_count=np.array([500.,500.]),center_sum=np.array([1.,1.]))
    records=[dict(update=i,metrics=m) for i in (1,2)]
    values,complete,passed,_=window_statistics(records,FINAL_STAGE,c)
    assert complete and passed==6 and not values['gates/episode_success/passed']
    m['successes']=np.array(500.)
    values,complete,passed,_=window_statistics(records,FINAL_STAGE,c)
    assert complete and passed==7 and values['gates/episode_success/passed']


@pytest.mark.parametrize('rate',[10.,30.])
def test_natural_startup_rest_cost_reads_raw_physical_left_without_masking(rate):
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_left_command_cost
    raw=jnp.r_[jnp.ones(7)*.8,jnp.ones(7)*.3]
    f=lambda a:startup_left_command_cost(a,jnp.array(0),rate)
    assert float(f(raw))==pytest.approx(rate*.09,rel=1e-6)
    gradient=np.asarray(jax.grad(f)(raw));np.testing.assert_array_equal(gradient[:7],np.zeros(7));assert np.all(gradient[7:]>0)
    assert float(startup_left_command_cost(raw,1,10.))==0.
    assert float(startup_left_command_cost(raw,0,0.))==0.
    # Requests beyond an execution limit remain visible to the policy cost.
    assert float(f(raw.at[7:].set(2.)))==pytest.approx(4*rate)
    np.testing.assert_array_equal(raw,np.r_[np.ones(7,dtype=np.float32)*.8,np.ones(7,dtype=np.float32)*.3])


def test_idle_motion_cost_keeps_startup_preparation_and_has_no_attitude_target():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import idle_readiness_cost,waiting_racket_motion_cost,waiting_racket_pose_cost
    velocity=jnp.array([0.,0.,6.8])
    assert float(idle_readiness_cost(0,.17,velocity,6.8,'phase_motion'))==pytest.approx(.17)
    assert float(idle_readiness_cost(1,.17,velocity,6.8,'joint_prepare'))==pytest.approx(.17)
    assert float(idle_readiness_cost(1,.17,velocity,6.8,'phase_motion'))==pytest.approx(1.)
    assert float(idle_readiness_cost(1,.99,jnp.zeros(3),6.8,'phase_motion'))==0.
    assert float(idle_readiness_cost(1,.17,-velocity,6.8,'phase_motion'))==pytest.approx(1.)
    zero=jnp.zeros(3)
    moving=jnp.array([.2,0.,0.])
    assert float(waiting_racket_motion_cost(zero,zero,.3,2.))==0.
    assert float(waiting_racket_motion_cost(moving,velocity,.06,2.))==0.
    linear=float(waiting_racket_motion_cost(moving,zero,.3,2.))
    angular=float(waiting_racket_motion_cost(zero,velocity,.3,2.))
    both=float(waiting_racket_motion_cost(moving,velocity,.3,2.))
    assert 0<linear<both and 0<angular<both
    assert both==pytest.approx(float(waiting_racket_motion_cost(-moving,-velocity,.3,2.)))
    normal=jnp.array([.27,0.,.963])
    assert float(waiting_racket_pose_cost(zero,normal,normal,.3,2.))==0.
    assert float(waiting_racket_pose_cost(zero,normal,-normal,.06,2.))==0.
    wrong=float(waiting_racket_pose_cost(moving,-normal,normal,.3,2.))
    assert 0<wrong<6.
    mirror=jnp.array([-1.,1.,1.])
    assert float(waiting_racket_pose_cost(moving*mirror,-normal*mirror,normal*mirror,.3,2.))==pytest.approx(wrong)


@pytest.mark.parametrize('arm',[0,1])
def test_waiting_pose_target_centers_native_ball_contact(numeric_two_arm_environment,arm):
    from copy import deepcopy
    import mujoco as mj
    from scipy.optimize import least_squares
    from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
    from pingpong_controller.tasks.two_arm_juggling.rewards import waiting_racket_pose_cost
    cfg,model,ids,_,_=numeric_two_arm_environment
    settings=deepcopy(cfg.training)
    settings['reward']['waiting_racket_pose_cost_per_s']=.75
    env=TwoArmJuggling(model,ids,settings)
    normal=np.asarray(env.waiting_normals[arm],dtype=float)
    site_goal=np.asarray(env.waiting_sites[arm],dtype=float)
    nominal=np.asarray(env.nominal[arm],dtype=float)
    gap=settings['physics']['ball_radius']+settings['physics']['racket_half_thickness']
    ball_goal=nominal+np.array([0.,0.,gap])
    native=mj.MjData(model)
    native.qpos[ids['q']]=np.asarray(env.prepare).ravel()
    native.ctrl[ids['actuators']]=native.qpos[ids['q']]
    indices=ids['q'][7*arm:7*(arm+1)]
    site_id=int(ids['sites'][arm])
    bounds=model.jnt_range[ids['joints'][7*arm:7*(arm+1)]].T
    measured=[]
    for target in (nominal,site_goal):
        def residual(q):
            native.qpos[indices]=q
            mj.mj_forward(model,native)
            return np.r_[native.site_xpos[site_id]-target,
                         native.site_xmat[site_id].reshape(3,3)[:,2]-normal]
        fit=least_squares(residual,np.asarray(env.prepare[arm]),bounds=bounds,
                          xtol=1e-11,gtol=1e-11,ftol=1e-11,max_nfev=300)
        assert np.linalg.norm(fit.fun)<2e-6
        residual(fit.x)
        native.qpos[ids['ball_q']:ids['ball_q']+3]=ball_goal-.0001*normal
        mj.mj_forward(model,native)
        rotation=native.site_xmat[site_id].reshape(3,3)
        contacts=[np.linalg.norm((rotation.T@(contact.pos-native.site_xpos[site_id]))[:2])
                  for contact in native.contact
                  if set(contact.geom)=={ids['ball'],ids['rackets'][arm]}]
        assert contacts
        measured.append(max(contacts))
    # The old nominal-site target biases real native contacts beyond the 2 mm
    # goal. The corrected waiting target shares the outgoing ball target.
    assert measured[0]>.005 and measured[1]<1e-6
    np.testing.assert_allclose(site_goal+gap*normal,ball_goal,atol=1e-7)
    assert float(waiting_racket_pose_cost(site_goal-site_goal,normal,normal,.3,1.))==0.
    assert float(waiting_racket_pose_cost(nominal-site_goal,normal,normal,.3,1.))>.02


def test_natural_rest_changes_reward_without_changing_native_execution(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,startup_left_command_cost_per_s=0.)
    new=copy.copy(original);new.r=dict(original.r,startup_left_command_cost_per_s=10.)
    state=old.reset(jnp.array(0),jnp.array(9),stagger=False)
    action=jnp.r_[jnp.zeros(7),jnp.ones(7)*.3]
    a=jax.jit(old.step)(state,action,jnp.array(9));b=jax.jit(new.step)(state,action,jnp.array(9))
    for field in state._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
    assert float(b[3]-a[3])==pytest.approx(-.005*10*.3**2,abs=1e-6)
    assert float(b[5]['reward_startup_left_command_cost'])==pytest.approx(-.0045,abs=1e-6)
    assert float(b[5]['startup_left_motion_exposure_s'])==pytest.approx(.005,abs=1e-6)
    assert bool(jnp.any(b[0].previous_action[7:]!=0.))


def test_motion_metrics_respect_exposure_and_rehearsal_does_not_supply_gate_evidence():
    from pingpong_controller.tasks.two_arm_juggling.metrics import motion_statistics
    totals=dict(startup_left_motion_exposure_s=2.,startup_left_command_squared_s=.18,startup_left_velocity_squared_s=2.,passing_idle_motion_exposure_s=0.,passing_idle_angular_velocity_squared_s=0.,passing_waiting_motion_exposure_s=0.,passing_waiting_angular_velocity_squared_s=0.,passing_waiting_linear_velocity_squared_s=0.)
    metrics=motion_statistics(totals)
    totals['startup_ball_spin_squared_s']=200.
    totals['passing_ball_spin_squared_s']=0.
    spin_metrics=motion_statistics(totals)
    assert spin_metrics['task/startup/ball_spin_rms_rad_s']==pytest.approx(10.)
    assert 'task/passing/ball_spin_rms_rad_s' not in spin_metrics
    assert metrics['task/startup/left_command_rms']==pytest.approx(.3)
    assert metrics['task/startup/left_joint_velocity_rms_deg_s']==pytest.approx(180/np.pi)
    assert 'task/passing/idle_angular_velocity_rms_deg_s' not in metrics
    assert 'task/passing/waiting_angular_velocity_rms_deg_s' not in metrics
    assert not any('/contact_' in key for key in metrics)
    totals.update(passing_waiting_motion_exposure_s=2.,passing_waiting_angular_velocity_squared_s=2.*np.deg2rad(12.)**2,passing_waiting_linear_velocity_squared_s=2.*.03**2)
    waiting=motion_statistics(totals)
    assert waiting['task/passing/waiting_angular_velocity_rms_deg_s']==pytest.approx(12.)
    assert waiting['task/passing/waiting_linear_velocity_rms_m_s']==pytest.approx(.03)
    totals.update(passing_contact_motion_count=2.,passing_contact_horizontal_velocity_squared_sum=2.*.03**2,
                  passing_contact_angular_velocity_squared_sum=2.*np.deg2rad(8.)**2)
    contact=motion_statistics(totals)
    assert contact['task/passing/contact_horizontal_velocity_rms_m_s']==pytest.approx(.03)
    assert contact['task/passing/contact_angular_velocity_rms_deg_s']==pytest.approx(8.)
    totals.update(passing_idle_motion_exposure_s=2.,passing_idle_angular_velocity_squared_s=2.*np.deg2rad(2.)**2,
                  passing_right_angular_velocity_squared_s=2.*np.deg2rad(40.)**2,
                  passing_left_angular_velocity_squared_s=2.*np.deg2rad(30.)**2,
                  passing_right_horizontal_velocity_squared_s=2.*.2**2,
                  passing_left_horizontal_velocity_squared_s=2.*.3**2)
    whole=motion_statistics(totals)
    assert whole['task/passing/idle_angular_velocity_rms_deg_s']==pytest.approx(2.)
    assert whole['task/passing/right_angular_velocity_rms_deg_s']==pytest.approx(40.)
    assert whole['task/passing/left_angular_velocity_rms_deg_s']==pytest.approx(30.)
    assert whole['task/passing/right_horizontal_velocity_rms_m_s']==pytest.approx(.2)
    assert whole['task/passing/left_horizontal_velocity_rms_m_s']==pytest.approx(.3)
    assert not any(k.startswith('gates/') for k in metrics)
    # A rapid return followed by a motionless wait must not disappear from
    # release-relative pose measurements. Early startup has its own exposure.
    totals.update(passing_hold_exposure_s=.5,
                  passing_hold_normal_change_squared_s=.5*np.deg2rad(15.)**2,
                  passing_hold_xy_excursion_squared_s=.5*.02**2,
                  startup_early_motion_exposure_s=.2,
                  startup_early_right_xy_squared_s=.2*.04**2)
    measured=motion_statistics(totals)
    assert measured['task/passing/hold_normal_change_rms_deg']==pytest.approx(15.)
    assert measured['task/passing/hold_xy_excursion_rms_m']==pytest.approx(.02)
    assert measured['task/startup/early_right_xy_rms_m']==pytest.approx(.04)
    # Extending a quiet post-stability hold cannot dilute early startup error.
    totals['startup_left_motion_exposure_s']=2000.
    assert motion_statistics(totals)['task/startup/early_right_xy_rms_m']==pytest.approx(.04)


def test_passing_idle_motion_replacement_preserves_native_control_and_reward_accounting(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,idle_cost_mode='joint_prepare')
    new=copy.copy(original);new.r=dict(original.r,idle_cost_mode='phase_motion')
    state=old.reset(jnp.array(0),jnp.array(7),stagger=False)
    action=jnp.linspace(-.2,.2,14)
    a=jax.jit(old.step)(state,action,jnp.array(7));b=jax.jit(new.step)(state,action,jnp.array(7))
    for field in state._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
    delta=float(b[5]['reward_idle_readiness_cost']-a[5]['reward_idle_readiness_cost'])
    assert float(b[3]-a[3])==pytest.approx(delta,abs=2e-6)
    assert float(b[5]['reward_cost']-a[5]['reward_cost'])==pytest.approx(delta,abs=2e-6)


def test_compiled_startup_left_rest_loss_respects_phase_arm_and_validity():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init, normal_logprob, policy_value
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        actor_regularizer, bound_startup_mean, actor_log_std_transform,
    )

    params, batch = _mean_bound_fixture(phase=0., raw_mean=.4)
    params['log_std'] = jnp.full((2, 14), -1.)
    obs = batch.obs.at[1:, -1].set(1.).at[2:, -1].set(0.)
    valid = jnp.arange(16) < 2  # One startup, one passing, fourteen waiting lanes.
    config = dict(n_envs=4, n_steps=4, minibatch_size=16, update_epochs=1,
                  clip_range=.12, vf_coef=.05, min_log_std=-5., max_log_std=0.,
                  max_grad_norm=.5, adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-5,
                  actor_std_transform='phase', actor_startup_std_scale=.5,
                  startup_left_rest_loss_coef=.05)
    transform = actor_log_std_transform(config)
    mean, value = policy_value(params, obs, batch.critic_obs, actor_mean_transform=bound_startup_mean)
    action = mean + 3.
    batch = batch._replace(obs=obs, action=action, old_values=value, returns=value, valid=valid,
                           old_logp=normal_logprob(action, mean, transform(params['log_std'], obs)))
    update = make_update(config, actor_mean_transform=bound_startup_mean,
                         actor_log_std_transform=transform, actor_regularizer=actor_regularizer(config))
    learner = TrainState(params, adam_init(params))
    key = jax.random.PRNGKey(503)
    hyper = jnp.array([.001, 0., 8.])
    changed, _, stats = update(learner, batch, key, hyper)
    expected = .05 * (np.tanh(.4)**2 + .5**2 * np.exp(-2))
    assert float(stats['actor_regularization']) == pytest.approx(expected)
    np.testing.assert_array_equal(changed.params['pi']['out']['b'][:7], params['pi']['out']['b'][:7])
    np.testing.assert_array_equal(changed.params['log_std'][0, :7], params['log_std'][0, :7])
    np.testing.assert_array_equal(changed.params['log_std'][1], params['log_std'][1])
    assert jnp.all(changed.params['pi']['out']['b'][7:] < params['pi']['out']['b'][7:])
    assert jnp.all(changed.params['log_std'][0, 7:] < params['log_std'][0, 7:])
    for mask in (jnp.arange(16) == 1, jnp.zeros(16, dtype=bool)):
        unchanged, _, stats = update(learner, batch._replace(valid=mask), key, hyper)
        assert float(stats['actor_regularization']) == 0.
        for a, b in zip(jax.tree_util.tree_leaves(unchanged.params), jax.tree_util.tree_leaves(params)):
            np.testing.assert_array_equal(a, b)

    # The second receiver bit reflects the action order. Check a mixed row
    # where only the physical left arm's first seven entries are nonzero.
    regularizer = actor_regularizer(config)
    reversed_obs = obs[:1].at[0, -2].set(1.)
    one_mean = jnp.r_[jnp.ones(7), jnp.zeros(7)][None, :]
    assert float(regularizer(one_mean, jnp.full_like(one_mean, -1.), reversed_obs, None)) == pytest.approx(.05 * (1 + np.exp(-2)))
    waiting_regularizer=actor_regularizer(dict(config,startup_left_rest_loss_coef=0.,passing_idle_rest_loss_coef=2.))
    mean_values=jnp.ones((2,14))*.2
    phase_obs=jnp.zeros((2,114)).at[1,-1].set(1.)
    scales=jnp.full_like(mean_values,-2.)
    expected=2*(.2**2+np.exp(-4))
    assert float(waiting_regularizer(mean_values,scales,phase_obs,None))==pytest.approx(expected)
    gradient=jax.grad(lambda mu:waiting_regularizer(mu,scales,phase_obs,None))(mean_values)
    np.testing.assert_array_equal(gradient[0],0.)
    np.testing.assert_array_equal(gradient[1,:7],0.)
    assert jnp.all(gradient[1,7:]>0.)
    assert float(waiting_regularizer(mean_values,scales,phase_obs,jnp.array([True,False])))==0.


def test_passing_variance_loss_updates_only_passing_noise_and_excludes_invalid_lanes():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init,normal_logprob,policy_value
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import actor_regularizer,bound_startup_mean,actor_log_std_transform
    params,batch=_mean_bound_fixture(phase=0.,raw_mean=.4)
    params['log_std']=jnp.full((2,14),-1.)
    obs=batch.obs.at[1,-1].set(1.)
    valid=jnp.arange(16)<2
    config=dict(n_envs=4,n_steps=4,minibatch_size=16,update_epochs=1,clip_range=.12,
                vf_coef=.05,min_log_std=-5.,max_log_std=0.,max_grad_norm=.5,
                adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-5,
                actor_std_transform='phase',actor_startup_std_scale=.5,
                startup_left_rest_loss_coef=0.,passing_variance_loss_coef=.05)
    transform=actor_log_std_transform(config)
    regularizer=actor_regularizer(config)
    mean,value=policy_value(params,obs,batch.critic_obs,actor_mean_transform=bound_startup_mean)
    scales=transform(params['log_std'],obs)
    action=mean+3.
    batch=batch._replace(obs=obs,action=action,old_values=value,returns=value,valid=valid,
                         old_logp=normal_logprob(action,mean,scales))
    np.testing.assert_array_equal(jax.grad(lambda mu:regularizer(mu,scales,obs,valid))(mean),0.)
    variance_gradient=jax.grad(lambda sigma:regularizer(mean,sigma,obs,valid))(scales)
    np.testing.assert_array_equal(variance_gradient[0],0.)
    assert bool(jnp.all(variance_gradient[1]>0.))
    np.testing.assert_array_equal(variance_gradient[2:],0.)
    update=make_update(config,actor_mean_transform=bound_startup_mean,
                       actor_log_std_transform=transform,actor_regularizer=regularizer)
    learner=TrainState(params,adam_init(params));key=jax.random.PRNGKey(540)
    changed,_,stats=update(learner,batch,key,jnp.array([.001,0.,8.]))
    assert float(stats['actor_regularization'])==pytest.approx(.05*np.exp(-2))
    for section in ('pi','v'):
        for a,b in zip(jax.tree_util.tree_leaves(changed.params[section]),jax.tree_util.tree_leaves(params[section])):
            np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(changed.params['log_std'][0],params['log_std'][0])
    assert bool(jnp.all(changed.params['log_std'][1]<params['log_std'][1]))
    for mask in (jnp.arange(16)==0,jnp.zeros(16,dtype=bool)):
        unchanged,_,stats=update(learner,batch._replace(valid=mask),key,jnp.array([.001,0.,8.]))
        assert float(stats['actor_regularization'])==0.
        for a,b in zip(jax.tree_util.tree_leaves(unchanged.params),jax.tree_util.tree_leaves(params)):
            np.testing.assert_array_equal(a,b)
    assert actor_regularizer(dict(config,passing_variance_loss_coef=0.)) is None


def test_phase_actor_loss_excludes_only_startup_left_from_ppo_and_reference():
    import jax
    import jax.numpy as jnp
    from pingpong_controller.algorithms.ppo import adam_init, normal_logprob, policy_value, ppo_loss
    from pingpong_controller.algorithms.ppo_training import make_update
    from pingpong_controller.algorithms.state import TrainState
    from pingpong_controller.tasks.two_arm_juggling.interface import (
        actor_log_std_transform, actor_regularizer, anchored_actor_loss,
        bound_startup_mean, startup_actor_likelihood_mask, startup_left_rest_loss, startup_replay_observation,
    )

    params, batch = _mean_bound_fixture(phase=0., raw_mean=.4)
    params['log_std'] = jnp.full((2, 14), -1.)
    obs = batch.obs.at[1, -2].set(1.).at[2, -1].set(1.)
    valid = jnp.arange(16) < 3
    mask = startup_actor_likelihood_mask(obs)
    np.testing.assert_array_equal(mask.sum(axis=-1)[:3], [7, 7, 14])
    assert bool(jnp.all(mask[0, :7])) and bool(jnp.all(mask[1, 7:]))

    config = dict(n_envs=4, n_steps=4, minibatch_size=16, update_epochs=1,
                  clip_range=.12, vf_coef=.05, min_log_std=-5., max_log_std=0.,
                  max_grad_norm=.5, adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-5,
                  actor_std_transform='phase', actor_startup_std_scale=.5,
                  startup_left_rest_loss_coef=8., phase_policy_anchor_kl_coef=.15)
    std_transform = actor_log_std_transform(config)
    anchor = anchored_actor_loss(config, params, bound_startup_mean, std_transform)
    mean, value = policy_value(params, obs, batch.critic_obs, actor_mean_transform=bound_startup_mean)
    log_std = std_transform(params['log_std'], obs)
    perturbation = jnp.where(mask, 0., .3)
    logp = normal_logprob(mean, mean, log_std, mask)
    np.testing.assert_array_equal(normal_logprob(mean + perturbation, mean, log_std, mask), logp)
    assert float(anchor(params, mean + perturbation, log_std + perturbation, obs, valid)[0]) == 0.
    all_valid_shifts = jnp.where(valid[:, None], .1, 1.)
    loss, startup, passing, replay = anchor(params, mean + all_valid_shifts, log_std, obs, valid)
    assert float(replay) == 0.
    assert float(startup) == pytest.approx(.5 * .1**2 / (.5**2 * np.exp(-2)))
    assert float(passing) == pytest.approx(.5 * .1**2 / np.exp(-2))
    assert float(loss) == pytest.approx(.15 * float(startup + passing))
    receiving_anchor=anchored_actor_loss(dict(config,passing_anchor_scope='receiver'),params,bound_startup_mean,std_transform)
    free_idle=jnp.zeros_like(mean).at[2,7:].set(.4)
    assert float(receiving_anchor(params,mean+free_idle,log_std+free_idle,obs,valid)[0])==0.
    receiving_shift=jnp.zeros_like(mean).at[2,:7].set(.1)
    assert float(receiving_anchor(params,mean+receiving_shift,log_std,obs,valid)[2])==pytest.approx(float(passing))
    free_passing=anchored_actor_loss(dict(config,passing_anchor_kl_multiplier=0.),params,bound_startup_mean,std_transform)
    assert float(free_passing(params,mean+receiving_shift,log_std,obs,valid)[0])==0.
    assert float(free_passing(params,mean+all_valid_shifts,log_std,obs,valid)[0])==pytest.approx(.15*float(startup))
    free_startup=anchored_actor_loss(dict(config,startup_anchor_kl_multiplier=0.),params,bound_startup_mean,std_transform)
    assert float(free_startup(params,mean+all_valid_shifts,log_std,obs,valid)[0])==pytest.approx(.15*float(passing))
    startup_shift=all_valid_shifts.at[2:].set(0.)
    released_gradient=jax.grad(lambda value:free_startup(params,value,log_std,obs,valid)[0])(mean+startup_shift)
    np.testing.assert_array_equal(released_gradient[:2],0.)
    head_settings=dict(config,passing_anchor_scope='receiver',passing_idle_rest_loss_coef=2.,passing_idle_rest_head_only=True)
    head_anchor=anchored_actor_loss(head_settings,params,bound_startup_mean,std_transform)
    gradient=jax.grad(lambda p:head_anchor(p,mean,log_std,obs,valid)[0])(params)
    for layer in ('l1','l2'):
        for leaf in jax.tree_util.tree_leaves(gradient['pi'][layer]):np.testing.assert_array_equal(leaf,0.)
    np.testing.assert_array_equal(gradient['pi']['out']['b'][:7],0.)
    assert jnp.all(gradient['pi']['out']['b'][7:]>0.)
    # The idle output head can learn rest while BOTH reference KL weights
    # are released. Its direct loss must leave receiving/shared layers free.
    free_head_settings=dict(head_settings,startup_anchor_kl_multiplier=0.,passing_anchor_kl_multiplier=0.)
    free_head=anchored_actor_loss(free_head_settings,params,bound_startup_mean,std_transform)
    assert float(free_head(params,mean+all_valid_shifts,log_std,obs,valid)[0])==pytest.approx(float(free_head(params,mean,log_std,obs,valid)[0]))
    head_gradient=jax.grad(lambda p:free_head(p,mean,std_transform(p['log_std'],obs),obs,valid)[0])(params)
    for layer in ('l1','l2'):
        for leaf in jax.tree_util.tree_leaves(head_gradient['pi'][layer]):np.testing.assert_array_equal(leaf,0.)
    np.testing.assert_array_equal(head_gradient['pi']['out']['b'][:7],0.)
    assert jnp.all(head_gradient['pi']['out']['b'][7:]>0.)
    np.testing.assert_array_equal(head_gradient['log_std'][0],0.)
    np.testing.assert_array_equal(head_gradient['log_std'][1,:7],0.)
    assert jnp.all(head_gradient['log_std'][1,7:]>0.)
    independent_settings=dict(free_head_settings,phase_policy_anchor_kl_coef=0.)
    independent=anchored_actor_loss(independent_settings,None,bound_startup_mean,std_transform)
    np.testing.assert_allclose(independent(params,mean,log_std,obs,valid),
                               free_head(params,mean,log_std,obs,valid),rtol=1e-6)
    independent_gradient=jax.grad(lambda p:independent(p,mean,std_transform(p['log_std'],obs),obs,valid)[0])(params)
    for a,b in zip(jax.tree_util.tree_leaves(independent_gradient),jax.tree_util.tree_leaves(head_gradient)):
        np.testing.assert_array_equal(a,b)
    right_quarter = dict(config, actor_startup_right_std_scale=.25)
    quarter_transform = actor_log_std_transform(right_quarter)
    quarters = quarter_transform(params['log_std'], obs)
    expected_scale = jnp.where(mask & (obs[..., -1:] < .5), .25, 1.)
    np.testing.assert_allclose(jnp.exp(quarters - log_std), expected_scale, rtol=1e-6)
    quarter_anchor = anchored_actor_loss(right_quarter, params, bound_startup_mean, quarter_transform)
    np.testing.assert_allclose(quarter_anchor(params, mean + all_valid_shifts, quarters, obs, valid),
                               (loss, startup, passing, replay), rtol=1e-6)
    original = jnp.arange(114.)[None, :]
    rest = startup_replay_observation(original, jnp.zeros_like(original))
    np.testing.assert_array_equal(rest[:, :7], original[:, :7])
    np.testing.assert_array_equal(rest[:, 56:89], original[:, 56:89])
    np.testing.assert_array_equal(rest[:, 98:], original[:, 98:])
    np.testing.assert_array_equal(rest[:, 7:14], 0.)
    np.testing.assert_array_equal(rest[:, 89:98], 0.)
    replay_target = (obs[:1], mean[:1, :7] + .1, log_std[:1, :7])
    with_replay = anchored_actor_loss(dict(config, startup_reference_replay_kl_coef=.75), params,
                                    bound_startup_mean, std_transform, replay_target)
    replay_only, _, _, replay_kl = with_replay(params, mean, log_std, obs, valid)
    assert float(replay_kl) == pytest.approx(float(startup))
    assert float(replay_only) == pytest.approx(.75 * float(replay_kl))
    # Factual successful replay need not constrain outputs at unseen startup
    # states. Its own reference still supplies the independent Gaussian loss.
    independent_replay = anchored_actor_loss(dict(config,phase_policy_anchor_kl_coef=0.,
        startup_reference_replay_kl_coef=.75),params,bound_startup_mean,std_transform,replay_target)
    np.testing.assert_allclose(independent_replay(params,mean,log_std,obs,valid)[0],replay_only)
    independent_grad=jax.grad(lambda p:independent_replay(p,mean,log_std,obs,valid)[0])(params)
    assert float(jnp.linalg.norm(independent_grad['pi']['out']['b'][:7]))>0
    np.testing.assert_array_equal(independent_grad['pi']['out']['b'][7:],0.)
    drifted_obs = obs[:1].at[:, 7:14].set(.05).at[:, 35:42].set(.2)
    drifted_mean = jnp.zeros((1, 14)).at[:, 7:].set(-.15)
    def rest_cost(commands):
        return startup_left_rest_loss(commands, log_std[:1], drifted_obs, None, coefficient=3.,
                                      reference_tracking=1., position_error_scale=.5, velocity_limits=jnp.full(7, 4.))
    assert float(rest_cost(drifted_mean)) < float(rest_cost(jnp.zeros_like(drifted_mean))) < float(rest_cost(-drifted_mean))

    batch = batch._replace(obs=obs, action=mean + perturbation, old_logp=logp, old_values=value,
                           returns=value, valid=valid, advantages=jnp.ones(16))
    update = make_update(config, actor_mean_transform=bound_startup_mean,
                         actor_log_std_transform=std_transform, actor_regularizer=actor_regularizer(config),
                         actor_likelihood_mask=startup_actor_likelihood_mask, actor_reference_loss=anchor)
    _, _, stats = update(TrainState(params, adam_init(params)), batch, jax.random.PRNGKey(41),
                         jnp.array([.001, 0., 8.]))
    assert float(stats['approx_kl']) == pytest.approx(0., abs=1e-6)
    assert float(stats['startup_right_anchor_kl']) == 0.
    assert float(stats['passing_anchor_kl']) == 0.
    assert float(stats['actor_regularization']) > 0.
    weighted_batch = batch._replace(advantages=jnp.ones(16).at[2].set(3.))
    options = dict(actor_mean_transform=bound_startup_mean, actor_log_std_transform=std_transform,
                   actor_likelihood_mask=startup_actor_likelihood_mask, masked_policy_loss_fraction=.5)
    _, weighted_stats = ppo_loss(params, weighted_batch, .12, .05, 0., **options)
    assert float(weighted_stats['policy_loss']) == pytest.approx(-2.)
    assert float(weighted_stats['masked_policy_sample_fraction']) == pytest.approx(2. / 3.)
    dynamic_options={k:v for k,v in options.items() if k!='masked_policy_loss_fraction'}
    dynamic_loss=jax.jit(lambda fraction:ppo_loss(params,weighted_batch,.12,.05,0.,
        masked_policy_loss_fraction=fraction,**dynamic_options)[1]['policy_loss'])
    # The same compiled learner must change phase allocation immediately,
    # including a zero allocation selecting ordinary valid-sample averaging.
    for fraction,expected in ((.99,-1.02),(.75,-1.5),(.5,-2.),(.25,-2.5),(0.,-5./3.)):
        assert float(dynamic_loss(jnp.asarray(fraction)))==pytest.approx(expected,rel=1e-6)
    later_only = weighted_batch._replace(valid=jnp.arange(16)==2)
    _, later_stats = ppo_loss(params, later_only, .12, .05, 0., **options)
    assert float(later_stats['policy_loss']) == pytest.approx(-3.)
    dynamic_later=jax.jit(lambda fraction:ppo_loss(params,later_only,.12,.05,0.,
        masked_policy_loss_fraction=fraction,**dynamic_options)[1]['policy_loss'])
    assert float(dynamic_later(jnp.asarray(.99)))==pytest.approx(-3.)
    # Verify the shared updater consumes the runtime weight rather than
    # capturing the startup-only pilot value from static configuration.
    dynamic_update=make_update(dict(config,startup_policy_loss_fraction=.99),
        actor_mean_transform=bound_startup_mean,actor_log_std_transform=std_transform,
        actor_likelihood_mask=startup_actor_likelihood_mask)
    initial_learner=TrainState(params,adam_init(params))
    for fraction,expected in ((.99,-1.02),(.75,-1.5),(.25,-2.5)):
        _,_,diagnostics=dynamic_update(initial_learner,weighted_batch,jax.random.PRNGKey(42),
            jnp.array([0.,0.,8.,1.,fraction]))
        assert float(diagnostics['policy_loss'])==pytest.approx(expected,rel=1e-6)


def test_motion_cost_distinguishes_outward_tilt_and_preparation_drift():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import (
        outward_tilt_cost, startup_left_motion_cost,
    )

    degrees = jnp.deg2rad(15.)
    inward = jnp.array([jnp.sin(degrees), 0., jnp.cos(degrees)])
    outward = inward * jnp.array([-1., 1., 1.])
    assert float(outward_tilt_cost(inward, 0, .2, 10.)) == 0.
    assert float(outward_tilt_cost(outward, 0, .06, 10.)) == 0.
    assert 0 < float(outward_tilt_cost(outward, 0, .11, 10.)) < float(outward_tilt_cost(outward, 0, .2, 10.))
    assert float(outward_tilt_cost(outward, 0, .2, 10.)) == pytest.approx(
        float(outward_tilt_cost(inward, 1, .2, 10.))
    )
    stopped = jnp.zeros(7)
    assert float(startup_left_motion_cost(jnp.array([.004, 0., 0.]), stopped, 4.)) == 0.
    base = float(startup_left_motion_cost(jnp.array([.05, 0., 0.]), stopped, 4.))
    assert base > 0
    assert float(startup_left_motion_cost(jnp.array([.07, 0., 0.]), stopped, 4.)) > base
    assert float(startup_left_motion_cost(jnp.array([.05, 0., 0.]), jnp.ones(7)*.2, 4.)) > base


def test_passing_impact_hold_penalizes_a_stopped_reset_without_a_fixed_tilt_target():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_impact_hold_cost
    settings=dict(passing_impact_hold_cost_per_s=1.,passing_impact_hold_normal_deadband_deg=2.,
                  passing_impact_hold_normal_scale_deg=10.,passing_impact_hold_xy_deadband_m=.005,
                  passing_impact_hold_xy_scale_m=.02)
    site=jnp.array([-.2,-.5,1.025]);normal=lambda degrees:jnp.array([jnp.sin(jnp.deg2rad(degrees)),0.,jnp.cos(jnp.deg2rad(degrees))])
    for tilt in (5.,17.,20.,30.):
        n=normal(tilt)
        assert float(passing_impact_hold_cost(site,n,site,n,True,settings))==0.
        assert float(passing_impact_hold_cost(site+jnp.array([0.,0.,.15]),n,site,n,True,settings))==0.
    hit=normal(20.)
    # This remains a cost even when the paddle has stopped upright: a speed
    # penalty alone would assign zero after the unwanted reset is finished.
    upright=float(passing_impact_hold_cost(site,normal(0.),site,hit,True,settings))
    assert upright>1.
    assert float(passing_impact_hold_cost(site,normal(10.),site,hit,True,settings))<upright
    offset=jnp.array([.03,0.,0.]);shift=jnp.array([.4,-.7,.1])
    moved=passing_impact_hold_cost(site+offset,hit,site,hit,True,settings)
    assert float(moved)>0.
    assert float(passing_impact_hold_cost(site+offset+shift,hit,site+shift,hit,True,settings))==pytest.approx(float(moved),rel=1e-5)
    assert float(passing_impact_hold_cost(site,normal(0.),site,hit,False,settings))==0.
    gradient=jax.grad(lambda p,n:passing_impact_hold_cost(p,n,site,hit,True,settings),argnums=(0,1))(site,hit)
    for value in gradient:np.testing.assert_array_equal(value,0.)


def test_stability_can_start_at_first_real_departure_without_a_reset_reward():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_stability_active
    for phase in (0,1):
        for handoffs in (0,1,2):
            for flight_id in (0,1,3):
                assert bool(passing_stability_active(jnp.asarray(phase),jnp.asarray(handoffs),jnp.asarray(flight_id),0))==(phase==1 and flight_id>0)
                assert bool(passing_stability_active(jnp.asarray(phase),jnp.asarray(handoffs),jnp.asarray(flight_id)))==(phase==1 and handoffs>=2)


@pytest.mark.parametrize('linear_tail_handoffs',[0,8])
def test_bootstrap_cycle_shaping_scope_preserves_waiting_costs_dynamics_and_motion_statistics(
        numeric_two_arm_environment,linear_tail_handoffs):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    from pingpong_controller.tasks.two_arm_juggling.rewards import bootstrap_cycle_motion_eligible
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,passing_stability_start_handoffs=0,
        passing_cycle_stability_cost_per_s=32.,passing_cycle_stability_shape='quadratic',
        passing_cycle_angular_multiplier=8.,bootstrap_cycle_stability_start_handoffs=2 if linear_tail_handoffs else 0,
        passing_impact_hold_cost_per_s=12.,waiting_racket_motion_cost_per_s=8.,
        passing_reference_hold_cost_per_s=8.,passing_outward_tilt_cost_per_s=5.)
    # This fixture's historical bridge ends at two handoffs. Use the actual
    # timed bridge goal so the handoff=2 case remains active for comparison.
    old.settings=copy.deepcopy(original.settings)
    old.settings['curriculum']['durations_s'][BRIDGE_STAGE]=5.
    new=copy.copy(old);new.r=dict(old.r,bootstrap_cycle_stability_start_handoffs=2,
        bootstrap_cycle_linear_tail_handoffs=linear_tail_handoffs)
    pair=jax.jit(lambda s,a,stage:(old.step(s,a,stage),new.step(s,a,stage)))
    for stage_index in (7,BRIDGE_STAGE,BRIDGE_STAGE+1,BRIDGE_STAGE+2):
        stage=jnp.asarray(stage_index)
        initial=original.reset(jnp.asarray(0),stage,stagger=False)
        ball=original.nominal[0]+jnp.array([.154,0.,.37])
        data=mjx.forward(original.model,initial.data.replace(qpos=initial.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
            qvel=jnp.zeros_like(initial.data.qvel).at[original.ball_dq:original.ball_dq+3].set(jnp.array([.77,0.,.75]))))
        for handoffs in ((0,2,7,8) if linear_tail_handoffs else (0,1,2)):
            angle=jnp.deg2rad(20.)
            state=initial._replace(data=data,phase=jnp.asarray(1),next_arm=jnp.asarray(1),
                flight_active=jnp.asarray(True),flight_sender=jnp.asarray(0),flight_receiver=jnp.asarray(1),
                flight_phase=jnp.asarray(1),flight_ticks=jnp.asarray(200),flight_height=jnp.asarray(1.425),
                flight_ecc=jnp.asarray(0.),flight_kernel=original.kernel(stage),elapsed_ticks=jnp.asarray(2000),
                last_hit_ticks=jnp.asarray(1800),pass_start_ticks=jnp.asarray(1000),pass_started=jnp.asarray(True),
                launched=jnp.asarray(True),handoffs=jnp.asarray(handoffs),flight_id=jnp.asarray(2),contact=jnp.zeros(2,bool),
                apex_seen=jnp.asarray(False),flight_release_normal=jnp.array([jnp.sin(angle),0.,jnp.cos(angle)]),
                flight_release_site=original.nominal[0]+jnp.array([.02,0.,0.]),
                delay_ring=initial.delay_ring+jnp.array([[.02]*7,[-.02]*7]))
            a,b=pair(state,jnp.linspace(-.2,.2,14),stage)
            assert not bool(a[4]) and not bool(b[4]),(stage_index,handoffs,np.asarray(a[5]['failure_counts']))
            deferred=stage_index!=7 and handoffs<2
            assert bool(bootstrap_cycle_motion_eligible(state,stage,new.r))!=deferred
            old_cost=float(a[5]['reward_passing_cycle_stability_cost'])
            new_cost=float(b[5]['reward_passing_cycle_stability_cost'])
            softened=stage_index>BRIDGE_STAGE and 2<=handoffs<linear_tail_handoffs
            if deferred:
                assert new_cost==0.
                assert old_cost<=0.
                assert (old_cost==0.)==bool(linear_tail_handoffs)
            elif softened:
                assert old_cost<new_cost<0.
            else:
                assert old_cost==new_cost<0.
                np.testing.assert_array_equal(a[3],b[3])
            changed={'reward_passing_cycle_stability_cost','reward_passing_cycle_xy_cost',
                     'reward_passing_cycle_angular_cost','reward_cost'}
            for key in a[5]:
                if key not in changed:np.testing.assert_array_equal(a[5][key],b[5][key])
            difference=float(b[5]['reward_passing_cycle_stability_cost']-a[5]['reward_passing_cycle_stability_cost'])
            assert float(b[3]-a[3])==pytest.approx(difference,abs=2e-5)
            for field in state._fields:
                if field=='episode_return':continue
                for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                    np.testing.assert_array_equal(x,y)
            for i in (1,2,4):np.testing.assert_array_equal(a[i],b[i])
            # Sending-side reset/flip and settled waiting still cost reward.
            assert float(b[5]['reward_passing_impact_hold_cost'])<0.
            assert float(b[5]['reward_passing_reference_hold_cost'])<0.
            assert float(b[5]['passing_hold_exposure_s'])>0.


def test_first_departure_stability_changes_only_reward_in_native_control(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,passing_stability_start_handoffs=2,
        passing_cycle_stability_cost_per_s=4.,passing_cycle_stability_shape='quadratic',
        passing_cycle_stability_baseline_per_s=39.,passing_receiver_normal_hold_cost_per_s=8.)
    new=copy.copy(original);new.r=dict(old.r,passing_stability_start_handoffs=0)
    old.waiting_normals=new.waiting_normals=jnp.tile(jnp.array([0.,0.,1.]),(2,1))
    pair=jax.jit(lambda s,a,stage:(old.step(s,a,stage),new.step(s,a,stage)))
    for phase in (0,1):
        stage=jnp.asarray(11 if phase else 9);state=original.reset(jnp.asarray(0),stage,stagger=False)
        ball=original.nominal[0]+jnp.array([.154 if phase else 0.,0.,.37])
        data=mjx.forward(original.model,state.data.replace(qpos=state.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
            qvel=jnp.zeros_like(state.data.qvel).at[original.ball_dq:original.ball_dq+3].set(jnp.array([.77 if phase else 0.,0.,.75]))))
        angle=jnp.deg2rad(20.)
        state=state._replace(data=data,phase=jnp.asarray(phase),next_arm=jnp.asarray(1 if phase else 0),
            flight_active=jnp.asarray(True),flight_sender=jnp.asarray(0),flight_receiver=jnp.asarray(1 if phase else 0),
            flight_phase=jnp.asarray(phase),flight_ticks=jnp.asarray(200),flight_height=jnp.asarray(1.425),
            flight_ecc=jnp.asarray(0.),flight_kernel=original.kernel(stage),elapsed_ticks=jnp.asarray(2000),
            last_hit_ticks=jnp.asarray(1800),pass_start_ticks=jnp.asarray(1000),pass_started=jnp.asarray(bool(phase)),
            launched=jnp.asarray(True),handoffs=jnp.asarray(0),flight_id=jnp.asarray(1),contact=jnp.zeros(2,bool),apex_seen=jnp.asarray(False),
            flight_release_normal=jnp.array([jnp.sin(angle),0.,jnp.cos(angle)]))
        state=state._replace(delay_ring=state.delay_ring+jnp.array([[.02]*7,[-.02]*7]));action=jnp.linspace(-.2,.2,14)
        a,b=pair(state,action,stage);assert not bool(a[4]) and not bool(b[4])
        for field in state._fields:
            if field=='episode_return':continue
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):np.testing.assert_allclose(x,y,atol=1e-6,rtol=1e-6)
        for i in (1,2,4):np.testing.assert_allclose(a[i],b[i],atol=1e-6,rtol=1e-6)
        keys=('reward_passing_cycle_stability_cost','reward_passing_receiver_normal_hold_cost','reward_passing_cycle_baseline')
        difference=sum(float(b[5][k]-a[5][k]) for k in keys)
        assert float(b[3]-a[3])==pytest.approx(difference,abs=2e-6)
        if phase:
            # Motion costs start on the first release. Mirroring the receiver
            # to a vertical first serve is deferred through its first round trip.
            assert float(b[5][keys[0]])<0 and float(b[5][keys[1]])==0
            assert float(b[5][keys[2]])==pytest.approx(39*original.dt,abs=1e-6)
        else:assert all(float(b[5][k])==0 for k in keys)
        reset_only=pair(state._replace(flight_id=jnp.asarray(0)),action,stage)[1]
        assert all(float(reset_only[5][k])==0 for k in keys)
        dropped=mjx.forward(original.model,data.replace(qpos=data.qpos.at[original.ball_q+2].set(.7)))
        failed=pair(state._replace(data=dropped),action,stage)[1];assert bool(failed[4])
        assert float(failed[5][keys[2]])==0
        if phase:assert float(failed[5][keys[1]])==0


def test_vertical_bootstrap_does_not_force_unequal_impulses_to_mirrored_normals():
    from types import SimpleNamespace
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import receiver_normal_hold_eligible,passing_receiver_normal_hold_cost
    settings=dict(passing_receiver_normal_hold_cost_per_s=8.,passing_impact_hold_normal_deadband_deg=2.,
                  passing_impact_hold_normal_scale_deg=10.)
    # Even a frictionless counterexample needs different first/return angles:
    # zero lateral speed -> +u, then +u -> -u. The latter changes twice as much.
    vertical=jnp.array([0.,0.,-2.6]);right_out=jnp.array([.78,0.,2.6])
    left_in=jnp.array([.78,0.,-2.6]);left_out=jnp.array([-.78,0.,2.6])
    first=right_out-vertical;first/=jnp.linalg.norm(first)
    return_normal=left_out-left_in;return_normal/=jnp.linalg.norm(return_normal)
    assert float(passing_receiver_normal_hold_cost(return_normal,first,True,settings))>0
    state=SimpleNamespace(handoffs=jnp.array(0),flight_active=jnp.array(True),
        flight_phase=jnp.array(1),contact=jnp.zeros(2,bool))
    for stage in (10,11,12):
        for count in (0,1,2,3):
            state.handoffs=jnp.array(count)
            enabled=receiver_normal_hold_eligible(state,jnp.array(stage),jnp.array(True))
            assert bool(enabled)==(count>=2)
            if count<2:assert float(passing_receiver_normal_hold_cost(return_normal,first,enabled,settings))==0
    # Transverse incoming practice already has the steady reversal geometry.
    state.handoffs=jnp.array(0)
    assert bool(receiver_normal_hold_eligible(state,jnp.array(7),jnp.array(True)))
    later_sender=return_normal*jnp.array([-1.,1.,1.])
    assert float(passing_receiver_normal_hold_cost(return_normal,later_sender,True,settings))==0
    state.handoffs=jnp.array(2)
    for changes in ({'flight_active':jnp.array(False)},{'flight_phase':jnp.array(0)},{'contact':jnp.array([True,False])}):
        changed=SimpleNamespace(**dict(vars(state),**changes))
        assert not bool(receiver_normal_hold_eligible(changed,jnp.array(11),jnp.array(True)))
    assert not bool(receiver_normal_hold_eligible(state,jnp.array(11),jnp.array(False)))


def test_receiver_normal_hold_uses_actual_departure_without_a_fixed_passing_angle():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_receiver_normal_hold_cost
    settings=dict(passing_receiver_normal_hold_cost_per_s=8.,passing_impact_hold_normal_deadband_deg=2.,
                  passing_impact_hold_normal_scale_deg=10.)
    mirror=jnp.array([-1.,1.,1.]);up=jnp.array([0.,0.,1.])
    def normal(degrees):
        a=jnp.deg2rad(degrees);return jnp.array([jnp.sin(a),0.,jnp.cos(a)])
    cost=lambda receiver,departure,valid=True:passing_receiver_normal_hold_cost(receiver,departure,valid,settings)
    for degrees in (-20.,0.,17.,30.):
        source=normal(degrees);target=source*mirror
        assert float(cost(target,source))==0.
        np.testing.assert_array_equal(jax.grad(lambda n:cost(n,source))(target),0.)
    assert float(cost(up,normal(20.)))>0.
    assert float(cost(normal(-10.),normal(20.)))<float(cost(up,normal(20.)))
    assert float(cost(up,normal(20.),False))==0.
    assert float(cost(normal(-5.),normal(20.)))==pytest.approx(float(cost(normal(5.),normal(-20.))),rel=1e-6)
    # The reward center follows a real changed departure, rather than retaining
    # the previous normal or a nominal angle from a configuration or teacher.
    assert float(cost(normal(-20.),normal(20.)))==0.
    assert float(cost(normal(-20.),normal(30.)))>0.


def test_receiver_normal_hold_preserves_native_execution_and_stage_scope(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,passing_receiver_normal_hold_cost_per_s=0.,
        passing_cycle_stability_cost_per_s=32.,passing_cycle_stability_shape='quadratic',passing_cycle_angular_multiplier=1.)
    new=copy.copy(original);new.r=dict(old.r,passing_receiver_normal_hold_cost_per_s=8.,passing_cycle_angular_multiplier=8.)
    pair=jax.jit(lambda s,a,stage:(old.step(s,a,stage),new.step(s,a,stage)))
    for phase in (0,1):
        stage=jnp.asarray(11 if phase else 9)
        state=original.reset(jnp.asarray(0),stage,stagger=False)
        ball=original.nominal[0]+jnp.array([.154 if phase else 0.,0.,.37])
        data=mjx.forward(original.model,state.data.replace(
            qpos=state.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
            qvel=jnp.zeros_like(state.data.qvel).at[original.dqids[-1]].set(.7)
                .at[original.ball_dq:original.ball_dq+3].set(jnp.array([.77 if phase else 0.,0.,.75]))))
        a=jnp.deg2rad(20.);source=jnp.array([jnp.sin(a),0.,jnp.cos(a)])
        state=state._replace(data=data,phase=jnp.asarray(phase),next_arm=jnp.asarray(1 if phase else 0),
            flight_active=jnp.asarray(True),flight_sender=jnp.asarray(0),flight_receiver=jnp.asarray(1 if phase else 0),
            flight_phase=jnp.asarray(phase),flight_ticks=jnp.asarray(200),flight_height=jnp.asarray(1.425),
            flight_ecc=jnp.asarray(0.),flight_kernel=original.kernel(stage),elapsed_ticks=jnp.asarray(2000),
            last_hit_ticks=jnp.asarray(1800),pass_start_ticks=jnp.asarray(1000),pass_started=jnp.asarray(bool(phase)),
            launched=jnp.asarray(True),handoffs=jnp.asarray(2),contact=jnp.zeros(2,bool),apex_seen=jnp.asarray(False),
            flight_release_normal=source)
        action=jnp.linspace(-.2,.2,14);old_step,new_step=pair(state,action,stage)
        assert not bool(old_step[4]) and not bool(new_step[4])
        for field in state._fields:
            if field=='episode_return':continue
            for x,y in zip(jax.tree_util.tree_leaves(getattr(old_step[0],field)),jax.tree_util.tree_leaves(getattr(new_step[0],field))):
                np.testing.assert_allclose(x,y,atol=1e-6,rtol=1e-6)
        for i in (1,2,4):np.testing.assert_allclose(old_step[i],new_step[i],atol=1e-6,rtol=1e-6)
        metric='reward_passing_receiver_normal_hold_cost';extra=float(new_step[5][metric])
        xy='reward_passing_cycle_xy_cost';angular='reward_passing_cycle_angular_cost'
        np.testing.assert_allclose(old_step[5][xy],new_step[5][xy],atol=1e-7)
        np.testing.assert_allclose(new_step[5][angular],8*old_step[5][angular],atol=1e-7)
        for result in (old_step,new_step):
            assert float(result[5]['reward_passing_cycle_stability_cost'])==pytest.approx(
                float(result[5][xy]+result[5][angular]),abs=1e-7)
        delta=extra+float(new_step[5][angular]-old_step[5][angular])
        assert float(new_step[3]-old_step[3])==pytest.approx(delta,abs=2e-6)
        if phase:assert extra<0.
        else:assert extra==0.
        for replacement in ({'handoffs':jnp.asarray(1)},{'flight_active':jnp.asarray(False)},{'flight_phase':jnp.asarray(0)}):
            assert float(pair(state._replace(**replacement),action,stage)[1][5][metric])==0.
        dropped=mjx.forward(original.model,data.replace(qpos=data.qpos.at[original.ball_q+2].set(.7)))
        failed=pair(state._replace(data=dropped),action,stage)[1]
        assert bool(failed[4])
        if phase:assert float(failed[5][metric])<0.
        else:assert float(failed[5][metric])==0.


def test_quadratic_cycle_motion_prices_fast_resets_without_any_attitude_target():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import cycle_stability_cost
    up=jnp.array([0.,0.,1.]);zero=jnp.zeros(3)
    def cost(v,w,n):
        return cycle_stability_cost(v,w,n,up,4.,orientation_weight=0.,quadratic=True)
    for degrees in (-30.,0.,17.,35.):
        n=jnp.array([jnp.sin(jnp.deg2rad(degrees)),0.,jnp.cos(jnp.deg2rad(degrees))])
        assert float(cost(up*.8,zero,n))==0.
        np.testing.assert_array_equal(jax.grad(lambda a:cost(up*.8,zero,a))(n),0.)
    # The same angular excursion compressed in time must cost more. A fixed
    # pose, including an arbitrary passing tilt, has no angular penalty.
    angle=jnp.deg2rad(20.)
    angular=lambda t:t*cost(zero,up*(angle/t),up)
    lateral=lambda t:t*cost(jnp.array([.03/t,0.,0.]),zero,up)
    assert float(angular(.1))>float(angular(.2))>float(angular(.4))>0.
    assert float(lateral(.1))>float(lateral(.2))>float(lateral(.4))>0.
    assert float(cost(zero,up*100.,up))>float(cost(zero,up*10.,up))


def test_quadratic_passing_reward_preserves_execution_and_startup(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,passing_cycle_stability_cost_per_s=2.,
        passing_cycle_stability_shape='linear_tail',passing_cycle_stability_baseline_per_s=0.)
    new=copy.copy(original);new.r=dict(old.r,passing_cycle_stability_cost_per_s=4.,
        passing_cycle_stability_shape='quadratic',passing_cycle_stability_baseline_per_s=21.)
    old.waiting_normals=new.waiting_normals=jnp.tile(jnp.array([0.,0.,1.]),(2,1))
    pair=jax.jit(lambda s,a,stage:(old.step(s,a,stage),new.step(s,a,stage)))
    for phase in (0,1):
        stage=jnp.asarray(11 if phase else 9)
        state=original.reset(jnp.asarray(0),stage,stagger=False)
        ball=original.nominal[0]+jnp.array([.154 if phase else 0.,0.,.37])
        data=mjx.forward(original.model,state.data.replace(
            qpos=state.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
            qvel=jnp.zeros_like(state.data.qvel).at[original.ball_dq:original.ball_dq+3].set(jnp.array([.77 if phase else 0.,0.,.75]))))
        state=state._replace(data=data,phase=jnp.asarray(phase),next_arm=jnp.asarray(1 if phase else 0),
            flight_active=jnp.asarray(True),flight_sender=jnp.asarray(0),flight_receiver=jnp.asarray(1 if phase else 0),
            flight_phase=jnp.asarray(phase),flight_ticks=jnp.asarray(200),flight_height=jnp.asarray(1.425),
            flight_ecc=jnp.asarray(0.),flight_kernel=original.kernel(stage),elapsed_ticks=jnp.asarray(2000),
            last_hit_ticks=jnp.asarray(1800),pass_start_ticks=jnp.asarray(1000),pass_started=jnp.asarray(bool(phase)),
            launched=jnp.asarray(True),handoffs=jnp.asarray(2),contact=jnp.zeros(2,bool),apex_seen=jnp.asarray(False))
        # A queued offset creates actual motion within one delayed-control
        # step; both environments receive exactly the same queue and action.
        state=state._replace(delay_ring=state.delay_ring+jnp.array([[.02]*7,[-.02]*7]))
        action=jnp.linspace(-.2,.2,14)
        a,b=pair(state,action,stage)
        assert not bool(a[4]) and not bool(b[4])
        for field in state._fields:
            if field=='episode_return':continue
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_allclose(x,y,atol=1e-6,rtol=1e-6)
        for i in (1,2,4):np.testing.assert_allclose(a[i],b[i],atol=1e-6,rtol=1e-6)
        old_cost=float(a[5]['reward_passing_cycle_stability_cost'])
        new_cost=float(b[5]['reward_passing_cycle_stability_cost'])
        baseline=float(b[5]['reward_passing_cycle_baseline'])
        assert float(b[3]-a[3])==pytest.approx(new_cost-old_cost+baseline,abs=2e-6)
        if phase:
            assert new_cost<old_cost<0.
            assert baseline==pytest.approx(21.*original.dt,abs=1e-6)
        else:assert new_cost==old_cost==baseline==0.
        first=pair(state._replace(handoffs=jnp.asarray(1)),action,stage)[1]
        assert float(first[5]['reward_passing_cycle_stability_cost'])==0.
        assert float(first[5]['reward_passing_cycle_baseline'])==0.
        for replacement in ({'flight_active':jnp.asarray(False)},{'flight_phase':jnp.asarray(0)}):
            assert float(pair(state._replace(**replacement),action,stage)[1][5]['reward_passing_cycle_baseline'])==0.
        dropped=mjx.forward(original.model,data.replace(qpos=data.qpos.at[original.ball_q+2].set(.7)))
        failed=pair(state._replace(data=dropped),action,stage)[1]
        assert bool(failed[4]) and float(failed[5]['reward_passing_cycle_baseline'])==0.
        if phase:assert float(failed[5]['reward_passing_cycle_stability_cost'])<0.


def test_startup_reference_xy_reward_preserves_execution_and_early_late_scope(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,startup_reference_xy_cost_multiplier=0.,
                                    startup_xy_anchor_per_s=20.,startup_xy_anchor_late_per_s=2.)
    new=copy.copy(original);new.r=dict(old.r,startup_reference_xy_cost_multiplier=1.)
    stage=jnp.asarray(9)
    initial=original.reset(jnp.asarray(0),stage,stagger=False)
    site=initial.data.site_xpos[original.sites[0]]
    axes=initial.data.xaxis[original.jids[:7]]
    lever=site-initial.data.xanchor[original.jids[:7]]
    joint=int(jnp.argmax(jnp.linalg.norm(jnp.cross(axes,lever)[:,:2],axis=1)))
    initial=initial._replace(qref=initial.qref.at[0,joint].add(.03))
    pair=jax.jit(lambda state,action,course:(old.step(state,action,course),new.step(state,action,course)))
    action=jnp.zeros(14)
    a,b=pair(initial,action,stage)
    assert not bool(a[4]) and not bool(b[4]) and not bool(b[0].launched)
    for field in initial._fields:
        if field=='episode_return':continue
        for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
            np.testing.assert_allclose(x,y,atol=1e-6,rtol=1e-6)
    for index in (1,2,4):np.testing.assert_allclose(a[index],b[index],atol=1e-6,rtol=1e-6)
    charge=float(b[5]['reward_startup_reference_xy_cost'])
    assert charge<-.0001 and float(b[3]-a[3])==pytest.approx(charge,abs=2e-6)
    corrected=pair(initial,action.at[joint].set(-.5),stage)[1]
    assert float(corrected[5]['reward_startup_reference_xy_cost'])>charge
    # A queued reference can improve before the fixed output delay moves it.
    np.testing.assert_allclose(corrected[0].data.qpos,b[0].data.qpos,atol=1e-7,rtol=0.)
    # Early release cannot escape the charge during the first free flight.
    normal=initial.data.site_xmat[original.sites[0],:,2]
    ball=site+normal*(original.p['ball_radius']+original.p['racket_half_thickness']+.0001)
    data=mjx.forward(original.model,initial.data.replace(
        qpos=initial.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
        qvel=jnp.zeros_like(initial.data.qvel).at[original.ball_dq:original.ball_dq+3].set(3.*normal)))
    released=pair(initial._replace(data=data,contact=jnp.array([True,False])),action,stage)[1]
    assert bool(released[0].launched) and not bool(released[4])
    release_charge=float(released[5]['reward_startup_reference_xy_cost'])
    assert release_charge==pytest.approx(charge,rel=2e-5,abs=2e-7)
    assert float(pair(released[0],action,stage)[1][5]['reward_startup_reference_xy_cost'])==pytest.approx(charge,rel=2e-5,abs=2e-7)
    # An ongoing third flight follows two completed returns and retains the
    # early rate. After three returns the same target gets the small late rate.
    for flight,ratio in ((3,1.),(4,.1)):
        state=released[0]._replace(flight_id=jnp.asarray(flight,dtype=initial.flight_id.dtype),
            flight_active=jnp.asarray(True),apex_seen=jnp.asarray(True))
        result=pair(state,action,stage)[1]
        assert float(result[5]['reward_startup_reference_xy_cost'])==pytest.approx(charge*ratio,rel=2e-5,abs=2e-7)
    # Self-air preparation must receive the same phase-zero reference charge.
    # Excluding synthetic delivery here silently disabled the configured
    # reward for the entire self-air course. Passing always remains free.
    ball=original.nominal[0]+jnp.array([0.,0.,.3])
    data=mjx.forward(original.model,initial.data.replace(
        qpos=initial.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
        qvel=jnp.zeros_like(initial.data.qvel)))
    for course,phase,launched in ((8,0,False),(8,0,True),(9,0,False),
                                  (11,0,False),(12,0,False),
                                  (11,1,False),(11,1,True)):
        state=initial._replace(data=data,phase=jnp.asarray(phase,dtype=initial.phase.dtype),launched=jnp.asarray(launched),
            stage=jnp.asarray(course,dtype=initial.stage.dtype),goal_ticks=jnp.asarray(300000,dtype=initial.goal_ticks.dtype),
            flight_active=jnp.asarray(False),contact=jnp.zeros(2,bool))
        x,y=pair(state,action,jnp.asarray(course))
        expected=charge if phase==0 else 0.
        assert float(y[5]['reward_startup_reference_xy_cost'])==pytest.approx(expected,rel=2e-5,abs=2e-7)
        assert float(y[3]-x[3])==pytest.approx(expected,abs=2e-6)
        for field in state._fields:
            if field=='episode_return':continue
            for a,b in zip(jax.tree_util.tree_leaves(getattr(x[0],field)),jax.tree_util.tree_leaves(getattr(y[0],field))):
                np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-6)




def test_reference_height_cost_leaves_normal_strokes_free_and_ends_at_passing():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_reference_height_cost
    cost=lambda height,phase:startup_reference_height_cost(height,1.025,phase,20.,.1,.04)
    # The retained accurate self-bounce model uses references up to about
    # 1.123 m; those strokes must remain free, unlike a raised 1.30 m target.
    for height in (.95,1.025,1.05,1.123):
        assert float(cost(height,0))==0.
        assert float(jax.grad(lambda h:cost(h,0))(jnp.asarray(height)))==0.
    assert float(cost(1.3,0))>200.
    assert float(jax.grad(lambda h:cost(h,0))(jnp.asarray(1.25)))>0.
    assert float(cost(1.2,0))<float(cost(1.25,0))<float(cost(1.3,0))
    for height in (1.025,1.2,1.3):
        assert float(cost(height,1))==0.


def test_prelaunch_preparation_rewards_preserve_control_and_other_phases(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,startup_lift_progress_gain=16.,
        startup_lift_progress_mode='impulse',startup_reference_z_cost_per_s=20.,
        startup_reference_z_deadband_m=.1,startup_reference_z_scale_m=.04,
        startup_preparation_fraction=0.,startup_prelaunch_reference_z_cost_per_s=0.,
        startup_prelaunch_request_cost_per_s=0.)
    new=copy.copy(original);new.r=dict(old.r,startup_preparation_fraction=.5,
        startup_preparation_depth_m=.04,startup_prelaunch_reference_z_cost_per_s=5.,
        startup_prelaunch_request_cost_per_s=20.,startup_prelaunch_request_scale_m_s=.25)
    initial=original.reset(jnp.array(0),jnp.array(9),stagger=False)
    site=initial.data.site_xpos[original.sites[0]]
    row=jnp.cross(initial.data.xaxis[original.jids[:7]],site-initial.data.xanchor[original.jids[:7]])[:,2]
    joint=int(jnp.argmax(jnp.abs(row)));sign=float(jnp.sign(row[joint]))
    pair=jax.jit(lambda s,stage,action:(old.step(s,action,stage),new.step(s,action,stage)))
    cases=((9,0,False,-1),(9,0,False,1),(9,0,True,1),(8,0,False,1),(11,1,True,1))
    for course,phase,launched,direction in cases:
        st=original.reset(jnp.array(0),jnp.array(course),stagger=False)
        st=st._replace(phase=jnp.asarray(phase,dtype=st.phase.dtype),launched=jnp.array(launched),
            contact=jnp.array([course==9 and not launched,False]),
            qref=st.qref.at[0,joint].add(direction*sign*.04))
        action=jnp.zeros(14).at[joint].set(direction*sign*.2)
        a,b=pair(st,jnp.array(course),action)
        for field in st._fields:
            if field in ('episode_return','startup_lift_peak','startup_preparation_peak'):continue
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-6)
        np.testing.assert_allclose(a[1],b[1],atol=1e-7,rtol=1e-6)
        np.testing.assert_array_equal(a[4],b[4])
        preparation=float(b[5]['reward_startup_preparation'])
        charge=float(b[5]['reward_startup_reference_z_cost']-a[5]['reward_startup_reference_z_cost'])
        request_charge=float(b[5]['reward_startup_prelaunch_request_cost'])
        if course==9 and not launched:
            if direction<0:assert preparation>0 and charge==0. and request_charge==0.
            else:assert preparation==0 and charge<0. and request_charge<0.
        else:assert preparation==0 and charge==0. and request_charge==0.
        diff=float(b[5]['reward_startup_progress']-a[5]['reward_startup_progress'])+charge+request_charge
        assert float(b[3]-a[3])==pytest.approx(diff,abs=2e-6)


def test_physical_launch_rewards_keep_execution_and_retained_tasks(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,startup_launch_velocity_per_s=0.,
        startup_autonomous_xy_anchor_rates_per_s=[],startup_early_racket_xy_cost_per_s=0.,startup_early_ball_xy_cost_per_s=0.)
    new=copy.copy(old);new.r=dict(old.r,startup_launch_velocity_per_s=12.,startup_launch_velocity_target_m_s=.8,
        startup_launch_velocity_window_s=.35,startup_autonomous_xy_anchor_rates_per_s=[3000.,160.,100.],
        startup_early_racket_xy_cost_per_s=840.,startup_early_ball_xy_cost_per_s=75.,
        startup_early_ball_xy_deadband_m_s=.01,startup_early_ball_xy_scale_m_s=.025)
    pair=jax.jit(lambda st,stage:(old.step(st,jnp.zeros(14),stage),new.step(st,jnp.zeros(14),stage)))
    for stage,phase,hits in ((9,0,0),(9,0,3),(8,0,0),(10,1,0),(11,1,2)):
        st=old.reset(jnp.array(0),jnp.array(stage),stagger=False)
        st=st._replace(phase=jnp.array(phase),flight_id=jnp.array(hits),
            data=st.data.replace(qvel=st.data.qvel.at[old.ball_dq].set(.04)))
        a,b=pair(st,jnp.array(stage))
        for field in st._fields:
            if field=='episode_return':continue
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-6)
        np.testing.assert_allclose(a[1],b[1],atol=1e-7,rtol=1e-6)
        np.testing.assert_array_equal(a[4],b[4])
        terms=('reward_startup_launch_velocity','reward_startup_xy_anchor_cost',
               'reward_startup_early_racket_xy_cost','reward_startup_early_ball_xy_cost')
        diff=sum(float(b[5][k]-a[5][k]) for k in terms)
        assert float(b[3]-a[3])==pytest.approx(diff,abs=3e-6)
        if stage==9 and hits==0:assert float(b[5]['reward_startup_early_ball_xy_cost'])<0.
        if stage!=9:assert diff==0.


def test_startup_height_barrier_anticipates_edges_without_a_fixed_height_target():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_height_barrier_cost
    cost=lambda z,v,phase=0:startup_height_barrier_cost(z,v,phase,1.,1.15,160.,.025,.02)
    for z in (1.03,1.075,1.12):assert float(cost(z,0.))==0.
    assert float(cost(1.11,1.))>float(cost(1.11,0.))
    assert float(cost(1.04,-1.))>float(cost(1.04,0.))
    assert float(jax.grad(lambda z:cost(z,0.))(jnp.asarray(1.14)))>0.
    assert float(jax.grad(lambda z:cost(z,0.))(jnp.asarray(1.01)))<0.
    # Near a hard cap, executed upward motion may be identical for all these
    # requests. The pre-projection credit must still distinguish them.
    assert float(cost(1.1495,.8))>float(cost(1.1495,.4))>float(cost(1.1495,0.))
    assert float(jax.grad(lambda v:cost(1.1495,v))(jnp.asarray(.4)))>0.
    for z,v in ((.99,-1.),(1.16,1.),(1.075,0.)):
        assert float(cost(z,v,1))==0.
        assert float(jax.grad(lambda h:cost(h,v,1))(jnp.asarray(z)))==0.


def test_reference_height_barrier_changes_only_startup_rewards(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,startup_height_barrier_per_s=0.)
    new=copy.copy(original);new.r=dict(old.r,startup_height_barrier_per_s=160.,
        startup_height_barrier_margin_m=.025,startup_height_barrier_lookahead_s=.02)
    # Only the reward reads these bounds in this pair; the same original
    # guard is retained to independently verify that no action is overridden.
    new.c=dict(original.c,startup_reference_z_min_m=1.02,startup_reference_z_max_m=1.17)
    pair=jax.jit(lambda s,a,stage:(old.step(s,a,stage),new.step(s,a,stage)))
    for stage in (8,7):
        st=jnp.asarray(stage);state=original.reset(jnp.asarray(0),st,stagger=False)
        a,b=pair(state,jnp.zeros(14),st)
        unchanged=a[0]._replace(episode_return=b[0].episode_return)
        for x,y in zip(jax.tree_util.tree_leaves(unchanged),jax.tree_util.tree_leaves(b[0])):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[4],b[4])
        charge=float(b[5]['reward_startup_height_barrier_cost'])
        if stage==8:assert charge<0.
        else:assert charge==0.
        np.testing.assert_allclose(float(b[3]-a[3]),charge,atol=1e-5)


def test_passing_height_margin_leaves_strokes_free_and_anticipates_workspace_edges():
    import jax,jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import passing_height_margin_cost
    cost=lambda z,v,phase=1:passing_height_margin_cost(jnp.asarray(z),jnp.asarray(v),phase,.95,1.3,80.,.025,.02)
    assert float(cost([1.0,1.2],[0.,0.]))==0.
    assert float(cost([.96,1.2],[0.,0.]))==pytest.approx(80.*(.015/.025)**2,rel=1e-5)
    assert float(cost([.98,1.2],[-1.,0.]))>float(cost([.98,1.2],[0.,0.]))
    assert float(cost([1.27,1.2],[1.,0.]))>float(cost([1.27,1.2],[0.,0.]))
    earlier=passing_height_margin_cost(jnp.array([1.,1.2]),jnp.array([-1.,0.]),1,.95,1.3,80.,.025,.04)
    assert float(cost([1.,1.2],[-1.,0.]))==0. and float(earlier)>0.
    assert float(jax.grad(lambda z:cost([z,1.2],[0.,0.]))(jnp.asarray(.96)))<0.
    assert float(jax.grad(lambda z:cost([z,1.2],[0.,0.]))(jnp.asarray(1.29)))>0.
    assert float(cost([.96,1.29],[-1.,1.],0))==0.
    np.testing.assert_array_equal(jax.grad(lambda z:cost(z,[-1.,1.],0))(jnp.array([.96,1.29])),0.)
    reference_cost=lambda z,ref,phase=1:passing_height_margin_cost(
        jnp.asarray(z),jnp.zeros(2),phase,.95,1.3,80.,.025,.02,reference_heights=jnp.asarray(ref))
    delayed=reference_cost([1.01,1.2],[.96,1.2])
    assert float(delayed)==pytest.approx(float(cost([.96,1.2],[0.,0.])))
    assert float(reference_cost([.96,1.2],[.96,1.2]))==pytest.approx(float(delayed))
    assert float(reference_cost([.96,1.2],[1.01,1.2]))==pytest.approx(float(delayed))
    assert float(reference_cost([1.01,1.2],[.96,1.2],0))==0.


def test_passing_height_margin_changes_only_passing_reward_not_actions_or_physics(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,passing_height_margin_cost_per_s=0.)
    new=copy.copy(original);new.r=dict(old.r,passing_height_margin_cost_per_s=80.,
        passing_height_margin_m=.025,passing_height_margin_lookahead_s=.02,
        passing_height_margin_use_reference=True)
    height=float(original.reset(jnp.asarray(0),jnp.asarray(7)).data.site_xpos[original.sites[0],2])
    # Adjust only reward-read bounds, retaining the original action/geometry
    # guard, to expose the charge without changing the physical trajectory.
    new.c=dict(original.c,workspace_z_min_m=height-.005,workspace_z_max_m=height+.1)
    pair=jax.jit(lambda s,a,stage:(old.step(s,a,stage),new.step(s,a,stage)))
    for stage in (8,7):
        st=jnp.asarray(stage);state=original.reset(jnp.asarray(0),st,stagger=False)
        a,b=pair(state,jnp.zeros(14),st)
        unchanged=a[0]._replace(episode_return=b[0].episode_return)
        for x,y in zip(jax.tree_util.tree_leaves(unchanged),jax.tree_util.tree_leaves(b[0])):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
        np.testing.assert_array_equal(a[4],b[4])
        charge=float(b[5]['reward_passing_height_margin_cost'])
        if stage==7:assert charge<0.
        else:assert charge==0.
        np.testing.assert_allclose(float(b[3]-a[3]),charge,atol=2e-5)


def test_reference_height_reward_prices_the_pending_target_in_all_startup_courses(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    _,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,startup_reference_z_cost_per_s=0.)
    new=copy.copy(original);new.r=dict(old.r,startup_reference_z_cost_per_s=20.,
        startup_reference_z_deadband_m=.001,startup_reference_z_scale_m=.04)
    initial=original.reset(jnp.asarray(0),jnp.asarray(8),stagger=False)
    site=initial.data.site_xpos[original.sites[0]]
    derivative=jnp.cross(initial.data.xaxis[original.jids[:7]],
        site-initial.data.xanchor[original.jids[:7]])[:,2]
    joint=int(jnp.argmax(jnp.abs(derivative)));sign=float(jnp.sign(derivative[joint]))
    pair=jax.jit(lambda state,action,stage:(old.step(state,action,stage),new.step(state,action,stage)))
    action=jnp.zeros(14)
    for course,phase in ((8,0),(9,0),(11,0),(12,0),(7,1),(10,1),(11,1),(12,1)):
        state=original.reset(jnp.asarray(0),jnp.asarray(course),stagger=False)
        state=state._replace(phase=jnp.asarray(phase,dtype=state.phase.dtype),
            qref=state.qref.at[0,joint].add(sign*.03))
        a,b=pair(state,action,jnp.asarray(course))
        charge=float(b[5]['reward_startup_reference_z_cost'])
        assert (charge<-.0001) if phase==0 else charge==0.
        assert float(b[3]-a[3])==pytest.approx(charge,abs=2e-6)
        for field in state._fields:
            if field=='episode_return':continue
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_allclose(x,y,atol=1e-6,rtol=1e-6)
        if phase==0:
            corrected=pair(state,action.at[joint].set(-sign*.5),jnp.asarray(course))[1]
            assert float(corrected[5]['reward_startup_reference_z_cost'])>charge
            # Reward responds before the fixed actuator delay moves the arm.
            np.testing.assert_allclose(corrected[0].data.qpos,b[0].data.qpos,atol=1e-7,rtol=0.)


@pytest.mark.parametrize('phase',[0,1])
def test_reference_hold_rewards_the_integrated_target_without_changing_execution(numeric_two_arm_environment,phase):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    cfg,_,_,original,_=numeric_two_arm_environment
    old=copy.copy(original);old.r=dict(original.r,passing_reference_hold_cost_per_s=0.)
    new=copy.copy(original);new.r=dict(original.r,passing_reference_hold_cost_per_s=2.)
    stage=jnp.asarray(9 if phase==0 else 11)
    state=original.reset(jnp.asarray(0),stage,stagger=False)
    normal=state.data.site_xmat[original.sites[0],:,2]
    axes=state.data.xaxis[original.jids[:7]]
    joint=int(jnp.argmax(jnp.linalg.norm(jnp.cross(axes,normal),axis=1)))
    reference=state.qref.at[0,joint].add(.15)
    ball=original.nominal[0]+jnp.array([.154 if phase else 0.,0.,.37])
    data=mjx.forward(original.model,state.data.replace(
        qpos=state.data.qpos.at[original.ball_q:original.ball_q+3].set(ball),
        qvel=jnp.zeros_like(state.data.qvel).at[original.ball_dq:original.ball_dq+3].set(jnp.array([.77 if phase else 0.,0.,.75]))))
    state=state._replace(data=data,qref=reference,phase=jnp.asarray(phase),next_arm=jnp.asarray(1 if phase else 0),
        flight_active=jnp.asarray(True),flight_sender=jnp.asarray(0),flight_receiver=jnp.asarray(1 if phase else 0),
        flight_phase=jnp.asarray(phase),flight_ticks=jnp.asarray(200),flight_height=jnp.asarray(1.425),
        flight_ecc=jnp.asarray(0.),flight_release_site=data.site_xpos[original.sites[0]],
        flight_release_normal=data.site_xmat[original.sites[0],:,2],flight_kernel=original.kernel(stage),
        elapsed_ticks=jnp.asarray(2000),last_hit_ticks=jnp.asarray(1800),pass_start_ticks=jnp.asarray(1000),
        pass_started=jnp.asarray(bool(phase)),launched=jnp.asarray(True),handoffs=jnp.asarray(2),
        contact=jnp.zeros(2,bool),apex_seen=jnp.asarray(False))
    action=jnp.zeros(14)
    a=jax.jit(old.step)(state,action,stage);step=jax.jit(new.step);b=step(state,action,stage)
    assert not bool(a[4]) and not bool(b[4])
    for field in state._fields:
        if field=='episode_return':continue
        for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
            np.testing.assert_allclose(x,y,atol=1e-6,rtol=1e-6)
    for i in (1,2,4):np.testing.assert_allclose(a[i],b[i],atol=1e-6,rtol=1e-6)
    extra=float(b[5]['reward_passing_reference_hold_cost'])
    assert float(b[3]-a[3])==pytest.approx(extra,abs=2e-6)
    if phase==0:
        assert extra==0.
        return
    assert extra<-.0001
    # The queued target can improve its reward before the original output
    # delays let that change reach the actual paddle.
    # With a physical left receiver, the physical right sender occupies the
    # second canonical block and its joint signs are reflected.
    corrective=action.at[7+joint].set(-.8*original.mirror_signs[joint])
    corrected=step(state,corrective,stage)
    assert float(corrected[5]['reward_passing_reference_hold_cost'])>extra
    np.testing.assert_allclose(corrected[0].data.qpos,b[0].data.qpos,atol=1e-7,rtol=0.)
    # A non-upright release remains the target; prepare is not substituted.
    pose=mjx.kinematics(original.model,data.replace(qpos=data.qpos.at[original.qids].set(reference.ravel())))
    aligned=step(state._replace(flight_release_site=pose.site_xpos[original.sites[0]],
        flight_release_normal=pose.site_xmat[original.sites[0],:,2]),action,stage)
    assert float(aligned[5]['reward_passing_reference_hold_cost'])==0.


def test_quiet_contact_credit_settles_once_on_native_handoff_without_changing_task_state(numeric_two_arm_environment):
    import copy
    import jax,jax.numpy as jnp
    from mujoco import mjx
    _,_,_,original,_=numeric_two_arm_environment
    candidate=copy.copy(original)
    candidate.r=dict(original.r,passing_quiet_contact_bonus_per_s=12.)
    state=original.reset(jnp.array(0),jnp.array(11),stagger=False)
    site=state.data.site_xpos[original.sites[1]]
    normal=state.data.site_xmat[original.sites[1],:,2]
    position=site+normal*(original.p['ball_radius']+original.p['racket_half_thickness']-.0005)
    data=mjx.forward(original.model,state.data.replace(
        qpos=state.data.qpos.at[original.ball_q:original.ball_q+3].set(position),
        qvel=jnp.zeros_like(state.data.qvel).at[original.ball_dq:original.ball_dq+3].set(jnp.array([0.,0.,-2.]))))
    state=state._replace(data=data,phase=jnp.array(1),next_arm=jnp.array(1),flight_active=jnp.array(True),
        flight_sender=jnp.array(0),flight_receiver=jnp.array(1),flight_phase=jnp.array(1),flight_ticks=jnp.array(560),
        flight_height=jnp.array(1.425),flight_ecc=jnp.array(0.),flight_kernel=original.kernel(jnp.array(11)),
        elapsed_ticks=jnp.array(2000),last_hit_ticks=jnp.array(1440),pass_started=jnp.array(True),pass_start_ticks=jnp.array(1000),
        contact=jnp.zeros(2,bool),handoffs=jnp.array(2),apex_seen=jnp.array(True))
    old=jax.jit(lambda s:original._events(s,*original.ball(s),jnp.array(11)))
    new=jax.jit(lambda s:candidate._events(s,*candidate.ball(s),jnp.array(11)))
    a,b=old(state),new(state)
    for x,y in zip(jax.tree_util.tree_leaves(a[0]),jax.tree_util.tree_leaves(b[0])):
        np.testing.assert_array_equal(x,y)
    assert not bool(a[2]) and not bool(b[2])
    assert float(a[3]['handoffs'])==float(b[3]['handoffs'])==1.
    bonus=float(b[3]['reward_passing_quiet_contact'])
    assert bonus>6.5
    assert float(b[1]-a[1])==pytest.approx(bonus,abs=2e-6)
    assert float(a[3]['passing_contact_motion_count'])==0.
    assert float(b[3]['passing_contact_motion_count'])==1.
    assert float(b[3]['passing_contact_horizontal_velocity_squared_sum'])==0.
    assert float(b[3]['passing_contact_angular_velocity_squared_sum'])==0.
    # A wider acceptable upper apex must not flatten the preferred-height
    # reward, including its incentive at the unchanged 1.40 m lower edge.
    narrower=copy.copy(candidate);narrower.t=dict(candidate.t,apex_band_m=[1.4,1.45])
    wider=copy.copy(candidate);wider.t=dict(candidate.t,apex_band_m=[1.4,1.5])
    near_edge=state._replace(flight_height=jnp.array(1.45))
    original_edge=jax.jit(lambda s:narrower._events(s,*narrower.ball(s),jnp.array(11)))(near_edge)
    wider_edge=jax.jit(lambda s:wider._events(s,*wider.ball(s),jnp.array(11)))(near_edge)
    assert float(wider_edge[3]['reward_passing_quiet_contact'])==pytest.approx(
        float(original_edge[3]['reward_passing_quiet_contact']),abs=1e-6)
    # Below-floor catches remain real physical handoffs, but cannot collect
    # the main/height/quiet/bootstrap arrival credit as if height qualified.
    floored=copy.copy(candidate)
    floored.r=dict(candidate.r,handoff_apex_floor_enabled=True,
                   bootstrap_handoff_progress_per_s=300.)
    unrestricted=copy.copy(floored);unrestricted.r=dict(floored.r,handoff_apex_floor_enabled=False)
    pair=jax.jit(lambda s:(unrestricted._events(s,*unrestricted.ball(s),jnp.array(11)),
                          floored._events(s,*floored.ball(s),jnp.array(11))))
    for height in (1.39,1.4,1.51):
        a_floor,b_floor=pair(state._replace(flight_height=jnp.array(height)))
        for x,y in zip(jax.tree_util.tree_leaves(a_floor[0]),jax.tree_util.tree_leaves(b_floor[0])):
            np.testing.assert_array_equal(x,y)
        assert not bool(b_floor[2])
        assert float(a_floor[3]['handoffs'])==float(b_floor[3]['handoffs'])==1.
        assert float(a_floor[3]['passing_contact_motion_count'])==float(b_floor[3]['passing_contact_motion_count'])==1.
        if height<1.4:
            assert float(a_floor[1])>0. and float(b_floor[1])==0.
            assert float(b_floor[3]['reward_height_floor_withheld'])==pytest.approx(
                float(b_floor[1]-a_floor[1]),abs=1e-6)
            for term in ('reward_handoff','reward_height','reward_passing_quiet_contact','reward_bootstrap_handoff_progress'):
                assert float(b_floor[3][term])==0.
            np.testing.assert_array_equal(b_floor[3]['height_floor_rejected_handoffs'],[1.,0.])
        else:
            assert float(a_floor[1])==pytest.approx(float(b_floor[1]),abs=1e-6)
            assert float(b_floor[3]['reward_height_floor_withheld'])==0.
            np.testing.assert_array_equal(b_floor[3]['height_floor_rejected_handoffs'],0.)
    # The placed first lift at 1.14 m is explicitly outside passing floor
    # eligibility. It must retain its original self-juggling reward/state.
    right_site=state.data.site_xpos[original.sites[0]]
    right_normal=state.data.site_xmat[original.sites[0],:,2]
    right_position=right_site+right_normal*(original.p['ball_radius']+original.p['racket_half_thickness']-.0005)
    right_data=mjx.forward(original.model,state.data.replace(
        qpos=state.data.qpos.at[original.ball_q:original.ball_q+3].set(right_position)))
    first_lift=state._replace(data=right_data,phase=jnp.array(0),next_arm=jnp.array(0),
        flight_receiver=jnp.array(0),flight_phase=jnp.array(0),flight_id=jnp.array(1),
        flight_height=jnp.array(1.14),stage=jnp.array(9),pass_started=jnp.array(False))
    a_lift,b_lift=jax.jit(lambda s:(unrestricted._events(s,*unrestricted.ball(s),jnp.array(9)),
                                  floored._events(s,*floored.ball(s),jnp.array(9))))(first_lift)
    assert float(a_lift[1])>0.
    assert float(a_lift[1])==pytest.approx(float(b_lift[1]),abs=1e-6)
    for x,y in zip(jax.tree_util.tree_leaves(a_lift[0]),jax.tree_util.tree_leaves(b_lift[0])):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(b_lift[3]['height_floor_rejected_handoffs'],0.)
    assert float(b_lift[3]['reward_height_floor_withheld'])==0.
    again=new(b[0])
    assert float(again[3]['reward_passing_quiet_contact'])==float(again[3]['passing_contact_motion_count'])==0.
    wrong=new(state._replace(next_arm=jnp.array(0)))
    assert bool(wrong[2]) and float(wrong[3]['reward_passing_quiet_contact'])==0.
    startup=new(state._replace(phase=jnp.array(0)))
    assert float(startup[3]['reward_passing_quiet_contact'])==float(startup[3]['passing_contact_motion_count'])==0.
    old_step=jax.jit(original.step)
    new_step=jax.jit(candidate.step)
    a,b=old_step(state,jnp.zeros(14),jnp.array(11)),new_step(state,jnp.zeros(14),jnp.array(11))
    assert not bool(a[4]) and not bool(b[4])
    for field in state._fields:
        if field!='episode_return':
            for x,y in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_array_equal(x,y)
    assert float(b[3]-a[3])==pytest.approx(float(b[5]['reward_passing_quiet_contact']),abs=2e-6)
    # An actual handoff cannot collect this positive bonus when another arm
    # violates a hard joint boundary during the same physical microstep.
    unsafe_data=mjx.forward(original.model,state.data.replace(
        qpos=state.data.qpos.at[original.qids[0]].set(original.qmax[0,0]+.1)))
    unsafe=state._replace(data=unsafe_data)
    a,b=old_step(unsafe,jnp.zeros(14),jnp.array(11)),new_step(unsafe,jnp.zeros(14),jnp.array(11))
    assert bool(a[4]) and bool(b[4]) and float(b[5]['handoffs'])==1.
    assert float(b[5]['reward_passing_quiet_contact'])==0.
    assert float(b[3])==pytest.approx(float(a[3]),abs=2e-6)


def test_startup_left_motion_reward_preserves_actions_and_physics(numeric_two_arm_environment):
    import copy
    import jax
    import jax.numpy as jnp

    _, _, _, original, _ = numeric_two_arm_environment
    candidate = copy.copy(original)
    candidate.r = dict(original.r, startup_left_motion_cost_per_s=4.,
                       startup_left_reference_cost_per_s=120., passing_outward_tilt_cost_per_s=10.)
    candidate.r.update(waiting_racket_motion_cost_per_s=3.,waiting_racket_pose_cost_per_s=2.)
    candidate.r['passing_impact_hold_cost_per_s']=1.
    candidate.r.update(startup_right_angular_cost_per_s=2.25,startup_right_flatness_cost_per_s=1.44,
                       startup_right_horizontal_cost_per_s=3.75)
    candidate.r['passing_ball_spin_cost_per_s']=.5
    candidate.r['startup_ball_spin_cost_per_s']=1.
    candidate.waiting_normals=jnp.array([[.27,0.,.963],[-.27,0.,.963]])
    from pingpong_controller.tasks.two_arm_juggling.rewards import waiting_racket_site_target
    candidate.waiting_sites=jax.vmap(lambda site,n:waiting_racket_site_target(site,n,original.p))(
        original.nominal,candidate.waiting_normals)
    s = original.reset(jnp.array(0), jnp.array(9), stagger=False)
    candidate.prepared_left_site = s.data.site_xpos[original.sites[1]]
    s = s._replace(data=s.data.replace(qvel=s.data.qvel.at[original.dqids[7:]].set(.2)))
    s=s._replace(data=s.data.replace(qvel=s.data.qvel.at[original.ball_dq+3:original.ball_dq+6].set(jnp.array([-40.,0.,0.]))))
    action = jnp.r_[jnp.zeros(7), jnp.full(7, .3)]
    original_step=jax.jit(original.step);candidate_step=jax.jit(candidate.step)
    a = original_step(s, action, jnp.array(9))
    b = candidate_step(s, action, jnp.array(9))
    for field in s._fields:
        if field != 'episode_return':
            for old, new in zip(jax.tree_util.tree_leaves(getattr(a[0], field)),
                                jax.tree_util.tree_leaves(getattr(b[0], field))):
                np.testing.assert_array_equal(old, new)
    assert float(b[5]['reward_startup_left_motion_cost']) < 0
    assert float(b[5]['reward_startup_left_reference_cost']) == pytest.approx(-.0675, abs=1e-6)
    assert float(b[5]['reward_passing_outward_tilt_cost']) == 0
    assert float(b[5]['reward_waiting_racket_motion_cost']) == 0
    assert float(b[5]['reward_waiting_racket_pose_cost']) == 0
    assert float(b[5]['reward_passing_impact_hold_cost']) == 0
    assert float(b[5]['reward_idle_readiness_cost']) == 0
    delta = b[5]['reward_startup_left_motion_cost'] - a[5]['reward_idle_readiness_cost']
    delta += b[5]['reward_startup_left_reference_cost']
    delta += b[5]['reward_startup_right_stability_cost']
    delta += b[5]['reward_startup_ball_spin_cost']
    assert float(b[5]['reward_startup_ball_spin_cost'])<0.
    components=sum(b[5]['reward_startup_right_'+name+'_cost'] for name in ('angular','flatness','horizontal'))
    assert float(components)==pytest.approx(float(b[5]['reward_startup_right_stability_cost']),abs=1e-7)
    assert float(b[5]['reward_startup_right_flatness_cost'])<0.
    assert float(b[3] - a[3]) == pytest.approx(float(delta), abs=1e-6)

    # A genuine passing flight with the sender stopped upright after a tilted
    # release must pay the hold cost. Only reward/return may change.
    from mujoco import mjx
    passing=original.reset(jnp.array(0),jnp.array(11),stagger=False)
    qpos=passing.data.qpos.at[original.ball_q:original.ball_q+3].set(jnp.array([0.,-.5,1.4]))
    qvel=passing.data.qvel.at[original.ball_dq:original.ball_dq+3].set(jnp.array([.75,0.,-.2]))
    qvel=qvel.at[original.ball_dq+3:original.ball_dq+6].set(jnp.array([-70.,-26.,6.]))
    data=mjx.forward(original.model,passing.data.replace(qpos=qpos,qvel=qvel))
    angle=jnp.deg2rad(20.)
    passing=passing._replace(data=data,phase=jnp.array(1),next_arm=jnp.array(1),flight_active=jnp.array(True),
        flight_sender=jnp.array(0),flight_receiver=jnp.array(1),flight_phase=jnp.array(1),flight_ticks=jnp.array(200),
        elapsed_ticks=jnp.array(1000),last_hit_ticks=jnp.array(800),pass_started=jnp.array(True),pass_start_ticks=jnp.array(0),
        contact=jnp.zeros(2,bool),handoffs=jnp.array(2),flight_release_normal=jnp.array([jnp.sin(angle),0.,jnp.cos(angle)]),
        flight_release_site=data.site_xpos[original.sites[0]])
    a=original_step(passing,jnp.zeros(14),jnp.array(11));b=candidate_step(passing,jnp.zeros(14),jnp.array(11))
    for field in passing._fields:
        if field!='episode_return':
            for old,new in zip(jax.tree_util.tree_leaves(getattr(a[0],field)),jax.tree_util.tree_leaves(getattr(b[0],field))):
                np.testing.assert_array_equal(old,new)
    assert not bool(a[4]) and not bool(b[4])
    assert float(a[5]['reward_passing_impact_hold_cost'])==0.
    assert float(b[5]['reward_passing_impact_hold_cost'])<0.
    assert float(b[5]['reward_startup_right_stability_cost'])==0.
    assert float(b[5]['reward_startup_ball_spin_cost'])==0.
    assert float(b[5]['reward_passing_ball_spin_cost'])<0.
    terms=('reward_waiting_racket_motion_cost','reward_waiting_racket_pose_cost','reward_passing_impact_hold_cost','reward_passing_ball_spin_cost')
    delta=sum(b[5][key]-a[5][key] for key in terms)
    assert float(b[3]-a[3])==pytest.approx(float(delta),abs=1e-6)


def test_startup_left_reference_cost_prefers_correcting_drift():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_left_reference_cost

    limit = jnp.full(7, 4.)
    error = jnp.full(7, .15)
    command = jnp.full(7, .15)
    towards = startup_left_reference_cost(-command, error, limit, 120.)
    stopped = startup_left_reference_cost(jnp.zeros(7), error, limit, 120.)
    away = startup_left_reference_cost(command, error, limit, 120.)
    assert 0 < float(towards) < float(stopped) < float(away)
    assert float(startup_left_reference_cost(jnp.zeros(7), jnp.zeros(7), limit, 120.)) == 0.


def test_outward_travel_cost_penalizes_excursion_and_preserves_inward_recovery():
    import jax.numpy as jnp
    from pingpong_controller.tasks.two_arm_juggling.rewards import (
        outward_tilt_cost, wrist_midline_approach_cost,
    )
    a = jnp.deg2rad(10.)
    right_normal = jnp.array([-jnp.sin(a), 0., jnp.cos(a)])
    left_normal = jnp.array([jnp.sin(a), 0., jnp.cos(a)])
    outward_omega = jnp.array([0., -1., 0.])
    outward = float(outward_tilt_cost(right_normal, 0, .2, 0., outward_omega, 3.))
    assert outward == pytest.approx(3. / float(jnp.deg2rad(8.)), rel=1e-6)
    assert float(outward_tilt_cost(right_normal, 0, .2, 0., -outward_omega, 3.)) == 0.
    assert float(outward_tilt_cost(left_normal, 1, .2, 0., -outward_omega, 3.)) == pytest.approx(outward)
    assert float(outward_tilt_cost(right_normal, 0, .06, 0., outward_omega, 3.)) == 0.
    assert float(wrist_midline_approach_cost(.04, 8.)) == 0.
    assert float(wrist_midline_approach_cost(.0175, 8.)) == pytest.approx(2.)
    assert float(wrist_midline_approach_cost(0., 8.)) == pytest.approx(8.)
    approaching = wrist_midline_approach_cost(.04, 8., closing_speed_m_s=.5625, lookahead_s=.04)
    retreating = wrist_midline_approach_cost(.04, 8., closing_speed_m_s=-.5625, lookahead_s=.04)
    assert float(approaching) == pytest.approx(2.)
    assert float(retreating) == 0.
    assert float(wrist_midline_approach_cost(.04, 8., closing_speed_m_s=10., lookahead_s=.04)) == 8.


def test_quiet_startup_credit_is_bounded_and_uses_peak_and_joint_motion():
    from pingpong_controller.tasks.two_arm_juggling.rewards import startup_left_quiet_credit
    assert float(startup_left_quiet_credit(0., 0., False, 120.)) == 0.
    assert float(startup_left_quiet_credit(.003, 0., True, 120.)) == 120.
    assert 0 < float(startup_left_quiet_credit(.09, .2, True, 120.)) < float(
        startup_left_quiet_credit(.05, .1, True, 120.))


def test_startup_quiet_credit_tracks_actual_left_motion_without_early_payment(numeric_two_arm_environment):
    import copy
    import jax
    import jax.numpy as jnp

    _, _, _, original, _ = numeric_two_arm_environment
    candidate = copy.copy(original)
    candidate.r = dict(original.r, startup_left_quiet_bonus=120.)
    state = original.reset(jnp.array(0), jnp.array(11), stagger=False)
    candidate.prepared_left_site = state.data.site_xpos[original.sites[1]]
    velocity = state.data.qvel.at[original.dqids[7:]].set(.3)
    state = state._replace(data=state.data.replace(qvel=velocity))
    next_state, _, _, _, done, metrics = jax.jit(candidate.step)(
        state, jnp.zeros(14), jnp.array(11))
    assert float(next_state.startup_left_peak_m) > 0.
    assert float(next_state.startup_left_velocity_sq_s) > 0.
    assert not bool(done) and float(metrics['reward_startup_left_quiet']) == 0.
