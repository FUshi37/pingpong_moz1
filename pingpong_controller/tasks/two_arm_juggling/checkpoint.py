"""Explicit append-only migration of retained value-network contracts.

This never restores an obsolete simulator state. Warm start retains the
learner, RNG and causal progress; the current task creates all dynamic state.
"""

import pickle

from .spec import OBSERVATION_SCHEMA, CRITIC_DIM


class _DiscardedTaskState(tuple):
    def __new__(cls, *values):
        return tuple.__new__(cls, ())


class _WarmStartReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'pingpong_controller.tasks.two_arm_juggling.environment' and name == 'TaskState':
            return _DiscardedTaskState
        return super().find_class(module, name)


def load_startup_launch_reference(path,settings,*,with_optimizer=False):
    """Read only an authenticated actor; never replace the student's learner."""
    import numpy as np
    from pingpong_controller.training.artifacts import sha256
    from .spec import compatible_reference_distribution
    expected=settings['startup_launch_reference_sha256']
    if not path.is_file() or sha256(path)!=expected:
        raise ValueError('Startup launch reference SHA-256 differs')
    with path.open('rb') as stream:
        source=_WarmStartReader(stream).load()
    if (source.get('schema')!='two-arm-mjx-full-v1'
            or source.get('observation_schema') not in ('two_arm_receiver_frame_v11','two_arm_receiver_frame_v12',OBSERVATION_SCHEMA)):
        raise ValueError('Startup launch reference has an incompatible observation contract')
    prior=source['training_config']
    if not compatible_reference_distribution(prior,settings,startup_only=True):
        raise ValueError('Startup launch reference distribution differs')
    fields={'task':('policy_interface','right_prepare_degrees','mirror_joint_signs',
        'nominal_right_site_m','mirror_racket_axis_signs','observation_position_scale_m',
        'observation_reference_scale_rad','observation_age_scale_s'),
        'control':('dt','vmax_degrees')}
    for section,keys in fields.items():
        for key in keys:
            if prior[section][key]!=settings[section][key]:
                raise ValueError(f'Startup launch reference input semantics changed: {section}.{key}')
    params=source['learner'].params
    shapes={'l1':((114,256),(256,)),'l2':((256,256),(256,)),
            'out':((256,14),(14,))}
    if set(params['pi'])!=set(shapes):
        raise ValueError('Unsupported startup launch reference actor')
    for layer,(weights,bias) in shapes.items():
        if (np.shape(params['pi'][layer]['w'])!=weights or np.shape(params['pi'][layer]['b'])!=bias
                or not all(np.all(np.isfinite(params['pi'][layer][key])) for key in ('w','b'))):
            raise ValueError('Invalid startup launch reference actor parameters')
    std_shape=(2,14) if settings.get('actor_std_transform','shared')=='phase' else (14,)
    if np.shape(params['log_std'])!=std_shape or not np.all(np.isfinite(params['log_std'])):
        raise ValueError('Invalid startup launch reference exploration parameters')
    actor={key:params[key] for key in ('pi','log_std')}
    identity={'checkpoint_sha256':expected,'update':source['update'],
              'source_stage':prior['curriculum']['stage_names'][source['stage']],
              'observation_schema':source['observation_schema'],'collection_stage':'launch_stable',
              'scope':'placed_first_flight_balanced_v2'}
    if with_optimizer:
        opt=source['learner'].opt
        for moments in (opt.m,opt.v):
            for layer in shapes:
                for key in ('w','b'):
                    value=np.asarray(moments['pi'][layer][key])
                    if value.shape!=np.shape(actor['pi'][layer][key]) or not np.all(np.isfinite(value)):
                        raise ValueError('Invalid startup reference actor optimizer')
            if (np.shape(moments['log_std'])!=std_shape
                    or not np.all(np.isfinite(moments['log_std']))):
                raise ValueError('Invalid startup reference exploration optimizer')
        return actor,identity,opt
    return actor,identity


def load_phase_actor_warm_start(path,settings,launch_path):
    """Seed independent phase MLPs from two authenticated acquired skills.

    Input/output semantics stay identical. Only the actor gains a branch
    axis; the parent value model, causal trace, RNG and global counter stay
    owned by that parent. Mixed-phase actor momentum is not transferable.
    """
    import numpy as np
    from pingpong_controller.training.artifacts import sha256
    from .spec import compatible_reference_distribution
    if settings.get('actor_branches',1)!=2 or launch_path is None:
        raise ValueError('Phase actor migration needs two branches and an admitted startup input')
    with path.open('rb') as stream:
        saved=_WarmStartReader(stream).load()
    prior=saved['training_config']
    if (saved.get('schema')!='two-arm-mjx-full-v1'
            or saved.get('observation_schema') not in ('two_arm_receiver_frame_v11','two_arm_receiver_frame_v12',OBSERVATION_SCHEMA)
            or prior.get('actor_branches',1)!=1
            or not compatible_reference_distribution(prior,settings)):
        raise ValueError('Phase actor migration requires the retained single-MLP v11 contract')
    fields={'task':('policy_interface','right_prepare_degrees','mirror_joint_signs',
        'nominal_right_site_m','mirror_racket_axis_signs','observation_position_scale_m',
        'observation_reference_scale_rad','observation_age_scale_s'),
        'control':('dt','vmax_degrees')}
    for section,keys in fields.items():
        for key in keys:
            if prior[section][key]!=settings[section][key]:
                raise ValueError(f'Phase actor input semantics changed: {section}.{key}')
    teacher,origin,teacher_opt=load_startup_launch_reference(launch_path,settings,with_optimizer=True)
    learner=saved['learner'];parent=learner.params
    if set(parent)!={'pi','v','log_std'} or np.shape(parent['log_std'])!=(2,14):
        raise ValueError('Phase actor migration requires separate phase exploration')
    def stack(first,second):
        if isinstance(first,dict):
            if first.keys()!=second.keys():raise ValueError('Actor layouts differ')
            return {k:stack(first[k],second[k]) for k in first}
        if np.shape(first)!=np.shape(second):raise ValueError('Actor dimensions differ')
        return np.stack((np.asarray(first),np.asarray(second)))
    pi=stack(teacher['pi'],parent['pi'])
    std=np.asarray(parent['log_std']).copy();std[0]=teacher['log_std'][0]
    params=dict(parent,pi=pi,log_std=std)
    first=dict(learner.opt.m,pi={layer:{k:np.zeros_like(v) for k,v in values.items()}
        for layer,values in pi.items()})
    first['log_std']=np.asarray(first['log_std']).copy();first['log_std'][0]=0.
    second=dict(learner.opt.v,pi=stack(teacher_opt.v['pi'],learner.opt.v['pi']))
    second['log_std']=np.asarray(second['log_std']).copy()
    second['log_std'][0]=teacher_opt.v['log_std'][0]
    learner=learner._replace(params=params,opt=learner.opt._replace(m=first,v=second))
    source_width=learner.params['v']['l1']['w'].shape[0]
    if saved['observation_schema']=='two_arm_receiver_frame_v11':
        learner=expand_critic_prefix(learner,source_width=866)
    elif saved['observation_schema']=='two_arm_receiver_frame_v12':
        learner=expand_critic_prefix(learner,source_width=879)
    elif source_width!=CRITIC_DIM:
        raise ValueError('Phase actor source critic dimensions differ from its schema')
    params=learner.params
    saved=dict(saved,learner=learner,sampled_policy_params=params,actor_loss_reference=None)
    identity={'adapter':'two_arm_v11_phase_actor','optimizer':'phase_block_migration',
        'parent_checkpoint_sha256':sha256(path),'startup_reference':origin,
        'branches':['startup_reference','selected_parent'],'gate':'actor_last_phase_feature',
        'source_observation_schema':saved['observation_schema'],
        'destination_observation_schema':OBSERVATION_SCHEMA,
        'critic_inputs_from':source_width,'critic_inputs_to':CRITIC_DIM,
        'initialized':['actor_branch_axis','startup_log_std'],
        'reset':['actor_first_moments','startup_log_std_first_moments'],
        'retained':['critic','critic_optimizer','actor_second_moments','passing_log_std_optimizer',
                    'global_adam_counter','rng','global_update','trace_prefix']}
    return saved,identity


def load_startup_reference_warm_start(path,settings):
    """Restore only startup from an authenticated retained phase reference.

    The reference contains weights, not its old optimizer. Clear restored
    first moments and retain the parent's second-moment preconditioner. This
    is an explicit partial warm start, never exact optimizer continuation.
    """
    import numpy as np
    from pingpong_controller.training.artifacts import sha256
    from .spec import compatible_reference_distribution
    with path.open('rb') as stream:
        saved=_WarmStartReader(stream).load()
    prior=saved['training_config']
    if (saved.get('schema')!='two-arm-mjx-full-v1'
            or saved.get('observation_schema') not in ('two_arm_receiver_frame_v12',OBSERVATION_SCHEMA)
            or prior.get('actor_branches',1)!=2 or settings.get('actor_branches',1)!=2
            or settings.get('actor_std_transform','shared')!='phase'
            or not compatible_reference_distribution(prior,settings)):
        raise ValueError('Startup restoration requires the current two-phase actor contract')
    fields={'task':('policy_interface','right_prepare_degrees','mirror_joint_signs',
        'nominal_right_site_m','mirror_racket_axis_signs','observation_position_scale_m',
        'observation_reference_scale_rad','observation_age_scale_s'),
        'control':('dt','vmax_degrees')}
    for section,keys in fields.items():
        for key in keys:
            if prior[section][key]!=settings[section][key]:
                raise ValueError(f'Startup restoration input semantics changed: {section}.{key}')
    context=saved.get('actor_loss_reference')
    expected=settings.get('startup_restore_reference_sha256','')
    if (not expected or not isinstance(context,dict)
            or context.get('checkpoint_sha256')!=expected
            or type(context.get('update')) is not int
            or not 0<=context['update']<=saved['update']):
        raise ValueError('Startup restoration retained reference SHA-256 or update differs')
    reference=context.get('params',{})
    learner=saved['learner'];parent=learner.params
    shapes={'l1':((2,114,256),(2,256)),'l2':((2,256,256),(2,256)),
            'out':((2,256,14),(2,14))}
    for tree in (reference,parent,learner.opt.m,learner.opt.v):
        if not isinstance(tree,dict) or 'pi' not in tree or set(tree['pi'])!=set(shapes):
            raise ValueError('Invalid startup restoration actor layout')
        for layer,dimensions in shapes.items():
            for key,shape in zip(('w','b'),dimensions):
                value=np.asarray(tree['pi'][layer][key])
                if value.shape!=shape or not np.all(np.isfinite(value)):
                    raise ValueError('Invalid startup restoration actor parameters or moments')
        if np.shape(tree.get('log_std'))!=(2,14) or not np.all(np.isfinite(tree['log_std'])):
            raise ValueError('Invalid startup restoration exploration parameters or moments')
    def replace_startup(first,second):
        result=np.asarray(first).copy();result[0]=np.asarray(second)[0]
        return result
    pi={layer:{key:replace_startup(value,reference['pi'][layer][key])
               for key,value in values.items()} for layer,values in parent['pi'].items()}
    params=dict(parent,pi=pi,log_std=replace_startup(parent['log_std'],reference['log_std']))
    first=dict(learner.opt.m,pi={layer:{key:replace_startup(value,np.zeros_like(value))
               for key,value in values.items()} for layer,values in learner.opt.m['pi'].items()},
               log_std=replace_startup(learner.opt.m['log_std'],np.zeros((2,14))))
    learner=learner._replace(params=params,opt=learner.opt._replace(m=first))
    source_width=learner.params['v']['l1']['w'].shape[0]
    if saved['observation_schema']=='two_arm_receiver_frame_v12':
        learner=expand_critic_prefix(learner,source_width=879)
    elif source_width!=CRITIC_DIM:
        raise ValueError('Startup restoration critic dimensions differ from its schema')
    saved=dict(saved,learner=learner,sampled_policy_params=learner.params,environment=None)
    identity={'adapter':'two_arm_v12_restore_startup_reference',
        'parent_checkpoint_sha256':sha256(path),
        'startup_reference_sha256':expected,'startup_reference_update':context['update'],
        'critic_inputs_from':source_width,'critic_inputs_to':CRITIC_DIM,
        'restored':['startup_actor','startup_log_std'],
        'reset':['startup_actor_first_moments','startup_log_std_first_moments'],
        'retained':['passing_actor','passing_log_std','passing_optimizer','critic','critic_optimizer',
                    'startup_second_moments','global_adam_counter','rng','global_update','trace_prefix',
                    'actor_loss_reference'],
        'optimizer':'partial_warm_start_parent_second_moments'}
    return saved,identity


def prepare_startup_phase_teacher(path,settings,context,*,exact,base_actor=None,base_identity=None):
    """Keep the independently authenticated teacher in a resumable checkpoint."""
    expected=settings['startup_launch_reference_sha256']
    rule='launch_stable_visited_states_v3'
    scope=settings.get('startup_phase_teacher_scope','first_flight')
    origin=context.get('startup_phase_teacher_origin',{})
    teacher=context.get('startup_phase_teacher')
    matches=(teacher is not None and origin.get('checkpoint_sha256')==expected and origin.get('scope')==rule
             and origin.get('primary_scope','first_flight')==scope)
    if exact:
        base_origin=context.get('startup_phase_base_teacher_origin',{})
        if (not matches or context.get('startup_phase_base_teacher') is None
                or base_origin.get('scope')!=rule):
            raise ValueError('Exact continuation requires its saved online phase teacher and selected base teacher')
        return context,teacher
    if base_actor is None or base_identity is None:
        raise ValueError('Warm start requires its selected base actor and identity')
    if not matches:
        if path is None:raise ValueError('Online phase teacher input was not admitted')
        teacher,origin=load_startup_launch_reference(path,settings)
    return {**context,'startup_phase_teacher':teacher,
            'startup_phase_teacher_origin':dict(origin,scope=rule,primary_scope=scope),
            'startup_phase_base_teacher':base_actor,
            'startup_phase_base_teacher_origin':dict(base_identity,scope=rule)},teacher


def expand_critic_prefix(learner, width=CRITIC_DIM, *, source_width=132):
    """Zero-append inputs and Adam moments; every existing element is exact."""
    import numpy as np

    def expand(tree):
        weights=np.asarray(tree['v']['l1']['w'])
        if source_width not in (132,860,866,879) or weights.shape != (source_width,256) or width<=source_width:
            raise ValueError('Expected a retained 132, 860, 866 or 879 by 256 critic input contract')
        padded=np.pad(weights,((0,width-source_width),(0,0)))
        return dict(tree,v=dict(tree['v'],l1=dict(tree['v']['l1'],w=padded)))

    return learner._replace(params=expand(learner.params),
        opt=learner.opt._replace(m=expand(learner.opt.m),v=expand(learner.opt.v)))


def load_task_context_warm_start(path,settings):
    """Disambiguate future task goals without changing the retained actor."""
    return _load_critic_context_warm_start(path,settings,source_schema='two_arm_receiver_frame_v11',
        source_width=866,adapter='two_arm_v11_task_context')


def load_handoff_context_warm_start(path,settings):
    """Append the missing bootstrap counter; keep both learned actors exact."""
    return _load_critic_context_warm_start(path,settings,source_schema='two_arm_receiver_frame_v12',
        source_width=879,adapter='two_arm_v12_handoff_context')


def _load_critic_context_warm_start(path,settings,*,source_schema,source_width,adapter):
    from .spec import compatible_reference_distribution
    import numpy as np
    with path.open('rb') as stream:
        saved=_WarmStartReader(stream).load()
    if (saved.get('schema')!='two-arm-mjx-full-v1'
            or saved.get('observation_schema')!=source_schema):
        raise ValueError(f'Task-context migration accepts only the retained {source_schema.rsplit("_",1)[1]} contract')
    prior=saved['training_config']
    if not compatible_reference_distribution(prior,settings):
        raise ValueError('Task-context migration must retain the actor distribution')
    if prior.get('actor_branches',1)!=settings.get('actor_branches',1):
        raise ValueError('Task-context migration must retain the actor branches')
    fields={'task':('policy_interface','right_prepare_degrees','mirror_joint_signs',
        'nominal_right_site_m','mirror_racket_axis_signs','observation_position_scale_m',
        'observation_reference_scale_rad','observation_age_scale_s','critic_clock_scale_s',
        'critic_remaining_scale_s','apex_target_m','apex_band_m','stable_hits','center_threshold_m',
        'critic_ball_spin_scale_rad_s','critic_racket_velocity_scale_m_s',
        'critic_racket_angular_scale_rad_s','critic_rmp_tick_scale_ticks'),
        'control':('vmax_degrees','rmp_target_filter','rmp_output_filter','rmp_output_delay_ticks')}
    for section,keys in fields.items():
        for key in keys:
            if prior[section][key]!=settings[section][key]:
                raise ValueError(f'Checkpoint input semantics changed: {section}.{key}')
    params=saved['learner'].params
    prefix=() if settings.get('actor_branches',1)==1 else (2,)
    std_shape=(2,14) if settings.get('actor_std_transform','shared')=='phase' else (14,)
    if (set(params)!={'pi','v','log_std'}
            or np.shape(params['pi']['l1']['w'])!=prefix+(114,256)
            or np.shape(params['pi']['out']['w'])!=prefix+(256,14)
            or np.shape(params['log_std'])!=std_shape):
        raise ValueError('Task-context migration requires the retained actor dimensions')
    learner=saved['learner']
    saved=dict(saved,learner=expand_critic_prefix(learner,source_width=source_width),environment=None)
    if 'sampled_policy_params' in saved:
        sampled=learner._replace(params=saved['sampled_policy_params'])
        saved=dict(saved,sampled_policy_params=expand_critic_prefix(sampled,source_width=source_width).params)
    return saved,{'adapter':adapter,
        'source_observation_schema':source_schema,
        'destination_observation_schema':OBSERVATION_SCHEMA,
        'critic_inputs_from':source_width,'critic_inputs_to':CRITIC_DIM,
        'new_input_weights_and_adam_moments':'zero',
        'actor_parameters_and_distribution':'retained_exactly',
        'parameter_source':'learner.params','optimizer':'retained'}


def load_release_context_warm_start(path,settings):
    """Append only the retained release-pose context to a v10 value model."""
    with path.open('rb') as stream:
        saved=_WarmStartReader(stream).load()
    if saved.get('schema')!='two-arm-mjx-full-v1' or saved.get('observation_schema')!='two_arm_receiver_frame_v10':
        raise ValueError('The release-context adapter accepts only the retained v10 contract')
    prior=saved['training_config']
    distribution={'actor_mean_transform':'startup_tanh','actor_mean_linear_fraction':.8,
        'actor_std_transform':'shared','actor_startup_std_scale':1.,
        'actor_startup_right_std_scale':1.,'min_log_std':-5.,'max_log_std':0.}
    if any(prior.get(key,default)!=settings.get(key,default) for key,default in distribution.items()):
        raise ValueError('Release-context migration must retain the actor distribution')
    fields={'task':('policy_interface','right_prepare_degrees','mirror_joint_signs',
        'nominal_right_site_m','mirror_racket_axis_signs','observation_position_scale_m',
        'observation_reference_scale_rad','observation_age_scale_s','critic_clock_scale_s',
        'critic_remaining_scale_s','apex_target_m','apex_band_m','stable_hits','center_threshold_m',
        'critic_ball_spin_scale_rad_s','critic_racket_velocity_scale_m_s',
        'critic_racket_angular_scale_rad_s','critic_rmp_tick_scale_ticks'),
        'control':('vmax_degrees','rmp_target_filter','rmp_output_filter','rmp_output_delay_ticks')}
    for section,keys in fields.items():
        for key in keys:
            if prior[section][key]!=settings[section][key]:
                raise ValueError(f'Checkpoint input semantics changed: {section}.{key}')
    if set(saved['learner'].params)!={'pi','v','log_std'}:
        raise ValueError('Unsupported historical policy components')
    import numpy as np
    params=saved['learner'].params
    std_shape=(2,14) if settings.get('actor_std_transform','shared')=='phase' else (14,)
    if (np.shape(params['pi']['l1']['w'])!=(114,256)
            or np.shape(params['pi']['out']['w'])!=(256,14)
            or np.shape(params['log_std'])!=std_shape):
        raise ValueError('Release-context migration requires the retained actor dimensions')
    saved=dict(saved,learner=expand_critic_prefix(saved['learner'],source_width=860),environment=None)
    return saved,{'adapter':'two_arm_v10_release_context',
        'source_observation_schema':'two_arm_receiver_frame_v10',
        'destination_observation_schema':OBSERVATION_SCHEMA,
        'critic_inputs_from':860,'critic_inputs_to':CRITIC_DIM,
        'new_input_weights_and_adam_moments':'zero',
        'actor_parameters_and_distribution':'retained_exactly',
        'parameter_source':'learner.params','optimizer':'retained'}


def load_v8_warm_start(path, settings, *, sampled_policy=False):
    with path.open('rb') as stream:
        saved=_WarmStartReader(stream).load()
    if saved.get('schema')!='two-arm-mjx-full-v1' or saved.get('observation_schema')!='two_arm_receiver_frame_v8':
        raise ValueError('The critic-append adapter accepts only the retained v8 contract')
    prior=saved['training_config']
    # These values define the meaning/units/order of the unchanged actor and
    # original critic prefix, rather than task rewards or curriculum goals.
    fields={'task':('policy_interface','right_prepare_degrees','mirror_joint_signs',
        'nominal_right_site_m','mirror_racket_axis_signs','observation_position_scale_m',
        'observation_reference_scale_rad','observation_age_scale_s','critic_clock_scale_s',
        'critic_remaining_scale_s','apex_target_m','stable_hits'),
        'control':('vmax_degrees',)}
    for section,keys in fields.items():
        for key in keys:
            if prior[section][key]!=settings[section][key]:
                raise ValueError(f'Checkpoint input semantics changed: {section}.{key}')
    if set(saved['learner'].params)!={'pi','v','log_std'}:
        raise ValueError('Unsupported historical policy components')
    learner=saved['learner']
    if sampled_policy:
        from pingpong_controller.algorithms.ppo import adam_init
        from pingpong_controller.algorithms.state import TrainState
        # The best's measured policy may precede the completed update and its
        # course-entry exploration restart. Its matching Adam is not retained.
        # Reusing the newer optimizer would misrepresent exact continuation.
        learner=TrainState(saved['sampled_policy_params'],adam_init(saved['sampled_policy_params']))
    if settings.get('actor_std_transform','shared')=='phase':
        import numpy as np
        def split(tree,initial):
            old=np.asarray(tree['log_std'])
            if old.shape!=(14,):raise ValueError('Expected the historical shared fourteen-action exploration')
            return dict(tree,log_std=np.stack((np.full_like(old,initial),old)))
        learner=learner._replace(params=split(learner.params,settings['initial_log_std']),
            opt=learner.opt._replace(m=split(learner.opt.m,0.),v=split(learner.opt.v,0.)))
    saved=dict(saved,learner=expand_critic_prefix(learner),environment=None)
    return saved,{'adapter':'two_arm_v8_sampled_critic_append' if sampled_policy else 'two_arm_v8_critic_append',
        'source_observation_schema':'two_arm_receiver_frame_v8',
        'destination_observation_schema':OBSERVATION_SCHEMA,
        'critic_inputs_from':132,'critic_inputs_to':CRITIC_DIM,
        'new_input_weights_and_adam_moments':'zero',
        'actor_parameters_and_distribution':'retained_exactly',
        'parameter_source':'sampled_policy_params' if sampled_policy else 'learner.params',
        'startup_exploration_initialization':settings['initial_log_std'] if settings.get('actor_std_transform')=='phase' else None,
        'passing_exploration':'retained_source_distribution',
        'source_sampled_policy_id':saved['sampled_policy_id'] if sampled_policy else None,
        'optimizer':'reset_missing_matching_sampled_state' if sampled_policy else 'retained'}
