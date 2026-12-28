"""Task-defined gates/ranking, all evaluated on one contiguous training window."""

import numpy as np
from .spec import (STAGE_NAMES,SELF_AIR_STAGE,LAUNCH_STABLE_STAGE,FINAL_STAGE,is_preparation_stage,
                   uses_early_quality,is_full_task_stage,MOTION_LIMIT_METRICS,REHEARSAL_MOTION_FIELDS)

GATE_COUNT=7
GATE_RULE_VERSION=12


def gate_count(stage,settings=None):
    # Placed startup may have low transition bounces. Its episode success
    # already requires five consecutive in-band apices and centered sources.
    if stage==LAUNCH_STABLE_STAGE:return 4 if settings and settings['task'].get('launch_stable_hold_s',0)>0 else 2
    additional = len(settings['curriculum'].get('motion_limits', {})) if settings and is_full_task_stage(stage) else 0
    if settings and is_full_task_stage(stage) and settings['curriculum'].get('startup_center_final_gate',False):additional+=1
    return 4 if stage==SELF_AIR_STAGE else GATE_COUNT + additional


def window_statistics(records,stage,settings):
    cu=settings["curriculum"]
    size=cu["window_updates"][stage]
    records=records[-size:]
    sums={k:sum(np.asarray(r["metrics"][k]) for r in records) for k in records[0]["metrics"]}
    metrics={"task/window_episodes":float(sums["episodes"])}
    episodes=float(sums["episodes"])
    contiguous=all(b["update"]==a["update"]+1 for a,b in zip(records,records[1:]))
    complete=len(records)==size and episodes>=cu["minimum_episodes"] and contiguous
    preparation=is_preparation_stage(stage)
    stable_count=sums.get('startup_stable_apex_count',0.)
    evidence=(stable_count>0 and sums["self_center_count"]>0) if preparation else (np.all(sums["apex_count"]>0) and np.all(sums["center_count"]>0))
    startup_center=is_full_task_stage(stage) and cu.get('startup_center_final_gate',False)
    if startup_center:evidence=evidence and sums.get('self_center_count',0.)>0
    complete=complete and evidence
    complete=bool(complete and all(np.all(np.isfinite(v)) for v in sums.values()))
    success=float(sums["successes"])/episodes if episodes else None
    gates=[]
    def gate(name,value,threshold,passed):
        metrics[f"gates/{name}/valid"]=value is not None
        if value is not None:metrics[f"gates/{name}/value"]=float(value)
        if np.isscalar(threshold):metrics[f"gates/{name}/threshold"]=float(threshold)
        else:
            metrics[f"gates/{name}/lower_m"]=float(threshold[0]);metrics[f"gates/{name}/upper_m"]=float(threshold[1])
        metrics[f"gates/{name}/passed"]=bool(complete and passed)
        gates.append(bool(complete and passed))
    success_target=cu.get('final_success_rate',cu['success_rate']) if is_full_task_stage(stage) else cu['success_rate']
    gate("episode_success",success,success_target,success is not None and success>=success_target)
    band=cu["apex_bands_early"] if uses_early_quality(stage) else cu["apex_bands_middle"] if stage<6 else settings["task"]["apex_band_m"]
    fraction=cu["apex_fraction_early"] if uses_early_quality(stage) else cu["apex_fraction_middle"] if stage<6 else cu["apex_fraction_final"]
    center_limit=cu["center_early_m"] if uses_early_quality(stage) else cu["center_middle_m"] if stage<6 else cu["center_final_m"]
    apex_means=[];band_rates=[];center_means=[]
    for i,direction in enumerate(("right_self",) if preparation else ("right_to_left","left_to_right")):
        n=stable_count if preparation else sums["apex_count"][i]
        total=sums.get('startup_stable_apex_sum',0.) if preparation else sums["apex_sum"][i]
        inside=sums.get('startup_stable_apex_in_band',0.) if preparation else sums["apex_in_band"][i]
        mean=float(total/n) if n else None
        rate=float(inside/n) if n else None
        if stage!=LAUNCH_STABLE_STAGE or settings['task'].get('launch_stable_hold_s',0)>0:
            gate(direction+"_apex_mean",mean,band,mean is not None and band[0]<=mean<=band[1])
            gate(direction+"_apex_band_fraction",rate,fraction,rate is not None and rate>=fraction)
        metrics[f"task/{direction}/flights"]=float(n)
        apex_means.append(mean);band_rates.append(rate)
    for i,arm in enumerate(("right",) if preparation else ("right","left")):
        n=sums["self_center_count"] if preparation else sums["center_count"][i]
        total=sums["self_center_sum"] if preparation else sums["center_sum"][i]
        mean=float(total/n) if n else None
        gate(arm+"_eccentricity_mean",mean,center_limit,mean is not None and mean<=center_limit)
        metrics[f"task/{arm}/contacts"]=float(n)
        center_means.append(mean)
    if startup_center:
        count=float(sums.get('self_center_count',0.))
        mean=float(sums['self_center_sum'])/count if count else None
        gate('startup_self_eccentricity_mean',mean,cu['center_final_m'],mean is not None and mean<=cu['center_final_m'])
        metrics['task/startup/self_contacts']=count
        if mean is not None:metrics['task/startup/self_center_mean_m']=mean
        center_means.append(mean)
    if is_full_task_stage(stage):
        for name, limit in cu.get('motion_limits', {}).items():
            numerator, denominator, scale = MOTION_LIMIT_METRICS[name]
            value = None
            if numerator in sums and sums.get(denominator,0.)>0:
                value = scale * float(np.sqrt(sums[numerator]/sums[denominator]))
            gate(name, value, limit, value is not None and value <= limit)
    rank=None
    if complete:
        rank=(float(stage),sum(gates)/gate_count(stage,settings),success,min(band_rates),-max(center_means),
              -sum(abs(h-settings["task"]["apex_target_m"]) for h in apex_means))
    if success is not None:metrics["task/episode_success_rate"]=success
    if episodes and "episode_handoffs_sum" in sums:
        metrics["task/episode_handoffs_mean"]=float(sums["episode_handoffs_sum"])/episodes
        metrics["task/episode_handoffs_max"]=float(max(r["metrics"]["episode_handoffs_max"] for r in records))
    if "departures" in sums:
        for i,arm in enumerate(("right","left")):
            n=float(sums["departures"][i])
            metrics[f"task/{arm}/departures"]=n
            if n:
                metrics[f"task/{arm}/departure_velocity_error_mean_m_s"]=float(sums["departure_error_sum"][i])/n
                metrics[f"task/{arm}/departure_quality_mean"]=float(sums["departure_quality_sum"][i])/n
    if "passing_departures" in sums:
        for i,arm in enumerate(("right","left")):
            n=float(sums["passing_departures"][i])
            metrics[f"task/{arm}/passing_departures"]=n
            if n:
                metrics[f"task/{arm}/passing_departure_velocity_error_mean_m_s"]=float(sums["passing_departure_error_sum"][i])/n
                metrics[f"task/{arm}/passing_departure_quality_mean"]=float(sums["passing_departure_quality_sum"][i])/n
                if "passing_departure_exit_offset_sum" in sums:
                    metrics[f"task/{arm}/passing_departure_exit_offset_mean_m"]=float(sums["passing_departure_exit_offset_sum"][i])/n
                if "passing_departure_center_quality_sum" in sums:
                    metrics[f"task/{arm}/passing_source_center_quality_mean"]=float(sums["passing_departure_center_quality_sum"][i])/n
    if 'passing_ballistic_departures' in sums:
        for i,arm in enumerate(('right','left')):
            n=float(sums['passing_ballistic_departures'][i]);prefix='task/'+arm+'/'
            metrics[prefix+'ballistic_departures']=n
            if n:
                metrics[prefix+'departure_predicted_apex_mean_m']=float(sums['passing_predicted_apex_sum'][i])/n
                metrics[prefix+'departure_face_quality_mean']=float(sums['passing_departure_face_quality_sum'][i])/n
            valid=float(sums['passing_landing_valid_count'][i])
            metrics[prefix+'departure_landing_predictions']=valid
            if valid:metrics[prefix+'departure_landing_error_mean_m']=float(sums['passing_landing_error_sum'][i])/valid
        first=float(sums['first_pass_departure_count'])
        metrics['task/first_pass/departures']=first
        if first:metrics['task/first_pass/predicted_apex_mean_m']=float(sums['first_pass_predicted_apex_sum'])/first
    initial=float(sums.get('first_pass_trajectory_count',0.))
    self_departures=float(sums.get('self_departure_lateral_error_count',0.))
    guided_self=float(sums.get('self_ballistic_departures',0.))
    if 'self_ballistic_departures' in sums:
        metrics['task/right_self/ballistic_departures']=guided_self
    if guided_self:
        metrics['task/right_self/departure_predicted_apex_mean_m']=float(sums['self_departure_predicted_apex_sum']/guided_self)
        metrics['task/right_self/departure_nominal_xy_error_mean_m']=float(sums['self_departure_nominal_xy_error_sum']/guided_self)
        valid=float(sums['self_departure_landing_valid_count'])
        metrics['task/right_self/departure_landing_valid_fraction']=valid/guided_self
        if valid:metrics['task/right_self/departure_landing_error_mean_m']=float(sums['self_departure_landing_error_sum']/valid)
    if 'self_departure_lateral_error_count' in sums:
        metrics['task/right_self/departure_lateral_error_samples']=self_departures
    if self_departures:
        metrics['task/right_self/departure_lateral_velocity_error_rms_m_s']=float(np.sqrt(
            sums['self_departure_lateral_velocity_error_squared_sum']/self_departures))
    if initial:
        valid=float(sums['first_pass_trajectory_landing_valid_count'])
        metrics['task/first_pass/trajectory_guided_departures']=initial
        metrics['task/first_pass/trajectory_landing_valid_fraction']=valid/initial
        if valid:
            metrics['task/first_pass/trajectory_landing_error_mean_m']=float(sums['first_pass_trajectory_landing_error_sum'])/valid
    if 'initial_handoff_apex_count' in sums:
        for sender,label in enumerate(('right_to_left','left_to_right')):
            prefix='task/first_round_trip/'+label+'/'
            count=float(sums['initial_handoff_apex_count'][sender])
            metrics[prefix+'completed_flights']=count
            if count:
                metrics[prefix+'apex_mean_m']=float(sums['initial_handoff_apex_sum'][sender])/count
                metrics[prefix+'apex_band_fraction']=float(sums['initial_handoff_apex_in_band'][sender])/count
            receiver=1-sender
            contacts=float(sums['initial_handoff_center_count'][receiver])
            if contacts:
                metrics[prefix+'receiver_eccentricity_mean_m']=float(sums['initial_handoff_center_sum'][receiver])/contacts
    if "startup_stable_count" in sums and (preparation or is_full_task_stage(stage)):
        stable=float(sums["startup_stable_count"]);failed=float(sums["startup_failure_count"])
        metrics["task/startup/stable_confirmations"]=stable
        metrics["task/startup/failed_phases"]=failed
        if stable+failed:metrics["task/startup/stable_success_rate"]=stable/(stable+failed)
        if stable:metrics["task/startup/stable_time_mean_s"]=float(sums["startup_stable_time_sum_s"])/stable
        if stable_count:
            metrics['task/startup/stable_apex_mean_m']=float(sums['startup_stable_apex_sum']/stable_count)
            metrics['task/startup/stable_apex_band_fraction']=float(sums['startup_stable_apex_in_band']/stable_count)
        if 'preparation_hold_count' in sums:
            held=float(sums['preparation_hold_count']);failed_hold=float(sums['preparation_hold_failed_count'])
            metrics['task/startup/hold_completed_episodes']=held
            metrics['task/startup/hold_failed_episodes']=failed_hold
            if held:metrics['task/startup/hold_time_mean_s']=float(sums['preparation_hold_time_sum_s'])/held
    if "receiver_alignment_exposure_s" in sums:
        for i,arm in enumerate(("right","left")):
            exposure=float(sums["receiver_alignment_exposure_s"][i])
            metrics[f"task/{arm}/receiving_guidance_time_s"]=exposure
            if exposure:
                metrics[f"task/{arm}/receiving_normal_error_mean_deg"]=float(sums["receiver_alignment_angle_deg_s"][i])/exposure
    if "receiver_intercept_exposure_s" in sums:
        for i,arm in enumerate(("right","left")):
            exposure=float(sums["receiver_intercept_exposure_s"][i])
            metrics[f"task/{arm}/interception_valid_time_s"]=exposure
            metrics[f"task/{arm}/interception_invalid_time_s"]=float(sums["receiver_intercept_invalid_s"][i])
            if exposure:
                metrics[f"task/{arm}/interception_error_mean_m"]=float(sums["receiver_intercept_error_integral"][i])/exposure
    if "failed_flights" in sums:
        for i,arm in enumerate(("right","left")):
            # Closed flights only; outgoing flights still in the air are neither
            # failures nor prepaid successes. Initial reset catches are excluded.
            caught=float(sums["apex_count"][1-i]);failed=float(sums["failed_flights"][1-i])
            metrics[f"task/{arm}/receiving_flights_completed"]=caught
            metrics[f"task/{arm}/receiving_flights_failed"]=failed
            metrics[f"task/{arm}/flights_launched"]=float(sums["flights_launched"][i])
            if caught+failed:metrics[f"task/{arm}/receiving_flight_success_rate"]=caught/(caught+failed)
    for name,numerator,denominator in (("apex_mean_m","self_apex_sum","self_apex_count"),
        ("apex_band_fraction","self_apex_in_band","self_apex_count"),
        ("eccentricity_mean_m","self_center_sum","self_center_count")):
        n=float(sums[denominator])
        if n:metrics["task/right_self/"+name]=float(sums[numerator])/n
    if 'self_projected_center_sum' in sums and sums['self_center_count']>0:
        metrics['task/right_self/projected_eccentricity_mean_m']=float(sums['self_projected_center_sum']/sums['self_center_count'])
    for name,numerator,denominator in (
        ('first_apex_mean_m','self_first_apex_sum','self_first_apex_count'),
        ('subsequent_apex_mean_m','self_following_apex_sum','self_following_apex_count'),
        ('completed_flight_apex_mean_m','self_completed_height_sum','self_center_count'),
        ('completed_flight_time_mean_s','self_completed_time_sum_s','self_center_count'),
        ('source_eccentricity_mean_m','self_source_ecc_sum','self_center_count'),
        ('center_quality_per_completed_flight_time','self_center_quality_time_sum_s','self_completed_time_sum_s'),
        ('precision_height_quality_per_completed_flight_time','self_precision_height_quality_time_sum_s','self_completed_time_sum_s')):
        if numerator in sums and denominator in sums and sums[denominator]>0:
            metrics['task/right_self/'+name]=float(sums[numerator]/sums[denominator])
    departures=float(sums.get('startup_first_departure_count',0.))
    if departures:
        metrics['task/first_launch/departures']=departures
        metrics['task/first_launch/exit_offset_mean_m']=float(sums['startup_first_departure_exit_offset_sum'])/departures
        if settings['reward'].get('startup_first_departure_gain',0.)>0:
            metrics['task/first_launch/departure_quality_mean']=float(sums['startup_first_departure_quality_sum'])/departures
    n=float(sums.get("first_launch_apex_count",0.))
    if n:
        metrics["task/first_launch/apex_mean_m"]=float(sums["first_launch_apex_sum"])/n
        if not settings['task'].get('startup_apex_schedule_m',[]):
            metrics["task/first_launch/apex_band_fraction"]=float(sums["first_launch_apex_in_band"])/n
        metrics["task/first_launch/flights"]=n
    transition=float(sums.get('self_transition_apex_count',0.))
    if transition:
        metrics['task/startup/transition_apex_mean_m']=float(sums['self_transition_apex_sum'])/transition
        metrics['task/startup/transition_flights']=transition
    metrics["curriculum/window_complete"]=complete
    metrics["curriculum/gates_passed"]=sum(gates);metrics["curriculum/gates_total"]=gate_count(stage,settings)
    # Keep cohort-dependent single-update diagnostics, and also expose motion
    # on exactly the same contiguous window as success/height/centering.
    metrics.update(motion_statistics(sums,prefix='task/window/'))
    return metrics,complete,sum(gates),rank


def motion_statistics(totals,prefix="task/"):
    """Motion diagnostics use measured exposure, never an absent-state zero."""
    metrics={}
    contacts=float(totals.get('passing_contact_motion_count',0.))
    if contacts>0:
        for field,label,scale in (
            ('passing_contact_horizontal_velocity_squared_sum','contact_horizontal_velocity_rms_m_s',1.),
            ('passing_contact_angular_velocity_squared_sum','contact_angular_velocity_rms_deg_s',180./np.pi)):
            if field in totals:
                metrics[prefix+'passing/'+label]=scale*float(np.sqrt(float(totals[field])/contacts))
    for phase,denominator in (('startup','startup_left_motion_exposure_s'),
                              ('passing','passing_idle_motion_exposure_s')):
        exposure=float(totals.get(denominator,0.))
        numerator=phase+'_ball_spin_squared_s'
        if exposure>0 and numerator in totals:
            metrics[prefix+phase+'/ball_spin_rms_rad_s']=float(np.sqrt(float(totals[numerator])/exposure))
    if 'startup_left_motion_exposure_s' in totals:
        seconds=float(totals['startup_left_motion_exposure_s'])
        metrics[prefix+'startup/left_motion_exposure_s']=seconds
        if seconds>0:
            metrics[prefix+'startup/left_command_rms']=float(np.sqrt(float(totals['startup_left_command_squared_s'])/seconds))
            metrics[prefix+'startup/left_joint_velocity_rms_deg_s']=float(np.rad2deg(np.sqrt(float(totals['startup_left_velocity_squared_s'])/seconds)))
    if 'passing_idle_motion_exposure_s' in totals:
        seconds=float(totals['passing_idle_motion_exposure_s'])
        metrics[prefix+'passing/idle_motion_exposure_s']=seconds
        if seconds>0:
            for arm in ('right','left'):
                for part,label,scale in (('angular','angular_velocity_rms_deg_s',180./np.pi),
                                         ('horizontal','horizontal_velocity_rms_m_s',1.)):
                    field='passing_'+arm+'_'+part+'_velocity_squared_s'
                    if field in totals:
                        metrics[prefix+'passing/'+arm+'_'+label]=scale*float(np.sqrt(float(totals[field])/seconds))
            metrics[prefix+'passing/idle_angular_velocity_rms_deg_s']=float(np.rad2deg(np.sqrt(float(totals['passing_idle_angular_velocity_squared_s'])/seconds)))
            for field,label,scale in (
                ('passing_idle_linear_velocity_squared_s','idle_linear_velocity_rms_m_s',1.),
                ('passing_outward_angle_squared_s','outward_angle_rms_deg',180./np.pi)):
                if field in totals:
                    metrics[prefix+'passing/'+label]=scale*float(np.sqrt(float(totals[field])/seconds))
    seconds=float(totals.get('passing_waiting_motion_exposure_s',0.))
    if 'passing_waiting_motion_exposure_s' in totals:
        metrics[prefix+'passing/waiting_motion_exposure_s']=seconds
    if seconds>0:
        for field,label,scale in (
            ('passing_waiting_angular_velocity_squared_s','waiting_angular_velocity_rms_deg_s',180./np.pi),
            ('passing_waiting_linear_velocity_squared_s','waiting_linear_velocity_rms_m_s',1.)):
            if field in totals:
                metrics[prefix+'passing/'+label]=scale*float(np.sqrt(float(totals[field])/seconds))
    for denominator,fields in (
        ('passing_hold_exposure_s',(
            ('passing_hold_normal_change_squared_s','passing/hold_normal_change_rms_deg',180./np.pi),
            ('passing_hold_xy_excursion_squared_s','passing/hold_xy_excursion_rms_m',1.))),
        ('startup_early_motion_exposure_s',(
            ('startup_early_right_xy_squared_s','startup/early_right_xy_rms_m',1.),))):
        exposure=float(totals.get(denominator,0.))
        if exposure>0:
            for field,label,scale in fields:
                if field in totals:
                    metrics[prefix+label]=scale*float(np.sqrt(float(totals[field])/exposure))
    seconds=float(totals.get('startup_left_motion_exposure_s',0.))
    if seconds>0 and 'startup_left_displacement_squared_s' in totals:
        metrics[prefix+'startup/left_displacement_rms_m']=float(np.sqrt(float(totals['startup_left_displacement_squared_s'])/seconds))
    if seconds>0:
        for field,label,scale in (
            ('startup_right_angular_velocity_squared_s','right_angular_velocity_rms_deg_s',180./np.pi),
            ('startup_right_spin_velocity_squared_s','right_spin_velocity_rms_deg_s',180./np.pi),
            ('startup_right_normal_velocity_squared_s','right_normal_velocity_rms_deg_s',180./np.pi),
            ('startup_right_horizontal_velocity_squared_s','right_horizontal_velocity_rms_m_s',1.)):
            if field in totals:
                metrics[prefix+'startup/'+label]=scale*float(np.sqrt(float(totals[field])/seconds))
        if 'startup_racket_tilt_squared_s' in totals:
            for arm,value in zip(('right','left'),totals['startup_racket_tilt_squared_s']):
                metrics[prefix+'startup/'+arm+'_tilt_rms_deg']=float(np.rad2deg(np.sqrt(float(value)/seconds)))
    return metrics


def rehearsal_statistics(totals,stage,settings):
    """Current-update training diagnostics, excluded from advancement gates."""
    if 'rehearsal_episodes' not in totals:return {}
    metrics={}
    for anchor in sorted({row[1] for row in settings['curriculum'].get('rehearsal',[]) if row[0]==stage}):
        prefix='task/rehearsal/'+STAGE_NAMES[anchor]+'/'
        motion={key:totals['rehearsal_'+key][anchor] for key in REHEARSAL_MOTION_FIELDS
                if 'rehearsal_'+key in totals}
        metrics.update(motion_statistics(motion,prefix))
        n=float(totals['rehearsal_episodes'][anchor])
        metrics[prefix+'episodes']=n
        if n:metrics[prefix+'episode_success_rate']=float(totals['rehearsal_successes'][anchor])/n
        if 'rehearsal_failure_counts' in totals:
            for i,value in enumerate(totals['rehearsal_failure_counts'][anchor]):
                metrics[prefix+'failures/'+str(i)]=float(value)
        if is_preparation_stage(anchor):
            for name,numerator,denominator in (
                ('right_self/apex_mean_m','rehearsal_self_apex_sum','rehearsal_self_apex_count'),
                ('right_self/apex_band_fraction','rehearsal_self_apex_in_band','rehearsal_self_apex_count'),
                ('right_self/eccentricity_mean_m','rehearsal_self_center_sum','rehearsal_self_center_count'),
                ('startup/stable_apex_mean_m','rehearsal_startup_stable_apex_sum','rehearsal_startup_stable_apex_count'),
                ('startup/stable_apex_band_fraction','rehearsal_startup_stable_apex_in_band','rehearsal_startup_stable_apex_count')):
                if numerator in totals and denominator in totals and totals[denominator][anchor]>0:
                    metrics[prefix+name]=float(totals[numerator][anchor]/totals[denominator][anchor])
        else:
            for i,arm in enumerate(('right','left')):
                count=float(totals['rehearsal_center_count'][anchor,i])
                if count:metrics[prefix+arm+'_eccentricity_mean_m']=float(totals['rehearsal_center_sum'][anchor,i])/count
                count=float(totals['rehearsal_apex_count'][anchor,i])
                if count:
                    metrics[prefix+arm+'_apex_mean_m']=float(totals['rehearsal_apex_sum'][anchor,i])/count
                    metrics[prefix+arm+'_apex_band_fraction']=float(totals['rehearsal_apex_in_band'][anchor,i])/count
    return metrics
