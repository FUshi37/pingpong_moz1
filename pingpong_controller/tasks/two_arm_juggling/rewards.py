"""Event-settled flight rewards and bounded potential shaping (SI units)."""

import jax.numpy as jnp
from .spec import SELF_AIR_STAGE, LAUNCH_STABLE_STAGE, BRIDGE_STAGE, is_autonomous_stage, is_full_task_stage


def passing_apex_margin_cost(height,lower_bound,margin,gain):
    """Bounded cost below a passing-height margin, free above that margin.

    The caller settles this once at a real flight apex. A safety margin above
    the lower bound supplies feedback before a low flight loses catch credit;
    startup/self flights are excluded independently of their lift targets.
    """
    shortfall=jnp.maximum((lower_bound+margin-height)/margin,0.)
    squared=shortfall**2
    return gain*squared/(1.+squared)


def self_apex_target(flight_id,stage,task,*,departure=False):
    """V321 placed-start ramp; air starts and passing keep the steady target."""
    schedule=task.get('startup_apex_schedule_m',[])
    if not schedule:
        return jnp.asarray(task['apex_target_m'])
    index=jnp.maximum(flight_id-(0 if departure else 1),0)
    scheduled=jnp.asarray(schedule)[jnp.minimum(index,len(schedule)-1).astype(jnp.int32)]
    return jnp.where(is_autonomous_stage(stage),scheduled,task['apex_target_m'])


def startup_left_command_cost(physical_command,phase,rate):
    """Ask the policy itself to rest its left arm; never mask its output."""
    left=physical_command.reshape(2,7)[1]
    return jnp.where(phase==0,rate*jnp.mean(left**2),0.)


def startup_left_reference_cost(requested_velocity, reference_offset, velocity_limit, rate):
    """Charge continued integrated drift while allowing a slow correction."""
    reference_error = reference_offset / (.25 * velocity_limit)
    corrective_command = jnp.clip(-reference_error, -.35, .35)
    difference = requested_velocity - corrective_command
    return rate * jnp.mean(difference**2 + .25 * requested_velocity**2)


def idle_readiness_cost(phase,preparation_cost,angular_velocity,angular_scale,mode):
    """Retain startup preparation; reduce free-arm rotation during passing."""
    if mode=="phase_motion":
        motion=jnp.sum((angular_velocity/angular_scale)**2)
        return jnp.where(phase==0,preparation_cost,motion)
    return preparation_cost


def startup_left_motion_cost(position_error, joint_velocity, rate):
    """Soft penalty for drift and physical jitter about the prepared left arm."""
    displacement = jnp.linalg.norm(position_error)
    position_error_scaled = jnp.maximum(displacement - .005, 0.) / .025
    speed_squared = jnp.mean(jnp.square(joint_velocity / .35))
    position_cost = jnp.sqrt(1. + position_error_scaled**2) - 1.
    speed_cost = jnp.sqrt(1. + speed_squared) - 1.
    return rate * (.75 * position_cost + .25 * speed_cost)


def startup_left_quiet_credit(peak_displacement, mean_squared_velocity, eligible, gain):
    """Reward quiet physical startup once the enclosing task event succeeds."""
    position = jnp.maximum(peak_displacement - .005, 0.) / .035
    motion = jnp.maximum(mean_squared_velocity, 0.) / .35**2
    quality = 1. / (1. + position**2 + .4 * motion)
    return jnp.where(eligible, gain * quality, 0.)


def outward_tilt_cost(normal, sender, flight_age, rate, angular_velocity=None, travel_cost=0.):
    """Limit outward tilt after release while allowing natural follow-through."""
    inward_sign = jnp.where(sender == 0, 1., -1.)
    outward_angle = jnp.arctan2(-inward_sign * normal[0], normal[2])
    excess = jnp.maximum(outward_angle - jnp.deg2rad(3.), 0.) / jnp.deg2rad(8.)
    ramp = jnp.clip((flight_age - .08) / .06, 0., 1.)
    cost = rate * (excess**2 / (1. + excess**2))
    if travel_cost > 0:
        # Penalize travel farther outward, even if the paddle immediately
        # returns. Rotation back towards upright still has zero travel cost.
        direction_change = jnp.cross(angular_velocity, normal)
        planar_norm = normal[0]**2 + normal[2]**2
        outward_speed = -inward_sign * (
            normal[2] * direction_change[0] - normal[0] * direction_change[2]
        ) / jnp.maximum(planar_norm, .1)
        angle_gate = jnp.clip(outward_angle / jnp.deg2rad(3.), 0., 1.)
        excess_speed = jnp.clip(outward_speed, 0., 12.)
        cost += travel_cost * angle_gate * excess_speed / jnp.deg2rad(8.)
    return ramp**2 * (3. - 2. * ramp) * cost


def wrist_midline_approach_cost(margin_above_limit, rate, *, closing_speed_m_s=0., lookahead_s=0., width_m=.035):
    """A soft approach cost above the original whole-wrist hard margin."""
    predicted_margin = margin_above_limit - jnp.maximum(closing_speed_m_s, 0.) * lookahead_s
    fraction = jnp.clip(1. - predicted_margin / width_m, 0., 1.)
    return rate * fraction**2


def passing_inward_y_cost(ball_y, site_ys, nominal_y, phase, rate, deadband, scale):
    """Smooth quadratic-to-linear penalty when ball or paddles drift +Y toward torso in passing."""
    ball_err = jnp.maximum(ball_y - nominal_y - deadband, 0.) / scale
    site_err = jnp.maximum(jnp.max(site_ys) - nominal_y - deadband, 0.) / scale
    ball_cost = jnp.where(ball_err > 2., 4. + 4. * (ball_err - 2.), ball_err**2)
    site_cost = jnp.where(site_err > 2., 4. + 4. * (site_err - 2.), site_err**2)
    return jnp.where(phase == 1, rate * (0.65 * ball_cost + 0.35 * site_cost), 0.)


def passing_contact_center_excess_cost(eccentricity, weight, radius, scale):
    """Steep event-settled penalty for eccentric passing contacts, doubling slope beyond 40 mm."""
    excess = jnp.maximum(eccentricity - radius, 0.) / scale
    rim = jnp.maximum(eccentricity - 0.040, 0.) / 0.010
    return weight * (excess**2 + 2.0 * rim**2)


def passing_first_pass_idle_hold_cost(sites, racket_linear, phase, pass_started, next_arm, ball_vel_z, contact, rate, x_max_m):
    """Suppress Pass #1 idle Left-arm outward whip and pre-switch idle outward acceleration."""
    first_wait = (phase == 1) & ~pass_started & (next_arm == 0)
    pos_out = jnp.maximum(sites[1, 0] - x_max_m, 0.) / 0.015
    vel_out = jnp.maximum(racket_linear[1, 0], 0.) / 0.06
    vel_xy = jnp.maximum(jnp.linalg.norm(racket_linear[1, :2]) - 0.08, 0.) / 0.15
    c_first = pos_out**2 + 2.0 * vel_out**2 + 0.5 * vel_xy**2
    idle = 1 - next_arm
    out_sign = jnp.where(idle == 0, -1., 1.)
    pre_switch = (phase == 1) & pass_started & ((ball_vel_z < 0.) | contact[next_arm])
    v_whip = jnp.maximum(out_sign * racket_linear[idle, 0] - 0.06, 0.) / 0.10
    x_whip = jnp.maximum(out_sign * sites[idle, 0] - 0.225, 0.) / 0.020
    c_gen = 0.35 * (v_whip**2 + x_whip**2)
    return rate * (jnp.where(first_wait, c_first, 0.) + jnp.where(pre_switch, c_gen, 0.))


def passing_interception_xy_bonus(state, ball, velocity, site, normal, nominal, physics, reward, *,
                                  gravity_vec=None, air_drag=0.):
    """Heavy-tail positive XY interception bonus across all passing flights (never rewards flight shortening)."""
    eligible = (state.phase == 1) & state.flight_active & (state.flight_phase == 1) & ~jnp.any(state.contact)
    g_z = physics['gravity'] if gravity_vec is None else jnp.maximum(-gravity_vec[2], 1.0)
    g_xy = jnp.zeros(2, dtype=ball.dtype) if gravity_vec is None else gravity_vec[:2]
    offset = physics['ball_radius'] + physics['racket_half_thickness']
    catch_z = nominal[2] + offset * jnp.maximum(normal[2], 0.5)
    disc = velocity[2]**2 + 2.0 * g_z * (ball[2] - catch_z)
    t = (velocity[2] + jnp.sqrt(jnp.maximum(disc, 1e-8))) / g_z
    valid = (disc >= 0.0) & (t > 0.0) & (t <= 0.85) & jnp.isfinite(t)
    t_safe = jnp.where(valid, t, 0.0)
    spd = jnp.sqrt(jnp.sum(velocity**2) + 1e-12)
    drag_factor = jnp.maximum(1.0 - 0.5 * air_drag * spd * t_safe, 0.70)
    landing = ball[:2] + velocity[:2] * t_safe * drag_factor + 0.5 * g_xy * (t_safe**2)
    target_xy = jnp.where(valid, landing, ball[:2]) - offset * normal[:2]
    dist = jnp.sqrt(jnp.sum((site[:2] - target_xy)**2) + 1e-12)
    scale = reward.get('passing_interception_xy_scale_m', 0.030)
    quality = 0.5 / (1.0 + dist / scale) + 0.5 / (1.0 + (dist / (0.5 * scale))**2)
    return jnp.where(eligible, reward.get('passing_interception_xy_bonus_per_s', 0.0) * quality, 0.0)


def passing_interception_xy_cost(state, ball, velocity, site, normal, nominal, physics, reward, *,
                                 gravity_vec=None, air_drag=0.):
    """Non-saturating smooth linear-tail XY interception cost across all passing flights."""
    eligible = (state.phase == 1) & state.flight_active & (state.flight_phase == 1) & ~jnp.any(state.contact)
    g_z = physics['gravity'] if gravity_vec is None else jnp.maximum(-gravity_vec[2], 1.0)
    g_xy = jnp.zeros(2, dtype=ball.dtype) if gravity_vec is None else gravity_vec[:2]
    offset = physics['ball_radius'] + physics['racket_half_thickness']
    catch_z = nominal[2] + offset * jnp.maximum(normal[2], 0.5)
    disc = velocity[2]**2 + 2.0 * g_z * (ball[2] - catch_z)
    t = (velocity[2] + jnp.sqrt(jnp.maximum(disc, 1e-8))) / g_z
    valid = (disc >= 0.0) & (t > 0.0) & (t <= 0.85) & jnp.isfinite(t)
    t_safe = jnp.where(valid, t, 0.0)
    spd = jnp.sqrt(jnp.sum(velocity**2) + 1e-12)
    drag_factor = jnp.maximum(1.0 - 0.5 * air_drag * spd * t_safe, 0.70)
    landing = ball[:2] + velocity[:2] * t_safe * drag_factor + 0.5 * g_xy * (t_safe**2)
    target_xy = jnp.where(valid, landing, ball[:2]) - offset * normal[:2]
    dist = jnp.sqrt(jnp.sum((site[:2] - target_xy)**2) + 1e-12)
    deadband = reward.get('passing_interception_xy_deadband_m', 0.005)
    scale = reward.get('passing_interception_xy_scale_m', 0.020)
    excess = jnp.maximum(dist - deadband, 0.0) / scale
    shape = jnp.minimum(2.0 * (jnp.sqrt(1.0 + excess**2) - 1.0), 12.0)
    ramp = jnp.clip(state.flight_age / 0.04, 0.0, 1.0)
    return jnp.where(eligible, reward.get('passing_interception_xy_cost_per_s', 0.0) * ramp * shape, 0.0)


def waiting_racket_motion_cost(linear_velocity, angular_velocity, flight_age, rate, *, linear_scale=.15, angular_scale=1.):
    """Charge sustained sending-paddle motion after its natural follow-through."""
    translation = jnp.sqrt(1. + jnp.sum((linear_velocity / linear_scale)**2)) - 1.
    rotation = jnp.sqrt(1. + jnp.sum((angular_velocity / angular_scale)**2)) - 1.
    ramp = jnp.clip((flight_age - .08) / .06, 0., 1.)
    return rate * ramp**2 * (3. - 2. * ramp) * (translation + rotation)


def passing_quiet_contact_bonus(linear_velocity,angular_velocity,apex,source_ecc,arrival_ecc,
                                face_alignment,flight_s,valid_cross,settings,*,apex_target_m,
                                height_scale_m,center_scale_m,flight_limit_s,exempt_horizontal=False):
    """Reward a real, accurate handoff with a quiet receiving paddle.

    Credit scales with completed flight time, so more frequent short contacts
    cannot increase its rate. Vertical stroke velocity and absolute orientation
    are free; the retained flight and contact rewards still teach the ball path.
    """
    horizontal=jnp.where(exempt_horizontal,0.,jnp.maximum(jnp.sqrt(jnp.sum(linear_velocity[:2]**2)+1e-12)-.03,0.)/.075)
    angular=jnp.maximum(jnp.sqrt(jnp.sum(angular_velocity**2)+1e-12)-.1,0.)/.35
    motion=1./(1.+.5*(horizontal+angular))
    height=1./(1.+((apex-apex_target_m)/height_scale_m)**2)
    center=1./(1.+.5*((source_ecc/center_scale_m)**2+(arrival_ecc/center_scale_m)**2))
    quality=motion*height*center*jnp.clip(face_alignment,0.,1.)
    credit=settings['passing_quiet_contact_bonus_per_s']*jnp.clip(flight_s,0.,flight_limit_s)*quality
    return jnp.where(valid_cross,credit,0.)


def passing_stability_active(phase,handoffs,flight_id,start_handoffs=2):
    """Start stability at a declared handoff, or the first real departure.

    A zero threshold still exempts synthetic incoming/reset states: flight_id
    advances only on a genuine upward release. Initial catching preparation
    remains free; legacy configurations keep their two-handoff threshold.
    """
    progress=(flight_id>0) if start_handoffs==0 else (handoffs>=start_handoffs)
    return (phase==1)&progress


def receiver_normal_hold_eligible(state,stage,stability_active):
    """Mirror normals after a vertical start has completed its first round trip.

    A vertical first catch changes lateral momentum from zero to one pass;
    the opposite arm must reverse it. Equal mirrored impact normals are not
    a valid bootstrap constraint. Sending-paddle hold/motion costs are separate.
    """
    vertical_start=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
    return (stability_active&(jnp.logical_not(vertical_start)|(state.handoffs>=2))
            &state.flight_active&(state.flight_phase==1)&~jnp.any(state.contact))


def bootstrap_cycle_motion_eligible(state,stage,settings):
    """Let a vertical start establish its first return before cycle shaping.

    Only the full-cycle speed cost is deferred. Sending-paddle release-pose
    hold, settled waiting motion, outward tilt and all motion statistics keep
    their original eligibility, including during this bootstrap interval.
    """
    vertical_start=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
    return jnp.logical_not(vertical_start)|(state.handoffs>=settings.get('bootstrap_cycle_stability_start_handoffs',0))


def passing_receiver_normal_hold_cost(normal,release_normal,eligible,settings):
    """Match the other arm's actual release geometry through reward alone.

    Reflection across the robot's sagittal plane maps a real opposite-arm
    departure to this receiving arm. No fixed passing angle, desired action,
    joint posture, additional reward memory or execution constraint is used.
    """
    other=release_normal*jnp.array([-1.,1.,1.])
    angle=jnp.arctan2(jnp.sqrt(jnp.sum(jnp.cross(normal,other)**2)+1e-12),jnp.dot(normal,other))
    excess=jnp.maximum(angle-jnp.deg2rad(settings['passing_impact_hold_normal_deadband_deg']),0.)
    excess/=jnp.deg2rad(settings['passing_impact_hold_normal_scale_deg'])
    return jnp.where(eligible,settings.get('passing_receiver_normal_hold_cost_per_s',0.)*excess**2,0.)


def passing_impact_hold_cost(position,normal,release_position,release_normal,eligible,settings,*,rate=None):
    """Keep the sending paddle near its own release pose, leaving Z free.

    A stopped upright reset still costs reward. No absolute passing tilt is
    imposed, and a rapid reset cannot escape by finishing before a speed ramp.
    """
    cross=jnp.cross(normal,release_normal)
    angle=jnp.arctan2(jnp.sqrt(jnp.sum(cross**2)+1e-12),jnp.dot(normal,release_normal))
    angular=jnp.maximum(angle-jnp.deg2rad(settings['passing_impact_hold_normal_deadband_deg']),0.)
    angular/=jnp.deg2rad(settings['passing_impact_hold_normal_scale_deg'])
    distance=jnp.sqrt(jnp.sum((position[:2]-release_position[:2])**2)+1e-12)
    translation=jnp.maximum(distance-settings['passing_impact_hold_xy_deadband_m'],0.)/settings['passing_impact_hold_xy_scale_m']
    growth=lambda value:2.*(jnp.sqrt(1.+value**2)-1.)
    cost=.5*(growth(angular)+growth(translation))
    weight=settings['passing_impact_hold_cost_per_s'] if rate is None else rate
    return jnp.where(eligible,weight*cost,0.)


def cycle_stability_cost(linear_velocity,angular_velocity,normal,target_normal,rate,*,linear_tail=False,orientation_weight=.5,quadratic=False):
    """Prefer steady tilt and XY throughout a cycle; leave vertical strokes free.

    The V321 velocity deadbands/scales are retained. The optional smooth
    linear tail keeps feedback on large motion; the optional quadratic shape
    charges faster execution of the same motion more heavily. Passing can disable the
    absolute orientation term while retaining full angular speed, including
    yaw. Z strokes remain free.
    """
    xy=jnp.maximum(jnp.linalg.norm(linear_velocity[...,:2],axis=-1)-.03,0.)/.075
    spin=jnp.maximum(jnp.linalg.norm(angular_velocity,axis=-1)-.1,0.)/.35
    if quadratic:
        growth=lambda value:value**2
    else:
        growth=(lambda value:2.*(jnp.sqrt(1.+value**2)-1.)) if linear_tail else (lambda value:value**2/(1.+value**2))
    cost=.25*growth(xy)+.25*growth(spin)
    if orientation_weight>0:
        tilt=jnp.linalg.norm(normal-target_normal,axis=-1)/jnp.deg2rad(2.)
        cost+=orientation_weight*growth(tilt)
    return rate*jnp.mean(cost)


def cycle_motion_cost_parts(linear_velocity,angular_velocity,rate,*,angular_multiplier=1.,linear_tail=False,quadratic=False,
                            xy_deadband=.03,xy_scale=.075,angular_deadband=.1,angular_scale=.35):
    """Price XY and rotation separately, with no pose target or vertical cost.

    A shared multiplier permits less XY motion to pay for more rotation.
    Return actual weighted contributions so that this trade is observable.
    Unit angular multiplier retains the motion-only legacy objective.
    """
    xy=jnp.maximum(jnp.linalg.norm(linear_velocity[...,:2],axis=-1)-xy_deadband,0.)/xy_scale
    spin=jnp.maximum(jnp.linalg.norm(angular_velocity,axis=-1)-angular_deadband,0.)/angular_scale
    def growth(value):
        squared=value**2
        smooth=2.*(jnp.sqrt(1.+squared)-1.) if linear_tail else squared/(1.+squared)
        return jnp.where(quadratic,squared,smooth)
    return .25*rate*jnp.stack((jnp.mean(growth(xy)),angular_multiplier*jnp.mean(growth(spin))))


def startup_right_stability_components(linear_velocity,angular_velocity,normal,phase,settings):
    """Price actual startup motion with V321's angular and flatness shapes.

    The three coefficients are the effective per-second weights, without the
    quarter/half factors of the legacy blended cost. Vertical strokes are free;
    the world-up objective ends when passing begins.
    """
    def motion_shape(value):
        return jnp.where(value>2.,4.+4.*(value-2.),value**2)
    ang_deadband=settings.get('startup_right_angular_deadband_rad_s',.1)
    ang_scale=settings.get('startup_right_angular_scale_rad_s',.35)
    hrz_deadband=settings.get('startup_right_horizontal_deadband_m_s',.03)
    hrz_scale=settings.get('startup_right_horizontal_scale_m_s',.075)
    angular=jnp.maximum(jnp.linalg.norm(angular_velocity)-ang_deadband,0.)/ang_scale
    tilt=jnp.arccos(jnp.clip(normal[2],-1.+1e-7,1.-1e-7))
    flatness=jnp.maximum(tilt-jnp.deg2rad(.25),0.)/jnp.deg2rad(.75)
    horizontal=jnp.maximum(jnp.linalg.norm(linear_velocity[:2])-hrz_deadband,0.)/hrz_scale
    components=jnp.stack((
        settings.get('startup_right_angular_cost_per_s',0.)*motion_shape(angular),
        settings.get('startup_right_flatness_cost_per_s',0.)*motion_shape(flatness),
        settings.get('startup_right_horizontal_cost_per_s',0.)*2.*(jnp.sqrt(1.+horizontal**2)-1.)))
    return jnp.where(phase==0,components,jnp.zeros(3))


def passing_ball_spin_cost(spin,phase,handoffs,settings):
    """Discourage the high-spin orbit that demands transverse corrections.

    The deadband allows the alternating spin of a fixed tilted paddle. Startup
    and the first handoff remain governed by their existing flight rewards.
    """
    excess=jnp.maximum(jnp.linalg.norm(spin)-settings['passing_ball_spin_deadband_rad_s'],0.)
    excess/=settings['passing_ball_spin_scale_rad_s']
    shape=jnp.where(excess>2.,4.+4.*(excess-2.),excess**2)
    return jnp.where((phase==1)&(handoffs>=2),settings['passing_ball_spin_cost_per_s']*shape,0.)


def startup_ball_spin_cost(spin,phase,settings):
    """Prefer a low-spin self-juggle without constraining transition height."""
    excess=jnp.maximum(jnp.linalg.norm(spin)-settings['startup_ball_spin_deadband_rad_s'],0.)
    excess/=settings['startup_ball_spin_scale_rad_s']
    shape=jnp.where(excess>2.,4.+4.*(excess-2.),excess**2)
    return jnp.where(phase==0,settings['startup_ball_spin_cost_per_s']*shape,0.)


def bootstrap_departure_spin_cost(spin,settings):
    """Price excess emitted spin once, independently of either flight's time.

    The caller selects the first two real passing releases. Reuse the native
    low-spin deadband and smooth quadratic/linear tail; no paddle pose or
    desired spin axis is supplied.
    """
    excess=jnp.maximum(jnp.linalg.norm(spin)-settings['passing_ball_spin_deadband_rad_s'],0.)
    excess/=settings['passing_ball_spin_scale_rad_s']
    shape=jnp.where(excess>2.,4.+4.*(excess-2.),excess**2)
    return settings.get('bootstrap_departure_spin_cost',0.)*shape


def self_contact_center_excess_cost(eccentricity,weight,radius,scale):
    """Independent physical-contact error, including failed right self catches."""
    excess=jnp.maximum(eccentricity-radius,0.)/scale
    return weight*excess**2


def startup_xy_anchor_cost(position_error,phase,confirmed_hits,early_hits,early_rate,late_rate,deadband,scale):
    """V321-style startup XY anchoring, including the placed contact stroke.

    Vertical position and velocity are free. The quadratic central region has
    a continuous linear tail beyond two scales, preserving recovery feedback.
    Passing uses its own inward pose and never receives this startup anchor.
    """
    error=jnp.maximum(jnp.linalg.norm(position_error[...,:2],axis=-1)-deadband,0.)/scale
    shape=jnp.where(error>2.,4.+4.*(error-2.),error**2)
    rate=jnp.where(confirmed_hits<=early_hits,early_rate,late_rate)
    return jnp.where(phase==0,rate*shape,0.)


def startup_reference_height_cost(height,nominal_height,phase,rate,deadband,scale,*,upward_only=False):
    """Discourage a raised control reference while leaving a free Z stroke.

    This prices the paddle reference, never the ball apex. The policy can use
    the whole free band for a legitimate stroke; passing has no such target.
    """
    difference=height-nominal_height
    distance=jnp.where(upward_only,difference,jnp.abs(difference))
    error=jnp.maximum(distance-deadband,0.)/scale
    shape=jnp.where(error>2.,4.+4.*(error-2.),error**2)
    return jnp.where(phase==0,rate*shape,0.)


def startup_height_barrier_cost(height,velocity,phase,lower,upper,rate,margin,lookahead):
    """Price outward reference requests before projection discards them."""
    predicted=height+velocity*lookahead
    low=jnp.maximum(lower+margin-jnp.minimum(height,predicted),0.)/margin
    high=jnp.maximum(jnp.maximum(height,predicted)-(upper-margin),0.)/margin
    return jnp.where(phase==0,rate*(low**2+high**2),0.)


def passing_height_margin_cost(heights,velocities,phase,lower,upper,rate,margin,lookahead,*,reference_heights=None):
    """Price actual paddles approaching workspace edges; leave interior Z free.

    The rate applies to each paddle, with no prepared height or orientation
    target. Reuse the established edge shape while keeping startup untouched.
    """
    costs=startup_height_barrier_cost(heights,velocities,0,lower,upper,rate,margin,lookahead)
    if reference_heights is not None:
        # The integrated command leads the RMP and its delayed position loop.
        # Take the larger price for each arm so a shared risk pays once.
        reference_costs=startup_height_barrier_cost(
            reference_heights,jnp.zeros_like(reference_heights),0,lower,upper,rate,margin,0.)
        costs=jnp.maximum(costs,reference_costs)
    return jnp.where(phase==1,jnp.sum(costs),0.)


def self_apex_event_reward(height,target,gain,scale,observed_age_s,reference_age_s):
    """Settle at the real apex, weighted only by already-observed flight time.

    Normalization uses the fixed nominal catch height, never actual paddle
    height. Raising the paddle to collect more short flights cannot increase
    this credit per airborne second.
    """
    error=(height-target)/scale
    return gain*(observed_age_s/reference_age_s)*(2./(1.+error**2)-1.)


def passing_joint_readiness_cost(q,reference,phase,handoffs,scale,rate):
    """Keep the arm configuration near a comfortable, inward-tilted pose.

    A paddle pose alone leaves redundant joints free to drift toward the
    torso. This reference is distinct from the horizontal startup pose and
    applies to both arm roles only after the first genuine round trip.
    """
    squared=jnp.square((q-reference)/scale)
    return jnp.where((phase==1)&(handoffs>=2),rate*jnp.mean(squared/(1.+squared)),0.)


def waiting_racket_site_target(nominal_site, normal, physics):
    """Put the tilted face center beneath the shared nominal ball target."""
    distance=physics['ball_radius']+physics['racket_half_thickness']
    return nominal_site+jnp.array([0.,0.,distance])-distance*normal


def waiting_racket_pose_cost(position_error, normal, target_normal, flight_age, rate):
    """Prefer a centered catch pose and ballistic passing normal."""
    position_squared=jnp.sum(position_error**2)
    normal_squared=jnp.sum((normal-target_normal)**2)
    translation=position_squared/(.03**2+position_squared)
    orientation=normal_squared/(.15**2+normal_squared)
    ramp=jnp.clip((flight_age-.08)/.06,0.,1.)
    return rate*ramp**2*(3.-2.*ramp)*(translation+2.*orientation)


def startup_progress_eligible(state,stage,upward_velocity):
    """Credit the placed launch, closing at its first real return.

    Later self flights must improve through their own flight rewards. Letting
    them fill this record removes the incentive to raise the initial launch.
    The post-contact flight_active flag closes it before a second departure.
    """
    first=jnp.logical_not(state.launched)|((state.flight_id==1)&state.flight_active)
    return is_autonomous_stage(stage)&(state.phase==0)&first&(upward_velocity>0)


def startup_lift_progress(peak,predicted,placed,apex,eligible,gain,position_quality=1.,velocity_fraction=0.,*,height_eligible=True):
    """Bounded record of aligned height or actual upward ball velocity.

    Contact settling can lower the ball before its first small upward impulse.
    Its linear velocity fraction still supplies progress below the reset height;
    the same record limits all height/velocity attempts to one gain per episode.
    """
    lift=jnp.where(height_eligible,jnp.clip((predicted-placed)/(apex-placed),0.,1.),0.)
    progress=jnp.maximum(lift,jnp.clip(velocity_fraction,0.,1.))*jnp.clip(position_quality,0.,1.)
    next_peak=jnp.maximum(peak,jnp.where(eligible,progress,0.))
    return next_peak,gain*(next_peak-peak)


def startup_preparation_progress(reference_height,ball,site,normal,held,phase,launched,stage,nominal,physics,reward):
    """Reserve part of the launch budget for a centered preparatory stroke.

    This is an optional reward preference, not a trajectory or pose command.
    A direct clean launch can still earn the entire impulse/departure budget.
    """
    offset=ball-site;axial=jnp.dot(offset,normal)
    tangent=offset-normal*axial
    centered=jnp.exp(-.5*jnp.sum(tangent**2)/reward['startup_first_departure_center_scale_m']**2)
    face=(axial>0)&(jnp.abs(axial-physics['ball_radius']-physics['racket_half_thickness'])<.005)
    depth=jnp.clip((nominal[2]-reference_height)/reward['startup_preparation_depth_m'],0.,1.)
    eligible=is_autonomous_stage(stage)&(phase==0)&jnp.logical_not(launched)&held&face
    return jnp.where(eligible,reward.get('startup_preparation_fraction',0.)*depth*centered,0.)


def startup_prelaunch_request_cost(vertical_velocity,preparation_peak,phase,launched,stage,reward):
    """Price upward requests immediately, before an optional preparatory stroke.

    The acquired air-catching policy initially requests a strong upward carry.
    A height cost is delayed, and a below-nominal record gives it no local cue.
    This cost reads the unprojected request; the existing centered preparation
    record continuously releases it. Downward requests are free. Nothing here
    specifies an angle, commands a stroke, or constrains a detached flight.
    """
    fraction=reward.get('startup_preparation_fraction',0.)
    unprepared=1.-jnp.clip(preparation_peak/jnp.maximum(fraction,1e-8),0.,1.)
    error=jnp.maximum(vertical_velocity,0.)/reward['startup_prelaunch_request_scale_m_s']
    shape=jnp.where(error>2.,4.+4.*(error-2.),error**2)
    eligible=is_autonomous_stage(stage)&(phase==0)&jnp.logical_not(launched)
    return jnp.where(eligible,reward['startup_prelaunch_request_cost_per_s']*unprepared*shape,0.)


def startup_physical_launch_components(linear_velocity,ball_velocity,xy_error,departures,elapsed,phase,stage,reward):
    """V321's physical launch cue and lateral stabilization, in reward/second.

    The source helpers' hashes match V321's frozen source manifest. The
    vertical score is signed and bounded; it sets no downward prerequisite.
    Autonomous startup alone uses these terms, retaining air-self and passing
    rewards. Departure events supply the first-three-hit schedule here.
    """
    active=is_autonomous_stage(stage)&(phase==0)
    target=reward['startup_launch_velocity_target_m_s']
    launch=reward.get('startup_launch_velocity_per_s',0.)*jnp.clip(linear_velocity[2]/target,-1.,1.)
    launch=jnp.where((departures==0)&(elapsed<=reward['startup_launch_velocity_window_s']),launch,0.)
    rates=reward.get('startup_autonomous_xy_anchor_rates_per_s',[])
    anchor=jnp.asarray(0.)
    if rates:
        early=jnp.maximum(jnp.linalg.norm(xy_error)-.002,0.)/.020
        early_shape=jnp.where(early>2.,4.+4.*(early-2.),early**2)
        late=jnp.maximum(jnp.linalg.norm(xy_error)-.005,0.)/.020
        late_shape=jnp.sqrt(1.+late**2)-1.
        rate=jnp.where(departures==2,rates[1],rates[0])
        anchor=jnp.where(departures<=2,rate*early_shape,rates[2]*late_shape)
    racket_error=jnp.maximum(jnp.linalg.norm(linear_velocity[:2])-.03,0.)/.07
    ball_error=jnp.maximum(jnp.linalg.norm(ball_velocity[:2])-reward['startup_early_ball_xy_deadband_m_s'],0.)/reward['startup_early_ball_xy_scale_m_s']
    racket=reward.get('startup_early_racket_xy_cost_per_s',0.)*(jnp.sqrt(1.+racket_error**2)-1.)
    ball=reward.get('startup_early_ball_xy_cost_per_s',0.)*(jnp.sqrt(1.+ball_error**2)-1.)
    return jnp.where(active,jnp.stack((launch,anchor,jnp.where(departures<3,racket,0.),
                                      jnp.where(departures<3,ball,0.))),jnp.zeros(4))


def startup_first_departure_reward(ball,velocity,target,exit_squared,apex,eligible,physics,reward,max_time):
    """One bounded first-throw cue, paid only at a genuine upward departure.

    There is no incoming flight clock for a placed ball. Use a one-time
    budget and the transition apex; rim exits cannot collect this credit.
    """
    parts,_,_,valid,face,_=self_departure_qualities(ball,velocity,target,0.,exit_squared,
        apex,physics,reward,max_time)
    center=jnp.exp(-.5*exit_squared/reward['startup_first_departure_center_scale_m']**2)
    quality=face*center*(.25*parts[0]+.75*parts[1])
    return jnp.where(eligible&valid,reward.get('startup_first_departure_gain',0.)*quality,0.)


def preparation_precision_credit(base,mean_eccentricity,target,fraction,scale):
    """Prefer the declared precision target within an already stable window.

    The caller alone gates payment on genuine stability. Credit never exceeds
    the existing completion bonus; early placed-launch heights are absent.
    """
    excess=jnp.maximum(mean_eccentricity-target,0.)/scale
    return base*(1.-fraction*(1.-jnp.exp(-excess**2)))


def preparation_launch_quality_reward(first_height,succeeded,stage,apex,gain,scale):
    """First-apex quality paid only after genuine placed preparation success.

    Keep the base success bonus intact: even a low first launch followed by
    stable self flights must outrank farming guidance until a failed timeout.
    The heavy tail supplies a gradient from low launches without paying for
    an uncaught throw, a synthetic delivery or a failed episode.
    """
    valid=jnp.isfinite(first_height)&(first_height>0)
    height=jnp.where(valid,first_height,apex)
    quality=1/(1+((height-apex)/scale)**2)
    return jnp.where(succeeded&(stage==LAUNCH_STABLE_STAGE)&valid,gain*quality,0.)


def nominal_flight_velocity(ball,target,apex,gravity,minimum_rise):
    """Ballistic outgoing velocity for a real launch towards the next receiver."""
    vz=jnp.sqrt(2*gravity*jnp.maximum(apex-ball[2],minimum_rise))
    disc=vz*vz+2*gravity*(ball[2]-target[2])
    duration=(vz+jnp.sqrt(jnp.maximum(disc,0)))/gravity
    duration=jnp.maximum(duration,1e-4)
    return jnp.concatenate([(target[:2]-ball[:2])/duration,jnp.atleast_1d(vz)]),duration


def departure_velocity_quality(ball,velocity,target,apex,physics,reward,*,passing=False):
    """Measure outgoing quality without charging an avoidable contact penalty."""
    desired,duration=nominal_flight_velocity(ball,target,apex,physics["gravity"],reward["departure_minimum_rise_m"])
    scale=jnp.asarray(reward["departure_velocity_scale_m_s"])
    capture=jnp.where(passing,reward.get('passing_departure_xy_scale_m',0.),reward.get('self_departure_xy_scale_m',0.))
    # Match lateral tolerance to the landing target and this flight's duration.
    # A broad discovery speed scale can otherwise give near-perfect credit to
    # a pass missing its nominal point by several racket radii.
    scale=scale.at[:2].set(jnp.where(capture>0,capture/duration,scale[:2]))
    error=jnp.sum(((velocity-desired)/scale)**2)
    return 1/(1+error),jnp.linalg.norm(velocity-desired)


def ballistic_departure_qualities(ball,velocity,target,source_ecc,exit_squared,source_quality,
                                  apex,physics,reward,max_time,*,gravity_vec=None):
    """Independent outgoing height, landing and centering feedback.

    These are auxiliary predictions after a real release, never handoff credit.
    Flight time here predicts the landing only; the caller weights reward by
    the already observed incoming flight time, including on failed passes.
    """
    gravity=physics['gravity'] if gravity_vec is None else jnp.maximum(-gravity_vec[2],1.)
    predicted_apex=ball[2]+jnp.maximum(velocity[2],0.)**2/(2*gravity)
    height=1/(1+((predicted_apex-apex)/reward['final_departure_height_scale_m'])**2)
    disc=velocity[2]**2+2*gravity*(ball[2]-target[2])
    duration=(velocity[2]+jnp.sqrt(jnp.maximum(disc,1e-8)))/gravity
    valid=(velocity[2]>0)&(disc>=0)&(duration>0)&(duration<=max_time)&jnp.isfinite(duration)
    safe_time=jnp.where(valid,duration,0.)
    landing=ball[:2]+velocity[:2]*safe_time
    if gravity_vec is not None:
        landing=landing+0.5*gravity_vec[:2]*safe_time**2
    error=jnp.linalg.norm(landing-target[:2])
    landing_quality=jnp.where(valid,1/(1+(error/reward['final_departure_landing_scale_m'])**2),0.)
    # A ball fully over the face receives unattenuated discovery feedback.
    # Fade over one ball radius toward the rim; edge-only height farming gets
    # no height/landing credit, while precise centering remains its own term.
    radial=jnp.maximum(jnp.maximum(source_ecc,0.),jnp.sqrt(jnp.maximum(exit_squared,1e-12)))
    face=jnp.clip((physics['racket_radius']-radial)/physics['ball_radius'],0.,1.)
    forward_fraction=reward.get('final_departure_forward_fraction',0.)
    desired,_=nominal_flight_velocity(ball,target,apex,gravity,reward['departure_minimum_rise_m'])
    offset=target[:2]-ball[:2]
    forward_speed=jnp.dot(velocity[:2],offset)/jnp.maximum(jnp.linalg.norm(offset),1e-6)
    forward=jnp.where(forward_fraction>0,jnp.clip(forward_speed/jnp.maximum(
        forward_fraction*jnp.linalg.norm(desired[:2]),1e-6),0.,1.),1.)
    qualities=jnp.array([jnp.where(velocity[2]>0,height*face*forward,0.),landing_quality*face,source_quality])
    return qualities,predicted_apex,error,valid,face


def self_departure_qualities(ball,velocity,target,source_ecc,exit_squared,apex,physics,reward,max_time):
    """Independent self-height/landing/contact guidance after a real release.

    No fixed racket attitude is supplied. Measured incoming flight time is
    applied by the event caller; predicted airtime never weights the credit.
    The self-return has no passing-direction gate. An optional face floor
    keeps trajectory feedback available after real rim rebounds; actual
    contact centering remains priced separately by the event caller.
    """
    center=1/(1+.5*(source_ecc**2+exit_squared)/reward['self_center_scale_m']**2)
    gravity=physics['gravity']
    predicted=ball[2]+jnp.maximum(velocity[2],0.)**2/(2*gravity)
    height=1/(1+((predicted-apex)/reward['self_departure_height_scale_m'])**2)
    disc=velocity[2]**2+2*gravity*(ball[2]-target[2])
    duration=(velocity[2]+jnp.sqrt(jnp.maximum(disc,1e-8)))/gravity
    valid=(velocity[2]>0)&(disc>=0)&(duration>0)&(duration<=max_time)&jnp.isfinite(duration)
    landing=ball[:2]+velocity[:2]*jnp.where(valid,duration,0.)
    squared=jnp.sum((landing-target[:2])**2)
    # Keep the squared error in the quality path: norm'(0) otherwise yields
    # NaNs even though the squared radial kernel has a finite derivative.
    error=jnp.where(squared>0,jnp.sqrt(jnp.maximum(squared,1e-16)),0.)
    # Teach XY at the requested apex's nominal return time. Using measured
    # vz here lets a lower arc reduce XY error, opposing height feedback.
    nominal_duration=2*jnp.sqrt(2*jnp.maximum(apex-target[2],reward['departure_minimum_rise_m'])/gravity)
    nominal_squared=jnp.sum((ball[:2]+velocity[:2]*nominal_duration-target[:2])**2)
    landing_quality=1/(1+nominal_squared/reward['self_departure_landing_scale_m']**2)
    nominal_error=jnp.where(nominal_squared>0,jnp.sqrt(jnp.maximum(nominal_squared,1e-16)),0.)
    radial=jnp.maximum(jnp.maximum(source_ecc,0.),jnp.sqrt(jnp.maximum(exit_squared,1e-12)))
    face=jnp.clip((physics['racket_radius']-radial)/physics['ball_radius'],0.,1.)
    floor=reward.get('self_departure_face_floor',0.)
    coverage=floor+(1.-floor)*face
    return jnp.array([jnp.where(velocity[2]>0,height*coverage,0.),landing_quality*coverage,center]),predicted,error,valid,face,nominal_error


def departure_height_error_cost(predicted_apex,apex,incoming_duration,rate,scale,maximum_squared_error):
    """Bounded tracking cost with a slope throughout the low first-pass basin."""
    return -rate*incoming_duration*jnp.minimum(((predicted_apex-apex)/scale)**2,maximum_squared_error)


def self_departure_lateral_error_cost(ball,velocity,target,apex,physics,reward,incoming_duration):
    """Bounded self-return XY error, independent of the measured vertical speed.

    The nominal catch height and target apex fix the flight time. Horizontal
    error has no dependence on measured ball height or vertical velocity, so
    changing the actual apex cannot reduce it. The caller supplies only
    already observed incoming time and a genuine upward self-release event.
    """
    _,duration=nominal_flight_velocity(target,target,apex,physics['gravity'],reward['departure_minimum_rise_m'])
    error=(ball[:2]+velocity[:2]*duration-target[:2])/reward['self_departure_lateral_error_scale_m']
    squared=jnp.sum(error**2)
    return -reward.get('self_departure_lateral_error_per_s',0.)*incoming_duration*jnp.minimum(
        squared,reward['self_departure_lateral_error_cap'])


def bootstrap_return_xy_cost(ball,velocity,source,target,apex,physics,reward,incoming_duration):
    """Bound the first return's lateral error using a fixed nominal clock.

    Actual vertical velocity/height cannot reduce this horizontal error. The
    event caller supplies a genuine first return and already observed airtime.
    """
    _,duration=nominal_flight_velocity(source,target,apex,physics['gravity'],reward['departure_minimum_rise_m'])
    desired=(target[:2]-ball[:2])/duration
    squared=jnp.sum(((velocity[:2]-desired)/reward['bootstrap_return_xy_scale_m_s'])**2)
    return -reward['bootstrap_return_xy_error_per_s']*incoming_duration*squared/(1+squared)


def bootstrap_return_progress_reward(ball,velocity,target,apex,source_ecc,exit_squared,
                                     physics,reward,incoming_duration,max_time):
    """Pay bootstrap-return progress from its actual ballistic trajectory.

    The caller owns the once-only eligible release. Credit uses the observed
    incoming clock, not time holding the ball or predicted outgoing airtime.
    Height, centering and finite-face quality reject low/rim workarounds. No
    absolute paddle pose or reference action enters this training reward.
    """
    gravity=physics['gravity']
    disc=velocity[2]**2+2*gravity*(ball[2]-target[2])
    duration=(velocity[2]+jnp.sqrt(jnp.maximum(disc,1e-8)))/gravity
    forward=jnp.dot(velocity[:2],target[:2]-ball[:2])>0
    direction_valid=(forward if reward.get('bootstrap_return_progress_direction_mode','forward_only')=='forward_only'
                     else jnp.asarray(True))
    # An incorrect horizontal direction still needs a gradient toward the
    # target. Continuous guidance uses its bounded velocity error; it never
    # turns a predicted trajectory into an actual successful handoff.
    valid=(velocity[2]>0)&(disc>=0)&(duration>0)&(duration<=max_time)&jnp.isfinite(duration)&direction_valid
    clock=jnp.where(valid,jnp.maximum(duration,1e-5),1.)
    desired_xy=(target[:2]-ball[:2])/clock
    squared=jnp.sum(((velocity[:2]-desired_xy)/reward['bootstrap_return_xy_scale_m_s'])**2)
    xy=jnp.where(valid,1/(1+squared),0.)
    predicted_apex=ball[2]+jnp.maximum(velocity[2],0.)**2/(2*gravity)
    height=1/(1+((predicted_apex-apex)/reward['bootstrap_return_progress_height_scale_m'])**2)
    centered=jnp.exp(-.5*(jnp.maximum(source_ecc,0.)/reward['bootstrap_return_progress_center_scale_m'])**2)
    radial=jnp.maximum(jnp.maximum(source_ecc,0.),jnp.sqrt(jnp.maximum(exit_squared,1e-12)))
    face=jnp.clip((physics['racket_radius']-radial)/physics['ball_radius'],0.,1.)
    return (reward['bootstrap_return_progress_per_s']*jnp.clip(incoming_duration,0.,max_time)
            *xy**2*height*centered*face)


def self_interception_error_cost(ball,velocity,site,nominal,physics,reward):
    """Dense XY recovery cost without the far-field saturation of a bonus.

    The target follows the real incoming ball at nominal catch height. It is
    independent of racket tilt and measured vertical racket position, so
    tilting or lifting the plane cannot make an off-center approach disappear.
    """
    height=nominal[2]+physics['ball_radius']+physics['racket_half_thickness']
    landing,valid=predicted_descent(ball,velocity,height,physics['gravity'])
    target=jnp.where(valid,landing,ball[:2])
    squared=jnp.sum(((site[:2]-target)/reward['self_interception_error_scale_m'])**2)
    return -reward.get('self_interception_error_per_s',0.)*jnp.minimum(
        squared,reward['self_interception_error_cap'])


def first_pass_trajectory_reward(predicted_apex,landing_error,landing_valid,incoming_duration,apex,reward,*,band=None):
    """Credit a genuine first release aimed at both the nominal height and XY.

    The caller owns the once-per-episode release event and its observed incoming
    clock. This predicts a trajectory; it never creates a completed handoff.
    """
    height_scale=reward.get('kernel_final',(0.,0.,reward['final_departure_height_scale_m']))[2]
    if reward.get('first_pass_trajectory_height_mode','target')=='band':
        if band is None:
            raise ValueError('First-pass band quality requires the actual course height band')
        height_error=jnp.maximum(jnp.maximum(band[0]-predicted_apex,predicted_apex-band[1]),0.)
    else:
        height_error=predicted_apex-apex
    height=1/(1+(height_error/height_scale)**2)
    landing=1/(1+(landing_error/reward['final_departure_landing_scale_m'])**2)
    return jnp.where(landing_valid,reward.get('first_pass_trajectory_per_s',0.)*incoming_duration*height*landing,0.)


def receiving_normal_quality(ball,velocity,normal,receiver,target,apex,physics,reward):
    """Soft interception guidance from the required velocity impulse.

    Predict incoming velocity at the receiver's nominal ball-center height.
    The desired normal follows outgoing-minus-incoming velocity, rather than
    a fixed racket attitude. Guidance stays active past the nominal height;
    lowering the racket cannot end it before the actual catch.
    """
    gravity=physics["gravity"]
    disc=velocity[2]**2+2*gravity*(ball[2]-receiver[2])
    time=(velocity[2]+jnp.sqrt(jnp.maximum(disc,0.)))/gravity
    valid=((disc>=0)&(time>0)&(time<=reward["receiver_alignment_lead_s"])&jnp.isfinite(time))|((ball[2]<=receiver[2])&(velocity[2]<0))
    incoming=velocity.at[2].set(-jnp.sqrt(jnp.maximum(disc,0.)))
    outgoing,_=nominal_flight_velocity(receiver,target,apex,gravity,reward["departure_minimum_rise_m"])
    impulse=outgoing-incoming
    desired=impulse/jnp.maximum(jnp.linalg.norm(impulse),1e-6)
    cosine=jnp.clip(jnp.dot(normal,desired),-1.,1.)
    quality=jnp.where(valid,jnp.clip(cosine,0.,1.)**2,0.)
    return quality,jnp.rad2deg(jnp.arccos(cosine)),valid


def receiving_intercept_quality(ball,velocity,site,normal,physics,reward,max_time,site_velocity=None):
    """Predict front-face interception with current linear racket motion.

    Hold the normal fixed and translate the plane at its current velocity.
    Omitted/zero velocity preserves the stationary-plane calculation. Use the
    stable descending root; invalid intersections receive no credit and never
    become measured zero-error predictions. Actual hits remain native events.
    """
    offset=physics["ball_radius"]+physics["racket_half_thickness"]
    distance=jnp.dot(ball-site,normal)-offset
    relative_velocity=velocity if site_velocity is None else velocity-site_velocity
    speed=jnp.dot(relative_velocity,normal)
    gravity=physics["gravity"]*normal[2]
    discriminant=speed*speed+2*gravity*distance
    denominator=jnp.sqrt(jnp.maximum(discriminant,0.))-speed
    time=2*jnp.maximum(distance,0.)/jnp.maximum(denominator,1e-6)
    valid=(distance>=0)&(discriminant>=0)&(denominator>1e-6)&(time>0)&(time<=max_time)&jnp.isfinite(time)
    # Keep invalid prediction arithmetic bounded, without reporting a point.
    time=jnp.where(valid,time,0.)
    relative=ball+relative_velocity*time-jnp.array([0.,0.,.5*physics["gravity"]*time*time])-site-normal*offset
    tangent=relative-jnp.dot(relative,normal)*normal
    error=jnp.linalg.norm(tangent)
    squared=(error/reward["receiver_intercept_scale_m"])**2
    quality=jnp.where(valid,1/(1+squared),0.)
    return quality,error,valid


def first_pass_interception_cost(state,ball,velocity,site,normal,stage,task,physics,reward,minimum_height):
    """Price moving away from the first real incoming ball, never post-hit.

    Predict the ball center at the current face-center contact height. Its
    normal offset gives the required site XY; Z strokes remain free. A missed
    or invalid plane prediction cannot disable the positional feedback.
    """
    bridge=(stage==BRIDGE_STAGE)&~state.launched&(state.last_hit_ticks==0)
    full=is_full_task_stage(stage)&state.flight_active&(state.flight_phase==0)
    eligible=(state.phase==1)&~state.pass_started&(bridge|full)&~jnp.any(state.contact)&(ball[2]>=minimum_height)
    offset=physics['ball_radius']+physics['racket_half_thickness']
    landing,valid=predicted_descent(ball,velocity,site[2]+offset*normal[2],physics['gravity'])
    landing=jnp.where(valid,landing,ball[:2])
    target=landing-offset*normal[:2]
    distance=jnp.maximum(jnp.linalg.norm(site[:2]-target)-reward['first_pass_interception_deadband_m'],0.)
    squared=(distance/reward['first_pass_interception_scale_m'])**2
    cost=reward['first_pass_interception_cost_per_s']*squared/(1+squared)
    return jnp.where(eligible,cost,0.)


def first_left_interception_x_cost(state,ball,velocity,site,nominal,stage,physics,reward):
    """Guide lateral interception of the first genuine right-to-left flight."""
    eligible=(is_full_task_stage(stage)&(state.phase==1)&state.pass_started
        &(state.handoffs==0)&state.flight_active&(state.flight_phase==1)
        &(state.flight_sender==0)&(state.flight_receiver==1)&~jnp.any(state.contact))
    height=nominal[2]+physics['ball_radius']+physics['racket_half_thickness']
    landing,valid=predicted_descent(ball,velocity,height,physics['gravity'])
    target_x=jnp.where(valid,landing[0],ball[0])
    error=jnp.maximum(jnp.abs(site[0]-target_x)-reward['first_pass_interception_deadband_m'],0.)
    squared=(error/reward['first_pass_interception_scale_m'])**2
    cost=reward.get('first_left_interception_x_cost_per_s',0.)*squared/(1+squared)
    return jnp.where(eligible,cost,0.)


def bootstrap_handoff_progress_reward(state,stage,cross,reward,timeout,*,receiver_ecc=None):
    """Settle a finite bridge credit on real returns, never predicted flights.

    The first right-to-left catch already has its acquired quality reward.
    Credit starts when that ball really returns to the right, and ends after
    the configured number of handoffs. Holding, short bounces and resets do
    not supply elapsed flight time; the caller authenticates the contact and
    suppresses positive payment on a simultaneous physical failure. Optional
    native centering quality discounts both ends of the completed flight;
    a rim rescue must not receive the same discovery credit as a face return.
    """
    rate=reward.get('bootstrap_handoff_progress_per_s',0.)
    limit=reward.get('bootstrap_handoff_progress_limit',8)
    bootstrap=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
    eligible=bootstrap&(state.phase==1)&cross&(state.handoffs>=1)&(state.handoffs<limit)
    quality=1.
    scale=reward.get('bootstrap_handoff_center_scale_m',0.)
    if scale>0:
        if receiver_ecc is None:raise ValueError('Handoff centering credit requires the native arrival eccentricity')
        quality=jnp.exp(-.5*(jnp.maximum(state.flight_ecc,0.)/scale)**2)
        quality*=jnp.exp(-.5*(jnp.maximum(receiver_ecc,0.)/scale)**2)
    return jnp.where(eligible,rate*jnp.clip(state.flight_age,0.,timeout)*quality,0.)


def first_handoff_center_reward(state,stage,cross,receiver_ecc,reward,timeout):
    """Broad native arrival feedback before the precision centering basin.

    Only the first real right-to-left catch in bootstrap/full tasks earns
    this observed-flight-time credit. The caller withholds it for a low
    apex or simultaneous failure. It never credits a predicted catch.
    """
    eligible=((stage==BRIDGE_STAGE)|is_full_task_stage(stage))&(state.phase==1)&cross&(
        state.handoffs==0)&(state.flight_sender==0)
    scale=reward.get('first_handoff_center_scale_m',.04)
    quality=1/(1+(jnp.maximum(receiver_ecc,0.)/scale)**2)
    return jnp.where(eligible,reward.get('first_handoff_center_per_s',0.)*
        jnp.clip(state.flight_age,0.,timeout)*quality,0.)


def bootstrap_receiving_normal_quality(quality,angle,approaching,state,stage,reward):
    """Resolve small first-return angle errors without changing the rate cap."""
    sigma=reward.get('bootstrap_receiving_normal_sigma_deg',0.)
    if sigma<=0:return quality
    vertical=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
    first_left=(vertical&(state.phase==1)&state.pass_started&(state.handoffs==0)&(state.next_arm==1))
    shape=reward.get('bootstrap_receiving_normal_kernel','gaussian')
    if shape=='gaussian':focused=jnp.exp(-.5*(angle/sigma)**2)
    elif shape=='cauchy':focused=quality/(1+(angle/sigma)**2)
    else:raise ValueError('Unknown bootstrap receiving normal kernel')
    focused=jnp.where(approaching,focused,0.)
    return jnp.where(first_left,focused,quality)


def bootstrap_receiving_guidance_rate(base_rate,state,stage,reward):
    """Expose first-return preparation without changing steady passing rates."""
    rate=reward.get('bootstrap_receiving_guidance_per_s',0.)
    if rate<=0:return base_rate
    bootstrap=(stage==BRIDGE_STAGE)|is_full_task_stage(stage)
    eligible=bootstrap&(state.phase==1)&state.pass_started&(state.handoffs==0)&(state.next_arm==1)
    return jnp.where(eligible,rate,base_rate)


def receiving_guidance(state,ball,velocity,site,normal,nominal,stage,task,physics,reward,site_velocity=None):
    """Guide self-return during startup and the opposite arm during passing.

    Startup uses a nominal catch-height prediction and a return-pose hint even
    when the actual high racket plane cannot intercept the descending ball.
    Passing retains its plane-intersection product and precision scale.
    """
    startup=jnp.equal(state.phase,0)
    offset=jnp.array([0.,0.,physics["ball_radius"]+physics["racket_half_thickness"]])
    receiver=nominal[state.next_arm]+offset
    target=nominal[jnp.where(startup,state.next_arm,1-state.next_arm)]+offset
    # Passing preparation begins before the late incoming segment. Keep the
    # solved startup/self normal-guidance horizon independent and unchanged.
    lead=jnp.where(startup,reward["receiver_alignment_lead_s"],
        reward.get("passing_alignment_lead_s",reward["receiver_alignment_lead_s"]))
    alignment_settings=dict(reward,receiver_alignment_lead_s=lead)
    apex=jnp.where(startup,self_apex_target(getattr(state,'flight_id',0),stage,task,departure=True),task['apex_target_m'])
    align,angle,approaching=receiving_normal_quality(ball,velocity,normal,receiver,target,
        apex,physics,alignment_settings)
    align=bootstrap_receiving_normal_quality(align,angle,approaching,state,stage,reward)
    scale=jnp.where((stage>=6)&(stage!=BRIDGE_STAGE)&~startup,reward["receiver_intercept_final_scale_m"],
                    reward["receiver_intercept_scale_m"])
    # Keep startup recovery unchanged; passing uses the measured current
    # linear racket motion, holding its normal fixed over the prediction.
    intercept_velocity=None if site_velocity is None else jnp.where(startup,jnp.zeros_like(site_velocity),site_velocity)
    intercept,error,valid=receiving_intercept_quality(ball,velocity,site,normal,physics,
        dict(reward,receiver_intercept_scale_m=scale),task["handoff_timeout_s"],site_velocity=intercept_velocity)
    landing,landing_valid=predicted_descent(ball,velocity,receiver[2],physics["gravity"])
    # Invalid ballistic predictions are not measured zero-error intersections.
    # Current XY still supplies a finite recovery hint below the nominal plane.
    landing=jnp.where(landing_valid,landing,ball[:2])
    catch_xy=1/(1+jnp.sum((landing-site[:2])**2)/reward["self_intercept_scale_m"]**2)
    # XY recovery must follow the incoming ball. Pulling XY back to nominal at
    # the same time can make a feasible interception lose reward. Preparation
    # here restores only catch height; the shared region cost still softly
    # prefers nominal XY, and physical workspace/collision guards are unchanged.
    ready=1/(1+((site[2]-nominal[state.next_arm,2])/reward["self_ready_height_scale_m"])**2)
    weights=jnp.asarray(reward["self_recovery_weights"])
    self_quality=weights[0]*align+weights[1]*catch_xy+weights[2]*ready
    # A real synthetic incoming ball needs preparation guidance before its
    # first catch; it still receives no completed-flight or apex credit.
    initial_self_delivery=(stage==SELF_AIR_STAGE)&~state.launched
    enabled=~jnp.any(state.contact)&jnp.where(startup,state.flight_active|initial_self_delivery,approaching)
    # Preserve a normal-correction signal before the current tilted plane
    # can intercept. Invalid intersections still receive zero intercept credit.
    floor=reward.get("passing_alignment_floor",0.)
    passing_quality=align*(floor+(1-floor)*intercept)
    passing_rate=bootstrap_receiving_guidance_rate(reward['receiving_guidance_per_s'],state,stage,reward)
    rate=jnp.where(startup,reward["self_receiving_guidance_per_s"]*self_quality,
                   passing_rate*passing_quality)
    rate=jnp.where(enabled,rate,0.)
    return rate,angle,enabled,error,valid


def startup_trajectory_quality(ball,velocity,nominal,physics,scale):
    """Score vertical startup progress together with its nominal self landing."""
    z=nominal[2]+physics["ball_radius"]+physics["racket_half_thickness"]
    landing,valid=predicted_descent(ball,velocity,z,physics["gravity"])
    point=jnp.where(valid,landing,ball[:2])
    return 1/(1+jnp.sum((point-nominal[:2])**2)/scale**2)


def airborne_guidance(state,ball,velocity,nominal,kernel,task,physics,position_scale,height_sigma_floor=0.,*,stage=0):
    """Bounded task quality earned per actual airborne second, never per tap."""
    target=nominal[state.flight_receiver]
    z=target[2]+physics["ball_radius"]+physics["racket_half_thickness"]
    landing,valid=predicted_descent(ball,velocity,z,physics["gravity"])
    # Both startup and passing discovery use the declared broad prediction
    # scale. Actual contact/nominal-region kernels retain their tighter widths.
    # Discovery guidance must distinguish metre-scale wrong-way shots. The
    # much tighter real-contact kernel remains in settled_flight_reward.
    position=jnp.where(valid,1/(1+jnp.sum((landing-target[:2])**2)/position_scale**2),0.)
    height=jnp.maximum(state.flight_height,ball[2]+jnp.maximum(velocity[2],0.)**2/(2*physics["gravity"]))
    # Discovery must keep a slope for low first returns even after the real
    # quality kernel tightens. Its target remains exactly the same apex.
    apex=jnp.where(state.flight_phase==0,self_apex_target(getattr(state,'flight_id',0),stage,task),task['apex_target_m'])
    high=jnp.exp(-((height-apex)/jnp.maximum(kernel[2],height_sigma_floor))**2)
    placed=nominal[0,2]+physics["ball_radius"]+physics["racket_half_thickness"]
    lift=jnp.clip((height-placed)/jnp.maximum(apex-placed,1e-4),0.,1.)
    high=jnp.where(state.flight_phase==0,.5*lift+.5*high,high)
    quality=.65*position+.35*high
    # A low arc that cannot reach the nominal receiving plane still has a real
    # apex and needs a height-improvement signal; only its XY prediction is invalid.
    return jnp.where(state.flight_active,quality,0.)


def predicted_descent(ball, velocity, z, gravity):
    disc = velocity[2]**2+2*gravity*(ball[2]-z)
    # A masked invalid root must also have a finite derivative: 0*sqrt'(0)
    # otherwise contaminates the independent height signal with NaN.
    t = (velocity[2]+jnp.sqrt(jnp.maximum(disc,1e-8)))/gravity
    valid=(disc>=0)&(t>0)&jnp.isfinite(t)
    return ball[:2]+t*velocity[:2],valid


def flight_quality(height, sender_ecc, receiver_ecc, receiving_site, nominal, kernel, apex):
    xy,z,sigma_h,sigma_c,_ = kernel
    error=receiving_site-nominal
    region=jnp.exp(-jnp.sum(error[:2]**2)/xy**2-error[2]**2/z**2)
    high=jnp.exp(-((height-apex)/sigma_h)**2)
    centered=jnp.exp(-.5*(sender_ecc**2+receiver_ecc**2)/sigma_c**2)
    return region*high*centered


def settled_flight_reward(height,sender_ecc,receiver_ecc,receiving_site,nominal,kernel,apex,
                          duration,main_per_s,height_per_s,minimum_height_sigma=0.):
    """Actual, completed-flight credit; height is not gated by centering error.

    Both terms scale with free-flight time. Failed/uncompleted predictions never
    call this settlement and cannot collect a fixed per-contact bonus.
    """
    quality=flight_quality(height,sender_ecc,receiver_ecc,receiving_site,nominal,kernel,apex)
    height_quality=jnp.exp(-((height-apex)/jnp.maximum(kernel[2],minimum_height_sigma))**2)
    main=duration*main_per_s*quality
    height_reward=duration*height_per_s*height_quality
    return main+height_reward,main,height_reward


def separable_handoff_reward(height,sender_ecc,receiver_ecc,receiving_site,nominal,kernel,apex,
                             duration,rate,receiving_alignment,physics,weights,*,receiver_face_discount=False):
    """Credit a completed real handoff without multiplying away discovery.

    Native centering and actual height remain independent quality terms. The
    progress term is paid per observed flight second, never per predicted hit.
    Receiving normal agreement and source-face overlap protect the height
    term from rim farming. The caller alone verifies the native handoff.
    """
    sigma_xy,sigma_z,sigma_h,sigma_c,_=kernel
    delta=receiving_site-nominal
    region=jnp.exp(-jnp.sum(delta[:2]**2)/sigma_xy**2-delta[2]**2/sigma_z**2)
    source_face=jnp.clip((physics['racket_radius']-sender_ecc)/physics['ball_radius'],0.,1.)
    recv_face=jnp.clip((0.065-receiver_ecc)/0.020,0.,1.) if receiver_face_discount else 1.
    high=jnp.exp(-((height-apex)/sigma_h)**2)*source_face*recv_face*receiving_alignment
    source=1/(1+.5*(sender_ecc/sigma_c)**2)
    receiver=1/(1+.5*(receiver_ecc/sigma_c)**2)
    qualities=jnp.array([recv_face,high,source,receiver,region])
    return duration*rate*jnp.dot(jnp.asarray(weights),qualities)


def self_flight_reward(height,sender_ecc,receiver_ecc,kernel,apex,duration,rate,center_scale,weights):
    """Completed self-flight quality, without multiplicative loss of feedback.

    Native source/receiver contacts and the actual apex have independent terms.
    Both remain bounded and weighted by observed flight time; the caller alone
    decides whether a genuine self flight has completed.
    """
    center=1/(1+.5*(sender_ecc**2+receiver_ecc**2)/center_scale**2)
    precise_height=jnp.exp(-((height-apex)/kernel[2])**2)
    center_credit=duration*rate*weights[0]*center
    height_credit=duration*rate*weights[1]*precise_height
    return center_credit+height_credit,center_credit,height_credit


def potential(state, sites, nominal, ball, velocity, kernel, task, physics,*,launch_apex=None,ready_targets=None):
    receiver=state.next_arm
    target=nominal[receiver]
    z=target[2]+physics["ball_radius"]+physics["racket_half_thickness"]
    landing,valid=predicted_descent(ball,velocity,z,physics["gravity"])
    # A heavy tail supplies progress signal across the initial 43 cm separation.
    # Event quality remains Gaussian and is settled from actual outcomes only.
    qtarget=jnp.where(valid,1/(1+jnp.sum((landing-target[:2])**2)/kernel[0]**2),0.)
    predicted=jnp.maximum(state.flight_height,ball[2]+jnp.maximum(velocity[2],0)**2/(2*physics["gravity"]))
    qheight=jnp.exp(-((predicted-task["apex_target_m"])/kernel[2])**2)
    ready_target=target if ready_targets is None else ready_targets[receiver]
    qready=jnp.exp(-jnp.sum((sites[receiver]-ready_target)**2)/kernel[4]**2)
    reset_z=nominal[0,2]+physics["ball_radius"]+physics["racket_half_thickness"]
    lift_target=task['apex_target_m'] if launch_apex is None else launch_apex
    lift=jnp.clip((predicted-reset_z)/jnp.maximum(lift_target-reset_z,1e-4),0,1)
    stable_mask=(jnp.arange(5)<int(task["stable_hits"])).astype(jnp.float32)
    stable=jnp.sum(jnp.exp(-((state.stable_heights-task["apex_target_m"])/kernel[2])**2
                              -(state.stable_ecc/kernel[3])**2)*state.stable_valid*stable_mask)/task["stable_hits"]
    return jnp.where(state.phase==0,.4*lift+.3*qtarget+.3*stable,
                     .5*qready+.3*qtarget+.2*qheight)
