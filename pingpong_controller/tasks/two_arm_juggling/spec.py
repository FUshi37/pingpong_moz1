"""Dependency-free task configuration and observation contract."""

import math

WAITING_SETTLE_S = .14

MOTION_LIMIT_METRICS = {
    'passing_right_angular_rms_deg_s': ('passing_right_angular_velocity_squared_s', 'passing_idle_motion_exposure_s', 180./math.pi),
    'passing_left_angular_rms_deg_s': ('passing_left_angular_velocity_squared_s', 'passing_idle_motion_exposure_s', 180./math.pi),
    'passing_right_horizontal_rms_m_s': ('passing_right_horizontal_velocity_squared_s', 'passing_idle_motion_exposure_s', 1.),
    'passing_left_horizontal_rms_m_s': ('passing_left_horizontal_velocity_squared_s', 'passing_idle_motion_exposure_s', 1.),
    'startup_left_displacement_rms_m': ('startup_left_displacement_squared_s', 'startup_left_motion_exposure_s', 1.),
    'startup_left_velocity_rms_deg_s': ('startup_left_velocity_squared_s', 'startup_left_motion_exposure_s', 180./math.pi),
    'startup_right_horizontal_rms_m_s': ('startup_right_horizontal_velocity_squared_s', 'startup_left_motion_exposure_s', 1.),
    'startup_right_angular_rms_deg_s': ('startup_right_angular_velocity_squared_s', 'startup_left_motion_exposure_s', 180./math.pi),
    'startup_early_right_xy_rms_m': ('startup_early_right_xy_squared_s', 'startup_early_motion_exposure_s', 1.),
    'passing_idle_angular_rms_deg_s': ('passing_idle_angular_velocity_squared_s', 'passing_idle_motion_exposure_s', 180./math.pi),
    'passing_idle_linear_rms_m_s': ('passing_idle_linear_velocity_squared_s', 'passing_idle_motion_exposure_s', 1.),
    'passing_outward_angle_rms_deg': ('passing_outward_angle_squared_s', 'passing_idle_motion_exposure_s', 180./math.pi),
    'passing_waiting_angular_rms_deg_s': ('passing_waiting_angular_velocity_squared_s', 'passing_waiting_motion_exposure_s', 180./math.pi),
    'passing_waiting_linear_rms_m_s': ('passing_waiting_linear_velocity_squared_s', 'passing_waiting_motion_exposure_s', 1.),
    'passing_hold_normal_change_rms_deg': ('passing_hold_normal_change_squared_s', 'passing_hold_exposure_s', 180./math.pi),
    'passing_hold_xy_excursion_rms_m': ('passing_hold_xy_excursion_squared_s', 'passing_hold_exposure_s', 1.),
}

# Retained-skill diagnostics use the same physical definitions as the main
# task, so waiting/hold stability cannot disappear behind passing accuracy.
REHEARSAL_MOTION_FIELDS = tuple(dict.fromkeys(
    [field for numerator,denominator,_ in MOTION_LIMIT_METRICS.values()
     for field in (numerator,denominator)] + [
        'startup_left_command_squared_s','startup_ball_spin_squared_s','passing_ball_spin_squared_s',
        'passing_contact_motion_count','passing_contact_horizontal_velocity_squared_sum',
        'passing_contact_angular_velocity_squared_sum','startup_right_spin_velocity_squared_s',
        'startup_right_normal_velocity_squared_s','startup_racket_tilt_squared_s']))

OBS_DIM = 114
ACT_DIM = 14
# Actor plus physical ball velocity, task clocks and frozen-flight context.
CRITIC_BASE_DIM = 133
CRITIC_REFERENCE_HISTORY_STEPS = 12
CRITIC_DELAY_HISTORY_TICKS = 20
# The original 133 inputs remain an exact prefix. Every added block contains
# dynamic state; fixed DR parameters are intentionally absent.
CRITIC_PRIVILEGED_BLOCKS = (
    ("true_ball_position",3),("true_ball_spin",3),
    ("racket_linear_velocity",6),("racket_angular_velocity",6),
    ("flight_contact_window",19),("applied_reference_error",14),
    ("rmp_planner",98),("rmp_target_estimate",42),
    ("rmp_target_covariance",42),("rmp_target_filter",42),("rmp_clocks",4),
    ("delay_reference_queue",14*CRITIC_DELAY_HISTORY_TICKS),
    ("reference_history",14*CRITIC_REFERENCE_HISTORY_STEPS),
    ("flight_reward_context",6),
    ("curriculum_task",13),
    ("handoff_reward_phase",1),
)
CRITIC_DIM = CRITIC_BASE_DIM+sum(size for _,size in CRITIC_PRIVILEGED_BLOCKS)
OBSERVATION_SCHEMA = "two_arm_receiver_frame_v13"
SELF_AIR_STAGE = 8
LAUNCH_STABLE_STAGE = 9
BRIDGE_STAGE = 10
FINAL_STAGE = 11
STAGE_NAMES = ("one_round_trip","air_2s","air_5s","air_10s","air_30s","air_60s",
               "air_120s","air_300s","self_air_stable","launch_stable","vertical_pass_bridge","launch_300s",
               "launch_1200s")

# Zero-recompile Sim2Real curriculum matching wind-early s2r_v2:
#   Phase 1 (S0..S5): gain-spaced PSD P_cold -> P_warm ramp using dense startup
#                     resets (stagger=False), advancing on startup_ok_rate.
#   Phase 2 (S6..S9): exact 100% P_warm + progressive full real-robot DR
#                     (dr_scale 0.00 -> 0.35 -> 0.65 -> 1.00) on full episodes.
SIM2REAL_STAGES = (
    {"id": 0,  "name": "W0_pw25",  "warm_w": 0.250, "dr_scale": 0.00, "mode": "startup", "min_u": 10, "min_n": 2000, "req_surv": 0.94},
    {"id": 1,  "name": "W1_pw55",  "warm_w": 0.550, "dr_scale": 0.00, "mode": "startup", "min_u": 10, "min_n": 2000, "req_surv": 0.94},
    {"id": 2,  "name": "W2_pw78",  "warm_w": 0.780, "dr_scale": 0.00, "mode": "startup", "min_u": 10, "min_n": 2000, "req_surv": 0.94},
    {"id": 3,  "name": "W3_pw90",  "warm_w": 0.900, "dr_scale": 0.00, "mode": "startup", "min_u": 10, "min_n": 2000, "req_surv": 0.94},
    {"id": 4,  "name": "W4_pw96",  "warm_w": 0.960, "dr_scale": 0.00, "mode": "startup", "min_u": 10, "min_n": 2000, "req_surv": 0.94},
    {"id": 5,  "name": "W5_pw99",  "warm_w": 0.990, "dr_scale": 0.00, "mode": "startup", "min_u": 10, "min_n": 2000, "req_surv": 0.94},
    {"id": 6,  "name": "W6_PW100", "warm_w": 1.000, "dr_scale": 0.00, "mode": "episode", "min_u": 16, "min_n": 1500, "req_surv": 0.88},
    {"id": 7,  "name": "D0_dr15",  "warm_w": 1.000, "dr_scale": 0.15, "mode": "episode", "min_u": 16, "min_n": 1500, "req_surv": 0.85},
    {"id": 8,  "name": "D1_dr35",  "warm_w": 1.000, "dr_scale": 0.35, "mode": "episode", "min_u": 16, "min_n": 1500, "req_surv": 0.83},
    {"id": 9,  "name": "D2_dr65",  "warm_w": 1.000, "dr_scale": 0.65, "mode": "episode", "min_u": 18, "min_n": 1500, "req_surv": 0.80},
    {"id": 10, "name": "D3_FULL",  "warm_w": 1.000, "dr_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
)

SIM2REAL_CURRICULA = {
    "pwarm_dr_v1": SIM2REAL_STAGES,
    "mocap_decoupled_v1": (
        {"id": 0, "name": "A0_st25",  "warm_w": 1.000, "dr_scale": 0.25, "mode": "startup", "min_u": 6,  "min_n": 1500, "req_surv": 0.88},
        {"id": 1, "name": "A1_st40",  "warm_w": 1.000, "dr_scale": 0.40, "mode": "startup", "min_u": 6,  "min_n": 1500, "req_surv": 0.86},
        {"id": 2, "name": "A2_st70",  "warm_w": 1.000, "dr_scale": 0.70, "mode": "startup", "min_u": 8,  "min_n": 1500, "req_surv": 0.84},
        {"id": 3, "name": "A3_st100", "warm_w": 1.000, "dr_scale": 1.00, "mode": "startup", "min_u": 10, "min_n": 1500, "req_surv": 0.82},
        {"id": 4, "name": "B0_dr25",  "warm_w": 1.000, "dr_scale": 0.25, "mode": "episode", "min_u": 10, "min_n": 1200, "req_surv": 0.84},
        {"id": 5, "name": "B1_dr60",  "warm_w": 1.000, "dr_scale": 0.60, "mode": "episode", "min_u": 12, "min_n": 1200, "req_surv": 0.80},
        {"id": 6, "name": "B2_FULL",  "warm_w": 1.000, "dr_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "pwarm_vff_v1": (
        {"id": 0, "name": "V0_vff20",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.20, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 1, "name": "V1_vff45",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.45, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 2, "name": "V2_vff70",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.70, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 3, "name": "V3_vff90",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.90, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 4, "name": "V4_VFF100", "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "pwarm_vff_v2": (
        {"id": 0, "name": "V0_vff20",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.20, "mode": "episode", "min_u": 8,  "min_n": 1000, "req_surv": 0.65},
        {"id": 1, "name": "V1_vff40",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.40, "mode": "episode", "min_u": 8,  "min_n": 1000, "req_surv": 0.65},
        {"id": 2, "name": "V2_vff60",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.60, "mode": "episode", "min_u": 8,  "min_n": 1000, "req_surv": 0.65},
        {"id": 3, "name": "V3_vff80",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.80, "mode": "episode", "min_u": 8,  "min_n": 1000, "req_surv": 0.65},
        {"id": 4, "name": "V4_VFF100", "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "pwarm_vff_dr_v1": (
        {"id": 0, "name": "V0_vff20",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.20, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 1, "name": "V1_vff45",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.45, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 2, "name": "V2_vff70",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.70, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 3, "name": "V3_vff90",  "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 0.90, "mode": "episode", "min_u": 12, "min_n": 1500, "req_surv": 0.88},
        {"id": 4, "name": "V4_VFF100", "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 1.00, "mode": "episode", "min_u": 20, "min_n": 2000, "req_surv": 0.92},
        {"id": 5, "name": "V5_dr25",   "warm_w": 1.000, "dr_scale": 0.25, "vff_scale": 1.00, "mode": "episode", "min_u": 20, "min_n": 2000, "req_surv": 0.85},
        {"id": 6, "name": "V6_dr50",   "warm_w": 1.000, "dr_scale": 0.50, "vff_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "vff100_nat_dr_v1": (
        {"id": 0, "name": "N0_nat_clean", "warm_w": 1.000, "dr_scale": 0.00, "vff_scale": 1.00, "mode": "episode", "min_u": 35, "min_n": 1800, "req_surv": 0.88},
        {"id": 1, "name": "R1_dr20",      "warm_w": 1.000, "dr_scale": 0.20, "vff_scale": 1.00, "mode": "episode", "min_u": 14, "min_n": 1500, "req_surv": 0.84},
        {"id": 2, "name": "R2_dr40",      "warm_w": 1.000, "dr_scale": 0.40, "vff_scale": 1.00, "mode": "episode", "min_u": 16, "min_n": 1500, "req_surv": 0.80},
        {"id": 3, "name": "R3_dr65",      "warm_w": 1.000, "dr_scale": 0.65, "vff_scale": 1.00, "mode": "episode", "min_u": 18, "min_n": 1500, "req_surv": 0.76},
        {"id": 4, "name": "R4_dr85",      "warm_w": 1.000, "dr_scale": 0.85, "vff_scale": 1.00, "mode": "episode", "min_u": 20, "min_n": 1500, "req_surv": 0.72},
        {"id": 5, "name": "R5_FULL",      "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "dec07_grip_cor_v1": (
        {"id": 0, "name": "G0_dr35",      "warm_w": 1.000, "dr_scale": 0.35, "vff_scale": 1.00, "mode": "episode", "min_u": 16, "min_n": 1200, "req_surv": 0.85},
        {"id": 1, "name": "G1_dr65",      "warm_w": 1.000, "dr_scale": 0.65, "vff_scale": 1.00, "mode": "episode", "min_u": 18, "min_n": 1200, "req_surv": 0.80},
        {"id": 2, "name": "G2_dr85",      "warm_w": 1.000, "dr_scale": 0.85, "vff_scale": 1.00, "mode": "episode", "min_u": 20, "min_n": 1200, "req_surv": 0.76},
        {"id": 3, "name": "G3_FULL",      "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "dec08_pareto_v1": (
        {"id": 0, "name": "P0_dr40",      "warm_w": 1.000, "dr_scale": 0.40, "vff_scale": 1.00, "mode": "episode", "min_u": 20, "min_n": 1400, "req_surv": 0.82},
        {"id": 1, "name": "P1_dr70",      "warm_w": 1.000, "dr_scale": 0.70, "vff_scale": 1.00, "mode": "episode", "min_u": 24, "min_n": 1400, "req_surv": 0.75},
        {"id": 2, "name": "P2_FULL",      "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "scheme_a_d455_toss_v1": (
        {"id": 0, "name": "S0_geom_clean",   "warm_w": 1.000, "dr_scale": 0.30, "vff_scale": 1.00, "cam_scale": 0.00, "wind_max": 0.0, "toss_prob": 0.00, "toss_scale": 0.00, "mode": "episode", "min_u": 22, "min_n": 1000, "req_surv": 0.84},
        {"id": 1, "name": "S1_d455_45",      "warm_w": 1.000, "dr_scale": 0.60, "vff_scale": 1.00, "cam_scale": 0.45, "wind_max": 0.6, "toss_prob": 0.00, "toss_scale": 0.00, "mode": "episode", "min_u": 22, "min_n": 1000, "req_surv": 0.80},
        {"id": 2, "name": "S2_d455_80",      "warm_w": 1.000, "dr_scale": 0.85, "vff_scale": 1.00, "cam_scale": 0.80, "wind_max": 1.0, "toss_prob": 0.00, "toss_scale": 0.00, "mode": "episode", "min_u": 26, "min_n": 1000, "req_surv": 0.78},
        {"id": 3, "name": "S3_d455_100",     "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.00, "toss_scale": 0.00, "mode": "episode", "min_u": 50, "min_n": 1200, "req_surv": 0.72},
        {"id": 4, "name": "S4a_toss_gen50",  "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.50, "toss_scale": 0.25, "mode": "episode", "min_u": 65, "min_n": 1200, "req_surv": 0.45},
        {"id": 5, "name": "S4b_toss_mod50",  "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.50, "toss_scale": 0.60, "mode": "episode", "min_u": 85, "min_n": 1200, "req_surv": 0.40},
        {"id": 6, "name": "S5_toss_full50",  "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.50, "toss_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0},
    ),
    "scheme_a_d455_toss_v2": (
        # Strict placed + toss multi-rate (Mocap + D455 90Hz + D455 60Hz) convergence ladder!
        # Note: stochastic gates (~0.88-0.90 under 1.2m/s wind + 1.25x stress + 60Hz) correspond to >=95-100% deterministic.
        {"id": 0, "name": "V2_S0_placed95",  "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.00, "toss_scale": 0.00, "mode": "episode", "min_u": 25, "min_n": 1200, "req_surv": 0.88, "req_placed": 0.88, "req_toss": 0.00},
        {"id": 1, "name": "V2_S1_toss35",    "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.65, "toss_scale": 0.35, "mode": "episode", "min_u": 35, "min_n": 1200, "req_surv": 0.88, "req_placed": 0.88, "req_toss": 0.88},
        {"id": 2, "name": "V2_S2_toss70",    "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.65, "toss_scale": 0.70, "mode": "episode", "min_u": 45, "min_n": 1200, "req_surv": 0.86, "req_placed": 0.88, "req_toss": 0.85},
        {"id": 3, "name": "V2_S3_toss100",   "warm_w": 1.000, "dr_scale": 1.00, "vff_scale": 1.00, "cam_scale": 1.00, "wind_max": 1.2, "toss_prob": 0.75, "toss_scale": 1.00, "mode": "episode", "min_u": 999999, "min_n": 999999, "req_surv": 2.0, "req_placed": 2.0, "req_toss": 2.0},
    ),
}


def is_full_task_stage(stage):
    """Both duration courses use the same autonomous startup/passing task."""
    return stage>=FINAL_STAGE


def is_preparation_stage(stage):
    return (stage==SELF_AIR_STAGE)|(stage==LAUNCH_STABLE_STAGE)


def is_autonomous_stage(stage):
    return (stage==LAUNCH_STABLE_STAGE)|is_full_task_stage(stage)


def is_air_pass_stage(stage):
    return (stage<SELF_AIR_STAGE)|(stage==BRIDGE_STAGE)


def uses_early_quality(stage):
    return (stage<4)|(stage==BRIDGE_STAGE)


def optimizer_schedule_values(c,stage,stage_update):
    """Use completed stage updates; refinement leaves the std step unchanged."""
    cu=c["curriculum"]
    learning,entropy,std=cu["optimizer_by_stage"][stage]
    cutoff=cu["precision_after_updates_by_stage"][stage]
    ratio=cu["precision_learning_rate_ratio"] if cutoff>0 and stage_update>=cutoff else 1.
    return [c["learning_rate"]*learning*ratio,c["entropy_coef"]*entropy,std/ratio]


def exploration_restart_log_std(c,stage):
    """The orchestration calls this only when entering a new course."""
    return next((value for index,value in c["curriculum"]["exploration_restarts"] if index==stage),None)


def startup_policy_loss_fraction(c,stage):
    """Allocate the policy loss by course, independently of rollout fractions."""
    fractions=c.get('startup_policy_loss_fraction_by_stage',[])
    return fractions[stage] if fractions else c.get('startup_policy_loss_fraction',0.)


def startup_branch_trainable(c,stage):
    if c.get('freeze_startup_branch_in_bridge',False) and stage==BRIDGE_STAGE:
        return False
    if c.get('freeze_startup_branch_in_full_task',False) and is_full_task_stage(stage):
        return False
    if c.get('freeze_inactive_phase_branch',False) and stage<SELF_AIR_STAGE:
        rehearsal=c.get('curriculum',{}).get('rehearsal',[])
        if not any(cur==stage and is_preparation_stage(anchor) for cur,anchor,_ in rehearsal):
            return False
    return True


def passing_branch_trainable(c,stage):
    if c.get('freeze_inactive_phase_branch',False) and is_preparation_stage(stage):
        rehearsal=c.get('curriculum',{}).get('rehearsal',[])
        if not any(cur==stage and not is_preparation_stage(anchor) for cur,anchor,_ in rehearsal):
            return False
    return True


def rehearsal_groups(settings):
    """Fixed lane intervals; task IDs remain part of full environment state."""
    offsets={}
    groups=[]
    for stage,anchor,fraction in settings['curriculum'].get('rehearsal',[]):
        start=offsets.get(stage,0)
        end=start+int(settings['n_envs']*fraction)
        groups.append((stage,anchor,start,end))
        offsets[stage]=end
    return groups


def compatible_reference_distribution(prior,current,*,startup_only=False):
    """Warm start may lower the exploration floor; policy coordinates stay fixed.

    Parent raw log std parameters remain exact. The unprotected quiet arm can
    learn below its old floor; every KL is evaluated with the resolved current
    transforms. Startup-only references may change the passing mean map:
    both supported maps retain identical startup tanh. Full policy anchors
    keep their strict map check. Exact continuation is checked separately.
    """
    fields={'actor_mean_transform':None,'actor_mean_linear_fraction':.8,
            'actor_std_transform':'shared','actor_startup_std_scale':1.,'max_log_std':None}
    if startup_only:
        # Both supported maps have exactly the same startup tanh. Saved mean
        # replay labels are already in action coordinates; fitting those
        # labels does not require the student's passing map to match.
        maps={'startup_tanh','phase_bounded'}
        if prior.get('actor_mean_transform') not in maps or current.get('actor_mean_transform') not in maps:
            return False
        fields.pop('actor_mean_transform');fields.pop('actor_mean_linear_fraction')
    return (all(prior.get(key,default)==current.get(key,default) for key,default in fields.items())
            and current['min_log_std']<=prior['min_log_std'])


def training_input_specs(settings):
    """Declare authenticated task inputs without importing a numerical backend."""
    if settings.get('startup_launch_reference_mean_coef',0.)<=0:
        return ()
    return ({'option':'startup_launch_reference_checkpoint',
             'argument':'--startup-launch-reference',
             'path':settings['startup_launch_reference_checkpoint'],
             'sha256':settings['startup_launch_reference_sha256']},)


def validate_config(c):
    limits = c['curriculum'].get('motion_limits', {})
    if not isinstance(limits, dict) or limits.keys() - MOTION_LIMIT_METRICS.keys():
        raise ValueError('Unknown physical motion gate')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in limits.values()):
        raise ValueError('Physical motion limits must be positive and finite')
    required = {"n_envs", "n_steps", "minibatch_size", "update_epochs", "learning_rate",
                "gamma", "gae_lambda", "clip_range", "vf_coef", "max_grad_norm", "hidden_dim",
                "entropy_coef", "initial_log_std", "min_log_std", "max_log_std", "adam_beta1", "adam_beta2", "adam_epsilon",
                "max_updates", "wandb_project", "actor_mean_transform", "actor_mean_bound_coef", "physics", "control", "task",
                "reward", "curriculum"}
    policy = {"wandb", "wandb_mode", "advance_mode", "allow_unconverged_advance",
              "advance_validation_mode", "transactional_main_metric_guard", "stage_metric_warmup_updates", "min_stage_updates"}
    policy.update(('target_kl','target_kl_backtracking_steps','reward_scale',
                   'startup_launch_reference_checkpoint','startup_launch_reference_sha256',
                   'startup_launch_reference_mean_coef','startup_phase_teacher_mean_coef',
                   'startup_phase_teacher_scope','actor_branches','passing_reference_replay_mean_bound',
                   'freeze_startup_branch_in_bridge','freeze_startup_branch_in_full_task','freeze_inactive_phase_branch',
                   'passing_warm_start_log_std','startup_right_warm_start_log_std','startup_restore_reference_sha256'))
    if type(c.get('actor_branches',1)) is not int or c.get('actor_branches',1) not in (1,2):
        raise ValueError('Two-arm actor_branches must be one or two')
    freeze=c.get('freeze_startup_branch_in_bridge',False)
    freeze_full=c.get('freeze_startup_branch_in_full_task',False)
    freeze_inactive=c.get('freeze_inactive_phase_branch',False)
    if (type(freeze) is not bool or type(freeze_full) is not bool or type(freeze_inactive) is not bool
            or ((freeze or freeze_full or freeze_inactive) and (c.get('actor_branches',1)!=2
            or c.get('actor_std_transform','shared')!='phase'))):
        raise ValueError('Startup branch protection requires two actors and separate phase exploration')
    for restart_key,label in (('passing_warm_start_log_std','Passing'),('startup_right_warm_start_log_std','Startup-right')):
        warm_restart=c.get(restart_key,0.)
        if (type(warm_restart) not in (int,float) or not math.isfinite(warm_restart) or warm_restart>0
                or (warm_restart<0 and (c.get('actor_std_transform','shared')!='phase'
                    or not c['min_log_std']<=warm_restart<c['max_log_std']))):
            raise ValueError(f'{label} warm-start exploration must be zero or a negative log-std inside bounds with phase noise')
    restore_sha=c.get('startup_restore_reference_sha256','')
    if not isinstance(restore_sha,str) or (restore_sha and (len(restore_sha)!=64
            or any(x not in '0123456789abcdef' for x in restore_sha)
            or c.get('actor_branches',1)!=2 or c.get('actor_std_transform','shared')!='phase')):
        raise ValueError('Startup restoration requires an explicit SHA-256 and two phase actors')
    target_kl=c.get('target_kl',0.)
    if type(target_kl) not in (int,float) or not math.isfinite(target_kl) or target_kl<0:
        raise ValueError('PPO target KL must be finite and nonnegative; zero disables the guard')
    backtracking=c.get('target_kl_backtracking_steps',0)
    if type(backtracking) is not int or not 0<=backtracking<=8 or (backtracking and target_kl<=0):
        raise ValueError('KL backtracking requires an enabled target and zero to eight halvings')
    reward_scale=c.get('reward_scale',1.)
    if type(reward_scale) not in (int,float) or not math.isfinite(reward_scale) or reward_scale<=0:
        raise ValueError('Reward scale must be positive and finite')
    launch_coef=c.get('startup_launch_reference_mean_coef',0.)
    launch_path=c.get('startup_launch_reference_checkpoint','')
    launch_sha=c.get('startup_launch_reference_sha256','')
    if type(launch_coef) not in (int,float) or not math.isfinite(launch_coef) or launch_coef<0:
        raise ValueError('Native launch reference needs a finite nonnegative mean coefficient')
    if launch_coef>0:
        if (not isinstance(launch_path,str) or not launch_path or not isinstance(launch_sha,str)
                or len(launch_sha)!=64 or any(x not in '0123456789abcdef' for x in launch_sha)):
            raise ValueError('Native launch reference requires its checkpoint path and SHA-256')
    elif launch_path or launch_sha:
        raise ValueError('Disabled native launch reference must not declare unused source inputs')
    teacher_coef=c.get('startup_phase_teacher_mean_coef',0.)
    if c.get('startup_phase_teacher_scope','first_flight') not in ('first_flight','startup','startup_first_pass'):
        raise ValueError('Online phase teacher scope must be first_flight, startup or startup_first_pass')
    if type(teacher_coef) not in (int,float) or not math.isfinite(teacher_coef) or teacher_coef<0:
        raise ValueError('Online phase teacher needs a finite nonnegative coefficient')
    if teacher_coef>0 and (launch_coef<=0 or c.get('startup_executed_action_loss_coef',0.)>0):
        raise ValueError('Online phase teacher needs its admitted launch reference and exclusive actor targets')
    if missing := required - c.keys():
        raise ValueError(f"Incomplete MJX configuration: {sorted(missing)}")
    if extra := c.keys() - required - policy - {"actor_mean_linear_fraction","actor_std_transform","actor_startup_std_scale","actor_startup_right_std_scale","startup_exploration_restart_scope","startup_left_initial_log_std_max","startup_left_rest_loss_coef","startup_right_orientation_loss_coef","startup_right_orientation_teacher_gain","startup_right_orientation_teacher_step","startup_anchor_kl_multiplier","phase_policy_anchor_kl_coef","startup_reference_replay_kl_coef","startup_reference_replay_stage","passing_reference_replay_mean_coef","passing_reference_replay_stage","passing_reference_replay_scope","passing_reference_replay_samples","startup_left_reference_tracking","startup_left_teacher_damping","startup_policy_loss_fraction","startup_policy_loss_fraction_by_stage","phase_policy_reference_mode","startup_reference_replay_mode","passing_anchor_scope","passing_idle_rest_loss_coef","passing_idle_rest_head_only","passing_anchor_kl_multiplier","passing_variance_loss_coef","critic_warmup_updates","critic_warmup_learning_rate","critic_warmup_on_stage_change","startup_executed_action_loss_coef","startup_executed_action_loss_domain"}:
        raise ValueError(f"Unknown MJX options: {sorted(extra)}")
    warmup=c.get('critic_warmup_updates',0)
    warmup_lr=c.get('critic_warmup_learning_rate',c['learning_rate'])
    if type(warmup) is not int or warmup<0 or not math.isfinite(warmup_lr) or warmup_lr<=0:
        raise ValueError('Critic calibration requires nonnegative full updates and a positive finite learning rate')
    if type(c.get('critic_warmup_on_stage_change',False)) is not bool:
        raise ValueError('Critic calibration stage-entry flag must be boolean')
    if c["max_updates"] < 1 or c["hidden_dim"] != 256:
        raise ValueError("A positive update budget and the agreed 256-wide actor are required")
    if c["actor_mean_transform"] not in ("startup_tanh","phase_bounded"):
        raise ValueError("Declare a supported task Gaussian mean transform")
    if c.get('actor_std_transform','shared') not in ('shared','phase'):
        raise ValueError('Unknown task Gaussian exploration parameterization')
    rest_coef = c.get('startup_left_rest_loss_coef', 0.)
    if not math.isfinite(rest_coef) or rest_coef < 0:
        raise ValueError('Startup left rest loss coefficient must be finite and nonnegative')
    if rest_coef > 0 and (c.get('actor_std_transform', 'shared') != 'phase'
                         or c['reward'].get('startup_left_command_cost_per_s', 0.) != 0):
        raise ValueError('Startup left rest loss requires separate phase noise and replaces the sampled command cost')
    executed_coef=c.get('startup_executed_action_loss_coef',0.)
    if not math.isfinite(executed_coef) or executed_coef<0:
        raise ValueError('Executed startup action fitting requires a finite nonnegative coefficient')
    if c.get('startup_executed_action_loss_domain','bounded') not in ('bounded','raw'):
        raise ValueError('Unknown executed startup action fitting domain')
    orientation_coef=c.get('startup_right_orientation_loss_coef',0.)
    orientation_gain=c.get('startup_right_orientation_teacher_gain',4.)
    orientation_step=c.get('startup_right_orientation_teacher_step',.1)
    if (not math.isfinite(orientation_coef) or orientation_coef<0
            or not math.isfinite(orientation_gain) or orientation_gain<0
            or not math.isfinite(orientation_step) or not 0<=orientation_step<=1):
        raise ValueError('Startup orientation imitation requires a nonnegative finite coefficient/gain and a teaching step in [0,1]')
    if orientation_coef>0 and c.get('actor_std_transform','shared')!='phase':
        raise ValueError('Startup orientation imitation requires independent passing noise')
    anchor_coef = c.get('phase_policy_anchor_kl_coef', 0.)
    startup_anchor=c.get('startup_anchor_kl_multiplier',1.)
    if not math.isfinite(startup_anchor) or startup_anchor<0:
        raise ValueError('Startup anchor multiplier must be finite and nonnegative')
    if c.get('phase_policy_reference_mode','retained') not in ('retained','parent'):
        raise ValueError('Unknown frozen policy reference source')
    if c.get('startup_reference_replay_mode','rest_left') not in ('rest_left','native'):
        raise ValueError('Unknown startup reference replay observation mode')
    if c.get('startup_reference_replay_stage','launch_300s') not in ('self_air_stable','launch_300s','launch_1200s'):
        raise ValueError('Startup replay must declare a successful self-air or full-start course')
    restart_scope=c.get('startup_exploration_restart_scope','phase')
    if restart_scope not in ('phase','right') or (restart_scope=='right' and c.get('actor_std_transform','shared')!='phase'):
        raise ValueError('Right-only startup exploration requires separate phase noise')
    left_initial=c.get('startup_left_initial_log_std_max',0.)
    if (not math.isfinite(left_initial) or not c['min_log_std']<=left_initial<=c['max_log_std']
            or (left_initial<0 and c.get('actor_std_transform','shared')!='phase')):
        raise ValueError('Quiet startup exploration initialization requires separate phase noise and a valid log std')
    replay_stage=c.get('passing_reference_replay_stage','launch_300s')
    if replay_stage not in STAGE_NAMES or is_preparation_stage(STAGE_NAMES.index(replay_stage)):
        raise ValueError('Passing replay must declare a passing course')
    if c.get('passing_reference_replay_scope','receiver') not in ('receiver','joint'):
        raise ValueError('Unknown passing replay action scope')
    replay_samples=c.get('passing_reference_replay_samples',512)
    if type(replay_samples) is not int or replay_samples<64:
        raise ValueError('Passing replay sample count must be an integer of at least 64')
    if c.get('passing_anchor_scope','joint') not in ('joint','receiver','receiver_near_contact'):
        raise ValueError('Unknown passing reference action scope')
    idle_coef=c.get('passing_idle_rest_loss_coef',0.)
    passing_anchor_weight=c.get('passing_anchor_kl_multiplier',1.)
    if (not math.isfinite(idle_coef) or idle_coef<0 or (idle_coef>0 and anchor_coef>0 and passing_anchor_weight>0
            and c.get('passing_anchor_scope','joint') not in ('receiver','receiver_near_contact'))):
        raise ValueError('Passing idle rest loss requires a finite nonnegative coefficient and receiver-only reference')
    head_only=c.get('passing_idle_rest_head_only',False)
    if head_only and c.get('actor_branches',1)!=1:
        raise ValueError('The historical idle-head-only fit requires a single actor MLP')
    if type(head_only) is not bool or (head_only and idle_coef<=0):
        raise ValueError('Output-layer idle fitting requires a positive idle loss')
    if not math.isfinite(passing_anchor_weight) or passing_anchor_weight<0:
        raise ValueError('Passing reference multiplier must be finite and nonnegative')
    variance_coef=c.get('passing_variance_loss_coef',0.)
    replay_bound=c.get('passing_reference_replay_mean_bound',0.)
    if type(replay_bound) not in (int,float) or not math.isfinite(replay_bound) or not 0<=replay_bound<=1:
        raise ValueError('Passing replay target mean bound must be finite in [0,1]; zero preserves raw labels')
    if not math.isfinite(variance_coef) or variance_coef<0:
        raise ValueError('Passing variance loss must be finite and nonnegative')
    if variance_coef>0 and (c.get('actor_std_transform','shared')!='phase' or idle_coef>0
                           or (anchor_coef>0 and passing_anchor_weight>0)):
        raise ValueError('Passing variance fitting requires separate phase noise, no duplicate idle penalty and no passing reference KL')
    if not math.isfinite(anchor_coef) or anchor_coef < 0:
        raise ValueError('Phase policy anchor coefficient must be finite and nonnegative')
    if anchor_coef > 0 and rest_coef <= 0:
        raise ValueError('Phase policy anchoring requires a dedicated left rest loss')
    startup_fraction = c.get('startup_policy_loss_fraction', 0.)
    if not math.isfinite(startup_fraction) or not 0 <= startup_fraction < 1 or (startup_fraction > 0 and rest_coef <= 0):
        raise ValueError('Startup policy loss fraction must be in [0, 1) and paired with a dedicated left rest loss')
    phase_fractions=c.get('startup_policy_loss_fraction_by_stage',[])
    if (not isinstance(phase_fractions,list) or (phase_fractions and len(phase_fractions)!=len(c['curriculum']['stage_names']))
            or any(not math.isfinite(value) or not 0<=value<1 or (value>0 and rest_coef<=0) for value in phase_fractions)):
        raise ValueError('Per-course startup policy loss fractions must cover every course with valid group weights')
    replay_coef = c.get('startup_reference_replay_kl_coef', 0.)
    if not math.isfinite(replay_coef) or replay_coef < 0:
        raise ValueError('Startup replay KL must be finite and nonnegative')
    passing_replay=c.get('passing_reference_replay_mean_coef',0.)
    if not math.isfinite(passing_replay) or passing_replay<0:
        raise ValueError('Passing mean replay coefficient must be finite and nonnegative')
    tracking = c.get('startup_left_reference_tracking', 0.)
    if not math.isfinite(tracking) or not 0 <= tracking <= 1 or (tracking > 0 and rest_coef <= 0):
        raise ValueError('Left reference tracking must be in [0, 1] and paired with a left rest loss')
    damping=c.get('startup_left_teacher_damping',0.)
    if not math.isfinite(damping) or damping<0 or (damping>0 and tracking<=0):
        raise ValueError('Left pose imitation damping requires reference tracking and a finite nonnegative gain')
    if type(c['control'].get('pd_velocity_feedforward',True)) is not bool:
        raise ValueError('Control pd_velocity_feedforward must be a boolean')
    angle=c['control'].get('startup_orientation_limit_deg',0.)
    margin=c['control'].get('startup_orientation_margin_deg',.1)
    gain=c['control'].get('startup_orientation_cbf_gain_s',20.)
    sweeps=c['control'].get('startup_orientation_projection_sweeps',24)
    if not math.isfinite(angle) or angle<0 or angle>=45 or not math.isfinite(margin) or margin<0 or (angle>0 and margin>=angle):
        raise ValueError('Startup orientation requires a finite angle below 45 degrees and a smaller nonnegative margin')
    if not math.isfinite(gain) or gain<=0 or type(sweeps) is not int or sweeps<1:
        raise ValueError('Startup orientation requires a positive CBF gain and projection sweep count')
    startup_z=c['control'].get('startup_reference_z_max_m',0.)
    startup_z_min=c['control'].get('startup_reference_z_min_m',0.)
    startup_z_margin=c['control'].get('startup_reference_z_margin_m',.0005)
    if (not math.isfinite(startup_z) or startup_z<0 or not math.isfinite(startup_z_margin) or startup_z_margin<0
            or (startup_z>0 and not c['task']['nominal_right_site_m'][2]<startup_z-startup_z_margin<=c['control']['workspace_z_max_m'])):
        raise ValueError('Startup reference height must leave the nominal stroke inside the global workspace')
    if (not math.isfinite(startup_z_min) or startup_z_min<0
            or (startup_z_min>0 and not c['control']['workspace_z_min_m']<=startup_z_min+startup_z_margin<c['task']['nominal_right_site_m'][2])
            or (startup_z>0 and startup_z_min>0 and startup_z_min+startup_z_margin>=startup_z-startup_z_margin)):
        raise ValueError('Startup reference height lower bound must leave the nominal stroke inside the global workspace')
    height_termination=c['control'].get('startup_height_termination_enabled',False)
    air_lower=c['control'].get('startup_air_reference_z_min_m',0.)
    if (not math.isfinite(air_lower) or air_lower<0 or (air_lower>0 and
            not (startup_z>0 and c['control']['workspace_z_min_m']<=air_lower+startup_z_margin
                 <c['task']['nominal_right_site_m'][2]<startup_z-startup_z_margin))):
        raise ValueError('Self-air lower bound must retain its nominal stroke inside the enabled height range')
    if type(height_termination) is not bool or (height_termination and (startup_z<=0 or startup_z_min<=0)):
        raise ValueError('Actual startup height termination requires both reference height bounds')
    ws_margin=c['control'].get('workspace_projection_margin_m',0.)
    ws_lookahead=c['control'].get('workspace_projection_lookahead_s',0.)
    if (type(ws_margin) not in (int,float) or not math.isfinite(ws_margin) or ws_margin<0
            or ws_margin>=min(c['control']['workspace_xy_radius_m'],.5*(c['control']['workspace_z_max_m']-c['control']['workspace_z_min_m']))
            or type(ws_lookahead) not in (int,float) or not math.isfinite(ws_lookahead) or not 0<=ws_lookahead<=.5):
        raise ValueError('Workspace projection guard requires finite nonnegative margin within workspace and lookahead in [0, 0.5]')
    startup_scale=c.get('actor_startup_std_scale',1.)
    if not math.isfinite(startup_scale) or not 0<startup_scale<=1:
        raise ValueError('Startup exploration scale must be finite and in (0,1]')
    if startup_scale!=1 and c.get('actor_std_transform','shared')!='phase':
        raise ValueError('Startup exploration scaling requires phase-specific noise')
    right_scale = c.get('actor_startup_right_std_scale', 1.)
    if not math.isfinite(right_scale) or not 0 < right_scale <= 1 or (right_scale != 1. and anchor_coef <= 0):
        raise ValueError('Right startup exploration scaling must be in (0, 1] and paired with phase anchoring')
    core=c.get("actor_mean_linear_fraction",.8)
    if not math.isfinite(core) or not 0<=core<1:
        raise ValueError("The passing Gaussian mean linear fraction must be finite and in [0,1)")
    if not math.isfinite(c["actor_mean_bound_coef"]) or c["actor_mean_bound_coef"]<0:
        raise ValueError("Actor mean bound coefficient must be finite and nonnegative")
    if not c["min_log_std"]<=c["initial_log_std"]<=c["max_log_std"] or c["min_log_std"]>=c["max_log_std"]:
        raise ValueError("Exploration bounds must contain initial_log_std")
    if c["physics"]["dt"] != .001 or c["control"]["dt"] != .005:
        raise ValueError("The V321 control chain requires 1 ms physics and 5 ms policy steps")
    if c["task"]["observation_noise"] != 0 or c["task"]["domain_randomization"]:
        raise ValueError("This first two-arm task has no observation noise or domain randomization")
    s2r_enabled = c["task"].get("sim2real_enabled", False)
    if type(s2r_enabled) is not bool:
        raise ValueError("sim2real_enabled must be boolean")
    s2r_curr = c["task"].get("sim2real_curriculum", "none")
    if s2r_curr != "none" and s2r_curr not in SIM2REAL_CURRICULA:
        raise ValueError("Unknown sim2real_curriculum")
    if s2r_curr != "none" and not s2r_enabled:
        raise ValueError("sim2real_curriculum requires sim2real_enabled=true")
    s2r_start = c["task"].get("sim2real_start_stage", 0)
    s2r_limit = len(SIM2REAL_CURRICULA[s2r_curr]) if s2r_curr != "none" else len(SIM2REAL_STAGES)
    if type(s2r_start) is not int or not 0 <= s2r_start < s2r_limit:
        raise ValueError("sim2real_start_stage must be a valid SIM2REAL_STAGES index")
    for key in ("sim2real_warm_w", "sim2real_dr_scale"):
        val = c["task"].get(key, 0.0)
        if type(val) not in (int, float) or not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError(f"{key} must be finite and in [0, 1]")
    max_lag = c["task"].get("sim2real_max_hidden_lag_steps", 4)
    if type(max_lag) is not int or not 0 <= max_lag <= 4:
        raise ValueError("sim2real_max_hidden_lag_steps must be an integer in [0, 4]")
    s2r_dur = c["task"].get("sim2real_episode_duration_s", 0.0)
    if type(s2r_dur) not in (int, float) or not math.isfinite(s2r_dur) or s2r_dur < 0.0:
        raise ValueError("sim2real_episode_duration_s must be finite and nonnegative")
    s2r_tilt = c["task"].get("sim2real_racket_tilt_max_deg", 0.0)
    if type(s2r_tilt) not in (int, float) or not math.isfinite(s2r_tilt) or not 0.0 <= s2r_tilt <= 10.0:
        raise ValueError("sim2real_racket_tilt_max_deg must be finite and in [0, 10]")
    for bkey in ("sim2real_friction_dr_enabled", "sim2real_real_twin_asymmetric_cor", "sim2real_real_twin_bidirectional_asym", "sim2real_pareto_buckets"):
        if type(c["task"].get(bkey, False)) is not bool:
            raise ValueError(f"{bkey} must be boolean")
    for rkey, lo_b, hi_b in (
        ("sim2real_pair_friction_range", 0.0, 2.0),
        ("sim2real_pair_solreffriction_time_range", 0.0005, 0.05),
        ("sim2real_real_twin_right_damp_range", 0.05, 1.0),
        ("sim2real_real_twin_left_damp_range", 0.05, 1.0),
        ("sim2real_real_twin_inward_tilt_deg_range", -5.0, 10.0),
        ("sim2real_air_drag_range", 0.0, 0.5),
        ("sim2real_edge_cor_drop_range", 0.0, 0.5),
        ("sim2real_short_pass_x_range_m", 0.00, 0.25),
        ("sim2real_short_pass_apex_range_m", 1.15, 1.50),
        ("sim2real_wide_pass_x_range_m", 0.18, 0.34),
        ("sim2real_wide_pass_apex_range_m", 1.25, 1.60),
    ):
        if rkey in c["task"]:
            rng_val = c["task"][rkey]
            if (not isinstance(rng_val, list) or len(rng_val) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in rng_val)
                    or not lo_b <= rng_val[0] <= rng_val[1] <= hi_b):
                raise ValueError(f"{rkey} must be a 2-element ordered range in [{lo_b}, {hi_b}]")
    sw_lag = c["task"].get("sim2real_max_switch_lag_steps", 0)
    if type(sw_lag) is not int or not 0 <= sw_lag <= 7:
        raise ValueError("sim2real_max_switch_lag_steps must be an integer in [0, 7]")
    sp_prob = c["task"].get("sim2real_short_pass_prob", 0.0)
    if type(sp_prob) not in (int, float) or not math.isfinite(sp_prob) or not 0.0 <= sp_prob <= 0.8:
        raise ValueError("sim2real_short_pass_prob must be finite and in [0, 0.8]")
    wp_frac = c["task"].get("sim2real_wide_pass_fraction", 0.0)
    if type(wp_frac) not in (int, float) or not math.isfinite(wp_frac) or not 0.0 <= wp_frac <= 1.0:
        raise ValueError("sim2real_wide_pass_fraction must be finite and in [0, 1.0]")
    rt_ty = c["task"].get("sim2real_real_twin_tilt_y_max_deg", 1.5)
    if type(rt_ty) not in (int, float) or not math.isfinite(rt_ty) or not 0.0 <= rt_ty <= 10.0:
        raise ValueError("sim2real_real_twin_tilt_y_max_deg must be finite and in [0, 10]")
    if c["task"].get("policy_interface")!="receiver_canonical_v2":
        raise ValueError("Declare the receiver/idle joint-policy interface")
    schedule=c['task'].get('startup_apex_schedule_m',[])
    placed=c['task']['nominal_right_site_m'][2]+c['physics']['ball_radius']+c['physics']['racket_half_thickness']
    if (not isinstance(schedule,list) or (schedule and (len(schedule)<2 or schedule[-1]!=c['task']['apex_target_m']
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=placed for v in schedule)
            or any(b<a for a,b in zip(schedule,schedule[1:]))))):
        raise ValueError('Startup apex schedule must increase above the placed ball to the steady target')
    hold=c['task'].get('launch_stable_hold_s',0.)
    if type(hold) not in (int,float) or not math.isfinite(hold) or hold<0:
        raise ValueError('Placed preparation hold must be a finite nonnegative duration')
    if len(c["task"]["observation_position_scale_m"])!=3 or min(c["task"]["observation_position_scale_m"])<=0 or c["task"]["observation_reference_scale_rad"]<=0:
        raise ValueError("Declare positive sensor-interface scales")
    if c["task"]["mirror_racket_axis_signs"]!=[1.,-1.,1.]:
        raise ValueError("The native mirrored racket frames reflect their local Y axis")
    if c["physics"]["ball_drag"]!=0 or c["physics"]["collision_segments"]!=16 or not (1<=int(c["task"]["stable_hits"])<=5):
        raise ValueError("This implementation requires the declared V321 ball/contact and 1..5-hit startup contract")
    contact_offset = c["physics"].get("racket_contact_geom_offset_m", 0.0)
    if type(contact_offset) not in (int, float) or not math.isfinite(contact_offset) or not 0.0 <= contact_offset <= 0.01:
        raise ValueError("racket_contact_geom_offset_m must be finite and in [0, 0.01]")
    norm_inertia = c["physics"].get("ball_normalized_inertia", 0.4)
    if type(norm_inertia) not in (int, float) or not math.isfinite(norm_inertia) or not 0.2 <= norm_inertia <= 1.0:
        raise ValueError("ball_normalized_inertia must be finite and in [0.2, 1.0]")
    if c["reward"]["prediction_kernel"]!="inverse_quadratic":
        raise ValueError("Only the declared dense prediction kernel is implemented")
    if len(c["task"]["critic_clock_scale_s"])!=4 or any(v<=0 for v in c["task"]["critic_clock_scale_s"]):
        raise ValueError("Declare four positive critic clock scales")
    if c["task"]["critic_remaining_scale_s"]<=0:
        raise ValueError("Declare a positive precision-stage remaining-time scale")
    if c["task"]["critic_command_history_steps"]!=CRITIC_REFERENCE_HISTORY_STEPS:
        raise ValueError("The critic interface requires twelve policy-reference history steps")
    if c["task"]["critic_delay_history_ticks"]!=CRITIC_DELAY_HISTORY_TICKS or max(c["control"]["rmp_output_delay_ticks"])+1!=CRITIC_DELAY_HISTORY_TICKS:
        raise ValueError("The critic interface requires the complete twenty-slot V321 delay ring")
    if any(not math.isfinite(c["task"][key]) or c["task"][key]<=0 for key in
           ("critic_ball_spin_scale_rad_s","critic_racket_velocity_scale_m_s",
            "critic_racket_angular_scale_rad_s","critic_rmp_tick_scale_ticks")):
        raise ValueError("Declare positive finite privileged-state normalization scales")
    if len(c["reward"]["departure_velocity_scale_m_s"])!=3 or any(v<=0 for v in c["reward"]["departure_velocity_scale_m_s"]):
        raise ValueError("Departure guidance requires three positive velocity scales")
    for key in ("receiver_alignment_lead_s","passing_alignment_lead_s"):
        lead=c["reward"].get(key,c["reward"]["receiver_alignment_lead_s"])
        if not math.isfinite(lead) or not 0<lead<=c["task"]["handoff_timeout_s"]:
            raise ValueError("Receiving guidance horizons must be positive, finite and within the handoff timeout")
    floor=c["reward"].get("passing_alignment_floor",0.)
    quiet=c['reward'].get('passing_quiet_contact_bonus_per_s',0.)
    if not math.isfinite(quiet) or quiet<0:
        raise ValueError('Quiet-contact bonus rate must be finite and nonnegative')
    quiet_height_scale=c['reward'].get('passing_quiet_height_scale_m',.025)
    if not math.isfinite(quiet_height_scale) or quiet_height_scale<=0:
        raise ValueError('Quiet-contact preferred height scale must be finite and positive')
    if type(c['reward'].get('handoff_apex_floor_enabled',False)) is not bool:
        raise ValueError('Handoff apex floor eligibility must be boolean')
    if not math.isfinite(floor) or not 0<=floor<=1:
        raise ValueError("Passing normal-guidance floor must be finite and in [0,1]")
    if type(c["reward"].get("passing_velocity_centering",False)) is not bool:
        raise ValueError("Passing velocity centering must be a boolean")
    if c["reward"].get("passing_velocity_center_metric","native") not in ("native","native_exit"):
        raise ValueError("Unknown passing velocity centering metric")
    for key in ('passing_departure_xy_scale_m','self_departure_xy_scale_m'):
        capture=c['reward'].get(key,0.)
        if not math.isfinite(capture) or capture<0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if c['reward'].get('final_departure_guidance','velocity') not in ('velocity','separable_ballistic'):
        raise ValueError('Unknown final-stage departure guidance')
    if c['reward'].get('final_departure_guidance','velocity')=='separable_ballistic':
        for key in ('final_departure_quality_weights','final_first_departure_quality_weights'):
            weights=c['reward'].get(key,c['reward']['final_departure_quality_weights'])
            if len(weights)!=3 or any(not math.isfinite(w) or w<=0 for w in weights) or abs(sum(weights)-1.)>1e-9:
                raise ValueError('Final departure quality needs three positive finite weights summing to one')
        forward=c['reward'].get('final_departure_forward_fraction',0.)
        if not math.isfinite(forward) or not 0<=forward<=1:
            raise ValueError('Final departure forward fraction must be finite and in [0,1]')
        if any(not math.isfinite(c['reward'][k]) or c['reward'][k]<=0 for k in
               ('final_departure_height_scale_m','final_departure_landing_scale_m')):
            raise ValueError('Final departure height/landing scales must be positive and finite')
        if c['reward'].get('passing_velocity_center_metric','native')!='native_exit':
            raise ValueError('Separable final departure guidance requires native/exit centering')
    self_mode=c['reward'].get('self_departure_guidance','velocity')
    if self_mode not in ('velocity','separable_ballistic'):
        raise ValueError('Unknown self departure guidance')
    face_floor=c['reward'].get('self_departure_face_floor',0.)
    if not math.isfinite(face_floor) or not 0<=face_floor<=1:
        raise ValueError('Self departure face floor must be finite and in [0,1]')
    if self_mode=='separable_ballistic':
        weights=c['reward']['self_departure_quality_weights']
        if len(weights)!=3 or any(not math.isfinite(w) or w<0 for w in weights) or weights[0]<=0 or weights[1]<=0 or abs(sum(weights)-1.)>1e-9:
            raise ValueError('Self departure quality needs positive height/XY weights and a nonnegative center weight summing to one')
        if any(not math.isfinite(c['reward'][k]) or c['reward'][k]<=0 for k in
               ('self_departure_height_scale_m','self_departure_landing_scale_m')):
            raise ValueError('Self departure height/landing scales must be positive and finite')
    first_error=c['reward'].get('final_first_departure_height_error_per_s',0.)
    if not math.isfinite(first_error) or first_error<0:
        raise ValueError('First passing departure height-error rate must be finite and nonnegative')
    if first_error>0 and c['reward'].get('final_departure_guidance','velocity')!='separable_ballistic':
        raise ValueError('First passing height-error cost requires ballistic departure guidance')
    first_trajectory=c['reward'].get('first_pass_trajectory_per_s',0.)
    first_center=c['reward'].get('first_handoff_center_per_s',0.)
    first_center_scale=c['reward'].get('first_handoff_center_scale_m',.04)
    if not math.isfinite(first_center) or first_center<0 or not math.isfinite(first_center_scale) or first_center_scale<=0:
        raise ValueError('First-handoff centering needs a nonnegative finite rate and positive finite scale')
    if c['reward'].get('first_pass_trajectory_height_mode','target') not in ('target','band'):
        raise ValueError('Unknown first passing trajectory height-quality mode')
    self_error=c['reward'].get('self_departure_lateral_error_per_s',0.)
    startup_q=c['task'].get('startup_right_prepare_degrees',[])
    if len(startup_q) not in (0,7) or any(not math.isfinite(x) for x in startup_q):
        raise ValueError('Startup right preparation needs seven finite joint angles or an empty default pose')
    if not isinstance(c['task'].get('startup_prepare_autonomous_only',False),bool):
        raise ValueError('Startup preparation scope must be an explicit boolean')
    if c['reward'].get('self_departure_lateral_error_scope','all') not in ('all','initial'):
        raise ValueError('Unknown self departure lateral-error scope')
    if not math.isfinite(self_error) or self_error<0:
        raise ValueError('Self departure lateral-error rate must be finite and nonnegative')
    if any(not math.isfinite(c['reward'].get(k,v)) or c['reward'].get(k,v)<=0 for k,v in (
            ('self_departure_lateral_error_scale_m',.15),('self_departure_lateral_error_cap',25.))):
        raise ValueError('Self departure lateral-error scale and cap must be finite and positive')
    self_height_error=c['reward'].get('self_departure_height_error_per_s',0.)
    if not math.isfinite(self_height_error) or self_height_error<0:
        raise ValueError('Self departure height-error rate must be finite and nonnegative')
    if any(not math.isfinite(c['reward'].get(k,v)) or c['reward'].get(k,v)<=0 for k,v in (
            ('self_departure_height_error_scale_m',.1),('self_departure_height_error_cap',9.))):
        raise ValueError('Self departure height-error scale and cap must be finite and positive')
    self_interception=c['reward'].get('self_interception_error_per_s',0.)
    if not math.isfinite(self_interception) or self_interception<0:
        raise ValueError('Self interception-error rate must be finite and nonnegative')
    if c['reward'].get('self_interception_error_scope','all') not in ('all','placed_first_flight'):
        raise ValueError('Self interception-error scope must be all or placed_first_flight')
    if any(not math.isfinite(c['reward'].get(k,v)) or c['reward'].get(k,v)<=0 for k,v in (
            ('self_interception_error_scale_m',.1),('self_interception_error_cap',25.))):
        raise ValueError('Self interception-error scale and cap must be finite and positive')
    if not math.isfinite(first_trajectory) or first_trajectory<0:
        raise ValueError('First passing trajectory rate must be finite and nonnegative')
    if first_trajectory>0 and c['reward'].get('final_departure_guidance','velocity')!='separable_ballistic':
        raise ValueError('First passing trajectory credit requires ballistic departure guidance')
    landing_rate=c['reward'].get('bootstrap_departure_landing_per_s',0.)
    if not math.isfinite(landing_rate) or landing_rate<0:
        raise ValueError('Bootstrap departure landing rate must be finite and nonnegative')
    if landing_rate>0:
        if c['reward'].get('final_departure_guidance','velocity')!='separable_ballistic':
            raise ValueError('Bootstrap departure landing credit requires ballistic departure guidance')
        if landing_rate*c['task']['handoff_timeout_s']>=c['reward']['failure_cost']:
            raise ValueError('Bootstrap departure landing credit exceeds the per-flight failure budget')
    if any(not math.isfinite(c['reward'].get(k,v)) or c['reward'].get(k,v)<=0 for k,v in (
            ('final_first_departure_height_error_scale_m',.1),('final_first_departure_height_error_cap',9.))):
        raise ValueError('First passing height-error scale and cap must be finite and positive')
    if c['reward'].get('passing_region_reference','site') not in ('site','ball_contact'):
        raise ValueError('Passing region reference must declare a site or nominal ball-contact target')
    if c['reward'].get('final_handoff_reward','product') not in ('product','separable'):
        raise ValueError('Unknown final completed-handoff reward')
    if type(c['reward'].get('precision_air_initial_departure_guidance',False)) is not bool:
        raise ValueError('Precision air initial-departure guidance must be a boolean')
    if type(c['reward'].get('air_initial_departure_guidance',False)) is not bool:
        raise ValueError('Air initial-departure guidance must be a boolean')
    if c['reward'].get('final_handoff_reward','product')=='separable':
        weights=c['reward']['final_handoff_quality_weights']
        if len(weights)!=5 or any(not math.isfinite(w) or w<=0 for w in weights) or abs(sum(weights)-1.)>1e-9:
            raise ValueError('Final handoff quality needs five positive finite weights summing to one')
    if c['reward'].get('idle_cost_mode','joint_prepare') not in ('joint_prepare','phase_motion'):
        raise ValueError('Unknown idle readiness cost mode')
    rest_rate=c['reward'].get('startup_left_command_cost_per_s',0.)
    first_rate=c['reward'].get('first_pass_interception_cost_per_s',0.)
    first_deadband=c['reward'].get('first_pass_interception_deadband_m',.003)
    first_scale=c['reward'].get('first_pass_interception_scale_m',.02)
    return_rate=c['reward'].get('bootstrap_return_xy_error_per_s',0.)
    return_scale=c['reward'].get('bootstrap_return_xy_scale_m_s',.5)
    if (not math.isfinite(return_rate) or return_rate<0 or not math.isfinite(return_scale) or return_scale<=0):
        raise ValueError('Bootstrap return XY cost needs a finite nonnegative rate and positive scale')
    if return_rate>0 and return_rate*c['task']['handoff_timeout_s']>=min(c['reward']['failure_cost'],
            c['reward']['safety_failure_cost']-c['reward']['failure_cost']):
        raise ValueError('Bounded bootstrap return cost exceeds the failure budget')
    progress_rate=c['reward'].get('bootstrap_return_progress_per_s',0.)
    if not math.isfinite(progress_rate) or progress_rate<0:
        raise ValueError('Bootstrap return progress rate must be finite and nonnegative')
    if c['reward'].get('bootstrap_return_progress_direction_mode','forward_only') not in ('forward_only','continuous'):
        raise ValueError('Bootstrap return progress direction mode must be forward_only or continuous')
    second_progress_rate=c['reward'].get('bootstrap_second_return_progress_per_s',0.)
    if not math.isfinite(second_progress_rate) or second_progress_rate<0:
        raise ValueError('Bootstrap second return progress rate must be finite and nonnegative')
    second_return_y_margin=c['reward'].get('bootstrap_second_return_inward_y_margin_m',0.)
    if (not math.isfinite(second_return_y_margin) or second_return_y_margin<0
            or (second_return_y_margin>0 and (second_progress_rate<=0
                or second_return_y_margin>=c['control']['workspace_xy_radius_m']))):
        raise ValueError('Second return Y margin requires enabled trajectory credit and a margin within the workspace')
    for field in ('bootstrap_return_progress_height_scale_m','bootstrap_return_progress_center_scale_m',
                  'bootstrap_second_return_progress_height_scale_m'):
        value=c['reward'].get(field,.1)
        if not math.isfinite(value) or value<=0:raise ValueError('Bootstrap progress scales must be finite and positive')
    if progress_rate>0 and return_rate>0:
        raise ValueError('Select actual-ballistic bootstrap progress or fixed-clock XY cost, not conflicting targets')
    receiving_sigma=c['reward'].get('bootstrap_receiving_normal_sigma_deg',0.)
    if not math.isfinite(receiving_sigma) or receiving_sigma<0:
        raise ValueError('Bootstrap receiving angular width must be finite and nonnegative; zero retains cosine quality')
    if c['reward'].get('bootstrap_receiving_normal_kernel','gaussian') not in ('gaussian','cauchy'):
        raise ValueError('Unknown bootstrap receiving normal kernel')
    receiving_rate=c['reward'].get('bootstrap_receiving_guidance_per_s',0.)
    if not math.isfinite(receiving_rate) or receiving_rate<0:
        raise ValueError('Bootstrap receiving rate must be finite and nonnegative')
    if receiving_rate>0:
        # Before any completed handoff, neither prediction nor preparation may
        # make an uncaught delivery profitable. Use a conservative full flight
        # above the floor for the initial incoming interval, then the actual
        # first-transfer timeout; settled real-contact rewards are separate.
        span=max(c['task']['ball_ceiling_m']-c['task']['ball_floor_m'],0.)
        incoming=2*math.sqrt(2*span/c['physics']['gravity'])
        unpaid=(c['reward']['receiving_guidance_per_s']+c['reward']['velocity_guidance_per_s'])*incoming
        unpaid+=(c['reward']['flight_guidance_per_s']+max(receiving_rate,
            c['reward']['receiving_guidance_per_s']))*c['task']['handoff_timeout_s']
        if unpaid>=c['reward']['failure_cost']:
            raise ValueError('Bootstrap receiving assistance exceeds the uncaught-delivery failure budget')
    handoff_progress=c['reward'].get('bootstrap_handoff_progress_per_s',0.)
    handoff_limit=c['reward'].get('bootstrap_handoff_progress_limit',8)
    if not math.isfinite(handoff_progress) or handoff_progress<0:
        raise ValueError('Bootstrap handoff progress rate must be finite and nonnegative')
    if not isinstance(handoff_limit,int) or isinstance(handoff_limit,bool) or handoff_limit<2:
        raise ValueError('Bootstrap handoff progress limit must include at least the first real round trip')
    handoff_center=c['reward'].get('bootstrap_handoff_center_scale_m',0.)
    if not math.isfinite(handoff_center) or handoff_center<0:
        raise ValueError('Bootstrap handoff centering scale must be finite and nonnegative')
    if (not math.isfinite(first_rate) or first_rate<0 or not math.isfinite(first_deadband)
            or first_deadband<0 or not math.isfinite(first_scale) or first_scale<=0):
        raise ValueError('First-pass interception cost needs finite nonnegative rate/deadband and positive scale')
    if first_rate>0:
        fall=max(c['task']['air_reset_height_m'],c['task']['apex_band_m'][1])-c['control']['workspace_z_min_m']
        window=math.sqrt(2*max(fall,0.)/c['physics']['gravity'])
        margin=c['reward']['safety_failure_cost']-c['reward']['failure_cost']
        if first_rate*window>=margin:
            raise ValueError('Bounded first interception cost exceeds the ordinary/safety failure margin')
    first_left_rate=c['reward'].get('first_left_interception_x_cost_per_s',0.)
    if not math.isfinite(first_left_rate) or first_left_rate<0:
        raise ValueError('First-left interception cost needs a finite nonnegative rate')
    if first_left_rate>0:
        failure_margin=c['reward']['safety_failure_cost']-c['reward']['failure_cost']
        if first_left_rate*c['task']['handoff_timeout_s']>=failure_margin:
            raise ValueError('First-left interception cost exceeds the ordinary/safety failure margin')
    angular_scale=c['reward'].get('idle_angular_scale_rad_s',6.8)
    for field in ('startup_left_motion_cost_per_s', 'passing_outward_tilt_cost_per_s',
                  'passing_outward_travel_cost', 'wrist_midline_approach_cost_per_s',
                  'startup_left_quiet_bonus', 'startup_left_reference_cost_per_s', 'waiting_racket_motion_cost_per_s',
                  'waiting_racket_pose_cost_per_s','passing_impact_hold_cost_per_s','passing_reference_hold_cost_per_s','startup_right_stability_cost_per_s',
                  'startup_right_angular_cost_per_s','startup_right_flatness_cost_per_s','startup_right_horizontal_cost_per_s',
                  'passing_ball_spin_cost_per_s','startup_ball_spin_cost_per_s','bootstrap_departure_spin_cost',
                  'bridge_apex_quality_scale_m',
                  'passing_cycle_stability_cost_per_s','passing_joint_readiness_cost_per_s',
                  'startup_xy_anchor_per_s','startup_xy_anchor_late_per_s',
                  'startup_reference_xy_cost_multiplier','startup_reference_z_cost_per_s','passing_cycle_stability_baseline_per_s',
                  'startup_height_barrier_per_s','passing_height_margin_cost_per_s',
                  'passing_receiver_normal_hold_cost_per_s',
                  'self_clearance_cost_per_s','passing_inward_y_cost_per_s',
                  'passing_contact_center_excess_cost','passing_first_pass_idle_hold_cost_per_s',
                  'passing_interception_xy_cost_per_s','passing_interception_xy_bonus_per_s',
                  'passing_tracking_error_cost_per_s'):
        rate = c['reward'].get(field, 0.)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f'{field} must be finite and nonnegative')
    for bkey in ('region_cost_idle_only_in_passing', 'passing_receiver_face_discount',
                 'passing_recovery_exempt_motion_cost'):
        if type(c['reward'].get(bkey, False)) is not bool:
            raise ValueError(f'{bkey} must be boolean')
    for pos_field, default in (('self_clearance_margin_m', .015), ('passing_inward_y_scale_m', .040),
                               ('passing_contact_center_excess_scale_m', .015), ('passing_first_pass_idle_x_max_m', .185),
                               ('passing_interception_xy_scale_m', .020), ('passing_tracking_error_scale_rad', .08),
                               ('wrist_midline_approach_width_m', .035)):
        val = c['reward'].get(pos_field, default)
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f'{pos_field} must be finite and positive')
    for nn_field, default in (('passing_inward_y_deadband_m', .025), ('passing_contact_center_excess_radius_m', .025),
                              ('passing_interception_xy_deadband_m', .005), ('passing_tracking_error_deadband_rad', .22)):
        y_db = c['reward'].get(nn_field, default)
        if type(y_db) not in (int, float) or not math.isfinite(y_db) or y_db < 0:
            raise ValueError(f'{nn_field} must be finite and nonnegative')
    midline_lookahead=c['reward'].get('wrist_midline_lookahead_s',0.)
    if not math.isfinite(midline_lookahead) or midline_lookahead<0:
        raise ValueError('Wrist midline reward needs finite nonnegative lookahead')
    height_barrier=c['reward'].get('startup_height_barrier_per_s',0.)
    barrier_margin=c['reward'].get('startup_height_barrier_margin_m',.025)
    barrier_lookahead=c['reward'].get('startup_height_barrier_lookahead_s',.02)
    if (not math.isfinite(barrier_margin) or barrier_margin<=0
            or not math.isfinite(barrier_lookahead) or barrier_lookahead<0
            or (height_barrier>0 and (startup_z_min<=0 or startup_z<=0 or 2*barrier_margin>=startup_z-startup_z_min))):
        raise ValueError('Startup height barrier requires physical height bounds, a free interior stroke, and finite lookahead')
    passing_margin=c['reward'].get('passing_height_margin_m',.025)
    passing_lookahead=c['reward'].get('passing_height_margin_lookahead_s',.02)
    if type(c['reward'].get('passing_height_margin_use_reference',False)) is not bool:
        raise ValueError('Passing height margin reference setting must be a boolean')
    if (not math.isfinite(passing_margin) or passing_margin<=0
            or not math.isfinite(passing_lookahead) or passing_lookahead<0
            or (c['reward'].get('passing_height_margin_cost_per_s',0.)>0
                and 2*passing_margin>=c['control']['workspace_z_max_m']-c['control']['workspace_z_min_m'])):
        raise ValueError('Passing height margins require finite positive free stroke and nonnegative lookahead')
    if c['reward'].get('startup_right_stability_cost_per_s',0.)>0 and any(
            c['reward'].get(key,0.)>0 for key in ('startup_right_angular_cost_per_s',
            'startup_right_flatness_cost_per_s','startup_right_horizontal_cost_per_s')):
        raise ValueError('Use either blended startup stability or explicit physical-motion weights')
    spin_deadband=c['reward'].get('passing_ball_spin_deadband_rad_s',10.)
    spin_scale=c['reward'].get('passing_ball_spin_scale_rad_s',20.)
    if not math.isfinite(spin_deadband) or spin_deadband<0 or not math.isfinite(spin_scale) or spin_scale<=0:
        raise ValueError('Ball-spin shaping needs a nonnegative finite deadband and positive finite scale')
    spin_deadband=c['reward'].get('startup_ball_spin_deadband_rad_s',10.)
    spin_scale=c['reward'].get('startup_ball_spin_scale_rad_s',20.)
    if not math.isfinite(spin_deadband) or spin_deadband<0 or not math.isfinite(spin_scale) or spin_scale<=0:
        raise ValueError('Startup ball-spin shaping needs a nonnegative finite deadband and positive finite scale')
    for key,default in (('passing_impact_hold_normal_scale_deg',10.),('passing_impact_hold_xy_scale_m',.02)):
        if not math.isfinite(c['reward'].get(key,default)) or c['reward'].get(key,default)<=0:
            raise ValueError('Passing release-pose hold scales must be finite and positive')
    for key,default in (('passing_impact_hold_normal_deadband_deg',2.),('passing_impact_hold_xy_deadband_m',.005)):
        if not math.isfinite(c['reward'].get(key,default)) or c['reward'].get(key,default)<0:
            raise ValueError('Passing release-pose hold deadbands must be finite and nonnegative')
    if c['reward'].get('passing_joint_readiness_cost_per_s',0.)>0:
        reference=c['task'].get('right_passing_prepare_degrees',[])
        if len(reference)!=7 or any(not math.isfinite(value) for value in reference):
            raise ValueError('Passing joint readiness requires seven finite reference angles')
    start_handoffs=c['reward'].get('passing_stability_start_handoffs',2)
    if type(start_handoffs) is not int or start_handoffs<0:
        raise ValueError('Passing stability start must be a nonnegative integer; zero starts at the first real departure')
    bootstrap_start=c['reward'].get('bootstrap_cycle_stability_start_handoffs',0)
    if type(bootstrap_start) is not int or not 0<=bootstrap_start<=2:
        raise ValueError('Bootstrap cycle shaping can defer only through the first completed round trip')
    linear_tail_handoffs=c['reward'].get('bootstrap_cycle_linear_tail_handoffs',0)
    if type(linear_tail_handoffs) is not int or linear_tail_handoffs<0:
        raise ValueError('Bootstrap cycle linear-tail length must be a nonnegative handoff count')
    if c['reward'].get('passing_cycle_stability_shape','linear_tail') not in ('linear_tail','quadratic'):
        raise ValueError('Unknown passing cycle stability shape')
    angular_multiplier=c['reward'].get('passing_cycle_angular_multiplier',1.)
    if not math.isfinite(angular_multiplier) or angular_multiplier<=0:
        raise ValueError('Passing angular multiplier must be finite and positive')
    if c['reward'].get('passing_cycle_stability_baseline_per_s',0.)>0 and c['reward'].get('passing_cycle_stability_cost_per_s',0.)<=0:
        raise ValueError('Passing motion baseline requires an enabled cycle motion cost')
    for field,default in (('waiting_racket_linear_scale_m_s',.15),('waiting_racket_angular_scale_rad_s',1.),
                          ('passing_cycle_xy_scale_m_s',.075),('passing_cycle_angular_scale_rad_s',.35),
                          ('startup_right_angular_scale_rad_s',.35),('startup_right_horizontal_scale_m_s',.075)):
        val=c['reward'].get(field,default)
        if type(val) not in (int,float) or not math.isfinite(val) or val<=0:
            raise ValueError(f'{field} must be finite and positive')
    for field,default in (('passing_cycle_xy_deadband_m_s',.03),('passing_cycle_angular_deadband_rad_s',.1),
                          ('startup_right_angular_deadband_rad_s',.1),('startup_right_horizontal_deadband_m_s',.03)):
        val=c['reward'].get(field,default)
        if type(val) not in (int,float) or not math.isfinite(val) or val<0:
            raise ValueError(f'{field} must be finite and nonnegative')
    if type(c['reward'].get('startup_right_stability_linear_tail',False)) is not bool:
        raise ValueError('Startup motion linear tail must be boolean')
    anchor_hits=c['reward'].get('startup_xy_anchor_early_hits',2)
    anchor_deadband=c['reward'].get('startup_xy_anchor_deadband_m',.002)
    anchor_scale=c['reward'].get('startup_xy_anchor_scale_m',.02)
    if type(anchor_hits) is not int or anchor_hits<0 or not math.isfinite(anchor_deadband) or anchor_deadband<0 or not math.isfinite(anchor_scale) or anchor_scale<=0:
        raise ValueError('Startup XY anchor needs nonnegative early-hit count/deadband and a positive scale')
    height_deadband=c['reward'].get('startup_reference_z_deadband_m',.1)
    height_scale=c['reward'].get('startup_reference_z_scale_m',.04)
    if not math.isfinite(height_deadband) or height_deadband<0 or not math.isfinite(height_scale) or height_scale<=0:
        raise ValueError('Startup reference Z shaping requires a finite nonnegative free band and positive scale')
    for field in ('self_contact_center_excess_cost','self_apex_event_gain','self_transition_apex_event_gain','passing_apex_margin_cost'):
        value=c['reward'].get(field,0.)
        if not math.isfinite(value) or value<0:
            raise ValueError(f'{field} must be finite and nonnegative')
    if c['reward'].get('self_contact_center_metric','native') not in ('native','native_projected'):
        raise ValueError('Unknown self contact centering metric')
    if c['reward'].get('self_contact_center_clock','contact') not in ('contact','flight_time'):
        raise ValueError('Unknown self contact centering clock')
    for field in ('self_contact_center_excess_scale_m','self_apex_event_scale_m','self_transition_apex_event_scale_m','passing_apex_margin_m'):
        value=c['reward'].get(field,.1)
        if not math.isfinite(value) or value<=0:
            raise ValueError(f'{field} must be finite and positive')
    radius=c['reward'].get('self_contact_center_excess_radius_m',0.)
    if not math.isfinite(radius) or radius<0:
        raise ValueError('Self contact center radius must be finite and nonnegative')
    if c['reward'].get('startup_left_quiet_bonus', 0.) > c['reward']['self_preparation_success_bonus']:
        raise ValueError('Quiet startup credit must not exceed the one-time preparation completion bonus')
    if not math.isfinite(rest_rate) or rest_rate<0 or not math.isfinite(angular_scale) or angular_scale<=0:
        raise ValueError('Natural rest requires a nonnegative command cost and positive angular scale')
    if c["reward"]["idle_joint_scale_rad"]<=0 or c["reward"]["departure_minimum_rise_m"]<=0:
        raise ValueError("Invalid preparation or departure guidance scale")
    if c["reward"]["height_guidance_min_sigma_m"]<=0:
        raise ValueError("Height guidance needs a positive discovery width independent of quality gates")
    if not 0<c["reward"]["startup_lift_progress_gain"]<c["reward"]["failure_cost"]:
        raise ValueError("Bounded launch progress must stay below the ordinary failure penalty")
    if c['reward'].get('startup_lift_progress_mode','height_velocity') not in ('height_velocity','impulse'):
        raise ValueError('Unknown placed-launch progress mode')
    preparation=c['reward'].get('startup_preparation_fraction',0.)
    depth=c['reward'].get('startup_preparation_depth_m',.04)
    prelaunch_z_rate=c['reward'].get('startup_prelaunch_reference_z_cost_per_s',0.)
    if not math.isfinite(preparation) or not 0<=preparation<1 or not math.isfinite(depth) or depth<=0:
        raise ValueError('Preparation must reserve less than the existing progress budget and use positive depth')
    if preparation>0 and not (0<c['control'].get('startup_reference_z_min_m',0.)
            <c['task']['nominal_right_site_m'][2]-depth):
        raise ValueError('Preparatory reward depth must fit above the placed-start lower safety bound')
    if not math.isfinite(prelaunch_z_rate) or prelaunch_z_rate<0:
        raise ValueError('Prelaunch reference height cost must be finite and nonnegative')
    request_rate=c['reward'].get('startup_prelaunch_request_cost_per_s',0.)
    request_scale=c['reward'].get('startup_prelaunch_request_scale_m_s',.25)
    if not math.isfinite(request_rate) or request_rate<0 or not math.isfinite(request_scale) or request_scale<=0:
        raise ValueError('Prelaunch request cost needs a finite nonnegative rate and positive velocity scale')
    if request_rate>0 and preparation<=0:
        raise ValueError('Prelaunch request cost requires a centered preparation record to release it')
    prelaunch_dip_rate=c['reward'].get('startup_prelaunch_dip_cost_per_s',0.)
    if not math.isfinite(prelaunch_dip_rate) or prelaunch_dip_rate<0:
        raise ValueError('Prelaunch dip cost must be finite and nonnegative')
    launch_rate=c['reward'].get('startup_launch_velocity_per_s',0.)
    launch_target=c['reward'].get('startup_launch_velocity_target_m_s',.8)
    launch_window=c['reward'].get('startup_launch_velocity_window_s',.35)
    if not all(math.isfinite(x) for x in (launch_rate,launch_target,launch_window)) or launch_rate<0 or launch_target<=0 or not 0<=launch_window<=c['task']['startup_timeout_s']:
        raise ValueError('Physical launch guidance needs a finite nonnegative rate/window and positive speed')
    if launch_rate>0 and (request_rate>0 or preparation>0):
        raise ValueError('Physical upward launch guidance cannot require a rewarded downward preparation or punish upward requests')
    anchor_rates=c['reward'].get('startup_autonomous_xy_anchor_rates_per_s',[])
    if anchor_rates and (len(anchor_rates)!=3 or any(not math.isfinite(x) or x<0 for x in anchor_rates)):
        raise ValueError('Autonomous XY anchoring declares nonnegative early, transition and late rates')
    for key in ('startup_early_racket_xy_cost_per_s','startup_early_ball_xy_cost_per_s','startup_early_ball_xy_deadband_m_s'):
        value=c['reward'].get(key,0.)
        if not math.isfinite(value) or value<0:raise ValueError('Early lateral stabilization requires finite nonnegative rates/deadband')
    ball_scale=c['reward'].get('startup_early_ball_xy_scale_m_s',.025)
    if not math.isfinite(ball_scale) or ball_scale<=0:raise ValueError('Early lateral ball speed needs a positive scale')
    launch_budget=launch_rate*launch_window
    first_departure=c['reward'].get('startup_first_departure_gain',0.)
    first_center_scale=c['reward'].get('startup_first_departure_center_scale_m',.025)
    if not math.isfinite(first_departure) or first_departure<0 or not math.isfinite(first_center_scale) or first_center_scale<=0:
        raise ValueError('First placed departure needs a finite bounded gain and positive centering scale')
    placed=c["task"]["nominal_right_site_m"][2]+c["physics"]["ball_radius"]+c["physics"]["racket_half_thickness"]
    if c["task"]["apex_target_m"]<=placed:
        raise ValueError("Autonomous launch velocity requires a target apex above the placed ball")
    if not 0<c["reward"]["self_sustain_per_s"]<c["reward"]["handoff_final_per_s"]:
        raise ValueError("Self-flight sustain credit must be positive and below passing reward")
    if c["reward"]["self_height_per_s"]<=0 or c["reward"]["self_height_scale_m"]<=0:
        raise ValueError("True self flights require positive broad height guidance")
    first_gain=c["reward"]["self_preparation_launch_quality_bonus"]
    first_scale=c["reward"]["self_preparation_launch_height_scale_m"]
    if not math.isfinite(first_gain) or first_gain<0 or not math.isfinite(first_scale) or first_scale<=0:
        raise ValueError("Optional first-launch quality needs a nonnegative finite gain and positive finite scale")
    weights=c["reward"]["self_quality_weights"]
    if c["reward"]["self_center_scale_m"]<=0 or c["reward"]["self_bounce_per_s"]<=0 or len(weights)!=2 or any(w<=0 for w in weights) or abs(sum(weights)-1.)>1e-9:
        raise ValueError("Self quality needs positive native-centering and precision-height weights summing to one")
    self_rate=sum(c["reward"][k] for k in ("flight_guidance_per_s","self_receiving_guidance_per_s",
                  "self_bounce_per_s","self_sustain_per_s","self_height_per_s","self_velocity_guidance_per_s"))
    self_failure=c['reward'].get('self_failure_cost',c['reward']['failure_cost'])
    self_safety=c['reward'].get('self_safety_failure_cost',c['reward']['safety_failure_cost'])
    if not math.isfinite(self_failure) or self_failure<c['reward']['failure_cost'] or not math.isfinite(self_safety) or self_safety<max(self_failure,c['reward']['safety_failure_cost']):
        raise ValueError('Self ordinary/safety failure costs must preserve the failure ordering')
    # Apex events use observed disjoint flight ages, divided by a fixed
    # nominal ascent time. Include that positive upper bound in the contract.
    g=c["physics"]["gravity"];span=c["task"]["ball_ceiling_m"]-c["task"]["ball_floor_m"]
    if g<=0 or span<=0:
        raise ValueError("Startup flight bound requires positive gravity and height span")
    steady_age=math.sqrt(2*(c['task']['apex_target_m']-placed)/g)
    apex_rate=c['reward'].get('self_apex_event_gain',0.)/steady_age
    schedule=c['task'].get('startup_apex_schedule_m',[])
    if schedule:
        transition_age=math.sqrt(2*(min(schedule)-placed)/g)
        apex_rate=max(apex_rate,c['reward'].get('self_transition_apex_event_gain',0.)/transition_age)
    failed_preparation=(self_rate+apex_rate)*c["task"]["startup_timeout_s"]+c["reward"]["startup_lift_progress_gain"]+launch_budget+first_departure+c["reward"]["launch_bonus"]-self_failure
    precision_fraction=c['reward'].get('self_preparation_precision_fraction',0.)
    precision_scale=c['reward'].get('self_preparation_precision_scale_m',.003)
    if not math.isfinite(precision_fraction) or not 0<=precision_fraction<=1 or not math.isfinite(precision_scale) or precision_scale<=0:
        raise ValueError('Preparation precision requires a fraction in [0,1] and positive finite scale')
    excess=max(c['task']['center_threshold_m']-c['curriculum']['center_final_m'],0.)/precision_scale
    minimum_credit=c['reward']['self_preparation_success_bonus']*(1.-precision_fraction*(1.-math.exp(-excess**2)))
    if minimum_credit<=failed_preparation:
        raise ValueError("Actual stable preparation must outrank spending its timeout collecting guidance")
    flight_upper=2*math.sqrt(2*span/g)
    if c["reward"]["self_receiving_guidance_per_s"]<=0 or min(c["reward"]["self_intercept_scale_m"],c["reward"]["self_ready_height_scale_m"])<=0:
        raise ValueError("Declare positive startup recovery guidance and distance scales")
    weights=c["reward"]["self_recovery_weights"]
    if len(weights)!=3 or any(w<=0 for w in weights) or abs(sum(weights)-1.)>1e-9:
        raise ValueError("Self recovery declares positive normal/interception/height weights summing to one")
    guidance=c["reward"]["flight_guidance_per_s"]+c["reward"]["self_receiving_guidance_per_s"]-c["reward"]["startup_cost_per_s"]
    failed_upper=c["reward"]["startup_lift_progress_gain"]+launch_budget+first_departure+c["reward"]["launch_bonus"]+max(guidance,0.)*flight_upper
    if failed_upper+apex_rate*flight_upper>=self_failure:
        raise ValueError("A failed first launch without a real self catch must have negative net credit")
    incoming_height=c["task"]["air_reset_height_m"]-c["task"]["ball_floor_m"]
    if incoming_height<=0 or c["reward"]["self_velocity_guidance_per_s"]<=0:
        raise ValueError("Declare a falling self delivery and positive self-departure guidance")
    incoming_upper=math.sqrt(2*incoming_height/g)
    self_air_upper=(c["reward"]["self_receiving_guidance_per_s"]+c["reward"]["self_velocity_guidance_per_s"])*incoming_upper+max(guidance,0.)*flight_upper
    if self_air_upper+apex_rate*flight_upper>=self_failure:
        raise ValueError("A failed first synthetic self return must have negative net credit")
    bridge_air_upper=(c["reward"]["receiving_guidance_per_s"]+c["reward"]["velocity_guidance_per_s"])*incoming_upper
    bridge_air_upper+=(c["reward"]["flight_guidance_per_s"]+c["reward"]["receiving_guidance_per_s"])*flight_upper
    if bridge_air_upper>=c["reward"]["failure_cost"]:
        raise ValueError("A failed first vertical pass must have negative net guidance credit")
    if not 0<c["reward"]["receiver_alignment_lead_s"]<=c["task"]["handoff_timeout_s"]:
        raise ValueError("Invalid receiving guidance rate or approach window")
    if min(c["reward"]["receiver_intercept_scale_m"],c["reward"]["receiver_intercept_final_scale_m"],c["reward"]["handoff_final_per_s"])<=0 or c["reward"]["flight_target_scale_m"]<=0 or any(c["reward"][k]<0 for k in ("flight_guidance_per_s","receiving_guidance_per_s","velocity_guidance_per_s")):
        raise ValueError("Invalid racket-plane interception cost or distance scale")
    stage_names=c['curriculum']['stage_names']
    stage_count=len(stage_names)
    if (stage_count not in (12,13) or stage_names!=list(STAGE_NAMES[:stage_count])
            or any(len(c['curriculum'][k])!=stage_count for k in ('durations_s','window_updates'))):
        raise ValueError('Declare the twelve retained courses and optional 1200-second full-task course')
    bridge_duration=c['curriculum']['durations_s'][BRIDGE_STAGE]
    if not math.isfinite(bridge_duration) or bridge_duration<0:
        raise ValueError('Vertical bridge duration must be finite and nonnegative; zero retains the historical round trip')
    if (c['curriculum']['durations_s'][SELF_AIR_STAGE]!=c['task']['startup_timeout_s']
            or c['curriculum']['durations_s'][LAUNCH_STABLE_STAGE]!=c['task']['startup_timeout_s']+hold):
        raise ValueError("Preparation activation spans must match startup plus its declared hold")
    preparation_coverage=(c['task']['startup_timeout_s']+hold)/(c['n_steps']*c['control']['dt'])
    if c['curriculum']['window_updates'][LAUNCH_STABLE_STAGE]<math.ceil(preparation_coverage):
        raise ValueError('Placed preparation statistics window must cover startup plus its complete hold')
    if c['curriculum']['hold_updates']!=5:
        raise ValueError('Full tasks require five consecutive all-gate passes')
    for full_stage in range(FINAL_STAGE,stage_count):
        duration=c['curriculum']['durations_s'][full_stage]
        if not math.isfinite(duration) or duration<300:
            raise ValueError('Full tasks require at least 300 seconds')
        coverage=(duration+c['task']['startup_timeout_s'])/(c['n_steps']*c['control']['dt'])
        if c['curriculum']['window_updates'][full_stage]<math.ceil(coverage):
            raise ValueError('Every full-task window must cover its complete duration plus startup')
    if not .95<=c["curriculum"]["success_rate"]<=1. or c["curriculum"]["minimum_episodes"]<200:
        raise ValueError("Final success target must be in [0.95, 1] with at least 200 ended episodes")
    final_success=c['curriculum'].get('final_success_rate',c['curriculum']['success_rate'])
    if type(c['curriculum'].get('startup_center_final_gate',False)) is not bool:
        raise ValueError('Final startup centering gate must be an explicit boolean')
    if type(final_success) not in (float,int) or not math.isfinite(final_success) or not .95<=final_success<=1.:
        raise ValueError('Final success target must be finite and in [0.95, 1]')
    rehearsal=c['curriculum'].get('rehearsal',[])
    seen=set();counts={}
    if not isinstance(rehearsal,list):raise ValueError('Rehearsal must declare fixed training cohorts')
    for row in rehearsal:
        if not isinstance(row,list) or len(row)!=3:raise ValueError('Rehearsal rows are [stage, earlier stage, lane fraction]')
        stage,anchor,fraction=row
        if (type(stage) is not int or type(anchor) is not int or not 0<=anchor<stage<stage_count
                or type(fraction) not in (float,int) or not math.isfinite(fraction) or not 0<fraction<1
                or (stage,anchor) in seen):
            raise ValueError('Rehearsal requires distinct earlier tasks and positive finite fractions')
        seen.add((stage,anchor));counts[stage]=counts.get(stage,0)+int(c['n_envs']*fraction)
        if int(c['n_envs']*fraction)<2 or counts[stage]>=c['n_envs']:
            raise ValueError('Rehearsal must retain primary lanes and both receiver sides')
    restarts=c["curriculum"]["exploration_restarts"]
    if ("exploration_restart_stage" in c["curriculum"]
            or not isinstance(restarts,list) or any(not isinstance(row,list) or len(row)!=2 for row in restarts)
            or ([row[0] for row in restarts]!=[SELF_AIR_STAGE,LAUNCH_STABLE_STAGE]
                and not (restarts==[] and rest_coef>0 and c.get('actor_std_transform')=='phase'))
            or any(type(index) is not int or type(value) not in (int,float) or not math.isfinite(value)
                   or not c["min_log_std"]<=value<=c["max_log_std"] for index,value in restarts)):
        raise ValueError("Declare bounded log-std restarts at self-air and placed-ball course entry")
    if c["curriculum"]["stagger_start_stage"]!=6 or not 0<=c["curriculum"]["stagger_span_fraction"]<=1:
        raise ValueError("Declare deterministic precision-stage activation within one target duration")
    schedules=c["curriculum"]["optimizer_by_stage"]
    if len(schedules)!=stage_count or any(len(row)!=3 or row[0]<=0 or row[1]<0 or row[2]<=0 for row in schedules):
        raise ValueError("Each stage declares base learning-rate, entropy and log-std LR multipliers")
    cutoffs=c["curriculum"]["precision_after_updates_by_stage"]
    ratio=c["curriculum"]["precision_learning_rate_ratio"]
    if len(cutoffs)!=stage_count or any(type(v) is not int or v<0 for v in cutoffs) or not 0<ratio<=1:
        raise ValueError("Declare nonnegative full-update refinement cutoffs and a learning-rate ratio in (0,1]")
    def finite(value):
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        if isinstance(value, list):
            return all(finite(v) for v in value)
        return not isinstance(value, float) or math.isfinite(value)
    if not finite(c):
        raise ValueError("Nonfinite MJX configuration")
