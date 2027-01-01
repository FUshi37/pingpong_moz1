"""Pure-Python contract, dimensions, curriculum, and config validation for mobile_straight_juggling.

Deliberately imports no JAX, MuJoCo, or ROS libraries so ``resolve`` and
``preflight`` work cleanly without numerical backends.
"""

from __future__ import annotations

import math
from typing import Any


TASK_NAME = "mobile_straight_juggling"
OBSERVATION_SCHEMA = "mobile_straight_histrl_s2r_v1"
OBSERVATION_SCHEMA_EXPLICIT = "mobile_straight_histrl_s2r_v2_explicit"
OBSERVATION_SCHEMA_EXPLICIT_D455 = "mobile_straight_histrl_s2r_v3_explicit_d455"
SUPPORTED_OBSERVATION_SCHEMAS = (
    OBSERVATION_SCHEMA,
    OBSERVATION_SCHEMA_EXPLICIT,
    OBSERVATION_SCHEMA_EXPLICIT_D455,
)
CHECKPOINT_SCHEMA = "mobile-straight-mjx-full-v1"

# Exact deployable observation & network dimensions
ACT_DIM = 7
BALL_HIST_FRAMES = 8
ACTOR_OBS_DIM = 81
EXPLICIT_BALL_FEAT_DIM = 6
ACTOR_OBS_DIM_EXPLICIT = ACTOR_OBS_DIM + EXPLICIT_BALL_FEAT_DIM  # 87
HIST_LEN = 32
HIST_STRIDE = 10  # 200 Hz / 10 = 20 Hz over 1.6 s
HIST_FEAT_DIM = 31
LATENT_DIM = 16
PHYS_ID_DIM = 5
CRITIC_EXTRA_DIM = 32
CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_EXTRA_DIM  # 113
CRITIC_OBS_DIM_EXPLICIT = ACTOR_OBS_DIM_EXPLICIT + CRITIC_EXTRA_DIM  # 119


def explicit_ball_features_enabled(settings: dict[str, Any] | None) -> bool:
    """Return True when causal 6-D explicit intercept/ttc/v_rel_b actor features are enabled."""
    if not settings:
        return False
    return bool(settings.get("task", {}).get("explicit_ball_features", False))


def d455_ball_tracker_enabled(settings: dict[str, Any] | None) -> bool:
    """Return True when causal world-frame D455 ballistic tracker is enabled in task config."""
    if not settings:
        return False
    return bool(settings.get("task", {}).get("d455_ball_tracker_enabled", False))


def d455_tracker_smooth_enabled(settings: dict[str, Any] | None) -> bool:
    """Return True when low-jitter damped D455 tracker gains are enabled in task config."""
    if not settings:
        return False
    return bool(settings.get("task", {}).get("d455_tracker_smooth", False))


def d455_tracker_mode_for_settings(settings: dict[str, Any] | None) -> str:
    """Return causal D455 tracker mode ('default' | 'smooth' | 'fast_bounce')."""
    if not settings:
        return "default"
    tcfg = settings.get("task", {})
    raw = tcfg.get("d455_tracker_mode", None)
    if raw is not None and str(raw).strip():
        mode = str(raw).strip().lower()
        if mode not in ("default", "smooth", "fast_bounce"):
            raise ValueError(f"Unsupported d455_tracker_mode: {mode!r}")
        return mode
    return "smooth" if bool(tcfg.get("d455_tracker_smooth", False)) else "default"


def actor_obs_dim_for_settings(settings: dict[str, Any] | None) -> int:
    return ACTOR_OBS_DIM_EXPLICIT if explicit_ball_features_enabled(settings) else ACTOR_OBS_DIM


def critic_obs_dim_for_settings(settings: dict[str, Any] | None) -> int:
    return CRITIC_OBS_DIM_EXPLICIT if explicit_ball_features_enabled(settings) else CRITIC_OBS_DIM


def observation_schema_for_settings(settings: dict[str, Any] | None) -> str:
    if explicit_ball_features_enabled(settings) and d455_ball_tracker_enabled(settings):
        return OBSERVATION_SCHEMA_EXPLICIT_D455
    return OBSERVATION_SCHEMA_EXPLICIT if explicit_ball_features_enabled(settings) else OBSERVATION_SCHEMA

STAGE_NAMES = (
    "launch_stationary",
    "straight_slow_xy",
    "straight_target_xy_60s",
    "straight_full_s2r_60s",
    "straight_viabplan_polish_60s",
)

GATE_RULE_VERSION = 1


def training_input_specs(training: dict[str, Any]) -> list[dict[str, Any]]:
    """Declare any extra authenticated binary inputs (none required for v1)."""
    del training
    return []


def optimizer_schedule_values(settings: dict[str, Any], stage: int) -> tuple[float, float, float]:
    """Return (learning_rate, entropy_coef, log_std_lr_scale) for ``stage``."""
    base_lr = float(settings["learning_rate"])
    base_ent = float(settings.get("entropy_coef", 0.0003))
    base_std_scale = float(settings.get("log_std_lr_scale", 1.0))
    sched = settings["curriculum"].get("optimizer_by_stage", [])
    if sched:
        row = sched[min(max(int(stage), 0), len(sched) - 1)]
        return (
            base_lr * float(row[0]),
            base_ent * float(row[1]),
            base_std_scale * float(row[2]),
        )
    return base_lr, base_ent, base_std_scale


def stage_spec(settings: dict[str, Any], stage: int) -> dict[str, Any]:
    """Return resolved per-stage parameters for stage index ``stage``."""
    cur = settings["curriculum"]
    idx = min(max(int(stage), 0), len(cur["stage_names"]) - 1)
    return {
        "name": str(cur["stage_names"][idx]),
        "episode_s": float(cur["episode_duration_s_by_stage"][idx]),
        "v_max_m_s": float(cur["v_max_m_s_by_stage"][idx]),
        "a_max_m_s2": float(cur["a_max_m_s2_by_stage"][idx]),
        "dr_scale": float(cur["dr_scale_by_stage"][idx]),
        "mobile_prob": float(cur["mobile_prob_by_stage"][idx]),
        "use_viabplan_profile": bool(cur["viabplan_profile_by_stage"][idx]),
        "window_updates": int(cur["window_updates_by_stage"][idx]),
        "min_episodes": int(cur["min_episodes_by_stage"][idx]),
        "min_success_rate": float(cur["min_success_rate_by_stage"][idx]),
        "max_land_err_m": float(cur["max_land_err_m_by_stage"][idx]),
        "min_apex_in_band": float(cur["min_apex_in_band_by_stage"][idx]),
        "max_angular_rms_deg_s": float(cur["max_angular_rms_deg_s_by_stage"][idx]),
        "min_phys_id_r2": float(cur["min_phys_id_r2_by_stage"][idx]),
        "min_stationary_success": float(cur["min_stationary_success_by_stage"][idx]),
        "min_mobile_success": float(cur.get("min_mobile_success_by_stage", [0.0] * len(cur["stage_names"]))[idx]),
        "min_mobile_travel_m": float(cur.get("min_mobile_travel_m_by_stage", [0.0] * len(cur["stage_names"]))[idx]),
        "max_center_ecc_m": float(cur.get("max_center_ecc_m_by_stage", [0.0] * len(cur["stage_names"]))[idx]),
        "max_swivel_deg": float(cur.get("max_swivel_deg_by_stage", [0.0] * len(cur["stage_names"]))[idx]),
    }


def validate_config(settings: dict[str, Any]) -> None:
    """Validate mobile_straight_juggling training configuration without JAX/MuJoCo."""
    for section in ("physics", "control", "base", "task", "reward", "curriculum"):
        if section not in settings or not isinstance(settings[section], dict):
            raise ValueError(f"mobile_straight_juggling requires [training.{section}] table")

    p = settings["physics"]
    c = settings["control"]
    b = settings["base"]
    t = settings["task"]
    cur = settings["curriculum"]

    if float(p["dt"]) <= 0.0 or float(c["dt"]) <= 0.0:
        raise ValueError("physics.dt and control.dt must be positive")
    micro = round(float(c["dt"]) / float(p["dt"]))
    if abs(micro * float(p["dt"]) - float(c["dt"])) > 1e-9 or micro < 1:
        raise ValueError("control.dt must be an integer multiple of physics.dt")

    for vec_key in ("pd_kp", "pd_kd", "damping_scale", "armature_scale", "vmax_degrees", "amax_degrees", "jmax_degrees", "rmp_kp", "rmp_kd", "rmp_output_delay_ticks"):
        if len(c[vec_key]) != ACT_DIM:
            raise ValueError(f"control.{vec_key} must have length {ACT_DIM}")

    if "controller_profile" in c:
        from pingpong_controller.simulation.controller_profiles import get_controller_profile

        profile_ver = c["controller_profile"]
        if not isinstance(profile_ver, str):
            raise ValueError("control.controller_profile must be a string version identifier")
        get_controller_profile(profile_ver)

    if "rmp_input_mode" in c:
        if c["rmp_input_mode"] not in ("position_only", "position_velocity"):
            raise ValueError(
                f"control.rmp_input_mode must be 'position_only' or 'position_velocity', got {c['rmp_input_mode']!r}"
            )

    if int(c.get("rmp_target_filter", 1)) < 1 or int(c.get("rmp_output_filter", 1)) < 1:
        raise ValueError("control.rmp_target_filter and control.rmp_output_filter must be >= 1")

    for pos_key in ("pd_kp", "pd_kd", "damping_scale", "armature_scale", "rmp_kp", "rmp_kd"):
        if any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in c[pos_key]):
            raise ValueError(f"control.{pos_key} entries must be finite and positive")
    if any(type(v) is not int or v < 0 for v in c["rmp_output_delay_ticks"]):
        raise ValueError("control.rmp_output_delay_ticks entries must be non-negative integers")

    if len(t["right_prepare_rad"]) != ACT_DIM:
        raise ValueError(f"task.right_prepare_rad must have length {ACT_DIM}")
    if "camera_model" in t and str(t["camera_model"]) not in ("mocap", "d455"):
        raise ValueError(f"task.camera_model must be 'mocap' or 'd455', got {t['camera_model']!r}")
    if "d455_head_pitch_mode" in t and str(t["d455_head_pitch_mode"]) not in ("40deg", "33deg", "mix"):
        raise ValueError(
            f"task.d455_head_pitch_mode must be '40deg', '33deg', or 'mix', got {t['d455_head_pitch_mode']!r}"
        )
    if "arm_j3_max_deg" in c and c["arm_j3_max_deg"] is not None:
        j3_lim = float(c["arm_j3_max_deg"])
        if not (50.0 <= j3_lim <= 175.0):
            raise ValueError(f"control.arm_j3_max_deg must be in [50.0, 175.0], got {j3_lim}")

    max_travel = float(t["max_travel_m"])
    if not (0.2 <= max_travel <= 5.0):
        raise ValueError(f"task.max_travel_m must be in [0.2, 5.0], got {max_travel}")
    if float(b["tested_v_max_m_s"]) <= 0.0 or float(b["delay_vx_s"]) < 0.0:
        raise ValueError("Invalid base FOPDT parameters")

    norm_i = float(p.get("ball_normalized_inertia", 2.0 / 3.0))
    if not (0.35 <= norm_i <= 0.75):
        raise ValueError(f"physics.ball_normalized_inertia out of physical sphere range: {norm_i}")

    names = tuple(cur["stage_names"])
    if not names or len(names) != len(set(names)):
        raise ValueError("curriculum.stage_names must be non-empty and unique")
    n_stages = len(names)
    per_stage_keys = (
        "episode_duration_s_by_stage",
        "v_max_m_s_by_stage",
        "a_max_m_s2_by_stage",
        "dr_scale_by_stage",
        "mobile_prob_by_stage",
        "viabplan_profile_by_stage",
        "window_updates_by_stage",
        "min_episodes_by_stage",
        "min_success_rate_by_stage",
        "max_land_err_m_by_stage",
        "min_apex_in_band_by_stage",
        "max_angular_rms_deg_s_by_stage",
        "min_phys_id_r2_by_stage",
        "min_stationary_success_by_stage",
        "optimizer_by_stage",
    )
    for key in per_stage_keys:
        if key not in cur or len(cur[key]) != n_stages:
            raise ValueError(f"curriculum.{key} must match length {n_stages}")

    # Optional v2 per-stage arrays (must match n_stages when provided)
    optional_per_stage_keys = (
        "rp_limit_deg_by_stage",
        "min_mobile_success_by_stage",
        "min_mobile_travel_m_by_stage",
        "wz_max_rad_s_by_stage",
        "xy_span_m_by_stage",
        "t_min_s_by_stage",
        "t_max_s_by_stage",
        "abrupt_reversal_prob_by_stage",
        "wheel_slip_scale_by_stage",
        "sway_mult_max_by_stage",
        "stage_transition_log_std_by_stage",
        "max_center_ecc_m_by_stage",
        "max_swivel_deg_by_stage",
        "cam_scale_by_stage",
        "failure_cost_by_stage",
    )
    for key in optional_per_stage_keys:
        if key in cur and len(cur[key]) != n_stages:
            raise ValueError(f"curriculum.{key} must match length {n_stages}")

    for s_idx in range(n_stages):
        if float(cur["v_max_m_s_by_stage"][s_idx]) > float(b["v_axis_max_m_s"]):
            raise ValueError(f"Stage {s_idx} v_max exceeds base hardware v_axis_max_m_s")
        if "wz_max_rad_s_by_stage" in cur and float(cur["wz_max_rad_s_by_stage"][s_idx]) > float(b["w_axis_max_rad_s"]):
            raise ValueError(f"Stage {s_idx} wz_max exceeds base hardware w_axis_max_rad_s")
        if "t_min_s_by_stage" in cur and "t_max_s_by_stage" in cur:
            if float(cur["t_min_s_by_stage"][s_idx]) > float(cur["t_max_s_by_stage"][s_idx]):
                raise ValueError(f"Stage {s_idx} t_min_s must be <= t_max_s")
        if int(cur["window_updates_by_stage"][s_idx]) < 1:
            raise ValueError(f"Stage {s_idx} window_updates must be >= 1")
        if not (0.0 <= float(cur["min_success_rate_by_stage"][s_idx]) <= 1.0):
            raise ValueError(f"Stage {s_idx} min_success_rate must lie in [0, 1]")

    if int(cur["hold_target"]) < 1:
        raise ValueError("curriculum.hold_target must be >= 1")

    for lim_key in ("startup_orientation_limit_deg", "mobile_orientation_limit_deg"):
        deg = float(c[lim_key])
        if not (1.0 <= deg <= 30.0) or not math.isfinite(deg):
            raise ValueError(f"control.{lim_key} must be in [1.0, 30.0] deg")
