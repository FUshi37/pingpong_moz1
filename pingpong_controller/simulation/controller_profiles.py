"""Versioned MOZ1 arm controller simulation parameter profiles (RMP + low-level PD).

Pure Python with zero JAX, MuJoCo, or ROS imports so configuration resolution,
preflight checks, and deployment tooling can inspect and select controller
parameter sets without initializing numerical backends.

Version history:
- ``v1`` (``moz1_ctrl_v1_legacy``): Legacy MOZ1 controller (``/mx_mix_command``,
  position-only Kalman RMP, Dec-2026 V321/V325/``recovered_rmp_rmpmd_v2``
  baseline). Preserved verbatim; never overwritten.
- ``v2`` (``moz1_ctrl_v2_20261216_vff``): Updated MOZ1 velocity-feedforward RMP
  controller (``/mx_robot_cmd`` ``MechUnitValueArray``, ``joint_cmd_mode=2``,
  ``publish_velocity=True``, ``/mx_robot_state``), bypassing the position-only
  Kalman differentiator and 10-tick target moving average (``rmp_input_mode=
  "position_velocity"``, ``rmp_target_filter=1``). Identified from
  ``session_20261216_142345.tar.gz`` (14 real replay runs across 7 trajectories
  x 2 repeats) in 1 kHz coupled MuJoCo/MJX with FP32 HIGHEST precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ACT_DIM = 7
DEFAULT_CONTROLLER_VERSION = "v1"
LATEST_CONTROLLER_VERSION = "v2"


@dataclass(frozen=True)
class ControllerSimProfile:
    """Immutable simulation parameters for one versioned MOZ1 arm controller."""

    version: str
    profile_id: str
    description: str
    command_protocol: str
    command_topic: str
    state_topic: str
    joint_cmd_mode: int
    publish_velocity: bool
    rmp_input_mode: str
    source_dataset: str
    source_archive_sha256: str | None
    source_manifest_sha256: str | None
    identified_date: str

    # Low-level MuJoCo/MJX PD actuator & joint inertia/damping multipliers
    pd_kp: tuple[float, ...]
    pd_kd: tuple[float, ...]
    pd_velocity_feedforward: bool
    damping_scale: tuple[float, ...]
    armature_scale: tuple[float, ...]

    # 1 kHz recovered Movax RMP parameters & downstream output delay (ticks @ 1 kHz)
    rmp_kp: tuple[float, ...]
    rmp_kd: tuple[float, ...]
    rmp_angle_gap: float
    rmp_acc_weight: float
    rmp_velocity_feedforward: float
    rmp_acceleration_feedforward: float
    rmp_target_filter: int
    rmp_output_filter: int
    rmp_process_var: float
    rmp_measure_var: float
    rmp_target_delay_ticks: int
    rmp_output_delay_ticks: tuple[int, ...]
    rmp_jerk_limit: bool

    # Verified holdout identification summary (informational provenance)
    holdout_joint_rms_deg: float | None = None
    holdout_ee_pos_rms_mm: float | None = None
    holdout_paddle_tilt_rms_deg: float | None = None
    holdout_r2_q: float | None = None
    holdout_r2_qd: float | None = None

    def to_control_overrides(self) -> dict[str, Any]:
        """Return the ``[training.control]`` key-value overrides for this version."""
        return {
            "controller_profile": self.version,
            "rmp_input_mode": self.rmp_input_mode,
            "pd_kp": list(self.pd_kp),
            "pd_kd": list(self.pd_kd),
            "pd_velocity_feedforward": bool(self.pd_velocity_feedforward),
            "damping_scale": list(self.damping_scale),
            "armature_scale": list(self.armature_scale),
            "rmp_kp": list(self.rmp_kp),
            "rmp_kd": list(self.rmp_kd),
            "rmp_angle_gap": float(self.rmp_angle_gap),
            "rmp_acc_weight": float(self.rmp_acc_weight),
            "rmp_velocity_feedforward": float(self.rmp_velocity_feedforward),
            "rmp_acceleration_feedforward": float(self.rmp_acceleration_feedforward),
            "rmp_target_filter": int(self.rmp_target_filter),
            "rmp_output_filter": int(self.rmp_output_filter),
            "rmp_process_var": float(self.rmp_process_var),
            "rmp_measure_var": float(self.rmp_measure_var),
            "rmp_target_delay_ticks": int(self.rmp_target_delay_ticks),
            "rmp_output_delay_ticks": list(self.rmp_output_delay_ticks),
            "rmp_jerk_limit": bool(self.rmp_jerk_limit),
        }


CONTROLLER_V1 = ControllerSimProfile(
    version="v1",
    profile_id="moz1_ctrl_v1_legacy",
    description=(
        "Legacy MOZ1 controller baseline (recovered_rmp_rmpmd_v2, Dec-2026 V321/V325; "
        "position-only Kalman RMP, ~100 ms total lag, legacy J2 rmp_kd=36.8, servo VFF enabled)."
    ),
    command_protocol="mx_mix_command",
    command_topic="/mx_mix_command",
    state_topic="/joint_states",
    joint_cmd_mode=0,
    publish_velocity=False,
    rmp_input_mode="position_only",
    source_dataset="real_20261210_v321_v325_baseline",
    source_archive_sha256=None,
    source_manifest_sha256=None,
    identified_date="2026-12-10",
    pd_kp=(112320.0, 184320.0, 133650.0, 73200.0, 30420.0, 62100.0, 35100.0),
    pd_kd=(9048.0, 9604.8, 9570.0, 4071.6, 3712.0, 5000.0, 2030.0),
    pd_velocity_feedforward=True,
    damping_scale=(0.6084, 0.9984, 0.9984, 1.92, 0.58, 1.17, 0.78),
    armature_scale=(0.4524, 1.65, 0.92, 1.22, 0.58, 0.5336, 0.58),
    rmp_kp=(400.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0),
    rmp_kd=(40.0, 40.0, 36.8, 40.0, 40.0, 40.0, 40.0),
    rmp_angle_gap=0.034906585,
    rmp_acc_weight=0.001,
    rmp_velocity_feedforward=0.5,
    rmp_acceleration_feedforward=0.0,
    rmp_target_filter=10,
    rmp_output_filter=35,
    rmp_process_var=50.0,
    rmp_measure_var=0.0001,
    rmp_target_delay_ticks=3,
    rmp_output_delay_ticks=(18, 19, 19, 18, 18, 18, 18),
    rmp_jerk_limit=False,
)


CONTROLLER_V2 = ControllerSimProfile(
    version="v2",
    profile_id="moz1_ctrl_v2_20261216_vff",
    description=(
        "Updated MOZ1 velocity-feedforward RMP controller (/mx_robot_cmd MechUnitValueArray "
        "joint_cmd_mode=2, publish_velocity=True, /mx_robot_state); direct position+velocity "
        "input (rmp_target_filter=1, Kalman differentiator bypassed, output_filter=35) + pure "
        "position PD with zeta in [1.20, 2.23], matching unseen real replay holdout below the "
        "hardware repeatability floor (0.0266 deg overall, 0.0147 deg / 0.192 mm on smooth meas)."
    ),
    command_protocol="mech_unit_value_array",
    command_topic="/mx_robot_cmd",
    state_topic="/mx_robot_state",
    joint_cmd_mode=2,
    publish_velocity=True,
    rmp_input_mode="position_velocity",
    source_dataset="session_20261216_142345.tar.gz",
    source_archive_sha256="cf12b084a45fbe4e82488053db85a93ed702b796cdbd9d438d5c4abfd89ef699",
    source_manifest_sha256="46700fc1892ae47abda3fbf39d4c4f15e6687d053d3e9f2180576e56cb0fad51",
    identified_date="2026-12-16",
    pd_kp=(200000.0, 200000.0, 96987.88, 187408.91, 55610.83, 119496.73, 58468.42),
    pd_kd=(1293.87, 1284.26, 548.16, 1031.34, 123.52, 329.86, 168.34),
    pd_velocity_feedforward=False,
    damping_scale=(1.659826, 4.034412, 0.2, 4.593697, 4.688115, 0.766163, 4.949154),
    armature_scale=(2.5, 1.810118, 1.823244, 1.719487, 2.5, 0.4, 2.337245),
    rmp_kp=(393.0109, 400.5235, 399.8152, 395.6756, 397.7188, 394.6198, 395.9311),
    rmp_kd=(38.7586, 39.7331, 39.5878, 38.9501, 39.466, 39.2852, 39.4392),
    rmp_angle_gap=0.034906585,
    rmp_acc_weight=0.001,
    rmp_velocity_feedforward=0.505198,
    rmp_acceleration_feedforward=0.0,
    rmp_target_filter=1,
    rmp_output_filter=35,
    rmp_process_var=50.0,
    rmp_measure_var=0.0001,
    rmp_target_delay_ticks=3,
    rmp_output_delay_ticks=(6, 6, 7, 7, 10, 9, 9),
    rmp_jerk_limit=False,
    holdout_joint_rms_deg=0.026646,
    holdout_ee_pos_rms_mm=0.460292,
    holdout_paddle_tilt_rms_deg=0.035658,
    holdout_r2_q=0.999975,
    holdout_r2_qd=0.999644,
)


CONTROLLER_SIM_PROFILES: dict[str, ControllerSimProfile] = {
    CONTROLLER_V1.version: CONTROLLER_V1,
    CONTROLLER_V2.version: CONTROLLER_V2,
}


def list_controller_versions() -> tuple[str, ...]:
    """Return all registered controller simulation parameter versions in order."""
    return tuple(CONTROLLER_SIM_PROFILES.keys())


def get_controller_profile(version: str) -> ControllerSimProfile:
    """Lookup a versioned controller simulation profile by version key (e.g. 'v1', 'v2')."""
    if version not in CONTROLLER_SIM_PROFILES:
        supported = ", ".join(list_controller_versions())
        raise ValueError(f"Unknown controller_profile {version!r}; supported versions: {supported}")
    return CONTROLLER_SIM_PROFILES[version]


def control_config_overrides(version: str) -> dict[str, Any]:
    """Return a fresh ``[training.control]`` override dictionary for ``version``."""
    return get_controller_profile(version).to_control_overrides()


def apply_controller_profile(control_cfg: dict[str, Any], version: str) -> dict[str, Any]:
    """Return a copy of ``control_cfg`` updated with the parameter set for ``version``."""
    merged = dict(control_cfg)
    merged.update(control_config_overrides(version))
    return merged
