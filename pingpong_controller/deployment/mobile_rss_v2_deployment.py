"""Unified 200 Hz v2 (mode=2 pos+vel) Zero-JAX 3-DoF Deployment Controller, Safety Supervisor & Telemetry.

Matches the Dec-16 MOZ1 controller v2 contract (``/mx_robot_cmd`` MechUnitValueArray,
``joint_cmd_mode=2``, ``publish_velocity=True``, ``rmp_input_mode="position_velocity"``):
  - Outputs synchronized ``(q_ref_cmd, qd_ref_cmd, u_base_cmd)`` at 200 Hz.
  - Loads both ``mobile_straight_v2`` (conservative first-flight mode) and ``mobile_rss_v3`` /
    ``mobile_rss_v3_ood`` (full 3-DoF + doorway + yaw mode) zero-JAX pure-NumPy bundles.
  - One-click upper & lower baseline switching:
      upper: ``viabplan | viabplan_two_bounce | nomplan | track_mpc | fixed_T | uniform_mppi_5 | viabplan_line``
      lower: ``histrl | dr_rl | ik | ik_rls_deploy``
  - Hard 200 Hz SafetySupervisorV2 with latching SAFE_STOP (zero base vel + bumpless posture hold)
    on Mocap blackout (>250 ms), ball out-of-box, max_travel_m breach, odom jump, joint limit/overspeed,
    or non-finite sensor readings.
  - Standardized HardwareTelemetryLogger & offline Table I/II evaluator for Round-1 robot experiments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from pingpong_controller.deployment.d455_ball_tracker import (
    BallTrackerState,
    init_ball_tracker_np,
    step_ball_tracker_np,
)
from pingpong_controller.deployment.mobile_straight_numpy_runtime import (
    DEFAULT_BASE_LEVER_ARM_M,
    DEFAULT_FLOOR_TILT_DEG,
    DEFAULT_MOCAP_MINUS_ODOM_DELAY_S,
    MobileStraightNumpyPolicy,
    compute_explicit_ball_features_np,
    mocap_base_xy_from_rigid_body,
)
from pingpong_controller.tasks.mobile_straight_juggling.spec import (
    ACT_DIM,
    BALL_HIST_FRAMES,
    HIST_FEAT_DIM,
    HIST_LEN,
    HIST_STRIDE,
)
from pingpong_controller.tasks.mobile_straight_juggling.viabplan_3dof import (
    BaseState3D,
    PlanOutput3D,
    ViabPlan3DoF,
    clip_wheel_polytope_batch,
)
from pingpong_controller.tasks.mobile_straight_juggling.viabplan_line import (
    DecodedPhysics,
    FilteredPhysics,
    OnlinePhysicsFilter,
    StraightMission,
    ViabPlanLine,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SafetyLimitsV2:
    """Hard hardware safety guardrails for 200 Hz deployment."""

    max_blackout_s: float = 0.250
    ball_z_min_m: float = 0.78
    ball_z_max_m: float = 2.12
    ball_xy_box_m: float = 0.34
    max_travel_m: float = 2.00
    max_travel_soft_margin_m: float = 0.04
    max_travel_hard_margin_m: float = 0.08
    max_odom_lin_m_s: float = 1.40
    max_odom_yaw_rad_s: float = 2.40
    max_odom_accel_m_s2: float = 14.0
    max_odom_yaw_accel_rad_s2: float = 25.0
    joint_limit_margin_rad: float = 0.025
    joint_speed_overshoot: float = 1.05
    v_speed_cap_m_s: float = 0.35
    w_speed_cap_rad_s: float = 1.35


@dataclass
class DeploymentCommandV2:
    """Synchronized 200 Hz v2 (mode=2) command packet for MOZ1 right arm + omnidirectional base."""

    q_ref_cmd: np.ndarray          # (7,) rad
    qd_ref_cmd: np.ndarray         # (7,) rad/s
    u_base_cmd: np.ndarray         # (3,) [vx_b, vy_b, wz] m/s, rad/s
    joint_cmd_mode: int = 2
    publish_velocity: bool = True
    rmp_input_mode: str = "position_velocity"
    safety_state: str = "NORMAL"   # "NORMAL" | "SAFE_STOP"
    fault_flags: tuple[str, ...] = ()
    cbf_intervened: bool = False
    phase: int = 0
    upper_solve_ms: float = 0.0
    lower_solve_ms: float = 0.0
    target_T_s: float = 0.52
    decoded_phys: DecodedPhysics = field(default_factory=DecodedPhysics)
    filtered_phys: FilteredPhysics = field(default_factory=FilteredPhysics)


class SafetySupervisorV2:
    """200 Hz deterministic safety monitor with latching SAFE_STOP and zero-jump recovery."""

    def __init__(
        self,
        qmin: np.ndarray,
        qmax: np.ndarray,
        vmax: np.ndarray,
        nom_site_pos: np.ndarray,
        limits: SafetyLimitsV2 | None = None,
        dt: float = 0.005,
    ) -> None:
        self.qmin = np.asarray(qmin, dtype=np.float64)
        self.qmax = np.asarray(qmax, dtype=np.float64)
        self.vmax = np.asarray(vmax, dtype=np.float64)
        self.nom_site_pos = np.asarray(nom_site_pos, dtype=np.float64)
        self.limits = limits or SafetyLimitsV2()
        self.dt = float(dt)
        self.reset()

    def reset(self) -> None:
        self.latched_stop = False
        self.active_faults: list[str] = []
        self._prev_odom: np.ndarray | None = None
        self._hold_q: np.ndarray | None = None

    def check_inputs(
        self,
        *,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        base_pos_xy: np.ndarray,
        base_yaw: float,
        odom_vel_body: np.ndarray,
        ball_body_pos: np.ndarray | None,
        ball_world_pos: np.ndarray | None = None,
        ball_age_s: float,
        ball_check_active: bool = True,
    ) -> tuple[bool, tuple[str, ...]]:
        """Validate all 200 Hz sensor inputs; latch SAFE_STOP on any hard fault."""
        faults: list[str] = []
        arrs = [q_meas, dq_meas, base_pos_xy, odom_vel_body]
        if ball_body_pos is not None:
            arrs.append(ball_body_pos)
        if ball_world_pos is not None:
            arrs.append(ball_world_pos)
        if (not math.isfinite(float(base_yaw))) or (not math.isfinite(float(ball_age_s))) or any(
            not bool(np.all(np.isfinite(a))) for a in arrs
        ):
            faults.append("NAN_OR_INF_INPUT")
        else:
            lim = self.limits
            qm = np.asarray(q_meas, dtype=np.float64)
            dqm = np.asarray(dq_meas, dtype=np.float64)
            od = np.asarray(odom_vel_body, dtype=np.float64)
            bxy = np.asarray(base_pos_xy, dtype=np.float64)

            if np.any(qm < self.qmin - lim.joint_limit_margin_rad) or np.any(qm > self.qmax + lim.joint_limit_margin_rad):
                faults.append("JOINT_LIMIT_BREACH")
            if np.any(np.abs(dqm) > lim.joint_speed_overshoot * self.vmax):
                faults.append("JOINT_OVERSPEED")

            r_base = float(np.hypot(bxy[0], bxy[1]))
            if r_base > lim.max_travel_m + lim.max_travel_hard_margin_m:
                faults.append("MAX_TRAVEL_EXCEEDED")

            if float(np.hypot(od[0], od[1])) > lim.max_odom_lin_m_s or abs(float(od[2])) > lim.max_odom_yaw_rad_s:
                faults.append("ODOM_SPEED_OUT_OF_RANGE")
            if self._prev_odom is not None:
                dv_lin = float(np.hypot(od[0] - self._prev_odom[0], od[1] - self._prev_odom[1])) / self.dt
                dv_yaw = abs(float(od[2] - self._prev_odom[2])) / self.dt
                if dv_lin > lim.max_odom_accel_m_s2 or dv_yaw > lim.max_odom_yaw_accel_rad_s2:
                    faults.append("ODOM_JUMP")
            self._prev_odom = od.copy()

            if ball_check_active:
                if float(ball_age_s) > lim.max_blackout_s:
                    faults.append("MOCAP_BLACKOUT")
                if ball_body_pos is not None:
                    pb = np.asarray(ball_body_pos, dtype=np.float64)
                    if (
                        pb[2] < lim.ball_z_min_m
                        or pb[2] > lim.ball_z_max_m
                        or abs(pb[0] - self.nom_site_pos[0]) > lim.ball_xy_box_m
                        or abs(pb[1] - self.nom_site_pos[1]) > lim.ball_xy_box_m
                    ):
                        faults.append("BALL_OUT_OF_BOX")

        if faults:
            self.latched_stop = True
            for f in faults:
                if f not in self.active_faults:
                    self.active_faults.append(f)
        return (not self.latched_stop), tuple(self.active_faults)

    def filter_commands(
        self,
        *,
        q_ref_prev: np.ndarray,
        q_ref_cmd: np.ndarray,
        qd_ref_cmd: np.ndarray,
        u_base_cmd: np.ndarray,
        base_pos_xy: np.ndarray,
        base_yaw: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Enforce soft travel boundary, speed ladder, non-finite protection, and SAFE_STOP hold."""
        q_prev = np.asarray(q_ref_prev, dtype=np.float64)
        if self.latched_stop or (not bool(np.all(np.isfinite(q_ref_cmd)))) or (not bool(np.all(np.isfinite(qd_ref_cmd)))) or (not bool(np.all(np.isfinite(u_base_cmd)))):
            if not self.latched_stop:
                self.latched_stop = True
                self.active_faults.append("NON_FINITE_COMMAND")
            if self._hold_q is None:
                self._hold_q = np.clip(q_prev, self.qmin, self.qmax)
            return self._hold_q.copy(), np.zeros(ACT_DIM, dtype=np.float64), np.zeros(3, dtype=np.float64)

        # Strict per-step joint increment & velocity clamp (zero jump guarantee!)
        max_dq = self.vmax * self.dt
        q_out = np.clip(q_prev + np.clip(np.asarray(q_ref_cmd, dtype=np.float64) - q_prev, -max_dq, max_dq), self.qmin, self.qmax)
        qd_out = np.clip((q_out - q_prev) / self.dt, -self.vmax, self.vmax)

        # Speed-ladder & 4-wheel polytope clamp on base velocity
        u_out = clip_wheel_polytope_batch(
            np.asarray(u_base_cmd, dtype=np.float64),
            v_speed_cap=self.limits.v_speed_cap_m_s,
            w_axis_max=min(1.445, self.limits.w_speed_cap_rad_s),
        )
        # Soft radial outward brake guard near max_travel_m
        bxy = np.asarray(base_pos_xy, dtype=np.float64)
        r_now = float(np.hypot(bxy[0], bxy[1]))
        if r_now >= self.limits.max_travel_m - self.limits.max_travel_soft_margin_m:
            c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
            vw_x = c * u_out[0] - s * u_out[1]
            vw_y = s * u_out[0] + c * u_out[1]
            out_dot = bxy[0] * vw_x + bxy[1] * vw_y
            if out_dot > 0.0 and r_now > 1e-6:
                # Project outward radial velocity component to zero while keeping tangential/inward motion
                nx, ny = bxy[0] / r_now, bxy[1] / r_now
                rad_v = nx * vw_x + ny * vw_y
                vw_x -= rad_v * nx
                vw_y -= rad_v * ny
                u_out[0] = c * vw_x + s * vw_y
                u_out[1] = -s * vw_x + c * vw_y
        return q_out, qd_out, u_out


class MobileRSSV2DeploymentController:
    """Unified 200 Hz v2 (mode=2 pos+vel) deployment controller for straight-line & 3-DoF RSS juggling."""

    def __init__(
        self,
        *,
        policy: MobileStraightNumpyPolicy | None,
        cbf_projector: Any,
        q_prep: np.ndarray,
        qmin: np.ndarray,
        qmax: np.ndarray,
        vmax: np.ndarray,
        nom_site_pos: np.ndarray,
        settings: dict[str, Any] | None = None,
        upper_mode: str = "viabplan",
        lower_mode: str = "histrl",
        scenario: Any | None = None,
        straight_mission: StraightMission | None = None,
        safety_limits: SafetyLimitsV2 | None = None,
        dt: float = 0.005,
        enable_safety_supervisor: bool = True,
        seed: int = 0,
    ) -> None:
        self.policy = policy
        self.cbf_projector = cbf_projector
        self.q_prep = np.asarray(q_prep, dtype=np.float64)
        self.qmin = np.asarray(qmin, dtype=np.float64)
        self.qmax = np.asarray(qmax, dtype=np.float64)
        self.vmax = np.asarray(vmax, dtype=np.float64)
        self.nom_site_pos = np.asarray(nom_site_pos, dtype=np.float64)
        self.settings = settings or {}
        self.upper_mode = str(upper_mode)
        self.lower_mode = str(lower_mode)
        self.scenario = scenario
        self.straight_mission = straight_mission
        self.dt = float(dt)
        self.enable_safety_supervisor = bool(enable_safety_supervisor)
        t_cfg = self.settings.get("task", {})
        default_z_floor = float(t_cfg.get("ball_floor_m", 0.78))
        self.safety_limits = safety_limits or SafetyLimitsV2(ball_z_min_m=min(0.78, default_z_floor))
        self.use_ball_tracker = bool(
            (self.policy is not None and getattr(self.policy, "use_ball_tracker", False))
            or t_cfg.get("d455_ball_tracker_enabled", False)
        )
        self.tracker_smooth = bool(
            (self.policy is not None and getattr(self.policy, "tracker_smooth", False))
            or t_cfg.get("d455_tracker_smooth", False)
        )
        raw_tmode = t_cfg.get("d455_tracker_mode", None)
        self.tracker_mode = (
            str(raw_tmode).strip().lower()
            if (raw_tmode is not None and str(raw_tmode).strip())
            else (
                str(getattr(self.policy, "tracker_mode", ""))
                if (self.policy is not None and getattr(self.policy, "tracker_mode", ""))
                else ("smooth" if self.tracker_smooth else "default")
            )
        )
        self.tracker_rest_z_max = float(self.nom_site_pos[2]) + 0.0235 + 0.025
        self.default_guided_apex_m = float(t_cfg.get("apex_target_m", 1.425))
        self.supervisor = SafetySupervisorV2(self.qmin, self.qmax, self.vmax, self.nom_site_pos, self.safety_limits, dt=dt)

        # Build upper planner (either full 3-DoF ViabPlan3DoF or straight ViabPlanLine)
        self.planner_3dof: ViabPlan3DoF | None = None
        self.planner_line: ViabPlanLine | None = None
        if self.upper_mode == "viabplan_line":
            self.planner_line = ViabPlanLine(
                nom_xy=self.nom_site_pos[:2],
                nom_z=float(self.nom_site_pos[2]),
                v_max_m_s=float(self.safety_limits.v_speed_cap_m_s),
                max_travel_m=float(self.safety_limits.max_travel_m),
                seed=seed,
            )
        else:
            self.planner_3dof = ViabPlan3DoF(
                mode=self.upper_mode,
                settings=self.settings,
                nom_xy=self.nom_site_pos[:2],
                nom_z=float(self.nom_site_pos[2]),
                v_speed_cap=float(self.safety_limits.v_speed_cap_m_s),
                max_travel_m=float(self.safety_limits.max_travel_m),
                seed=seed,
            )

        self.ik_ctrl = None
        if self.lower_mode in ("ik", "ik_rls_deploy"):
            from pingpong_controller.tasks.mobile_straight_juggling.v2_twin_benchmark import V2TwinIKController

            self.ik_ctrl = V2TwinIKController(
                cbf_projector, self.q_prep, self.vmax, self.nom_site_pos, mode=self.lower_mode, dt=dt
            )

        self.phys_filter = OnlinePhysicsFilter()
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.phase = 0
        self.mobile_start_time_s: float | None = None
        self._mobile_plan_initialized = False
        self.q_ref = self.q_prep.astype(np.float32).copy()
        self.qd_ref = np.zeros(ACT_DIM, dtype=np.float64)
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.ball_hist_w = np.tile(
            (self.nom_site_pos + np.array([0.0, 0.0, 0.0235])).astype(np.float32)[None, :],
            (BALL_HIST_FRAMES, 1),
        )
        self.age_hist = np.zeros(BALL_HIST_FRAMES, dtype=np.float32)
        self.hist_buf = np.zeros((HIST_LEN, HIST_FEAT_DIM), dtype=np.float32)
        self.last_hist_ball_b = self.nom_site_pos.astype(np.float32).copy()
        self.last_valid_v_ball_w = np.zeros(3, dtype=np.float64)
        self.ball_tracker: BallTrackerState | None = None
        self._prev_raw_ball_w: np.ndarray | None = None
        self._prev_raw_ball_age_s: float = 0.0
        self.decoded_phys = DecodedPhysics()
        self.phys_filter.reset()
        self.filtered_phys = self.phys_filter.state
        self.supervisor.reset()
        if self.planner_3dof is not None:
            self.planner_3dof.reset()
        if self.ik_ctrl is not None:
            self.ik_ctrl.reset()
        if self.policy is not None:
            self.policy._cached_z = np.zeros(16, dtype=np.float32)
        self.last_plan_3d = PlanOutput3D(
            u_base_cmd=np.zeros(3, dtype=np.float64),
            target_next_xy=self.nom_site_pos[:2].copy(),
            target_T_s=0.52,
            v_out_des_body=np.array([0.0, 0.0, 2.55], dtype=np.float64),
            v_out_des_hit_body=np.array([0.0, 0.0, 2.55], dtype=np.float64),
            p_hit_pred_body=self.nom_site_pos.copy(),
            t_hit_s=0.25,
            v_base_pred_hit=np.zeros(3, dtype=np.float64),
            n_nom_body=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            vz_arm_nom=0.25,
            p_next_world_xy=self.nom_site_pos[:2].copy(),
            sigma_xy_cm=(2.0, 2.0),
            sigma_z_cm=1.0,
            z_apex_pred_m=1.40,
            z_ceil_min_m=2.25,
            target_T2_s=0.52,
            solve_time_ms=0.0,
        )

    def enable_mobile_phase(self, now_s: float) -> None:
        if self.phase == 0:
            self.phase = 1
            self.mobile_start_time_s = float(now_s)
            self._mobile_plan_initialized = False

    def step_200hz(
        self,
        *,
        now_s: float,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        p_pad_b: np.ndarray,
        R_pad_b: np.ndarray,
        base_pos_xy: np.ndarray,
        base_yaw: float,
        odom_vel_body: np.ndarray,
        ball_world_pos: np.ndarray | None,
        ball_age_s: float,
        ball_frame_fresh: bool | None = None,
        guided_apex_m: float | None = None,
        ball_check_active: bool = True,
    ) -> DeploymentCommandV2:
        """Execute one 200 Hz control tick, returning synchronized v2 mode=2 command + safety state."""
        t_lo0 = time.perf_counter()
        self.step_count += 1

        # Compute body-frame ball position for safety check (guarding non-finite inputs first)
        ball_body_cur: np.ndarray | None = None
        if ball_world_pos is not None and bool(np.all(np.isfinite(ball_world_pos))) and bool(np.all(np.isfinite(base_pos_xy))) and math.isfinite(float(base_yaw)):
            c_s, s_s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
            dx0 = float(ball_world_pos[0]) - float(base_pos_xy[0])
            dy0 = float(ball_world_pos[1]) - float(base_pos_xy[1])
            ball_body_cur = np.array([c_s * dx0 + s_s * dy0, -s_s * dx0 + c_s * dy0, float(ball_world_pos[2])], dtype=np.float64)

        if self.enable_safety_supervisor:
            safe_ok, faults = self.supervisor.check_inputs(
                q_meas=q_meas,
                dq_meas=dq_meas,
                base_pos_xy=base_pos_xy,
                base_yaw=base_yaw,
                odom_vel_body=odom_vel_body,
                ball_body_pos=ball_body_cur,
                ball_world_pos=ball_world_pos,
                ball_age_s=ball_age_s,
                ball_check_active=ball_check_active,
            )
            if not safe_ok:
                q_safe, qd_safe, u_safe = self.supervisor.filter_commands(
                    q_ref_prev=self.q_ref,
                    q_ref_cmd=self.q_ref,
                    qd_ref_cmd=np.zeros(ACT_DIM),
                    u_base_cmd=np.zeros(3),
                    base_pos_xy=np.zeros(2),
                    base_yaw=0.0,
                )
                self.q_ref = q_safe.astype(np.float32)
                self.qd_ref = qd_safe
                return DeploymentCommandV2(
                    q_ref_cmd=q_safe,
                    qd_ref_cmd=qd_safe,
                    u_base_cmd=u_safe,
                    safety_state="SAFE_STOP",
                    fault_flags=faults,
                    phase=self.phase,
                    lower_solve_ms=(time.perf_counter() - t_lo0) * 1000.0,
                    decoded_phys=self.decoded_phys,
                    filtered_phys=self.filtered_phys,
                )

        c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
        if ball_world_pos is not None:
            raw_w = np.asarray(ball_world_pos, dtype=np.float32)
            raw_age = float(ball_age_s)
            if ball_frame_fresh is None:
                if self._prev_raw_ball_w is None:
                    is_fresh = True
                else:
                    is_fresh = bool(
                        (raw_age < self._prev_raw_ball_age_s + 0.5 * self.dt)
                        or (float(np.linalg.norm(raw_w - self._prev_raw_ball_w)) > 1e-6)
                    )
            else:
                is_fresh = bool(ball_frame_fresh)
            self._prev_raw_ball_w = raw_w.copy()
            self._prev_raw_ball_age_s = raw_age
        else:
            raw_w = self.ball_hist_w[0]
            raw_age = float(self.age_hist[0] + self.dt)
            is_fresh = False

        if self.use_ball_tracker:
            if self.step_count == 1 or self.ball_tracker is None:
                init_h = np.tile(raw_w[None, :], (BALL_HIST_FRAMES, 1))
                init_a = np.full(BALL_HIST_FRAMES, raw_age, dtype=np.float32)
                self.ball_tracker = init_ball_tracker_np(init_h, init_a)
                latest_w = self.ball_tracker.p_hat.copy()
                latest_age = 0.0
            else:
                self.ball_tracker, latest_w, latest_age = step_ball_tracker_np(
                    self.ball_tracker,
                    raw_w,
                    raw_age,
                    is_fresh,
                    dt_ctrl=self.dt,
                    rest_z_max=self.tracker_rest_z_max,
                    smooth_mode=self.tracker_smooth,
                    tracker_mode=self.tracker_mode,
                )
        else:
            latest_w = raw_w
            latest_age = raw_age

        if self.step_count == 1:
            self.ball_hist_w = np.tile(latest_w[None, :], (BALL_HIST_FRAMES, 1))
            self.age_hist = np.full(BALL_HIST_FRAMES, latest_age, dtype=np.float32)
        else:
            self.ball_hist_w = np.concatenate([latest_w[None, :], self.ball_hist_w[:-1]], axis=0)
            self.age_hist = np.concatenate([np.array([latest_age], dtype=np.float32), self.age_hist[:-1]], axis=0)

        dx = self.ball_hist_w[:, 0] - float(base_pos_xy[0])
        dy = self.ball_hist_w[:, 1] - float(base_pos_xy[1])
        p_hist_b = np.stack([c * dx + s * dy, -s * dx + c * dy, self.ball_hist_w[:, 2]], axis=-1).astype(np.float32)
        if self.step_count == 1:
            self.last_hist_ball_b = p_hist_b[0].copy()

        # 20 Hz history push
        recompute_z = (self.step_count % HIST_STRIDE == 0) or (self.step_count == 1)
        if recompute_z:
            dp_50ms = np.clip(p_hist_b[0] - self.last_hist_ball_b, -0.35, 0.35)
            hframe = np.concatenate(
                [
                    (p_hist_b[0] - self.nom_site_pos.astype(np.float32)) * 3.0,
                    dp_50ms * 10.0,
                    np.array([min(float(self.age_hist[0]) / 0.25, 1.0)], dtype=np.float32),
                    (np.asarray(p_pad_b, dtype=np.float32) - self.nom_site_pos.astype(np.float32)) * 5.0,
                    (np.asarray(R_pad_b[:, 2], dtype=np.float32) - np.array([0.0, 0.0, 1.0], dtype=np.float32)) * 5.0,
                    np.asarray(q_meas, dtype=np.float32) - self.q_prep.astype(np.float32),
                    self.prev_action,
                    np.asarray(odom_vel_body, dtype=np.float32),
                    np.array([(float(self.last_plan_3d.target_T_s) - 0.52) / 0.12], dtype=np.float32),
                ]
            ).astype(np.float32)
            if self.step_count == 1:
                self.hist_buf = np.tile(hframe[None, :], (HIST_LEN, 1))
            else:
                self.hist_buf = np.concatenate([self.hist_buf[1:], hframe[None, :]], axis=0)
            self.last_hist_ball_b = p_hist_b[0].copy()

        # Exact inertial world ball velocity & causal blackout hold (or causal world-frame tracker v_hat!)
        if self.use_ball_tracker and self.ball_tracker is not None:
            ball_occluded = float(self.age_hist[0]) > 0.045
            v_ball_w_at_obs = self.ball_tracker.v_hat.astype(np.float64).copy()
            v_ball_w = v_ball_w_at_obs.copy()
            self.last_valid_v_ball_w = v_ball_w_at_obs.copy()
            plan_obs_lat_s = 0.0
        else:
            k_span = min(5, BALL_HIST_FRAMES - 1)
            dt_span = float(k_span * self.dt + self.age_hist[k_span] - self.age_hist[0])
            ball_occluded = (float(self.age_hist[0]) > 0.045) or (dt_span < 0.008)
            if (not ball_occluded) and dt_span >= 0.008:
                v_ball_w_at_obs = np.clip((self.ball_hist_w[0] - self.ball_hist_w[k_span]) / dt_span, -4.5, 4.5).astype(np.float64)
                self.last_valid_v_ball_w = v_ball_w_at_obs.copy()
            else:
                v_ball_w_at_obs = self.last_valid_v_ball_w.copy()
            lat_occ = min(float(self.age_hist[0]), 0.25) if ball_occluded else 0.0
            v_ball_w = v_ball_w_at_obs + np.array([0.0, 0.0, -9.81 * lat_occ], dtype=np.float64)
            plan_obs_lat_s = min(float(self.age_hist[0]), 0.25)
        v_ball_w_b = np.array([c * v_ball_w[0] + s * v_ball_w[1], -s * v_ball_w[0] + c * v_ball_w[1], v_ball_w[2]], dtype=np.float64)
        wz_od = float(odom_vel_body[2])
        v_ball_rel_b = v_ball_w_b - np.array(
            [float(odom_vel_body[0]) - wz_od * float(p_hist_b[0, 1]), float(odom_vel_body[1]) + wz_od * float(p_hist_b[0, 0]), 0.0],
            dtype=np.float64,
        )

        # 50 Hz online physics filter & upper co-planner
        upper_ms = 0.0
        if (self.step_count % 4 == 0) or (self.step_count == 1):
            if not ball_occluded:
                self.filtered_phys = self.phys_filter.update(
                    self.decoded_phys,
                    base_yaw=float(base_yaw),
                    now_s=float(now_s),
                    ball_vz_world=float(v_ball_w_at_obs[2]),
                )
            if self.phase == 1 and self.mobile_start_time_s is not None:
                t_mob = float(now_s) - self.mobile_start_time_s
                if self.planner_line is not None and self.straight_mission is not None:
                    pl_out = self.planner_line.solve(
                        t_mob,
                        base_pos_xy,
                        odom_vel_body[:2],
                        p_hist_b[0],
                        v_ball_rel_b,
                        self.straight_mission,
                        DecodedPhysics(
                            mount_roll_rad=self.filtered_phys.mount_roll_rad,
                            mount_pitch_rad=self.filtered_phys.mount_pitch_rad,
                            aero_body_xy=self.filtered_phys.aero_body_xy,
                            e_eff=self.filtered_phys.e_eff,
                            confidence=self.filtered_phys.confidence,
                        ),
                    )
                    upper_ms = float(pl_out.solve_time_ms)
                    self.last_plan_3d = PlanOutput3D(
                        u_base_cmd=pl_out.u_base_cmd,
                        target_next_xy=pl_out.target_next_xy,
                        target_T_s=pl_out.target_T_s,
                        v_out_des_body=pl_out.v_out_des_body,
                        v_out_des_hit_body=pl_out.v_out_des_body,
                        p_hit_pred_body=self.nom_site_pos.copy(),
                        t_hit_s=0.25,
                        v_base_pred_hit=np.array([odom_vel_body[0], odom_vel_body[1], 0.0]),
                        n_nom_body=np.array([0.0, 0.0, 1.0]),
                        vz_arm_nom=0.25,
                        p_next_world_xy=np.asarray(base_pos_xy) + pl_out.target_next_xy,
                        sigma_xy_cm=(pl_out.sigma_major_cm, pl_out.sigma_major_cm),
                        sigma_z_cm=1.0,
                        z_apex_pred_m=1.40,
                        z_ceil_min_m=self.straight_mission.ceiling_z_m,
                        target_T2_s=pl_out.target_T_s,
                        solve_time_ms=upper_ms,
                    )
                elif self.planner_3dof is not None and self.scenario is not None:
                    base_st = BaseState3D(
                        x=float(base_pos_xy[0]),
                        y=float(base_pos_xy[1]),
                        psi=float(base_yaw),
                        vx_body=float(odom_vel_body[0]),
                        vy_body=float(odom_vel_body[1]),
                        wz=float(odom_vel_body[2]),
                    )
                    self.last_plan_3d = self.planner_3dof.solve(
                        t_mob,
                        base_st,
                        self.ball_hist_w[0].astype(np.float64),
                        v_ball_w_at_obs,
                        self.scenario,
                        self.filtered_phys,
                        obs_latency_s=plan_obs_lat_s,
                    )
                    upper_ms = float(self.last_plan_3d.solve_time_ms)
                self._mobile_plan_initialized = True

        # 200 Hz lower policy (HistRL / DR-RL / IK / IK-RLS)
        cbf_intervened = False
        q_prev = self.q_ref.astype(np.float64).copy()
        if self.lower_mode in ("histrl", "dr_rl"):
            assert self.policy is not None
            pos_scale = np.array([0.25, 0.15, 0.40], dtype=np.float32)
            if self.phase == 0:
                eff_guided_apex = self.default_guided_apex_m if guided_apex_m is None else float(guided_apex_m)
                vz_g = math.sqrt(2.0 * 9.81 * max(eff_guided_apex - float(self.nom_site_pos[2]) - 0.0235, 0.08))
                eff_T = 2.0 * vz_g / 9.81
                v_out_des = np.array([0.0, 0.0, vz_g], dtype=np.float32)
                tgt_xy = self.nom_site_pos[:2].astype(np.float32)
                mob_ramp = 0.0
                u_base = np.zeros(3, dtype=np.float64)
            else:
                eff_T = float(self.last_plan_3d.target_T_s)
                v_out_des = self.last_plan_3d.v_out_des_body.astype(np.float32)
                tgt_xy = self.last_plan_3d.target_next_xy.astype(np.float32)
                mob_ramp = min(max((float(now_s) - (self.mobile_start_time_s or float(now_s))) / 0.5, 0.0), 1.0)
                u_base = self.last_plan_3d.u_base_cmd.copy()

            obs_parts = [
                np.asarray(q_meas, dtype=np.float32) - self.q_prep.astype(np.float32),
                np.asarray(dq_meas, dtype=np.float32) / self.vmax.astype(np.float32),
                (self.q_ref - np.asarray(q_meas, dtype=np.float32)) / 0.35,
                self.prev_action,
                (np.asarray(p_pad_b, dtype=np.float32) - self.nom_site_pos.astype(np.float32)) / np.array([0.25, 0.15, 0.20], dtype=np.float32),
                np.asarray(R_pad_b[:, :2], dtype=np.float32).ravel(),
                ((p_hist_b - self.nom_site_pos.astype(np.float32)[None, :]) / pos_scale[None, :]).ravel(),
                np.clip(self.age_hist / 0.25, 0.0, 1.0),
                np.array([1.0 if latest_age < 0.25 else 0.0], dtype=np.float32),
                np.asarray(odom_vel_body, dtype=np.float32),
                (tgt_xy - self.nom_site_pos[:2].astype(np.float32)) / 0.15,
                np.array([(eff_T - 0.52) / 0.12], dtype=np.float32),
                v_out_des - np.array([0.0, 0.0, 2.55], dtype=np.float32),
            ]
            if self.policy.explicit_ball_features:
                ws_z_lo = float(self.cbf_projector.ws_lower[2]) if (self.cbf_projector is not None and hasattr(self.cbf_projector, "ws_lower")) else 0.96
                ws_z_hi = float(self.cbf_projector.ws_upper[2]) if (self.cbf_projector is not None and hasattr(self.cbf_projector, "ws_upper")) else 1.15
                obs_parts.append(
                    compute_explicit_ball_features_np(
                        p_meas_w=self.ball_hist_w[0],
                        v_obs_w=v_ball_w_at_obs,
                        age_s=0.0 if (self.use_ball_tracker and self.ball_tracker is not None) else float(self.age_hist[0]),
                        base_pos_xy=base_pos_xy,
                        base_yaw=float(base_yaw),
                        odom_vel_body=odom_vel_body,
                        p_pad_b=p_pad_b,
                        nom_site_pos=self.nom_site_pos,
                        ws_z_bounds=(ws_z_lo, ws_z_hi),
                    )
                )
            obs_parts.append(np.array([float(self.phase), float(mob_ramp)], dtype=np.float32))
            actor_obs = np.concatenate(obs_parts).astype(np.float32)

            action, z = self.policy.act(actor_obs, self.hist_buf, recompute_z=recompute_z)
            if recompute_z:
                conf = float(np.clip((self.step_count - 240) / 100.0, 0.0, 1.0))
                self.decoded_phys = self.policy.decode_physics(z, confidence=conf)

            if not bool(np.all(np.isfinite(action))):
                q_raw = np.full(ACT_DIM, float("nan"), dtype=np.float64)
                qd_raw = np.full(ACT_DIM, float("nan"), dtype=np.float64)
            elif self.cbf_projector is not None:
                q_next, executed, cbf_intervened = self.cbf_projector(self.q_ref, np.asarray(q_meas, dtype=np.float32), action)
                q_raw = q_next.astype(np.float64)
                self.prev_action = executed
                qd_raw = (q_raw - q_prev) / self.dt
            else:
                self.prev_action = np.clip(action, -1.0, 1.0).astype(np.float32)
                q_raw = q_prev + self.prev_action.astype(np.float64) * self.vmax * self.dt
                qd_raw = (q_raw - q_prev) / self.dt
        else:
            assert self.ik_ctrl is not None
            u_base = np.zeros(3, dtype=np.float64) if self.phase == 0 else self.last_plan_3d.u_base_cmd.copy()
            q_raw, qd_raw = self.ik_ctrl.step_200hz(
                now_s=float(now_s),
                q_meas=np.asarray(q_meas, dtype=np.float64),
                p_ball_obs_b=p_hist_b[0].astype(np.float64),
                v_ball_obs_rel_b=v_ball_rel_b,
                plan=self.last_plan_3d,
            )

        if self.enable_safety_supervisor:
            q_cmd, qd_cmd, u_cmd = self.supervisor.filter_commands(
                q_ref_prev=q_prev,
                q_ref_cmd=q_raw,
                qd_ref_cmd=qd_raw,
                u_base_cmd=u_base,
                base_pos_xy=base_pos_xy,
                base_yaw=base_yaw,
            )
            state_str = "SAFE_STOP" if self.supervisor.latched_stop else "NORMAL"
            fault_tuple = tuple(self.supervisor.active_faults)
        else:
            q_cmd, qd_cmd, u_cmd = q_raw, qd_raw, u_base
            state_str = "NORMAL"
            fault_tuple = ()

        self.q_ref = q_cmd.astype(np.float32)
        self.qd_ref = qd_cmd
        lower_ms = (time.perf_counter() - t_lo0) * 1000.0
        return DeploymentCommandV2(
            q_ref_cmd=q_cmd,
            qd_ref_cmd=qd_cmd,
            u_base_cmd=u_cmd,
            safety_state=state_str,
            fault_flags=fault_tuple,
            cbf_intervened=bool(cbf_intervened),
            phase=self.phase,
            upper_solve_ms=upper_ms,
            lower_solve_ms=lower_ms,
            target_T_s=float(self.last_plan_3d.target_T_s),
            decoded_phys=self.decoded_phys,
            filtered_phys=self.filtered_phys,
        )


# ---------------------------------------------------------------------------
# Standardized Real-Robot Telemetry Logger & Offline Table I/II Evaluator
# ---------------------------------------------------------------------------


class HardwareTelemetryLogger:
    """Streaming 200 Hz JSONL telemetry recorder for Round-1 MOZ1 real-robot trials."""

    SCHEMA_VERSION = "moz1_mobile_juggle_telemetry_v2"

    def __init__(self, log_path: Path, metadata: dict[str, Any]) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.log_path.open("w", encoding="utf-8")
        header = {
            "record_type": "header",
            "schema": self.SCHEMA_VERSION,
            "created_unix_s": time.time(),
            "lever_arm_m": DEFAULT_BASE_LEVER_ARM_M.tolist(),
            "floor_tilt_deg": DEFAULT_FLOOR_TILT_DEG,
            "mocap_minus_odom_delay_s": DEFAULT_MOCAP_MINUS_ODOM_DELAY_S,
            **metadata,
        }
        self._fp.write(json.dumps(header) + "\n")
        self._fp.flush()

    def log_tick(
        self,
        *,
        t_s: float,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        base_xy: np.ndarray,
        base_yaw: float,
        odom_vel: np.ndarray,
        ball_world: np.ndarray | None,
        ball_age_s: float,
        ref_xy: np.ndarray,
        ref_yaw: float,
        tube_half_width_m: float,
        ceiling_z_m: float,
        cmd: DeploymentCommandV2,
        impact_ecc_m: float | None = None,
        land_err_m: float | None = None,
    ) -> None:
        row = {
            "record_type": "tick",
            "t": round(float(t_s), 4),
            "phase": int(cmd.phase),
            "safety": cmd.safety_state,
            "faults": list(cmd.fault_flags),
            "q": [round(float(x), 5) for x in q_meas],
            "dq": [round(float(x), 4) for x in dq_meas],
            "q_cmd": [round(float(x), 5) for x in cmd.q_ref_cmd],
            "qd_cmd": [round(float(x), 4) for x in cmd.qd_ref_cmd],
            "u_base": [round(float(x), 4) for x in cmd.u_base_cmd],
            "base": [round(float(base_xy[0]), 4), round(float(base_xy[1]), 4), round(float(base_yaw), 4)],
            "odom": [round(float(x), 4) for x in odom_vel],
            "ref": [round(float(ref_xy[0]), 4), round(float(ref_xy[1]), 4), round(float(ref_yaw), 4)],
            "tube_m": round(float(tube_half_width_m), 4),
            "ceil_z": round(float(ceiling_z_m), 4),
            "ball_w": [round(float(x), 4) for x in ball_world] if ball_world is not None else None,
            "ball_age_s": round(float(ball_age_s), 4),
            "target_T": round(float(cmd.target_T_s), 4),
            "aero_hat_w": [round(float(cmd.filtered_phys.aero_world_xy[0]), 3), round(float(cmd.filtered_phys.aero_world_xy[1]), 3)],
            "e_hat": round(float(cmd.filtered_phys.e_eff), 3),
            "up_ms": round(float(cmd.upper_solve_ms), 3),
            "lo_ms": round(float(cmd.lower_solve_ms), 3),
            "ecc_m": round(float(impact_ecc_m), 5) if impact_ecc_m is not None else None,
            "land_m": round(float(land_err_m), 5) if land_err_m is not None else None,
        }
        self._fp.write(json.dumps(row) + "\n")

    def close(self) -> None:
        self._fp.flush()
        self._fp.close()


def evaluate_telemetry_log(
    log_path: Path,
    *,
    plot_output_path: Path | None = None,
) -> dict[str, Any]:
    """Offline evaluator producing Table I/II metrics and optional time-series diagnostic figure."""
    header: dict[str, Any] = {}
    ticks: list[dict[str, Any]] = []
    with Path(log_path).open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("record_type") == "header":
                header = rec
            elif rec.get("record_type") == "tick":
                ticks.append(rec)
    if not ticks:
        return {"log_path": str(log_path), "n_ticks": 0, "error": "empty_log"}

    mob_ticks = [r for r in ticks if int(r["phase"]) == 1]
    use_ticks = mob_ticks if mob_ticks else ticks
    devs = [math.hypot(r["base"][0] - r["ref"][0], r["base"][1] - r["ref"][1]) for r in use_ticks]
    tubes = [float(r["tube_m"]) for r in use_ticks]
    tube_ok = all(d <= tw for d, tw in zip(devs, tubes))
    ball_zs = [float(r["ball_w"][2]) for r in use_ticks if r["ball_w"] is not None]
    ceil_ok = all((float(r["ball_w"][2]) + 0.020 <= float(r["ceil_z"])) for r in use_ticks if r["ball_w"] is not None)
    safe_stops = [r for r in ticks if r["safety"] != "NORMAL"]
    fault_set = sorted({fl for r in ticks for fl in r.get("faults", [])})
    eccs = [float(r["ecc_m"]) * 1000.0 for r in use_ticks if r.get("ecc_m") is not None]
    lands = [float(r["land_m"]) * 100.0 for r in use_ticks if r.get("land_m") is not None]
    up_ms = [float(r["up_ms"]) for r in use_ticks if float(r["up_ms"]) > 0.0]
    lo_ms = [float(r["lo_ms"]) for r in use_ticks]

    # Check maximum joint command step (smoothness / zero-jump audit)
    q_cmds = np.asarray([r["q_cmd"] for r in ticks], dtype=np.float64)
    max_dq_step = float(np.max(np.abs(np.diff(q_cmds, axis=0)))) if len(q_cmds) > 1 else 0.0

    summary = {
        "log_path": str(log_path),
        "schema": header.get("schema", "unknown"),
        "metadata": {k: v for k, v in header.items() if k not in ("record_type",)},
        "n_ticks": len(ticks),
        "duration_s": round(float(ticks[-1]["t"] - ticks[0]["t"]), 3),
        "survived": len(safe_stops) == 0,
        "tube_compliant": bool(tube_ok),
        "ceiling_compliant": bool(ceil_ok),
        "base_rmse_cm": round(math.sqrt(float(np.mean(np.square(devs)))) * 100.0, 3),
        "max_dev_cm": round(max(devs) * 100.0, 3),
        "man_err_cm": round(float(np.mean(lands)), 3) if lands else None,
        "man_p95_cm": round(float(np.percentile(lands, 95)), 3) if lands else None,
        "center_ecc_mm": round(float(np.mean(eccs)), 3) if eccs else None,
        "n_hits_logged": len(eccs),
        "max_ball_z_m": round(max(ball_zs), 4) if ball_zs else None,
        "upper_ms_p50": round(float(np.median(up_ms)), 3) if up_ms else 0.0,
        "upper_ms_p99": round(float(np.percentile(up_ms, 99)), 3) if up_ms else 0.0,
        "lower_ms_p50": round(float(np.median(lo_ms)), 3) if lo_ms else 0.0,
        "lower_ms_p99": round(float(np.percentile(lo_ms, 99)), 3) if lo_ms else 0.0,
        "max_q_cmd_step_rad": round(max_dq_step, 5),
        "safe_stop_count": len(safe_stops),
        "fault_flags": fault_set,
    }

    if plot_output_path is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ts = [r["t"] for r in use_ticks]
        fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
        axes[0].plot(ts, [d * 100.0 for d in devs], label="Base Dev [cm]", lw=1.6)
        axes[0].plot(ts, [tw * 100.0 for tw in tubes], "r--", label="Tube Limit [cm]", lw=1.2)
        axes[0].set_ylabel("Base Dev [cm]")
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.3)

        bz = [r["ball_w"][2] if r["ball_w"] is not None else float("nan") for r in use_ticks]
        cz = [r["ceil_z"] for r in use_ticks]
        axes[1].plot(ts, bz, label="Ball Z [m]", lw=1.4)
        axes[1].plot(ts, cz, "r--", label="Ceiling Z [m]", lw=1.2)
        axes[1].set_ylabel("Height [m]")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        ax_w = [r["aero_hat_w"][0] for r in use_ticks]
        ay_w = [r["aero_hat_w"][1] for r in use_ticks]
        eh = [r["e_hat"] for r in use_ticks]
        axes[2].plot(ts, ax_w, label="a_w,x hat [m/s^2]")
        axes[2].plot(ts, ay_w, label="a_w,y hat [m/s^2]")
        axes[2].plot(ts, eh, "k--", label="e hat")
        axes[2].set_xlabel("Time [s]")
        axes[2].set_ylabel("Decoded Phys")
        axes[2].legend(loc="upper right")
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(f"MOZ1 v2 Deployment Diagnostics ({Path(log_path).name})")
        fig.tight_layout()
        Path(plot_output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_output_path, dpi=150)
        plt.close(fig)
        summary["diagnostic_plot"] = str(plot_output_path)

    return summary
