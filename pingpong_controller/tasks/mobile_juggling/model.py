"""Build moving-base + genuine 7-DoF right-arm MuJoCo/MJX model from read-only XML.

Preserves the read-only moz1_pd_1ms_v98.xml untouched. Bakes LegWaist, LeftArm, and Head
into the verified standing pose, retains planar base motion + dynamic chassis sway
(base_x, base_y, base_roll, base_pitch, base_yaw) and the full 7-DoF actuated RightArm-0..6,
plus a 16-segment convex paddle mesh (fore_mesh16) whose geom_quat supports per-episode
unknown mounting bias (roll/pitch) independent of nominal FK (right_ee_site).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .config import DEFAULT_XML_PATH, MobileJugglingConfig


BASE_JOINT_NAMES = ("base_x", "base_y", "base_roll", "base_pitch", "base_yaw")
RIGHT_ARM_JOINTS = tuple(f"RightArm-{i}" for i in range(7))


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def euler_xy_to_quat_wxyz(roll_rad: float, pitch_rad: float) -> np.ndarray:
    """Convert small roll (X) then pitch (Y) angles to unit quaternion (w, x, y, z)."""
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)


def apply_mounting_bias_quat(q_geom_nom: np.ndarray, roll_rad: float, pitch_rad: float) -> np.ndarray:
    """Left-multiply mesh geom_quat by body-frame mounting bias (preserves mesh PCA frame!)."""
    q_bias = euler_xy_to_quat_wxyz(roll_rad, pitch_rad)
    q = quat_mul_wxyz(q_bias, q_geom_nom)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def build_mobile_7dof_model(
    cfg: MobileJugglingConfig,
    source_xml: Path = DEFAULT_XML_PATH,
) -> Tuple[mj.MjModel, Dict[str, Any]]:
    """Build MuJoCo MjModel (CPU & MJX-compatible) with moving base + 7-DoF right arm."""
    acfg = cfg.arm
    bcfg = cfg.ball

    root = ET.parse(source_xml).getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((source_xml.parent / compiler.get("meshdir", "")).resolve()))

    # Remove unneeded static obstacles (front_wall / floor contact disabled; ball-paddle pair only)
    worldbody = root.find("worldbody")
    for g in list(worldbody.findall("geom")):
        if g.get("name") == "front_wall":
            worldbody.remove(g)

    # Bake LegWaist-0..5, Head-0..1, base_z, and LeftArm-0..6 into fixed posture
    fixed_names = [f"LegWaist-{i}" for i in range(6)] + ["Head-0", "Head-1"]
    fixed_rad = dict(zip(fixed_names, np.deg2rad(acfg.fixed_pose_degrees)))
    # Rest left arm slightly lowered out of the way
    left_rest = {
        "LeftArm-0": 0.15,
        "LeftArm-1": -0.25,
        "LeftArm-2": 0.0,
        "LeftArm-3": -0.60,
        "LeftArm-4": 0.0,
        "LeftArm-5": 0.0,
        "LeftArm-6": 0.0,
    }
    fixed_rad.update(left_rest)

    keep_joints = set(BASE_JOINT_NAMES) | set(RIGHT_ARM_JOINTS)

    for body in root.findall(".//body"):
        for joint in list(body.findall("joint")):
            name = joint.get("name")
            if name in keep_joints:
                # Expand planar base joint ranges so arbitrary long paths never hit slide/yaw stops
                if name in ("base_x", "base_y"):
                    joint.set("range", "-20 20")
                elif name == "base_yaw":
                    joint.set("range", "-100 100")
                elif name in ("base_roll", "base_pitch"):
                    joint.set("range", "-0.35 0.35")
                continue
            angle = fixed_rad.get(name, 0.0) - float(joint.get("ref", 0.0))
            axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
            axis /= np.linalg.norm(axis)
            quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
            if joint.get("type", "hinge") == "slide":
                shift = np.empty(3)
                mj.mju_rotVecQuat(shift, axis * angle, quat)
                pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ") + shift
                body.set("pos", " ".join(map(str, pos)))
            else:
                delta, combined = np.empty(4), np.empty(4)
                mj.mju_axisAngle2Quat(delta, axis, angle)
                mj.mju_mulQuat(combined, quat, delta)
                body.set("quat", " ".join(map(str, combined)))
            body.remove(joint)

    # Rebuild actuator section: stiff position servos on 5 base joints + calibrated PD on 7 right-arm joints
    for sec in ("actuator", "sensor"):
        node = root.find(sec)
        if node is not None:
            root.remove(node)

    act_el = ET.SubElement(root, "actuator")
    # High-stiffness position servos track the exact hardware-identified FOPDT base trajectory & sway
    base_servo_spec = [
        ("Base-X", "base_x", "-20 20", 8e5, 2.5e4),
        ("Base-Y", "base_y", "-20 20", 8e5, 2.5e4),
        ("Base-Roll", "base_roll", "-0.35 0.35", 4e5, 1.2e4),
        ("Base-Pitch", "base_pitch", "-0.35 0.35", 4e5, 1.2e4),
        ("Base-Yaw", "base_yaw", "-100 100", 6e5, 1.8e4),
    ]
    for aname, jname, crange, kp, kv in base_servo_spec:
        ET.SubElement(
            act_el,
            "position",
            name=aname,
            joint=jname,
            ctrlrange=crange,
            ctrllimited="true",
            kp=str(kp),
            kv=str(kv),
        )

    # Calibrated 7-DoF RightArm position actuators
    right_ranges = {}
    for joint in root.findall(".//joint"):
        if joint.get("name") in RIGHT_ARM_JOINTS:
            right_ranges[joint.get("name")] = joint.get("range", "-3.14159 3.14159")
    for idx, jname in enumerate(RIGHT_ARM_JOINTS):
        ET.SubElement(
            act_el,
            "position",
            name=jname,
            joint=jname,
            ctrlrange=right_ranges[jname],
            ctrllimited="true",
            kp=str(acfg.pd_kp[idx]),
            kv=str(acfg.pd_kd[idx]),
        )

    # Disable all generic geom collisions; use explicit calibrated contact pair only (fast MJX!)
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")

    # Build 16-segment convex paddle mesh (MJX-fast & exact flat striking surface)
    verts = []
    for z in (-acfg.racket_half_thickness_m, acfg.racket_half_thickness_m):
        for i in range(acfg.collision_segments):
            ang = 2.0 * math.pi * i / acfg.collision_segments
            verts.extend([acfg.racket_radius_m * math.cos(ang), acfg.racket_radius_m * math.sin(ang), z])
    asset_el = root.find("asset")
    ET.SubElement(
        asset_el,
        "mesh",
        name="mobile_racket_fore_mesh16",
        vertex=" ".join(f"{v:.12g}" for v in verts),
    )

    fore_geom = root.find(".//geom[@name='racket_rubber_fore']")
    fore_geom.set("type", "mesh")
    fore_geom.set("mesh", "mobile_racket_fore_mesh16")
    fore_geom.attrib.pop("size", None)
    fore_geom.set("quat", "1 0 0 0")

    # Add free ping-pong ball body
    ball_body = ET.SubElement(worldbody, "body", name="ball_body", pos="0 -0.49 1.43")
    ET.SubElement(ball_body, "freejoint", name="ball_joint")
    ET.SubElement(
        ball_body,
        "geom",
        name="ball",
        type="sphere",
        size=str(bcfg.radius_m),
        mass=str(bcfg.mass_kg),
        contype="0",
        conaffinity="0",
        rgba="1.0 0.72 0.1 1.0",
    )

    # Explicit calibrated ball-to-rubber contact pair
    contact_el = root.find("contact")
    if contact_el is not None:
        root.remove(contact_el)
    contact_el = ET.SubElement(root, "contact")
    ET.SubElement(
        contact_el,
        "pair",
        geom1="ball",
        geom2="racket_rubber_fore",
        condim=str(bcfg.pair_condim),
        margin="0.0",
        gap="0.0",
        solref=f"{bcfg.pair_solref_timeconst} {bcfg.pair_solref_dampratio}",
        solreffriction="0.0 0.0",
        solimp=" ".join(map(str, bcfg.pair_solimp)),
        friction=" ".join(map(str, bcfg.pair_friction)),
    )

    option = root.find("option")
    option.set("timestep", str(bcfg.sim_dt_s))
    option.set("gravity", f"0 0 {-bcfg.gravity_m_s2}")
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    option.set("iterations", str(bcfg.solver_iterations))
    option.set("ls_iterations", str(bcfg.solver_ls_iterations))

    xml_str = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml_str)

    # Apply verified hardware damping & armature scales on RightArm-0..6
    base_jids = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in BASE_JOINT_NAMES])
    arm_jids = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in RIGHT_ARM_JOINTS])
    base_qadr = model.jnt_qposadr[base_jids]
    base_dadr = model.jnt_dofadr[base_jids]
    arm_qadr = model.jnt_qposadr[arm_jids]
    arm_dadr = model.jnt_dofadr[arm_jids]
    model.dof_damping[arm_dadr] *= np.asarray(acfg.damping_scale, dtype=np.float64)
    model.dof_armature[arm_dadr] *= np.asarray(acfg.armature_scale, dtype=np.float64)
    # Base joints should track servos cleanly with minimal parasitic friction
    model.dof_damping[base_dadr] = 1.0
    model.dof_armature[base_dadr] = 0.05

    # Force MuJoCo & MJX kinematics to always read runtime geom_quat for mounting-bias DR!
    racket_gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "racket_rubber_fore")
    model.geom_sameframe[racket_gid] = 0
    racket_geom_quat_nom = model.geom_quat[racket_gid].copy()
    if abs(cfg.dist.mounting_bias_roll_deg) > 1e-9 or abs(cfg.dist.mounting_bias_pitch_deg) > 1e-9:
        model.geom_quat[racket_gid] = apply_mounting_bias_quat(
            racket_geom_quat_nom,
            math.radians(cfg.dist.mounting_bias_roll_deg),
            math.radians(cfg.dist.mounting_bias_pitch_deg),
        )

    ball_jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "ball_joint")
    ids: Dict[str, Any] = {
        "base_jids": base_jids,
        "base_q": base_qadr,
        "base_dq": base_dadr,
        "base_act": np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, a) for a, *_ in base_servo_spec]),
        "arm_jids": arm_jids,
        "arm_q": arm_qadr,
        "arm_dq": arm_dadr,
        "arm_act": np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in RIGHT_ARM_JOINTS]),
        "arm_qmin": model.jnt_range[arm_jids, 0] + acfg.joint_margin_rad,
        "arm_qmax": model.jnt_range[arm_jids, 1] - acfg.joint_margin_rad,
        "ee_site": mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "right_ee_site"),
        "racket_geom": racket_gid,
        "racket_geom_quat_nom": racket_geom_quat_nom,
        "racket_body": mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_racket"),
        "base_body": mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base"),
        "ball_body": mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ball_body"),
        "ball_geom": mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball"),
        "ball_q": int(model.jnt_qposadr[ball_jid]),
        "ball_dq": int(model.jnt_dofadr[ball_jid]),
        "pair_id": 0,
    }
    return model, ids
