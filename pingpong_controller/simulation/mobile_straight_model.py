"""Build moving-base + 7-DoF right-arm MuJoCo/MJX model for straight-line mobile juggling.

Preserves the read-only ``moz1_pd_1ms_v98.xml`` untouched while incorporating all
verified Dec-2026 MOZ1 Sim-to-Real physics alignments from V321, V325, 2arms, and
audited omnidirectional base identification:
  - 5 base joints (base_x, base_y, base_roll, base_pitch, base_yaw) + 7 RightArm joints
  - Baked standing posture for LegWaist, Head, base_z, and lowered LeftArm
  - V98 9.5 mm fore-rubber collision geom Z offset (+2.5 mm over 7.0 mm ee_site)
  - Thin hollow ping-pong shell inertia (I = 2/3 m R^2 = 0.6666666667 m R^2)
  - 16-segment finite convex fore-rubber disk (radius 75 mm, half-thickness 1 mm)
  - Calibrated recovered_rmp_rmpmd_v2 PD gains, damping, and armature scales
  - Runtime geom_sameframe = 0 so per-episode physical paddle-tilt DR works in MJX
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


BASE_JOINT_NAMES = ("base_x", "base_y", "base_roll", "base_pitch", "base_yaw")
RIGHT_ARM_JOINTS = tuple(f"RightArm-{i}" for i in range(7))


def build_mobile_straight_model(source: Path, settings: dict[str, Any]) -> tuple[mj.MjModel, dict[str, Any]]:
    """Build CPU/MJX-compatible MuJoCo model with planar+sway base and 7-DoF right arm."""
    p = settings["physics"]
    c = settings["control"]
    t = settings["task"]

    root = ET.parse(source).getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((source.parent / compiler.get("meshdir", "")).resolve()))

    # Remove static front wall if present; keep visual robot geometry non-colliding.
    worldbody = root.find("worldbody")
    for geom in list(worldbody.findall("geom")):
        if geom.get("name") == "front_wall":
            worldbody.remove(geom)

    # Bake LegWaist-0..5, Head-0..1, base_z, and lowered LeftArm-0..6.
    fixed_names = [f"LegWaist-{i}" for i in range(6)] + ["Head-0", "Head-1"]
    fixed_rad = dict(zip(fixed_names, np.deg2rad(p["fixed_pose_degrees"])))
    left_rest_deg = p.get("left_rest_degrees", [8.6, -14.3, 0.0, -34.4, 0.0, 0.0, 0.0])
    for idx, deg in enumerate(left_rest_deg):
        fixed_rad[f"LeftArm-{idx}"] = math.radians(float(deg))

    keep_joints = set(BASE_JOINT_NAMES) | set(RIGHT_ARM_JOINTS)
    max_xy = float(t.get("max_travel_m", 2.0)) + 1.5

    for body in root.findall(".//body"):
        for joint in list(body.findall("joint")):
            name = joint.get("name")
            if name in keep_joints:
                if name in ("base_x", "base_y"):
                    joint.set("range", f"{-max_xy:.4g} {max_xy:.4g}")
                elif name == "base_yaw":
                    joint.set("range", "-6.2832 6.2832")
                elif name in ("base_roll", "base_pitch"):
                    joint.set("range", "-0.25 0.25")
                continue
            angle = fixed_rad.get(name, 0.0) - float(joint.get("ref", 0.0))
            axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
            axis /= np.linalg.norm(axis)
            quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
            if np.linalg.norm(np.fromstring(joint.get("pos", "0 0 0"), sep=" ")) > 1e-10:
                raise ValueError(f"Fixed-pose bake requires joint {name} at body origin")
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

    # Rebuild actuator & sensor sections: stiff base servos + calibrated RightArm PD actuators.
    for sec in ("actuator", "sensor"):
        node = root.find(sec)
        if node is not None:
            root.remove(node)

    act_el = ET.SubElement(root, "actuator")
    base_servo_spec = [
        ("Base-X", "base_x", f"{-max_xy:.4g} {max_xy:.4g}", 8e5, 2.5e4),
        ("Base-Y", "base_y", f"{-max_xy:.4g} {max_xy:.4g}", 8e5, 2.5e4),
        ("Base-Roll", "base_roll", "-0.25 0.25", 4e5, 1.2e4),
        ("Base-Pitch", "base_pitch", "-0.25 0.25", 4e5, 1.2e4),
        ("Base-Yaw", "base_yaw", "-6.2832 6.2832", 6e5, 1.8e4),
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
            kp=str(c["pd_kp"][idx]),
            kv=str(c["pd_kd"][idx]),
        )

    # Disable generic geom collisions; only explicit calibrated ball/rubber pair interacts.
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")

    # 16-segment finite convex fore-rubber disk matching V321/V325/2arms.
    vertices = []
    half_thick = float(p["racket_half_thickness"])
    radius = float(p["racket_radius"])
    n_seg = int(p["collision_segments"])
    for z in (-half_thick, half_thick):
        for i in range(n_seg):
            ang = 2.0 * math.pi * i / n_seg
            vertices.extend([radius * math.cos(ang), radius * math.sin(ang), z])
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="mobile_straight_fore_mesh16",
        vertex=" ".join(f"{v:.12g}" for v in vertices),
    )

    fore_geom = root.find(".//geom[@name='racket_rubber_fore']")
    fore_geom.set("type", "mesh")
    fore_geom.set("mesh", "mobile_straight_fore_mesh16")
    fore_geom.attrib.pop("size", None)

    # Free ping-pong ball with thin hollow shell inertia (I = 2/3 m R^2).
    ball_body = ET.SubElement(worldbody, "body", name="ball_body", pos="0 -0.49 1.425")
    ET.SubElement(ball_body, "freejoint", name="ball_joint")
    ball_mass = float(p["ball_mass"])
    ball_radius = float(p["ball_radius"])
    norm_inertia = float(p.get("ball_normalized_inertia", 2.0 / 3.0))
    if abs(norm_inertia - 0.4) > 1e-9:
        ball_inertia = norm_inertia * ball_mass * (ball_radius ** 2)
        ET.SubElement(
            ball_body,
            "inertial",
            pos="0 0 0",
            mass=str(ball_mass),
            diaginertia=f"{ball_inertia:.12g} {ball_inertia:.12g} {ball_inertia:.12g}",
        )
    ET.SubElement(
        ball_body,
        "geom",
        name="ball",
        type="sphere",
        size=str(ball_radius),
        mass=str(ball_mass),
        contype="0",
        conaffinity="0",
        rgba="1.0 0.72 0.1 1.0",
    )

    # Explicit calibrated ball <-> racket_rubber_fore contact pair.
    contact_el = root.find("contact")
    if contact_el is not None:
        root.remove(contact_el)
    contact_el = ET.SubElement(root, "contact")
    pair = ET.SubElement(
        contact_el,
        "pair",
        geom1="ball",
        geom2="racket_rubber_fore",
        condim=str(p["pair_condim"]),
        margin=str(p["pair_margin"]),
        gap=str(p["pair_gap"]),
    )
    for key in ("solref", "solreffriction", "solimp", "friction"):
        pair.set(key, " ".join(map(str, p["pair_" + key])))

    option = root.find("option")
    option.set("timestep", str(p["dt"]))
    option.set("gravity", f"0 0 {-float(p['gravity'])}")
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    option.set("iterations", str(p["solver_iterations"]))
    option.set("ls_iterations", str(p["solver_ls_iterations"]))

    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    base_jids = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in BASE_JOINT_NAMES], dtype=np.int32)
    arm_jids = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in RIGHT_ARM_JOINTS], dtype=np.int32)
    base_q = model.jnt_qposadr[base_jids]
    base_dq = model.jnt_dofadr[base_jids]
    arm_q = model.jnt_qposadr[arm_jids]
    arm_dq = model.jnt_dofadr[arm_jids]

    model.dof_damping[arm_dq] *= np.asarray(c["damping_scale"], dtype=np.float64)
    model.dof_armature[arm_dq] *= np.asarray(c["armature_scale"], dtype=np.float64)
    model.dof_damping[base_dq] = 1.0
    model.dof_armature[base_dq] = 0.05

    # V98 real11 1 ms calibration: shift compiled collision geom +2.5 mm along paddle normal (+Z)
    # from 7.0 mm to 9.5 mm (top surface 10.5 mm) while preserving body inertia & 7.0 mm ee_site FK.
    racket_gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "racket_rubber_fore")
    contact_offset = float(p.get("racket_contact_geom_offset_m", 0.0025))
    if contact_offset:
        model.geom_pos[racket_gid, 2] += contact_offset
    # Always read runtime geom_quat so MJX physical paddle-tilt DR works cleanly.
    model.geom_sameframe[racket_gid] = 0

    ee_site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "right_ee_site")
    racket_body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_racket")
    ball_gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball")
    ball_jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "ball_joint")
    pair_matches = [
        idx
        for idx in range(model.npair)
        if {int(model.pair_geom1[idx]), int(model.pair_geom2[idx])} == {int(ball_gid), int(racket_gid)}
    ]
    if len(pair_matches) != 1:
        raise ValueError(f"Expected 1 ball/racket contact pair, found {pair_matches}")

    # Evaluate exact nominal prepare FK in base frame (base joints = 0).
    q_prep = np.asarray(t["right_prepare_rad"], dtype=np.float64)
    data = mj.MjData(model)
    data.qpos[base_q] = 0.0
    data.qpos[arm_q] = q_prep
    mj.mj_forward(model, data)
    nom_site_pos = data.site_xpos[ee_site].copy()
    nom_site_mat = data.site_xmat[ee_site].reshape(3, 3).copy()
    nom_racket_body_mat = data.xmat[racket_body].reshape(3, 3).copy()
    nom_geom_pos = data.geom_xpos[racket_gid].copy()
    # Resting ball center directly on top of the fore-rubber top surface at prepare pose.
    placed_ball_pos = nom_geom_pos + (half_thick + ball_radius) * nom_site_mat[:, 2]
    head_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "head22"))
    if head_body < 0:
        head_body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base"))
    head_pos_nom = data.xpos[head_body].copy()
    head_mat_nom = data.xmat[head_body].reshape(3, 3).copy()

    ids: dict[str, Any] = {
        "base_jids": base_jids,
        "base_q": base_q,
        "base_dq": base_dq,
        "base_act": np.array(
            [mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, a) for a, *_ in base_servo_spec],
            dtype=np.int32,
        ),
        "arm_jids": arm_jids,
        "arm_q": arm_q,
        "arm_dq": arm_dq,
        "arm_act": np.array(
            [mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in RIGHT_ARM_JOINTS],
            dtype=np.int32,
        ),
        "ee_site": int(ee_site),
        "racket_geom": int(racket_gid),
        "racket_body": int(racket_body),
        "base_body": int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")),
        "head_body": int(head_body),
        "head_pos_nom": head_pos_nom,
        "head_mat_nom": head_mat_nom,
        "ball_body": int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ball_body")),
        "ball_geom": int(ball_gid),
        "ball_q": int(model.jnt_qposadr[ball_jid]),
        "ball_dq": int(model.jnt_dofadr[ball_jid]),
        "pair_id": int(pair_matches[0]),
        "racket_geom_quat_nom": model.geom_quat[racket_gid].copy(),
        "nom_site_pos": nom_site_pos,
        "nom_site_mat": nom_site_mat,
        "nom_racket_body_mat": nom_racket_body_mat,
        "nom_geom_pos": nom_geom_pos,
        "placed_ball_pos": placed_ball_pos,
    }
    return model, ids
