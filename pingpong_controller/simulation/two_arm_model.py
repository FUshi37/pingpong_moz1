"""Build fixed-body MOZ1 with mirrored paddles and V321's contact calibration.

The archived XML is an input, never modified. Robot meshes are retained for
rendering/independent conservative guards; the physics solver handles the two
calibrated ball/fore-rubber pairs. Guard violations terminate the task.
"""

from copy import deepcopy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


def build_model(source: Path, settings: dict):
    p, c = settings["physics"], settings["control"]
    root = ET.parse(source).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((source.parent / compiler.get("meshdir", "")).resolve()))
    racket = deepcopy(root.find(".//body[@name='right_racket']"))
    for node in racket.iter():
        if name := node.get("name"):
            node.set("name", name.replace("right", "left") if "right" in name else "left_" + name)
    root.find(".//body[@name='left07']").append(racket)
    fixed_names = [f"LegWaist-{i}" for i in range(6)] + ["Head-0", "Head-1"]
    fixed = dict(zip(fixed_names, np.deg2rad(p["fixed_pose_degrees"])))
    arm_names = [f"{side}Arm-{i}" for side in ("Right", "Left") for i in range(7)]
    for body in root.findall(".//body"):
        for joint in list(body.findall("joint")):
            name = joint.get("name")
            if name in arm_names:
                continue
            angle = fixed.get(name, 0.) - float(joint.get("ref", 0.))
            axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
            axis /= np.linalg.norm(axis)
            quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
            if np.linalg.norm(np.fromstring(joint.get("pos", "0 0 0"), sep=" ")) > 1e-10:
                raise ValueError("Fixed-pose bake requires joints at their body origin")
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
    for section in ("actuator", "sensor"):
        parent = root.find(section)
        if parent is not None:
            for elem in list(parent):
                if elem.get("joint") and elem.get("joint") not in arm_names:
                    parent.remove(elem)
    for actuator in root.findall("./actuator/position"):
        index = int(actuator.get("joint").split("-")[-1])
        actuator.set("kp", str(c["pd_kp"][index]))
        actuator.set("kv", str(c["pd_kd"][index]))
    # Preserve visual/inertial geometry. Pair declarations alone enable contact.
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    vertices = []
    for z in (-p["racket_half_thickness"], p["racket_half_thickness"]):
        for i in range(p["collision_segments"]):
            angle = 2 * math.pi * i / p["collision_segments"]
            vertices.extend([p["racket_radius"] * math.cos(angle), p["racket_radius"] * math.sin(angle), z])
    ET.SubElement(root.find("asset"), "mesh", name="two_arm_fore_mesh16",
                  vertex=" ".join(f"{v:.12g}" for v in vertices))
    contact = root.find("contact")
    if contact is not None:
        root.remove(contact)
    contact = ET.SubElement(root, "contact")
    for name in ("racket_rubber_fore", "left_racket_rubber_fore"):
        geom = root.find(f".//geom[@name='{name}']")
        geom.set("type", "mesh")
        geom.set("mesh", "two_arm_fore_mesh16")
        geom.attrib.pop("size", None)
        pair = ET.SubElement(contact, "pair", geom1="ball", geom2=name,
                             condim=str(p["pair_condim"]), margin=str(p["pair_margin"]), gap=str(p["pair_gap"]))
        for key in ("solref", "solreffriction", "solimp", "friction"):
            pair.set(key, " ".join(map(str, p["pair_" + key])))
    body = ET.SubElement(root.find("worldbody"), "body", name="ball_body", pos="0 0 1.425")
    ET.SubElement(body, "freejoint", name="ball_joint")
    norm_inertia = float(p.get("ball_normalized_inertia", 0.4))
    if abs(norm_inertia - 0.4) > 1e-9:
        ball_inertia = norm_inertia * float(p["ball_mass"]) * float(p["ball_radius"]) ** 2
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(p["ball_mass"]),
                      diaginertia=f"{ball_inertia:.12g} {ball_inertia:.12g} {ball_inertia:.12g}")
    ET.SubElement(body, "geom", name="ball", type="sphere", size=str(p["ball_radius"]),
                  mass=str(p["ball_mass"]), contype="0", conaffinity="0", rgba="1 .8 .1 1")
    option = root.find("option")
    option.set("timestep", str(p["dt"]))
    option.set("gravity", f"0 0 {-p['gravity']}")
    option.set("iterations", str(p["solver_iterations"]))
    option.set("ls_iterations", str(p["solver_ls_iterations"]))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    jid = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in arm_names])
    qadr, dadr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
    model.dof_damping[dadr] *= np.tile(c["damping_scale"], 2)
    model.dof_armature[dadr] *= np.tile(c["armature_scale"], 2)
    rackets = np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, n) for n in ("racket_rubber_fore", "left_racket_rubber_fore")])
    contact_offset = float(p.get("racket_contact_geom_offset_m", 0.0))
    if contact_offset:
        # V98 real11 1 ms calibration: shift only compiled collision geoms along
        # paddle normal (+Z) while preserving racket body inertia and FK ee_site.
        model.geom_pos[rackets, 2] += contact_offset
    ball_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball")
    pair_ids = []
    for racket_geom in rackets:
        matches = [
            idx for idx in range(model.npair)
            if {int(model.pair_geom1[idx]), int(model.pair_geom2[idx])} == {int(ball_id), int(racket_geom)}
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one ball/racket contact pair for geom {int(racket_geom)}, got {matches}")
        pair_ids.append(matches[0])
    ids = {"joints": jid, "q": qadr, "dq": dadr,
           "actuators": np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in arm_names]),
           "sites": np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, n) for n in ("right_ee_site", "left_ee_site")]),
           "rackets": rackets,
           "pair_ids": np.array(pair_ids, dtype=np.int32),
           "wood": np.array([mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, n) for n in ("racket_wood", "left_racket_wood")]),
           "ball": ball_id,
           "ball_q": int(model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "ball_joint")]),
           "ball_dq": int(model.jnt_dofadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "ball_joint")])}
    return model, ids
