"""Dual-view (Third-Person + Pixel-Exact RealSense D455 Left-IR POV) Demo Video Recorder.

Records 12 H.264 MP4 videos covering:
  - Arms:    Single-Arm (Right-Arm) and Two-Arm
  - Sensors: Mocap (clean low-noise), RealSense D455 90 Hz, RealSense D455 60 Hz
  - Startup: Placed-on-racket launch (15 s) AND Full -Y half-plane Human Toss (4-trial reel)

All physics, RMP, D455 camera noise/latency/dropouts, wind, and policy actions run verbatim
inside the exact JAX/MJX evaluation environments (`D455RightArmCameraEnv` & `TwoArmJuggling`),
then render at real-time 50 FPS via `mujoco.Renderer` (`MUJOCO_GL=egl`) + `cv2` HUD + `ffmpeg`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.50")

import cv2
import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from pingpong_controller.simulation.d455_camera_model import (
    D455CameraConfig,
    SCHEME_A_T_WORLD_IR1,
)
from pingpong_controller.simulation.two_arm_model import build_model
from pingpong_controller.algorithms.ppo import policy_mean
from pingpong_controller.tasks.two_arm_juggling.environment import TwoArmJuggling
from pingpong_controller.tasks.two_arm_juggling.interface import actor_mean_transform
from pingpong_controller.tasks.two_arm_juggling.spec import FINAL_STAGE


VIDEO_FPS = 50
CONTROL_HZ = 200
RENDER_STRIDE = CONTROL_HZ // VIDEO_FPS  # 4 ticks per rendered video frame -> exact 1.0x realtime!


def build_visual_mj_model(xml_path: Path, *, two_arm: bool) -> tuple[mj.MjModel, dict]:
    """Build crisp studio-lit MuJoCo MjModel with exact Scheme-A fixed pose + exact D455 POV camera."""
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((xml_path.parent / compiler.get("meshdir", "")).resolve()))

    # Clean visual-only studio assets & framebuffer (supports 848x480 native D455 POV!)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    gl = visual.find("global")
    if gl is None:
        gl = ET.SubElement(visual, "global")
    gl.set("offwidth", "1024")
    gl.set("offheight", "768")
    hl = visual.find("headlight")
    if hl is None:
        hl = ET.SubElement(visual, "headlight")
    hl.set("diffuse", "0.68 0.68 0.68")
    hl.set("ambient", "0.35 0.35 0.35")
    hl.set("specular", "0.25 0.25 0.25")

    asset = root.find("asset")
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.86 0.90 0.96", rgb2="0.58 0.64 0.74", width="512", height="512",
    )
    ET.SubElement(
        asset, "texture", name="studio_grid", type="2d", builtin="checker",
        rgb1="0.86 0.88 0.90", rgb2="0.78 0.81 0.84", width="512", height="512",
    )
    ET.SubElement(
        asset, "material", name="studio_floor_mat", texture="studio_grid",
        texrepeat="12 12", reflectance="0.06",
    )

    if two_arm:
        racket = deepcopy(root.find(".//body[@name='right_racket']"))
        for node in racket.iter():
            if name := node.get("name"):
                node.set("name", name.replace("right", "left") if "right" in name else "left_" + name)
        root.find(".//body[@name='left07']").append(racket)

    # Bake Scheme-A fixed pose (LegWaist=[0,60,-90,30,0,0] deg, Head-0=0 deg, Head-1=33 deg)
    fixed_names = [f"LegWaist-{i}" for i in range(6)] + ["Head-0", "Head-1"]
    fixed_deg = [0.0, 60.0, -90.0, 30.0, 0.0, 0.0, 0.0, 33.0]
    fixed = dict(zip(fixed_names, np.deg2rad(fixed_deg)))
    arm_names = [f"{side}Arm-{i}" for side in ("Right", "Left") for i in range(7)]
    for body in root.findall(".//body"):
        for joint in list(body.findall("joint")):
            name = joint.get("name")
            if name in arm_names:
                continue
            angle = fixed.get(name, 0.0) - float(joint.get("ref", 0.0))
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

    for section in ("actuator", "sensor", "contact"):
        el = root.find(section)
        if el is not None:
            root.remove(el)

    wb = root.find("worldbody")
    # Remove default XML floor & front_wall to eliminate z-fighting and background clutter
    for g_rm in list(wb.findall("geom")):
        if g_rm.get("name") in ("floor", "front_wall"):
            wb.remove(g_rm)
    # Add realistic visual paddle handle cylinders connecting wrist07 to racket blade
    for w_name in (("right07", "left07") if two_arm else ("right07",)):
        wb_arm = root.find(f".//body[@name='{w_name}']")
        if wb_arm is not None:
            ET.SubElement(
                wb_arm, "geom", name=f"{w_name}_paddle_handle", type="cylinder",
                pos="0 0 -0.105", size="0.013 0.105", rgba="0.38 0.22 0.12 1.0",
                contype="0", conaffinity="0",
            )
    # Soft slate-silver tint on white robot meshes for crisp contrast against studio backdrop
    for g_mesh in root.findall(".//body//geom[@type='mesh']"):
        g_mesh.set("rgba", "0.74 0.78 0.84 1.0")
    ET.SubElement(
        wb, "light", pos="0.4 -2.2 2.8", dir="-0.1 0.6 -0.8",
        diffuse="0.85 0.85 0.82", specular="0.2 0.2 0.2", castshadow="false",
    )
    ET.SubElement(
        wb, "light", pos="-1.4 -0.6 2.2", dir="0.5 0.2 -0.8",
        diffuse="0.45 0.45 0.50", specular="0.1 0.1 0.1", castshadow="false",
    )
    ET.SubElement(
        wb, "geom", name="studio_floor", type="plane", pos="0 0 0",
        size="4 4 0.1", material="studio_floor_mat", contype="0", conaffinity="0",
    )

    # Subtle target site markers on the juggling plane (semi-transparent rings)
    r_site_pos = "-0.200 -0.580 0.970"
    ET.SubElement(
        wb, "geom", name="target_ring_r", type="cylinder", pos=r_site_pos,
        size="0.032 0.001", rgba="0.15 0.78 0.35 0.35", contype="0", conaffinity="0",
    )
    if two_arm:
        ET.SubElement(
            wb, "geom", name="target_ring_l", type="cylinder", pos="0.200 -0.580 0.970",
            size="0.032 0.001", rgba="0.15 0.60 0.95 0.35", contype="0", conaffinity="0",
        )

    # Pixel-exact RealSense D455 Left-IR camera (Head-1 = 33.0 deg, 848x480, fy=424 -> fovy=59.0209 deg)
    T = SCHEME_A_T_WORLD_IR1
    R = T[:3, :3]
    p = T[:3, 3]
    xyaxes = np.concatenate([R[:, 0], -R[:, 1]])
    fovy_deg = math.degrees(2.0 * math.atan(480.0 / (2.0 * 424.0)))
    ET.SubElement(
        wb, "camera", name="d455_left_ir",
        pos=" ".join(f"{v:.6f}" for v in p),
        xyaxes=" ".join(f"{v:.6f}" for v in xyaxes),
        fovy=f"{fovy_deg:.4f}",
    )

    # Crisp 3/4 third-person camera showing torso, arms, paddles, ball & incoming -Y tosses
    cam_pos = np.array([-0.82, -1.88, 1.56] if not two_arm else [-0.62, -1.98, 1.62], dtype=np.float64)
    cam_look = np.array([-0.15, -0.45, 1.08] if not two_arm else [0.00, -0.45, 1.10], dtype=np.float64)
    z_axis = cam_pos - cam_look
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    ET.SubElement(
        wb, "camera", name="third_person",
        pos=" ".join(f"{v:.6f}" for v in cam_pos),
        xyaxes=" ".join(f"{v:.6f}" for v in np.concatenate([x_axis, y_axis])),
        fovy="44.0",
    )

    # High-contrast orange table tennis ball
    ball_body = ET.SubElement(wb, "body", name="ball_body", pos="0 0 1.4")
    ET.SubElement(ball_body, "freejoint", name="ball_joint")
    ET.SubElement(
        ball_body, "geom", name="ball", type="sphere", size="0.020",
        rgba="1.0 0.50 0.05 1.0", contype="0", conaffinity="0",
    )

    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    right_q = np.array([model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"RightArm-{i}")] for i in range(7)])
    left_q = np.array([model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"LeftArm-{i}")] for i in range(7)])
    ball_q = int(model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "ball_joint")])
    return model, dict(right_q=right_q, left_q=left_q, ball_q=ball_q)


def project_d455_pixel(p_world: np.ndarray, cam_cfg: D455CameraConfig):
    T = SCHEME_A_T_WORLD_IR1
    pc = T[:3, :3].T @ (np.asarray(p_world, dtype=np.float32) - T[:3, 3])
    zc = float(pc[2])
    if zc < 0.08:
        return None, None, None, zc, False
    u_l = float(cam_cfg.fx * pc[0] / zc + cam_cfg.cx)
    v_l = float(cam_cfg.fy * pc[1] / zc + cam_cfg.cy)
    u_r = float(cam_cfg.fx * (pc[0] - cam_cfg.baseline_m) / zc + cam_cfg.cx)
    m = cam_cfg.edge_margin_px
    in_fov = (
        (zc > cam_cfg.cliff_hard_min_m)
        and (zc <= cam_cfg.max_depth_m)
        and (u_l >= m) and (u_l <= cam_cfg.width - m)
        and (u_r >= m) and (u_r <= cam_cfg.width - m)
        and (v_l >= m) and (v_l <= cam_cfg.height - m)
    )
    return u_l, v_l, u_r, zc, in_fov


def compose_frame(
    img_3p: np.ndarray,
    img_cam: np.ndarray,
    *,
    title: str,
    subtitle: str,
    info_lines: list[str],
    ball_true: np.ndarray,
    ball_obs: np.ndarray,
    obs_fresh: bool,
    obs_age_ms: float,
    is_mocap: bool,
    status_text: str,
    status_bgr: tuple[int, int, int],
    cam_cfg: D455CameraConfig,
    trail_uv: list[tuple[int, int]],
) -> np.ndarray:
    """Compose 1488x560 HD dual-view BGR frame (640x480 3rd-person + 848x480 native D455 POV + HUD)."""
    # Convert MuJoCo RGB -> OpenCV BGR
    left = cv2.cvtColor(img_3p, cv2.COLOR_RGB2BGR)
    right = cv2.cvtColor(img_cam, cv2.COLOR_RGB2BGR)

    # Draw exact stereo-overlap + FOV margins & ball overlays onto native 848x480 D455 POV
    m = int(cam_cfg.edge_margin_px)
    u_t, v_t, u_r, z_cam, in_fov = project_d455_pixel(ball_true, cam_cfg)
    disp_px = int(round(cam_cfg.fx * cam_cfg.baseline_m / max(z_cam, 0.35))) if z_cam > 0.1 else 80
    # Valid Left-IR pixel region whose stereo match also lies inside Right-IR [m, 848-m]
    stereo_x0 = min(max(m + disp_px, m), 848 - m - 1)
    cv2.rectangle(right, (m, m), (848 - m, 480 - m), (110, 140, 110), 1, cv2.LINE_AA)
    cv2.rectangle(right, (stereo_x0, m), (848 - m, 480 - m), (60, 210, 90), 1, cv2.LINE_AA)
    cv2.putText(right, "D455 Stereo Valid Zone (95mm baseline)", (stereo_x0 + 8, m + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 235, 110), 1, cv2.LINE_AA)

    # Short recent trajectory trail in D455 POV
    for i in range(1, len(trail_uv)):
        alpha = i / max(len(trail_uv), 1)
        col = (int(40 + 180 * alpha), int(180 * alpha), 255)
        cv2.line(right, trail_uv[i - 1], trail_uv[i], col, 2, cv2.LINE_AA)

    if u_t is not None and 0 <= u_t < 848 and 0 <= v_t < 480:
        r_px = max(6, int(round(cam_cfg.fx * 0.020 / max(z_cam, 0.25))))
        cv2.circle(right, (int(round(u_t)), int(round(v_t))), r_px + 3, (255, 225, 40), 2, cv2.LINE_AA)

    u_o, v_o, _, _, _ = project_d455_pixel(ball_obs, cam_cfg)
    if u_o is not None and 0 <= u_o < 848 and 0 <= v_o < 480:
        ix, iy = int(round(u_o)), int(round(v_o))
        col_o = (40, 240, 120) if is_mocap else ((40, 140, 255) if obs_fresh else (90, 90, 240))
        cv2.drawMarker(right, (ix, iy), col_o, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

    # D455 Depth & FOV badge on right panel
    z_mm = z_cam * 1000.0
    z_col = (70, 235, 90) if z_mm >= 400.0 else ((40, 210, 255) if z_mm >= 365.0 else (60, 60, 255))
    cv2.rectangle(right, (14, 434), (470, 468), (20, 24, 30), -1)
    sensor_tag = "MOCAP (Clean)" if is_mocap else (f"D455 FRESH ({obs_age_ms:.1f}ms)" if obs_fresh else f"D455 HOLD ({obs_age_ms:.1f}ms)")
    fov_tag = "IN-FOV" if in_fov else "OUT-OF-FOV"
    cv2.putText(right, f"z_cam={z_mm:4.0f}mm | {fov_tag} | {sensor_tag}",
                (22, 457), cv2.FONT_HERSHEY_SIMPLEX, 0.50, z_col, 1, cv2.LINE_AA)

    # Panel labels
    cv2.rectangle(left, (10, 10), (275, 36), (20, 24, 30), -1)
    cv2.putText(left, "Third-Person View (MOZ1)", (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.rectangle(right, (10, 10), (370, 36), (20, 24, 30), -1)
    cv2.putText(right, "D455 Left-IR POV (Head-1=33 deg, 848x480)", (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 250), 1, cv2.LINE_AA)

    # Legend in right panel bottom-right
    cv2.rectangle(right, (585, 434), (836, 468), (20, 24, 30), -1)
    cv2.putText(right, "O:True  +:Obs", (596, 457), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 225, 235), 1, cv2.LINE_AA)

    # Assemble 1488 x 560 canvas: 44px top banner + 480px views + 36px bottom telemetry bar
    W, H = 640 + 848, 44 + 480 + 36
    canvas = np.full((H, W, 3), (22, 26, 34), dtype=np.uint8)
    canvas[44:524, 0:640] = left
    canvas[44:524, 640:1488] = right
    cv2.line(canvas, (640, 44), (640, 524), (70, 80, 95), 2)

    # Top banner
    cv2.putText(canvas, title, (16, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (175, 190, 210), 1, cv2.LINE_AA)
    # Status pill on top-right
    (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    rx0 = max(W - tw - 32, 900)
    cv2.rectangle(canvas, (rx0, 8), (W - 12, 36), status_bgr, -1)
    cv2.putText(canvas, status_text, (rx0 + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 18, 22), 2, cv2.LINE_AA)

    # Bottom telemetry bar
    bar_text = "   |   ".join(info_lines)
    cv2.putText(canvas, bar_text, (16, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 238, 248), 1, cv2.LINE_AA)
    return canvas


def encode_mp4_ffmpeg(frames_iter, out_path: Path, width: int, height: int, fps: int = VIDEO_FPS):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    n = 0
    for frame in frames_iter:
        proc.stdin.write(frame.tobytes())
        n += 1
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}) for {out_path}")
    return n


def record_right_arm_videos(
    ckpt_path: Path,
    out_dir: Path,
    *,
    tag_label: str,
    pose_deg: float = 18.0,
    placed_sec: float = 15.0,
    toss_trials: int = 4,
    toss_sec: float = 6.0,
    seed: int = 20261226,
    eval_summary: dict | None = None,
):
    from migrated_stack import load_migrated_v325_stack, setup_sys_path
    setup_sys_path()
    from train_d455_right_arm import build_scheme_a_env
    from eval_d455_right_arm import _set_per_lane_fields

    stack = load_migrated_v325_stack(verify_source_manifest=True)
    with ckpt_path.open("rb") as f:
        saved = pickle.load(f)
    use_ball_tracker = bool(saved.get("use_ball_tracker", False))
    if pose_deg <= 0.0:
        pose_deg = float(saved.get("pose_limit_deg", 26.0))
    dev = jax.devices()[0]
    params = jax.device_put(jax.tree.map(jnp.asarray, saved["params"]), dev)

    # Visual MuJoCo model + renderers (one for 640x480 3P, one for native 848x480 D455 POV)
    xml_path = REPO / "pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"
    v_model, v_ids = build_visual_mj_model(xml_path, two_arm=False)
    v_data = mj.MjData(v_model)
    left_idle_deg = np.array([12.0, -15.0, -10.0, -45.0, 0.0, 0.0, 0.0], dtype=np.float64)
    left_idle_rad = np.deg2rad(left_idle_deg)
    rend_3p = mj.Renderer(v_model, height=480, width=640)
    rend_cam = mj.Renderer(v_model, height=480, width=848)

    # Group scenarios by obs_hz so we only build & JIT twice (90 Hz + 60 Hz)
    specs = [
        dict(file="01_right_arm_mocap_placed.mp4",     hz=90.0, cam=0.0, phys=0.00, wind=0.0, tp=0.0, ts=0.0, is_mocap=True,  eval_key="P1_placed_mocap_clean",    label="Right-Arm | Mocap (Clean) | Placed-on-Racket"),
        dict(file="02_right_arm_mocap_toss.mp4",       hz=90.0, cam=0.0, phys=0.50, wind=0.0, tp=1.0, ts=1.0, is_mocap=True,  eval_key="T3_toss_full_mocap",       label="Right-Arm | Mocap (Clean) | Full -Y Human Toss"),
        dict(file="03_right_arm_d455_90hz_placed.mp4", hz=90.0, cam=1.0, phys=0.85, wind=0.8, tp=0.0, ts=0.0, is_mocap=False, eval_key="P4_placed_d455_rt_w08",    label="Right-Arm | D455 90Hz + RealTwin + Wind | Placed"),
        dict(file="04_right_arm_d455_90hz_toss.mp4",   hz=90.0, cam=1.0, phys=0.85, wind=1.0, tp=1.0, ts=1.0, is_mocap=False, eval_key="T4_toss_full_d455_90hz",   label="Right-Arm | D455 90Hz + RealTwin + Wind | Full -Y Toss"),
        dict(file="05_right_arm_d455_60hz_placed.mp4", hz=60.0, cam=1.0, phys=0.85, wind=0.8, tp=0.0, ts=0.0, is_mocap=False, eval_key="P8_placed_d455_60hz_rt_w10", label="Right-Arm | D455 60Hz + RealTwin + Wind | Placed"),
        dict(file="06_right_arm_d455_60hz_toss.mp4",   hz=60.0, cam=1.0, phys=0.85, wind=0.8, tp=1.0, ts=1.0, is_mocap=False, eval_key="T5_toss_full_d455_60hz",   label="Right-Arm | D455 60Hz + RealTwin + Wind | Full -Y Toss"),
    ]

    recorded = []
    for hz in (90.0, 60.0):
        group = [s for s in specs if s["hz"] == hz]
        if not group:
            continue
        cam_cfg = D455CameraConfig(obs_hz=hz)
        # Allocate 1 lane for placed + `toss_trials` lanes for toss scenarios so we simulate in parallel!
        n_lanes = sum(1 if s["tp"] == 0.0 else toss_trials for s in group)
        max_sec = max(placed_sec, toss_sec)
        n_steps = int(round(max_sec * CONTROL_HZ))
        stage0 = dict(id=6, name="vid", cam_scale=1.0, phys_scale=0.85, wind_max=1.0, toss_prob=0.0, toss_scale=0.0)
        env, _, _ = build_scheme_a_env(
            stack, n_envs=n_lanes, obs_hz=hz, stage0=stage0,
            horizon_sec=max_sec + 1.0, pose_deg=pose_deg,
            lane_tiers=np.ones((n_lanes,), dtype=np.int32),
            use_ball_tracker=use_ball_tracker,
        )
        # Find right-arm qpos addresses inside native env
        arm_qadr = np.asarray(env.inner.arm_qadr if hasattr(env.inner, "arm_qadr") else env.arm_qadr, dtype=np.int32)
        ball_qadr = int(env.ball_qadr)

        cam_v, phys_v, wind_v, tp_v, ts_v = [], [], [], [], []
        slices = []
        cursor = 0
        for s in group:
            k = 1 if s["tp"] == 0.0 else toss_trials
            slices.append((s, cursor, cursor + k))
            cursor += k
            cam_v.extend([s["cam"]] * k)
            phys_v.extend([s["phys"]] * k)
            wind_v.extend([s["wind"]] * k)
            tp_v.extend([s["tp"]] * k)
            ts_v.extend([s["ts"]] * k)

        keys = jax.random.split(jax.random.PRNGKey(seed + int(hz) * 13), n_lanes)
        keys2 = jax.vmap(lambda k: jax.random.fold_in(k, 777111))(keys)
        cam_j = jnp.asarray(cam_v, jnp.float32)
        phys_j = jnp.asarray(phys_v, jnp.float32)
        wind_j = jnp.asarray(wind_v, jnp.float32)
        tp_j = jnp.asarray(tp_v, jnp.float32)
        ts_j = jnp.asarray(ts_v, jnp.float32)

        @jax.jit
        def rollout():
            st0, o0 = env.reset(keys)
            st1 = _set_per_lane_fields(st0, cam_scale=cam_j, phys_scale=phys_j, wind_max=wind_j, toss_prob=tp_j, toss_scale=ts_j)
            st, obs = env.reset_done(st1, o0, jnp.ones((n_lanes,), dtype=jnp.bool_), keys2)
            init_bvel = st.core.data.qvel[:, env.ball_vadr : env.ball_vadr + 3]

            def body(carry, step_i):
                s, o, alive, hits, last_apex = carry
                act = stack.ppo.policy_mean(params, o)
                ns, no, _, _, m = env.step(s, act)
                term = m["terminated"] > 0.5
                still = alive & (~term)
                new_hits = hits + m["new_hit"] * alive.astype(jnp.float32)
                fe = m["d455/flight_apex_event"] > 0.5
                new_apex = jnp.where(fe & alive, m["d455/flight_apex_z_sum_m"], last_apex)
                frame_rec = (
                    ns.core.data.qpos[:, arm_qadr],
                    ns.core.data.qpos[:, ball_qadr : ball_qadr + 7],
                    ns.hist8_pos[:, 0, :],
                    m["d455/obs_valid_rate"],
                    m["d455/meas_age_ms"],
                    still,
                    new_hits,
                    new_apex,
                )
                return (ns, no, still, new_hits, new_apex), frame_rec

            _, traj = jax.lax.scan(
                body,
                (st, obs, jnp.ones(n_lanes, bool), jnp.zeros(n_lanes), jnp.zeros(n_lanes)),
                jnp.arange(n_steps),
            )
            # Subsample to 50 FPS on device before host transfer
            return init_bvel, jax.tree.map(lambda x: x[::RENDER_STRIDE], traj)

        t0 = time.time()
        init_bvel, traj = jax.device_get(rollout())
        arm_q_all, ball_q_all, obs_p_all, fresh_all, age_all, alive_all, hits_all, apex_all = [np.asarray(x) for x in traj]
        init_bvel = np.asarray(init_bvel)
        print(f"[Video Right-Arm {hz:.0f}Hz] Simulated {n_lanes} lanes x {max_sec:.0f}s in {time.time()-t0:.1f}s", flush=True)

        for sc, i0, i1 in slices:
            out_path = out_dir / sc["file"]
            eval_txt = ""
            if eval_summary and sc["eval_key"] in eval_summary:
                ev = eval_summary[sc["eval_key"]]
                eval_txt = f" | 60s-Batch(64env): surv={ev['surv_pct']:.1f}% catch={ev.get('first_catch_pct', ev.get('reached_passing_pct', 0)):.1f}%"

            n_f_seg = int(round((placed_sec if sc["tp"] == 0.0 else toss_sec) * VIDEO_FPS))

            def _gen():
                for t_idx, lane in enumerate(range(i0, i1)):
                    trail_uv = []
                    vh0 = float(np.linalg.norm(init_bvel[lane, :2]))
                    th0 = math.degrees(math.atan2(float(init_bvel[lane, 0]), max(float(init_bvel[lane, 1]), 1e-6)))
                    dead_frames = 0
                    for f in range(min(n_f_seg, arm_q_all.shape[0])):
                        alive_now = bool(alive_all[f, lane])
                        if not alive_now:
                            dead_frames += 1
                            if dead_frames > 35:  # show ~0.7s after failure then move to next trial
                                break
                        v_data.qpos[:] = 0.0
                        v_data.qpos[v_ids["right_q"]] = arm_q_all[f, lane]
                        v_data.qpos[v_ids["left_q"]] = left_idle_rad
                        v_data.qpos[v_ids["ball_q"] : v_ids["ball_q"] + 7] = ball_q_all[f, lane]
                        mj.mj_forward(v_model, v_data)

                        rend_3p.update_scene(v_data, camera="third_person")
                        img_3p = rend_3p.render()
                        rend_cam.update_scene(v_data, camera="d455_left_ir")
                        img_cam = rend_cam.render()

                        b_true = ball_q_all[f, lane, :3]
                        b_obs = obs_p_all[f, lane]
                        u_t, v_t, _, _, _ = project_d455_pixel(b_true, cam_cfg)
                        if u_t is not None and 0 <= u_t < 848 and 0 <= v_t < 480:
                            trail_uv.append((int(round(u_t)), int(round(v_t))))
                            if len(trail_uv) > 18:
                                trail_uv.pop(0)

                        sec = f / VIDEO_FPS
                        h_cnt = int(round(hits_all[f, lane]))
                        apx = float(apex_all[f, lane])
                        if sc["tp"] > 0.0:
                            trial_str = f"Trial {t_idx + 1}/{i1 - i0} (vh={vh0:.2f}m/s, theta={th0:+.0f}deg)"
                        else:
                            trial_str = f"Continuous 15s Placed-on-Racket"
                        status_txt = "ACTIVE" if alive_now else "FAILED (DROP/OOB)"
                        status_bgr = (70, 225, 110) if alive_now else (75, 85, 245)
                        info = [
                            trial_str,
                            f"t = {sec:4.2f} s",
                            f"Hits = {h_cnt}",
                            f"Apex = {apx:.3f} m XML" if apx > 0.5 else "Apex = --",
                            f"Rate = {'Mocap' if sc['is_mocap'] else f'{hz:.0f} Hz'}",
                        ]
                        yield compose_frame(
                            img_3p, img_cam,
                            title=f"[{tag_label}] {sc['label']}",
                            subtitle=f"Scheme-A+ Head-1=33deg, site=(-0.20,-0.58,0.97)m XML{eval_txt}",
                            info_lines=info,
                            ball_true=b_true, ball_obs=b_obs,
                            obs_fresh=bool(fresh_all[f, lane] > 0.5),
                            obs_age_ms=float(age_all[f, lane]),
                            is_mocap=sc["is_mocap"],
                            status_text=status_txt, status_bgr=status_bgr,
                            cam_cfg=cam_cfg, trail_uv=trail_uv,
                        )

            nf = encode_mp4_ffmpeg(_gen(), out_path, 1488, 560, fps=VIDEO_FPS)
            # Summary stats for this video clip
            surv_tr = [bool(alive_all[min(n_f_seg - 1, alive_all.shape[0] - 1), ln]) for ln in range(i0, i1)]
            hits_tr = [int(round(hits_all[min(n_f_seg - 1, hits_all.shape[0] - 1), ln])) for ln in range(i0, i1)]
            print(f"  -> Wrote {out_path.name} ({nf} frames, {nf/VIDEO_FPS:.1f}s) | trials_alive={surv_tr} hits={hits_tr}", flush=True)
            recorded.append(dict(file=str(out_path), frames=nf, trials_alive=surv_tr, hits=hits_tr))

    rend_3p.close()
    rend_cam.close()
    return recorded


def record_two_arm_videos(
    ckpt_path: Path,
    out_dir: Path,
    *,
    tag_label: str,
    placed_sec: float = 15.0,
    toss_trials: int = 4,
    toss_sec: float = 8.0,
    seed: int = 20261226,
    eval_summary: dict | None = None,
):
    with ckpt_path.open("rb") as f:
        saved = pickle.load(f)
    base_cfg = deepcopy(saved["training_config"])
    dev = jax.devices()[0]
    raw_params = saved["learner"].params if "learner" in saved else saved["params"]
    params = jax.device_put(jax.tree.map(jnp.asarray, raw_params), dev)
    xml_path = REPO / "pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"

    v_model, v_ids = build_visual_mj_model(xml_path, two_arm=True)
    v_data = mj.MjData(v_model)
    rend_3p = mj.Renderer(v_model, height=480, width=640)
    rend_cam = mj.Renderer(v_model, height=480, width=848)

    specs = [
        dict(file="07_two_arm_mocap_placed.mp4",     hz=90.0, dr=0.0, cam=0.0, wind=0.0, tp=0.0, ts=0.0, is_mocap=True,  eval_key="P1_placed_mocap_clean",      label="Two-Arm | Mocap (Clean) | Placed-on-Racket"),
        dict(file="08_two_arm_mocap_toss.mp4",       hz=90.0, dr=0.5, cam=0.0, wind=0.0, tp=1.0, ts=1.0, is_mocap=True,  eval_key="T3_toss_full_mocap",         label="Two-Arm | Mocap (Clean) | Full -Y Human Toss"),
        dict(file="09_two_arm_d455_90hz_placed.mp4", hz=90.0, dr=1.0, cam=1.0, wind=0.8, tp=0.0, ts=0.0, is_mocap=False, eval_key="P4_placed_d455_rt_w08",      label="Two-Arm | D455 90Hz + RealTwin + Wind | Placed"),
        dict(file="10_two_arm_d455_90hz_toss.mp4",   hz=90.0, dr=1.0, cam=1.0, wind=0.8, tp=1.0, ts=1.0, is_mocap=False, eval_key="T4_toss_full_d455_90hz",     label="Two-Arm | D455 90Hz + RealTwin + Wind | Full -Y Toss"),
        dict(file="11_two_arm_d455_60hz_placed.mp4", hz=60.0, dr=1.0, cam=1.0, wind=0.8, tp=0.0, ts=0.0, is_mocap=False, eval_key="P8_placed_d455_60hz_rt_w08", label="Two-Arm | D455 60Hz + RealTwin + Wind | Placed"),
        dict(file="12_two_arm_d455_60hz_toss.mp4",   hz=60.0, dr=1.0, cam=1.0, wind=0.8, tp=1.0, ts=1.0, is_mocap=False, eval_key="T5_toss_full_d455_60hz",     label="Two-Arm | D455 60Hz + RealTwin + Wind | Full -Y Toss"),
    ]

    recorded = []
    for hz in (90.0, 60.0):
        group = [s for s in specs if s["hz"] == hz]
        if not group:
            continue
        cam_cfg = D455CameraConfig(obs_hz=hz)
        n_lanes = sum(1 if s["tp"] == 0.0 else toss_trials for s in group)
        max_sec = max(placed_sec, toss_sec)
        n_steps = int(round(max_sec * CONTROL_HZ))

        c = deepcopy(base_cfg)
        c["n_envs"] = int(n_lanes)
        c["task"]["observation_hz"] = float(hz)
        c["task"]["sim2real_enabled"] = True
        c["task"]["sim2real_episode_duration_s"] = float(max_sec + 2.0)
        c["task"]["d455_camera_enabled"] = True
        c["task"]["sim2real_wind_enabled"] = True
        c["task"]["sim2real_human_toss_enabled"] = True
        c["task"]["sim2real_pareto_buckets"] = True
        c["task"]["sim2real_mix_60hz_enabled"] = False
        # Disable artificial mid-air velocity teleportation in video so rendered ball physics are 100% real!
        c["task"]["sim2real_short_pass_prob"] = 0.0
        c["curriculum"]["rehearsal"] = []
        m2, ids2 = build_model(xml_path, c)
        env2 = TwoArmJuggling(m2, ids2, c)
        mt2 = actor_mean_transform(c)

        lanes_v, dr_v, cam_v, wind_v, tp_v, ts_v = [], [], [], [], [], []
        slices = []
        cursor = 0
        for s in group:
            k = 1 if s["tp"] == 0.0 else toss_trials
            slices.append((s, cursor, cursor + k))
            cursor += k
            # Use RealTwin lane bucket 8/9/10/11 when dr>0, else clean bucket 0 (or 4 for calm cam)
            for j in range(k):
                if s["dr"] > 0.0:
                    lanes_v.append([8, 9, 10, 11][j % 4])
                elif s["cam"] > 0.0:
                    lanes_v.append(4)
                else:
                    lanes_v.append(0)
            dr_v.extend([s["dr"]] * k)
            cam_v.extend([s["cam"]] * k)
            wind_v.extend([s["wind"]] * k)
            tp_v.extend([s["tp"]] * k)
            ts_v.extend([s["ts"]] * k)

        keys = jax.random.split(jax.random.PRNGKey(seed + int(hz) * 29), n_lanes)
        lanes_j = jnp.asarray(lanes_v, jnp.int32)
        dr_j = jnp.asarray(dr_v, jnp.float32)
        cam_j = jnp.asarray(cam_v, jnp.float32)
        wind_j = jnp.asarray(wind_v, jnp.float32)
        tp_j = jnp.asarray(tp_v, jnp.float32)
        ts_j = jnp.asarray(ts_v, jnp.float32)
        stage = jnp.asarray(FINAL_STAGE, jnp.int32)

        @jax.jit
        def rollout2():
            st0 = jax.vmap(
                lambda ln, k, drs, cs, wm, tp, ts: env2.reset(
                    ln, stage, stagger=False, key=k,
                    warm_w=jnp.asarray(1.0, jnp.float32),
                    dr_scale=drs, vff_scale=jnp.asarray(1.0, jnp.float32),
                    cam_scale=cs, wind_max=wm, toss_prob=tp, toss_scale=ts,
                )
            )(lanes_j, keys, dr_j, cam_j, wind_j, tp_j, ts_j)
            obs0, _ = jax.vmap(env2.observe)(st0)
            init_bvel = st0.data.qvel[:, env2.ball_dq : env2.ball_dq + 3]

            def body(carry, step_i):
                st, o, alive, ho, sh, last_apx, fail_code = carry
                raw_a = policy_mean(params, o)
                act = mt2(raw_a, o) if mt2 is not None else raw_a
                nst, no, _, _, done, m = jax.vmap(lambda s_, a_: env2.step(s_, a_, stage))(st, act)
                term = done & (~(m["successes"] > 0.5))
                just_died = alive & term
                still = alive & (~term)
                new_ho = ho + m["handoffs"] * alive.astype(jnp.float32)
                new_sh = sh + m["self_hits"] * alive.astype(jnp.float32)
                ac = jnp.sum(m["apex_count"], axis=-1) > 0.5
                asum = jnp.sum(m["apex_sum"], axis=-1)
                new_apx = jnp.where(ac & alive, asum, last_apx)
                fc = jnp.where(just_died, jnp.argmax(m["failure_counts"], axis=-1), fail_code)
                # Freeze visual qpos on death so clip shows failure moment cleanly instead of reset jump
                vis_q = jnp.where(still[:, None], nst.data.qpos[:, env2.qids], st.data.qpos[:, env2.qids])
                vis_bq = jnp.where(still[:, None], nst.data.qpos[:, env2.ball_q : env2.ball_q + 7], st.data.qpos[:, env2.ball_q : env2.ball_q + 7])
                frame_rec = (
                    vis_q,
                    vis_bq,
                    nst.ball_history[:, 0, :],
                    nst.observed.astype(jnp.float32),
                    nst.age_history[:, 0] * 1000.0,
                    still,
                    new_ho,
                    new_sh,
                    nst.phase,
                    new_apx,
                    fc,
                )
                return (nst, no, still, new_ho, new_sh, new_apx, fc), frame_rec

            _, traj = jax.lax.scan(
                body,
                (st0, obs0, jnp.ones(n_lanes, bool), jnp.zeros(n_lanes), jnp.zeros(n_lanes), jnp.zeros(n_lanes), jnp.zeros(n_lanes, jnp.int32)),
                jnp.arange(n_steps),
            )
            return init_bvel, jax.tree.map(lambda x: x[::RENDER_STRIDE], traj)

        t0 = time.time()
        init_bvel, traj = jax.device_get(rollout2())
        arm_q_all, ball_q_all, obs_p_all, fresh_all, age_all, alive_all, ho_all, sh_all, phase_all, apx_all, fc_all = [np.asarray(x) for x in traj]
        init_bvel = np.asarray(init_bvel)
        print(f"[Video Two-Arm {hz:.0f}Hz] Simulated {n_lanes} lanes x {max_sec:.0f}s in {time.time()-t0:.1f}s", flush=True)

        fc_names = {0: "", 1: "DROP", 2: "H-TIMEOUT", 3: "S-TIMEOUT", 4: "WRONG-HIT", 5: "SAFETY", 6: "JOINT", 7: "FORBIDDEN", 8: "NAN"}

        for sc, i0, i1 in slices:
            out_path = out_dir / sc["file"]
            eval_txt = ""
            if eval_summary and sc["eval_key"] in eval_summary:
                ev = eval_summary[sc["eval_key"]]
                eval_txt = f" | 60s-Batch(64env): surv={ev['surv_pct']:.1f}% pass={ev.get('reached_passing_pct', 0):.1f}%"

            n_f_seg = int(round((placed_sec if sc["tp"] == 0.0 else toss_sec) * VIDEO_FPS))

            def _gen2():
                for t_idx, lane in enumerate(range(i0, i1)):
                    trail_uv = []
                    vh0 = float(np.linalg.norm(init_bvel[lane, :2]))
                    th0 = math.degrees(math.atan2(float(init_bvel[lane, 0]), max(float(init_bvel[lane, 1]), 1e-6)))
                    dead_frames = 0
                    for f in range(min(n_f_seg, arm_q_all.shape[0])):
                        alive_now = bool(alive_all[f, lane])
                        if not alive_now:
                            dead_frames += 1
                            if dead_frames > 35:
                                break
                        v_data.qpos[:] = 0.0
                        v_data.qpos[v_ids["right_q"]] = arm_q_all[f, lane, :7]
                        v_data.qpos[v_ids["left_q"]] = arm_q_all[f, lane, 7:14]
                        v_data.qpos[v_ids["ball_q"] : v_ids["ball_q"] + 7] = ball_q_all[f, lane]
                        mj.mj_forward(v_model, v_data)

                        rend_3p.update_scene(v_data, camera="third_person")
                        img_3p = rend_3p.render()
                        rend_cam.update_scene(v_data, camera="d455_left_ir")
                        img_cam = rend_cam.render()

                        b_true = ball_q_all[f, lane, :3]
                        b_obs = obs_p_all[f, lane]
                        u_t, v_t, _, _, _ = project_d455_pixel(b_true, cam_cfg)
                        if u_t is not None and 0 <= u_t < 848 and 0 <= v_t < 480:
                            trail_uv.append((int(round(u_t)), int(round(v_t))))
                            if len(trail_uv) > 18:
                                trail_uv.pop(0)

                        sec = f / VIDEO_FPS
                        ho_cnt = int(round(ho_all[f, lane]))
                        sh_cnt = int(round(sh_all[f, lane]))
                        ph = int(phase_all[f, lane])
                        apx = float(apx_all[f, lane])
                        fc = int(fc_all[f, lane])
                        if sc["tp"] > 0.0:
                            trial_str = f"Trial {t_idx + 1}/{i1 - i0} (vh={vh0:.2f}m/s, theta={th0:+.0f}deg)"
                        else:
                            trial_str = "Continuous 15s Placed -> Passing"
                        if alive_now:
                            status_txt = "PASSING (L<->R)" if ph == 1 else "STARTUP (SELF)"
                            status_bgr = (70, 225, 110) if ph == 1 else (70, 200, 245)
                        else:
                            status_txt = f"FAILED ({fc_names.get(fc, 'ERR')})"
                            status_bgr = (75, 85, 245)
                        info = [
                            trial_str,
                            f"t = {sec:4.2f} s",
                            f"Self={sh_cnt}  Handoffs={ho_cnt}",
                            f"PassApex={apx:.3f}m" if apx > 0.5 else "PassApex=--",
                            f"Rate = {'Mocap' if sc['is_mocap'] else f'{hz:.0f} Hz'}",
                        ]
                        yield compose_frame(
                            img_3p, img_cam,
                            title=f"[{tag_label}] {sc['label']}",
                            subtitle=f"Scheme-A+ Head-1=33deg, sites=(+/-0.20,-0.58,0.97)m XML{eval_txt}",
                            info_lines=info,
                            ball_true=b_true, ball_obs=b_obs,
                            obs_fresh=bool(fresh_all[f, lane] > 0.5),
                            obs_age_ms=float(age_all[f, lane]),
                            is_mocap=sc["is_mocap"],
                            status_text=status_txt, status_bgr=status_bgr,
                            cam_cfg=cam_cfg, trail_uv=trail_uv,
                        )

            nf = encode_mp4_ffmpeg(_gen2(), out_path, 1488, 560, fps=VIDEO_FPS)
            surv_tr = [bool(alive_all[min(n_f_seg - 1, alive_all.shape[0] - 1), ln]) for ln in range(i0, i1)]
            ho_tr = [int(round(ho_all[min(n_f_seg - 1, ho_all.shape[0] - 1), ln])) for ln in range(i0, i1)]
            print(f"  -> Wrote {out_path.name} ({nf} frames, {nf/VIDEO_FPS:.1f}s) | trials_alive={surv_tr} handoffs={ho_tr}", flush=True)
            recorded.append(dict(file=str(out_path), frames=nf, trials_alive=surv_tr, handoffs=ho_tr))

    rend_3p.close()
    rend_cam.close()
    return recorded


def _load_eval_map(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {s["name"]: s for s in data.get("scenarios", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--right-ckpt", type=Path, required=True)
    ap.add_argument("--two-ckpt", type=Path, required=True)
    ap.add_argument("--right-eval", type=Path, default=None)
    ap.add_argument("--two-eval", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="Baseline")
    ap.add_argument("--pose-deg", type=float, default=0.0, help="<=0 auto-reads pose_limit_deg from checkpoint")
    ap.add_argument("--only", choices=("all", "right", "two"), default="all")
    ap.add_argument("--seed", type=int, default=20261226)
    cli = ap.parse_args()

    cli.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"tag": cli.tag, "right_ckpt": str(cli.right_ckpt), "two_ckpt": str(cli.two_ckpt), "videos": []}
    if cli.only in ("all", "right"):
        manifest["videos"].extend(
            record_right_arm_videos(
                cli.right_ckpt, cli.out_dir, tag_label=cli.tag, pose_deg=cli.pose_deg,
                seed=cli.seed, eval_summary=_load_eval_map(cli.right_eval),
            )
        )
    if cli.only in ("all", "two"):
        manifest["videos"].extend(
            record_two_arm_videos(
                cli.two_ckpt, cli.out_dir, tag_label=cli.tag,
                seed=cli.seed, eval_summary=_load_eval_map(cli.two_eval),
            )
        )
    (cli.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"All videos recorded -> {cli.out_dir} ({len(manifest['videos'])} files)", flush=True)


if __name__ == "__main__":
    main()
