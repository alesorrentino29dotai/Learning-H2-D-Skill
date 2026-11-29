"""Builds the MuJoCo model: the Unitree URDF plus what it lacks (actuators, cameras, scene).

The gains, the camera poses and the hand mount are choices made for this prototype;
they do not come from Unitree and do not claim to match the real robot.
"""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from h2d_skill import constants as C

ASSET_DIR = Path(__file__).parent / "assets"
H2D_URDF = ASSET_DIR / "h2d" / "h2d.urdf"
DEX3_URDF = {side: ASSET_DIR / "dex3_1" / f"dex3_1_{side[0]}.urdf" for side in C.SIDES}
# Unitree ships the H2-D URDF with Dex1 grippers and the Dex3-1 hand as a separate URDF.
# The palm is mounted on the same flange as the Dex1 base, with the lateral offset that
# Unitree uses for Dex3 on the G1 wrist. This mount is an assumption of this prototype.
DEX3_MOUNT = {"left": (0.054425, 0.003, 0.0), "right": (0.054425, -0.003, 0.0)}
# Where the centre of a grasped object sits, in the palm frame.
GRASP_SITE = {"left": (0.050, -0.040, 0.0), "right": (0.050, 0.040, 0.0)}

TIMESTEP = 1.0 / 600.0
FLOOR_Z = -0.087  # lowest point of the base mesh
TABLE_TOP_Z = 0.92
TABLE_CENTER_XY = (0.62, 0.0)
TABLE_HALF = (0.30, 0.50, 0.02)
CAN_RADIUS = 0.022
CAN_HALF_HEIGHT = 0.06
TARGET_RADIUS = 0.05

# (kp, kv, armature) per joint. Force limits come from the URDF effort limits.
_ARM_GAINS = {
    "shoulder_pitch_joint": (600.0, 40.0, 0.1),
    "shoulder_roll_joint": (600.0, 40.0, 0.1),
    "shoulder_yaw_joint": (400.0, 30.0, 0.1),
    "elbow_joint": (400.0, 30.0, 0.1),
    "wrist_roll_joint": (200.0, 12.0, 0.05),
    "wrist_pitch_joint": (100.0, 5.0, 0.02),
    "wrist_yaw_joint": (100.0, 5.0, 0.02),
}
_HAND_GAINS = (4.0, 0.15, 0.002)
_HELD_GAINS = {
    "waist_heave_joint": (40000.0, 4000.0, 1.0),
    "waist_pitch_joint": (5000.0, 500.0, 1.0),
    "head_pitch_joint": (200.0, 15.0, 0.05),
    "head_yaw_joint": (200.0, 15.0, 0.05),
}


def _load_urdf(path: Path, drop: str | None = None) -> mujoco.MjSpec:
    """Loads a URDF, optionally without the links whose name contains `drop`."""
    robot = ET.parse(path).getroot()
    if drop:
        removed = {link.get("name") for link in robot.findall("link") if drop in link.get("name")}
        for link in robot.findall("link"):
            if link.get("name") in removed:
                robot.remove(link)
        for joint in robot.findall("joint"):
            if joint.find("child").get("link") in removed or joint.find("parent").get("link") in removed:
                robot.remove(joint)
    for mesh in robot.iter("mesh"):
        mesh.set("filename", (path.parent / mesh.get("filename")).as_posix())
    for existing in robot.findall("mujoco"):
        robot.remove(existing)
    options = ET.SubElement(robot, "mujoco")
    ET.SubElement(options, "compiler", strippath="false", discardvisual="false", fusestatic="false", balanceinertia="true")
    return mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))


def _robot_spec() -> mujoco.MjSpec:
    spec = _load_urdf(H2D_URDF, drop="dex1")
    for side in C.SIDES:
        frame = spec.body(f"{side}_wrist_yaw_link").add_frame(pos=list(DEX3_MOUNT[side]))
        with warnings.catch_warnings():
            # Unitree's names are already prefixed with the side; the model is never saved back to XML.
            warnings.simplefilter("ignore", UserWarning)
            spec.attach(_load_urdf(DEX3_URDF[side]), frame=frame, prefix="", suffix="")
    return spec


def _position_actuator(spec, joint, kp: float, kv: float) -> None:
    act = spec.add_actuator(name=joint.name, target=joint.name)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = kp
    act.biasprm[1] = -kp
    act.biasprm[2] = -kv
    act.ctrllimited = True
    act.ctrlrange = joint.range
    if joint.actfrcrange[1] > 0:
        act.forcelimited = True
        act.forcerange = joint.actfrcrange


def _tilted_camera_axes(tilt_down_deg: float) -> list[float]:
    """Camera looking along the body +x axis, pitched down by the given angle (z stays up)."""
    a = math.radians(tilt_down_deg)
    return [0.0, -1.0, 0.0, math.sin(a), 0.0, math.cos(a)]


def _add_robot_extras(spec: mujoco.MjSpec) -> None:
    joints = {j.name: j for j in spec.joints}

    # The URDFs give every link a visual and a collision geometry. On the body and the arms
    # only the visual one is kept: collisions between convex hulls of adjacent links would
    # fight the actuators. The hands keep theirs, but collide only with the scene.
    for geom in list(spec.geoms):
        is_collision = bool(geom.contype or geom.conaffinity)
        if not is_collision:
            geom.group = 0
        elif "_hand_" in geom.parent.name:
            geom.contype, geom.conaffinity = 0, 1
            geom.group = 3
            geom.friction = [1.5, 0.02, 0.001]
            geom.condim = 4
        else:
            spec.delete(geom)
    for body in spec.bodies:
        body.gravcomp = 1.0  # stands in for the gravity compensation of the real controller

    for side in C.SIDES:
        for suffix, (kp, kv, armature) in _ARM_GAINS.items():
            joint = joints[f"{side}_{suffix}"]
            joint.armature = armature
            _position_actuator(spec, joint, kp, kv)
        kp, kv, armature = _HAND_GAINS
        for name in C.hand_joints(side):
            joints[name].armature = armature
            _position_actuator(spec, joints[name], kp, kv)

        palm = spec.body(f"{side}_hand_palm_link")
        palm.add_site(name=f"{side}_grasp", pos=list(GRASP_SITE[side]), size=[0.005, 0, 0], rgba=[0, 0, 0, 0])
        palm.add_camera(
            name=f"wrist_{side}", pos=[-0.03, 0.0, 0.085],
            xyaxes=_tilted_camera_axes(35.0), fovy=80.0,
        )

    for name, (kp, kv, armature) in _HELD_GAINS.items():
        joints[name].armature = armature
        _position_actuator(spec, joints[name], kp, kv)
    for name in ("left_wheel_roll_joint", "right_wheel_roll_joint"):
        joints[name].damping = [5.0, 0.0, 0.0]  # (MuJoCo 4: polynomial damping) wheels are not driven here

    spec.body("head_yaw_link").add_camera(
        name="head", pos=[0.105, 0.0, 0.03], xyaxes=_tilted_camera_axes(25.0), fovy=75.0,
    )


def _add_scene(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.55, 0.57, 0.6], rgb2=[0.45, 0.47, 0.5], width=256, height=256,
    )
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.75, 0.82, 0.9], rgb2=[0.35, 0.4, 0.5], width=128, height=128,
    )
    floor_mat = spec.add_material(name="floor", texrepeat=[6, 6])
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, FLOOR_Z], size=[4, 4, 0.1],
        material="floor",
    )
    for direction, intensity in (([0.2, 0.3, -1.0], 0.7), ([0.6, -0.5, -0.6], 0.35), ([-0.6, 0.2, -0.5], 0.3)):
        world.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 3], dir=direction,
            diffuse=[intensity] * 3, specular=[0.1, 0.1, 0.1], castshadow=intensity > 0.5,
        )
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]

    tx, ty = TABLE_CENTER_XY
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[tx, ty, TABLE_TOP_Z - TABLE_HALF[2]], size=list(TABLE_HALF),
        rgba=[0.72, 0.58, 0.42, 1.0], friction=[1.0, 0.005, 0.0001],
    )
    leg_h = (TABLE_TOP_Z - 2 * TABLE_HALF[2] - FLOOR_Z) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            world.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, leg_h],
                pos=[tx + sx * (TABLE_HALF[0] - 0.04), ty + sy * (TABLE_HALF[1] - 0.04), FLOOR_Z + leg_h],
                rgba=[0.3, 0.3, 0.3, 1.0], contype=0, conaffinity=0,
            )

    can = world.add_body(name="can", pos=[0.45, -0.2, TABLE_TOP_Z + CAN_HALF_HEIGHT])
    can.add_freejoint(name="can_free")
    can.add_geom(
        name="can", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CAN_RADIUS, CAN_HALF_HEIGHT, 0], mass=0.08,
        rgba=[0.85, 0.12, 0.12, 1.0], friction=[1.5, 0.02, 0.001], condim=4,
    )

    target = world.add_body(name="target", pos=[0.45, 0.0, TABLE_TOP_Z + 0.001], mocap=True)
    target.add_geom(
        name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TARGET_RADIUS, 0.001, 0],
        rgba=[0.1, 0.7, 0.2, 1.0], contype=0, conaffinity=0,
    )


def build_spec() -> mujoco.MjSpec:
    spec = _robot_spec()
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    _add_robot_extras(spec)
    _add_scene(spec)
    return spec


def build_model() -> mujoco.MjModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return build_spec().compile()


def joint_qpos_addr(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.joint(n).qposadr[0] for n in names])


def joint_dof_addr(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.joint(n).dofadr[0] for n in names])


def actuator_ids(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.actuator(n).id for n in names])
