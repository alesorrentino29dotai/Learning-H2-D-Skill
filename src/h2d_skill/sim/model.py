"""Builds the MuJoCo model: the Unitree URDF plus what it lacks (actuators, cameras, scene).

Taken from Unitree:
- PD gains of arms and hands: unitreerobotics/xr_teleoperate (H2_ArmController and
  Dex3_1_Controller), the software Unitree uses to teleoperate the real robot;
- joint damping, armature and friction loss: the generic values that
  unitreerobotics/unitree_mujoco uses for every joint of G1 and H2 (not measured),
  except the friction loss of the finger joints (see HAND_FRICTIONLOSS);
- gravity compensation: xr_teleoperate adds the gravity torque of the arms as feed-forward.

Chosen for this prototype: the Dex3 mount on the H2-D wrist, the gains of the held joints,
the camera poses, the scenes, and the mobile base, which is driven through planar joints
with velocity servos (no wheel-floor contact). None of it has been checked against the real
robot.
"""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from h2d_skill.sim import constants as C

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

# (kp, kd) per joint, from xr_teleoperate's H2_ArmController: shoulder and elbow are its
# "weak" motors (kp_low/kd_low), the three wrist joints its wrist motors.
_ARM_GAINS = {
    "shoulder_pitch_joint": (140.0, 3.0),
    "shoulder_roll_joint": (140.0, 3.0),
    "shoulder_yaw_joint": (140.0, 3.0),
    "elbow_joint": (140.0, 3.0),
    "wrist_roll_joint": (50.0, 2.0),
    "wrist_pitch_joint": (50.0, 2.0),
    "wrist_yaw_joint": (50.0, 2.0),
}
_HAND_GAINS = (1.5, 0.2)  # xr_teleoperate Dex3_1_Controller
# Generic joint parameters of unitree_mujoco (all joints of G1 and H2).
JOINT_DAMPING = 0.05
JOINT_ARMATURE = 0.01
JOINT_FRICTIONLOSS = 0.2
# Dex3 finger joints: the generic 0.2 Nm, meant for the large arm and leg motors, is a large
# fraction of what kp 1.5 produces (a 0.13 rad dead band) and made grasps slip. 0.02 Nm is
# an estimate of this prototype, not a Unitree value; it needs a measurement on a real hand.
HAND_FRICTIONLOSS = 0.02
# Contact of fingers and can: stiffer and harder than MuJoCo's default (solref 0.02), which
# let the can sink into the finger hulls and creep out of the grasp when the arm moved fast.
# Time constant 0.005 s stays above twice the timestep, as MuJoCo requires for stability.
GRASP_SOLREF = [0.005, 1.0]
GRASP_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]

# Joints held still in this task (not commanded by the policy): stiff, chosen here.
_HELD_GAINS = {
    "waist_heave_joint": (40000.0, 4000.0),
    "waist_pitch_joint": (5000.0, 500.0),
    "head_pitch_joint": (200.0, 15.0),
    "head_yaw_joint": (200.0, 15.0),
}


def _load_urdf(path: Path, drop: str | None = None, edit=None) -> mujoco.MjSpec:
    """Loads a URDF, optionally without the links whose name contains `drop`."""
    robot = ET.parse(path).getroot()
    if edit is not None:
        edit(robot)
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


def _add_planar_base(robot: ET.Element) -> None:
    """Puts base_link on x, y and yaw joints, so that the base can drive on the floor."""
    def link(name: str, inertial: bool = True) -> None:
        element = ET.SubElement(robot, "link", name=name)
        if inertial:
            body = ET.SubElement(element, "inertial")
            ET.SubElement(body, "mass", value="0.01")
            ET.SubElement(body, "inertia", ixx="1e-5", iyy="1e-5", izz="1e-5", ixy="0", ixz="0", iyz="0")

    link("odom", inertial=False)
    link("base_x_link")
    link("base_y_link")
    chain = (
        ("base_x_joint", "prismatic", "odom", "base_x_link", "1 0 0"),
        ("base_y_joint", "prismatic", "base_x_link", "base_y_link", "0 1 0"),
        ("base_yaw_joint", "continuous", "base_y_link", "base_link", "0 0 1"),
    )
    for name, kind, parent, child, axis in chain:
        joint = ET.SubElement(robot, "joint", name=name, type=kind)
        ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "axis", xyz=axis)
        if kind == "prismatic":
            ET.SubElement(joint, "limit", lower="-50", upper="50", effort="5000", velocity="2")


HANDS = ("dex3", "dex5")


def _robot_spec(hands: str = "dex3") -> mujoco.MjSpec:
    spec = _load_urdf(H2D_URDF, drop="dex1", edit=_add_planar_base)
    if hands == "dex5":
        from h2d_skill.sim import dex5

        for side in C.SIDES:
            dex5.attach(spec, side)
        return spec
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


def _velocity_actuator(spec, joint_name: str, kv: float, force: float) -> None:
    act = spec.add_actuator(name=joint_name, target=joint_name)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = kv
    act.biasprm[2] = -kv
    act.forcelimited = True
    act.forcerange = [-force, force]


def _tilted_camera_axes(tilt_down_deg: float) -> list[float]:
    """Camera looking along the body +x axis, pitched down by the given angle (z stays up)."""
    a = math.radians(tilt_down_deg)
    return [0.0, -1.0, 0.0, math.sin(a), 0.0, math.cos(a)]


def _set_joint_dynamics(joint, frictionloss: float = JOINT_FRICTIONLOSS) -> None:
    joint.damping = [JOINT_DAMPING, 0.0, 0.0]  # (MuJoCo 4: polynomial damping)
    joint.armature = JOINT_ARMATURE
    joint.frictionloss = frictionloss


# Chassis sensors of the H2-D Flagship. Unitree lists them (1 lidar, 1 depth camera,
# 2 ultrasonic sensors, 2 collision sensors) but publishes neither models nor positions: the
# poses below are estimates on the front of the base mesh (x up to 0.296 m), with the lidar
# low at the front as on the G1-D (its URDF has Lidar_Link about 0.1 m up, near the front).
CHASSIS_LIDAR_POS = (0.30, 0.0, 0.05)
CHASSIS_DEPTH_POS = (0.30, 0.0, 0.40)
CHASSIS_DEPTH_TILT = 30.0  # degrees down
CHASSIS_DEPTH_FOVY = 58.0  # degrees
ULTRASONIC_POS = {"left": (0.30, 0.20, 0.15), "right": (0.30, -0.20, 0.15)}
ULTRASONIC_YAW = {"left": 0.35, "right": -0.35}  # rad, toward the corners


def _add_chassis_sensors(spec: mujoco.MjSpec) -> None:
    base = spec.body("base_link")
    base.add_site(name="lidar", pos=list(CHASSIS_LIDAR_POS), size=[0.01, 0, 0], rgba=[0, 0, 0, 0])
    base.add_site(name="imu", pos=[0, 0, 0.2], size=[0.01, 0, 0], rgba=[0, 0, 0, 0])
    base.add_camera(
        name="chassis_depth", pos=list(CHASSIS_DEPTH_POS),
        xyaxes=_tilted_camera_axes(CHASSIS_DEPTH_TILT), fovy=CHASSIS_DEPTH_FOVY,
    )
    for side, pos in ULTRASONIC_POS.items():
        yaw = ULTRASONIC_YAW[side]
        base.add_site(
            name=f"ultrasonic_{side}", pos=list(pos), size=[0.01, 0, 0], rgba=[0, 0, 0, 0],
            quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
        )


def _add_dex5_hands(spec: mujoco.MjSpec, joints: dict) -> None:
    from h2d_skill.sim import dex5

    kp, kd = dex5.PD_GAINS
    for side in C.SIDES:
        lay = dex5.layout(side)
        # The arm controller compensates the weight of the hand it carries (about 1 kg; without
        # it the grasp point sags 2 cm, too much for a 13 mm tube). The held object's is not.
        for body in spec.bodies:
            if body.name.startswith(lay.prefix):
                body.gravcomp = 1.0
        for name in lay.joints:
            joint = joints[name]
            _set_joint_dynamics(joint, HAND_FRICTIONLOSS)
            joint.actfrcrange = [-dex5.TORQUE_LIMIT, dex5.TORQUE_LIMIT]
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
        for name in lay.driven:
            _position_actuator(spec, joints[name], kp, kd)
        dex5.add_coupling(spec, side)
        dex5.add_tactile(spec, side)
        dex5.add_grasp_site(spec, side)
        spec.body(lay.base).add_camera(
            name=f"wrist_{side}", pos=[0.0, -0.03, lay.palm_sign * 0.085],
            quat=_camera_quat_in_hand(side), fovy=80.0,
        )


def _camera_quat_in_hand(side: str) -> list[float]:
    """Wrist camera in the Dex5 base frame, looking like the Dex3 one: forward and 35 degrees down."""
    from h2d_skill.sim import dex5

    hand = np.zeros(9)
    mujoco.mju_quat2Mat(hand, np.array(dex5.mount_quat(side)))
    a = math.radians(35.0)
    x_axis, y_axis = np.array([0.0, -1.0, 0.0]), np.array([math.sin(a), 0.0, math.cos(a)])
    cam = np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)], axis=1)  # columns in wrist frame
    local = hand.reshape(3, 3).T @ cam
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, local.reshape(-1))
    return quat.tolist()


def _add_robot_extras(spec: mujoco.MjSpec, hands: str = "dex3") -> None:
    joints = {j.name: j for j in spec.joints}

    # The URDFs give every link a visual and a collision geometry (a convex hull in MuJoCo).
    # Collision geometries are kept but made to collide only with the scene (table, can):
    # hulls of adjacent links overlap and would otherwise lock the arms.
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 0, 1
            geom.group = 3
            if "_hand_" in geom.parent.name:
                geom.friction = [1.5, 0.02, 0.001]
                geom.condim = 4
                geom.solref, geom.solimp = GRASP_SOLREF, GRASP_SOLIMP
        else:
            geom.group = 0
    for body in spec.bodies:
        # Stands in for the gravity feed-forward of the real arm controller; the hands get none.
        body.gravcomp = 0.0 if "_hand_" in body.name else 1.0

    for side in C.SIDES:
        for suffix, (kp, kd) in _ARM_GAINS.items():
            joint = joints[f"{side}_{suffix}"]
            _set_joint_dynamics(joint)
            _position_actuator(spec, joint, kp, kd)
        if hands == "dex5":
            continue
        kp, kd = _HAND_GAINS
        for name in C.hand_joints(side):
            _set_joint_dynamics(joints[name], HAND_FRICTIONLOSS)
            _position_actuator(spec, joints[name], kp, kd)

        palm = spec.body(f"{side}_hand_palm_link")
        palm.add_site(name=f"{side}_grasp", pos=list(GRASP_SITE[side]), size=[0.005, 0, 0], rgba=[0, 0, 0, 0])
        palm.add_camera(
            name=f"wrist_{side}", pos=[-0.03, 0.0, 0.085],
            xyaxes=_tilted_camera_axes(35.0), fovy=80.0,
        )

    if hands == "dex5":
        _add_dex5_hands(spec, joints)
    for name, (kp, kd) in _HELD_GAINS.items():
        _set_joint_dynamics(joints[name])
        _position_actuator(spec, joints[name], kp, kd)
    # The base is driven kinematically through its planar joints: velocity servos stiff enough
    # for 135 kg (time constant about 0.05 s). The wheels only spin to match, they do not
    # touch the floor; wheel slip and traction are not modelled.
    _velocity_actuator(spec, "base_x_joint", kv=3000.0, force=3000.0)
    _velocity_actuator(spec, "base_y_joint", kv=3000.0, force=3000.0)
    _velocity_actuator(spec, "base_yaw_joint", kv=600.0, force=1500.0)
    for name in C.WHEEL_JOINTS:
        _velocity_actuator(spec, name, kv=2.0, force=50.0)

    spec.body("head_yaw_link").add_camera(
        name="head", pos=[0.105, 0.0, 0.03], xyaxes=_tilted_camera_axes(25.0), fovy=75.0,
    )
    _add_chassis_sensors(spec)


# Collision bits: the floor only touches the can, so that the robot base can slide over it.
_FLOOR_BITS = 2
_CAN_BITS = 3

# Room of the navigation scene (centre, half size) and the obstacles it holds.
ROOM_CENTER = (1.5, 0.0)
ROOM_HALF = (3.0, 3.0)
N_OBSTACLES = 4
WALL_HEIGHT = 1.0
SHELF_HALF = (0.175, 0.40)  # depth (toward the wall), width
SHELF_BOARD_HEIGHTS = (0.60, 1.00, 1.40)  # top of each board above the floor, m


def _add_common_scene(spec: mujoco.MjSpec, table_top_z: float = TABLE_TOP_Z) -> None:
    world = spec.worldbody
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.55, 0.57, 0.6], rgb2=[0.45, 0.47, 0.5], width=256, height=256,
    )
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.75, 0.82, 0.9], rgb2=[0.35, 0.4, 0.5], width=128, height=128,
    )
    floor_mat = spec.add_material(name="floor", texrepeat=[12, 12])
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, FLOOR_Z], size=[8, 8, 0.1],
        material="floor", contype=_FLOOR_BITS, conaffinity=_FLOOR_BITS,
    )
    for direction, intensity in (([0.2, 0.3, -1.0], 0.7), ([0.6, -0.5, -0.6], 0.35), ([-0.6, 0.2, -0.5], 0.3)):
        world.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 3], dir=direction,
            diffuse=[intensity] * 3, specular=[0.1, 0.1, 0.1], castshadow=intensity > 0.5,
        )
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.2, 0.2, 0.2]

    # The table is a mocap body: fixed during an episode, movable between episodes.
    tx, ty = TABLE_CENTER_XY
    table = world.add_body(name="table", pos=[tx, ty, 0.0], mocap=True)
    table.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, 0, table_top_z - TABLE_HALF[2]], size=list(TABLE_HALF),
        rgba=[0.72, 0.58, 0.42, 1.0], friction=[1.0, 0.005, 0.0001],
    )
    leg_h = (table_top_z - 2 * TABLE_HALF[2] - FLOOR_Z) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            table.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, leg_h],
                pos=[sx * (TABLE_HALF[0] - 0.04), sy * (TABLE_HALF[1] - 0.04), FLOOR_Z + leg_h],
                rgba=[0.3, 0.3, 0.3, 1.0], contype=0, conaffinity=0,
            )

    can = world.add_body(name="can", pos=[0.45, -0.2, table_top_z + CAN_HALF_HEIGHT])
    can.add_freejoint(name="can_free")
    can.add_geom(
        name="can", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CAN_RADIUS, CAN_HALF_HEIGHT, 0], mass=0.08,
        rgba=[0.85, 0.12, 0.12, 1.0], friction=[1.5, 0.02, 0.001], condim=4,
        solref=GRASP_SOLREF, solimp=GRASP_SOLIMP, contype=_CAN_BITS, conaffinity=_CAN_BITS,
    )

    target = world.add_body(name="target", pos=[0.45, 0.0, table_top_z + 0.001], mocap=True)
    target.add_geom(
        name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TARGET_RADIUS, 0.001, 0],
        rgba=[0.1, 0.7, 0.2, 1.0], contype=0, conaffinity=0,
    )


def _add_room(spec: mujoco.MjSpec) -> None:
    """Four walls and box obstacles; the environment places table and obstacles at reset."""
    cx, cy = ROOM_CENTER
    hx, hy = ROOM_HALF
    walls = spec.worldbody.add_body(name="walls")
    t, h = 0.05, WALL_HEIGHT / 2
    for pos, size in (
        ([cx + hx + t, cy, FLOOR_Z + h], [t, hy + 2 * t, h]),
        ([cx - hx - t, cy, FLOOR_Z + h], [t, hy + 2 * t, h]),
        ([cx, cy + hy + t, FLOOR_Z + h], [hx, t, h]),
        ([cx, cy - hy - t, FLOOR_Z + h], [hx, t, h]),
    ):
        walls.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=[0.85, 0.85, 0.8, 1.0])
    # Open shelf unit, parked outside the room unless a task places it. Its lowest board is out
    # of reach with the column up: fetching from it needs the lift.
    shelf = spec.worldbody.add_body(name="shelf", pos=[cx, cy - 20.0, 0.0], mocap=True)
    sx, sy = SHELF_HALF
    wood = [0.62, 0.5, 0.38, 1.0]
    for i, height in enumerate(SHELF_BOARD_HEIGHTS):
        shelf.add_geom(
            name=f"shelf_board_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.01],
            pos=[0, 0, FLOOR_Z + height - 0.01], rgba=wood, friction=[1.0, 0.005, 0.0001],
        )
    panel_h = (SHELF_BOARD_HEIGHTS[-1] + 0.02) / 2
    for side in (-1, 1):
        shelf.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, 0.01, panel_h],
            pos=[0, side * (sy + 0.01), FLOOR_Z + panel_h], rgba=wood,
        )
    colors = ([0.3, 0.45, 0.7, 1], [0.6, 0.4, 0.25, 1], [0.35, 0.6, 0.4, 1], [0.6, 0.6, 0.3, 1])
    for i in range(N_OBSTACLES):
        body = spec.worldbody.add_body(name=f"obstacle_{i}", pos=[cx, cy + 10.0 + i, 0], mocap=True)
        body.add_geom(
            name=f"obstacle_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.25, 0.4],
            pos=[0, 0, FLOOR_Z + 0.4], rgba=colors[i % len(colors)],
        )


# Geom group of the static and movable scene (floor, walls, obstacles, table, can): what the
# simulated lidar can see. Rendered by the cameras like group 0.
SCENE_GROUP = 1
_SCENE_BODIES = ("world", "walls", "table", "can", "target", "shelf")


def _mark_scene_geoms(spec: mujoco.MjSpec) -> None:
    for geom in spec.geoms:
        body = geom.parent.name
        if body in _SCENE_BODIES or body.startswith("obstacle_"):
            geom.group = SCENE_GROUP


# Geom group of the teleoperation targets: drawn in the viewer, not by the policy cameras.
TELEOP_GROUP = 4


def _add_teleop_targets(spec: mujoco.MjSpec) -> None:
    """One mocap body per hand: the viewer drags it, inverse kinematics makes the hand follow."""
    colors = {"left": [0.2, 0.5, 1.0, 0.45], "right": [1.0, 0.55, 0.1, 0.45]}
    for side in C.SIDES:
        target = spec.worldbody.add_body(name=f"{side}_target", mocap=True)
        common = dict(contype=0, conaffinity=0, group=TELEOP_GROUP, rgba=colors[side])
        target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], **common)
        # A stick along the palm x axis shows the target orientation.
        target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.005, 0.04, 0], pos=[0.05, 0, 0],
            quat=[0.7071068, 0, 0.7071068, 0], **common,
        )


SCENES = ("tabletop", "room")


def build_spec(scene: str = "tabletop", teleop_targets: bool = False, hands: str = "dex3",
               table_top_z: float = TABLE_TOP_Z) -> mujoco.MjSpec:
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r}, expected one of {SCENES}")
    if hands not in HANDS:
        raise ValueError(f"unknown hands {hands!r}, expected one of {HANDS}")
    spec = _robot_spec(hands)
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    # soft contacts creep: an object held between two fingertips slid along them, the grip
    # falling from 5 N to 1 N in a few seconds while carried; the no-slip pass removes it
    spec.option.noslip_iterations = 5
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    _add_robot_extras(spec, hands)
    _add_common_scene(spec, table_top_z)
    if scene == "room":
        _add_room(spec)
    _mark_scene_geoms(spec)
    if teleop_targets:
        _add_teleop_targets(spec)
    return spec


def build_model(scene: str = "tabletop", teleop_targets: bool = False, hands: str = "dex3") -> mujoco.MjModel:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return build_spec(scene, teleop_targets, hands).compile()


def joint_qpos_addr(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.joint(n).qposadr[0] for n in names])


def joint_dof_addr(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.joint(n).dofadr[0] for n in names])


def actuator_ids(model: mujoco.MjModel, names) -> np.ndarray:
    return np.array([model.actuator(n).id for n in names])


def _pinch_rotation() -> np.ndarray:
    """Hand base orientation of the pinch from above: palm down, fingers toward +x, turned by
    dex5.PINCH_ROLL about the pinch axis."""
    from h2d_skill.sim import dex5

    flat = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    a = flat @ np.array(dex5.PINCH_AXIS)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(dex5.PINCH_ROLL)
    return (np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k) @ flat


def lowcmd_config(side: str = "right", grasp: str = "tube") -> dict:
    """What grasp_control.GraspController needs to know about the robot, as plain data (it
    also runs in Isaac Sim, which reads it from a JSON file): motors, gains, hand postures,
    grasp point. Gains: the arm ones of xr_teleoperate's H2_ArmController, the Dex5 ones of
    dex5.PD_GAINS."""
    from h2d_skill.sim import dex5

    other = "left" if side == "right" else "right"
    lay = dex5.layout(side)
    gains = {f"{s}_{suffix}": list(g) for s in (side, other) for suffix, g in _ARM_GAINS.items()}
    if grasp == "pinch":
        return {
            "side": side, "arm": C.arm_joints(side), "other_arm": C.arm_joints(other), "arm_gains": gains,
            # stiffer than dex5.PD_GAINS (ASSUMED from the Dex3): two fingertips at kp 1.5 let the
            # tube slide along the pinch as the hand moves; kp 8 still gives 0.93 Nm at 0.12 rad
            "hand_driven": list(lay.driven), "hand_gains": [8.0, 0.3], "hand_torque_limit": dex5.TORQUE_LIMIT,
            "open": dex5.pinch_hand(side, dex5.PINCH_OPEN), "closed": dex5.pinch_hand(side, 1.0),
            "site_link": lay.base, "site_point": list(dex5.PINCH_POINT),
            # palm down, fingers toward +x (the rack's columns)
            "hand_rot": _pinch_rotation().tolist(),
            "grip": [1, 2],  # thumb and index must both touch
            "pinch_axis": list(dex5.PINCH_AXIS),
            "grip_torque": 0.8,  # [Nm] two fingertips hold the tube: near the motors' 0.93 Nm
            "held": dict(C.HELD_JOINTS),
        }
    point = dex5.TUBE_GRASP_POINT if grasp == "tube" else dex5.GRASP_POINT
    return {
        "side": side, "arm": C.arm_joints(side), "other_arm": C.arm_joints(other), "arm_gains": gains,
        "hand_driven": list(lay.driven), "hand_gains": list(dex5.PD_GAINS), "hand_torque_limit": dex5.TORQUE_LIMIT,
        "open": dex5.open_hand(side, grasp), "closed": dex5.closed_hand(side, grasp),
        "site_link": lay.base, "site_point": [point[0], point[1], lay.palm_sign * point[2]],
        "held": dict(C.HELD_JOINTS),
    }
